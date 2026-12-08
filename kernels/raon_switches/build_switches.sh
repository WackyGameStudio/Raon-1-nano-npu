#!/bin/bash
export MLIR_AIE_DIR=/home/wackyky/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=/home/wackyky/flm-toolchain/peano/llvm-aie
source /home/wackyky/flm-toolchain/mlir-aie/ironenv/bin/activate
source /home/wackyky/flm-toolchain/mlir-aie/utils/env_setup.sh /home/wackyky/flm-toolchain/mlir-aie/install /home/wackyky/flm-toolchain/peano/llvm-aie
set -euo pipefail

REPO=/mnt/d/AI/Raon/Raon-1-nano-npu
HERE="$REPO/kernels/raon_switches"
WORK="$HERE/build/work"
OUT="$HERE/build/out"
BUNDLE_XCLBINS="$REPO/build/bundle/xclbins"
LAUNCHLIB="$REPO/refs/FastFlowLM/flm-dev-kit/aie2p-launchlib/launchlib"
MM_DIR="$REPO/refs/FastFlowLM/flm-dev-kit/FLM_Xclbin/dequant_mm_bfp16_rtm2_glu_512x512x512"
MLA_DIR="$REPO/kernels/raon_mla_prefill"
DEC_DIR="$REPO/kernels/raon_decode_gemv"
JSON_INC="$REPO/refs/FastFlowLM/src/include"

CLANGXX="$PEANO_INSTALL_DIR/bin/clang++"
PEANO_FLAGS="-O2 -std=c++20 --target=aie2p-none-unknown-elf -Wno-parentheses -Wno-attributes -Wno-macro-redefined -DNDEBUG -DAIE_API_EMULATE_BFLOAT16_MMUL_WITH_BFP16 -DNPU2 -I $MLIR_AIE_DIR/install/include"
AIECC_BASE="--aie-generate-cdo --no-compile-host --no-xchesscc --no-xbridge"

rm -rf "$WORK" "$OUT"
mkdir -p "$WORK" "$OUT" "$BUNDLE_XCLBINS"

link_core_elfs() {
    local prj="$1/design.mlir.prj"
    for f in "$prj"/main_core_*.elf; do
        [ -e "$f" ] || continue
        local base
        base=$(basename "$f")
        ln -sf "$base" "$prj/${base#main_}"
    done
}

echo "=== [1/5] Building mm (dequant_mm_bfp16_rtm2_glu_512x512x512) ==="
mkdir -p "$WORK/mm"
for src in "$MM_DIR"/kernel/*.cc; do
    obj="$WORK/mm/$(basename "${src%.cc}").o"
    $CLANGXX $PEANO_FLAGS -I "$MM_DIR/kernel" -c "$src" -o "$obj"
done
(cd "$MM_DIR/iron" && python3 "$MM_DIR/iron/dequant_mm_aie.py") > "$WORK/mm/design.mlir"
(cd "$WORK/mm" && aiecc.py $AIECC_BASE --alloc-scheme=basic-sequential \
    --aie-generate-xclbin --xclbin-name=mm.xclbin \
    --aie-generate-txn --txn-name=mm_txn.mlir design.mlir)
link_core_elfs "$WORK/mm"
python3 "$MM_DIR/check_rtp.py" "$WORK/mm/design.mlir.prj"
python3 "$MM_DIR/check_memtile_bds.py" "$WORK/mm/design.mlir.prj"

echo "=== [2/5] Building mla (raon_mla_prefill) ==="
mkdir -p "$WORK/mla"
for src in "$MLA_DIR"/kernel/*.cc; do
    obj="$WORK/mla/$(basename "${src%.cc}").o"
    $CLANGXX $PEANO_FLAGS -I "$MLA_DIR/kernel" -c "$src" -o "$obj"
done
(cd "$MLA_DIR/iron" && python3 "$MLA_DIR/iron/raon_mla_prefill_aie.py") > "$WORK/mla/design.mlir"
(cd "$WORK/mla" && aiecc.py $AIECC_BASE \
    --aie-generate-xclbin --xclbin-name=mla.xclbin \
    --aie-generate-txn --txn-name=mla_txn.mlir design.mlir)
link_core_elfs "$WORK/mla"
RTP_HEX=$($PEANO_INSTALL_DIR/bin/llvm-nm "$WORK/mla/design.mlir.prj/core_0_2.elf" | awk '/ rtp_core_2_0$/ {print $1}')
echo "mla rtp_core_2_0 addr = 0x$RTP_HEX (expected offset 0x6800 == 26624)"
python3 -c "import sys; v=int('$RTP_HEX',16)&0xFFFF; assert v==26624, f'unexpected rtp_core_2_0 offset {v}'"

echo "=== [3/5] Building dec_q4k & dec_mla (Split-ELF Decode) ==="
mkdir -p "$WORK/dec_q4k" "$WORK/dec_mla"
$CLANGXX $PEANO_FLAGS -DRAON_DEC_Q4K_ONLY -I "$DEC_DIR/kernel" -c "$DEC_DIR/kernel/qmm.cc" -o "$WORK/dec_q4k/qmm.o"
(cd "$DEC_DIR/iron" && python3 "$DEC_DIR/iron/decode_gemv_aie.py") > "$WORK/dec_q4k/design.mlir"
(cd "$WORK/dec_q4k" && aiecc.py $AIECC_BASE \
    --aie-generate-xclbin --xclbin-name=dec_q4k.xclbin \
    --aie-generate-txn --txn-name=dec_q4k_txn.mlir design.mlir)
link_core_elfs "$WORK/dec_q4k"
echo "--- dec_q4k ELF sections ---"
readelf -S "$WORK/dec_q4k/design.mlir.prj/core_0_2.elf" | grep -E '\.(text|data|bss)'

$CLANGXX $PEANO_FLAGS -DRAON_DEC_MLA_ONLY -I "$DEC_DIR/kernel" -c "$DEC_DIR/kernel/qmm.cc" -o "$WORK/dec_mla/qmm.o"
cp "$WORK/dec_q4k/design.mlir" "$WORK/dec_mla/design.mlir"
(cd "$WORK/dec_mla" && aiecc.py $AIECC_BASE \
    --aie-generate-xclbin --xclbin-name=dec_mla.xclbin \
    --aie-generate-txn --txn-name=dec_mla_txn.mlir design.mlir)
link_core_elfs "$WORK/dec_mla"
echo "--- dec_mla ELF sections ---"
readelf -S "$WORK/dec_mla/design.mlir.prj/core_0_2.elf" | grep -E '\.(text|data|bss)'

echo "=== [4/5] Packaging with aie2p-launchlib make_package.py ==="
python3 "$LAUNCHLIB/tools/make_package.py" -o "$WORK/pkg_prefill" mm="$WORK/mm" mla="$WORK/mla"
python3 "$LAUNCHLIB/tools/make_package.py" -o "$WORK/pkg_decode" dec_q4k="$WORK/dec_q4k" dec_mla="$WORK/dec_mla"

echo "=== [5/5] Compiling make_raon_switches & generating control-packet switch blobs ==="
g++ -std=c++20 -O2 -Wall -Wextra -I "$LAUNCHLIB/include" -I "$JSON_INC" \
    "$HERE/make_raon_switches.cpp" -o "$WORK/make_raon_switches"

"$WORK/make_raon_switches" --package "$WORK/pkg_prefill" --out "$OUT/raon_prefill.switches" --mode prefill
"$WORK/make_raon_switches" --package "$WORK/pkg_decode"  --out "$OUT/raon_decode_split.switches" --mode decode
cp "$WORK/dec_q4k/dec_q4k.xclbin" "$OUT/raon_decode_q4k.xclbin"

cp "$OUT/raon_prefill.switches" "$OUT/raon_decode_split.switches" "$OUT/raon_decode_q4k.xclbin" "$BUNDLE_XCLBINS/"
ls -lh "$BUNDLE_XCLBINS"
