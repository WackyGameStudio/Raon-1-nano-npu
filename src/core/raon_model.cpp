#include "raon_model.hpp"
#include "avx512_math.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <stdexcept>

namespace raon {

namespace {

// 4x3 orthonormal Helmert basis Q (columns sum to 0, Q^T Q = I_3).
constexpr float kHelmertQ[4][3] = {
    { 0.7071067811865475f,  0.4082482904638630f,  0.2886751345948129f},
    {-0.7071067811865475f,  0.4082482904638630f,  0.2886751345948129f},
    { 0.0f,                -0.8164965809277260f,  0.2886751345948129f},
    { 0.0f,                 0.0f,                -0.8660254037844386f},
};

void decode_q8_row(const Q8RowMajorView& tbl, int32_t row_idx, float* out_f32) noexcept {
    if (row_idx < 0 || static_cast<size_t>(row_idx) >= tbl.rows) {
        std::memset(out_f32, 0, tbl.cols * sizeof(float));
        return;
    }
    const size_t groups = tbl.cols / kQ4nxGroup;
    const int8_t* q = tbl.q + static_cast<size_t>(row_idx) * tbl.cols;
    const float* s = tbl.scale + static_cast<size_t>(row_idx) * groups;
    for (size_t g = 0; g < groups; ++g) {
        float sg = 0.0f;
        std::memcpy(&sg, s + g, sizeof(float));
        const int8_t* qg = q + g * kQ4nxGroup;
        float* og = out_f32 + g * kQ4nxGroup;
        for (size_t i = 0; i < kQ4nxGroup; ++i) {
            og[i] = static_cast<float>(qg[i]) * sg;
        }
    }
}

void decode_q4_row(const Q4RowMajorView& tbl, int32_t row_idx, float* out_f32) noexcept {
    if (row_idx < 0 || static_cast<size_t>(row_idx) >= tbl.rows) {
        std::memset(out_f32, 0, tbl.cols * sizeof(float));
        return;
    }
    const size_t groups = tbl.cols / kQ4nxGroup;
    const uint8_t* q = tbl.q + static_cast<size_t>(row_idx) * (tbl.cols / 2);
    const bf16_t* s = tbl.scale + static_cast<size_t>(row_idx) * groups;
#if defined(__AVX512F__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m128i bias8 = _mm_set1_epi8(8);
#endif
    for (size_t g = 0; g < groups; ++g) {
        const float sg = bf16_to_f32(s[g]);
        const uint8_t* qg = q + g * (kQ4nxGroup / 2);
        float* og = out_f32 + g * kQ4nxGroup;
#if defined(__AVX512F__)
        const __m512 vscale = _mm512_set1_ps(sg);
        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qg));
        const __m128i lo_i8 = _mm_sub_epi8(_mm_and_si128(packed, mask0f), bias8);
        const __m128i hi_i8 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(packed, 4), mask0f), bias8);
        _mm512_storeu_ps(
            og, _mm512_mul_ps(vscale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8))));
        _mm512_storeu_ps(
            og + 16, _mm512_mul_ps(vscale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8))));
#else
        for (size_t i = 0; i < kQ4nxGroup / 2; ++i) {
            const uint8_t b = qg[i];
            og[i] = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * sg;
            og[i + 16] = static_cast<float>(static_cast<int>(b >> 4) - 8) * sg;
        }
#endif
    }
}

void decode_q8_row_to_bf16(const Q8RowMajorView& tbl, int32_t row_idx, bf16_t* out_bf16) noexcept {
    if (row_idx < 0 || static_cast<size_t>(row_idx) >= tbl.rows) {
        std::memset(out_bf16, 0, tbl.cols * sizeof(bf16_t));
        return;
    }
    const size_t groups = tbl.cols / kQ4nxGroup;
    const int8_t* q = tbl.q + static_cast<size_t>(row_idx) * tbl.cols;
    const float* s = tbl.scale + static_cast<size_t>(row_idx) * groups;
    for (size_t g = 0; g < groups; ++g) {
        float sg = 0.0f;
        std::memcpy(&sg, s + g, sizeof(float));
        const __m512 vscale = _mm512_set1_ps(sg);
        const int8_t* qg = q + g * kQ4nxGroup;
        bf16_t* og = out_bf16 + g * kQ4nxGroup;
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(og),
            pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(vscale, load_i8_16_as_f32_v(qg))));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(og + 16),
            pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(vscale, load_i8_16_as_f32_v(qg + 16))));
    }
}

size_t argmax_bf16_avx512(const bf16_t* logits, size_t n) noexcept {
    if (n == 0) return 0;
    size_t best_id = 0;
    float best_val = bf16_to_f32(logits[0]);
    size_t i = 0;
    if (n >= 16) {
        const __m512i idx_inc = _mm512_set1_epi32(16);
        __m512i best_idx_v = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        __m512 best_v = load_bf16_16_as_f32_v(logits);
        __m512i cur_idx_v = _mm512_add_epi32(best_idx_v, idx_inc);
        i = 16;
        for (; i + 16 <= n; i += 16) {
            const __m512 v = load_bf16_16_as_f32_v(logits + i);
            const __mmask16 gt = _mm512_cmp_ps_mask(v, best_v, _CMP_GT_OQ);
            if (gt) {
                best_v = _mm512_mask_mov_ps(best_v, gt, v);
                best_idx_v = _mm512_mask_mov_epi32(best_idx_v, gt, cur_idx_v);
            }
            cur_idx_v = _mm512_add_epi32(cur_idx_v, idx_inc);
        }
        alignas(64) float lane_v[16];
        alignas(64) int32_t lane_idx[16];
        _mm512_store_ps(lane_v, best_v);
        _mm512_store_si512(lane_idx, best_idx_v);
        best_val = lane_v[0];
        best_id = static_cast<size_t>(lane_idx[0]);
        for (size_t k = 1; k < 16; ++k) {
            const float vk = lane_v[k];
            const size_t ik = static_cast<size_t>(lane_idx[k]);
            if (vk > best_val || (vk == best_val && ik < best_id)) {
                best_val = vk;
                best_id = ik;
            }
        }
    }
    for (; i < n; ++i) {
        const float v = bf16_to_f32(logits[i]);
        if (v > best_val) {
            best_val = v;
            best_id = i;
        }
    }
    return best_id;
}

float eval_q4k_single_row_f32(
    const float* x_f32,
    const float* x_grp_sum,
    const Q4KView& w,
    size_t row_id) noexcept {
    const size_t p = row_id / kQ4nxRows;
    const size_t r = row_id % kQ4nxRows;
    const size_t r_byte = r >> 1;
    const size_t r_shift = (r & 1) * 4;
    const size_t q_blocks = w.q_blocks;

    double total = 0.0;
    for (size_t q = 0; q < q_blocks; ++q) {
        const uint8_t* blk = reinterpret_cast<const uint8_t*>(
            w.data + (p * q_blocks + q) * kQ4kBlockBytes);
        const uint8_t* s8_ptr = blk;
        const uint8_t* m8_ptr = blk + 256;
        const uint8_t* qb_ptr = blk + 512;
        const bf16_t* S_ptr = reinterpret_cast<const bf16_t*>(blk + 4608);
        const bf16_t* Mneg_ptr = reinterpret_cast<const bf16_t*>(blk + 4672);

        const float S = bf16_to_f32(S_ptr[r]);
        const float Mneg = bf16_to_f32(Mneg_ptr[r]);
        const float* x_sb = x_f32 + q * kQ4nxCols;
        const float* x_sum_sb = x_grp_sum + q * kQ4nxGroupsPerBlock;

        for (size_t g = 0; g < kQ4nxGroupsPerBlock; ++g) {
            const float* xg = x_sb + g * kQ4nxGroup;
            const uint8_t* qbg = qb_ptr + g * kQ4nxGroup * 16 + r_byte;
            float dot_g = 0.0f;
            for (size_t i = 0; i < kQ4nxGroup; ++i) {
                const uint8_t qv = (qbg[i * 16] >> r_shift) & 0x0F;
                dot_g += xg[i] * static_cast<float>(qv);
            }
            const float eff_s = S * static_cast<float>(s8_ptr[g * 32 + r]);
            const float eff_m = Mneg * static_cast<float>(m8_ptr[g * 32 + r]);
            total += static_cast<double>(eff_s) * static_cast<double>(dot_g) +
                     static_cast<double>(eff_m) * static_cast<double>(x_sum_sb[g]);
        }
    }
    return static_cast<float>(total);
}

inline void project_w_uv_gated_1tok(
    const float* attn_lat,
    const int8_t* uv_q,
    const float* uv_s,
    const bf16_t* gh,
    bf16_t* dst_ctx,
    size_t v_dim,
    size_t kv_lora) noexcept {
    const size_t uv_groups = kv_lora / kQ4nxGroup;
    if (v_dim <= 128 && (v_dim % 16) == 0) {
        alignas(64) float raw_ctx[128];
        for (size_t d = 0; d < v_dim; ++d) {
            const int8_t* uv_row_q = uv_q + d * kv_lora;
            const float* uv_row_s = uv_s + d * uv_groups;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            for (size_t g = 0; g < uv_groups; ++g) {
                const int8_t* qg = uv_row_q + g * kQ4nxGroup;
                const float* ag = attn_lat + g * kQ4nxGroup;
                const __m512 vsc = _mm512_set1_ps(uv_row_s[g]);
                const __m512 w0 = _mm512_mul_ps(load_i8_16_as_f32_v(qg), vsc);
                const __m512 w1 = _mm512_mul_ps(load_i8_16_as_f32_v(qg + 16), vsc);
                acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(ag), acc0);
                acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(ag + 16), acc1);
            }
            raw_ctx[d] = hsum_f32_v(_mm512_add_ps(acc0, acc1));
        }
        for (size_t d = 0; d < v_dim; d += 16) {
            const __m512 cv = round_f32_16_bf16_v(_mm512_load_ps(raw_ctx + d));
            const __m512 gv = round_f32_16_bf16_v(sigmoid_f32_avx512(load_bf16_16_as_f32_v(gh + d)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst_ctx + d),
                pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(cv, gv)));
        }
        return;
    }
    for (size_t d = 0; d < v_dim; ++d) {
        const int8_t* uv_row_q = uv_q + d * kv_lora;
        const float* uv_row_s = uv_s + d * uv_groups;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (size_t g = 0; g < uv_groups; ++g) {
            const int8_t* qg = uv_row_q + g * kQ4nxGroup;
            const float* ag = attn_lat + g * kQ4nxGroup;
            const __m512 vsc = _mm512_set1_ps(uv_row_s[g]);
            acc0 = _mm512_fmadd_ps(_mm512_mul_ps(load_i8_16_as_f32_v(qg), vsc), _mm512_loadu_ps(ag), acc0);
            acc1 = _mm512_fmadd_ps(_mm512_mul_ps(load_i8_16_as_f32_v(qg + 16), vsc), _mm512_loadu_ps(ag + 16), acc1);
        }
        const bf16_t ctx_bf16 = f32_to_bf16_rne(hsum_f32_v(_mm512_add_ps(acc0, acc1)));
        const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(gh[d])));
        dst_ctx[d] = f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
    }
}

inline void project_w_uv_gated_2tok(
    const float* al0,
    const float* al1,
    const int8_t* uv_q,
    const float* uv_s,
    const bf16_t* gh0,
    const bf16_t* gh1,
    bf16_t* dst0,
    bf16_t* dst1,
    size_t v_dim,
    size_t kv_lora) noexcept {
    const size_t uv_groups = kv_lora / kQ4nxGroup;
    if (v_dim <= 128 && (v_dim % 16) == 0) {
        alignas(64) float raw0[128], raw1[128];
        for (size_t d = 0; d < v_dim; ++d) {
            const int8_t* uv_row_q = uv_q + d * kv_lora;
            const float* uv_row_s = uv_s + d * uv_groups;
            __m512 a0_0 = _mm512_setzero_ps(), a0_1 = _mm512_setzero_ps();
            __m512 a1_0 = _mm512_setzero_ps(), a1_1 = _mm512_setzero_ps();
            for (size_t g = 0; g < uv_groups; ++g) {
                const int8_t* qg = uv_row_q + g * kQ4nxGroup;
                const float* ag0 = al0 + g * kQ4nxGroup;
                const float* ag1 = al1 + g * kQ4nxGroup;
                const __m512 vsc = _mm512_set1_ps(uv_row_s[g]);
                const __m512 w0 = _mm512_mul_ps(load_i8_16_as_f32_v(qg), vsc);
                const __m512 w1 = _mm512_mul_ps(load_i8_16_as_f32_v(qg + 16), vsc);
                a0_0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(ag0), a0_0);
                a0_1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(ag0 + 16), a0_1);
                a1_0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(ag1), a1_0);
                a1_1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(ag1 + 16), a1_1);
            }
            raw0[d] = hsum_f32_v(_mm512_add_ps(a0_0, a0_1));
            raw1[d] = hsum_f32_v(_mm512_add_ps(a1_0, a1_1));
        }
        for (size_t d = 0; d < v_dim; d += 16) {
            const __m512 c0 = round_f32_16_bf16_v(_mm512_load_ps(raw0 + d));
            const __m512 g0 = round_f32_16_bf16_v(sigmoid_f32_avx512(load_bf16_16_as_f32_v(gh0 + d)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst0 + d),
                pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(c0, g0)));
            const __m512 c1 = round_f32_16_bf16_v(_mm512_load_ps(raw1 + d));
            const __m512 g1 = round_f32_16_bf16_v(sigmoid_f32_avx512(load_bf16_16_as_f32_v(gh1 + d)));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst1 + d),
                pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(c1, g1)));
        }
        return;
    }
    project_w_uv_gated_1tok(al0, uv_q, uv_s, gh0, dst0, v_dim, kv_lora);
    project_w_uv_gated_1tok(al1, uv_q, uv_s, gh1, dst1, v_dim, kv_lora);
}

inline void pack_q_abs_pe_to_bf16_576(
    const float* qa_512,
    const float* qp_64,
    bf16_t* dst_576) noexcept {
    for (size_t r = 0; r < 512; r += 32) {
        const __m512 lo = _mm512_loadu_ps(qa_512 + r);
        const __m512 hi = _mm512_loadu_ps(qa_512 + r + 16);
        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>(dst_576 + r),
            pack_f32_32_to_bf16_rne_v(lo, hi));
    }
    for (size_t r = 0; r < 64; r += 32) {
        const __m512 lo = _mm512_loadu_ps(qp_64 + r);
        const __m512 hi = _mm512_loadu_ps(qp_64 + r + 16);
        _mm512_storeu_si512(
            reinterpret_cast<__m512i*>(dst_576 + 512 + r),
            pack_f32_32_to_bf16_rne_v(lo, hi));
    }
}

#if defined(_MSC_VER) || defined(__AVX512BF16__)
inline float dot_bf16_576_avx512bf16(const bf16_t* a, const bf16_t* b) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    for (size_t r = 0; r < 512; r += 64) {
        acc0 = dpbf16_32_v(acc0, a + r, b + r);
        acc1 = dpbf16_32_v(acc1, a + r + 32, b + r + 32);
    }
    acc0 = dpbf16_32_v(acc0, a + 512, b + 512);
    acc1 = dpbf16_32_v(acc1, a + 544, b + 544);
    return hsum_f32_v(_mm512_add_ps(acc0, acc1));
}
#endif

}  // namespace

RaonModel::RaonModel() : linear_(std::make_unique<CpuAvx512LinearExecutor>(pool_)) {}

RaonModel::~RaonModel() = default;

void RaonModel::load(const std::string& model_dir, uint32_t max_context_length) {
    const std::filesystem::path dir(model_dir);
    std::ifstream cfg_in(dir / "config.json");
    if (!cfg_in) {
        throw std::runtime_error("Cannot open config.json in " + model_dir);
    }
    const nlohmann::json cfg_json = nlohmann::json::parse(cfg_in);

    cfg_.hidden_size = cfg_json.value("hidden_size", 1536u);
    cfg_.intermediate_size = cfg_json.value("intermediate_size", 6144u);
    cfg_.num_hidden_layers = cfg_json.value("num_hidden_layers", 24u);
    cfg_.num_attention_heads = cfg_json.value("num_attention_heads", 32u);
    cfg_.vocab_size = cfg_json.value("vocab_size", 259840u);
    cfg_.max_position_embeddings = cfg_json.value("max_position_embeddings", 262144u);
    cfg_.rms_norm_eps = cfg_json.value("rms_norm_eps", 1e-6f);
    cfg_.mla_latent_norm_eps = cfg_json.value("mla_latent_norm_eps", 1e-6f);
    cfg_.raon_mhc_selector_eps = cfg_json.value("raon_mhc_selector_eps", 1e-5f);
    cfg_.raon_mhc_post_factor = cfg_json.value("raon_mhc_post_factor", 2.0f);
    cfg_.raon_mhc_streams = cfg_json.value("raon_mhc_streams", 4u);
    cfg_.q_lora_rank = cfg_json.value("q_lora_rank", 512u);
    cfg_.kv_lora_rank = cfg_json.value("kv_lora_rank", 512u);
    cfg_.qk_nope_head_dim = cfg_json.value("qk_nope_head_dim", 128u);
    cfg_.qk_rope_head_dim = cfg_json.value("qk_rope_head_dim", 64u);
    cfg_.v_head_dim = cfg_json.value("v_head_dim", 128u);
    cfg_.per_layer_embedding_dim = cfg_json.value("per_layer_embedding_dim", 256u);

    const auto& rda_cfg = cfg_json.at("rda_config");
    cfg_.rda_num_heads = rda_cfg.value("num_heads", 16u);
    cfg_.rda_head_dim = rda_cfg.value("head_dim", 128u);
    cfg_.rda_conv_kernel = rda_cfg.value("conv_kernel_size", 4u);
    cfg_.rda_gate_lower_bound = rda_cfg.value("gate_lower_bound", -5.0f);

    cfg_.is_rda_layer.assign(cfg_.num_hidden_layers, false);
    for (const auto& idx1 : rda_cfg.at("rda_layers")) {
        const size_t idx0 = idx1.get<size_t>() - 1;
        if (idx0 < cfg_.is_rda_layer.size()) {
            cfg_.is_rda_layer[idx0] = true;
        }
    }

    q4nx_.open((dir / "model.q4nx").string());

    embed_tokens_ = q4nx_.get_q8_rowmajor("model.embed_tokens.weight");
    const std::string ple_quant = q4nx_.metadata("ple_quant", "q8_0");
    ple_table_is_q4_ = (ple_quant == "q4_0");
    if (ple_table_is_q4_) {
        ple_table_q4_ = q4nx_.get_q4_rowmajor("model.per_layer_inputs.table");
    } else {
        ple_table_ = q4nx_.get_q8_rowmajor("model.per_layer_inputs.table");
    }
    ple_emb_proj_ = q4nx_.get_q4k("model.per_layer_inputs.embedding_projection");
    ple_proj_norm_ = q4nx_.get_bf16("model.per_layer_inputs.projection_norm.weight");
    final_norm_ = q4nx_.get_bf16("model.norm.weight");

    const std::string lm_quant = q4nx_.metadata("lm_head_quant", "q8_0");
    lm_head_is_q8_ = (lm_quant == "q8_0");
    if (lm_head_is_q8_) {
        lm_head_q8_ = q4nx_.get_q8_npu("lm_head.weight");
    } else {
        lm_head_q4k_ = q4nx_.get_q4k("lm_head.weight");
    }

    auto load_mhc = [&](const std::string& sp, MhcWeights& dst) {
        dst.phi = q4nx_.get_q8_rowmajor(sp + "phi");
        dst.alpha_pre = q4nx_.get_fp32(sp + "alpha_pre").data[0];
        dst.alpha_post = q4nx_.get_fp32(sp + "alpha_post").data[0];
        std::memcpy(dst.b_pre, q4nx_.get_fp32(sp + "b_pre").data, sizeof(dst.b_pre));
        std::memcpy(dst.b_post, q4nx_.get_fp32(sp + "b_post").data, sizeof(dst.b_post));
        dst.alpha_z = q4nx_.get_fp32(sp + "res.alpha_z").data[0];
        std::memcpy(dst.b_z, q4nx_.get_fp32(sp + "res.b_z").data, sizeof(dst.b_z));
        dst.eta = q4nx_.get_fp32(sp + "res.eta").data[0];
    };

    auto load_mla_block = [&](const std::string& p, LayerWeights& lw, int cache_slot) {
        const std::string sa = p + "self_attn.";
        lw.is_rda = false;
        lw.mla_cache_idx = cache_slot;
        lw.mla.qkv_a_g_proj = q4nx_.get_q4k(sa + "qkv_a_g_proj.weight");
        lw.mla.q_b_proj = q4nx_.get_q4k(sa + "q_b_proj.weight");
        lw.mla.kv_b_proj = q4nx_.get_q4k(sa + "kv_b_proj.weight");
        lw.mla.o_proj = q4nx_.get_q4k(sa + "o_proj.weight");
        lw.mla.w_uk = q4nx_.get_q8_rowmajor(sa + "w_uk");
        lw.mla.w_uv = q4nx_.get_q8_rowmajor(sa + "w_uv");
        lw.mla.q_a_norm = q4nx_.get_bf16(sa + "q_a_layernorm.weight");
        lw.mla.kv_a_norm = q4nx_.get_bf16(sa + "kv_a_layernorm.weight");
    };

    layers_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    int rda_idx = 0;
    int mla_idx = 0;

    for (uint32_t L = 0; L < cfg_.num_hidden_layers; ++L) {
        auto& lw = layers_[L];
        const std::string p = "model.layers." + std::to_string(L) + ".";
        lw.is_rda = cfg_.is_rda_layer[L];
        lw.input_norm = q4nx_.get_bf16(p + "input_layernorm.weight");
        lw.post_attn_norm = q4nx_.get_bf16(p + "post_attention_layernorm.weight");
        load_mhc(p + "self_attn_raon_mhc.", lw.attn_mhc);
        load_mhc(p + "mlp_raon_mhc.", lw.mlp_mhc);

        lw.mlp_gate_up = q4nx_.get_q4k(p + "mlp.gate_up_proj.weight");
        lw.mlp_down = q4nx_.get_q4k(p + "mlp.down_proj.weight");

        lw.ple_gate = q4nx_.get_q8_rowmajor(p + "per_layer_input_gate.gate");
        lw.ple_proj = q4nx_.get_q8_rowmajor(p + "per_layer_input_gate.projection");
        lw.ple_out_norm = q4nx_.get_bf16(p + "per_layer_input_gate.output_norm.weight");

        const std::string sa = p + "self_attn.";
        if (lw.is_rda) {
            lw.rda_state_idx = rda_idx++;
            lw.rda.qkvgf_a_proj = q4nx_.get_q4k(sa + "qkvgf_a_proj.weight");
            lw.rda.o_proj = q4nx_.get_q4k(sa + "o_proj.weight");
            lw.rda.f_b_proj = q4nx_.get_q8_rowmajor(sa + "f_b_proj.weight");
            lw.rda.b_w_proj = q4nx_.get_bf16(sa + "b_w_proj.weight");
            lw.rda.q_conv1d = q4nx_.get_bf16(sa + "q_conv1d.weight");
            lw.rda.k_conv1d = q4nx_.get_bf16(sa + "k_conv1d.weight");
            lw.rda.v_conv1d = q4nx_.get_bf16(sa + "v_conv1d.weight");
            lw.rda.A_log = q4nx_.get_fp32(sa + "A_log").data;
            lw.rda.dt_bias = q4nx_.get_fp32(sa + "dt_bias").data;
            lw.rda.o_norm = q4nx_.get_bf16(sa + "o_norm.weight");
        } else {
            load_mla_block(p, lw, mla_idx++);
        }
    }

    const std::string mtp_prefix = "model.layers." + std::to_string(cfg_.num_hidden_layers) + ".";
    has_mtp_ = q4nx_.has(mtp_prefix + "eh_proj.weight");
    if (const char* env_mtp = std::getenv("RAON_MTP")) {
        mtp_enabled_ = (std::atoi(env_mtp) != 0);
    } else {
        mtp_enabled_ = has_mtp_;
    }
    pl_ngram_ = 4;
    if (const char* env_pl = std::getenv("RAON_PL_NGRAM")) {
        char* end = nullptr;
        const unsigned long parsed_pl = std::strtoul(env_pl, &end, 10);
        if (end != env_pl) {
            if (parsed_pl == 0) {
                pl_ngram_ = 0;
            } else {
                pl_ngram_ = std::clamp<size_t>(static_cast<size_t>(parsed_pl), 2u, 8u);
            }
        }
    }
    if (has_mtp_) {
        mtp_.enorm = q4nx_.get_bf16(mtp_prefix + "enorm.weight");
        mtp_.hnorm = q4nx_.get_bf16(mtp_prefix + "hnorm.weight");
        mtp_.eh_proj = q4nx_.get_q4k(mtp_prefix + "eh_proj.weight");
        mtp_.shared_head_norm = q4nx_.get_bf16(mtp_prefix + "shared_head.norm.weight");
        auto& mb = mtp_.block;
        mb = LayerWeights{};
        mb.input_norm = q4nx_.get_bf16(mtp_prefix + "input_layernorm.weight");
        mb.post_attn_norm = q4nx_.get_bf16(mtp_prefix + "post_attention_layernorm.weight");
        load_mhc(mtp_prefix + "self_attn_raon_mhc.", mb.attn_mhc);
        load_mhc(mtp_prefix + "mlp_raon_mhc.", mb.mlp_mhc);
        mb.mlp_gate_up = q4nx_.get_q4k(mtp_prefix + "mlp.gate_up_proj.weight");
        mb.mlp_down = q4nx_.get_q4k(mtp_prefix + "mlp.down_proj.weight");
        load_mla_block(mtp_prefix, mb, mla_idx++);
    }

    const size_t rda_proj = cfg_.rda_num_heads * cfg_.rda_head_dim;  // 2048
    const size_t rda_state_per_layer = cfg_.rda_num_heads * cfg_.rda_head_dim * cfg_.rda_head_dim;
    const size_t conv_per_layer = 3 * rda_proj * (cfg_.rda_conv_kernel - 1);
    conv_states_.assign(static_cast<size_t>(rda_idx) * conv_per_layer, 0.0f);
    rda_states_.assign(static_cast<size_t>(rda_idx) * rda_state_per_layer, 0.0f);
    if (has_mtp_) {
        conv_states_shadow_.assign(conv_states_.size(), 0.0f);
        rda_states_shadow_.assign(rda_states_.size(), 0.0f);
    } else {
        conv_states_shadow_.clear();
        rda_states_shadow_.clear();
    }

    max_ctx_len_ = std::min(max_context_length, cfg_.max_position_embeddings);
    const size_t latent_width = cfg_.kv_lora_rank + cfg_.qk_rope_head_dim;  // 576
    mla_latent_cache_.resize(static_cast<size_t>(mla_idx));
    for (auto& buf : mla_latent_cache_) {
        buf.assign(static_cast<size_t>(max_ctx_len_) * latent_width, 0);
    }
    mla_kv_dirty_from_.assign(static_cast<size_t>(mla_idx), 0);

    // Allocate reusable scratch buffers
    const size_t H = cfg_.hidden_size;
    const size_t S = cfg_.raon_mhc_streams;
    logits_buf_.resize(cfg_.vocab_size);
    stream_buf_.resize(S * H);
    stream_next_buf_.resize(S * H);
    branch_in_buf_.resize(H);
    branch_out_buf_.resize(H);
    embed_buf_.resize(H);
    ple_proj_buf_.resize(cfg_.num_hidden_layers * cfg_.per_layer_embedding_dim);
    ple_per_layer_buf_.resize(cfg_.num_hidden_layers * cfg_.per_layer_embedding_dim);
    rda_in_proj_buf_.resize(8320);
    rda_q_buf_.resize(rda_proj);
    rda_k_buf_.resize(rda_proj);
    rda_v_buf_.resize(rda_proj);
    rda_out_buf_.resize(rda_proj);
    rda_decay_buf_.resize(rda_proj);
    rda_bw_buf_.resize(32);
    mla_in_proj_buf_.resize(5248);
    mla_q_lat_buf_.resize(cfg_.q_lora_rank);
    mla_q_buf_.resize(cfg_.num_attention_heads * (cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim));
    mla_ctx_buf_.resize(cfg_.num_attention_heads * cfg_.v_head_dim);
    mlp_gate_up_buf_.resize(2 * cfg_.intermediate_size);
    mlp_act_buf_.resize(cfg_.intermediate_size);
    mhc_phi_buf_.resize(17);
    mhc_flat_buf_.resize(S * H);
    ple_mean_buf_.resize(H);
    ple_gated_buf_.resize(cfg_.per_layer_embedding_dim);
    ple_delta_raw_buf_.resize(H);
    ple_delta_bf16_buf_.resize(H);
    mla_step_q_full_buf_.resize(cfg_.num_attention_heads * latent_width);
    mla_step_attn_lat_buf_.resize(cfg_.num_attention_heads * cfg_.kv_lora_rank);
    last_hidden_buf_.assign(H, 0);

    if (has_mtp_) {
        spec_.prev_hidden.assign(H, 0);
        spec_.shadow_hidden.assign(H, 0);
        spec_.shadow_stream.assign(S * H, 0);
        spec_.shadow_logits.assign(cfg_.vocab_size, 0);
        mtp_logits_buf_.resize(cfg_.vocab_size);
        mtp_embed_buf_.resize(H);
        mtp_eh_in_buf_.resize(2 * H);
        mtp_stream_buf_.resize(S * H);
        mtp_stream_next_buf_.resize(S * H);

        m2_embed_buf_.resize(2 * H);
        m2_ple_proj_buf_.resize(2 * cfg_.num_hidden_layers * cfg_.per_layer_embedding_dim);
        m2_ple_per_layer_buf_.resize(2 * cfg_.num_hidden_layers * cfg_.per_layer_embedding_dim);
        m2_stream_buf_.resize(2 * S * H);
        m2_stream_next_buf_.resize(2 * S * H);
        m2_branch_in_buf_.resize(2 * H);
        m2_branch_out_buf_.resize(2 * H);
        m2_rda_in_proj_buf_.resize(2 * 8320);
        m2_rda_out_buf_.resize(2 * rda_proj);
        m2_mla_in_proj_buf_.resize(2 * 5248);
        m2_mla_q_lat_buf_.resize(2 * cfg_.q_lora_rank);
        m2_mla_q_buf_.resize(2 * cfg_.num_attention_heads * (cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim));
        m2_mla_ctx_buf_.resize(2 * cfg_.num_attention_heads * cfg_.v_head_dim);
        m2_mlp_gate_up_buf_.resize(2 * 2 * cfg_.intermediate_size);
        m2_mlp_act_buf_.resize(2 * cfg_.intermediate_size);
        m2_normed_buf_.resize(2 * H);
        m2_mla_attn_lat_buf_.resize(2 * cfg_.num_attention_heads * cfg_.kv_lora_rank);
        m2_mla_q_abs_buf_.resize(2 * cfg_.num_attention_heads * latent_width);
        m2_mhc_flat_buf_.resize(2 * S * H);
        m2_mhc_phi_buf_.resize(2 * 17);
        m2_rda_fa_buf_.resize(2 * cfg_.rda_decay_rank);
        m2_rda_decay_buf_.resize(2 * rda_proj);
        m2_rda_bw_buf_.resize(2 * 2 * cfg_.rda_num_heads);
        m2_ple_mean_buf_.resize(2 * H);
        m2_ple_gated_buf_.resize(2 * cfg_.per_layer_embedding_dim);
        m2_ple_delta_raw_buf_.resize(2 * H);
    }

    prefill_scratch_.cap_t = 0;
    prefix_cache_.clear();
    prefix_cache_.reset_stats();
    active_tokens_.clear();
    mla_resident_tokens_.clear();
    init_mtp_shortlist();
    clear_context();
    loaded_ = true;
    prepare_weights_for_executor();
}

void RaonModel::set_use_wy_rda(bool enable) {
    if (use_wy_rda_ != enable) {
        use_wy_rda_ = enable;
        clear_prefix_cache();
    }
}

void RaonModel::set_use_unabsorbed_mla(bool enable) {
    if (use_unabsorbed_mla_ != enable) {
        use_unabsorbed_mla_ = enable;
        clear_prefix_cache();
    }
}

void RaonModel::clear_prefix_cache() {
    prefix_cache_.clear();
}

void RaonModel::set_prefix_cache_budget_bytes(size_t bytes) {
    prefix_cache_.set_budget_bytes(bytes);
}

void RaonModel::set_prefix_cache_stride_tokens(size_t stride) noexcept {
    prefix_cache_.set_stride_tokens(stride);
}

void RaonModel::set_prefix_cache_min_tokens(size_t min_tokens) noexcept {
    prefix_cache_.set_min_tokens(min_tokens);
}

void RaonModel::reset_prefix_cache_stats() noexcept {
    prefix_cache_.reset_stats();
}

PrefixCacheStats RaonModel::prefix_cache_stats() const noexcept {
    return prefix_cache_.stats();
}

void RaonModel::ensure_prefill_scratch(size_t max_t) {
    if (max_t <= prefill_scratch_.cap_t) {
        return;
    }
    const size_t H = cfg_.hidden_size;
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t S = cfg_.raon_mhc_streams;
    const size_t rda_proj = cfg_.rda_num_heads * cfg_.rda_head_dim;
    const size_t rda_in_dim = 4 * rda_proj + cfg_.rda_decay_rank;
    const size_t q_lora = cfg_.q_lora_rank;
    const size_t mla_in_dim = mla_in_proj_buf_.size();
    const size_t mla_q_dim = cfg_.num_attention_heads * (cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim);
    const size_t mla_ctx_dim = cfg_.num_attention_heads * cfg_.v_head_dim;

    prefill_scratch_.embed_batch.resize(max_t * H);
    prefill_scratch_.ple_proj_batch.resize(max_t * L_tot * ple);
    prefill_scratch_.ple_per_layer_batch.resize(max_t * L_tot * ple);
    prefill_scratch_.stream_batch.resize(max_t * S * H);
    prefill_scratch_.stream_next_batch.resize(max_t * S * H);
    prefill_scratch_.branch_in_batch.resize(max_t * H);
    prefill_scratch_.branch_out_batch.resize(max_t * H);
    prefill_scratch_.rda_in_batch.resize(max_t * rda_in_dim);
    prefill_scratch_.rda_out_batch.resize(max_t * rda_proj);
    prefill_scratch_.mla_in_batch.resize(max_t * mla_in_dim);
    prefill_scratch_.mla_q_lat_batch.resize(max_t * q_lora);
    prefill_scratch_.mla_q_batch.resize(max_t * mla_q_dim);
    prefill_scratch_.mla_ctx_batch.resize(max_t * mla_ctx_dim);
    prefill_scratch_.mlp_gate_up_batch.resize(max_t * 2 * I);
    prefill_scratch_.mlp_act_batch.resize(max_t * I);
    prefill_scratch_.mhc_flat_batch.resize(max_t * S * H);
    prefill_scratch_.mhc_phi_batch.resize(max_t * 17);
    prefill_scratch_.h_pre_batch.resize(max_t * 4);
    prefill_scratch_.h_post_batch.resize(max_t * 4);
    prefill_scratch_.h_res_batch.resize(max_t * 16);
    prefill_scratch_.ple_mean_batch.resize(max_t * H);
    prefill_scratch_.ple_gated_batch.resize(max_t * ple);
    prefill_scratch_.ple_delta_raw_batch.resize(max_t * H);
    prefill_scratch_.cap_t = max_t;
}

void RaonModel::reset_profile() noexcept {
    profile_ = RaonProfileStats{};
    if (linear_) {
        linear_->reset_npu_timing();
    }
}

RaonModel::RaonProfileStats RaonModel::profile_stats() const noexcept {
    RaonProfileStats out = profile_;
    if (linear_) {
        out.npu = linear_->npu_timing_stats();
    }
    return out;
}

void RaonModel::set_linear_executor(std::unique_ptr<ILinearExecutor> executor) {
    if (!executor) {
        throw std::invalid_argument("set_linear_executor requires non-null executor");
    }
    linear_ = std::move(executor);
    clear_prefix_cache();
    mla_resident_tokens_.clear();
    std::fill(mla_kv_dirty_from_.begin(), mla_kv_dirty_from_.end(), 0);
    linear_->invalidate_mla_decode_kv();
    if (loaded_) {
        prepare_weights_for_executor();
    }
}

void RaonModel::prepare_weights_for_executor() {
    if (!linear_ || !loaded_) return;
    linear_->prepare_q4k_weight(ple_emb_proj_);
    if (lm_head_is_q8_) {
        linear_->prepare_q8_npu_weight(lm_head_q8_);
    } else {
        linear_->prepare_q4k_weight(lm_head_q4k_);
    }
    const bool fused_glu = linear_->supports_fused_swiglu();
    const bool fused_dec_mlp = linear_->supports_fused_decode_mlp();
    for (const auto& lw : layers_) {
        if (fused_glu) {
            linear_->prepare_q4k_swiglu_weight(lw.mlp_gate_up);
        } else {
            linear_->prepare_q4k_weight(lw.mlp_gate_up);
        }
        linear_->prepare_q4k_weight(lw.mlp_down);
        if (fused_dec_mlp) {
            linear_->prepare_q4k_decode_mlp(lw.mlp_gate_up, lw.mlp_down);
        }
        if (lw.is_rda) {
            linear_->prepare_q4k_weight(lw.rda.qkvgf_a_proj);
            linear_->prepare_q4k_weight(lw.rda.o_proj);
        } else {
            linear_->prepare_q4k_weight(lw.mla.qkv_a_g_proj);
            linear_->prepare_q4k_weight(lw.mla.q_b_proj);
            linear_->prepare_q4k_weight(lw.mla.kv_b_proj);
            linear_->prepare_q4k_weight(lw.mla.o_proj);
        }
    }
    if (has_mtp_) {
        if (!lm_head_is_q8_ && mtp_shortlist_q4k_.data) {
            linear_->prepare_q4k_decode_only_weight(mtp_shortlist_q4k_);
        }
        const auto& mb = mtp_.block;
        linear_->prepare_q4k_weight(mtp_.eh_proj);
        linear_->prepare_q4k_weight(mb.mla.qkv_a_g_proj);
        linear_->prepare_q4k_weight(mb.mla.q_b_proj);
        linear_->prepare_q4k_weight(mb.mla.kv_b_proj);
        linear_->prepare_q4k_weight(mb.mla.o_proj);
        if (fused_glu) {
            linear_->prepare_q4k_swiglu_weight(mb.mlp_gate_up);
        } else {
            linear_->prepare_q4k_weight(mb.mlp_gate_up);
        }
        linear_->prepare_q4k_weight(mb.mlp_down);
        if (fused_dec_mlp) {
            linear_->prepare_q4k_decode_mlp(mb.mlp_gate_up, mb.mlp_down);
        }
    }
}

void RaonModel::clear_context() {
    spec_.valid = false;
    if (loaded_ && prefix_cache_.enabled() && current_ctx_len_ > 0 &&
        active_tokens_.size() == static_cast<size_t>(current_ctx_len_) &&
        active_tokens_.size() >= prefix_cache_.min_tokens()) {
        const size_t stream_elems = cfg_.raon_mhc_streams * cfg_.hidden_size;
        prefix_cache_.insert(
            active_tokens_.data(),
            active_tokens_.size(),
            conv_states_,
            rda_states_,
            mla_latent_cache_,
            cfg_.kv_lora_rank + cfg_.qk_rope_head_dim,
            (stream_buf_.size() == stream_elems) ? stream_buf_.data() : nullptr,
            stream_elems,
            last_step_has_logits_ ? logits_buf_.data() : nullptr,
            cfg_.vocab_size);
    }
    current_ctx_len_ = 0;
    active_tokens_.clear();
    reset_mtp_ctx_extras();
    last_step_has_logits_ = false;
    std::fill(last_hidden_buf_.begin(), last_hidden_buf_.end(), 0);
    std::fill(conv_states_.begin(), conv_states_.end(), 0.0f);
    std::fill(rda_states_.begin(), rda_states_.end(), 0.0f);
    snapshot_.valid = false;
    // Note: mla_latent_cache_ and mla_resident_tokens_ are intentionally retained
    // so prefix restoration skips copying unchanged ancestor MLA KV blocks.
}

void RaonModel::set_context_length(int32_t context_length) {
    spec_.valid = false;
    if (context_length <= 0) {
        clear_context();
        return;
    }
    if (context_length > current_ctx_len_) {
        throw std::invalid_argument("Cannot extend context length without computing tokens");
    }
    if (context_length < current_ctx_len_) {
        if (snapshot_.valid && snapshot_.ctx_len == context_length) {
            restore();
        } else {
            throw std::invalid_argument(
                "Truncating hybrid RDA+MLA context requires matching checkpoint() snapshot");
        }
    }
}

void RaonModel::update_max_length(uint32_t max_length) {
    const uint32_t clamped = std::min(max_length, cfg_.max_position_embeddings);
    if (clamped <= max_ctx_len_) return;
    const size_t latent_width = cfg_.kv_lora_rank + cfg_.qk_rope_head_dim;
    for (auto& buf : mla_latent_cache_) {
        buf.resize(static_cast<size_t>(clamped) * latent_width, 0);
    }
    max_ctx_len_ = clamped;
}

int32_t RaonModel::checkpoint() {
    spec_.valid = false;
    snapshot_.valid = true;
    snapshot_.ctx_len = current_ctx_len_;
    snapshot_.conv_states = conv_states_;
    snapshot_.rda_states = rda_states_;
    snapshot_.active_tokens = active_tokens_;
    snapshot_.last_hidden = last_hidden_buf_;
    return current_ctx_len_;
}

int32_t RaonModel::restore() {
    if (!snapshot_.valid) {
        throw std::runtime_error("restore() called before checkpoint()");
    }
    spec_.valid = false;
    current_ctx_len_ = snapshot_.ctx_len;
    std::copy(snapshot_.conv_states.begin(), snapshot_.conv_states.end(), conv_states_.begin());
    std::copy(snapshot_.rda_states.begin(), snapshot_.rda_states.end(), rda_states_.begin());
    active_tokens_ = snapshot_.active_tokens;
    reset_mtp_ctx_extras();
    if (snapshot_.last_hidden.size() == last_hidden_buf_.size()) {
        std::copy(snapshot_.last_hidden.begin(), snapshot_.last_hidden.end(), last_hidden_buf_.begin());
    }
    mla_resident_tokens_ = active_tokens_;
    const size_t restored_len = static_cast<size_t>(current_ctx_len_);
    for (auto& d : mla_kv_dirty_from_) {
        d = std::min(d, restored_len);
    }
    last_step_has_logits_ = false;
    return current_ctx_len_;
}

namespace {

void mhc_solve_token_params(
    const float* phi_scaled,
    float alpha_pre,
    float alpha_post,
    const float* b_pre,
    const float* b_post,
    float alpha_z,
    const float* b_z,
    float eta,
    float mhc_post_factor,
    float* h_pre_out,
    float* h_post_out,
    float* h_res_out) noexcept {
    for (size_t i = 0; i < 4; ++i) {
        h_pre_out[i] = sigmoid_f32(alpha_pre * phi_scaled[i] + b_pre[i]);
        h_post_out[i] = mhc_post_factor * sigmoid_f32(alpha_post * phi_scaled[4 + i] + b_post[i]);
    }

    float Z[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const int idx = r * 3 + c;
            Z[r][c] = alpha_z * phi_scaled[8 + idx] + b_z[idx];
        }
    }

    // E = Q @ Z @ Q^T
    float QZ[4][3]{};
    for (int i = 0; i < 4; ++i) {
        for (int k = 0; k < 3; ++k) {
            float acc = 0.0f;
            for (int m = 0; m < 3; ++m) {
                acc += kHelmertQ[i][m] * Z[m][k];
            }
            QZ[i][k] = acc;
        }
    }
    float E[4][4]{};
    float B[4][4]{};
    float rho = 0.0f;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 3; ++k) {
                acc += QZ[i][k] * kHelmertQ[j][k];
            }
            E[i][j] = acc;
            B[i][j] = (i == j) ? 0.625f : 0.125f;
            rho = std::max(rho, -E[i][j] / B[i][j]);
        }
    }

    const float gamma = sigmoid_f32(eta);
    const float inv_one_plus_rho = 1.0f / (1.0f + rho);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const float phi = B[i][j] + E[i][j] * inv_one_plus_rho;
            const float eye = (i == j) ? 1.0f : 0.0f;
            h_res_out[i * 4 + j] = (1.0f - gamma) * eye + gamma * phi;
        }
    }
}

void mhc_aggregate_token(
    const bf16_t* stream_bf16,
    size_t H,
    const float* h_pre,
    bf16_t* branch_in) noexcept {
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;
    const __m512 w0 = _mm512_set1_ps(h_pre[0]);
    const __m512 w1 = _mm512_set1_ps(h_pre[1]);
    const __m512 w2 = _mm512_set1_ps(h_pre[2]);
    const __m512 w3 = _mm512_set1_ps(h_pre[3]);
    size_t d = 0;
    for (; d + 16 <= H; d += 16) {
        __m512 sum = _mm512_mul_ps(w0, load_bf16_16_as_f32_v(s0 + d));
        sum = _mm512_fmadd_ps(w1, load_bf16_16_as_f32_v(s1 + d), sum);
        sum = _mm512_fmadd_ps(w2, load_bf16_16_as_f32_v(s2 + d), sum);
        sum = _mm512_fmadd_ps(w3, load_bf16_16_as_f32_v(s3 + d), sum);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(branch_in + d), pack_f32_16_to_bf16_rne_v(sum));
    }
    for (; d < H; ++d) {
        const float sum = h_pre[0] * bf16_to_f32(s0[d]) + h_pre[1] * bf16_to_f32(s1[d]) +
                          h_pre[2] * bf16_to_f32(s2[d]) + h_pre[3] * bf16_to_f32(s3[d]);
        branch_in[d] = f32_to_bf16_rne(sum);
    }
}

void mhc_mix_token(
    const bf16_t* stream_bf16,
    size_t H,
    const bf16_t* branch_out,
    const float* h_post,
    const float* h_res,
    bf16_t* stream_out) noexcept {
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;

    size_t d = 0;
    for (; d + 16 <= H; d += 16) {
        const __m512 v0 = load_bf16_16_as_f32_v(s0 + d);
        const __m512 v1 = load_bf16_16_as_f32_v(s1 + d);
        const __m512 v2 = load_bf16_16_as_f32_v(s2 + d);
        const __m512 v3 = load_bf16_16_as_f32_v(s3 + d);
        const __m512 bo = load_bf16_16_as_f32_v(branch_out + d);
        for (size_t i = 0; i < 4; ++i) {
            const float* hr = h_res + i * 4;
            __m512 acc = _mm512_mul_ps(_mm512_set1_ps(h_post[i]), bo);
            acc = _mm512_fmadd_ps(_mm512_set1_ps(hr[0]), v0, acc);
            acc = _mm512_fmadd_ps(_mm512_set1_ps(hr[1]), v1, acc);
            acc = _mm512_fmadd_ps(_mm512_set1_ps(hr[2]), v2, acc);
            acc = _mm512_fmadd_ps(_mm512_set1_ps(hr[3]), v3, acc);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(stream_out + i * H + d), pack_f32_16_to_bf16_rne_v(acc));
        }
    }
    for (; d < H; ++d) {
        const float v0 = bf16_to_f32(s0[d]);
        const float v1 = bf16_to_f32(s1[d]);
        const float v2 = bf16_to_f32(s2[d]);
        const float v3 = bf16_to_f32(s3[d]);
        const float bo = bf16_to_f32(branch_out[d]);
        for (size_t i = 0; i < 4; ++i) {
            const float* hr = h_res + i * 4;
            const float mixed = hr[0] * v0 + hr[1] * v1 + hr[2] * v2 + hr[3] * v3;
            stream_out[i * H + d] = f32_to_bf16_rne(mixed + h_post[i] * bo);
        }
    }
}

}  // namespace

void RaonModel::run_mhc_route(
    const bf16_t* stream_bf16,
    const MhcWeights& w,
    float* h_pre_out,
    float* h_post_out,
    float* h_res_out) {
    const size_t flat_dim = cfg_.raon_mhc_streams * cfg_.hidden_size;  // 6144
    float* flat_f32 = mhc_flat_buf_.data();
    double sum_sq = 0.0;
    for (size_t i = 0; i < flat_dim; ++i) {
        const float v = bf16_to_f32(stream_bf16[i]);
        flat_f32[i] = v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(flat_dim)) + cfg_.raon_mhc_selector_eps);

    linear_->linear_q8_rowmajor_f32(flat_f32, w.phi, mhc_phi_buf_.data(), 1);
    for (size_t i = 0; i < 17; ++i) {
        mhc_phi_buf_[i] *= inv;
    }
    mhc_solve_token_params(
        mhc_phi_buf_.data(), w.alpha_pre, w.alpha_post, w.b_pre, w.b_post,
        w.alpha_z, w.b_z, w.eta, cfg_.raon_mhc_post_factor, h_pre_out, h_post_out, h_res_out);
}

void RaonModel::run_mhc_aggregate(
    const bf16_t* stream_bf16,
    const float* h_pre,
    bf16_t* branch_in) {
    mhc_aggregate_token(stream_bf16, cfg_.hidden_size, h_pre, branch_in);
}

void RaonModel::run_mhc_mix(
    const bf16_t* stream_bf16,
    const bf16_t* branch_out,
    const float* h_post,
    const float* h_res,
    bf16_t* stream_out) {
    mhc_mix_token(stream_bf16, cfg_.hidden_size, branch_out, h_post, h_res, stream_out);
}

void RaonModel::run_mhc_route_batch(
    const bf16_t* stream_batch,
    size_t T,
    const MhcWeights& w,
    float* mhc_flat_batch,
    float* mhc_phi_batch,
    float* h_pre_batch,
    float* h_post_batch,
    float* h_res_batch) {
    const size_t flat_dim = cfg_.raon_mhc_streams * cfg_.hidden_size;  // 6144
    const float eps = cfg_.raon_mhc_selector_eps;
    const float post_factor = cfg_.raon_mhc_post_factor;
    constexpr size_t kMhcTile = 64;

    // Tile across T so mhc_flat_batch[0..64*6144] (~1.5 MB) stays hot in L2/L3 across Steps 1-2.
    for (size_t t0 = 0; t0 < T; t0 += kMhcTile) {
        const size_t chunk = std::min<size_t>(kMhcTile, T - t0);
        const size_t c_grain = std::max<size_t>(1, chunk / (pool_.num_threads() * 2));

        // Step 1: Convert & RMS-normalize flat stream chunk (inv folded into mhc_flat_batch)
        auto step1_range = [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                const bf16_t* src = stream_batch + (t0 + t) * flat_dim;
                float* dst = mhc_flat_batch + t * flat_dim;
                __m512 sq = _mm512_setzero_ps();
                for (size_t i = 0; i < flat_dim; i += 16) {
                    const __m512 v = load_bf16_16_as_f32_v(src + i);
                    _mm512_storeu_ps(dst + i, v);
                    sq = _mm512_fmadd_ps(v, v, sq);
                }
                const float inv = 1.0f / std::sqrt(hsum_f32_v(sq) / static_cast<float>(flat_dim) + eps);
                const __m512 vinv = _mm512_set1_ps(inv);
                for (size_t i = 0; i < flat_dim; i += 16) {
                    _mm512_storeu_ps(dst + i, _mm512_mul_ps(_mm512_loadu_ps(dst + i), vinv));
                }
            }
        };
        if (chunk <= 4) {
            step1_range(0, chunk);
        } else {
            pool_.parallel_for(chunk, c_grain, step1_range);
        }

        // Step 2: Blocked Q8RowMajor GEMM for [chunk, 17]
        linear_->linear_q8_rowmajor_f32(mhc_flat_batch, w.phi, mhc_phi_batch + t0 * 17, chunk);

        // Step 3: Solve Helmert routing matrices in parallel over chunk
        auto step3_range = [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                const size_t tg = t0 + t;
                mhc_solve_token_params(
                    mhc_phi_batch + tg * 17,
                    w.alpha_pre, w.alpha_post, w.b_pre, w.b_post, w.alpha_z, w.b_z, w.eta,
                    post_factor,
                    h_pre_batch + tg * 4,
                    h_post_batch + tg * 4,
                    h_res_batch + tg * 16);
            }
        };
        if (chunk <= 4) {
            step3_range(0, chunk);
        } else {
            pool_.parallel_for(chunk, c_grain, step3_range);
        }
    }
}

void RaonModel::run_mhc_agg_norm_batch(
    const bf16_t* stream_batch,
    size_t T,
    const float* h_pre_batch,
    const BF16View& norm_w,
    bf16_t* branch_in_batch) {
    const size_t H = cfg_.hidden_size;
    const size_t S = cfg_.raon_mhc_streams;
    const float eps = cfg_.rms_norm_eps;
    const size_t t_grain = std::max<size_t>(1, T / (pool_.num_threads() * 2));

    auto run_range = [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            bf16_t* out = branch_in_batch + t * H;
            mhc_aggregate_token(stream_batch + t * (S * H), H, h_pre_batch + t * 4, out);
            rms_norm_bf16_to_bf16(out, norm_w.data, out, H, eps);
        }
    };
    if (T <= 4) {
        run_range(0, T);
    } else {
        pool_.parallel_for(T, t_grain, run_range);
    }
}

void RaonModel::run_mhc_mix_batch(
    const bf16_t* stream_batch,
    const bf16_t* branch_out_batch,
    size_t T,
    const float* h_post_batch,
    const float* h_res_batch,
    bf16_t* stream_out_batch) {
    const size_t H = cfg_.hidden_size;
    const size_t S = cfg_.raon_mhc_streams;
    const size_t t_grain = std::max<size_t>(1, T / (pool_.num_threads() * 2));

    auto run_range = [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            mhc_mix_token(
                stream_batch + t * (S * H),
                H,
                branch_out_batch + t * H,
                h_post_batch + t * 4,
                h_res_batch + t * 16,
                stream_out_batch + t * (S * H));
        }
    };
    if (T <= 4) {
        run_range(0, T);
    } else {
        pool_.parallel_for(T, t_grain, run_range);
    }
}

void RaonModel::run_short_conv_step(
    const bf16_t* raw_x,
    const BF16View& w,
    float* conv_hist,
    bf16_t* out) {
    const size_t C = w.rows;  // 2048
    // w has shape [2048, 4], conv_hist has shape [2048, 3]
    for (size_t c = 0; c < C; ++c) {
        float* h = conv_hist + c * 3;
        const bf16_t* wc = w.data + c * 4;
        const float x_raw = bf16_to_f32(raw_x[c]);
        const float acc =
            h[0] * bf16_to_f32(wc[0]) +
            h[1] * bf16_to_f32(wc[1]) +
            h[2] * bf16_to_f32(wc[2]) +
            x_raw * bf16_to_f32(wc[3]);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x_raw;
        out[c] = f32_to_bf16_rne(silu_f32(acc));
    }
}

namespace {

void rda_short_conv_head(
    const bf16_t* raw_x_h,
    const BF16View& w,
    size_t h_off,
    float* conv_hist_h,
    bf16_t* out_h) noexcept {
    constexpr size_t hd = 128;
    for (size_t d = 0; d < hd; ++d) {
        const size_t c = h_off + d;
        float* h = conv_hist_h + c * 3;
        const bf16_t* wc = w.data + c * 4;
        const float x_raw = bf16_to_f32(raw_x_h[d]);
        const float acc =
            h[0] * bf16_to_f32(wc[0]) +
            h[1] * bf16_to_f32(wc[1]) +
            h[2] * bf16_to_f32(wc[2]) +
            x_raw * bf16_to_f32(wc[3]);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x_raw;
        out_h[d] = f32_to_bf16_rne(silu_f32(acc));
    }
}

void rda_recurrent_head_step(
    const bf16_t* q_in_h,
    const bf16_t* k_in_h,
    const bf16_t* v_in_h,
    const bf16_t* g_raw_h,
    float beta_raw,
    float rda_delta,
    float A_log_h,
    float q_scale,
    float gate_lb,
    float rms_eps,
    const float* decay_h,
    const float* dt_bias_h,
    const bf16_t* o_norm_data,
    const float* S_in,
    float* S_out,
    bf16_t* rda_out_h) noexcept {
    constexpr size_t hd = 128;

    __m512 q_tmp_v[8], k_tmp_v[8];
    __m512 q_sq_v = _mm512_setzero_ps();
    __m512 k_sq_v = _mm512_setzero_ps();
    for (size_t kb = 0; kb < 8; ++kb) {
        const size_t d = kb * 16;
        q_tmp_v[kb] = load_bf16_16_as_f32_v(q_in_h + d);
        k_tmp_v[kb] = load_bf16_16_as_f32_v(k_in_h + d);
        q_sq_v = _mm512_fmadd_ps(q_tmp_v[kb], q_tmp_v[kb], q_sq_v);
        k_sq_v = _mm512_fmadd_ps(k_tmp_v[kb], k_tmp_v[kb], k_sq_v);
    }
    const __m512 vinv_q = _mm512_set1_ps(1.0f / std::sqrt(hsum_f32_v(q_sq_v) + 1e-6f));
    const __m512 vinv_k = _mm512_set1_ps(1.0f / std::sqrt(hsum_f32_v(k_sq_v) + 1e-6f));
    const __m512 vq_scale = _mm512_set1_ps(q_scale);

    const float beta = bf16_to_f32(f32_to_bf16_rne(sigmoid_f32(beta_raw)));
    const __m512 vratio = _mm512_set1_ps(
        std::exp(logsigmoid_f32(beta_raw + rda_delta) - logsigmoid_f32(beta_raw)));

    const __m512 vexp_a = _mm512_set1_ps(std::exp(A_log_h));
    const __m512 vlb = _mm512_set1_ps(gate_lb);

    __m512 qv[8], kv[8], alpha_v[8];
    alignas(64) float v_vec[128];
    for (size_t kb = 0; kb < 8; ++kb) {
        const size_t d = kb * 16;
        qv[kb] = _mm512_mul_ps(round_f32_16_bf16_v(_mm512_mul_ps(q_tmp_v[kb], vinv_q)), vq_scale);
        kv[kb] = round_f32_16_bf16_v(_mm512_mul_ps(k_tmp_v[kb], vinv_k));
        _mm512_store_ps(
            v_vec + d,
            round_f32_16_bf16_v(_mm512_mul_ps(load_bf16_16_as_f32_v(v_in_h + d), vratio)));
        const __m512 dec = _mm512_add_ps(
            _mm512_loadu_ps(decay_h + d),
            _mm512_loadu_ps(dt_bias_h + d));
        alpha_v[kb] = exp_f32_avx512(
            _mm512_mul_ps(vlb, sigmoid_f32_avx512(_mm512_mul_ps(vexp_a, dec))));
    }

    alignas(64) float out_h[128];
    __m512 out_sq = _mm512_setzero_ps();
    for (size_t v_idx = 0; v_idx < hd; ++v_idx) {
        const float* s_in_row = S_in + v_idx * hd;
        float* s_out_row = S_out + v_idx * hd;
        __m512 s_reg[8];
        __m512 pred_acc0 = _mm512_setzero_ps();
        __m512 pred_acc1 = _mm512_setzero_ps();
        for (size_t kb = 0; kb < 8; kb += 2) {
            s_reg[kb] = _mm512_mul_ps(_mm512_loadu_ps(s_in_row + kb * 16), alpha_v[kb]);
            s_reg[kb + 1] = _mm512_mul_ps(_mm512_loadu_ps(s_in_row + (kb + 1) * 16), alpha_v[kb + 1]);
            pred_acc0 = _mm512_fmadd_ps(s_reg[kb], kv[kb], pred_acc0);
            pred_acc1 = _mm512_fmadd_ps(s_reg[kb + 1], kv[kb + 1], pred_acc1);
        }
        const float pred = hsum_f32_v(_mm512_add_ps(pred_acc0, pred_acc1));
        const __m512 vb_err = _mm512_set1_ps(beta * (v_vec[v_idx] - pred));
        __m512 o_acc0 = _mm512_setzero_ps();
        __m512 o_acc1 = _mm512_setzero_ps();
        for (size_t kb = 0; kb < 8; kb += 2) {
            s_reg[kb] = _mm512_fmadd_ps(vb_err, kv[kb], s_reg[kb]);
            s_reg[kb + 1] = _mm512_fmadd_ps(vb_err, kv[kb + 1], s_reg[kb + 1]);
            _mm512_storeu_ps(s_out_row + kb * 16, s_reg[kb]);
            _mm512_storeu_ps(s_out_row + (kb + 1) * 16, s_reg[kb + 1]);
            o_acc0 = _mm512_fmadd_ps(s_reg[kb], qv[kb], o_acc0);
            o_acc1 = _mm512_fmadd_ps(s_reg[kb + 1], qv[kb + 1], o_acc1);
        }
        out_h[v_idx] = bf16_to_f32(f32_to_bf16_rne(hsum_f32_v(_mm512_add_ps(o_acc0, o_acc1))));
    }
    for (size_t kb = 0; kb < 8; ++kb) {
        const __m512 ov = _mm512_load_ps(out_h + kb * 16);
        out_sq = _mm512_fmadd_ps(ov, ov, out_sq);
    }
    const __m512 vinv_norm = _mm512_set1_ps(
        1.0f / std::sqrt(hsum_f32_v(out_sq) / static_cast<float>(hd) + rms_eps));
    for (size_t kb = 0; kb < 8; ++kb) {
        const size_t d = kb * 16;
        const __m512 ov = _mm512_load_ps(out_h + d);
        const __m512 nw = load_bf16_16_as_f32_v(o_norm_data + d);
        const __m512 normed = _mm512_mul_ps(_mm512_mul_ps(ov, vinv_norm), nw);
        const __m512 gate = sigmoid_f32_avx512(load_bf16_16_as_f32_v(g_raw_h + d));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(rda_out_h + d),
            pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(normed, gate)));
    }
}

}  // namespace

void RaonModel::run_rda_core_step(
    size_t layer_idx,
    const bf16_t* branch_in,
    const bf16_t* rda_in_proj,
    bf16_t* rda_out,
    bool bw_precomputed) {
    const auto& lw = layers_[layer_idx];
    const auto& r = lw.rda;
    const size_t n_heads = cfg_.rda_num_heads;  // 16
    const size_t hd = cfg_.rda_head_dim;        // 128
    const size_t proj = n_heads * hd;           // 2048

    const bf16_t* q_raw = rda_in_proj;
    const bf16_t* k_raw = rda_in_proj + proj;
    const bf16_t* v_raw = rda_in_proj + 2 * proj;
    const bf16_t* g_raw = rda_in_proj + 3 * proj;
    const bf16_t* fa_bf16 = rda_in_proj + 4 * proj;

    float fa_f32[128];
    for (size_t i = 0; i < cfg_.rda_decay_rank; ++i) {
        fa_f32[i] = bf16_to_f32(fa_bf16[i]);
    }
    linear_->linear_q8_rowmajor_f32(fa_f32, r.f_b_proj, rda_decay_buf_.data(), 1);
    if (!bw_precomputed) {
        linear_->linear_bf16_f32(branch_in, r.b_w_proj, rda_bw_buf_.data(), 1);
    }

    float* conv_base = conv_states_.data() + static_cast<size_t>(lw.rda_state_idx) * (3 * proj * 3);
    run_short_conv_step(q_raw, r.q_conv1d, conv_base, rda_q_buf_.data());
    run_short_conv_step(k_raw, r.k_conv1d, conv_base + proj * 3, rda_k_buf_.data());
    run_short_conv_step(v_raw, r.v_conv1d, conv_base + 2 * proj * 3, rda_v_buf_.data());

    float* state_base = rda_states_.data() + static_cast<size_t>(lw.rda_state_idx) * (n_heads * hd * hd);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
        for (size_t h = h_begin; h < h_end; ++h) {
            const size_t h_off = h * hd;
            float* S = state_base + h * (hd * hd);
            rda_recurrent_head_step(
                rda_q_buf_.data() + h_off,
                rda_k_buf_.data() + h_off,
                rda_v_buf_.data() + h_off,
                g_raw + h_off,
                rda_bw_buf_[h],
                rda_bw_buf_[n_heads + h],
                r.A_log[h],
                q_scale,
                cfg_.rda_gate_lower_bound,
                cfg_.rms_norm_eps,
                rda_decay_buf_.data() + h_off,
                r.dt_bias + h_off,
                r.o_norm.data,
                S,
                S,
                rda_out + h_off);
        }
    });
}

void RaonModel::run_rda_core_step_m2(
    size_t layer_idx,
    const bf16_t* branch_in_2,
    const bf16_t* rda_in_proj_2,
    bf16_t* rda_out_2,
    bool bw_precomputed) {
    const auto& lw = layers_[layer_idx];
    const auto& r = lw.rda;
    const size_t n_heads = cfg_.rda_num_heads;  // 16
    const size_t hd = cfg_.rda_head_dim;        // 128
    const size_t proj = n_heads * hd;           // 2048
    const size_t decay_rank = cfg_.rda_decay_rank;
    const size_t rda_in_dim = 4 * proj + decay_rank;

    const bf16_t* in0 = rda_in_proj_2;
    const bf16_t* in1 = rda_in_proj_2 + rda_in_dim;
    for (size_t i = 0; i < decay_rank; ++i) {
        m2_rda_fa_buf_[i] = bf16_to_f32(in0[4 * proj + i]);
        m2_rda_fa_buf_[decay_rank + i] = bf16_to_f32(in1[4 * proj + i]);
    }
    linear_->linear_q8_rowmajor_f32(m2_rda_fa_buf_.data(), r.f_b_proj, m2_rda_decay_buf_.data(), 2);
    if (!bw_precomputed) {
        linear_->linear_bf16_f32(branch_in_2, r.b_w_proj, m2_rda_bw_buf_.data(), 2);
    }

    const size_t conv_layer_stride = 3 * proj * 3;
    const size_t rda_layer_stride = n_heads * hd * hd;
    float* conv_base = conv_states_.data() + static_cast<size_t>(lw.rda_state_idx) * conv_layer_stride;
    float* conv_shadow = conv_states_shadow_.data() + static_cast<size_t>(lw.rda_state_idx) * conv_layer_stride;
    float* state_base = rda_states_.data() + static_cast<size_t>(lw.rda_state_idx) * rda_layer_stride;
    float* state_shadow = rda_states_shadow_.data() + static_cast<size_t>(lw.rda_state_idx) * rda_layer_stride;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
        alignas(64) bf16_t q_h[128], k_h[128], v_h[128];
        for (size_t h = h_begin; h < h_end; ++h) {
            const size_t h_off = h * hd;
            float* S_cur = state_base + h * (hd * hd);
            float* S_sh = state_shadow + h * (hd * hd);

            // Token 0: commit short-conv + RDA state in-place (`S_{P-1} -> S_P`)
            rda_short_conv_head(in0 + 0 * proj + h_off, r.q_conv1d, h_off, conv_base + 0 * proj * 3, q_h);
            rda_short_conv_head(in0 + 1 * proj + h_off, r.k_conv1d, h_off, conv_base + 1 * proj * 3, k_h);
            rda_short_conv_head(in0 + 2 * proj + h_off, r.v_conv1d, h_off, conv_base + 2 * proj * 3, v_h);
            rda_recurrent_head_step(
                q_h, k_h, v_h, in0 + 3 * proj + h_off,
                m2_rda_bw_buf_[h], m2_rda_bw_buf_[n_heads + h],
                r.A_log[h], q_scale, cfg_.rda_gate_lower_bound, cfg_.rms_norm_eps,
                m2_rda_decay_buf_.data() + h_off, r.dt_bias + h_off, r.o_norm.data,
                S_cur, S_cur, rda_out_2 + h_off);

            // Token 1: copy 3-tap conv history per channel and advance L2-hot `S_cur` -> `S_sh` (no 19.27 MiB memcpy)
            for (size_t ch = 0; ch < 3; ++ch) {
                std::memcpy(
                    conv_shadow + ch * proj * 3 + h_off * 3,
                    conv_base + ch * proj * 3 + h_off * 3,
                    hd * 3 * sizeof(float));
            }
            rda_short_conv_head(in1 + 0 * proj + h_off, r.q_conv1d, h_off, conv_shadow + 0 * proj * 3, q_h);
            rda_short_conv_head(in1 + 1 * proj + h_off, r.k_conv1d, h_off, conv_shadow + 1 * proj * 3, k_h);
            rda_short_conv_head(in1 + 2 * proj + h_off, r.v_conv1d, h_off, conv_shadow + 2 * proj * 3, v_h);
            rda_recurrent_head_step(
                q_h, k_h, v_h, in1 + 3 * proj + h_off,
                m2_rda_bw_buf_[2 * n_heads + h], m2_rda_bw_buf_[2 * n_heads + n_heads + h],
                r.A_log[h], q_scale, cfg_.rda_gate_lower_bound, cfg_.rms_norm_eps,
                m2_rda_decay_buf_.data() + proj + h_off, r.dt_bias + h_off, r.o_norm.data,
                S_cur, S_sh, rda_out_2 + proj + h_off);
        }
    });
}

void RaonModel::run_rda_step(
    size_t layer_idx,
    const bf16_t* branch_in,
    bf16_t* branch_out) {
    const auto& r = layers_[layer_idx].rda;
    const NpuAsyncHandle h_qkv = linear_->start_linear_q4k(
        branch_in, r.qkvgf_a_proj, rda_in_proj_buf_.data(), 1);
    linear_->linear_bf16_f32(branch_in, r.b_w_proj, rda_bw_buf_.data(), 1);
    linear_->wait_async(h_qkv);
    run_rda_core_step(
        layer_idx, branch_in, rda_in_proj_buf_.data(), rda_out_buf_.data(), /*bw_precomputed=*/true);
    linear_->linear_q4k(rda_out_buf_.data(), r.o_proj, branch_out, 1);
}

void RaonModel::run_rda_batch(
    size_t layer_idx,
    size_t T,
    const bf16_t* branch_in_batch,
    const bf16_t* rda_in_batch,
    bf16_t* rda_out_batch) {
    const size_t H = cfg_.hidden_size;
    const size_t n_heads = cfg_.rda_num_heads;  // 16
    const size_t hd = cfg_.rda_head_dim;        // 128
    const size_t proj = n_heads * hd;           // 2048
    const size_t rda_in_dim = 4 * proj + cfg_.rda_decay_rank;

    if (!use_wy_rda_) {
        for (size_t t = 0; t < T; ++t) {
            run_rda_core_step(
                layer_idx,
                branch_in_batch + t * H,
                rda_in_batch + t * rda_in_dim,
                rda_out_batch + t * proj);
        }
        return;
    }

    const auto& lw = layers_[layer_idx];
    const auto& r = lw.rda;
    const size_t decay_rank = cfg_.rda_decay_rank;

    // 1. Batched f_b_proj and b_w_proj across all T tokens
    std::vector<float> fa_batch(T * decay_rank);
    for (size_t t = 0; t < T; ++t) {
        const bf16_t* fa_bf16 = rda_in_batch + t * rda_in_dim + 4 * proj;
        float* dst = fa_batch.data() + t * decay_rank;
        for (size_t i = 0; i < decay_rank; ++i) {
            dst[i] = bf16_to_f32(fa_bf16[i]);
        }
    }
    std::vector<float> decay_batch(T * proj);
    std::vector<float> bw_batch(T * (2 * n_heads));
    linear_->linear_q8_rowmajor_f32(fa_batch.data(), r.f_b_proj, decay_batch.data(), T);
    linear_->linear_bf16_f32(branch_in_batch, r.b_w_proj, bw_batch.data(), T);

    float* conv_base = conv_states_.data() + static_cast<size_t>(lw.rda_state_idx) * (3 * proj * 3);
    float* state_base = rda_states_.data() + static_cast<size_t>(lw.rda_state_idx) * (n_heads * hd * hd);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));
    constexpr size_t kChunk = 16;

    // 2. Head-parallel chunked WY vector-decay RDA (C = 16) + channel-local causal conv1d
    pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
        struct WyChunkScratch {
            alignas(64) float S_T[128][128];
            alignas(64) float q_hist[3][128];
            alignas(64) float k_hist[3][128];
            alignas(64) float v_hist[3][128];
            alignas(64) float qw_t[4][128];
            alignas(64) float kw_t[4][128];
            alignas(64) float vw_t[4][128];
            alignas(64) float q_c[16][128];
            alignas(64) float k_c[16][128];
            alignas(64) float v_c[16][128];
            alignas(64) float alpha_c[16][128];
            alignas(64) float gamma[16][128];
            alignas(64) float k_scaled[16][128];
            alignas(64) float q_scaled[16][128];
            alignas(64) float k_tilde[16][128];
            alignas(64) float P[16][128];
            alignas(64) float O_state[16][128];
            alignas(64) float u[16][128];
            alignas(64) float M[16][16];
            alignas(64) float A[16][16];
            float beta_c[16];
        };
        auto sc_ptr = std::make_unique<WyChunkScratch>();
        auto& sc = *sc_ptr;

        const __m512 vq_scale = _mm512_set1_ps(q_scale);
        const __m512 vlb = _mm512_set1_ps(cfg_.rda_gate_lower_bound);
        const __m512 vrms_eps = _mm512_set1_ps(1e-6f);
        (void)vrms_eps;
        const float rms_eps = cfg_.rms_norm_eps;

        for (size_t h = h_begin; h < h_end; ++h) {
            const size_t h_off = h * hd;
            const __m512 vexp_a = _mm512_set1_ps(std::exp(r.A_log[h]));
            float* S = state_base + h * (hd * hd);
            float* q_conv_h = conv_base + h_off * 3;
            float* k_conv_h = conv_base + (proj + h_off) * 3;
            float* v_conv_h = conv_base + (2 * proj + h_off) * 3;
            const bf16_t* qw = r.q_conv1d.data + h_off * 4;
            const bf16_t* kw = r.k_conv1d.data + h_off * 4;
            const bf16_t* vw = r.v_conv1d.data + h_off * 4;

            // Transpose S[v, d] -> S_T[d, v], conv weights, and conv history to channel-contiguous layout.
            for (size_t v = 0; v < hd; ++v) {
                const float* s_row = S + v * hd;
                for (size_t d = 0; d < hd; ++d) {
                    sc.S_T[d][v] = s_row[d];
                }
            }
            for (size_t d = 0; d < hd; ++d) {
                for (size_t tap = 0; tap < 4; ++tap) {
                    sc.qw_t[tap][d] = bf16_to_f32(qw[d * 4 + tap]);
                    sc.kw_t[tap][d] = bf16_to_f32(kw[d * 4 + tap]);
                    sc.vw_t[tap][d] = bf16_to_f32(vw[d * 4 + tap]);
                }
                for (size_t tap = 0; tap < 3; ++tap) {
                    sc.q_hist[tap][d] = q_conv_h[d * 3 + tap];
                    sc.k_hist[tap][d] = k_conv_h[d * 3 + tap];
                    sc.v_hist[tap][d] = v_conv_h[d * 3 + tap];
                }
            }

            for (size_t t0 = 0; t0 < T; t0 += kChunk) {
                const size_t Lc = std::min<size_t>(kChunk, T - t0);

                // Step A: Vectorized conv1d + SiLU + L2 norm + gating & decay for chunk [t0, t0 + Lc)
                for (size_t c = 0; c < Lc; ++c) {
                    const size_t t = t0 + c;
                    const bf16_t* in_t = rda_in_batch + t * rda_in_dim;
                    const bf16_t* q_raw = in_t + h_off;
                    const bf16_t* k_raw = in_t + proj + h_off;
                    const bf16_t* v_raw = in_t + 2 * proj + h_off;

                    __m512 q_tmp[8], k_tmp[8], v_tmp[8];
                    __m512 q_sq_v = _mm512_setzero_ps();
                    __m512 k_sq_v = _mm512_setzero_ps();
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        const __m512 xq = load_bf16_16_as_f32_v(q_raw + d);
                        const __m512 qh0 = _mm512_load_ps(&sc.q_hist[0][d]);
                        const __m512 qh1 = _mm512_load_ps(&sc.q_hist[1][d]);
                        const __m512 qh2 = _mm512_load_ps(&sc.q_hist[2][d]);
                        __m512 aq = _mm512_mul_ps(qh0, _mm512_load_ps(&sc.qw_t[0][d]));
                        aq = _mm512_fmadd_ps(qh1, _mm512_load_ps(&sc.qw_t[1][d]), aq);
                        aq = _mm512_fmadd_ps(qh2, _mm512_load_ps(&sc.qw_t[2][d]), aq);
                        aq = _mm512_fmadd_ps(xq, _mm512_load_ps(&sc.qw_t[3][d]), aq);
                        _mm512_store_ps(&sc.q_hist[0][d], qh1);
                        _mm512_store_ps(&sc.q_hist[1][d], qh2);
                        _mm512_store_ps(&sc.q_hist[2][d], xq);
                        q_tmp[kb] = round_f32_16_bf16_v(silu_f32_avx512(aq));
                        q_sq_v = _mm512_fmadd_ps(q_tmp[kb], q_tmp[kb], q_sq_v);

                        const __m512 xk = load_bf16_16_as_f32_v(k_raw + d);
                        const __m512 kh0 = _mm512_load_ps(&sc.k_hist[0][d]);
                        const __m512 kh1 = _mm512_load_ps(&sc.k_hist[1][d]);
                        const __m512 kh2 = _mm512_load_ps(&sc.k_hist[2][d]);
                        __m512 ak = _mm512_mul_ps(kh0, _mm512_load_ps(&sc.kw_t[0][d]));
                        ak = _mm512_fmadd_ps(kh1, _mm512_load_ps(&sc.kw_t[1][d]), ak);
                        ak = _mm512_fmadd_ps(kh2, _mm512_load_ps(&sc.kw_t[2][d]), ak);
                        ak = _mm512_fmadd_ps(xk, _mm512_load_ps(&sc.kw_t[3][d]), ak);
                        _mm512_store_ps(&sc.k_hist[0][d], kh1);
                        _mm512_store_ps(&sc.k_hist[1][d], kh2);
                        _mm512_store_ps(&sc.k_hist[2][d], xk);
                        k_tmp[kb] = round_f32_16_bf16_v(silu_f32_avx512(ak));
                        k_sq_v = _mm512_fmadd_ps(k_tmp[kb], k_tmp[kb], k_sq_v);

                        const __m512 xv = load_bf16_16_as_f32_v(v_raw + d);
                        const __m512 vh0 = _mm512_load_ps(&sc.v_hist[0][d]);
                        const __m512 vh1 = _mm512_load_ps(&sc.v_hist[1][d]);
                        const __m512 vh2 = _mm512_load_ps(&sc.v_hist[2][d]);
                        __m512 av = _mm512_mul_ps(vh0, _mm512_load_ps(&sc.vw_t[0][d]));
                        av = _mm512_fmadd_ps(vh1, _mm512_load_ps(&sc.vw_t[1][d]), av);
                        av = _mm512_fmadd_ps(vh2, _mm512_load_ps(&sc.vw_t[2][d]), av);
                        av = _mm512_fmadd_ps(xv, _mm512_load_ps(&sc.vw_t[3][d]), av);
                        _mm512_store_ps(&sc.v_hist[0][d], vh1);
                        _mm512_store_ps(&sc.v_hist[1][d], vh2);
                        _mm512_store_ps(&sc.v_hist[2][d], xv);
                        v_tmp[kb] = round_f32_16_bf16_v(silu_f32_avx512(av));
                    }

                    const __m512 vinv_q = _mm512_set1_ps(1.0f / std::sqrt(hsum_f32_v(q_sq_v) + 1e-6f));
                    const __m512 vinv_k = _mm512_set1_ps(1.0f / std::sqrt(hsum_f32_v(k_sq_v) + 1e-6f));

                    const float beta_raw = bw_batch[t * (2 * n_heads) + h];
                    const float rda_delta = bw_batch[t * (2 * n_heads) + n_heads + h];
                    sc.beta_c[c] = bf16_to_f32(f32_to_bf16_rne(sigmoid_f32(beta_raw)));
                    const __m512 vratio = _mm512_set1_ps(
                        std::exp(logsigmoid_f32(beta_raw + rda_delta) - logsigmoid_f32(beta_raw)));

                    const float* decay_t = decay_batch.data() + t * proj + h_off;
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        _mm512_store_ps(
                            &sc.q_c[c][d],
                            _mm512_mul_ps(round_f32_16_bf16_v(_mm512_mul_ps(q_tmp[kb], vinv_q)), vq_scale));
                        _mm512_store_ps(
                            &sc.k_c[c][d],
                            round_f32_16_bf16_v(_mm512_mul_ps(k_tmp[kb], vinv_k)));
                        _mm512_store_ps(
                            &sc.v_c[c][d],
                            round_f32_16_bf16_v(_mm512_mul_ps(v_tmp[kb], vratio)));

                        const __m512 dec = _mm512_add_ps(_mm512_loadu_ps(decay_t + d), _mm512_loadu_ps(r.dt_bias + h_off + d));
                        _mm512_store_ps(
                            &sc.alpha_c[c][d],
                            exp_f32_avx512(_mm512_mul_ps(vlb, sigmoid_f32_avx512(_mm512_mul_ps(vexp_a, dec)))));
                    }
                }

                // Step B: Cumulative decay gamma[c] = prod_{i<=c} alpha[i], and S-weighted keys/queries
                for (size_t c = 0; c < Lc; ++c) {
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        const __m512 va = _mm512_load_ps(&sc.alpha_c[c][d]);
                        const __m512 vg = (c == 0) ? va : _mm512_mul_ps(_mm512_load_ps(&sc.gamma[c - 1][d]), va);
                        _mm512_store_ps(&sc.gamma[c][d], vg);
                        _mm512_store_ps(&sc.k_scaled[c][d], _mm512_mul_ps(_mm512_load_ps(&sc.k_c[c][d]), vg));
                        _mm512_store_ps(&sc.q_scaled[c][d], _mm512_mul_ps(_mm512_load_ps(&sc.q_c[c][d]), vg));
                    }
                }

                // Step C: Zero-hsum vertical FMA projection P = k_scaled @ S_T, O_state = q_scaled @ S_T
                size_t c0 = 0;
                for (; c0 + 4 <= Lc; c0 += 4) {
                    for (size_t v_half = 0; v_half < hd; v_half += 64) {
                        __m512 p[4][4], o[4][4];
                        for (size_t u = 0; u < 4; ++u) {
                            for (size_t b = 0; b < 4; ++b) {
                                p[u][b] = _mm512_setzero_ps();
                                o[u][b] = _mm512_setzero_ps();
                            }
                        }
                        for (size_t d = 0; d < hd; ++d) {
                            const float* sd = sc.S_T[d] + v_half;
                            const __m512 s0 = _mm512_load_ps(sd + 0);
                            const __m512 s1 = _mm512_load_ps(sd + 16);
                            const __m512 s2 = _mm512_load_ps(sd + 32);
                            const __m512 s3 = _mm512_load_ps(sd + 48);
                            for (size_t u = 0; u < 4; ++u) {
                                const __m512 vk = _mm512_set1_ps(sc.k_scaled[c0 + u][d]);
                                p[u][0] = _mm512_fmadd_ps(vk, s0, p[u][0]);
                                p[u][1] = _mm512_fmadd_ps(vk, s1, p[u][1]);
                                p[u][2] = _mm512_fmadd_ps(vk, s2, p[u][2]);
                                p[u][3] = _mm512_fmadd_ps(vk, s3, p[u][3]);
                                const __m512 vq = _mm512_set1_ps(sc.q_scaled[c0 + u][d]);
                                o[u][0] = _mm512_fmadd_ps(vq, s0, o[u][0]);
                                o[u][1] = _mm512_fmadd_ps(vq, s1, o[u][1]);
                                o[u][2] = _mm512_fmadd_ps(vq, s2, o[u][2]);
                                o[u][3] = _mm512_fmadd_ps(vq, s3, o[u][3]);
                            }
                        }
                        for (size_t u = 0; u < 4; ++u) {
                            for (size_t b = 0; b < 4; ++b) {
                                _mm512_store_ps(&sc.P[c0 + u][v_half + b * 16], p[u][b]);
                                _mm512_store_ps(&sc.O_state[c0 + u][v_half + b * 16], o[u][b]);
                            }
                        }
                    }
                }
                for (; c0 < Lc; ++c0) {
                    __m512 p[8], o[8];
                    for (size_t b = 0; b < 8; ++b) {
                        p[b] = _mm512_setzero_ps();
                        o[b] = _mm512_setzero_ps();
                    }
                    for (size_t d = 0; d < hd; ++d) {
                        const __m512 vk = _mm512_set1_ps(sc.k_scaled[c0][d]);
                        const __m512 vq = _mm512_set1_ps(sc.q_scaled[c0][d]);
                        const float* sd = sc.S_T[d];
                        for (size_t b = 0; b < 8; ++b) {
                            const __m512 sv = _mm512_load_ps(sd + b * 16);
                            p[b] = _mm512_fmadd_ps(vk, sv, p[b]);
                            o[b] = _mm512_fmadd_ps(vq, sv, o[b]);
                        }
                    }
                    for (size_t b = 0; b < 8; ++b) {
                        _mm512_store_ps(&sc.P[c0][b * 16], p[b]);
                        _mm512_store_ps(&sc.O_state[c0][b * 16], o[b]);
                    }
                }

                // Step D: Strictly lower M[i,j] (k-to-k), lower A[i,j] (k-to-q), and k_tilde[j]
                for (size_t j = 0; j < Lc; ++j) {
                    __m512 ck[8];
                    __m512 d_diag = _mm512_setzero_ps();
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        ck[kb] = _mm512_load_ps(&sc.k_c[j][d]);
                        d_diag = _mm512_fmadd_ps(ck[kb], _mm512_load_ps(&sc.q_c[j][d]), d_diag);
                    }
                    sc.A[j][j] = hsum_f32_v(d_diag);

                    for (size_t i = j + 1; i < Lc; ++i) {
                        __m512 acc_m = _mm512_setzero_ps();
                        __m512 acc_a = _mm512_setzero_ps();
                        for (size_t kb = 0; kb < 8; ++kb) {
                            const size_t d = kb * 16;
                            ck[kb] = _mm512_mul_ps(ck[kb], _mm512_load_ps(&sc.alpha_c[i][d]));
                            acc_m = _mm512_fmadd_ps(ck[kb], _mm512_load_ps(&sc.k_c[i][d]), acc_m);
                            acc_a = _mm512_fmadd_ps(ck[kb], _mm512_load_ps(&sc.q_c[i][d]), acc_a);
                        }
                        sc.M[i][j] = hsum_f32_v(acc_m);
                        sc.A[i][j] = hsum_f32_v(acc_a);
                    }
                    for (size_t kb = 0; kb < 8; ++kb) {
                        _mm512_store_ps(&sc.k_tilde[j][kb * 16], ck[kb]);
                    }
                }

                // Step E: Forward substitution for u[0..Lc-1][0..127]
                for (size_t c = 0; c < Lc; ++c) {
                    const __m512 vbeta = _mm512_set1_ps(sc.beta_c[c]);
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        __m512 err = _mm512_sub_ps(
                            _mm512_load_ps(&sc.v_c[c][d]),
                            _mm512_load_ps(&sc.P[c][d]));
                        for (size_t j = 0; j < c; ++j) {
                            err = _mm512_fmadd_ps(
                                _mm512_set1_ps(-sc.M[c][j]),
                                _mm512_load_ps(&sc.u[j][d]),
                                err);
                        }
                        _mm512_store_ps(&sc.u[c][d], _mm512_mul_ps(vbeta, err));
                    }
                }

                // Step F: Outputs o[c] -> BF16 grid -> vectorized o_norm + sigmoid gate
                for (size_t c = 0; c < Lc; ++c) {
                    alignas(64) float out_h[128];
                    __m512 sq = _mm512_setzero_ps();
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        __m512 acc = _mm512_load_ps(&sc.O_state[c][d]);
                        for (size_t j = 0; j <= c; ++j) {
                            acc = _mm512_fmadd_ps(
                                _mm512_set1_ps(sc.A[c][j]),
                                _mm512_load_ps(&sc.u[j][d]),
                                acc);
                        }
                        const __m512 oh = round_f32_16_bf16_v(acc);
                        _mm512_store_ps(out_h + d, oh);
                        sq = _mm512_fmadd_ps(oh, oh, sq);
                    }
                    const __m512 vinv_norm = _mm512_set1_ps(
                        1.0f / std::sqrt(hsum_f32_v(sq) / static_cast<float>(hd) + rms_eps));

                    const size_t t = t0 + c;
                    const bf16_t* g_raw = rda_in_batch + t * rda_in_dim + 3 * proj + h_off;
                    bf16_t* dst = rda_out_batch + t * proj + h_off;
                    for (size_t kb = 0; kb < 8; ++kb) {
                        const size_t d = kb * 16;
                        const __m512 normed = _mm512_mul_ps(
                            _mm512_mul_ps(_mm512_load_ps(out_h + d), vinv_norm),
                            load_bf16_16_as_f32_v(r.o_norm.data + d));
                        const __m512 gate = sigmoid_f32_avx512(load_bf16_16_as_f32_v(g_raw + d));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(dst + d),
                            pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(normed, gate)));
                    }
                }

                // Step G: Vertical-FMA state update across chunk: S_T[d, v] = S_T[d, v]*gamma[Lc-1, d] + sum_j k_tilde[j, d]*u[j, v]
                for (size_t d = 0; d < hd; ++d) {
                    const __m512 vg = _mm512_set1_ps(sc.gamma[Lc - 1][d]);
                    float* sd = sc.S_T[d];
                    __m512 s0 = _mm512_mul_ps(_mm512_load_ps(sd + 0), vg);
                    __m512 s1 = _mm512_mul_ps(_mm512_load_ps(sd + 16), vg);
                    __m512 s2 = _mm512_mul_ps(_mm512_load_ps(sd + 32), vg);
                    __m512 s3 = _mm512_mul_ps(_mm512_load_ps(sd + 48), vg);
                    __m512 s4 = _mm512_mul_ps(_mm512_load_ps(sd + 64), vg);
                    __m512 s5 = _mm512_mul_ps(_mm512_load_ps(sd + 80), vg);
                    __m512 s6 = _mm512_mul_ps(_mm512_load_ps(sd + 96), vg);
                    __m512 s7 = _mm512_mul_ps(_mm512_load_ps(sd + 112), vg);
                    for (size_t j = 0; j < Lc; ++j) {
                        const __m512 vk = _mm512_set1_ps(sc.k_tilde[j][d]);
                        const float* uj = sc.u[j];
                        s0 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 0), s0);
                        s1 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 16), s1);
                        s2 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 32), s2);
                        s3 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 48), s3);
                        s4 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 64), s4);
                        s5 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 80), s5);
                        s6 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 96), s6);
                        s7 = _mm512_fmadd_ps(vk, _mm512_load_ps(uj + 112), s7);
                    }
                    _mm512_store_ps(sd + 0, s0);
                    _mm512_store_ps(sd + 16, s1);
                    _mm512_store_ps(sd + 32, s2);
                    _mm512_store_ps(sd + 48, s3);
                    _mm512_store_ps(sd + 64, s4);
                    _mm512_store_ps(sd + 80, s5);
                    _mm512_store_ps(sd + 96, s6);
                    _mm512_store_ps(sd + 112, s7);
                }
            }

            // Write back S_T[d, v] -> S[v, d] and conv history for decode/checkpoint parity.
            for (size_t v = 0; v < hd; ++v) {
                float* s_row = S + v * hd;
                for (size_t d = 0; d < hd; ++d) {
                    s_row[d] = sc.S_T[d][v];
                }
            }
            for (size_t d = 0; d < hd; ++d) {
                for (size_t tap = 0; tap < 3; ++tap) {
                    q_conv_h[d * 3 + tap] = sc.q_hist[tap][d];
                    k_conv_h[d * 3 + tap] = sc.k_hist[tap][d];
                    v_conv_h[d * 3 + tap] = sc.v_hist[tap][d];
                }
            }
        }
    });
}

void RaonModel::prepare_mla_q_and_kv(
    const LayerWeights& lw,
    size_t ctx_pos,
    const bf16_t* mla_in_proj,
    bf16_t* q_lat_out) {
    const auto& m = lw.mla;
    const size_t q_lora = cfg_.q_lora_rank;
    const size_t kv_lora = cfg_.kv_lora_rank;
    const size_t qk_pe = cfg_.qk_rope_head_dim;
    const size_t latent_width = kv_lora + qk_pe;

    const bf16_t* q_a_raw = mla_in_proj;
    const bf16_t* kv_lat_raw = mla_in_proj + q_lora;
    const bf16_t* k_pe_raw = mla_in_proj + q_lora + kv_lora;

    rms_norm_bf16_to_bf16(q_a_raw, m.q_a_norm.data, q_lat_out, q_lora, cfg_.mla_latent_norm_eps);

    bf16_t* cache_base = mla_latent_cache_[lw.mla_cache_idx].data();
    bf16_t* cur_slot = cache_base + ctx_pos * latent_width;
    rms_norm_bf16_to_bf16(kv_lat_raw, m.kv_a_norm.data, cur_slot, kv_lora, cfg_.mla_latent_norm_eps);
    std::memcpy(cur_slot + kv_lora, k_pe_raw, qk_pe * sizeof(bf16_t));
    if (static_cast<size_t>(lw.mla_cache_idx) < mla_kv_dirty_from_.size()) {
        mla_kv_dirty_from_[lw.mla_cache_idx] = std::min(mla_kv_dirty_from_[lw.mla_cache_idx], ctx_pos);
    }
}

void RaonModel::run_mla_attn_step_for_layer(
    const LayerWeights& lw,
    size_t kv_len,
    const bf16_t* q_buf,
    const bf16_t* g_raw,
    bf16_t* ctx_out) {
    const auto& m = lw.mla;
    const size_t n_heads = cfg_.num_attention_heads;  // 32
    const size_t kv_lora = cfg_.kv_lora_rank;         // 512
    const size_t qk_nope = cfg_.qk_nope_head_dim;     // 128
    const size_t qk_pe = cfg_.qk_rope_head_dim;       // 64
    const size_t v_dim = cfg_.v_head_dim;             // 128
    const size_t q_hd = qk_nope + qk_pe;              // 192
    const size_t latent_width = kv_lora + qk_pe;      // 576
    const bf16_t* cache_base = mla_latent_cache_[lw.mla_cache_idx].data();
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(q_hd));

    const size_t uk_groups = kv_lora / kQ4nxGroup;
    const size_t uv_groups = kv_lora / kQ4nxGroup;

    if (linear_->is_mla_decode_npu_active() && kv_len >= linear_->mla_decode_min_kv()) {
        bf16_t* q_full_bf16 = mla_step_q_full_buf_.data();
        pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
            alignas(64) float qa[512];
            for (size_t h = h_begin; h < h_end; ++h) {
                std::memset(qa, 0, sizeof(qa));
                const bf16_t* qh = q_buf + h * q_hd;
                const int8_t* uk_q = m.w_uk.q + h * (qk_nope * kv_lora);
                const float* uk_s = m.w_uk.scale + h * (qk_nope * uk_groups);
                for (size_t d = 0; d < qk_nope; ++d) {
                    const float qd = bf16_to_f32(qh[d]);
                    const int8_t* uk_row_q = uk_q + d * kv_lora;
                    const float* uk_row_s = uk_s + d * uk_groups;
                    for (size_t g = 0; g < uk_groups; ++g) {
                        const __m512 vcoeff = _mm512_set1_ps(qd * uk_row_s[g]);
                        const int8_t* qg = uk_row_q + g * kQ4nxGroup;
                        float* dst_g = qa + g * kQ4nxGroup;
                        _mm512_storeu_ps(dst_g, _mm512_fmadd_ps(vcoeff, load_i8_16_as_f32_v(qg), _mm512_loadu_ps(dst_g)));
                        _mm512_storeu_ps(dst_g + 16, _mm512_fmadd_ps(vcoeff, load_i8_16_as_f32_v(qg + 16), _mm512_loadu_ps(dst_g + 16)));
                    }
                }
                bf16_t* dst = q_full_bf16 + h * latent_width;
                for (size_t r = 0; r < kv_lora; r += 16) {
                    const __m256i packed = pack_f32_16_to_bf16_rne_v(_mm512_loadu_ps(qa + r));
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + r), packed);
                }
                std::memcpy(dst + kv_lora, qh + qk_nope, qk_pe * sizeof(bf16_t));
            }
        });

        const size_t cidx = static_cast<size_t>(lw.mla_cache_idx);
        const size_t dirty_from = (cidx < mla_kv_dirty_from_.size()) ? mla_kv_dirty_from_[cidx] : 0;
        linear_->sync_mla_decode_kv(cidx, cache_base, latent_width, dirty_from, kv_len);
        if (cidx < mla_kv_dirty_from_.size()) {
            mla_kv_dirty_from_[cidx] = kv_len;
        }

        float* attn_lat_all = mla_step_attn_lat_buf_.data();
        if (linear_->mla_decode_attention(
                cidx, q_full_bf16, cache_base, kv_len, softmax_scale, attn_lat_all)) {
            pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
                for (size_t h = h_begin; h < h_end; ++h) {
                    project_w_uv_gated_1tok(
                        attn_lat_all + h * kv_lora,
                        m.w_uv.q + h * (v_dim * kv_lora),
                        m.w_uv.scale + h * (v_dim * uv_groups),
                        g_raw + h * v_dim,
                        ctx_out + h * v_dim,
                        v_dim,
                        kv_lora);
                }
            });
            return;
        }
    }

    if (kv_len > 2048) {
        // Shared-KV L2-tiled online softmax across all 32 heads (cuts DRAM traffic ~16x at 256K).
        if (mla_shared_q_abs_buf_.size() < n_heads * kv_lora) {
            mla_shared_q_abs_buf_.resize(n_heads * kv_lora);
        }
        if (mla_shared_q_pe_buf_.size() < n_heads * qk_pe) {
            mla_shared_q_pe_buf_.resize(n_heads * qk_pe);
        }
        std::memset(mla_shared_q_abs_buf_.data(), 0, n_heads * kv_lora * sizeof(float));
        float* q_abs_all_ptr = mla_shared_q_abs_buf_.data();
        float* q_pe_all_ptr = mla_shared_q_pe_buf_.data();
        const bool use_bf16_dot =
#if defined(_MSC_VER) || defined(__AVX512BF16__)
            zen5_cpu_features().avx512_bf16 && (latent_width == 576);
#else
            false;
#endif
        alignas(64) bf16_t q_bf16_all[32 * 576];
        pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
            for (size_t h = h_begin; h < h_end; ++h) {
                const bf16_t* qh = q_buf + h * q_hd;
                float* qp = q_pe_all_ptr + h * qk_pe;
                for (size_t i = 0; i < qk_pe; i += 16) {
                    _mm512_storeu_ps(qp + i, load_bf16_16_as_f32_v(qh + qk_nope + i));
                }
                float* qa = q_abs_all_ptr + h * kv_lora;
                const int8_t* uk_q = m.w_uk.q + h * (qk_nope * kv_lora);
                const float* uk_s = m.w_uk.scale + h * (qk_nope * uk_groups);
                for (size_t d = 0; d < qk_nope; ++d) {
                    const float qd = bf16_to_f32(qh[d]);
                    const int8_t* uk_row_q = uk_q + d * kv_lora;
                    const float* uk_row_s = uk_s + d * uk_groups;
                    for (size_t g = 0; g < uk_groups; ++g) {
                        const __m512 vcoeff = _mm512_set1_ps(qd * uk_row_s[g]);
                        const int8_t* qg = uk_row_q + g * kQ4nxGroup;
                        float* dst_g = qa + g * kQ4nxGroup;
                        _mm512_storeu_ps(dst_g, _mm512_fmadd_ps(vcoeff, load_i8_16_as_f32_v(qg), _mm512_loadu_ps(dst_g)));
                        _mm512_storeu_ps(dst_g + 16, _mm512_fmadd_ps(vcoeff, load_i8_16_as_f32_v(qg + 16), _mm512_loadu_ps(dst_g + 16)));
                    }
                }
                if (use_bf16_dot) {
                    pack_q_abs_pe_to_bf16_576(qa, qp, q_bf16_all + h * 576);
                }
            }
        });

        constexpr size_t kKvTile = 256;
        const size_t num_parts = std::min<size_t>(
            pool_.num_threads(),
            std::max<size_t>(1, (kv_len + kKvTile - 1) / kKvTile));
        const size_t part_head_elems = num_parts * n_heads;
        const size_t part_y_elems = num_parts * n_heads * kv_lora;
        if (mla_shared_part_m_buf_.size() < part_head_elems) {
            mla_shared_part_m_buf_.resize(part_head_elems);
        }
        if (mla_shared_part_l_buf_.size() < part_head_elems) {
            mla_shared_part_l_buf_.resize(part_head_elems);
        }
        if (mla_shared_part_y_buf_.size() < part_y_elems) {
            mla_shared_part_y_buf_.resize(part_y_elems);
        }
        std::fill_n(mla_shared_part_m_buf_.data(), part_head_elems, -INFINITY);
        std::memset(mla_shared_part_l_buf_.data(), 0, part_head_elems * sizeof(float));
        std::memset(mla_shared_part_y_buf_.data(), 0, part_y_elems * sizeof(float));
        float* part_m_ptr = mla_shared_part_m_buf_.data();
        float* part_l_ptr = mla_shared_part_l_buf_.data();
        float* part_y_ptr = mla_shared_part_y_buf_.data();

        pool_.parallel_for(num_parts, 1, [&](size_t pb, size_t pe) {
            alignas(64) float scores[kKvTile];
            alignas(64) float probs[kKvTile];
            for (size_t p = pb; p < pe; ++p) {
                const size_t kv_b = (kv_len * p) / num_parts;
                const size_t kv_e = (kv_len * (p + 1)) / num_parts;
                float* pm_base = part_m_ptr + p * n_heads;
                float* pl_base = part_l_ptr + p * n_heads;
                float* py_base = part_y_ptr + p * (n_heads * kv_lora);

                for (size_t tile_b = kv_b; tile_b < kv_e; tile_b += kKvTile) {
                    const size_t tile_len = std::min(kKvTile, kv_e - tile_b);
                    for (size_t h = 0; h < n_heads; ++h) {
                        const float* qa = q_abs_all_ptr + h * kv_lora;
                        const float* qp = q_pe_all_ptr + h * qk_pe;
                        float tile_max = -INFINITY;
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                        if (use_bf16_dot) {
                            const bf16_t* q_bf16 = q_bf16_all + h * 576;
                            for (size_t s = 0; s < tile_len; ++s) {
                                const bf16_t* slot = cache_base + (tile_b + s) * 576;
                                const float sc = dot_bf16_576_avx512bf16(q_bf16, slot) * softmax_scale;
                                scores[s] = sc;
                                if (sc > tile_max) tile_max = sc;
                            }
                        } else
#endif
                        {
                            for (size_t s = 0; s < tile_len; ++s) {
                                const bf16_t* slot = cache_base + (tile_b + s) * latent_width;
                                __m512 acc0 = _mm512_setzero_ps();
                                __m512 acc1 = _mm512_setzero_ps();
                                for (size_t r = 0; r < kv_lora; r += 32) {
                                    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qa + r), load_bf16_16_as_f32_v(slot + r), acc0);
                                    acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qa + r + 16), load_bf16_16_as_f32_v(slot + r + 16), acc1);
                                }
                                for (size_t qpi = 0; qpi < qk_pe; qpi += 16) {
                                    acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp + qpi), load_bf16_16_as_f32_v(slot + kv_lora + qpi), acc0);
                                }
                                const float sc = hsum_f32_v(_mm512_add_ps(acc0, acc1)) * softmax_scale;
                                scores[s] = sc;
                                if (sc > tile_max) tile_max = sc;
                            }
                        }

                        const float m_old = pm_base[h];
                        const float l_old = pl_base[h];
                        const float m_new = std::max(m_old, tile_max);
                        const float alpha = (l_old > 0.0f) ? std::exp(m_old - m_new) : 0.0f;
                        float* py = py_base + h * kv_lora;
                        if (alpha != 1.0f && l_old > 0.0f) {
                            const __m512 va = _mm512_set1_ps(alpha);
                            for (size_t r = 0; r < kv_lora; r += 16) {
                                _mm512_storeu_ps(py + r, _mm512_mul_ps(_mm512_loadu_ps(py + r), va));
                            }
                        }

                        const __m512 vm = _mm512_set1_ps(m_new);
                        double tile_l = 0.0;
                        size_t s = 0;
                        for (; s + 16 <= tile_len; s += 16) {
                            const __m512 wv = exp_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + s), vm));
                            _mm512_storeu_ps(probs + s, wv);
                            tile_l += static_cast<double>(hsum_f32_v(wv));
                        }
                        for (; s < tile_len; ++s) {
                            const float w = std::exp(scores[s] - m_new);
                            probs[s] = w;
                            tile_l += static_cast<double>(w);
                        }

                        for (size_t s2 = 0; s2 < tile_len; ++s2) {
                            const __m512 vw = _mm512_set1_ps(probs[s2]);
                            const bf16_t* slot = cache_base + (tile_b + s2) * latent_width;
                            for (size_t r = 0; r < kv_lora; r += 32) {
                                _mm512_storeu_ps(py + r, _mm512_fmadd_ps(vw, load_bf16_16_as_f32_v(slot + r), _mm512_loadu_ps(py + r)));
                                _mm512_storeu_ps(py + r + 16, _mm512_fmadd_ps(vw, load_bf16_16_as_f32_v(slot + r + 16), _mm512_loadu_ps(py + r + 16)));
                            }
                        }
                        pm_base[h] = m_new;
                        pl_base[h] = l_old * alpha + static_cast<float>(tile_l);
                    }
                }
            }
        });

        pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
            alignas(64) float attn_lat[512];
            for (size_t h = h_begin; h < h_end; ++h) {
                float m_tot = -INFINITY;
                for (size_t p = 0; p < num_parts; ++p) {
                    if (part_l_ptr[p * n_heads + h] > 0.0f) {
                        m_tot = std::max(m_tot, part_m_ptr[p * n_heads + h]);
                    }
                }
                std::memset(attn_lat, 0, sizeof(attn_lat));
                float l_tot = 0.0f;
                for (size_t p = 0; p < num_parts; ++p) {
                    const float lp = part_l_ptr[p * n_heads + h];
                    if (!(lp > 0.0f)) continue;
                    const float w = std::exp(part_m_ptr[p * n_heads + h] - m_tot);
                    l_tot += lp * w;
                    const __m512 vw = _mm512_set1_ps(w);
                    const float* py = part_y_ptr + (p * n_heads + h) * kv_lora;
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        _mm512_storeu_ps(
                            attn_lat + r,
                            _mm512_fmadd_ps(vw, _mm512_loadu_ps(py + r), _mm512_loadu_ps(attn_lat + r)));
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                const __m512 vinv = _mm512_set1_ps(inv_l);
                for (size_t r = 0; r < kv_lora; r += 16) {
                    _mm512_storeu_ps(attn_lat + r, _mm512_mul_ps(_mm512_loadu_ps(attn_lat + r), vinv));
                }

                project_w_uv_gated_1tok(
                    attn_lat,
                    m.w_uv.q + h * (v_dim * kv_lora),
                    m.w_uv.scale + h * (v_dim * uv_groups),
                    g_raw + h * v_dim,
                    ctx_out + h * v_dim,
                    v_dim,
                    kv_lora);
            }
        });
        return;
    }

    if (mla_step_scores_buf_.size() < n_heads * kv_len) {
        mla_step_scores_buf_.resize(n_heads * kv_len);
    }
    pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
        alignas(64) float q_abs[512];
        alignas(64) float q_pe_f[64];
        alignas(64) float attn_lat[512];

        for (size_t h = h_begin; h < h_end; ++h) {
            float* scores = mla_step_scores_buf_.data() + h * kv_len;
            const bf16_t* qh = q_buf + h * q_hd;
            for (size_t i = 0; i < qk_pe; i += 16) {
                _mm512_storeu_ps(q_pe_f + i, load_bf16_16_as_f32_v(qh + qk_nope + i));
            }

            // Matrix absorption: q_abs[r] = sum_{d=0..127} q_nope[d] * W_UK[h, d, r]
            std::memset(q_abs, 0, sizeof(q_abs));
            const int8_t* uk_q = m.w_uk.q + h * (qk_nope * kv_lora);
            const float* uk_s = m.w_uk.scale + h * (qk_nope * uk_groups);
            for (size_t d = 0; d < qk_nope; ++d) {
                const float qd = bf16_to_f32(qh[d]);
                const int8_t* uk_row_q = uk_q + d * kv_lora;
                const float* uk_row_s = uk_s + d * uk_groups;
                for (size_t g = 0; g < uk_groups; ++g) {
                    const __m512 vcoeff = _mm512_set1_ps(qd * uk_row_s[g]);
                    const int8_t* qg = uk_row_q + g * kQ4nxGroup;
                    float* dst_g = q_abs + g * kQ4nxGroup;
                    _mm512_storeu_ps(dst_g, _mm512_fmadd_ps(vcoeff, load_i8_16_as_f32_v(qg), _mm512_loadu_ps(dst_g)));
                    _mm512_storeu_ps(dst_g + 16, _mm512_fmadd_ps(vcoeff, load_i8_16_as_f32_v(qg + 16), _mm512_loadu_ps(dst_g + 16)));
                }
            }

            // Causal attention scores over latent KV cache
            float max_score = -INFINITY;
#if defined(_MSC_VER) || defined(__AVX512BF16__)
            if (zen5_cpu_features().avx512_bf16 && latent_width == 576) {
                alignas(64) bf16_t q_bf16[576];
                pack_q_abs_pe_to_bf16_576(q_abs, q_pe_f, q_bf16);
                for (size_t t = 0; t < kv_len; ++t) {
                    const bf16_t* slot = cache_base + t * 576;
                    const float s = dot_bf16_576_avx512bf16(q_bf16, slot) * softmax_scale;
                    scores[t] = s;
                    if (s > max_score) max_score = s;
                }
            } else
#endif
            {
                for (size_t t = 0; t < kv_len; ++t) {
                    const bf16_t* slot = cache_base + t * latent_width;
                    __m512 acc0 = _mm512_setzero_ps();
                    __m512 acc1 = _mm512_setzero_ps();
                    for (size_t r = 0; r < kv_lora; r += 32) {
                        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_abs + r), load_bf16_16_as_f32_v(slot + r), acc0);
                        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(q_abs + r + 16), load_bf16_16_as_f32_v(slot + r + 16), acc1);
                    }
                    for (size_t p = 0; p < qk_pe; p += 16) {
                        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(q_pe_f + p), load_bf16_16_as_f32_v(slot + kv_lora + p), acc0);
                    }
                    const float s = hsum_f32_v(_mm512_add_ps(acc0, acc1)) * softmax_scale;
                    scores[t] = s;
                    if (s > max_score) max_score = s;
                }
            }

            double sum_exp = 0.0;
            for (size_t t = 0; t < kv_len; ++t) {
                const float w = std::exp(scores[t] - max_score);
                scores[t] = w;
                sum_exp += static_cast<double>(w);
            }
            const float inv_sum = 1.0f / static_cast<float>(sum_exp);
            for (size_t t = 0; t < kv_len; ++t) {
                scores[t] *= inv_sum;
            }

            // Weighted latent context (computed in BF16-consistent probabilities)
            std::memset(attn_lat, 0, sizeof(attn_lat));
            for (size_t t = 0; t < kv_len; ++t) {
                const __m512 vp = _mm512_set1_ps(bf16_to_f32(f32_to_bf16_rne(scores[t])));
                const bf16_t* slot = cache_base + t * latent_width;
                for (size_t r = 0; r < kv_lora; r += 32) {
                    _mm512_storeu_ps(
                        attn_lat + r,
                        _mm512_fmadd_ps(vp, load_bf16_16_as_f32_v(slot + r), _mm512_loadu_ps(attn_lat + r)));
                    _mm512_storeu_ps(
                        attn_lat + r + 16,
                        _mm512_fmadd_ps(vp, load_bf16_16_as_f32_v(slot + r + 16), _mm512_loadu_ps(attn_lat + r + 16)));
                }
            }

            // Project latent context back to head output: ctx[d] = sum_r W_UV[h, d, r] * attn_lat[r]
            project_w_uv_gated_1tok(
                attn_lat,
                m.w_uv.q + h * (v_dim * kv_lora),
                m.w_uv.scale + h * (v_dim * uv_groups),
                g_raw + h * v_dim,
                ctx_out + h * v_dim,
                v_dim,
                kv_lora);
        }
    });
}

void RaonModel::run_mla_attn_step(
    size_t layer_idx,
    size_t kv_len,
    const bf16_t* q_buf,
    const bf16_t* g_raw,
    bf16_t* ctx_out) {
    run_mla_attn_step_for_layer(layers_[layer_idx], kv_len, q_buf, g_raw, ctx_out);
}

void RaonModel::run_mla_step(
    size_t layer_idx,
    const bf16_t* branch_in,
    bf16_t* branch_out) {
    const auto& lw = layers_[layer_idx];
    const auto& m = lw.mla;
    const size_t g_offset = cfg_.q_lora_rank + cfg_.kv_lora_rank + cfg_.qk_rope_head_dim;

    linear_->linear_q4k(branch_in, m.qkv_a_g_proj, mla_in_proj_buf_.data(), 1);
    prepare_mla_q_and_kv(lw, static_cast<size_t>(current_ctx_len_), mla_in_proj_buf_.data(), mla_q_lat_buf_.data());
    linear_->linear_q4k(mla_q_lat_buf_.data(), m.q_b_proj, mla_q_buf_.data(), 1);

    run_mla_attn_step(
        layer_idx,
        static_cast<size_t>(current_ctx_len_) + 1,
        mla_q_buf_.data(),
        mla_in_proj_buf_.data() + g_offset,
        mla_ctx_buf_.data());

    linear_->linear_q4k(mla_ctx_buf_.data(), m.o_proj, branch_out, 1);
}

void RaonModel::run_mla_batch(
    size_t layer_idx,
    size_t ctx_start,
    size_t T,
    const bf16_t* mla_q_batch,
    const bf16_t* mla_in_batch,
    size_t mla_in_dim,
    size_t g_offset,
    bf16_t* mla_ctx_batch) {
    const auto& lw = layers_[layer_idx];
    const auto& m = lw.mla;
    const size_t n_heads = cfg_.num_attention_heads;  // 32
    const size_t kv_lora = cfg_.kv_lora_rank;         // 512
    const size_t qk_nope = cfg_.qk_nope_head_dim;     // 128
    const size_t qk_pe = cfg_.qk_rope_head_dim;       // 64
    const size_t v_dim = cfg_.v_head_dim;             // 128
    const size_t q_hd = qk_nope + qk_pe;              // 192
    const size_t q_dim = n_heads * q_hd;              // 6144
    const size_t ctx_dim = n_heads * v_dim;           // 4096
    const size_t latent_width = kv_lora + qk_pe;      // 576
    const bf16_t* cache_base = mla_latent_cache_[lw.mla_cache_idx].data();
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(q_hd));

    const size_t uk_groups = kv_lora / kQ4nxGroup;
    const size_t uv_groups = kv_lora / kQ4nxGroup;
    const size_t max_kv = ctx_start + T;

    if (max_kv > 2048) {
        // Shared-KV L2-tiled online softmax across all 32 heads for Long-Prefix + Short-Delta turns.
        std::vector<float> q_abs_all(n_heads * T * kv_lora, 0.0f);
        std::vector<float> q_pe_all(n_heads * T * qk_pe, 0.0f);
        const bool use_bf16_dot =
#if defined(_MSC_VER) || defined(__AVX512BF16__)
            zen5_cpu_features().avx512_bf16 && (latent_width == 576);
#else
            false;
#endif
        std::vector<bf16_t> q_bf16_all(use_bf16_dot ? (n_heads * T * 576) : 0);

        pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
            std::vector<float> uk_f32(qk_nope * kv_lora);
            for (size_t h = h_begin; h < h_end; ++h) {
                const int8_t* uk_q = m.w_uk.q + h * (qk_nope * kv_lora);
                const float* uk_s = m.w_uk.scale + h * (qk_nope * uk_groups);
                for (size_t d = 0; d < qk_nope; ++d) {
                    const int8_t* rq = uk_q + d * kv_lora;
                    const float* rs = uk_s + d * uk_groups;
                    float* dst = uk_f32.data() + d * kv_lora;
                    for (size_t g = 0; g < uk_groups; ++g) {
                        const __m512 vs = _mm512_set1_ps(rs[g]);
                        const int8_t* qg = rq + g * kQ4nxGroup;
                        _mm512_storeu_ps(dst + g * kQ4nxGroup, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg)));
                        _mm512_storeu_ps(dst + g * kQ4nxGroup + 16, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg + 16)));
                    }
                }

                float* qa_h = q_abs_all.data() + h * T * kv_lora;
                float* qp_h = q_pe_all.data() + h * T * qk_pe;
                size_t t0 = 0;
                for (; t0 + 4 <= T; t0 += 4) {
                    const bf16_t* qh0 = mla_q_batch + (t0 + 0) * q_dim + h * q_hd;
                    const bf16_t* qh1 = mla_q_batch + (t0 + 1) * q_dim + h * q_hd;
                    const bf16_t* qh2 = mla_q_batch + (t0 + 2) * q_dim + h * q_hd;
                    const bf16_t* qh3 = mla_q_batch + (t0 + 3) * q_dim + h * q_hd;
                    for (size_t i = 0; i < qk_pe; i += 16) {
                        _mm512_storeu_ps(qp_h + (t0 + 0) * qk_pe + i, load_bf16_16_as_f32_v(qh0 + qk_nope + i));
                        _mm512_storeu_ps(qp_h + (t0 + 1) * qk_pe + i, load_bf16_16_as_f32_v(qh1 + qk_nope + i));
                        _mm512_storeu_ps(qp_h + (t0 + 2) * qk_pe + i, load_bf16_16_as_f32_v(qh2 + qk_nope + i));
                        _mm512_storeu_ps(qp_h + (t0 + 3) * qk_pe + i, load_bf16_16_as_f32_v(qh3 + qk_nope + i));
                    }
                    float* qa0 = qa_h + (t0 + 0) * kv_lora;
                    float* qa1 = qa_h + (t0 + 1) * kv_lora;
                    float* qa2 = qa_h + (t0 + 2) * kv_lora;
                    float* qa3 = qa_h + (t0 + 3) * kv_lora;
                    for (size_t d = 0; d < qk_nope; ++d) {
                        const __m512 vq0 = _mm512_set1_ps(bf16_to_f32(qh0[d]));
                        const __m512 vq1 = _mm512_set1_ps(bf16_to_f32(qh1[d]));
                        const __m512 vq2 = _mm512_set1_ps(bf16_to_f32(qh2[d]));
                        const __m512 vq3 = _mm512_set1_ps(bf16_to_f32(qh3[d]));
                        const float* wu_row = uk_f32.data() + d * kv_lora;
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            const __m512 wu = _mm512_loadu_ps(wu_row + r);
                            _mm512_storeu_ps(qa0 + r, _mm512_fmadd_ps(vq0, wu, _mm512_loadu_ps(qa0 + r)));
                            _mm512_storeu_ps(qa1 + r, _mm512_fmadd_ps(vq1, wu, _mm512_loadu_ps(qa1 + r)));
                            _mm512_storeu_ps(qa2 + r, _mm512_fmadd_ps(vq2, wu, _mm512_loadu_ps(qa2 + r)));
                            _mm512_storeu_ps(qa3 + r, _mm512_fmadd_ps(vq3, wu, _mm512_loadu_ps(qa3 + r)));
                        }
                    }
                }
                for (; t0 < T; ++t0) {
                    const bf16_t* qh = mla_q_batch + t0 * q_dim + h * q_hd;
                    for (size_t i = 0; i < qk_pe; i += 16) {
                        _mm512_storeu_ps(qp_h + t0 * qk_pe + i, load_bf16_16_as_f32_v(qh + qk_nope + i));
                    }
                    float* qa = qa_h + t0 * kv_lora;
                    for (size_t d = 0; d < qk_nope; ++d) {
                        const __m512 vq = _mm512_set1_ps(bf16_to_f32(qh[d]));
                        const float* wu_row = uk_f32.data() + d * kv_lora;
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            _mm512_storeu_ps(qa + r, _mm512_fmadd_ps(vq, _mm512_loadu_ps(wu_row + r), _mm512_loadu_ps(qa + r)));
                        }
                    }
                }
                if (use_bf16_dot) {
                    for (size_t t = 0; t < T; ++t) {
                        pack_q_abs_pe_to_bf16_576(
                            qa_h + t * kv_lora,
                            qp_h + t * qk_pe,
                            q_bf16_all.data() + (h * T + t) * 576);
                    }
                }
            }
        });

        constexpr size_t kKvTile = 256;
        const size_t num_parts = std::min<size_t>(
            pool_.num_threads(),
            std::max<size_t>(1, (max_kv + kKvTile - 1) / kKvTile));
        const size_t ht_count = n_heads * T;
        std::vector<float> part_m(num_parts * ht_count, -INFINITY);
        std::vector<float> part_l(num_parts * ht_count, 0.0f);
        std::vector<float> part_y(num_parts * ht_count * kv_lora, 0.0f);

        pool_.parallel_for(num_parts, 1, [&](size_t pb, size_t pe) {
            alignas(64) float scores[kKvTile];
            alignas(64) float probs[kKvTile];
            alignas(64) float scores1[kKvTile];
            alignas(64) float probs1[kKvTile];
            for (size_t p = pb; p < pe; ++p) {
                const size_t kv_b = (max_kv * p) / num_parts;
                const size_t kv_e = (max_kv * (p + 1)) / num_parts;
                float* pm_base = part_m.data() + p * ht_count;
                float* pl_base = part_l.data() + p * ht_count;
                float* py_base = part_y.data() + p * ht_count * kv_lora;

                for (size_t tile_b = kv_b; tile_b < kv_e; tile_b += kKvTile) {
                    const size_t tile_len = std::min(kKvTile, kv_e - tile_b);
                    for (size_t h = 0; h < n_heads; ++h) {
                        const float* qa_h = q_abs_all.data() + h * T * kv_lora;
                        const float* qp_h = q_pe_all.data() + h * T * qk_pe;
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                        if (use_bf16_dot && T == 2 && (tile_b + tile_len) <= (ctx_start + 1)) {
                            const bf16_t* q0 = q_bf16_all.data() + (h * 2 + 0) * 576;
                            const bf16_t* q1 = q_bf16_all.data() + (h * 2 + 1) * 576;
                            float tile_max0 = -INFINITY;
                            float tile_max1 = -INFINITY;
                            for (size_t s = 0; s < tile_len; ++s) {
                                const bf16_t* slot = cache_base + (tile_b + s) * 576;
                                __m512 a0_0 = _mm512_setzero_ps(), a0_1 = _mm512_setzero_ps();
                                __m512 a1_0 = _mm512_setzero_ps(), a1_1 = _mm512_setzero_ps();
                                for (size_t r = 0; r < 512; r += 64) {
                                    const __m512i k0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + r));
                                    const __m512i k1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + r + 32));
                                    a0_0 = dpbf16_32_v(a0_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q0 + r)), k0);
                                    a0_1 = dpbf16_32_v(a0_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q0 + r + 32)), k1);
                                    a1_0 = dpbf16_32_v(a1_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q1 + r)), k0);
                                    a1_1 = dpbf16_32_v(a1_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q1 + r + 32)), k1);
                                }
                                const __m512i kp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + 512));
                                const __m512i kp1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + 544));
                                a0_0 = dpbf16_32_v(a0_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q0 + 512)), kp0);
                                a0_1 = dpbf16_32_v(a0_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q0 + 544)), kp1);
                                a1_0 = dpbf16_32_v(a1_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q1 + 512)), kp0);
                                a1_1 = dpbf16_32_v(a1_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q1 + 544)), kp1);
                                const float sc0 = hsum_f32_v(_mm512_add_ps(a0_0, a0_1)) * softmax_scale;
                                const float sc1 = hsum_f32_v(_mm512_add_ps(a1_0, a1_1)) * softmax_scale;
                                scores[s] = sc0;
                                scores1[s] = sc1;
                                if (sc0 > tile_max0) tile_max0 = sc0;
                                if (sc1 > tile_max1) tile_max1 = sc1;
                            }

                            const size_t ht0 = h * 2 + 0;
                            const size_t ht1 = h * 2 + 1;
                            const float m_old0 = pm_base[ht0], l_old0 = pl_base[ht0];
                            const float m_old1 = pm_base[ht1], l_old1 = pl_base[ht1];
                            const float m_new0 = std::max(m_old0, tile_max0);
                            const float m_new1 = std::max(m_old1, tile_max1);
                            const float alpha0 = (l_old0 > 0.0f) ? std::exp(m_old0 - m_new0) : 0.0f;
                            const float alpha1 = (l_old1 > 0.0f) ? std::exp(m_old1 - m_new1) : 0.0f;
                            float* py0 = py_base + ht0 * kv_lora;
                            float* py1 = py_base + ht1 * kv_lora;
                            if (alpha0 != 1.0f && l_old0 > 0.0f) {
                                const __m512 va0 = _mm512_set1_ps(alpha0);
                                for (size_t r = 0; r < kv_lora; r += 16) {
                                    _mm512_storeu_ps(py0 + r, _mm512_mul_ps(_mm512_loadu_ps(py0 + r), va0));
                                }
                            }
                            if (alpha1 != 1.0f && l_old1 > 0.0f) {
                                const __m512 va1 = _mm512_set1_ps(alpha1);
                                for (size_t r = 0; r < kv_lora; r += 16) {
                                    _mm512_storeu_ps(py1 + r, _mm512_mul_ps(_mm512_loadu_ps(py1 + r), va1));
                                }
                            }

                            const __m512 vm0 = _mm512_set1_ps(m_new0);
                            const __m512 vm1 = _mm512_set1_ps(m_new1);
                            double tile_l0 = 0.0, tile_l1 = 0.0;
                            size_t s = 0;
                            for (; s + 16 <= tile_len; s += 16) {
                                const __m512 wv0 = exp_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + s), vm0));
                                const __m512 wv1 = exp_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores1 + s), vm1));
                                _mm512_storeu_ps(probs + s, wv0);
                                _mm512_storeu_ps(probs1 + s, wv1);
                                tile_l0 += static_cast<double>(hsum_f32_v(wv0));
                                tile_l1 += static_cast<double>(hsum_f32_v(wv1));
                            }
                            for (; s < tile_len; ++s) {
                                const float w0 = std::exp(scores[s] - m_new0);
                                const float w1 = std::exp(scores1[s] - m_new1);
                                probs[s] = w0;
                                probs1[s] = w1;
                                tile_l0 += static_cast<double>(w0);
                                tile_l1 += static_cast<double>(w1);
                            }

                            for (size_t s2 = 0; s2 < tile_len; ++s2) {
                                const __m512 vw0 = _mm512_set1_ps(probs[s2]);
                                const __m512 vw1 = _mm512_set1_ps(probs1[s2]);
                                const bf16_t* slot = cache_base + (tile_b + s2) * 576;
                                for (size_t r = 0; r < kv_lora; r += 32) {
                                    const __m512 k_lo = load_bf16_16_as_f32_v(slot + r);
                                    const __m512 k_hi = load_bf16_16_as_f32_v(slot + r + 16);
                                    _mm512_storeu_ps(py0 + r, _mm512_fmadd_ps(vw0, k_lo, _mm512_loadu_ps(py0 + r)));
                                    _mm512_storeu_ps(py0 + r + 16, _mm512_fmadd_ps(vw0, k_hi, _mm512_loadu_ps(py0 + r + 16)));
                                    _mm512_storeu_ps(py1 + r, _mm512_fmadd_ps(vw1, k_lo, _mm512_loadu_ps(py1 + r)));
                                    _mm512_storeu_ps(py1 + r + 16, _mm512_fmadd_ps(vw1, k_hi, _mm512_loadu_ps(py1 + r + 16)));
                                }
                            }
                            pm_base[ht0] = m_new0;
                            pl_base[ht0] = l_old0 * alpha0 + static_cast<float>(tile_l0);
                            pm_base[ht1] = m_new1;
                            pl_base[ht1] = l_old1 * alpha1 + static_cast<float>(tile_l1);
                            continue;
                        }
#endif
                        for (size_t t = 0; t < T; ++t) {
                            const size_t q_limit = ctx_start + t + 1;
                            if (tile_b >= q_limit) continue;
                            const size_t active_len = std::min(tile_len, q_limit - tile_b);
                            const float* qa = qa_h + t * kv_lora;
                            const float* qp = qp_h + t * qk_pe;
                            float tile_max = -INFINITY;
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                            if (use_bf16_dot) {
                                const bf16_t* q_bf16 = q_bf16_all.data() + (h * T + t) * 576;
                                for (size_t s = 0; s < active_len; ++s) {
                                    const bf16_t* slot = cache_base + (tile_b + s) * 576;
                                    const float sc = dot_bf16_576_avx512bf16(q_bf16, slot) * softmax_scale;
                                    scores[s] = sc;
                                    if (sc > tile_max) tile_max = sc;
                                }
                            } else
#endif
                            {
                                for (size_t s = 0; s < active_len; ++s) {
                                    const bf16_t* slot = cache_base + (tile_b + s) * latent_width;
                                    __m512 acc0 = _mm512_setzero_ps();
                                    __m512 acc1 = _mm512_setzero_ps();
                                    for (size_t r = 0; r < kv_lora; r += 32) {
                                        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qa + r), load_bf16_16_as_f32_v(slot + r), acc0);
                                        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qa + r + 16), load_bf16_16_as_f32_v(slot + r + 16), acc1);
                                    }
                                    for (size_t qpi = 0; qpi < qk_pe; qpi += 16) {
                                        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp + qpi), load_bf16_16_as_f32_v(slot + kv_lora + qpi), acc0);
                                    }
                                    const float sc = hsum_f32_v(_mm512_add_ps(acc0, acc1)) * softmax_scale;
                                    scores[s] = sc;
                                    if (sc > tile_max) tile_max = sc;
                                }
                            }

                            const size_t ht = h * T + t;
                            const float m_old = pm_base[ht];
                            const float l_old = pl_base[ht];
                            const float m_new = std::max(m_old, tile_max);
                            const float alpha = (l_old > 0.0f) ? std::exp(m_old - m_new) : 0.0f;
                            float* py = py_base + ht * kv_lora;
                            if (alpha != 1.0f && l_old > 0.0f) {
                                const __m512 va = _mm512_set1_ps(alpha);
                                for (size_t r = 0; r < kv_lora; r += 16) {
                                    _mm512_storeu_ps(py + r, _mm512_mul_ps(_mm512_loadu_ps(py + r), va));
                                }
                            }

                            const __m512 vm = _mm512_set1_ps(m_new);
                            double tile_l = 0.0;
                            size_t s = 0;
                            for (; s + 16 <= active_len; s += 16) {
                                const __m512 wv = exp_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(scores + s), vm));
                                _mm512_storeu_ps(probs + s, wv);
                                tile_l += static_cast<double>(hsum_f32_v(wv));
                            }
                            for (; s < active_len; ++s) {
                                const float w = std::exp(scores[s] - m_new);
                                probs[s] = w;
                                tile_l += static_cast<double>(w);
                            }

                            for (size_t s2 = 0; s2 < active_len; ++s2) {
                                const __m512 vw = _mm512_set1_ps(probs[s2]);
                                const bf16_t* slot = cache_base + (tile_b + s2) * latent_width;
                                for (size_t r = 0; r < kv_lora; r += 32) {
                                    _mm512_storeu_ps(py + r, _mm512_fmadd_ps(vw, load_bf16_16_as_f32_v(slot + r), _mm512_loadu_ps(py + r)));
                                    _mm512_storeu_ps(py + r + 16, _mm512_fmadd_ps(vw, load_bf16_16_as_f32_v(slot + r + 16), _mm512_loadu_ps(py + r + 16)));
                                }
                            }
                            pm_base[ht] = m_new;
                            pl_base[ht] = l_old * alpha + static_cast<float>(tile_l);
                        }
                    }
                }
            }
        });

        pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
            std::vector<float> uv_f32(v_dim * kv_lora);
            std::vector<float> attn_lat_batch(T * kv_lora);
            for (size_t h = h_begin; h < h_end; ++h) {
                for (size_t t = 0; t < T; ++t) {
                    const size_t ht = h * T + t;
                    float m_tot = -INFINITY;
                    for (size_t p = 0; p < num_parts; ++p) {
                        if (part_l[p * ht_count + ht] > 0.0f) {
                            m_tot = std::max(m_tot, part_m[p * ht_count + ht]);
                        }
                    }
                    float* al = attn_lat_batch.data() + t * kv_lora;
                    std::memset(al, 0, kv_lora * sizeof(float));
                    float l_tot = 0.0f;
                    for (size_t p = 0; p < num_parts; ++p) {
                        const float lp = part_l[p * ht_count + ht];
                        if (!(lp > 0.0f)) continue;
                        const float w = std::exp(part_m[p * ht_count + ht] - m_tot);
                        l_tot += lp * w;
                        const __m512 vw = _mm512_set1_ps(w);
                        const float* py = part_y.data() + (p * ht_count + ht) * kv_lora;
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            _mm512_storeu_ps(al + r, _mm512_fmadd_ps(vw, _mm512_loadu_ps(py + r), _mm512_loadu_ps(al + r)));
                        }
                    }
                    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                    const __m512 vinv = _mm512_set1_ps(inv_l);
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        _mm512_storeu_ps(al + r, _mm512_mul_ps(_mm512_loadu_ps(al + r), vinv));
                    }
                }

                const int8_t* uv_q = m.w_uv.q + h * (v_dim * kv_lora);
                const float* uv_s = m.w_uv.scale + h * (v_dim * uv_groups);
                for (size_t d = 0; d < v_dim; ++d) {
                    const int8_t* rq = uv_q + d * kv_lora;
                    const float* rs = uv_s + d * uv_groups;
                    float* dst = uv_f32.data() + d * kv_lora;
                    for (size_t g = 0; g < uv_groups; ++g) {
                        const __m512 vs = _mm512_set1_ps(rs[g]);
                        const int8_t* qg = rq + g * kQ4nxGroup;
                        _mm512_storeu_ps(dst + g * kQ4nxGroup, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg)));
                        _mm512_storeu_ps(dst + g * kQ4nxGroup + 16, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg + 16)));
                    }
                }

                size_t t0 = 0;
                for (; t0 + 4 <= T; t0 += 4) {
                    const float* al0 = attn_lat_batch.data() + (t0 + 0) * kv_lora;
                    const float* al1 = attn_lat_batch.data() + (t0 + 1) * kv_lora;
                    const float* al2 = attn_lat_batch.data() + (t0 + 2) * kv_lora;
                    const float* al3 = attn_lat_batch.data() + (t0 + 3) * kv_lora;
                    const bf16_t* gh0 = mla_in_batch + (t0 + 0) * mla_in_dim + g_offset + h * v_dim;
                    const bf16_t* gh1 = mla_in_batch + (t0 + 1) * mla_in_dim + g_offset + h * v_dim;
                    const bf16_t* gh2 = mla_in_batch + (t0 + 2) * mla_in_dim + g_offset + h * v_dim;
                    const bf16_t* gh3 = mla_in_batch + (t0 + 3) * mla_in_dim + g_offset + h * v_dim;
                    bf16_t* dst0 = mla_ctx_batch + (t0 + 0) * ctx_dim + h * v_dim;
                    bf16_t* dst1 = mla_ctx_batch + (t0 + 1) * ctx_dim + h * v_dim;
                    bf16_t* dst2 = mla_ctx_batch + (t0 + 2) * ctx_dim + h * v_dim;
                    bf16_t* dst3 = mla_ctx_batch + (t0 + 3) * ctx_dim + h * v_dim;
                    for (size_t d = 0; d < v_dim; ++d) {
                        const float* uv_row = uv_f32.data() + d * kv_lora;
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            const __m512 wv = _mm512_loadu_ps(uv_row + r);
                            a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al0 + r), a0);
                            a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al1 + r), a1);
                            a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al2 + r), a2);
                            a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al3 + r), a3);
                        }
                        auto apply_gate = [](float val, bf16_t g_raw) noexcept -> bf16_t {
                            const bf16_t ctx_bf16 = f32_to_bf16_rne(val);
                            const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(g_raw)));
                            return f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
                        };
                        dst0[d] = apply_gate(hsum_f32_v(a0), gh0[d]);
                        dst1[d] = apply_gate(hsum_f32_v(a1), gh1[d]);
                        dst2[d] = apply_gate(hsum_f32_v(a2), gh2[d]);
                        dst3[d] = apply_gate(hsum_f32_v(a3), gh3[d]);
                    }
                }
                for (; t0 < T; ++t0) {
                    const float* al = attn_lat_batch.data() + t0 * kv_lora;
                    const bf16_t* gh = mla_in_batch + t0 * mla_in_dim + g_offset + h * v_dim;
                    bf16_t* dst = mla_ctx_batch + t0 * ctx_dim + h * v_dim;
                    for (size_t d = 0; d < v_dim; ++d) {
                        const float* uv_row = uv_f32.data() + d * kv_lora;
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                        for (size_t r = 0; r < kv_lora; r += 32) {
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(uv_row + r), _mm512_loadu_ps(al + r), a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(uv_row + r + 16), _mm512_loadu_ps(al + r + 16), a1);
                        }
                        const bf16_t ctx_bf16 = f32_to_bf16_rne(hsum_f32_v(_mm512_add_ps(a0, a1)));
                        const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(gh[d])));
                        dst[d] = f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
                    }
                }
            }
        });
        return;
    }

    // Head-outer parallel loop: keeps dequantized W_UK[h] and W_UV[h] (256 KiB each) hot in L2 cache!
    pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
        std::vector<float> uk_f32(qk_nope * kv_lora);
        std::vector<float> uv_f32(v_dim * kv_lora);
        std::vector<float> q_abs_batch(T * kv_lora);
        std::vector<float> q_pe_batch(T * qk_pe);
        std::vector<float> attn_lat_batch(T * kv_lora);
        std::vector<float> scores(4 * max_kv);

        for (size_t h = h_begin; h < h_end; ++h) {
            // 1. Dequantize W_UK[h] ONCE into L2-resident FP32
            const int8_t* uk_q = m.w_uk.q + h * (qk_nope * kv_lora);
            const float* uk_s = m.w_uk.scale + h * (qk_nope * uk_groups);
            for (size_t d = 0; d < qk_nope; ++d) {
                const int8_t* rq = uk_q + d * kv_lora;
                const float* rs = uk_s + d * uk_groups;
                float* dst = uk_f32.data() + d * kv_lora;
                for (size_t g = 0; g < uk_groups; ++g) {
                    const __m512 vs = _mm512_set1_ps(rs[g]);
                    const int8_t* qg = rq + g * kQ4nxGroup;
                    _mm512_storeu_ps(dst + g * kQ4nxGroup, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg)));
                    _mm512_storeu_ps(dst + g * kQ4nxGroup + 16, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg + 16)));
                }
            }

            // 2. Absorb Q across all T tokens (4-token batched reuse of uk_f32)
            std::memset(q_abs_batch.data(), 0, q_abs_batch.size() * sizeof(float));
            size_t t0 = 0;
            for (; t0 + 4 <= T; t0 += 4) {
                const bf16_t* qh0 = mla_q_batch + (t0 + 0) * q_dim + h * q_hd;
                const bf16_t* qh1 = mla_q_batch + (t0 + 1) * q_dim + h * q_hd;
                const bf16_t* qh2 = mla_q_batch + (t0 + 2) * q_dim + h * q_hd;
                const bf16_t* qh3 = mla_q_batch + (t0 + 3) * q_dim + h * q_hd;
                for (size_t i = 0; i < qk_pe; i += 16) {
                    _mm512_storeu_ps(q_pe_batch.data() + (t0 + 0) * qk_pe + i, load_bf16_16_as_f32_v(qh0 + qk_nope + i));
                    _mm512_storeu_ps(q_pe_batch.data() + (t0 + 1) * qk_pe + i, load_bf16_16_as_f32_v(qh1 + qk_nope + i));
                    _mm512_storeu_ps(q_pe_batch.data() + (t0 + 2) * qk_pe + i, load_bf16_16_as_f32_v(qh2 + qk_nope + i));
                    _mm512_storeu_ps(q_pe_batch.data() + (t0 + 3) * qk_pe + i, load_bf16_16_as_f32_v(qh3 + qk_nope + i));
                }
                float* qa0 = q_abs_batch.data() + (t0 + 0) * kv_lora;
                float* qa1 = q_abs_batch.data() + (t0 + 1) * kv_lora;
                float* qa2 = q_abs_batch.data() + (t0 + 2) * kv_lora;
                float* qa3 = q_abs_batch.data() + (t0 + 3) * kv_lora;
                for (size_t d = 0; d < qk_nope; ++d) {
                    const __m512 vq0 = _mm512_set1_ps(bf16_to_f32(qh0[d]));
                    const __m512 vq1 = _mm512_set1_ps(bf16_to_f32(qh1[d]));
                    const __m512 vq2 = _mm512_set1_ps(bf16_to_f32(qh2[d]));
                    const __m512 vq3 = _mm512_set1_ps(bf16_to_f32(qh3[d]));
                    const float* wu_row = uk_f32.data() + d * kv_lora;
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        const __m512 wu = _mm512_loadu_ps(wu_row + r);
                        _mm512_storeu_ps(qa0 + r, _mm512_fmadd_ps(vq0, wu, _mm512_loadu_ps(qa0 + r)));
                        _mm512_storeu_ps(qa1 + r, _mm512_fmadd_ps(vq1, wu, _mm512_loadu_ps(qa1 + r)));
                        _mm512_storeu_ps(qa2 + r, _mm512_fmadd_ps(vq2, wu, _mm512_loadu_ps(qa2 + r)));
                        _mm512_storeu_ps(qa3 + r, _mm512_fmadd_ps(vq3, wu, _mm512_loadu_ps(qa3 + r)));
                    }
                }
            }
            for (; t0 < T; ++t0) {
                const bf16_t* qh = mla_q_batch + t0 * q_dim + h * q_hd;
                for (size_t i = 0; i < qk_pe; i += 16) {
                    _mm512_storeu_ps(q_pe_batch.data() + t0 * qk_pe + i, load_bf16_16_as_f32_v(qh + qk_nope + i));
                }
                float* qa = q_abs_batch.data() + t0 * kv_lora;
                for (size_t d = 0; d < qk_nope; ++d) {
                    const __m512 vq = _mm512_set1_ps(bf16_to_f32(qh[d]));
                    const float* wu_row = uk_f32.data() + d * kv_lora;
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        _mm512_storeu_ps(qa + r, _mm512_fmadd_ps(vq, _mm512_loadu_ps(wu_row + r), _mm512_loadu_ps(qa + r)));
                    }
                }
            }

            // 3. Causal latent attention (4-query & 2-query shared KV streaming)
            const bool use_bf16_dot =
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                zen5_cpu_features().avx512_bf16 && (latent_width == 576);
#else
                false;
#endif
            std::vector<bf16_t> q_bf16_batch(use_bf16_dot ? (T * 576) : 0);
            if (use_bf16_dot) {
                for (size_t t = 0; t < T; ++t) {
                    pack_q_abs_pe_to_bf16_576(
                        q_abs_batch.data() + t * kv_lora,
                        q_pe_batch.data() + t * qk_pe,
                        q_bf16_batch.data() + t * 576);
                }
            }
            std::memset(attn_lat_batch.data(), 0, attn_lat_batch.size() * sizeof(float));
            t0 = 0;
            for (; t0 + 4 <= T; t0 += 4) {
                const size_t shared_len = ctx_start + t0 + 1;
                const float* qa0 = q_abs_batch.data() + (t0 + 0) * kv_lora;
                const float* qa1 = q_abs_batch.data() + (t0 + 1) * kv_lora;
                const float* qa2 = q_abs_batch.data() + (t0 + 2) * kv_lora;
                const float* qa3 = q_abs_batch.data() + (t0 + 3) * kv_lora;
                const float* qp0 = q_pe_batch.data() + (t0 + 0) * qk_pe;
                const float* qp1 = q_pe_batch.data() + (t0 + 1) * qk_pe;
                const float* qp2 = q_pe_batch.data() + (t0 + 2) * qk_pe;
                const float* qp3 = q_pe_batch.data() + (t0 + 3) * qk_pe;
                float* sc0 = scores.data() + 0 * max_kv;
                float* sc1 = scores.data() + 1 * max_kv;
                float* sc2 = scores.data() + 2 * max_kv;
                float* sc3 = scores.data() + 3 * max_kv;

                float max_s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                if (use_bf16_dot) {
                    const bf16_t* qb0 = q_bf16_batch.data() + (t0 + 0) * 576;
                    const bf16_t* qb1 = q_bf16_batch.data() + (t0 + 1) * 576;
                    const bf16_t* qb2 = q_bf16_batch.data() + (t0 + 2) * 576;
                    const bf16_t* qb3 = q_bf16_batch.data() + (t0 + 3) * 576;
                    for (size_t s = 0; s < shared_len; ++s) {
                        const bf16_t* slot = cache_base + s * 576;
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                        for (size_t r = 0; r < 576; r += 32) {
                            const __m512i sv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + r));
                            a0 = dpbf16_32_v(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb0 + r)), sv);
                            a1 = dpbf16_32_v(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb1 + r)), sv);
                            a2 = dpbf16_32_v(a2, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb2 + r)), sv);
                            a3 = dpbf16_32_v(a3, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb3 + r)), sv);
                        }
                        const float v0 = hsum_f32_v(a0) * softmax_scale;
                        const float v1 = hsum_f32_v(a1) * softmax_scale;
                        const float v2 = hsum_f32_v(a2) * softmax_scale;
                        const float v3 = hsum_f32_v(a3) * softmax_scale;
                        sc0[s] = v0;
                        sc1[s] = v1;
                        sc2[s] = v2;
                        sc3[s] = v3;
                        if (v0 > max_s[0]) max_s[0] = v0;
                        if (v1 > max_s[1]) max_s[1] = v1;
                        if (v2 > max_s[2]) max_s[2] = v2;
                        if (v3 > max_s[3]) max_s[3] = v3;
                    }
                    for (size_t q = 1; q < 4; ++q) {
                        const bf16_t* qbq = q_bf16_batch.data() + (t0 + q) * 576;
                        float* scq = scores.data() + q * max_kv;
                        const size_t q_len = shared_len + q;
                        for (size_t s = shared_len; s < q_len; ++s) {
                            const float v = dot_bf16_576_avx512bf16(qbq, cache_base + s * 576) * softmax_scale;
                            scq[s] = v;
                            if (v > max_s[q]) max_s[q] = v;
                        }
                    }
                } else
#endif
                {
                    for (size_t s = 0; s < shared_len; ++s) {
                        const bf16_t* slot = cache_base + s * latent_width;
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            const __m512 vs = load_bf16_16_as_f32_v(slot + r);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qa0 + r), vs, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qa1 + r), vs, a1);
                            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(qa2 + r), vs, a2);
                            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(qa3 + r), vs, a3);
                        }
                        for (size_t p = 0; p < qk_pe; p += 16) {
                            const __m512 vp = load_bf16_16_as_f32_v(slot + kv_lora + p);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp0 + p), vp, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp1 + p), vp, a1);
                            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(qp2 + p), vp, a2);
                            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(qp3 + p), vp, a3);
                        }
                        const float v0 = hsum_f32_v(a0) * softmax_scale;
                        const float v1 = hsum_f32_v(a1) * softmax_scale;
                        const float v2 = hsum_f32_v(a2) * softmax_scale;
                        const float v3 = hsum_f32_v(a3) * softmax_scale;
                        sc0[s] = v0;
                        sc1[s] = v1;
                        sc2[s] = v2;
                        sc3[s] = v3;
                        if (v0 > max_s[0]) max_s[0] = v0;
                        if (v1 > max_s[1]) max_s[1] = v1;
                        if (v2 > max_s[2]) max_s[2] = v2;
                        if (v3 > max_s[3]) max_s[3] = v3;
                    }

                    // Causal triangle for queries 1..3
                    for (size_t q = 1; q < 4; ++q) {
                        const float* qaq = q_abs_batch.data() + (t0 + q) * kv_lora;
                        const float* qpq = q_pe_batch.data() + (t0 + q) * qk_pe;
                        float* scq = scores.data() + q * max_kv;
                        const size_t q_len = shared_len + q;
                        for (size_t s = shared_len; s < q_len; ++s) {
                            const bf16_t* slot = cache_base + s * latent_width;
                            __m512 a = _mm512_setzero_ps();
                            for (size_t r = 0; r < kv_lora; r += 16) {
                                a = _mm512_fmadd_ps(_mm512_loadu_ps(qaq + r), load_bf16_16_as_f32_v(slot + r), a);
                            }
                            for (size_t p = 0; p < qk_pe; p += 16) {
                                a = _mm512_fmadd_ps(_mm512_loadu_ps(qpq + p), load_bf16_16_as_f32_v(slot + kv_lora + p), a);
                            }
                            const float v = hsum_f32_v(a) * softmax_scale;
                            scq[s] = v;
                            if (v > max_s[q]) max_s[q] = v;
                        }
                    }
                }

                // Softmax & BF16-consistent weight quantization per query
                for (size_t q = 0; q < 4; ++q) {
                    float* scq = scores.data() + q * max_kv;
                    const size_t q_len = shared_len + q;
                    double sum_exp = 0.0;
                    for (size_t s = 0; s < q_len; ++s) {
                        const float w = std::exp(scq[s] - max_s[q]);
                        scq[s] = w;
                        sum_exp += static_cast<double>(w);
                    }
                    const float inv_sum = 1.0f / static_cast<float>(sum_exp);
                    for (size_t s = 0; s < q_len; ++s) {
                        scq[s] = bf16_to_f32(f32_to_bf16_rne(scq[s] * inv_sum));
                    }
                }

                // Shared KV value accumulation across 4 queries
                float* al0 = attn_lat_batch.data() + (t0 + 0) * kv_lora;
                float* al1 = attn_lat_batch.data() + (t0 + 1) * kv_lora;
                float* al2 = attn_lat_batch.data() + (t0 + 2) * kv_lora;
                float* al3 = attn_lat_batch.data() + (t0 + 3) * kv_lora;
                for (size_t s = 0; s < shared_len; ++s) {
                    const bf16_t* slot = cache_base + s * latent_width;
                    const __m512 p0 = _mm512_set1_ps(sc0[s]);
                    const __m512 p1 = _mm512_set1_ps(sc1[s]);
                    const __m512 p2 = _mm512_set1_ps(sc2[s]);
                    const __m512 p3 = _mm512_set1_ps(sc3[s]);
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        const __m512 vs = load_bf16_16_as_f32_v(slot + r);
                        _mm512_storeu_ps(al0 + r, _mm512_fmadd_ps(p0, vs, _mm512_loadu_ps(al0 + r)));
                        _mm512_storeu_ps(al1 + r, _mm512_fmadd_ps(p1, vs, _mm512_loadu_ps(al1 + r)));
                        _mm512_storeu_ps(al2 + r, _mm512_fmadd_ps(p2, vs, _mm512_loadu_ps(al2 + r)));
                        _mm512_storeu_ps(al3 + r, _mm512_fmadd_ps(p3, vs, _mm512_loadu_ps(al3 + r)));
                    }
                }
                for (size_t q = 1; q < 4; ++q) {
                    float* alq = attn_lat_batch.data() + (t0 + q) * kv_lora;
                    const float* scq = scores.data() + q * max_kv;
                    const size_t q_len = shared_len + q;
                    for (size_t s = shared_len; s < q_len; ++s) {
                        const __m512 pq = _mm512_set1_ps(scq[s]);
                        const bf16_t* slot = cache_base + s * latent_width;
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            _mm512_storeu_ps(alq + r, _mm512_fmadd_ps(pq, load_bf16_16_as_f32_v(slot + r), _mm512_loadu_ps(alq + r)));
                        }
                    }
                }
            }
            for (; t0 + 2 <= T; t0 += 2) {
                const size_t shared_len = ctx_start + t0 + 1;
                float* sc0 = scores.data() + 0 * max_kv;
                float* sc1 = scores.data() + 1 * max_kv;
                float max_s0 = -INFINITY;
                float max_s1 = -INFINITY;
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                if (use_bf16_dot) {
                    const bf16_t* qb0 = q_bf16_batch.data() + (t0 + 0) * 576;
                    const bf16_t* qb1 = q_bf16_batch.data() + (t0 + 1) * 576;
                    for (size_t s = 0; s < shared_len; ++s) {
                        const bf16_t* slot = cache_base + s * 576;
                        __m512 a0_0 = _mm512_setzero_ps(), a0_1 = _mm512_setzero_ps();
                        __m512 a1_0 = _mm512_setzero_ps(), a1_1 = _mm512_setzero_ps();
                        for (size_t r = 0; r < 512; r += 64) {
                            const __m512i k0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + r));
                            const __m512i k1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + r + 32));
                            a0_0 = dpbf16_32_v(a0_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb0 + r)), k0);
                            a0_1 = dpbf16_32_v(a0_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb0 + r + 32)), k1);
                            a1_0 = dpbf16_32_v(a1_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb1 + r)), k0);
                            a1_1 = dpbf16_32_v(a1_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb1 + r + 32)), k1);
                        }
                        const __m512i kp0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + 512));
                        const __m512i kp1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(slot + 544));
                        a0_0 = dpbf16_32_v(a0_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb0 + 512)), kp0);
                        a0_1 = dpbf16_32_v(a0_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb0 + 544)), kp1);
                        a1_0 = dpbf16_32_v(a1_0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb1 + 512)), kp0);
                        a1_1 = dpbf16_32_v(a1_1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(qb1 + 544)), kp1);
                        const float v0 = hsum_f32_v(_mm512_add_ps(a0_0, a0_1)) * softmax_scale;
                        const float v1 = hsum_f32_v(_mm512_add_ps(a1_0, a1_1)) * softmax_scale;
                        sc0[s] = v0;
                        sc1[s] = v1;
                        if (v0 > max_s0) max_s0 = v0;
                        if (v1 > max_s1) max_s1 = v1;
                    }
                    const float vt = dot_bf16_576_avx512bf16(qb1, cache_base + shared_len * 576) * softmax_scale;
                    sc1[shared_len] = vt;
                    if (vt > max_s1) max_s1 = vt;
                } else
#endif
                {
                    const float* qa0 = q_abs_batch.data() + (t0 + 0) * kv_lora;
                    const float* qa1 = q_abs_batch.data() + (t0 + 1) * kv_lora;
                    const float* qp0 = q_pe_batch.data() + (t0 + 0) * qk_pe;
                    const float* qp1 = q_pe_batch.data() + (t0 + 1) * qk_pe;
                    for (size_t s = 0; s < shared_len; ++s) {
                        const bf16_t* slot = cache_base + s * latent_width;
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            const __m512 vs = load_bf16_16_as_f32_v(slot + r);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qa0 + r), vs, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qa1 + r), vs, a1);
                        }
                        for (size_t p = 0; p < qk_pe; p += 16) {
                            const __m512 vp = load_bf16_16_as_f32_v(slot + kv_lora + p);
                            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp0 + p), vp, a0);
                            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp1 + p), vp, a1);
                        }
                        const float v0 = hsum_f32_v(a0) * softmax_scale;
                        const float v1 = hsum_f32_v(a1) * softmax_scale;
                        sc0[s] = v0;
                        sc1[s] = v1;
                        if (v0 > max_s0) max_s0 = v0;
                        if (v1 > max_s1) max_s1 = v1;
                    }
                    const bf16_t* slot_tail = cache_base + shared_len * latent_width;
                    __m512 at = _mm512_setzero_ps();
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        at = _mm512_fmadd_ps(_mm512_loadu_ps(qa1 + r), load_bf16_16_as_f32_v(slot_tail + r), at);
                    }
                    for (size_t p = 0; p < qk_pe; p += 16) {
                        at = _mm512_fmadd_ps(_mm512_loadu_ps(qp1 + p), load_bf16_16_as_f32_v(slot_tail + kv_lora + p), at);
                    }
                    const float vt = hsum_f32_v(at) * softmax_scale;
                    sc1[shared_len] = vt;
                    if (vt > max_s1) max_s1 = vt;
                }

                // Vectorized softmax for both queries
                {
                    const __m512 vm0 = _mm512_set1_ps(max_s0);
                    double sum0 = 0.0;
                    size_t s = 0;
                    for (; s + 16 <= shared_len; s += 16) {
                        const __m512 wv = exp_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(sc0 + s), vm0));
                        _mm512_storeu_ps(sc0 + s, wv);
                        sum0 += static_cast<double>(hsum_f32_v(wv));
                    }
                    for (; s < shared_len; ++s) {
                        const float w = std::exp(sc0[s] - max_s0);
                        sc0[s] = w;
                        sum0 += static_cast<double>(w);
                    }
                    const __m512 vinv0 = _mm512_set1_ps(1.0f / static_cast<float>(sum0));
                    for (s = 0; s + 16 <= shared_len; s += 16) {
                        _mm512_storeu_ps(sc0 + s, round_f32_16_bf16_v(_mm512_mul_ps(_mm512_loadu_ps(sc0 + s), vinv0)));
                    }
                    const float inv0 = 1.0f / static_cast<float>(sum0);
                    for (; s < shared_len; ++s) {
                        sc0[s] = bf16_to_f32(f32_to_bf16_rne(sc0[s] * inv0));
                    }
                }
                {
                    const size_t q1_len = shared_len + 1;
                    const __m512 vm1 = _mm512_set1_ps(max_s1);
                    double sum1 = 0.0;
                    size_t s = 0;
                    for (; s + 16 <= q1_len; s += 16) {
                        const __m512 wv = exp_f32_avx512(_mm512_sub_ps(_mm512_loadu_ps(sc1 + s), vm1));
                        _mm512_storeu_ps(sc1 + s, wv);
                        sum1 += static_cast<double>(hsum_f32_v(wv));
                    }
                    for (; s < q1_len; ++s) {
                        const float w = std::exp(sc1[s] - max_s1);
                        sc1[s] = w;
                        sum1 += static_cast<double>(w);
                    }
                    const __m512 vinv1 = _mm512_set1_ps(1.0f / static_cast<float>(sum1));
                    for (s = 0; s + 16 <= q1_len; s += 16) {
                        _mm512_storeu_ps(sc1 + s, round_f32_16_bf16_v(_mm512_mul_ps(_mm512_loadu_ps(sc1 + s), vinv1)));
                    }
                    const float inv1 = 1.0f / static_cast<float>(sum1);
                    for (; s < q1_len; ++s) {
                        sc1[s] = bf16_to_f32(f32_to_bf16_rne(sc1[s] * inv1));
                    }
                }

                float* al0 = attn_lat_batch.data() + (t0 + 0) * kv_lora;
                float* al1 = attn_lat_batch.data() + (t0 + 1) * kv_lora;
                for (size_t s = 0; s < shared_len; ++s) {
                    const bf16_t* slot = cache_base + s * latent_width;
                    const __m512 p0 = _mm512_set1_ps(sc0[s]);
                    const __m512 p1 = _mm512_set1_ps(sc1[s]);
                    for (size_t r = 0; r < kv_lora; r += 32) {
                        const __m512 v_lo = load_bf16_16_as_f32_v(slot + r);
                        const __m512 v_hi = load_bf16_16_as_f32_v(slot + r + 16);
                        _mm512_storeu_ps(al0 + r, _mm512_fmadd_ps(p0, v_lo, _mm512_loadu_ps(al0 + r)));
                        _mm512_storeu_ps(al0 + r + 16, _mm512_fmadd_ps(p0, v_hi, _mm512_loadu_ps(al0 + r + 16)));
                        _mm512_storeu_ps(al1 + r, _mm512_fmadd_ps(p1, v_lo, _mm512_loadu_ps(al1 + r)));
                        _mm512_storeu_ps(al1 + r + 16, _mm512_fmadd_ps(p1, v_hi, _mm512_loadu_ps(al1 + r + 16)));
                    }
                }
                {
                    const __m512 pt = _mm512_set1_ps(sc1[shared_len]);
                    const bf16_t* slot = cache_base + shared_len * latent_width;
                    for (size_t r = 0; r < kv_lora; r += 32) {
                        _mm512_storeu_ps(al1 + r, _mm512_fmadd_ps(pt, load_bf16_16_as_f32_v(slot + r), _mm512_loadu_ps(al1 + r)));
                        _mm512_storeu_ps(al1 + r + 16, _mm512_fmadd_ps(pt, load_bf16_16_as_f32_v(slot + r + 16), _mm512_loadu_ps(al1 + r + 16)));
                    }
                }
            }
            for (; t0 < T; ++t0) {
                const size_t q_len = ctx_start + t0 + 1;
                const float* qa = q_abs_batch.data() + t0 * kv_lora;
                const float* qp = q_pe_batch.data() + t0 * qk_pe;
                float* sc = scores.data();
                float max_s = -INFINITY;
#if defined(_MSC_VER) || defined(__AVX512BF16__)
                if (use_bf16_dot) {
                    const bf16_t* qb = q_bf16_batch.data() + t0 * 576;
                    for (size_t s = 0; s < q_len; ++s) {
                        const float v = dot_bf16_576_avx512bf16(qb, cache_base + s * 576) * softmax_scale;
                        sc[s] = v;
                        if (v > max_s) max_s = v;
                    }
                } else
#endif
                {
                    for (size_t s = 0; s < q_len; ++s) {
                        const bf16_t* slot = cache_base + s * latent_width;
                        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
                        for (size_t r = 0; r < kv_lora; r += 32) {
                            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qa + r), load_bf16_16_as_f32_v(slot + r), acc0);
                            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qa + r + 16), load_bf16_16_as_f32_v(slot + r + 16), acc1);
                        }
                        for (size_t p = 0; p < qk_pe; p += 16) {
                            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp + p), load_bf16_16_as_f32_v(slot + kv_lora + p), acc0);
                        }
                        const float v = hsum_f32_v(_mm512_add_ps(acc0, acc1)) * softmax_scale;
                        sc[s] = v;
                        if (v > max_s) max_s = v;
                    }
                }
                double sum_exp = 0.0;
                for (size_t s = 0; s < q_len; ++s) {
                    const float w = std::exp(sc[s] - max_s);
                    sc[s] = w;
                    sum_exp += static_cast<double>(w);
                }
                const float inv_sum = 1.0f / static_cast<float>(sum_exp);
                float* al = attn_lat_batch.data() + t0 * kv_lora;
                for (size_t s = 0; s < q_len; ++s) {
                    const __m512 wp = _mm512_set1_ps(bf16_to_f32(f32_to_bf16_rne(sc[s] * inv_sum)));
                    const bf16_t* slot = cache_base + s * latent_width;
                    for (size_t r = 0; r < kv_lora; r += 32) {
                        _mm512_storeu_ps(al + r, _mm512_fmadd_ps(wp, load_bf16_16_as_f32_v(slot + r), _mm512_loadu_ps(al + r)));
                        _mm512_storeu_ps(al + r + 16, _mm512_fmadd_ps(wp, load_bf16_16_as_f32_v(slot + r + 16), _mm512_loadu_ps(al + r + 16)));
                    }
                }
            }

            // 4. Dequantize W_UV[h] ONCE into L2-resident FP32 and project attn_lat_batch -> ctx_out
            const int8_t* uv_q = m.w_uv.q + h * (v_dim * kv_lora);
            const float* uv_s = m.w_uv.scale + h * (v_dim * uv_groups);
            for (size_t d = 0; d < v_dim; ++d) {
                const int8_t* rq = uv_q + d * kv_lora;
                const float* rs = uv_s + d * uv_groups;
                float* dst = uv_f32.data() + d * kv_lora;
                for (size_t g = 0; g < uv_groups; ++g) {
                    const __m512 vs = _mm512_set1_ps(rs[g]);
                    const int8_t* qg = rq + g * kQ4nxGroup;
                    _mm512_storeu_ps(dst + g * kQ4nxGroup, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg)));
                    _mm512_storeu_ps(dst + g * kQ4nxGroup + 16, _mm512_mul_ps(vs, load_i8_16_as_f32_v(qg + 16)));
                }
            }

            t0 = 0;
            for (; t0 + 4 <= T; t0 += 4) {
                const float* al0 = attn_lat_batch.data() + (t0 + 0) * kv_lora;
                const float* al1 = attn_lat_batch.data() + (t0 + 1) * kv_lora;
                const float* al2 = attn_lat_batch.data() + (t0 + 2) * kv_lora;
                const float* al3 = attn_lat_batch.data() + (t0 + 3) * kv_lora;
                const bf16_t* gh0 = mla_in_batch + (t0 + 0) * mla_in_dim + g_offset + h * v_dim;
                const bf16_t* gh1 = mla_in_batch + (t0 + 1) * mla_in_dim + g_offset + h * v_dim;
                const bf16_t* gh2 = mla_in_batch + (t0 + 2) * mla_in_dim + g_offset + h * v_dim;
                const bf16_t* gh3 = mla_in_batch + (t0 + 3) * mla_in_dim + g_offset + h * v_dim;
                bf16_t* dst0 = mla_ctx_batch + (t0 + 0) * ctx_dim + h * v_dim;
                bf16_t* dst1 = mla_ctx_batch + (t0 + 1) * ctx_dim + h * v_dim;
                bf16_t* dst2 = mla_ctx_batch + (t0 + 2) * ctx_dim + h * v_dim;
                bf16_t* dst3 = mla_ctx_batch + (t0 + 3) * ctx_dim + h * v_dim;

                for (size_t d = 0; d < v_dim; ++d) {
                    const float* uv_row = uv_f32.data() + d * kv_lora;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    for (size_t r = 0; r < kv_lora; r += 16) {
                        const __m512 wv = _mm512_loadu_ps(uv_row + r);
                        a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al0 + r), a0);
                        a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al1 + r), a1);
                        a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al2 + r), a2);
                        a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(al3 + r), a3);
                    }
                    auto apply_gate = [](float val, bf16_t g_raw) noexcept -> bf16_t {
                        const bf16_t ctx_bf16 = f32_to_bf16_rne(val);
                        const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(g_raw)));
                        return f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
                    };
                    dst0[d] = apply_gate(hsum_f32_v(a0), gh0[d]);
                    dst1[d] = apply_gate(hsum_f32_v(a1), gh1[d]);
                    dst2[d] = apply_gate(hsum_f32_v(a2), gh2[d]);
                    dst3[d] = apply_gate(hsum_f32_v(a3), gh3[d]);
                }
            }
            for (; t0 < T; ++t0) {
                const float* al = attn_lat_batch.data() + t0 * kv_lora;
                const bf16_t* gh = mla_in_batch + t0 * mla_in_dim + g_offset + h * v_dim;
                bf16_t* dst = mla_ctx_batch + t0 * ctx_dim + h * v_dim;
                for (size_t d = 0; d < v_dim; ++d) {
                    const float* uv_row = uv_f32.data() + d * kv_lora;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    for (size_t r = 0; r < kv_lora; r += 32) {
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(uv_row + r), _mm512_loadu_ps(al + r), a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(uv_row + r + 16), _mm512_loadu_ps(al + r + 16), a1);
                    }
                    const bf16_t ctx_bf16 = f32_to_bf16_rne(hsum_f32_v(_mm512_add_ps(a0, a1)));
                    const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(gh[d])));
                    dst[d] = f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
                }
            }
        }
    });
}

void RaonModel::run_mla_unabsorbed_batch(
    size_t layer_idx,
    size_t ctx_start,
    size_t T,
    const bf16_t* mla_q_batch,
    const bf16_t* mla_in_batch,
    size_t mla_in_dim,
    size_t g_offset,
    bf16_t* mla_ctx_batch) {
    const auto& lw = layers_[layer_idx];
    const auto& m = lw.mla;
    const size_t n_heads = cfg_.num_attention_heads;  // 32
    const size_t kv_lora = cfg_.kv_lora_rank;         // 512
    const size_t qk_nope = cfg_.qk_nope_head_dim;     // 128
    const size_t qk_pe = cfg_.qk_rope_head_dim;       // 64
    const size_t v_dim = cfg_.v_head_dim;             // 128
    const size_t q_hd = qk_nope + qk_pe;              // 192
    const size_t q_dim = n_heads * q_hd;              // 6144
    const size_t ctx_dim = n_heads * v_dim;           // 4096
    const size_t latent_width = kv_lora + qk_pe;      // 576
    const size_t kv_exp_dim = n_heads * (qk_nope + v_dim);  // 8192
    const bf16_t* cache_base = mla_latent_cache_[lw.mla_cache_idx].data();
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(q_hd));
    const size_t max_kv = ctx_start + T;

    size_t kv_win = linear_->max_mla_kv_window();
    if (const char* env_win = std::getenv("RAON_MLA_KV_WIN")) {
        char* end = nullptr;
        const unsigned long parsed_win = std::strtoul(env_win, &end, 10);
        if (end != env_win && parsed_win >= 128) {
            const size_t rounded = ((static_cast<size_t>(parsed_win) + 127u) / 128u) * 128u;
            kv_win = std::clamp<size_t>(rounded, 128u, 32768u);
        }
    }

    if (max_kv > kv_win) {
        // Multi-window Split-KV FlashAttention-2 online softmax with Window-Grouping
        // (groups G consecutive windows to cut mm_rtm2_glu <-> raon_mla_prefill hw_context switches).
        size_t win_group = 2;
        if (const char* env_grp = std::getenv("RAON_MLA_KV_WIN_GROUP")) {
            char* end = nullptr;
            const unsigned long parsed_grp = std::strtoul(env_grp, &end, 10);
            if (end != env_grp && parsed_grp >= 1) {
                win_group = std::clamp<size_t>(static_cast<size_t>(parsed_grp), 1u, 4u);
            }
        }
        const size_t total_windows = (max_kv + kv_win - 1) / kv_win;
        const size_t actual_group = std::min(win_group, total_windows);

        auto& kv_lat_win = prefill_scratch_.kv_lat_win;
        if (kv_lat_win.size() < kv_win * kv_lora) {
            kv_lat_win.resize(kv_win * kv_lora);
        }
        auto& kv_exp_group = prefill_scratch_.kv_exp_group;
        if (kv_exp_group.size() < actual_group) {
            kv_exp_group.resize(actual_group);
        }
        for (size_t g = 0; g < actual_group; ++g) {
            if (kv_exp_group[g].size() < kv_win * kv_exp_dim) {
                kv_exp_group[g].resize(kv_win * kv_exp_dim);
            }
        }
        std::vector<float> y_acc(T * ctx_dim, 0.0f);
        std::vector<float> m_acc(T * n_heads, -INFINITY);
        std::vector<float> l_acc(T * n_heads, 0.0f);

        for (size_t wg_base = 0; wg_base < total_windows; wg_base += actual_group) {
            const size_t wg_count = std::min(actual_group, total_windows - wg_base);

            // Phase 1: Batch consecutive kv_b_proj expansions on mm_rtm2_glu
            for (size_t g = 0; g < wg_count; ++g) {
                const size_t win_start = (wg_base + g) * kv_win;
                const size_t win_len = std::min(kv_win, max_kv - win_start);
                const size_t s_grain = std::max<size_t>(1, win_len / (pool_.num_threads() * 2));
                pool_.parallel_for(win_len, s_grain, [&](size_t sb, size_t se) {
                    for (size_t s = sb; s < se; ++s) {
                        std::memcpy(
                            kv_lat_win.data() + s * kv_lora,
                            cache_base + (win_start + s) * latent_width,
                            kv_lora * sizeof(bf16_t));
                    }
                });
                linear_->linear_q4k(kv_lat_win.data(), m.kv_b_proj, kv_exp_group[g].data(), win_len);
            }

            // Phase 2: Batch Split-KV attention windows on raon_mla_prefill back-to-back
            // (pipelined double-buffering overlaps window w+1 H2D + window w-1 softmax merge with NPU).
            std::array<MlaPrefillWindowDesc, 4> win_descs{};
            for (size_t g = 0; g < wg_count; ++g) {
                const size_t win_start = (wg_base + g) * kv_win;
                const size_t win_len = std::min(kv_win, max_kv - win_start);
                win_descs[g] = MlaPrefillWindowDesc{
                    kv_exp_group[g].data(),
                    cache_base + win_start * latent_width,
                    win_start,
                    win_len,
                };
            }
            if (linear_->mla_prefill_windows_pipelined(
                    mla_q_batch,
                    win_descs.data(),
                    wg_count,
                    latent_width,
                    ctx_start,
                    T,
                    softmax_scale,
                    /*reuse_packed_q_first=*/(wg_base > 0),
                    y_acc.data(),
                    m_acc.data(),
                    l_acc.data())) {
                continue;
            }

            for (size_t g = 0; g < wg_count; ++g) {
                const size_t win_start = win_descs[g].win_start;
                const size_t win_len = win_descs[g].win_len;
                const bf16_t* kv_exp_ptr = win_descs[g].kv_exp_win;

                // CPU AVX-512 Split-KV causal window fallback
                const bf16_t* pe_win = cache_base + win_start * latent_width;
                pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
                    std::vector<bf16_t> k_h(win_len * q_hd);
                    std::vector<bf16_t> v_h(win_len * v_dim);
                    std::vector<float> scores(win_len);
                    alignas(64) float qv[192];
                    alignas(64) float ow[128];

                    for (size_t h = h_begin; h < h_end; ++h) {
                        for (size_t s = 0; s < win_len; ++s) {
                            const bf16_t* src_kv = kv_exp_ptr + s * kv_exp_dim + h * (qk_nope + v_dim);
                            const bf16_t* src_pe = pe_win + s * latent_width + kv_lora;
                            bf16_t* dst_k = k_h.data() + s * q_hd;
                            std::memcpy(dst_k, src_kv, qk_nope * sizeof(bf16_t));
                            std::memcpy(dst_k + qk_nope, src_pe, qk_pe * sizeof(bf16_t));
                            std::memcpy(v_h.data() + s * v_dim, src_kv + qk_nope, v_dim * sizeof(bf16_t));
                        }

                        for (size_t t = 0; t < T; ++t) {
                            const size_t q_global = ctx_start + t;
                            if (q_global < win_start) continue;
                            const size_t active_kv = std::min(win_len, q_global - win_start + 1);
                            const bf16_t* qp = mla_q_batch + t * q_dim + h * q_hd;
                            for (size_t d = 0; d < q_hd; d += 16) {
                                _mm512_storeu_ps(qv + d, load_bf16_16_as_f32_v(qp + d));
                            }
                            float m_w = -INFINITY;
                            for (size_t s = 0; s < active_kv; ++s) {
                                const bf16_t* kh = k_h.data() + s * q_hd;
                                __m512 acc = _mm512_setzero_ps();
                                for (size_t d = 0; d < q_hd; d += 16) {
                                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(qv + d), load_bf16_16_as_f32_v(kh + d), acc);
                                }
                                const float sv = hsum_f32_v(acc) * softmax_scale;
                                scores[s] = sv;
                                if (sv > m_w) m_w = sv;
                            }
                            double l_w_acc = 0.0;
                            std::memset(ow, 0, sizeof(ow));
                            for (size_t s = 0; s < active_kv; ++s) {
                                const float p = std::exp(scores[s] - m_w);
                                l_w_acc += static_cast<double>(p);
                                const __m512 vp = _mm512_set1_ps(p);
                                const bf16_t* vh = v_h.data() + s * v_dim;
                                for (size_t d = 0; d < v_dim; d += 16) {
                                    _mm512_storeu_ps(ow + d, _mm512_fmadd_ps(vp, load_bf16_16_as_f32_v(vh + d), _mm512_loadu_ps(ow + d)));
                                }
                            }
                            const float l_w = static_cast<float>(l_w_acc);
                            float& m_cur = m_acc[t * n_heads + h];
                            float& l_cur = l_acc[t * n_heads + h];
                            float* y_dst = y_acc.data() + t * ctx_dim + h * v_dim;
                            const float m_new = std::max(m_cur, m_w);
                            const float alpha_old = (l_cur > 0.0f) ? std::exp(m_cur - m_new) : 0.0f;
                            const float alpha_new = std::exp(m_w - m_new);
                            const __m512 va_old = _mm512_set1_ps(alpha_old);
                            const __m512 va_new = _mm512_set1_ps(alpha_new);
                            for (size_t d = 0; d < v_dim; d += 16) {
                                const __m512 yo = _mm512_loadu_ps(y_dst + d);
                                const __m512 on = _mm512_loadu_ps(ow + d);
                                _mm512_storeu_ps(y_dst + d, _mm512_fmadd_ps(va_new, on, _mm512_mul_ps(va_old, yo)));
                            }
                            l_cur = l_cur * alpha_old + l_w * alpha_new;
                            m_cur = m_new;
                        }
                    }
                });
            }
        }

        // Normalize across windows and apply BF16-consistent sigmoid gate.
        const size_t t_grain = std::max<size_t>(1, T / (pool_.num_threads() * 2));
        pool_.parallel_for(T, t_grain, [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                for (size_t h = 0; h < n_heads; ++h) {
                    const float l_tot = l_acc[t * n_heads + h];
                    const __m512 vinv = _mm512_set1_ps(l_tot > 0.0f ? (1.0f / l_tot) : 0.0f);
                    const float* y_src = y_acc.data() + t * ctx_dim + h * v_dim;
                    const bf16_t* gh = mla_in_batch + t * mla_in_dim + g_offset + h * v_dim;
                    bf16_t* dst = mla_ctx_batch + t * ctx_dim + h * v_dim;
                    for (size_t d = 0; d < v_dim; d += 16) {
                        const __m512 ov = round_f32_16_bf16_v(_mm512_mul_ps(_mm512_loadu_ps(y_src + d), vinv));
                        const __m512 gv = round_f32_16_bf16_v(
                            sigmoid_f32_avx512(load_bf16_16_as_f32_v(gh + d)));
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(dst + d),
                            pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(ov, gv)));
                    }
                }
            }
        });
        return;
    }

    // Fast single-window path (zero extra accumulation/softmax overhead up to kv_win tokens).
    std::vector<bf16_t> kv_lat_contig(max_kv * kv_lora);
    const size_t s_grain = std::max<size_t>(1, max_kv / (pool_.num_threads() * 2));
    pool_.parallel_for(max_kv, s_grain, [&](size_t sb, size_t se) {
        for (size_t s = sb; s < se; ++s) {
            std::memcpy(
                kv_lat_contig.data() + s * kv_lora,
                cache_base + s * latent_width,
                kv_lora * sizeof(bf16_t));
        }
    });
    std::vector<bf16_t> kv_exp(max_kv * kv_exp_dim);
    linear_->linear_q4k(kv_lat_contig.data(), m.kv_b_proj, kv_exp.data(), max_kv);

    if (linear_->mla_prefill_attention(
            mla_q_batch,
            kv_exp.data(),
            cache_base,
            latent_width,
            ctx_start,
            T,
            softmax_scale,
            mla_ctx_batch,
            mla_in_batch,
            mla_in_dim,
            g_offset)) {
        return;
    }

    // 2. Head-parallel 4-query shared-KV unabsorbed causal attention (d_k=192, d_v=128)
    pool_.parallel_for(n_heads, 2, [&](size_t h_begin, size_t h_end) {
        std::vector<bf16_t> k_h(max_kv * q_hd);
        std::vector<bf16_t> v_h(max_kv * v_dim);
        std::vector<float> scores(4 * max_kv);

        for (size_t h = h_begin; h < h_end; ++h) {
            for (size_t s = 0; s < max_kv; ++s) {
                const bf16_t* src_kv = kv_exp.data() + s * kv_exp_dim + h * (qk_nope + v_dim);
                const bf16_t* src_pe = cache_base + s * latent_width + kv_lora;
                bf16_t* dst_k = k_h.data() + s * q_hd;
                std::memcpy(dst_k, src_kv, qk_nope * sizeof(bf16_t));
                std::memcpy(dst_k + qk_nope, src_pe, qk_pe * sizeof(bf16_t));
                std::memcpy(v_h.data() + s * v_dim, src_kv + qk_nope, v_dim * sizeof(bf16_t));
            }

            size_t t0 = 0;
            for (; t0 + 4 <= T; t0 += 4) {
                const size_t shared_len = ctx_start + t0 + 1;
                alignas(64) float q0[192], q1[192], q2[192], q3[192];
                const bf16_t* qp0 = mla_q_batch + (t0 + 0) * q_dim + h * q_hd;
                const bf16_t* qp1 = mla_q_batch + (t0 + 1) * q_dim + h * q_hd;
                const bf16_t* qp2 = mla_q_batch + (t0 + 2) * q_dim + h * q_hd;
                const bf16_t* qp3 = mla_q_batch + (t0 + 3) * q_dim + h * q_hd;
                for (size_t d = 0; d < q_hd; d += 16) {
                    _mm512_storeu_ps(q0 + d, load_bf16_16_as_f32_v(qp0 + d));
                    _mm512_storeu_ps(q1 + d, load_bf16_16_as_f32_v(qp1 + d));
                    _mm512_storeu_ps(q2 + d, load_bf16_16_as_f32_v(qp2 + d));
                    _mm512_storeu_ps(q3 + d, load_bf16_16_as_f32_v(qp3 + d));
                }

                float* sc0 = scores.data() + 0 * max_kv;
                float* sc1 = scores.data() + 1 * max_kv;
                float* sc2 = scores.data() + 2 * max_kv;
                float* sc3 = scores.data() + 3 * max_kv;
                float max_s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};

                for (size_t s = 0; s < shared_len; ++s) {
                    const bf16_t* kh = k_h.data() + s * q_hd;
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
                    __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    for (size_t d = 0; d < q_hd; d += 16) {
                        const __m512 vk = load_bf16_16_as_f32_v(kh + d);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), vk, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), vk, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), vk, a2);
                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), vk, a3);
                    }
                    const float s0 = hsum_f32_v(a0) * softmax_scale;
                    const float s1 = hsum_f32_v(a1) * softmax_scale;
                    const float s2 = hsum_f32_v(a2) * softmax_scale;
                    const float s3 = hsum_f32_v(a3) * softmax_scale;
                    sc0[s] = s0; sc1[s] = s1; sc2[s] = s2; sc3[s] = s3;
                    if (s0 > max_s[0]) max_s[0] = s0;
                    if (s1 > max_s[1]) max_s[1] = s1;
                    if (s2 > max_s[2]) max_s[2] = s2;
                    if (s3 > max_s[3]) max_s[3] = s3;
                }

                const float* q_ptrs[4] = {q0, q1, q2, q3};
                for (size_t q = 1; q < 4; ++q) {
                    const float* qvec = q_ptrs[q];
                    float* scq = scores.data() + q * max_kv;
                    const size_t q_len = shared_len + q;
                    for (size_t s = shared_len; s < q_len; ++s) {
                        const bf16_t* kh = k_h.data() + s * q_hd;
                        __m512 a = _mm512_setzero_ps();
                        for (size_t d = 0; d < q_hd; d += 16) {
                            a = _mm512_fmadd_ps(_mm512_loadu_ps(qvec + d), load_bf16_16_as_f32_v(kh + d), a);
                        }
                        const float sv = hsum_f32_v(a) * softmax_scale;
                        scq[s] = sv;
                        if (sv > max_s[q]) max_s[q] = sv;
                    }
                }

                for (size_t q = 0; q < 4; ++q) {
                    float* scq = scores.data() + q * max_kv;
                    const size_t q_len = shared_len + q;
                    double sum_exp = 0.0;
                    for (size_t s = 0; s < q_len; ++s) {
                        const float w = std::exp(scq[s] - max_s[q]);
                        scq[s] = w;
                        sum_exp += static_cast<double>(w);
                    }
                    const float inv_sum = 1.0f / static_cast<float>(sum_exp);
                    for (size_t s = 0; s < q_len; ++s) {
                        scq[s] = bf16_to_f32(f32_to_bf16_rne(scq[s] * inv_sum));
                    }
                }

                alignas(64) float out0[128]{}, out1[128]{}, out2[128]{}, out3[128]{};
                for (size_t s = 0; s < shared_len; ++s) {
                    const bf16_t* vh = v_h.data() + s * v_dim;
                    const __m512 p0 = _mm512_set1_ps(sc0[s]);
                    const __m512 p1 = _mm512_set1_ps(sc1[s]);
                    const __m512 p2 = _mm512_set1_ps(sc2[s]);
                    const __m512 p3 = _mm512_set1_ps(sc3[s]);
                    for (size_t d = 0; d < v_dim; d += 16) {
                        const __m512 vv = load_bf16_16_as_f32_v(vh + d);
                        _mm512_storeu_ps(out0 + d, _mm512_fmadd_ps(p0, vv, _mm512_loadu_ps(out0 + d)));
                        _mm512_storeu_ps(out1 + d, _mm512_fmadd_ps(p1, vv, _mm512_loadu_ps(out1 + d)));
                        _mm512_storeu_ps(out2 + d, _mm512_fmadd_ps(p2, vv, _mm512_loadu_ps(out2 + d)));
                        _mm512_storeu_ps(out3 + d, _mm512_fmadd_ps(p3, vv, _mm512_loadu_ps(out3 + d)));
                    }
                }
                float* out_ptrs[4] = {out0, out1, out2, out3};
                for (size_t q = 1; q < 4; ++q) {
                    float* oq = out_ptrs[q];
                    const float* scq = scores.data() + q * max_kv;
                    const size_t q_len = shared_len + q;
                    for (size_t s = shared_len; s < q_len; ++s) {
                        const __m512 pq = _mm512_set1_ps(scq[s]);
                        const bf16_t* vh = v_h.data() + s * v_dim;
                        for (size_t d = 0; d < v_dim; d += 16) {
                            _mm512_storeu_ps(oq + d, _mm512_fmadd_ps(pq, load_bf16_16_as_f32_v(vh + d), _mm512_loadu_ps(oq + d)));
                        }
                    }
                }

                for (size_t q = 0; q < 4; ++q) {
                    const float* oq = out_ptrs[q];
                    const bf16_t* gh = mla_in_batch + (t0 + q) * mla_in_dim + g_offset + h * v_dim;
                    bf16_t* dst = mla_ctx_batch + (t0 + q) * ctx_dim + h * v_dim;
                    for (size_t d = 0; d < v_dim; ++d) {
                        const bf16_t ctx_bf16 = f32_to_bf16_rne(oq[d]);
                        const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(gh[d])));
                        dst[d] = f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
                    }
                }
            }
            for (; t0 < T; ++t0) {
                const size_t q_len = ctx_start + t0 + 1;
                alignas(64) float qv[192];
                const bf16_t* qp = mla_q_batch + t0 * q_dim + h * q_hd;
                for (size_t d = 0; d < q_hd; d += 16) {
                    _mm512_storeu_ps(qv + d, load_bf16_16_as_f32_v(qp + d));
                }
                float* sc = scores.data();
                float max_s = -INFINITY;
                for (size_t s = 0; s < q_len; ++s) {
                    const bf16_t* kh = k_h.data() + s * q_hd;
                    __m512 a = _mm512_setzero_ps();
                    for (size_t d = 0; d < q_hd; d += 16) {
                        a = _mm512_fmadd_ps(_mm512_loadu_ps(qv + d), load_bf16_16_as_f32_v(kh + d), a);
                    }
                    const float sv = hsum_f32_v(a) * softmax_scale;
                    sc[s] = sv;
                    if (sv > max_s) max_s = sv;
                }
                double sum_exp = 0.0;
                for (size_t s = 0; s < q_len; ++s) {
                    const float w = std::exp(sc[s] - max_s);
                    sc[s] = w;
                    sum_exp += static_cast<double>(w);
                }
                const float inv_sum = 1.0f / static_cast<float>(sum_exp);
                alignas(64) float out[128]{};
                for (size_t s = 0; s < q_len; ++s) {
                    const __m512 wp = _mm512_set1_ps(bf16_to_f32(f32_to_bf16_rne(sc[s] * inv_sum)));
                    const bf16_t* vh = v_h.data() + s * v_dim;
                    for (size_t d = 0; d < v_dim; d += 16) {
                        _mm512_storeu_ps(out + d, _mm512_fmadd_ps(wp, load_bf16_16_as_f32_v(vh + d), _mm512_loadu_ps(out + d)));
                    }
                }
                const bf16_t* gh = mla_in_batch + t0 * mla_in_dim + g_offset + h * v_dim;
                bf16_t* dst = mla_ctx_batch + t0 * ctx_dim + h * v_dim;
                for (size_t d = 0; d < v_dim; ++d) {
                    const bf16_t ctx_bf16 = f32_to_bf16_rne(out[d]);
                    const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(gh[d])));
                    dst[d] = f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
                }
            }
        }
    });
}

void RaonModel::run_ple_gate(
    size_t layer_idx,
    const float* per_layer_vec,
    bf16_t* stream_bf16) {
    const auto& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;                // 1536
    const size_t ple = cfg_.per_layer_embedding_dim;  // 256

    float* mean_f32 = ple_mean_buf_.data();
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;
    const __m512 vquarter = _mm512_set1_ps(0.25f);
    size_t d = 0;
    for (; d + 16 <= H; d += 16) {
        const __m512 sum = _mm512_add_ps(
            _mm512_add_ps(load_bf16_16_as_f32_v(s0 + d), load_bf16_16_as_f32_v(s1 + d)),
            _mm512_add_ps(load_bf16_16_as_f32_v(s2 + d), load_bf16_16_as_f32_v(s3 + d)));
        _mm512_storeu_ps(mean_f32 + d, round_f32_16_bf16_v(_mm512_mul_ps(vquarter, sum)));
    }
    for (; d < H; ++d) {
        const float m = 0.25f * (bf16_to_f32(s0[d]) + bf16_to_f32(s1[d]) +
                                 bf16_to_f32(s2[d]) + bf16_to_f32(s3[d]));
        mean_f32[d] = bf16_to_f32(f32_to_bf16_rne(m));
    }

    float* gated = ple_gated_buf_.data();
    linear_->linear_q8_rowmajor_f32(mean_f32, lw.ple_gate, gated, 1);
    for (size_t k = 0; k < ple; ++k) {
        gated[k] = bf16_to_f32(f32_to_bf16_rne(gelu_tanh_f32(gated[k]) * per_layer_vec[k]));
    }

    float* delta_raw = ple_delta_raw_buf_.data();
    linear_->linear_q8_rowmajor_f32(gated, lw.ple_proj, delta_raw, 1);

    bf16_t* delta_bf16 = ple_delta_bf16_buf_.data();
    rms_norm_f32_to_bf16(delta_raw, lw.ple_out_norm.data, delta_bf16, H, cfg_.rms_norm_eps);

    for (d = 0; d + 16 <= H; d += 16) {
        const __m512 dv = load_bf16_16_as_f32_v(delta_bf16 + d);
        for (size_t s = 0; s < 4; ++s) {
            bf16_t* ptr = stream_bf16 + s * H + d;
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(ptr),
                pack_f32_16_to_bf16_rne_v(_mm512_add_ps(load_bf16_16_as_f32_v(ptr), dv)));
        }
    }
    for (; d < H; ++d) {
        const float dv = bf16_to_f32(delta_bf16[d]);
        for (size_t s = 0; s < 4; ++s) {
            stream_bf16[s * H + d] = f32_to_bf16_rne(bf16_to_f32(stream_bf16[s * H + d]) + dv);
        }
    }
}

void RaonModel::run_ple_gate_batch(
    size_t layer_idx,
    size_t T,
    const float* ple_per_layer_batch,
    size_t L_tot,
    bf16_t* stream_batch,
    float* mean_batch,
    float* gated_batch,
    float* delta_raw_batch) {
    const auto& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;
    const size_t S = cfg_.raon_mhc_streams;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const float eps = cfg_.rms_norm_eps;
    constexpr size_t kPleTile = 128;

    // Tile across T so mean_batch + gated_batch + delta_raw_batch (~1.7 MB) stay L3-resident.
    for (size_t t0 = 0; t0 < T; t0 += kPleTile) {
        const size_t chunk = std::min<size_t>(kPleTile, T - t0);
        const size_t c_grain = std::max<size_t>(1, chunk / (pool_.num_threads() * 2));

        // Step 1: Mean across 4 streams per token in AVX-512
        auto ple_step1 = [&](size_t tb, size_t te) {
            const __m512 vquarter = _mm512_set1_ps(0.25f);
            for (size_t t = tb; t < te; ++t) {
                const bf16_t* st = stream_batch + (t0 + t) * (S * H);
                const bf16_t* s0 = st;
                const bf16_t* s1 = st + H;
                const bf16_t* s2 = st + 2 * H;
                const bf16_t* s3 = st + 3 * H;
                float* dst = mean_batch + t * H;
                for (size_t d = 0; d < H; d += 16) {
                    const __m512 sum = _mm512_add_ps(
                        _mm512_add_ps(load_bf16_16_as_f32_v(s0 + d), load_bf16_16_as_f32_v(s1 + d)),
                        _mm512_add_ps(load_bf16_16_as_f32_v(s2 + d), load_bf16_16_as_f32_v(s3 + d)));
                    _mm512_storeu_ps(dst + d, round_f32_16_bf16_v(_mm512_mul_ps(vquarter, sum)));
                }
            }
        };
        if (chunk <= 4) {
            ple_step1(0, chunk);
        } else {
            pool_.parallel_for(chunk, c_grain, ple_step1);
        }

        // Step 2: Blocked ple_gate Q8RowMajor GEMM [chunk, 256]
        linear_->linear_q8_rowmajor_f32(mean_batch, lw.ple_gate, gated_batch, chunk);

        // Step 3: Vectorized GeLU * per_layer_input across chunk
        auto ple_step3 = [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                float* gt = gated_batch + t * ple;
                const float* pli = ple_per_layer_batch + ((t0 + t) * L_tot + layer_idx) * ple;
                for (size_t k = 0; k < ple; k += 16) {
                    const __m512 gv = gelu_tanh_f32_avx512(_mm512_loadu_ps(gt + k));
                    const __m512 pv = _mm512_loadu_ps(pli + k);
                    _mm512_storeu_ps(gt + k, round_f32_16_bf16_v(_mm512_mul_ps(gv, pv)));
                }
            }
        };
        if (chunk <= 4) {
            ple_step3(0, chunk);
        } else {
            pool_.parallel_for(chunk, c_grain, ple_step3);
        }

        // Step 4: Blocked ple_proj Q8RowMajor GEMM [chunk, 1536]
        linear_->linear_q8_rowmajor_f32(gated_batch, lw.ple_proj, delta_raw_batch, chunk);

        // Step 5: Out-norm + broadcast residual add across 4 streams in AVX-512
        auto ple_step5 = [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                const float* raw = delta_raw_batch + t * H;
                __m512 sq = _mm512_setzero_ps();
                for (size_t d = 0; d < H; d += 16) {
                    const __m512 v = _mm512_loadu_ps(raw + d);
                    sq = _mm512_fmadd_ps(v, v, sq);
                }
                const float inv_rms = 1.0f / std::sqrt(hsum_f32_v(sq) / static_cast<float>(H) + eps);
                const __m512 vinv = _mm512_set1_ps(inv_rms);
                bf16_t* st = stream_batch + (t0 + t) * (S * H);
                for (size_t d = 0; d < H; d += 16) {
                    const __m512 dv = round_f32_16_bf16_v(
                        _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(raw + d), vinv),
                                      load_bf16_16_as_f32_v(lw.ple_out_norm.data + d)));
                    for (size_t s = 0; s < 4; ++s) {
                        bf16_t* ptr = st + s * H + d;
                        _mm256_storeu_si256(
                            reinterpret_cast<__m256i*>(ptr),
                            pack_f32_16_to_bf16_rne_v(_mm512_add_ps(load_bf16_16_as_f32_v(ptr), dv)));
                    }
                }
            }
        };
        if (chunk <= 4) {
            ple_step5(0, chunk);
        } else {
            pool_.parallel_for(chunk, c_grain, ple_step5);
        }
    }
}

void RaonModel::finish_ple_token(
    const bf16_t* ple_proj_tok,
    float* per_layer_out) noexcept {
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    for (size_t L = 0; L < L_tot; ++L) {
        const bf16_t* p_in = ple_proj_tok + L * ple;
        float* p_out = per_layer_out + L * ple;
        float normed[256];
        double sum_sq = 0.0;
        for (size_t i = 0; i < ple; ++i) {
            const float v = bf16_to_f32(p_in[i]);
            normed[i] = v;
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(ple)) + cfg_.rms_norm_eps);
        for (size_t i = 0; i < ple; ++i) {
            const float proj_v = bf16_to_f32(f32_to_bf16_rne(normed[i] * inv * bf16_to_f32(ple_proj_norm_.data[i])));
            p_out[i] = bf16_to_f32(f32_to_bf16_rne((proj_v + p_out[i]) * kInvSqrt2));
        }
    }
}

void RaonModel::decode_ple_row(int32_t token_id, float* out_f32) const noexcept {
    if (ple_table_is_q4_) {
        decode_q4_row(ple_table_q4_, token_id, out_f32);
    } else {
        decode_q8_row(ple_table_, token_id, out_f32);
    }
}

void RaonModel::compute_ple_token(
    int32_t token_id,
    const bf16_t* ple_proj_tok,
    float* per_layer_out) {
    decode_ple_row(token_id, per_layer_out);
    finish_ple_token(ple_proj_tok, per_layer_out);
}

void RaonModel::compute_normed_hidden_with_weight(
    const bf16_t* stream_bf16, const bf16_t* norm_weight, bf16_t* out_normed) {
    const size_t H = cfg_.hidden_size;
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;
    const __m512 vquarter = _mm512_set1_ps(0.25f);
    size_t d = 0;
    for (; d + 16 <= H; d += 16) {
        const __m512 sum = _mm512_add_ps(
            _mm512_add_ps(load_bf16_16_as_f32_v(s0 + d), load_bf16_16_as_f32_v(s1 + d)),
            _mm512_add_ps(load_bf16_16_as_f32_v(s2 + d), load_bf16_16_as_f32_v(s3 + d)));
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(branch_in_buf_.data() + d),
            pack_f32_16_to_bf16_rne_v(_mm512_mul_ps(vquarter, sum)));
    }
    for (; d < H; ++d) {
        const float m = 0.25f * (bf16_to_f32(s0[d]) + bf16_to_f32(s1[d]) +
                                 bf16_to_f32(s2[d]) + bf16_to_f32(s3[d]));
        branch_in_buf_[d] = f32_to_bf16_rne(m);
    }
    rms_norm_bf16_to_bf16(branch_in_buf_.data(), norm_weight, out_normed, H, cfg_.rms_norm_eps);
}

void RaonModel::compute_normed_hidden(const bf16_t* stream_bf16, bf16_t* out_normed) {
    compute_normed_hidden_with_weight(stream_bf16, final_norm_.data, out_normed);
}

const bf16_t* RaonModel::compute_final_logits(
    const bf16_t* stream_bf16,
    const LayerTraceCallback& trace) {
    const size_t H = cfg_.hidden_size;
    compute_normed_hidden(stream_bf16, branch_out_buf_.data());

    if (trace) {
        std::vector<float> tmp(H);
        for (size_t i = 0; i < H; ++i) tmp[i] = bf16_to_f32(branch_out_buf_[i]);
        trace("final_norm", tmp.data(), H);
    }

    if (lm_head_is_q8_) {
        linear_->linear_q8_npu(branch_out_buf_.data(), lm_head_q8_, logits_buf_.data(), 1);
    } else {
        linear_->linear_q4k(branch_out_buf_.data(), lm_head_q4k_, logits_buf_.data(), 1);
    }
    return logits_buf_.data();
}

void RaonModel::mtp_populate_kv_range(
    const bf16_t* next_embeds,
    const bf16_t* prev_hiddens,
    size_t mtp_pos_start,
    size_t count) {
    if (!has_mtp_ || count == 0) return;
    const size_t H = cfg_.hidden_size;
    const size_t S = cfg_.raon_mhc_streams;
    const size_t q_lora = cfg_.q_lora_rank;
    const size_t kv_lora = cfg_.kv_lora_rank;
    const size_t qk_pe = cfg_.qk_rope_head_dim;
    const size_t latent_width = kv_lora + qk_pe;
    const size_t mla_in_dim = mla_in_proj_buf_.size();
    const auto& mb = mtp_.block;

    if (count == 1) {
        rms_norm_bf16_to_bf16(next_embeds, mtp_.enorm.data, mtp_eh_in_buf_.data(), H, cfg_.rms_norm_eps);
        rms_norm_bf16_to_bf16(prev_hiddens, mtp_.hnorm.data, mtp_eh_in_buf_.data() + H, H, cfg_.rms_norm_eps);
        linear_->linear_q4k(mtp_eh_in_buf_.data(), mtp_.eh_proj, branch_out_buf_.data(), 1);
        for (size_t s = 0; s < S; ++s) {
            std::memcpy(mtp_stream_buf_.data() + s * H, branch_out_buf_.data(), H * sizeof(bf16_t));
        }
        float h_pre[4], h_post[4], h_res[16];
        run_mhc_route(mtp_stream_buf_.data(), mb.attn_mhc, h_pre, h_post, h_res);
        run_mhc_aggregate(mtp_stream_buf_.data(), h_pre, branch_in_buf_.data());
        rms_norm_bf16_to_bf16(branch_in_buf_.data(), mb.input_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);
        linear_->linear_q4k(branch_in_buf_.data(), mb.mla.qkv_a_g_proj, mla_in_proj_buf_.data(), 1);
        prepare_mla_q_and_kv(mb, mtp_pos_start, mla_in_proj_buf_.data(), mla_q_lat_buf_.data());
        return;
    }

    mtp_kv_eh_buf_.resize(count * 2 * H);
    mtp_kv_hidden_buf_.resize(count * H);
    mtp_kv_stream_buf_.resize(count * S * H);
    mtp_kv_branch_buf_.resize(count * H);
    mtp_kv_mla_in_buf_.resize(count * mla_in_dim);
    mtp_kv_mhc_flat_.resize(std::min<size_t>(count, 64) * S * H);
    mtp_kv_mhc_phi_.resize(count * 17);
    mtp_kv_h_pre_.resize(count * 4);
    mtp_kv_h_post_.resize(count * 4);
    mtp_kv_h_res_.resize(count * 16);

    const size_t t_grain = std::max<size_t>(1, count / (pool_.num_threads() * 2));
    pool_.parallel_for(count, t_grain, [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            rms_norm_bf16_to_bf16(
                next_embeds + t * H, mtp_.enorm.data,
                mtp_kv_eh_buf_.data() + t * (2 * H), H, cfg_.rms_norm_eps);
            rms_norm_bf16_to_bf16(
                prev_hiddens + t * H, mtp_.hnorm.data,
                mtp_kv_eh_buf_.data() + t * (2 * H) + H, H, cfg_.rms_norm_eps);
        }
    });
    linear_->linear_q4k(mtp_kv_eh_buf_.data(), mtp_.eh_proj, mtp_kv_hidden_buf_.data(), count);
    pool_.parallel_for(count, t_grain, [&](size_t tb, size_t te) {
        for (size_t t = tb; t < te; ++t) {
            const bf16_t* hid = mtp_kv_hidden_buf_.data() + t * H;
            bf16_t* dst = mtp_kv_stream_buf_.data() + t * (S * H);
            for (size_t s = 0; s < S; ++s) {
                std::memcpy(dst + s * H, hid, H * sizeof(bf16_t));
            }
        }
    });
    run_mhc_route_batch(
        mtp_kv_stream_buf_.data(), count, mb.attn_mhc,
        mtp_kv_mhc_flat_.data(), mtp_kv_mhc_phi_.data(),
        mtp_kv_h_pre_.data(), mtp_kv_h_post_.data(), mtp_kv_h_res_.data());
    run_mhc_agg_norm_batch(
        mtp_kv_stream_buf_.data(), count, mtp_kv_h_pre_.data(), mb.input_norm, mtp_kv_branch_buf_.data());
    linear_->linear_q4k(mtp_kv_branch_buf_.data(), mb.mla.qkv_a_g_proj, mtp_kv_mla_in_buf_.data(), count);
    pool_.parallel_for(count, t_grain, [&](size_t tb, size_t te) {
        bf16_t dummy_qlat[512];
        for (size_t t = tb; t < te; ++t) {
            const bf16_t* mla_in = mtp_kv_mla_in_buf_.data() + t * mla_in_dim;
            const bf16_t* kv_lat_raw = mla_in + q_lora;
            const bf16_t* k_pe_raw = mla_in + q_lora + kv_lora;
            bf16_t* cur_slot = mla_latent_cache_[mb.mla_cache_idx].data() + (mtp_pos_start + t) * latent_width;
            rms_norm_bf16_to_bf16(kv_lat_raw, mb.mla.kv_a_norm.data, cur_slot, kv_lora, cfg_.mla_latent_norm_eps);
            std::memcpy(cur_slot + kv_lora, k_pe_raw, qk_pe * sizeof(bf16_t));
            (void)dummy_qlat;
        }
    });
    const size_t cidx = static_cast<size_t>(mb.mla_cache_idx);
    if (cidx < mla_kv_dirty_from_.size()) {
        mla_kv_dirty_from_[cidx] = std::min(mla_kv_dirty_from_[cidx], mtp_pos_start);
    }
}

void RaonModel::set_prompt_lookup_ngram(size_t n) noexcept {
    if (n == 0) {
        pl_ngram_ = 0;
    } else {
        pl_ngram_ = std::clamp<size_t>(n, 2u, 8u);
    }
}

bool RaonModel::try_prompt_lookup_draft(int32_t cur_token, int32_t& out_draft) const noexcept {
    const size_t n = pl_ngram_;
    const size_t P = active_tokens_.size();
    if (n < 2 || P < n + 1) {
        return false;
    }
    const size_t prefix_match_len = n - 1;
    const int32_t* toks = active_tokens_.data();
    const int32_t* tail = toks + (P - prefix_match_len);
    const size_t max_start = P - n - 1;
    const size_t min_start = (P > 4096u) ? (P - 4096u) : 0u;
    for (size_t i = max_start;; --i) {
        if (toks[i + prefix_match_len] == cur_token) {
            bool eq = true;
            for (size_t k = 0; k < prefix_match_len; ++k) {
                if (toks[i + k] != tail[k]) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                out_draft = toks[i + n];
                return true;
            }
        }
        if (i <= min_start) {
            break;
        }
    }
    return false;
}

int32_t RaonModel::mtp_predict_next_token(
    int32_t cur_token,
    const bf16_t* prev_hidden_bf16,
    size_t mtp_pos,
    bf16_t* out_logits_opt) {
    const size_t H = cfg_.hidden_size;
    const size_t S = cfg_.raon_mhc_streams;
    const size_t I = cfg_.intermediate_size;
    const size_t g_offset = cfg_.q_lora_rank + cfg_.kv_lora_rank + cfg_.qk_rope_head_dim;
    const auto& mb = mtp_.block;

    decode_q8_row_to_bf16(embed_tokens_, cur_token, mtp_embed_buf_.data());
    rms_norm_bf16_to_bf16(mtp_embed_buf_.data(), mtp_.enorm.data, mtp_eh_in_buf_.data(), H, cfg_.rms_norm_eps);
    rms_norm_bf16_to_bf16(prev_hidden_bf16, mtp_.hnorm.data, mtp_eh_in_buf_.data() + H, H, cfg_.rms_norm_eps);

    linear_->linear_q4k(mtp_eh_in_buf_.data(), mtp_.eh_proj, branch_out_buf_.data(), 1);
    for (size_t s = 0; s < S; ++s) {
        std::memcpy(mtp_stream_buf_.data() + s * H, branch_out_buf_.data(), H * sizeof(bf16_t));
    }

    float h_pre[4], h_post[4], h_res[16];
    run_mhc_route(mtp_stream_buf_.data(), mb.attn_mhc, h_pre, h_post, h_res);
    run_mhc_aggregate(mtp_stream_buf_.data(), h_pre, branch_in_buf_.data());
    rms_norm_bf16_to_bf16(branch_in_buf_.data(), mb.input_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);

    linear_->linear_q4k(branch_in_buf_.data(), mb.mla.qkv_a_g_proj, mla_in_proj_buf_.data(), 1);
    prepare_mla_q_and_kv(mb, mtp_pos, mla_in_proj_buf_.data(), mla_q_lat_buf_.data());
    linear_->linear_q4k(mla_q_lat_buf_.data(), mb.mla.q_b_proj, mla_q_buf_.data(), 1);
    run_mla_attn_step_for_layer(
        mb,
        mtp_pos + 1,
        mla_q_buf_.data(),
        mla_in_proj_buf_.data() + g_offset,
        mla_ctx_buf_.data());
    linear_->linear_q4k(mla_ctx_buf_.data(), mb.mla.o_proj, branch_out_buf_.data(), 1);
    run_mhc_mix(mtp_stream_buf_.data(), branch_out_buf_.data(), h_post, h_res, mtp_stream_next_buf_.data());
    mtp_stream_buf_.swap(mtp_stream_next_buf_);

    run_mhc_route(mtp_stream_buf_.data(), mb.mlp_mhc, h_pre, h_post, h_res);
    run_mhc_aggregate(mtp_stream_buf_.data(), h_pre, branch_in_buf_.data());
    rms_norm_bf16_to_bf16(branch_in_buf_.data(), mb.post_attn_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);

    if (linear_->supports_fused_decode_mlp()) {
        linear_->linear_q4k_decode_mlp(branch_in_buf_.data(), mb.mlp_gate_up, mb.mlp_down, branch_out_buf_.data());
    } else {
        linear_->linear_q4k(branch_in_buf_.data(), mb.mlp_gate_up, mlp_gate_up_buf_.data(), 1);
        for (size_t i = 0; i < I; ++i) {
            const float g = silu_f32(bf16_to_f32(mlp_gate_up_buf_[i]));
            const float u = bf16_to_f32(mlp_gate_up_buf_[I + i]);
            mlp_act_buf_[i] = f32_to_bf16_rne(g * u);
        }
        linear_->linear_q4k(mlp_act_buf_.data(), mb.mlp_down, branch_out_buf_.data(), 1);
    }

    run_mhc_mix(mtp_stream_buf_.data(), branch_out_buf_.data(), h_post, h_res, mtp_stream_next_buf_.data());
    mtp_stream_buf_.swap(mtp_stream_next_buf_);

    compute_normed_hidden_with_weight(mtp_stream_buf_.data(), mtp_.shared_head_norm.data, branch_out_buf_.data());

    if (!out_logits_opt && !lm_head_is_q8_ && mtp_shortlist_enabled_ && mtp_shortlist_q4k_.data) {
        // Launch NPU shortlist GEMV asynchronously and run CPU context overlay concurrently.
        const NpuAsyncHandle h_sl = linear_->start_linear_q4k(
            branch_out_buf_.data(), mtp_shortlist_q4k_, mtp_logits_buf_.data(), 1);

        refresh_mtp_ctx_extras();
        const bool cur_extra = (cur_token >= 0 &&
                                static_cast<size_t>(cur_token) < cfg_.vocab_size &&
                                !is_in_mtp_shortlist(cur_token) &&
                                static_cast<size_t>(cur_token) < mtp_ctx_extra_seen_.size() &&
                                !mtp_ctx_extra_seen_[static_cast<size_t>(cur_token)]);
        bool has_ctx_best = false;
        int32_t ctx_best_vocab = 0;
        float ctx_best_score = -1e30f;
        if (!mtp_ctx_extra_ids_.empty() || cur_extra) {
            const size_t q_blocks = lm_head_q4k_.q_blocks;
            const size_t n_groups = q_blocks * kQ4nxGroupsPerBlock;
            alignas(64) float x_stack[6144];
            alignas(64) float grp_sum_stack[192];
            std::vector<float> x_heap, grp_sum_heap;
            float* x_f32 = x_stack;
            float* x_grp_sum = grp_sum_stack;
            if (H > 6144 || n_groups > 192) {
                x_heap.resize(H);
                grp_sum_heap.resize(n_groups);
                x_f32 = x_heap.data();
                x_grp_sum = grp_sum_heap.data();
            }
            for (size_t c = 0; c < H; c += 16) {
                _mm512_storeu_ps(x_f32 + c, load_bf16_16_as_f32_v(branch_out_buf_.data() + c));
            }
            for (size_t g = 0; g < n_groups; ++g) {
                const float* xg = x_f32 + g * kQ4nxGroup;
                const __m512 v0 = _mm512_loadu_ps(xg);
                const __m512 v1 = _mm512_loadu_ps(xg + 16);
                x_grp_sum[g] = hsum_f32_v(_mm512_add_ps(v0, v1));
            }
            auto score_ctx = [&](int32_t tid) noexcept {
                const float raw_s = eval_q4k_single_row_f32(
                    x_f32, x_grp_sum, lm_head_q4k_, static_cast<size_t>(tid));
                const float s = bf16_to_f32(f32_to_bf16_rne(raw_s));
                if (!has_ctx_best || s > ctx_best_score || (s == ctx_best_score && tid < ctx_best_vocab)) {
                    has_ctx_best = true;
                    ctx_best_score = s;
                    ctx_best_vocab = tid;
                }
            };
            for (const int32_t tid : mtp_ctx_extra_ids_) {
                score_ctx(tid);
            }
            if (cur_extra) {
                score_ctx(cur_token);
            }
        }

        linear_->wait_async(h_sl);
        const size_t best_local = argmax_bf16_avx512(mtp_logits_buf_.data(), mtp_shortlist_q4k_.rows);
        int32_t best_vocab = mtp_shortlist_local_to_vocab(best_local);
        float best_score = bf16_to_f32(mtp_logits_buf_[best_local]);
        if (has_ctx_best && (ctx_best_score > best_score || (ctx_best_score == best_score && ctx_best_vocab < best_vocab))) {
            best_vocab = ctx_best_vocab;
        }
        return best_vocab;
    }

    bf16_t* dst_logits = out_logits_opt ? out_logits_opt : mtp_logits_buf_.data();
    if (lm_head_is_q8_) {
        linear_->linear_q8_npu(branch_out_buf_.data(), lm_head_q8_, dst_logits, 1);
    } else {
        linear_->linear_q4k(branch_out_buf_.data(), lm_head_q4k_, dst_logits, 1);
    }

    return static_cast<int32_t>(argmax_bf16_avx512(dst_logits, cfg_.vocab_size));
}

bool RaonModel::is_in_mtp_shortlist(int32_t token_id) const noexcept {
    if (token_id < 0 || !mtp_shortlist_q4k_.data) {
        return false;
    }
    const size_t tid = static_cast<size_t>(token_id);
    if (tid < mtp_sl_band1_rows_) {
        return true;
    }
    if (tid >= mtp_sl_band2_start_ && tid < mtp_sl_band2_start_ + mtp_sl_band2_rows_) {
        return true;
    }
    if (tid >= mtp_sl_special_start_ && tid < mtp_sl_special_start_ + mtp_sl_special_rows_) {
        return true;
    }
    return false;
}

int32_t RaonModel::mtp_shortlist_local_to_vocab(size_t local_idx) const noexcept {
    if (local_idx < mtp_sl_band1_rows_) {
        return static_cast<int32_t>(local_idx);
    }
    const size_t off2 = local_idx - mtp_sl_band1_rows_;
    if (off2 < mtp_sl_band2_rows_) {
        return static_cast<int32_t>(mtp_sl_band2_start_ + off2);
    }
    return static_cast<int32_t>(mtp_sl_special_start_ + (off2 - mtp_sl_band2_rows_));
}

void RaonModel::reset_mtp_ctx_extras() noexcept {
    if (!mtp_ctx_extra_ids_.empty() && !mtp_ctx_extra_seen_.empty()) {
        for (const int32_t tid : mtp_ctx_extra_ids_) {
            if (tid >= 0 && static_cast<size_t>(tid) < mtp_ctx_extra_seen_.size()) {
                mtp_ctx_extra_seen_[static_cast<size_t>(tid)] = 0;
            }
        }
    }
    mtp_ctx_extra_ids_.clear();
    mtp_ctx_extra_scanned_ = 0;
}

void RaonModel::refresh_mtp_ctx_extras() {
    if (!mtp_shortlist_q4k_.data || mtp_ctx_extra_seen_.empty()) {
        return;
    }
    constexpr size_t kMaxMtpCtxExtraIds = 512;
    const size_t n = active_tokens_.size();
    while (mtp_ctx_extra_scanned_ < n) {
        const int32_t tid = active_tokens_[mtp_ctx_extra_scanned_++];
        if (tid < 0 || static_cast<size_t>(tid) >= cfg_.vocab_size || is_in_mtp_shortlist(tid)) {
            continue;
        }
        const size_t ut = static_cast<size_t>(tid);
        if (!mtp_ctx_extra_seen_[ut]) {
            if (mtp_ctx_extra_ids_.size() >= kMaxMtpCtxExtraIds) {
                continue;
            }
            mtp_ctx_extra_seen_[ut] = 1;
            mtp_ctx_extra_ids_.push_back(tid);
        }
    }
}

void RaonModel::init_mtp_shortlist() {
    mtp_shortlist_q4k_data_.clear();
    mtp_shortlist_q4k_ = Q4KView{};
    mtp_sl_band1_rows_ = 0;
    mtp_sl_band2_start_ = 0;
    mtp_sl_band2_rows_ = 0;
    mtp_sl_special_start_ = 0;
    mtp_sl_special_rows_ = 0;
    mtp_ctx_extra_ids_.clear();
    mtp_ctx_extra_seen_.clear();
    mtp_ctx_extra_scanned_ = 0;

    // Default 98,304 rows (96K: 81,888 base + 16,384 Super-BPE + 32 special block 8100).
    // Override with RAON_MTP_SHORTLIST=0|off to disable, or 4096..258048 (rounded down to 1024).
    constexpr size_t kDefaultShortlist = 98304;
    constexpr size_t kRoundAlign = 1024;
    constexpr size_t kSuperBpeBlock = 5196;   // 166,272: Stage-2 multi-word Super-BPE boundary
    constexpr size_t kSpecialBlock = 8100;    // 259,200: <|endoftext|>, <think>, <tool_call>, ...

    if (!has_mtp_ || lm_head_is_q8_ || !lm_head_q4k_.data || lm_head_q4k_.p_blocks <= kSpecialBlock) {
        return;
    }

    size_t k_target = kDefaultShortlist;
    if (const char* env_sl = std::getenv("RAON_MTP_SHORTLIST")) {
        if (env_sl[0] == '\0' || env_sl[0] == '0' || env_sl[0] == 'f' || env_sl[0] == 'F' ||
            env_sl[0] == 'n' || env_sl[0] == 'N' ||
            std::strcmp(env_sl, "off") == 0 || std::strcmp(env_sl, "OFF") == 0) {
            return;
        }
        const long long parsed = std::atoll(env_sl);
        if (parsed <= 0) {
            return;
        }
        k_target = static_cast<size_t>(parsed);
    }

    const size_t max_k = ((lm_head_q4k_.rows > kRoundAlign) ? (lm_head_q4k_.rows - kRoundAlign) : 0);
    if (max_k < 4096) {
        return;
    }
    k_target = (std::clamp<size_t>(k_target, 4096, max_k) / kRoundAlign) * kRoundAlign;

    const size_t total_blocks = k_target / kQ4nxRows;
    const size_t special_blocks = 1;
    size_t band2_blocks = 128;
    if (k_target >= 98304) {
        band2_blocks = 512;
    } else if (k_target >= 81920) {
        band2_blocks = 384;
    } else if (k_target >= 49152) {
        band2_blocks = 256;
    }
    band2_blocks = std::min(band2_blocks, kSpecialBlock - kSuperBpeBlock);
    if (total_blocks <= band2_blocks + special_blocks) {
        return;
    }
    const size_t band1_blocks = total_blocks - band2_blocks - special_blocks;

    const size_t p_block_bytes = lm_head_q4k_.q_blocks * kQ4kBlockBytes;
    mtp_shortlist_q4k_data_.resize(total_blocks * p_block_bytes);
    const auto* src = lm_head_q4k_.data;
    int8_t* dst = mtp_shortlist_q4k_data_.data();

    std::memcpy(dst, src, band1_blocks * p_block_bytes);
    dst += band1_blocks * p_block_bytes;
    std::memcpy(dst, src + kSuperBpeBlock * p_block_bytes, band2_blocks * p_block_bytes);
    dst += band2_blocks * p_block_bytes;
    std::memcpy(dst, src + kSpecialBlock * p_block_bytes, special_blocks * p_block_bytes);

    mtp_shortlist_q4k_.data = mtp_shortlist_q4k_data_.data();
    mtp_shortlist_q4k_.rows = k_target;
    mtp_shortlist_q4k_.cols = lm_head_q4k_.cols;
    mtp_shortlist_q4k_.p_blocks = total_blocks;
    mtp_shortlist_q4k_.q_blocks = lm_head_q4k_.q_blocks;

    mtp_sl_band1_rows_ = band1_blocks * kQ4nxRows;
    mtp_sl_band2_start_ = kSuperBpeBlock * kQ4nxRows;
    mtp_sl_band2_rows_ = band2_blocks * kQ4nxRows;
    mtp_sl_special_start_ = kSpecialBlock * kQ4nxRows;
    mtp_sl_special_rows_ = special_blocks * kQ4nxRows;
    mtp_ctx_extra_seen_.assign(cfg_.vocab_size, 0);
}

int32_t RaonModel::mtp_step_for_test(int32_t next_token, const bf16_t* prev_hidden_normed, bf16_t* out_logits) {
    if (!has_mtp_ || current_ctx_len_ < 1 || !prev_hidden_normed) {
        throw std::runtime_error("mtp_step_for_test requires loaded MTP and non-empty context");
    }
    return mtp_predict_next_token(
        next_token, prev_hidden_normed, static_cast<size_t>(current_ctx_len_) - 1, out_logits);
}

const bf16_t* RaonModel::step_token(int32_t token_id, bool emit_logits, const LayerTraceCallback& trace) {
    if (static_cast<uint32_t>(current_ctx_len_) >= max_ctx_len_) {
        throw std::runtime_error("Context length exceeded max_context_length");
    }

    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0, clock::time_point t1) noexcept {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const bool prof = profiling_;
    const auto t_total0 = prof ? clock::now() : clock::time_point{};

    const size_t H = cfg_.hidden_size;
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t g_offset = cfg_.q_lora_rank + cfg_.kv_lora_rank + cfg_.qk_rope_head_dim;

    // 1. Embedding lookup
    const auto t_ep0 = prof ? clock::now() : clock::time_point{};
    decode_q8_row_to_bf16(embed_tokens_, token_id, embed_buf_.data());
    if (trace) {
        std::vector<float> tmp(H);
        for (size_t i = 0; i < H; ++i) tmp[i] = bf16_to_f32(embed_buf_[i]);
        trace("embed_tokens", tmp.data(), H);
    }

    if (has_mtp_ && current_ctx_len_ >= 1) {
        mtp_populate_kv_range(
            embed_buf_.data(),
            last_hidden_buf_.data(),
            static_cast<size_t>(current_ctx_len_) - 1,
            1);
    }

    // 2. Per-layer inputs + 4-stream copy overlapped with NPU ple_emb_proj
    const NpuAsyncHandle h_ple = linear_->start_linear_q4k(embed_buf_.data(), ple_emb_proj_, ple_proj_buf_.data(), 1);
    decode_ple_row(token_id, ple_per_layer_buf_.data());
    for (size_t s = 0; s < cfg_.raon_mhc_streams; ++s) {
        std::memcpy(stream_buf_.data() + s * H, embed_buf_.data(), H * sizeof(bf16_t));
    }
    linear_->wait_async(h_ple);
    finish_ple_token(ple_proj_buf_.data(), ple_per_layer_buf_.data());
    if (trace) {
        trace("per_layer_inputs", ple_per_layer_buf_.data(), L_tot * ple);
    }
    if (prof) {
        profile_.embed_ple_ms += ms_since(t_ep0, clock::now());
    }

    float h_pre[4], h_post[4], h_res[16];
    for (size_t L = 0; L < L_tot; ++L) {
        const auto& lw = layers_[L];

        // Attention Raon-mHC site
        const auto t_m0 = prof ? clock::now() : clock::time_point{};
        run_mhc_route(stream_buf_.data(), lw.attn_mhc, h_pre, h_post, h_res);
        run_mhc_aggregate(stream_buf_.data(), h_pre, branch_in_buf_.data());
        rms_norm_bf16_to_bf16(branch_in_buf_.data(), lw.input_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);
        if (prof) profile_.mhc_ms += ms_since(t_m0, clock::now());

        if (lw.is_rda) {
            if (!prof) {
                run_rda_step(L, branch_in_buf_.data(), branch_out_buf_.data());
            } else {
                const auto& r = lw.rda;
                const auto t0 = clock::now();
                const NpuAsyncHandle h_qkv = linear_->start_linear_q4k(
                    branch_in_buf_.data(), r.qkvgf_a_proj, rda_in_proj_buf_.data(), 1);
                linear_->linear_bf16_f32(branch_in_buf_.data(), r.b_w_proj, rda_bw_buf_.data(), 1);
                linear_->wait_async(h_qkv);
                const auto t1 = clock::now();
                run_rda_core_step(
                    L, branch_in_buf_.data(), rda_in_proj_buf_.data(), rda_out_buf_.data(), /*bw_precomputed=*/true);
                const auto t2 = clock::now();
                linear_->linear_q4k(rda_out_buf_.data(), r.o_proj, branch_out_buf_.data(), 1);
                const auto t3 = clock::now();
                profile_.rda_qkv_proj_ms += ms_since(t0, t1) + ms_since(t2, t3);
                profile_.rda_core_ms += ms_since(t1, t2);
            }
        } else {
            if (!prof) {
                run_mla_step(L, branch_in_buf_.data(), branch_out_buf_.data());
            } else {
                const auto& m = lw.mla;
                const auto t0 = clock::now();
                linear_->linear_q4k(branch_in_buf_.data(), m.qkv_a_g_proj, mla_in_proj_buf_.data(), 1);
                prepare_mla_q_and_kv(lw, static_cast<size_t>(current_ctx_len_), mla_in_proj_buf_.data(), mla_q_lat_buf_.data());
                linear_->linear_q4k(mla_q_lat_buf_.data(), m.q_b_proj, mla_q_buf_.data(), 1);
                const auto t1 = clock::now();
                run_mla_attn_step(
                    L,
                    static_cast<size_t>(current_ctx_len_) + 1,
                    mla_q_buf_.data(),
                    mla_in_proj_buf_.data() + g_offset,
                    mla_ctx_buf_.data());
                const auto t2 = clock::now();
                linear_->linear_q4k(mla_ctx_buf_.data(), m.o_proj, branch_out_buf_.data(), 1);
                const auto t3 = clock::now();
                profile_.mla_proj_ms += ms_since(t0, t1) + ms_since(t2, t3);
                profile_.mla_attn_ms += ms_since(t1, t2);
            }
        }

        const auto t_m1 = prof ? clock::now() : clock::time_point{};
        run_mhc_mix(stream_buf_.data(), branch_out_buf_.data(), h_post, h_res, stream_next_buf_.data());
        stream_buf_.swap(stream_next_buf_);

        // MLP Raon-mHC site
        run_mhc_route(stream_buf_.data(), lw.mlp_mhc, h_pre, h_post, h_res);
        run_mhc_aggregate(stream_buf_.data(), h_pre, branch_in_buf_.data());
        rms_norm_bf16_to_bf16(branch_in_buf_.data(), lw.post_attn_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);
        if (prof) profile_.mhc_ms += ms_since(t_m1, clock::now());

        const auto t_mlp0 = prof ? clock::now() : clock::time_point{};
        if (linear_->supports_fused_decode_mlp()) {
            linear_->linear_q4k_decode_mlp(branch_in_buf_.data(), lw.mlp_gate_up, lw.mlp_down, branch_out_buf_.data());
        } else {
            linear_->linear_q4k(branch_in_buf_.data(), lw.mlp_gate_up, mlp_gate_up_buf_.data(), 1);
            for (size_t i = 0; i < I; ++i) {
                const float g = silu_f32(bf16_to_f32(mlp_gate_up_buf_[i]));
                const float u = bf16_to_f32(mlp_gate_up_buf_[I + i]);
                mlp_act_buf_[i] = f32_to_bf16_rne(g * u);
            }
            linear_->linear_q4k(mlp_act_buf_.data(), lw.mlp_down, branch_out_buf_.data(), 1);
        }
        if (prof) profile_.mlp_ms += ms_since(t_mlp0, clock::now());

        const auto t_m2 = prof ? clock::now() : clock::time_point{};
        run_mhc_mix(stream_buf_.data(), branch_out_buf_.data(), h_post, h_res, stream_next_buf_.data());
        stream_buf_.swap(stream_next_buf_);
        if (prof) profile_.mhc_ms += ms_since(t_m2, clock::now());

        // Layer-level PLE input gate (after MLP mHC mix)
        const auto t_p0 = prof ? clock::now() : clock::time_point{};
        run_ple_gate(L, ple_per_layer_buf_.data() + L * ple, stream_buf_.data());
        if (prof) profile_.ple_gate_ms += ms_since(t_p0, clock::now());

        if (trace && (L == 0 || L == 3 || L == 11 || L == 23)) {
            std::vector<float> tmp(cfg_.raon_mhc_streams * H);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32(stream_buf_[i]);
            const std::string tag = L == 0 ? "layer_0_rda" : ("layer_" + std::to_string(L) + "_mla");
            trace(tag, tmp.data(), tmp.size());
        }
    }

    ++current_ctx_len_;
    active_tokens_.push_back(token_id);
    mla_resident_tokens_ = active_tokens_;
    last_step_has_logits_ = emit_logits;

    if (!emit_logits) {
        if (has_mtp_) {
            compute_normed_hidden(stream_buf_.data(), last_hidden_buf_.data());
        }
        if (prof) {
            profile_.last_tokens += 1;
            profile_.total_ms += ms_since(t_total0, clock::now());
        }
        return nullptr;
    }

    const auto t_lm0 = prof ? clock::now() : clock::time_point{};
    const bf16_t* out = compute_final_logits(stream_buf_.data(), trace);
    if (has_mtp_) {
        std::memcpy(last_hidden_buf_.data(), branch_out_buf_.data(), H * sizeof(bf16_t));
    }
    if (prof) {
        const auto t_end = clock::now();
        profile_.lm_head_ms += ms_since(t_lm0, t_end);
        profile_.last_tokens += 1;
        profile_.total_ms += ms_since(t_total0, t_end);
    }
    return out;
}

const bf16_t* RaonModel::step_2_tokens(int32_t tok0, int32_t tok1, bool draft_from_pl) {
    const size_t P = static_cast<size_t>(current_ctx_len_);
    if (P + 2 > max_ctx_len_) {
        throw std::runtime_error("Context length exceeded max_context_length during step_2_tokens");
    }

    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0, clock::time_point t1) noexcept {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const bool prof = profiling_;
    const auto t_total0 = prof ? clock::now() : clock::time_point{};

    const size_t H = cfg_.hidden_size;
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const size_t S = cfg_.raon_mhc_streams;
    const size_t I = cfg_.intermediate_size;
    const size_t rda_proj = cfg_.rda_num_heads * cfg_.rda_head_dim;
    const size_t q_lora = cfg_.q_lora_rank;
    const size_t kv_lora = cfg_.kv_lora_rank;
    const size_t qk_nope = cfg_.qk_nope_head_dim;
    const size_t qk_pe = cfg_.qk_rope_head_dim;
    const size_t v_dim = cfg_.v_head_dim;
    const size_t q_hd = qk_nope + qk_pe;
    const size_t latent_width = kv_lora + qk_pe;
    const size_t mla_in_dim = mla_in_proj_buf_.size();
    const size_t g_offset = q_lora + kv_lora + qk_pe;
    const size_t n_heads = cfg_.num_attention_heads;
    const size_t q_dim = n_heads * q_hd;
    const size_t ctx_dim = n_heads * v_dim;

    // 1. Embeddings + batched PLE (T = 2) overlapped with NPU ple_emb_proj
    const auto t_ep0 = prof ? clock::now() : clock::time_point{};
    decode_q8_row_to_bf16(embed_tokens_, tok0, m2_embed_buf_.data());
    decode_q8_row_to_bf16(embed_tokens_, tok1, m2_embed_buf_.data() + H);
    const NpuAsyncHandle h_ple_m2 = linear_->start_linear_q4k(
        m2_embed_buf_.data(), ple_emb_proj_, m2_ple_proj_buf_.data(), 2);
    decode_ple_row(tok0, m2_ple_per_layer_buf_.data());
    decode_ple_row(tok1, m2_ple_per_layer_buf_.data() + L_tot * ple);
    for (size_t s = 0; s < S; ++s) {
        std::memcpy(m2_stream_buf_.data() + s * H, m2_embed_buf_.data(), H * sizeof(bf16_t));
        std::memcpy(m2_stream_buf_.data() + S * H + s * H, m2_embed_buf_.data() + H, H * sizeof(bf16_t));
    }
    linear_->wait_async(h_ple_m2);
    finish_ple_token(m2_ple_proj_buf_.data(), m2_ple_per_layer_buf_.data());
    finish_ple_token(m2_ple_proj_buf_.data() + L_tot * ple, m2_ple_per_layer_buf_.data() + L_tot * ple);
    if (prof) profile_.embed_ple_ms += ms_since(t_ep0, clock::now());

    float h_pre[8], h_post[8], h_res[32];
    const bool use_fused_m2_mlp = linear_->supports_fused_decode_mlp();

    for (size_t L = 0; L < L_tot; ++L) {
        const auto& lw = layers_[L];

        const auto t_m0 = prof ? clock::now() : clock::time_point{};
        run_mhc_route_batch(
            m2_stream_buf_.data(), 2, lw.attn_mhc,
            m2_mhc_flat_buf_.data(), m2_mhc_phi_buf_.data(), h_pre, h_post, h_res);
        run_mhc_agg_norm_batch(m2_stream_buf_.data(), 2, h_pre, lw.input_norm, m2_branch_in_buf_.data());
        if (prof) profile_.mhc_ms += ms_since(t_m0, clock::now());

        if (lw.is_rda) {
            const auto t0 = prof ? clock::now() : clock::time_point{};
            const NpuAsyncHandle h_qkv = linear_->start_linear_q4k(
                m2_branch_in_buf_.data(), lw.rda.qkvgf_a_proj, m2_rda_in_proj_buf_.data(), 2);
            linear_->linear_bf16_f32(m2_branch_in_buf_.data(), lw.rda.b_w_proj, m2_rda_bw_buf_.data(), 2);
            linear_->wait_async(h_qkv);
            const auto t1 = prof ? clock::now() : clock::time_point{};
            run_rda_core_step_m2(
                L, m2_branch_in_buf_.data(), m2_rda_in_proj_buf_.data(), m2_rda_out_buf_.data(), /*bw_precomputed=*/true);
            const auto t2 = prof ? clock::now() : clock::time_point{};
            linear_->linear_q4k(m2_rda_out_buf_.data(), lw.rda.o_proj, m2_branch_out_buf_.data(), 2);
            if (prof) {
                const auto t3 = clock::now();
                profile_.rda_qkv_proj_ms += ms_since(t0, t1) + ms_since(t2, t3);
                profile_.rda_core_ms += ms_since(t1, t2);
            }
        } else {
            const auto& m = lw.mla;
            const auto t0 = prof ? clock::now() : clock::time_point{};
            linear_->linear_q4k(m2_branch_in_buf_.data(), m.qkv_a_g_proj, m2_mla_in_proj_buf_.data(), 2);
            prepare_mla_q_and_kv(lw, P + 0, m2_mla_in_proj_buf_.data(), m2_mla_q_lat_buf_.data());
            prepare_mla_q_and_kv(lw, P + 1, m2_mla_in_proj_buf_.data() + mla_in_dim, m2_mla_q_lat_buf_.data() + q_lora);
            linear_->linear_q4k(m2_mla_q_lat_buf_.data(), m.q_b_proj, m2_mla_q_buf_.data(), 2);
            const auto t1 = prof ? clock::now() : clock::time_point{};

            if (linear_->is_mla_decode_npu_active() && (P + 2) >= linear_->mla_decode_min_kv()) {
                const bf16_t* cache_base = mla_latent_cache_[lw.mla_cache_idx].data();
                const size_t cidx = static_cast<size_t>(lw.mla_cache_idx);
                const size_t dirty_from = (cidx < mla_kv_dirty_from_.size()) ? mla_kv_dirty_from_[cidx] : 0;
                linear_->sync_mla_decode_kv(cidx, cache_base, latent_width, dirty_from, P + 2);
                if (cidx < mla_kv_dirty_from_.size()) {
                    mla_kv_dirty_from_[cidx] = P + 2;
                }
                const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(q_hd));
                const size_t uk_groups = kv_lora / kQ4nxGroup;
                const size_t uv_groups = kv_lora / kQ4nxGroup;
                const size_t q_abs_stride = n_heads * latent_width;
                const size_t attn_lat_stride = n_heads * kv_lora;

                // Single W_UK pass across BOTH tokens (reuses INT8->FP32 weights in registers)
                pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
                    alignas(64) float qa0[512], qa1[512];
                    for (size_t h = h_begin; h < h_end; ++h) {
                        std::memset(qa0, 0, sizeof(qa0));
                        std::memset(qa1, 0, sizeof(qa1));
                        const bf16_t* qh0 = m2_mla_q_buf_.data() + h * q_hd;
                        const bf16_t* qh1 = qh0 + q_dim;
                        const int8_t* uk_q = m.w_uk.q + h * (qk_nope * kv_lora);
                        const float* uk_s = m.w_uk.scale + h * (qk_nope * uk_groups);
                        for (size_t d = 0; d < qk_nope; ++d) {
                            const float qd0 = bf16_to_f32(qh0[d]);
                            const float qd1 = bf16_to_f32(qh1[d]);
                            const int8_t* uk_row_q = uk_q + d * kv_lora;
                            const float* uk_row_s = uk_s + d * uk_groups;
                            for (size_t g = 0; g < uk_groups; ++g) {
                                const __m512 vc0 = _mm512_set1_ps(qd0 * uk_row_s[g]);
                                const __m512 vc1 = _mm512_set1_ps(qd1 * uk_row_s[g]);
                                const int8_t* qg = uk_row_q + g * kQ4nxGroup;
                                const __m512 w0 = load_i8_16_as_f32_v(qg);
                                const __m512 w1 = load_i8_16_as_f32_v(qg + 16);
                                float* dst0 = qa0 + g * kQ4nxGroup;
                                float* dst1 = qa1 + g * kQ4nxGroup;
                                _mm512_storeu_ps(dst0, _mm512_fmadd_ps(vc0, w0, _mm512_loadu_ps(dst0)));
                                _mm512_storeu_ps(dst0 + 16, _mm512_fmadd_ps(vc0, w1, _mm512_loadu_ps(dst0 + 16)));
                                _mm512_storeu_ps(dst1, _mm512_fmadd_ps(vc1, w0, _mm512_loadu_ps(dst1)));
                                _mm512_storeu_ps(dst1 + 16, _mm512_fmadd_ps(vc1, w1, _mm512_loadu_ps(dst1 + 16)));
                            }
                        }
                        bf16_t* d0 = m2_mla_q_abs_buf_.data() + h * latent_width;
                        bf16_t* d1 = d0 + q_abs_stride;
                        for (size_t r = 0; r < kv_lora; r += 16) {
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d0 + r), pack_f32_16_to_bf16_rne_v(_mm512_loadu_ps(qa0 + r)));
                            _mm256_storeu_si256(reinterpret_cast<__m256i*>(d1 + r), pack_f32_16_to_bf16_rne_v(_mm512_loadu_ps(qa1 + r)));
                        }
                        std::memcpy(d0 + kv_lora, qh0 + qk_nope, qk_pe * sizeof(bf16_t));
                        std::memcpy(d1 + kv_lora, qh1 + qk_nope, qk_pe * sizeof(bf16_t));
                    }
                });

                const bool ok_m2 = linear_->mla_decode_attention_m2(
                    cidx,
                    m2_mla_q_abs_buf_.data(),
                    m2_mla_q_abs_buf_.data() + q_abs_stride,
                    cache_base,
                    P + 1,
                    P + 2,
                    softmax_scale,
                    m2_mla_attn_lat_buf_.data(),
                    m2_mla_attn_lat_buf_.data() + attn_lat_stride);

                if (ok_m2) {
                    // Single W_UV pass across BOTH tokens
                    pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
                        for (size_t h = h_begin; h < h_end; ++h) {
                            const float* al0 = m2_mla_attn_lat_buf_.data() + h * kv_lora;
                            const float* al1 = al0 + attn_lat_stride;
                            const bf16_t* gh0 = m2_mla_in_proj_buf_.data() + g_offset + h * v_dim;
                            const bf16_t* gh1 = gh0 + mla_in_dim;
                            bf16_t* dst0 = m2_mla_ctx_buf_.data() + h * v_dim;
                            bf16_t* dst1 = dst0 + ctx_dim;
                            project_w_uv_gated_2tok(
                                al0,
                                al1,
                                m.w_uv.q + h * (v_dim * kv_lora),
                                m.w_uv.scale + h * (v_dim * uv_groups),
                                gh0,
                                gh1,
                                dst0,
                                dst1,
                                v_dim,
                                kv_lora);
                        }
                    });
                } else {
                    run_mla_attn_step_for_layer(
                        lw, P + 1, m2_mla_q_buf_.data(), m2_mla_in_proj_buf_.data() + g_offset, m2_mla_ctx_buf_.data());
                    run_mla_attn_step_for_layer(
                        lw, P + 2, m2_mla_q_buf_.data() + q_dim, m2_mla_in_proj_buf_.data() + mla_in_dim + g_offset,
                        m2_mla_ctx_buf_.data() + ctx_dim);
                }
            } else {
                run_mla_batch(L, P, 2, m2_mla_q_buf_.data(), m2_mla_in_proj_buf_.data(), mla_in_dim, g_offset, m2_mla_ctx_buf_.data());
            }

            const auto t2 = prof ? clock::now() : clock::time_point{};
            linear_->linear_q4k(m2_mla_ctx_buf_.data(), m.o_proj, m2_branch_out_buf_.data(), 2);
            if (prof) {
                const auto t3 = clock::now();
                profile_.mla_proj_ms += ms_since(t0, t1) + ms_since(t2, t3);
                profile_.mla_attn_ms += ms_since(t1, t2);
            }
        }

        const auto t_m1 = prof ? clock::now() : clock::time_point{};
        run_mhc_mix_batch(m2_stream_buf_.data(), m2_branch_out_buf_.data(), 2, h_post, h_res, m2_stream_next_buf_.data());
        m2_stream_buf_.swap(m2_stream_next_buf_);

        run_mhc_route_batch(
            m2_stream_buf_.data(), 2, lw.mlp_mhc,
            m2_mhc_flat_buf_.data(), m2_mhc_phi_buf_.data(), h_pre, h_post, h_res);
        run_mhc_agg_norm_batch(m2_stream_buf_.data(), 2, h_pre, lw.post_attn_norm, m2_branch_in_buf_.data());
        if (prof) profile_.mhc_ms += ms_since(t_m1, clock::now());

        const auto t_mlp0 = prof ? clock::now() : clock::time_point{};
        if (use_fused_m2_mlp) {
            linear_->linear_q4k_decode_mlp_m2(
                m2_branch_in_buf_.data(), lw.mlp_gate_up, lw.mlp_down, m2_branch_out_buf_.data());
        } else {
            linear_->linear_q4k(m2_branch_in_buf_.data(), lw.mlp_gate_up, m2_mlp_gate_up_buf_.data(), 2);
            for (size_t t = 0; t < 2; ++t) {
                const bf16_t* gu = m2_mlp_gate_up_buf_.data() + t * (2 * I);
                bf16_t* act = m2_mlp_act_buf_.data() + t * I;
                for (size_t i = 0; i < I; ++i) {
                    act[i] = f32_to_bf16_rne(silu_f32(bf16_to_f32(gu[i])) * bf16_to_f32(gu[I + i]));
                }
            }
            linear_->linear_q4k(m2_mlp_act_buf_.data(), lw.mlp_down, m2_branch_out_buf_.data(), 2);
        }
        if (prof) profile_.mlp_ms += ms_since(t_mlp0, clock::now());

        const auto t_m2 = prof ? clock::now() : clock::time_point{};
        run_mhc_mix_batch(m2_stream_buf_.data(), m2_branch_out_buf_.data(), 2, h_post, h_res, m2_stream_next_buf_.data());
        m2_stream_buf_.swap(m2_stream_next_buf_);
        if (prof) profile_.mhc_ms += ms_since(t_m2, clock::now());

        const auto t_p0 = prof ? clock::now() : clock::time_point{};
        run_ple_gate_batch(
            L, 2, m2_ple_per_layer_buf_.data(), L_tot, m2_stream_buf_.data(),
            m2_ple_mean_buf_.data(), m2_ple_gated_buf_.data(), m2_ple_delta_raw_buf_.data());
        if (prof) profile_.ple_gate_ms += ms_since(t_p0, clock::now());
    }

    const auto t_lm0 = prof ? clock::now() : clock::time_point{};
    compute_normed_hidden(m2_stream_buf_.data(), m2_normed_buf_.data());
    compute_normed_hidden(m2_stream_buf_.data() + S * H, m2_normed_buf_.data() + H);
    linear_->linear_q4k_m2_split(
        m2_normed_buf_.data(), lm_head_q4k_, logits_buf_.data(), spec_.shadow_logits.data());

    std::memcpy(stream_buf_.data(), m2_stream_buf_.data(), S * H * sizeof(bf16_t));
    std::memcpy(spec_.shadow_stream.data(), m2_stream_buf_.data() + S * H, S * H * sizeof(bf16_t));
    std::memcpy(last_hidden_buf_.data(), m2_normed_buf_.data(), H * sizeof(bf16_t));
    std::memcpy(spec_.prev_hidden.data(), m2_normed_buf_.data(), H * sizeof(bf16_t));
    std::memcpy(spec_.shadow_hidden.data(), m2_normed_buf_.data() + H, H * sizeof(bf16_t));

    current_ctx_len_ = static_cast<int32_t>(P + 1);
    active_tokens_.push_back(tok0);
    mla_resident_tokens_ = active_tokens_;
    last_step_has_logits_ = true;
    spec_.valid = true;
    spec_.used_pl = draft_from_pl;
    spec_.draft_token = tok1;

    if (prof) {
        const auto t_end = clock::now();
        profile_.lm_head_ms += ms_since(t_lm0, t_end);
        profile_.last_tokens += 1;
        profile_.total_ms += ms_since(t_total0, t_end);
    }
    return logits_buf_.data();
}

const bf16_t* RaonModel::prefill(
    const int32_t* tokens, size_t count, const LayerTraceCallback& trace) {
    if (count == 0) {
        throw std::invalid_argument("prefill() requires at least 1 token");
    }
    if (static_cast<uint64_t>(current_ctx_len_) + count > max_ctx_len_) {
        throw std::runtime_error("Context length exceeded max_context_length");
    }
    spec_.valid = false;

    auto caller_guard = pool_.scoped_caller_policy();

    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t0, clock::time_point t1) noexcept {
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    };
    const bool prof = profiling_;
    const auto t_total0 = prof ? clock::now() : clock::time_point{};

    const size_t H = cfg_.hidden_size;
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t S = cfg_.raon_mhc_streams;  // 4
    const size_t rda_proj = cfg_.rda_num_heads * cfg_.rda_head_dim;  // 2048
    const size_t q_lora = cfg_.q_lora_rank;
    const size_t kv_lora = cfg_.kv_lora_rank;
    const size_t qk_pe = cfg_.qk_rope_head_dim;
    const size_t mla_in_dim = mla_in_proj_buf_.size();
    const size_t mla_g_off = q_lora + kv_lora + qk_pe;

    const size_t base_ctx = static_cast<size_t>(current_ctx_len_);
    const bool use_cache = prefix_cache_.enabled() && !trace && (active_tokens_.size() == base_ctx);
    if (use_cache) {
        std::vector<int32_t> full_seq;
        full_seq.reserve(base_ctx + count);
        full_seq.insert(full_seq.end(), active_tokens_.begin(), active_tokens_.end());
        full_seq.insert(full_seq.end(), tokens, tokens + count);

        const PrefixMatch match = prefix_cache_.find_longest_match(
            full_seq.data(), full_seq.size(), base_ctx + 1, /*require_logits_or_stream_on_exact=*/true);
        if (match.node_id != 0 && match.matched_len > base_ctx) {
            const size_t limit = std::min({mla_resident_tokens_.size(), full_seq.size(), match.matched_len});
            size_t resident_shared = 0;
            while (resident_shared < limit && mla_resident_tokens_[resident_shared] == full_seq[resident_shared]) {
                ++resident_shared;
            }
            const size_t restored = prefix_cache_.restore_into(
                match.node_id,
                conv_states_,
                rda_states_,
                mla_latent_cache_,
                kv_lora + qk_pe,
                resident_shared,
                stream_buf_.data(),
                S * H,
                logits_buf_.data(),
                cfg_.vocab_size);
            if (restored == match.matched_len) {
                const size_t reused = match.matched_len - base_ctx;
                const bool exact_hit = (match.matched_len == full_seq.size());
                prefix_cache_.record_hit(reused, exact_hit);
                current_ctx_len_ = static_cast<int32_t>(match.matched_len);
                active_tokens_.assign(full_seq.begin(), full_seq.begin() + match.matched_len);
                mla_resident_tokens_ = active_tokens_;
                for (auto& d : mla_kv_dirty_from_) {
                    d = std::min(d, resident_shared);
                }
                tokens += reused;
                count -= reused;
                if (has_mtp_) {
                    compute_normed_hidden(stream_buf_.data(), last_hidden_buf_.data());
                }

                if (count == 0) {
                    if (!match.has_logits) {
                        const auto t_lm0 = prof ? clock::now() : clock::time_point{};
                        compute_final_logits(stream_buf_.data(), nullptr);
                        if (prof) profile_.lm_head_ms += ms_since(t_lm0, clock::now());
                        prefix_cache_.insert(
                            active_tokens_.data(),
                            active_tokens_.size(),
                            conv_states_,
                            rda_states_,
                            mla_latent_cache_,
                            kv_lora + qk_pe,
                            stream_buf_.data(),
                            S * H,
                            logits_buf_.data(),
                            cfg_.vocab_size);
                    }
                    last_step_has_logits_ = true;
                    if (prof) {
                        profile_.total_ms += ms_since(t_total0, clock::now());
                    }
                    return logits_buf_.data();
                }
            } else {
                prefix_cache_.record_miss();
            }
        } else {
            prefix_cache_.record_miss();
        }
    }

    if (count == 1) {
        const bf16_t* out = step_token(tokens[0], true, trace);
        if (use_cache && active_tokens_.size() >= prefix_cache_.min_tokens()) {
            prefix_cache_.insert(
                active_tokens_.data(),
                active_tokens_.size(),
                conv_states_,
                rda_states_,
                mla_latent_cache_,
                kv_lora + qk_pe,
                stream_buf_.data(),
                S * H,
                out,
                cfg_.vocab_size);
        }
        return out;
    }

    size_t chunk_tokens = (count > 1024) ? 1024 : 512;
    if (use_cache && prefix_cache_.stride_tokens() >= 128 &&
        prefix_cache_.stride_tokens() < chunk_tokens) {
        chunk_tokens = ((prefix_cache_.stride_tokens() + 127u) / 128u) * 128u;
    }
    if (const char* env_chunk = std::getenv("RAON_PREFILL_CHUNK")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env_chunk, &end, 10);
        if (end != env_chunk && parsed >= 128) {
            const size_t rounded = ((static_cast<size_t>(parsed) + 127u) / 128u) * 128u;
            chunk_tokens = std::clamp<size_t>(rounded, 128u, 4096u);
        }
    }

    const size_t first_chunk = std::min(chunk_tokens, count);
    ensure_prefill_scratch(first_chunk);
    auto& embed_batch = prefill_scratch_.embed_batch;
    auto& ple_proj_batch = prefill_scratch_.ple_proj_batch;
    auto& ple_per_layer_batch = prefill_scratch_.ple_per_layer_batch;
    auto& stream_batch = prefill_scratch_.stream_batch;
    auto& stream_next_batch = prefill_scratch_.stream_next_batch;
    auto& branch_in_batch = prefill_scratch_.branch_in_batch;
    auto& branch_out_batch = prefill_scratch_.branch_out_batch;
    auto& rda_in_batch = prefill_scratch_.rda_in_batch;
    auto& rda_out_batch = prefill_scratch_.rda_out_batch;
    auto& mla_in_batch = prefill_scratch_.mla_in_batch;
    auto& mla_q_lat_batch = prefill_scratch_.mla_q_lat_batch;
    auto& mla_q_batch = prefill_scratch_.mla_q_batch;
    auto& mla_ctx_batch = prefill_scratch_.mla_ctx_batch;
    auto& mlp_gate_up_batch = prefill_scratch_.mlp_gate_up_batch;
    auto& mlp_act_batch = prefill_scratch_.mlp_act_batch;
    auto& mhc_flat_batch = prefill_scratch_.mhc_flat_batch;
    auto& mhc_phi_batch = prefill_scratch_.mhc_phi_batch;
    auto& h_pre_batch = prefill_scratch_.h_pre_batch;
    auto& h_post_batch = prefill_scratch_.h_post_batch;
    auto& h_res_batch = prefill_scratch_.h_res_batch;
    auto& ple_mean_batch = prefill_scratch_.ple_mean_batch;
    auto& ple_gated_batch = prefill_scratch_.ple_gated_batch;
    auto& ple_delta_raw_batch = prefill_scratch_.ple_delta_raw_batch;

    const bf16_t* final_logits = nullptr;

    for (size_t pos = 0; pos < count; pos += chunk_tokens) {
        const size_t T = std::min(chunk_tokens, count - pos);
        const bool is_last_chunk = (pos + T == count);
        const size_t ctx_start = static_cast<size_t>(current_ctx_len_);
        const size_t t_grain = std::max<size_t>(1, T / (pool_.num_threads() * 2));

        // 1. Embeddings + batched PLE projection
        const auto t_ep0 = prof ? clock::now() : clock::time_point{};
        pool_.parallel_for(T, t_grain, [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                decode_q8_row_to_bf16(embed_tokens_, tokens[pos + t], embed_batch.data() + t * H);
            }
        });
        if (trace && is_last_chunk) {
            const bf16_t* last_emb = embed_batch.data() + (T - 1) * H;
            std::vector<float> tmp(H);
            for (size_t i = 0; i < H; ++i) tmp[i] = bf16_to_f32(last_emb[i]);
            trace("embed_tokens", tmp.data(), H);
        }

        linear_->linear_q4k(embed_batch.data(), ple_emb_proj_, ple_proj_batch.data(), T);
        pool_.parallel_for(T, t_grain, [&](size_t tb, size_t te) {
            for (size_t t = tb; t < te; ++t) {
                compute_ple_token(
                    tokens[pos + t],
                    ple_proj_batch.data() + t * (L_tot * ple),
                    ple_per_layer_batch.data() + t * (L_tot * ple));
                bf16_t* dst_stream = stream_batch.data() + t * (S * H);
                const bf16_t* emb_t = embed_batch.data() + t * H;
                for (size_t s = 0; s < S; ++s) {
                    std::memcpy(dst_stream + s * H, emb_t, H * sizeof(bf16_t));
                }
            }
        });
        if (prof) profile_.embed_ple_ms += ms_since(t_ep0, clock::now());
        if (trace && is_last_chunk) {
            trace("per_layer_inputs", ple_per_layer_batch.data() + (T - 1) * (L_tot * ple), L_tot * ple);
        }

        // 2. Layer-by-layer batched forward
        for (size_t L = 0; L < L_tot; ++L) {
            const auto& lw = layers_[L];

            // Attention mHC route + aggregate + input RMSNorm
            const auto t_m0 = prof ? clock::now() : clock::time_point{};
            run_mhc_route_batch(
                stream_batch.data(), T, lw.attn_mhc,
                mhc_flat_batch.data(), mhc_phi_batch.data(),
                h_pre_batch.data(), h_post_batch.data(), h_res_batch.data());
            run_mhc_agg_norm_batch(
                stream_batch.data(), T, h_pre_batch.data(), lw.input_norm, branch_in_batch.data());
            if (prof) profile_.mhc_ms += ms_since(t_m0, clock::now());

            if (lw.is_rda) {
                const auto t0 = prof ? clock::now() : clock::time_point{};
                linear_->linear_q4k(branch_in_batch.data(), lw.rda.qkvgf_a_proj, rda_in_batch.data(), T);
                const auto t1 = prof ? clock::now() : clock::time_point{};
                run_rda_batch(L, T, branch_in_batch.data(), rda_in_batch.data(), rda_out_batch.data());
                const auto t2 = prof ? clock::now() : clock::time_point{};
                linear_->linear_q4k(rda_out_batch.data(), lw.rda.o_proj, branch_out_batch.data(), T);
                if (prof) {
                    const auto t3 = clock::now();
                    profile_.rda_qkv_proj_ms += ms_since(t0, t1) + ms_since(t2, t3);
                    profile_.rda_core_ms += ms_since(t1, t2);
                }
            } else {
                const auto t0 = prof ? clock::now() : clock::time_point{};
                linear_->linear_q4k(branch_in_batch.data(), lw.mla.qkv_a_g_proj, mla_in_batch.data(), T);
                pool_.parallel_for(T, t_grain, [&](size_t tb, size_t te) {
                    for (size_t t = tb; t < te; ++t) {
                        prepare_mla_q_and_kv(
                            lw, ctx_start + t,
                            mla_in_batch.data() + t * mla_in_dim,
                            mla_q_lat_batch.data() + t * q_lora);
                    }
                });
                linear_->linear_q4k(mla_q_lat_batch.data(), lw.mla.q_b_proj, mla_q_batch.data(), T);
                const auto t1 = prof ? clock::now() : clock::time_point{};
                size_t absorbed_delta_max_t = 16;
                if (const char* env_delta = std::getenv("RAON_MLA_ABSORBED_DELTA_MAX_T")) {
                    char* end = nullptr;
                    const unsigned long parsed = std::strtoul(env_delta, &end, 10);
                    if (end != env_delta) {
                        absorbed_delta_max_t = static_cast<size_t>(parsed);
                    }
                }
                const bool prefer_absorbed_delta =
                    (absorbed_delta_max_t > 0 && ctx_start >= 2048 && T <= absorbed_delta_max_t &&
                     ctx_start >= 4 * T);
                if (use_unabsorbed_mla_ && (ctx_start + T) >= 64 && !prefer_absorbed_delta) {
                    run_mla_unabsorbed_batch(
                        L, ctx_start, T,
                        mla_q_batch.data(), mla_in_batch.data(), mla_in_dim, mla_g_off,
                        mla_ctx_batch.data());
                } else {
                    run_mla_batch(
                        L, ctx_start, T,
                        mla_q_batch.data(), mla_in_batch.data(), mla_in_dim, mla_g_off,
                        mla_ctx_batch.data());
                }
                const auto t2 = prof ? clock::now() : clock::time_point{};
                linear_->linear_q4k(mla_ctx_batch.data(), lw.mla.o_proj, branch_out_batch.data(), T);
                if (prof) {
                    const auto t3 = clock::now();
                    profile_.mla_proj_ms += ms_since(t0, t1) + ms_since(t2, t3);
                    profile_.mla_attn_ms += ms_since(t1, t2);
                }
            }

            // Attention mHC mix + MLP mHC route + aggregate + post_attn RMSNorm
            const auto t_m1 = prof ? clock::now() : clock::time_point{};
            run_mhc_mix_batch(
                stream_batch.data(), branch_out_batch.data(), T,
                h_post_batch.data(), h_res_batch.data(), stream_next_batch.data());
            stream_batch.swap(stream_next_batch);

            run_mhc_route_batch(
                stream_batch.data(), T, lw.mlp_mhc,
                mhc_flat_batch.data(), mhc_phi_batch.data(),
                h_pre_batch.data(), h_post_batch.data(), h_res_batch.data());
            run_mhc_agg_norm_batch(
                stream_batch.data(), T, h_pre_batch.data(), lw.post_attn_norm, branch_in_batch.data());
            if (prof) profile_.mhc_ms += ms_since(t_m1, clock::now());

            // Batched MLP Gate+Up -> SwiGLU (fused on NPU when supported) -> Batched MLP Down
            const auto t_mlp0 = prof ? clock::now() : clock::time_point{};
            if (linear_->supports_prefill_fused_mlp() && T >= 16) {
                linear_->linear_q4k_prefill_mlp(
                    branch_in_batch.data(), lw.mlp_gate_up, lw.mlp_down, branch_out_batch.data(), T);
            } else {
                if (linear_->supports_fused_swiglu() && T >= 16) {
                    linear_->linear_q4k_swiglu(branch_in_batch.data(), lw.mlp_gate_up, mlp_act_batch.data(), T);
                } else {
                    linear_->linear_q4k(branch_in_batch.data(), lw.mlp_gate_up, mlp_gate_up_batch.data(), T);
                    pool_.parallel_for(T, t_grain, [&](size_t tb, size_t te) {
                        for (size_t t = tb; t < te; ++t) {
                            const bf16_t* gu = mlp_gate_up_batch.data() + t * (2 * I);
                            bf16_t* act = mlp_act_batch.data() + t * I;
                            for (size_t i = 0; i < I; ++i) {
                                const float g = silu_f32(bf16_to_f32(gu[i]));
                                const float u = bf16_to_f32(gu[I + i]);
                                act[i] = f32_to_bf16_rne(g * u);
                            }
                        }
                    });
                }
                linear_->linear_q4k(mlp_act_batch.data(), lw.mlp_down, branch_out_batch.data(), T);
            }
            if (prof) profile_.mlp_ms += ms_since(t_mlp0, clock::now());

            // MLP mHC mix + PLE gate
            const auto t_m2 = prof ? clock::now() : clock::time_point{};
            run_mhc_mix_batch(
                stream_batch.data(), branch_out_batch.data(), T,
                h_post_batch.data(), h_res_batch.data(), stream_next_batch.data());
            stream_batch.swap(stream_next_batch);
            if (prof) profile_.mhc_ms += ms_since(t_m2, clock::now());

            const auto t_p0 = prof ? clock::now() : clock::time_point{};
            run_ple_gate_batch(
                L, T, ple_per_layer_batch.data(), L_tot, stream_batch.data(),
                ple_mean_batch.data(), ple_gated_batch.data(), ple_delta_raw_batch.data());
            if (prof) profile_.ple_gate_ms += ms_since(t_p0, clock::now());

            if (trace && is_last_chunk && (L == 0 || L == 3 || L == 11 || L == 23)) {
                const bf16_t* last_st = stream_batch.data() + (T - 1) * (S * H);
                std::vector<float> tmp(S * H);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32(last_st[i]);
                const std::string tag = L == 0 ? "layer_0_rda" : ("layer_" + std::to_string(L) + "_mla");
                trace(tag, tmp.data(), tmp.size());
            }
        }

        current_ctx_len_ += static_cast<int32_t>(T);
        active_tokens_.insert(active_tokens_.end(), tokens + pos, tokens + pos + T);
        mla_resident_tokens_ = active_tokens_;

        const bf16_t* last_st_ptr = stream_batch.data() + (T - 1) * (S * H);
        if (has_mtp_) {
            std::vector<bf16_t> h_batch(T * H);
            pool_.parallel_for(T, t_grain, [&](size_t tb, size_t te) {
                for (size_t t = tb; t < te; ++t) {
                    const bf16_t* st = stream_batch.data() + t * (S * H);
                    bf16_t mean_tok[1536];
                    for (size_t d = 0; d < H; ++d) {
                        const float m = 0.25f * (bf16_to_f32(st[d]) + bf16_to_f32(st[H + d]) +
                                                 bf16_to_f32(st[2 * H + d]) + bf16_to_f32(st[3 * H + d]));
                        mean_tok[d] = f32_to_bf16_rne(m);
                    }
                    rms_norm_bf16_to_bf16(mean_tok, final_norm_.data, h_batch.data() + t * H, H, cfg_.rms_norm_eps);
                }
            });
            if (ctx_start >= 1) {
                mtp_populate_kv_range(embed_batch.data(), last_hidden_buf_.data(), ctx_start - 1, 1);
            }
            if (T >= 2) {
                mtp_populate_kv_range(embed_batch.data() + H, h_batch.data(), ctx_start, T - 1);
            }
            std::memcpy(last_hidden_buf_.data(), h_batch.data() + (T - 1) * H, H * sizeof(bf16_t));
        }

        if (!is_last_chunk && use_cache && prefix_cache_.stride_tokens() > 0 &&
            active_tokens_.size() >= prefix_cache_.min_tokens() &&
            (active_tokens_.size() % prefix_cache_.stride_tokens()) == 0) {
            prefix_cache_.insert(
                active_tokens_.data(),
                active_tokens_.size(),
                conv_states_,
                rda_states_,
                mla_latent_cache_,
                kv_lora + qk_pe,
                last_st_ptr,
                S * H,
                nullptr,
                0);
        }

        if (is_last_chunk) {
            std::memcpy(stream_buf_.data(), last_st_ptr, S * H * sizeof(bf16_t));
            const auto t_lm0 = prof ? clock::now() : clock::time_point{};
            final_logits = compute_final_logits(stream_buf_.data(), trace);
            if (prof) profile_.lm_head_ms += ms_since(t_lm0, clock::now());
            last_step_has_logits_ = true;
            if (use_cache && active_tokens_.size() >= prefix_cache_.min_tokens()) {
                prefix_cache_.insert(
                    active_tokens_.data(),
                    active_tokens_.size(),
                    conv_states_,
                    rda_states_,
                    mla_latent_cache_,
                    kv_lora + qk_pe,
                    stream_buf_.data(),
                    S * H,
                    final_logits,
                    cfg_.vocab_size);
            }
        }
    }
    if (prof) {
        profile_.last_tokens += count;
        profile_.total_ms += ms_since(t_total0, clock::now());
    }
    return final_logits;
}

const bf16_t* RaonModel::forward(int32_t token, const LayerTraceCallback& trace) {
    auto caller_guard = pool_.scoped_caller_policy();
    using clock = std::chrono::steady_clock;

    if (trace) {
        spec_.valid = false;
        return step_token(token, true, trace);
    }

    if (spec_.valid) {
        if (token == spec_.draft_token) {
            const auto t0 = profiling_ ? clock::now() : clock::time_point{};
            conv_states_.swap(conv_states_shadow_);
            rda_states_.swap(rda_states_shadow_);
            stream_buf_.swap(spec_.shadow_stream);
            logits_buf_.swap(spec_.shadow_logits);
            ++current_ctx_len_;
            active_tokens_.push_back(token);
            mla_resident_tokens_ = active_tokens_;
            last_step_has_logits_ = true;

            if (has_mtp_ && current_ctx_len_ >= 2) {
                const auto t_mtp0 = profiling_ ? clock::now() : clock::time_point{};
                decode_q8_row_to_bf16(embed_tokens_, token, embed_buf_.data());
                mtp_populate_kv_range(
                    embed_buf_.data(),
                    spec_.prev_hidden.data(),
                    static_cast<size_t>(current_ctx_len_) - 2,
                    1);
                std::memcpy(last_hidden_buf_.data(), spec_.shadow_hidden.data(), cfg_.hidden_size * sizeof(bf16_t));
                if (profiling_) {
                    profile_.mtp_ms += std::chrono::duration<double, std::milli>(clock::now() - t_mtp0).count();
                }
            }
            if (spec_.used_pl) {
                ++spec_stats_.pl_hits;
            }
            spec_.valid = false;
            ++spec_stats_.hits;
            if (profiling_) {
                profile_.last_tokens += 1;
                profile_.total_ms += std::chrono::duration<double, std::milli>(clock::now() - t0).count();
            }
            return logits_buf_.data();
        }

        // Miss: drop speculative shadow; overwrite uncommitted MLA KV slot on next step
        spec_.valid = false;
        ++spec_stats_.misses;
        const size_t committed = static_cast<size_t>(current_ctx_len_);
        for (size_t i = 0; i < 6 && i < mla_kv_dirty_from_.size(); ++i) {
            mla_kv_dirty_from_[i] = std::min(mla_kv_dirty_from_[i], committed);
        }
    }

    const bool can_speculate =
        has_mtp_ && mtp_enabled_ && !lm_head_is_q8_ &&
        current_ctx_len_ >= 1 &&
        (static_cast<uint64_t>(current_ctx_len_) + 2 <= max_ctx_len_);

    if (can_speculate) {
        const auto t_mtp0 = profiling_ ? clock::now() : clock::time_point{};
        int32_t draft = 0;
        const bool hit_pl = try_prompt_lookup_draft(token, draft);
        if (hit_pl) {
            decode_q8_row_to_bf16(embed_tokens_, token, mtp_embed_buf_.data());
            mtp_populate_kv_range(
                mtp_embed_buf_.data(),
                last_hidden_buf_.data(),
                static_cast<size_t>(current_ctx_len_) - 1,
                1);
            ++spec_stats_.pl_drafts;
        } else {
            draft = mtp_predict_next_token(
                token,
                last_hidden_buf_.data(),
                static_cast<size_t>(current_ctx_len_) - 1);
        }
        if (profiling_) {
            const double mtp_dt = std::chrono::duration<double, std::milli>(clock::now() - t_mtp0).count();
            profile_.mtp_ms += mtp_dt;
            profile_.total_ms += mtp_dt;
        }
        ++spec_stats_.cycles;
        return step_2_tokens(token, draft, hit_pl);
    }

    return step_token(token, true, nullptr);
}

}  // namespace raon
