#include "raon_model.hpp"
#include "raon_q4nx.hpp"
#include "xrt_linear_executor.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

size_t argmax_bf16(const raon::bf16_t* logits, size_t n) {
    size_t best_idx = 0;
    float best_val = raon::bf16_to_f32(logits[0]);
    for (size_t i = 1; i < n; ++i) {
        const float v = raon::bf16_to_f32(logits[i]);
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    return best_idx;
}

double cosine_bf16(const raon::bf16_t* a, const raon::bf16_t* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double x = raon::bf16_to_f32(a[i]);
        const double y = raon::bf16_to_f32(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void write_f32_bin(const std::filesystem::path& path, const float* data, size_t count) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

#ifdef RAON_HAS_XRT
bool run_npu_gemm_unit_tests(
    const std::filesystem::path& model_dir,
    const std::string& mm_xclbin_path) {
    raon::Q4NXReader q4nx;
    q4nx.open((model_dir / "model.q4nx").string());

    raon::FixedThreadPool pool(4);
    raon::CpuAvx512LinearExecutor cpu_exec(pool);

    raon::XrtExecutorConfig cfg;
    cfg.mm_xclbin_path = mm_xclbin_path;
    cfg.npu_min_tokens = 1;
    raon::XrtNpuLinearExecutor npu_exec(pool, cfg);
    if (!npu_exec.is_npu_active()) {
        std::cout << "[SKIP] NPU GEMM unit tests (XRT disabled via env)\n";
        return true;
    }

    struct Case {
        std::string name;
        raon::Q4KView view;
    };
    const std::vector<Case> cases = {
        {"ple_emb_proj (6144x1536)", q4nx.get_q4k("model.per_layer_inputs.embedding_projection")},
        {"layer0.rda.qkvgf_a (8320x1536)", q4nx.get_q4k("model.layers.0.self_attn.qkvgf_a_proj.weight")},
        {"layer3.mla.q_b (6144x512)", q4nx.get_q4k("model.layers.3.self_attn.q_b_proj.weight")},
        {"layer0.mlp.gate_up (12288x1536)", q4nx.get_q4k("model.layers.0.mlp.gate_up_proj.weight")},
    };

    for (const auto& c : cases) {
        npu_exec.prepare_q4k_weight(c.view);
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (size_t m_tokens : {size_t{28}, size_t{128}, size_t{512}}) {
        for (const auto& c : cases) {
            std::vector<raon::bf16_t> x(m_tokens * c.view.cols);
            for (auto& v : x) v = raon::f32_to_bf16_rne(nd(rng));

            std::vector<raon::bf16_t> y_cpu(m_tokens * c.view.rows);
            std::vector<raon::bf16_t> y_npu(m_tokens * c.view.rows);

            const auto tc0 = std::chrono::steady_clock::now();
            cpu_exec.linear_q4k(x.data(), c.view, y_cpu.data(), m_tokens);
            const auto tc1 = std::chrono::steady_clock::now();

            // Warmup once, then measure
            npu_exec.linear_q4k(x.data(), c.view, y_npu.data(), m_tokens);
            const auto tn0 = std::chrono::steady_clock::now();
            npu_exec.linear_q4k(x.data(), c.view, y_npu.data(), m_tokens);
            const auto tn1 = std::chrono::steady_clock::now();

            const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
            const double cos = cosine_bf16(y_cpu.data(), y_npu.data(), y_cpu.size());
            std::cout << "  [NPU GEMM M=" << m_tokens << "] " << c.name
                      << " cos=" << cos << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
            if (cos < 0.995) {
                std::cerr << "FAIL: NPU GEMM parity cosine < 0.995 on " << c.name << "\n";
                return false;
            }
        }
    }
    if (npu_exec.supports_fused_swiglu()) {
        const auto& mlp_w = cases.back().view;
        npu_exec.prepare_q4k_swiglu_weight(mlp_w);
        const size_t half_rows = mlp_w.rows / 2;
        for (size_t m_tokens : {size_t{28}, size_t{128}, size_t{512}}) {
            std::vector<raon::bf16_t> x(m_tokens * mlp_w.cols);
            for (auto& v : x) v = raon::f32_to_bf16_rne(nd(rng));
            std::vector<raon::bf16_t> y_cpu(m_tokens * half_rows);
            std::vector<raon::bf16_t> y_npu(m_tokens * half_rows);

            const auto tc0 = std::chrono::steady_clock::now();
            cpu_exec.linear_q4k_swiglu(x.data(), mlp_w, y_cpu.data(), m_tokens);
            const auto tc1 = std::chrono::steady_clock::now();

            npu_exec.linear_q4k_swiglu(x.data(), mlp_w, y_npu.data(), m_tokens);
            const auto tn0 = std::chrono::steady_clock::now();
            npu_exec.linear_q4k_swiglu(x.data(), mlp_w, y_npu.data(), m_tokens);
            const auto tn1 = std::chrono::steady_clock::now();

            const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
            const double cos = cosine_bf16(y_cpu.data(), y_npu.data(), y_cpu.size());
            std::cout << "  [NPU FUSED SwiGLU M=" << m_tokens << "] " << cases.back().name
                      << " cos=" << cos << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
            if (cos < 0.995) {
                std::cerr << "FAIL: NPU Fused SwiGLU parity cosine < 0.995 at M=" << m_tokens << "\n";
                return false;
            }
        }
    }
    std::cout << "[PASS] Direct NPU vs CPU Q4_K GEMM unit parity (dispatches="
              << npu_exec.npu_dispatch_count() << ")\n";
    return true;
}

bool run_lm_head_unit_test(
    const std::filesystem::path& model_dir,
    const std::string& mm_xclbin_path,
    const std::string& lm_head_xclbin_path) {
    raon::Q4NXReader q4nx;
    q4nx.open((model_dir / "model.q4nx").string());
    if (!q4nx.has("lm_head.weight")) {
        std::cout << "[SKIP] lm_head NPU test (lm_head.weight not found)\n";
        return true;
    }
    const raon::Q8NpuView w = q4nx.get_q8_npu("lm_head.weight");

    raon::FixedThreadPool pool(8);
    raon::CpuAvx512LinearExecutor cpu_exec(pool);

    raon::XrtExecutorConfig cfg;
    cfg.mm_xclbin_path = mm_xclbin_path;
    cfg.lm_head_xclbin_path = lm_head_xclbin_path;
    cfg.npu_min_tokens = 16;
    raon::XrtNpuLinearExecutor npu_exec(pool, cfg);
    if (!npu_exec.is_lm_head_npu_active()) {
        std::cerr << "FAIL: is_lm_head_npu_active() returned false\n";
        return false;
    }
    npu_exec.prepare_q8_npu_weight(w);

    std::mt19937 rng(20261205);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<raon::bf16_t> x(w.cols);
    std::vector<raon::bf16_t> y_cpu(w.rows);
    std::vector<raon::bf16_t> y_npu(w.rows);

    for (int trial = 0; trial < 4; ++trial) {
        double sq = 0.0;
        std::vector<float> xf(w.cols);
        for (size_t i = 0; i < w.cols; ++i) {
            xf[i] = dist(rng);
            sq += static_cast<double>(xf[i]) * xf[i];
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / w.cols) + 1e-6f);
        for (size_t i = 0; i < w.cols; ++i) {
            x[i] = raon::f32_to_bf16_rne(xf[i] * inv_rms);
        }

        const auto tc0 = std::chrono::steady_clock::now();
        cpu_exec.linear_q8_npu(x.data(), w, y_cpu.data(), 1);
        const auto tc1 = std::chrono::steady_clock::now();

        if (trial == 0) {
            // Warmup once so timing reflects steady-state dispatch.
            npu_exec.linear_q8_npu(x.data(), w, y_npu.data(), 1);
        }
        const auto tn0 = std::chrono::steady_clock::now();
        npu_exec.linear_q8_npu(x.data(), w, y_npu.data(), 1);
        const auto tn1 = std::chrono::steady_clock::now();

        const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
        const double cos = cosine_bf16(y_cpu.data(), y_npu.data(), w.rows);
        const size_t arg_cpu = argmax_bf16(y_cpu.data(), w.rows);
        const size_t arg_npu = argmax_bf16(y_npu.data(), w.rows);
        std::cout << "  [NPU LM_HEAD trial=" << trial << "] cos=" << cos
                  << " argmax=" << arg_npu << " (cpu=" << arg_cpu << ")"
                  << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
        if (cos < 0.999) {
            std::cerr << "FAIL: NPU lm_head parity cosine < 0.999 at trial=" << trial << "\n";
            return false;
        }
        if (arg_cpu != arg_npu) {
            std::cerr << "FAIL: NPU lm_head argmax mismatch at trial=" << trial
                      << " cpu=" << arg_cpu << " npu=" << arg_npu << "\n";
            return false;
        }
    }
    std::cout << "[PASS] Direct NPU vs CPU Q8_NPU lm_head unit parity\n";
    return true;
}

bool run_decode_gemv_unit_tests(
    const std::filesystem::path& model_dir,
    const std::string& mm_xclbin_path,
    const std::string& decode_gemv_xclbin_path) {
    raon::Q4NXReader q4nx;
    q4nx.open((model_dir / "model.q4nx").string());

    raon::FixedThreadPool pool(8);
    raon::CpuAvx512LinearExecutor cpu_exec(pool);

    raon::XrtExecutorConfig cfg;
    cfg.mm_xclbin_path = mm_xclbin_path;
    cfg.decode_gemv_xclbin_path = decode_gemv_xclbin_path;
    cfg.decode_gemv_min_bytes = 0;  // benchmark every decode shape in unit test
    cfg.mla_decode_min_kv = 1;
    cfg.npu_min_tokens = 16;
    raon::XrtNpuLinearExecutor npu_exec(pool, cfg);
    if (!npu_exec.is_decode_gemv_npu_active()) {
        std::cerr << "FAIL: is_decode_gemv_npu_active() returned false\n";
        return false;
    }

    struct Case {
        std::string name;
        raon::Q4KView view;
    };
    const std::vector<Case> cases = {
        {"ple_emb_proj", q4nx.get_q4k("model.per_layer_inputs.embedding_projection")},
        {"layer0.rda.qkvgf_a", q4nx.get_q4k("model.layers.0.self_attn.qkvgf_a_proj.weight")},
        {"layer0.rda.o_proj", q4nx.get_q4k("model.layers.0.self_attn.o_proj.weight")},
        {"layer3.mla.qkv_a_g", q4nx.get_q4k("model.layers.3.self_attn.qkv_a_g_proj.weight")},
        {"layer3.mla.q_b", q4nx.get_q4k("model.layers.3.self_attn.q_b_proj.weight")},
        {"layer3.mla.o_proj", q4nx.get_q4k("model.layers.3.self_attn.o_proj.weight")},
        {"layer0.mlp.down", q4nx.get_q4k("model.layers.0.mlp.down_proj.weight")},
    };

    for (const auto& c : cases) {
        npu_exec.prepare_q4k_weight(c.view);
    }

    std::mt19937 rng(20261205);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    constexpr int kWarmup = 2;
    constexpr int kIters = 8;

    for (const auto& c : cases) {
        std::vector<raon::bf16_t> x(c.view.cols);
        for (auto& v : x) v = raon::f32_to_bf16_rne(dist(rng));
        std::vector<raon::bf16_t> y_cpu(c.view.rows);
        std::vector<raon::bf16_t> y_npu(c.view.rows);

        for (int i = 0; i < kWarmup; ++i) cpu_exec.linear_q4k(x.data(), c.view, y_cpu.data(), 1);
        const auto tc0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) cpu_exec.linear_q4k(x.data(), c.view, y_cpu.data(), 1);
        const auto tc1 = std::chrono::steady_clock::now();

        for (int i = 0; i < kWarmup; ++i) npu_exec.linear_q4k(x.data(), c.view, y_npu.data(), 1);
        const auto tn0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) npu_exec.linear_q4k(x.data(), c.view, y_npu.data(), 1);
        const auto tn1 = std::chrono::steady_clock::now();

        const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count() / kIters;
        const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count() / kIters;
        const double mb = static_cast<double>(c.view.p_blocks * c.view.q_blocks * raon::kQ4kBlockBytes) / (1024.0 * 1024.0);
        const double cos = cosine_bf16(y_cpu.data(), y_npu.data(), y_cpu.size());
        std::cout << "  [NPU DECODE GEMV] " << c.name << " (" << c.view.rows << "x" << c.view.cols
                  << ", " << mb << " MB) cos=" << cos
                  << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
        if (cos < 0.999) {
            std::cerr << "FAIL: NPU DECODE GEMV cosine < 0.999 on " << c.name << "\n";
            return false;
        }
    }

    // Fused Chained MLP (mode=1 + mode=0 single dispatch)
    const auto mlp_gu = q4nx.get_q4k("model.layers.0.mlp.gate_up_proj.weight");
    const auto mlp_dn = q4nx.get_q4k("model.layers.0.mlp.down_proj.weight");
    npu_exec.prepare_q4k_decode_mlp(mlp_gu, mlp_dn);
    {
        std::vector<raon::bf16_t> x(mlp_gu.cols);
        for (auto& v : x) v = raon::f32_to_bf16_rne(dist(rng));
        std::vector<raon::bf16_t> y_cpu(mlp_dn.rows);
        std::vector<raon::bf16_t> y_npu(mlp_dn.rows);

        for (int i = 0; i < kWarmup; ++i) cpu_exec.linear_q4k_decode_mlp(x.data(), mlp_gu, mlp_dn, y_cpu.data());
        const auto tc0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) cpu_exec.linear_q4k_decode_mlp(x.data(), mlp_gu, mlp_dn, y_cpu.data());
        const auto tc1 = std::chrono::steady_clock::now();

        for (int i = 0; i < kWarmup; ++i) npu_exec.linear_q4k_decode_mlp(x.data(), mlp_gu, mlp_dn, y_npu.data());
        const auto tn0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) npu_exec.linear_q4k_decode_mlp(x.data(), mlp_gu, mlp_dn, y_npu.data());
        const auto tn1 = std::chrono::steady_clock::now();

        const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count() / kIters;
        const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count() / kIters;
        const double cos = cosine_bf16(y_cpu.data(), y_npu.data(), y_cpu.size());
        std::cout << "  [NPU FUSED DECODE MLP] layer0 (1536->6144->1536, 1 disp) cos=" << cos
                  << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
        if (cos < 0.995) {
            std::cerr << "FAIL: NPU FUSED DECODE MLP cosine < 0.995\n";
            return false;
        }
        std::vector<raon::bf16_t> x_alt(mlp_gu.cols);
        for (auto& v : x_alt) v = raon::f32_to_bf16_rne(dist(rng));
        std::vector<raon::bf16_t> y_alt_ref(mlp_dn.rows);
        npu_exec.linear_q4k_decode_mlp(x_alt.data(), mlp_gu, mlp_dn, y_alt_ref.data());
        std::vector<raon::bf16_t> y_det(mlp_dn.rows);
        for (int it = 0; it < 20; ++it) {
            const auto& xin = (it % 2 == 0) ? x : x_alt;
            const auto& yref = (it % 2 == 0) ? y_npu : y_alt_ref;
            npu_exec.linear_q4k_decode_mlp(xin.data(), mlp_gu, mlp_dn, y_det.data());
            if (std::memcmp(y_det.data(), yref.data(), y_det.size() * sizeof(raon::bf16_t)) != 0) {
                std::cerr << "FAIL: NPU FUSED DECODE MLP alternating-input non-deterministic at iter=" << it << "\n";
                return false;
            }
        }
    }

    // Unified M=2 Micro-Batch GEMV (mode=4) + Fused M=2 Decode MLP (mode=5 -> mode=4)
    if (npu_exec.supports_m2_decode_gemv()) {
        for (const auto& c : cases) {
            std::vector<raon::bf16_t> x2(2 * c.view.cols);
            for (auto& v : x2) v = raon::f32_to_bf16_rne(dist(rng));
            std::vector<raon::bf16_t> y_cpu2(2 * c.view.rows);
            std::vector<raon::bf16_t> y_npu2(2 * c.view.rows);

            for (int i = 0; i < kWarmup; ++i) cpu_exec.linear_q4k(x2.data(), c.view, y_cpu2.data(), 2);
            const auto tc0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) cpu_exec.linear_q4k(x2.data(), c.view, y_cpu2.data(), 2);
            const auto tc1 = std::chrono::steady_clock::now();

            for (int i = 0; i < kWarmup; ++i) npu_exec.linear_q4k(x2.data(), c.view, y_npu2.data(), 2);
            const auto tn0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) npu_exec.linear_q4k(x2.data(), c.view, y_npu2.data(), 2);
            const auto tn1 = std::chrono::steady_clock::now();

            const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count() / kIters;
            const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count() / kIters;
            const double cos0 = cosine_bf16(y_cpu2.data(), y_npu2.data(), c.view.rows);
            const double cos1 = cosine_bf16(
                y_cpu2.data() + c.view.rows, y_npu2.data() + c.view.rows, c.view.rows);
            std::cout << "  [NPU M=2 DECODE GEMV] " << c.name << " cos0=" << cos0 << " cos1=" << cos1
                      << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
            if (cos0 < 0.999 || cos1 < 0.999) {
                std::cerr << "FAIL: NPU M=2 DECODE GEMV cosine < 0.999 on " << c.name << "\n";
                return false;
            }
        }

        // Fused M=2 Decode MLP parity, determinism, and timing
        std::vector<raon::bf16_t> x2(2 * mlp_gu.cols);
        for (auto& v : x2) v = raon::f32_to_bf16_rne(dist(rng));
        std::vector<raon::bf16_t> y_cpu2(2 * mlp_dn.rows);
        std::vector<raon::bf16_t> y_npu2(2 * mlp_dn.rows);
        for (int i = 0; i < kWarmup; ++i) cpu_exec.linear_q4k_decode_mlp_m2(x2.data(), mlp_gu, mlp_dn, y_cpu2.data());
        for (int i = 0; i < kIters; ++i) cpu_exec.linear_q4k_decode_mlp_m2(x2.data(), mlp_gu, mlp_dn, y_cpu2.data());

        for (int i = 0; i < kWarmup; ++i) npu_exec.linear_q4k_decode_mlp_m2(x2.data(), mlp_gu, mlp_dn, y_npu2.data());
        const auto tn0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) npu_exec.linear_q4k_decode_mlp_m2(x2.data(), mlp_gu, mlp_dn, y_npu2.data());
        const auto tn1 = std::chrono::steady_clock::now();
        const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count() / kIters;
        const double cos0 = cosine_bf16(y_cpu2.data(), y_npu2.data(), mlp_dn.rows);
        const double cos1 = cosine_bf16(
            y_cpu2.data() + mlp_dn.rows, y_npu2.data() + mlp_dn.rows, mlp_dn.rows);
        std::cout << "  [NPU M=2 FUSED DECODE MLP] layer0 (1536->6144->1536, 1 disp) cos0=" << cos0
                  << " cos1=" << cos1 << " npu=" << npu_ms << " ms\n";
        if (cos0 < 0.995 || cos1 < 0.995) {
            std::cerr << "FAIL: NPU M=2 FUSED DECODE MLP cosine < 0.995\n";
            return false;
        }
        std::vector<raon::bf16_t> x2_alt(2 * mlp_gu.cols);
        for (auto& v : x2_alt) v = raon::f32_to_bf16_rne(dist(rng));
        std::vector<raon::bf16_t> y2_alt(2 * mlp_dn.rows);
        npu_exec.linear_q4k_decode_mlp_m2(x2_alt.data(), mlp_gu, mlp_dn, y2_alt.data());
        std::vector<raon::bf16_t> y2_det(2 * mlp_dn.rows);
        for (int it = 0; it < 20; ++it) {
            const auto& xin = (it % 2 == 0) ? x2 : x2_alt;
            const auto& yref = (it % 2 == 0) ? y_npu2 : y2_alt;
            npu_exec.linear_q4k_decode_mlp_m2(xin.data(), mlp_gu, mlp_dn, y2_det.data());
            if (std::memcmp(y2_det.data(), yref.data(), y2_det.size() * sizeof(raon::bf16_t)) != 0) {
                std::cerr << "FAIL: NPU M=2 FUSED DECODE MLP alternating-input non-deterministic at iter=" << it << "\n";
                return false;
            }
        }
    }

    // Unified lm_head (Q8_NPU mode=2 or Q4_K mode=0)
    if (q4nx.has("lm_head.weight")) {
        const std::string lm_quant = q4nx.metadata("lm_head_quant", "q8_0");
        const bool is_q8 = (lm_quant == "q8_0");
        raon::Q8NpuView w_q8{};
        raon::Q4KView w_q4k{};
        size_t rows = 0;
        size_t cols = 0;
        if (is_q8) {
            w_q8 = q4nx.get_q8_npu("lm_head.weight");
            npu_exec.prepare_q8_npu_weight(w_q8);
            rows = w_q8.rows;
            cols = w_q8.cols;
        } else {
            w_q4k = q4nx.get_q4k("lm_head.weight");
            npu_exec.prepare_q4k_weight(w_q4k);
            rows = w_q4k.rows;
            cols = w_q4k.cols;
        }
        std::vector<raon::bf16_t> x(cols);
        std::vector<raon::bf16_t> y_cpu(rows);
        std::vector<raon::bf16_t> y_npu(rows);

        for (int trial = 0; trial < 4; ++trial) {
            double sq = 0.0;
            std::vector<float> xf(cols);
            for (size_t i = 0; i < cols; ++i) {
                xf[i] = dist(rng);
                sq += static_cast<double>(xf[i]) * xf[i];
            }
            const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / cols) + 1e-6f);
            for (size_t i = 0; i < cols; ++i) {
                x[i] = raon::f32_to_bf16_rne(xf[i] * inv_rms);
            }

            const auto tc0 = std::chrono::steady_clock::now();
            if (is_q8) cpu_exec.linear_q8_npu(x.data(), w_q8, y_cpu.data(), 1);
            else cpu_exec.linear_q4k(x.data(), w_q4k, y_cpu.data(), 1);
            const auto tc1 = std::chrono::steady_clock::now();

            if (trial == 0) {
                if (is_q8) npu_exec.linear_q8_npu(x.data(), w_q8, y_npu.data(), 1);
                else npu_exec.linear_q4k(x.data(), w_q4k, y_npu.data(), 1);
            }
            const auto tn0 = std::chrono::steady_clock::now();
            if (is_q8) npu_exec.linear_q8_npu(x.data(), w_q8, y_npu.data(), 1);
            else npu_exec.linear_q4k(x.data(), w_q4k, y_npu.data(), 1);
            const auto tn1 = std::chrono::steady_clock::now();

            const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
            const double cos = cosine_bf16(y_cpu.data(), y_npu.data(), rows);
            const size_t arg_cpu = argmax_bf16(y_cpu.data(), rows);
            const size_t arg_npu = argmax_bf16(y_npu.data(), rows);
            std::cout << "  [NPU DECODE LM_HEAD (" << lm_quant << ") trial=" << trial << "] cos=" << cos
                      << " argmax=" << arg_npu << " (cpu=" << arg_cpu << ")"
                      << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
            if (cos < 0.999 || arg_cpu != arg_npu) {
                std::cerr << "FAIL: Unified NPU lm_head parity/argmax mismatch\n";
                return false;
            }
        }

        if (!is_q8 && npu_exec.supports_m2_decode_gemv()) {
            std::vector<raon::bf16_t> x2(2 * cols);
            std::vector<raon::bf16_t> y_cpu2(2 * rows);
            std::vector<raon::bf16_t> y_npu2(2 * rows);
            for (int tok = 0; tok < 2; ++tok) {
                double sq = 0.0;
                std::vector<float> xf(cols);
                for (size_t i = 0; i < cols; ++i) {
                    xf[i] = dist(rng);
                    sq += static_cast<double>(xf[i]) * xf[i];
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sq / cols) + 1e-6f);
                for (size_t i = 0; i < cols; ++i) {
                    x2[tok * cols + i] = raon::f32_to_bf16_rne(xf[i] * inv_rms);
                }
            }
            cpu_exec.linear_q4k(x2.data(), w_q4k, y_cpu2.data(), 2);
            npu_exec.linear_q4k(x2.data(), w_q4k, y_npu2.data(), 2);
            const auto tn0 = std::chrono::steady_clock::now();
            npu_exec.linear_q4k(x2.data(), w_q4k, y_npu2.data(), 2);
            const auto tn1 = std::chrono::steady_clock::now();
            const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
            const double cos0 = cosine_bf16(y_cpu2.data(), y_npu2.data(), rows);
            const double cos1 = cosine_bf16(y_cpu2.data() + rows, y_npu2.data() + rows, rows);
            const size_t ac0 = argmax_bf16(y_cpu2.data(), rows);
            const size_t an0 = argmax_bf16(y_npu2.data(), rows);
            const size_t ac1 = argmax_bf16(y_cpu2.data() + rows, rows);
            const size_t an1 = argmax_bf16(y_npu2.data() + rows, rows);
            std::cout << "  [NPU M=2 LM_HEAD (q4_k)] cos0=" << cos0 << " cos1=" << cos1
                      << " arg0=" << an0 << "(" << ac0 << ") arg1=" << an1 << "(" << ac1 << ")"
                      << " npu=" << npu_ms << " ms\n";
            if (cos0 < 0.999 || cos1 < 0.999 || ac0 != an0 || ac1 != an1) {
                std::cerr << "FAIL: NPU M=2 Q4_K lm_head parity/argmax mismatch\n";
                return false;
            }
        }
    }

    // Unified Absorbed MLA Decode (mode=3) parity + incremental sync across kv_len=512..65536
    if (npu_exec.is_mla_decode_npu_active()) {
        constexpr size_t kHeads = 32;
        constexpr size_t kLat = 576;
        constexpr size_t kLora = 512;
        const float sm_scale = 1.0f / std::sqrt(192.0f);
        constexpr size_t kMaxKv = 65536;

        std::mt19937 mla_rng(777);
        std::normal_distribution<float> mla_nd(0.0f, 0.35f);
        std::vector<raon::bf16_t> q_full(kHeads * kLat);
        std::vector<raon::bf16_t> kv_cache(kMaxKv * kLat);
        for (auto& v : q_full) v = raon::f32_to_bf16_rne(mla_nd(mla_rng));
        for (auto& v : kv_cache) v = raon::f32_to_bf16_rne(mla_nd(mla_rng));

        auto cpu_mla_decode_ref = [&](size_t kv_len, std::vector<float>& out) {
            out.assign(kHeads * kLora, 0.0f);
            pool.parallel_for(kHeads, 4, [&](size_t hb, size_t he) {
                std::vector<float> scores(kv_len);
                std::vector<float> qf(kLat);
                for (size_t h = hb; h < he; ++h) {
                    for (size_t r = 0; r < kLat; ++r) {
                        qf[r] = raon::bf16_to_f32(q_full[h * kLat + r]);
                    }
                    float mx = -INFINITY;
                    for (size_t s = 0; s < kv_len; ++s) {
                        const raon::bf16_t* kv = kv_cache.data() + s * kLat;
                        float dot = 0.0f;
                        for (size_t r = 0; r < kLat; ++r) dot += qf[r] * raon::bf16_to_f32(kv[r]);
                        const float sv = dot * sm_scale;
                        scores[s] = sv;
                        if (sv > mx) mx = sv;
                    }
                    double sum_e = 0.0;
                    for (size_t s = 0; s < kv_len; ++s) {
                        const float w = std::exp(scores[s] - mx);
                        scores[s] = w;
                        sum_e += static_cast<double>(w);
                    }
                    const float inv = 1.0f / static_cast<float>(sum_e);
                    float* dst = out.data() + h * kLora;
                    for (size_t s = 0; s < kv_len; ++s) {
                        const float p = scores[s] * inv;
                        const raon::bf16_t* kv = kv_cache.data() + s * kLat;
                        for (size_t r = 0; r < kLora; ++r) dst[r] += p * raon::bf16_to_f32(kv[r]);
                    }
                }
            });
        };

        auto cos_f32 = [](const float* a, const float* b, size_t n) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < n; ++i) {
                dot += static_cast<double>(a[i]) * b[i];
                na += static_cast<double>(a[i]) * a[i];
                nb += static_cast<double>(b[i]) * b[i];
            }
            return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        };

        size_t synced = 0;
        for (size_t kv_len : {size_t{512}, size_t{2048}, size_t{2049}, size_t{8237}, size_t{16384}, size_t{65536}}) {
            std::vector<float> cpu_ref;
            const auto tc0 = std::chrono::steady_clock::now();
            cpu_mla_decode_ref(kv_len, cpu_ref);
            const auto tc1 = std::chrono::steady_clock::now();

            npu_exec.sync_mla_decode_kv(0, kv_cache.data(), kLat, synced, kv_len);
            synced = kv_len;

            std::vector<float> npu_out(kHeads * kLora, 0.0f);
            // Warm up shape once, then time
            if (!npu_exec.mla_decode_attention(0, q_full.data(), kv_cache.data(), kv_len, sm_scale, npu_out.data())) {
                std::cerr << "FAIL: mla_decode_attention returned false for kv_len=" << kv_len << "\n";
                return false;
            }
            const auto tn0 = std::chrono::steady_clock::now();
            npu_exec.mla_decode_attention(0, q_full.data(), kv_cache.data(), kv_len, sm_scale, npu_out.data());
            const auto tn1 = std::chrono::steady_clock::now();

            const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
            const double cos = cos_f32(cpu_ref.data(), npu_out.data(), kHeads * kLora);
            std::cout << "  [NPU DECODE MLA kv_len=" << kv_len << "] cos=" << cos
                      << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
            if (!std::isfinite(cos) || cos < 0.999) {
                std::cerr << "FAIL: NPU MLA decode cosine < 0.999 at kv_len=" << kv_len << "\n";
                return false;
            }
        }

        // M=2 single-dispatch shared-KV MLA decode parity (kv_len, kv_len + 1)
        std::vector<raon::bf16_t> q_full_1(kHeads * kLat);
        for (auto& v : q_full_1) v = raon::f32_to_bf16_rne(mla_nd(mla_rng));
        auto cpu_mla_decode_ref_q = [&](const raon::bf16_t* qp, size_t kv_len, std::vector<float>& out) {
            out.assign(kHeads * kLora, 0.0f);
            pool.parallel_for(kHeads, 4, [&](size_t hb, size_t he) {
                std::vector<float> scores(kv_len);
                std::vector<float> qf(kLat);
                for (size_t h = hb; h < he; ++h) {
                    for (size_t r = 0; r < kLat; ++r) {
                        qf[r] = raon::bf16_to_f32(qp[h * kLat + r]);
                    }
                    float mx = -INFINITY;
                    for (size_t s = 0; s < kv_len; ++s) {
                        const raon::bf16_t* kv = kv_cache.data() + s * kLat;
                        float dot = 0.0f;
                        for (size_t r = 0; r < kLat; ++r) dot += qf[r] * raon::bf16_to_f32(kv[r]);
                        const float sv = dot * sm_scale;
                        scores[s] = sv;
                        if (sv > mx) mx = sv;
                    }
                    double sum_e = 0.0;
                    for (size_t s = 0; s < kv_len; ++s) {
                        const float w = std::exp(scores[s] - mx);
                        scores[s] = w;
                        sum_e += static_cast<double>(w);
                    }
                    const float inv = 1.0f / static_cast<float>(sum_e);
                    float* dst = out.data() + h * kLora;
                    for (size_t s = 0; s < kv_len; ++s) {
                        const float p = scores[s] * inv;
                        const raon::bf16_t* kv = kv_cache.data() + s * kLat;
                        for (size_t r = 0; r < kLora; ++r) dst[r] += p * raon::bf16_to_f32(kv[r]);
                    }
                }
            });
        };
        for (size_t kv0 : {size_t{512}, size_t{2048}, size_t{8237}, size_t{16384}, size_t{65535}}) {
            const size_t kv1 = kv0 + 1;
            std::vector<float> cpu0, cpu1;
            cpu_mla_decode_ref_q(q_full.data(), kv0, cpu0);
            cpu_mla_decode_ref_q(q_full_1.data(), kv1, cpu1);
            if (kv1 > synced) {
                npu_exec.sync_mla_decode_kv(0, kv_cache.data(), kLat, synced, kv1);
                synced = kv1;
            }
            std::vector<float> out0(kHeads * kLora, 0.0f), out1(kHeads * kLora, 0.0f);
            if (!npu_exec.mla_decode_attention_m2(
                    0, q_full.data(), q_full_1.data(), kv_cache.data(),
                    kv0, kv1, sm_scale, out0.data(), out1.data())) {
                std::cerr << "FAIL: mla_decode_attention_m2 returned false for kv0=" << kv0 << "\n";
                return false;
            }
            const auto tm0 = std::chrono::steady_clock::now();
            npu_exec.mla_decode_attention_m2(
                0, q_full.data(), q_full_1.data(), kv_cache.data(),
                kv0, kv1, sm_scale, out0.data(), out1.data());
            const auto tm1 = std::chrono::steady_clock::now();
            const double npu_m2_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
            const double cos0 = cos_f32(cpu0.data(), out0.data(), kHeads * kLora);
            const double cos1 = cos_f32(cpu1.data(), out1.data(), kHeads * kLora);
            std::cout << "  [NPU M=2 DECODE MLA kv=" << kv0 << "/" << kv1 << "] cos0=" << cos0
                      << " cos1=" << cos1 << " npu_m2=" << npu_m2_ms << " ms\n";
            if (!std::isfinite(cos0) || cos0 < 0.999 || !std::isfinite(cos1) || cos1 < 0.999) {
                std::cerr << "FAIL: NPU M=2 MLA decode cosine < 0.999 at kv=" << kv0 << "/" << kv1 << "\n";
                return false;
            }
        }
    }

    std::cout << "[PASS] Direct NPU vs CPU unified decode GEMV + MLP + MLA + lm_head unit parity\n";
    return true;
}

bool run_mla_prefill_unit_test(const std::string& mm_xclbin_path, const std::string& mla_xclbin_path) {
    raon::FixedThreadPool pool(4);
    raon::XrtExecutorConfig cfg;
    cfg.mm_xclbin_path = mm_xclbin_path;
    cfg.mla_prefill_xclbin_path = mla_xclbin_path;
    cfg.mla_prefill_min_kv = 1;
    raon::XrtNpuLinearExecutor npu_exec(pool, cfg);
    if (!npu_exec.is_mla_prefill_npu_active()) {
        std::cerr << "FAIL: MLA prefill NPU executor did not activate\n";
        return false;
    }

    constexpr size_t kHeads = 32;
    constexpr size_t kNope = 128;
    constexpr size_t kPe = 64;
    constexpr size_t kQHd = kNope + kPe;       // 192
    constexpr size_t kVDim = 128;
    constexpr size_t kLatentW = 512 + kPe;     // 576
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(kQHd));

    struct Case {
        size_t ctx_start;
        size_t t_tokens;
    };
    const Case cases[] = {
        {0, 128},
        {0, 200},
        {37, 150},
        {0, 512},
        {0, 1024},
    };

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    for (const auto& c : cases) {
        const size_t max_kv = c.ctx_start + c.t_tokens;
        std::vector<raon::bf16_t> q(c.t_tokens * kHeads * kQHd);
        std::vector<raon::bf16_t> kv_exp(max_kv * kHeads * (kNope + kVDim));
        std::vector<raon::bf16_t> k_pe(max_kv * kLatentW, 0);
        std::vector<raon::bf16_t> gate(c.t_tokens * kHeads * kVDim);
        for (auto& v : q) v = raon::f32_to_bf16_rne(nd(rng));
        for (auto& v : kv_exp) v = raon::f32_to_bf16_rne(nd(rng));
        for (size_t s = 0; s < max_kv; ++s) {
            for (size_t d = 0; d < kPe; ++d) {
                k_pe[s * kLatentW + 512u + d] = raon::f32_to_bf16_rne(nd(rng));
            }
        }
        for (auto& v : gate) v = raon::f32_to_bf16_rne(nd(rng));

        std::vector<raon::bf16_t> out_cpu(c.t_tokens * kHeads * kVDim, 0);
        std::vector<raon::bf16_t> out_npu(c.t_tokens * kHeads * kVDim, 0);

        const auto tc0 = std::chrono::steady_clock::now();
        pool.parallel_for(kHeads, 2, [&](size_t hb, size_t he) {
            std::vector<float> scores(max_kv);
            std::vector<float> acc(kVDim);
            for (size_t h = hb; h < he; ++h) {
                for (size_t t = 0; t < c.t_tokens; ++t) {
                    const size_t q_len = c.ctx_start + t + 1;
                    const raon::bf16_t* qp = q.data() + t * kHeads * kQHd + h * kQHd;
                    float max_s = -INFINITY;
                    for (size_t s = 0; s < q_len; ++s) {
                        const raon::bf16_t* kn = kv_exp.data() + s * kHeads * 256u + h * 256u;
                        const raon::bf16_t* kp = k_pe.data() + s * kLatentW + 512u;
                        float dot = 0.0f;
                        for (size_t d = 0; d < kNope; ++d) {
                            dot += raon::bf16_to_f32(qp[d]) * raon::bf16_to_f32(kn[d]);
                        }
                        for (size_t d = 0; d < kPe; ++d) {
                            dot += raon::bf16_to_f32(qp[kNope + d]) * raon::bf16_to_f32(kp[d]);
                        }
                        const float sv = dot * softmax_scale;
                        scores[s] = sv;
                        if (sv > max_s) max_s = sv;
                    }
                    double sum_exp = 0.0;
                    for (size_t s = 0; s < q_len; ++s) {
                        const float w = std::exp(scores[s] - max_s);
                        scores[s] = w;
                        sum_exp += static_cast<double>(w);
                    }
                    const float inv_sum = 1.0f / static_cast<float>(sum_exp);
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (size_t s = 0; s < q_len; ++s) {
                        const float p = raon::bf16_to_f32(raon::f32_to_bf16_rne(scores[s] * inv_sum));
                        const raon::bf16_t* vp = kv_exp.data() + s * kHeads * 256u + h * 256u + kNope;
                        for (size_t d = 0; d < kVDim; ++d) {
                            acc[d] += p * raon::bf16_to_f32(vp[d]);
                        }
                    }
                    const raon::bf16_t* gh = gate.data() + t * kHeads * kVDim + h * kVDim;
                    raon::bf16_t* dst = out_cpu.data() + t * kHeads * kVDim + h * kVDim;
                    for (size_t d = 0; d < kVDim; ++d) {
                        const raon::bf16_t cb = raon::f32_to_bf16_rne(acc[d]);
                        const raon::bf16_t gb = raon::f32_to_bf16_rne(raon::sigmoid_f32(raon::bf16_to_f32(gh[d])));
                        dst[d] = raon::f32_to_bf16_rne(raon::bf16_to_f32(cb) * raon::bf16_to_f32(gb));
                    }
                }
            }
        });
        const auto tc1 = std::chrono::steady_clock::now();

        // Warmup + measure NPU execution
        if (!npu_exec.mla_prefill_attention(
                q.data(), kv_exp.data(), k_pe.data(), kLatentW,
                c.ctx_start, c.t_tokens, softmax_scale, out_npu.data(),
                gate.data(), kHeads * kVDim, 0)) {
            std::cerr << "FAIL: mla_prefill_attention returned false\n";
            return false;
        }
        const double cos1 = cosine_bf16(out_cpu.data(), out_npu.data(), out_cpu.size());
        const auto tn0 = std::chrono::steady_clock::now();
        npu_exec.mla_prefill_attention(
            q.data(), kv_exp.data(), k_pe.data(), kLatentW,
            c.ctx_start, c.t_tokens, softmax_scale, out_npu.data(),
            gate.data(), kHeads * kVDim, 0);
        const auto tn1 = std::chrono::steady_clock::now();

        const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
        const double cos = cosine_bf16(out_cpu.data(), out_npu.data(), out_cpu.size());
        std::cout << "  [NPU MLA ctx=" << c.ctx_start << " T=" << c.t_tokens << "] cos=" << cos
                  << " cpu=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
        if (!std::isfinite(cos) || cos < 0.995) {
            std::cerr << "FAIL: NPU MLA prefill parity cos1=" << cos1 << " cos=" << cos << " (< 0.995 or NaN)\n"
                      << "  sample cpu[0..3]: " << raon::bf16_to_f32(out_cpu[0]) << ", "
                      << raon::bf16_to_f32(out_cpu[1]) << ", " << raon::bf16_to_f32(out_cpu[2]) << ", "
                      << raon::bf16_to_f32(out_cpu[3]) << "\n"
                      << "  sample npu[0..3]: " << raon::bf16_to_f32(out_npu[0]) << ", "
                      << raon::bf16_to_f32(out_npu[1]) << ", " << raon::bf16_to_f32(out_npu[2]) << ", "
                      << raon::bf16_to_f32(out_npu[3]) << "\n";
            return false;
        }
    }

    // Split-KV multi-window unit parity tests (up to exact 262,144 / 256K tokens!)
    struct SplitCase {
        size_t ctx_start;
        size_t t_tokens;
        size_t kv_win;
    };
    const SplitCase split_cases[] = {
        {0, 512, 256},
        {4096, 256, 4096},
        {65536, 128, 4096},
        {262016, 128, 4096},
    };
    for (const auto& sc : split_cases) {
        const size_t max_kv = sc.ctx_start + sc.t_tokens;
        const size_t prefix_wins = (sc.ctx_start > 0) ? (sc.ctx_start / sc.kv_win) : 0;
        const bool is_repeated_prefix = (prefix_wins > 0);
        const size_t tail_start = prefix_wins * sc.kv_win;
        const size_t tail_len = max_kv - tail_start;
        const size_t unique_kv = is_repeated_prefix ? (sc.kv_win + tail_len) : max_kv;

        std::vector<raon::bf16_t> q(sc.t_tokens * kHeads * kQHd);
        std::vector<raon::bf16_t> kv_exp(unique_kv * kHeads * (kNope + kVDim));
        std::vector<raon::bf16_t> k_pe(unique_kv * kLatentW, 0);
        for (auto& v : q) v = raon::f32_to_bf16_rne(nd(rng));
        for (auto& v : kv_exp) v = raon::f32_to_bf16_rne(nd(rng));
        for (size_t s = 0; s < unique_kv; ++s) {
            for (size_t d = 0; d < kPe; ++d) {
                k_pe[s * kLatentW + 512u + d] = raon::f32_to_bf16_rne(nd(rng));
            }
        }

        std::vector<raon::bf16_t> out_cpu(sc.t_tokens * kHeads * kVDim, 0);
        std::vector<raon::bf16_t> out_npu(sc.t_tokens * kHeads * kVDim, 0);

        const auto tc0 = std::chrono::steady_clock::now();
        pool.parallel_for(kHeads, 2, [&](size_t hb, size_t he) {
            const size_t pref_len = is_repeated_prefix ? sc.kv_win : 0;
            std::vector<float> scores(std::max(pref_len, tail_len));
            std::vector<double> acc_p(kVDim);
            std::vector<double> acc_t(kVDim);
            for (size_t h = hb; h < he; ++h) {
                for (size_t t = 0; t < sc.t_tokens; ++t) {
                    double m_p = -INFINITY;
                    double z_p = 0.0;
                    std::fill(acc_p.begin(), acc_p.end(), 0.0);
                    const raon::bf16_t* qp = q.data() + t * kHeads * kQHd + h * kQHd;
                    if (is_repeated_prefix && prefix_wins > 0) {
                        for (size_t s = 0; s < sc.kv_win; ++s) {
                            const raon::bf16_t* kn = kv_exp.data() + s * kHeads * 256u + h * 256u;
                            const raon::bf16_t* kp = k_pe.data() + s * kLatentW + 512u;
                            float dot = 0.0f;
                            for (size_t d = 0; d < kNope; ++d) dot += raon::bf16_to_f32(qp[d]) * raon::bf16_to_f32(kn[d]);
                            for (size_t d = 0; d < kPe; ++d) dot += raon::bf16_to_f32(qp[kNope + d]) * raon::bf16_to_f32(kp[d]);
                            const float sv = dot * softmax_scale;
                            scores[s] = sv;
                            if (sv > m_p) m_p = sv;
                        }
                        for (size_t s = 0; s < sc.kv_win; ++s) {
                            const double w = std::exp(static_cast<double>(scores[s]) - m_p);
                            z_p += w;
                            const raon::bf16_t* vp = kv_exp.data() + s * kHeads * 256u + h * 256u + kNope;
                            for (size_t d = 0; d < kVDim; ++d) acc_p[d] += w * raon::bf16_to_f32(vp[d]);
                        }
                        z_p *= static_cast<double>(prefix_wins);
                        for (size_t d = 0; d < kVDim; ++d) acc_p[d] *= static_cast<double>(prefix_wins);
                    }

                    const size_t tail_off = is_repeated_prefix ? sc.kv_win : 0;
                    const size_t tail_causal = (sc.ctx_start - tail_start) + t + 1;
                    double m_t = -INFINITY;
                    double z_t = 0.0;
                    std::fill(acc_t.begin(), acc_t.end(), 0.0);
                    for (size_t s = 0; s < tail_causal; ++s) {
                        const raon::bf16_t* kn = kv_exp.data() + (tail_off + s) * kHeads * 256u + h * 256u;
                        const raon::bf16_t* kp = k_pe.data() + (tail_off + s) * kLatentW + 512u;
                        float dot = 0.0f;
                        for (size_t d = 0; d < kNope; ++d) dot += raon::bf16_to_f32(qp[d]) * raon::bf16_to_f32(kn[d]);
                        for (size_t d = 0; d < kPe; ++d) dot += raon::bf16_to_f32(qp[kNope + d]) * raon::bf16_to_f32(kp[d]);
                        const float sv = dot * softmax_scale;
                        scores[s] = sv;
                        if (sv > m_t) m_t = sv;
                    }
                    for (size_t s = 0; s < tail_causal; ++s) {
                        const double w = std::exp(static_cast<double>(scores[s]) - m_t);
                        z_t += w;
                        const raon::bf16_t* vp = kv_exp.data() + (tail_off + s) * kHeads * 256u + h * 256u + kNope;
                        for (size_t d = 0; d < kVDim; ++d) acc_t[d] += w * raon::bf16_to_f32(vp[d]);
                    }

                    const double m_all = std::max(m_p, m_t);
                    const double ap = (z_p > 0.0) ? std::exp(m_p - m_all) : 0.0;
                    const double at = (z_t > 0.0) ? std::exp(m_t - m_all) : 0.0;
                    const double inv_z = 1.0 / (z_p * ap + z_t * at);
                    raon::bf16_t* dst = out_cpu.data() + t * kHeads * kVDim + h * kVDim;
                    for (size_t d = 0; d < kVDim; ++d) {
                        dst[d] = raon::f32_to_bf16_rne(static_cast<float>((acc_p[d] * ap + acc_t[d] * at) * inv_z));
                    }
                }
            }
        });
        const auto tc1 = std::chrono::steady_clock::now();

        std::vector<raon::MlaPrefillWindowDesc> descs;
        for (size_t win_start = 0; win_start < max_kv; win_start += sc.kv_win) {
            const size_t win_len = std::min(sc.kv_win, max_kv - win_start);
            const size_t src_off = is_repeated_prefix ? ((win_start < tail_start) ? 0u : sc.kv_win) : win_start;
            descs.push_back(raon::MlaPrefillWindowDesc{
                kv_exp.data() + src_off * kHeads * 256u,
                k_pe.data() + src_off * kLatentW,
                win_start,
                win_len,
            });
        }
        const size_t n_wins = descs.size();

        std::vector<float> y_acc(sc.t_tokens * kHeads * kVDim, 0.0f);
        std::vector<float> m_acc(sc.t_tokens * kHeads, -INFINITY);
        std::vector<float> l_acc(sc.t_tokens * kHeads, 0.0f);

        // Warmup up to 2 windows so both slot-0/slot-1 BO allocation and first-run xrt::run setup are excluded from timing
        if (!npu_exec.mla_prefill_windows_pipelined(
                q.data(),
                descs.data(),
                std::min<size_t>(n_wins, 2u),
                kLatentW,
                sc.ctx_start,
                sc.t_tokens,
                softmax_scale,
                /*reuse_packed_q_first=*/false,
                y_acc.data(),
                m_acc.data(),
                l_acc.data())) {
            std::cerr << "FAIL: mla_prefill_windows_pipelined warmup returned false\n";
            return false;
        }
        std::fill(y_acc.begin(), y_acc.end(), 0.0f);
        std::fill(m_acc.begin(), m_acc.end(), -INFINITY);
        std::fill(l_acc.begin(), l_acc.end(), 0.0f);

        const auto tn0 = std::chrono::steady_clock::now();
        if (!npu_exec.mla_prefill_windows_pipelined(
                q.data(),
                descs.data(),
                n_wins,
                kLatentW,
                sc.ctx_start,
                sc.t_tokens,
                softmax_scale,
                /*reuse_packed_q_first=*/false,
                y_acc.data(),
                m_acc.data(),
                l_acc.data())) {
            std::cerr << "FAIL: mla_prefill_windows_pipelined returned false\n";
            return false;
        }
        for (size_t t = 0; t < sc.t_tokens; ++t) {
            for (size_t h = 0; h < kHeads; ++h) {
                const float inv_l = 1.0f / l_acc[t * kHeads + h];
                const float* ys = y_acc.data() + t * kHeads * kVDim + h * kVDim;
                raon::bf16_t* dst = out_npu.data() + t * kHeads * kVDim + h * kVDim;
                for (size_t d = 0; d < kVDim; ++d) {
                    dst[d] = raon::f32_to_bf16_rne(ys[d] * inv_l);
                }
            }
        }
        const auto tn1 = std::chrono::steady_clock::now();

        const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
        const double npu_ms = std::chrono::duration<double, std::milli>(tn1 - tn0).count();
        const double cos = cosine_bf16(out_cpu.data(), out_npu.data(), out_cpu.size());
        std::cout << "  [NPU Split-KV ctx=" << sc.ctx_start << " T=" << sc.t_tokens
                  << " W=" << sc.kv_win << " wins=" << n_wins << " max_kv=" << max_kv << "] cos=" << cos
                  << " cpu_ref=" << cpu_ms << " ms npu=" << npu_ms << " ms\n";
        if (!std::isfinite(cos) || cos < 0.995) {
            std::cerr << "FAIL: NPU Split-KV MLA parity cos=" << cos << " (< 0.995 or NaN)\n"
                      << "  m_acc[0]=" << m_acc[0] << " l_acc[0]=" << l_acc[0] << "\n"
                      << "  sample cpu[0..3]: " << raon::bf16_to_f32(out_cpu[0]) << ", "
                      << raon::bf16_to_f32(out_cpu[1]) << ", " << raon::bf16_to_f32(out_cpu[2]) << ", "
                      << raon::bf16_to_f32(out_cpu[3]) << "\n"
                      << "  sample npu[0..3]: " << raon::bf16_to_f32(out_npu[0]) << ", "
                      << raon::bf16_to_f32(out_npu[1]) << ", " << raon::bf16_to_f32(out_npu[2]) << ", "
                      << raon::bf16_to_f32(out_npu[3]) << "\n";
            return false;
        }
    }

    std::cout << "[PASS] Direct NPU vs CPU MLA prefill unit parity\n";
    return true;
}

bool run_control_packet_switch_tests(
    const std::string& mm_xclbin_path,
    const std::string& decode_gemv_xclbin_path,
    const std::string& mla_prefill_xclbin_path) {
    raon::FixedThreadPool pool(8);
    raon::XrtExecutorConfig cfg;
    cfg.mm_xclbin_path = mm_xclbin_path;
    cfg.decode_gemv_xclbin_path = decode_gemv_xclbin_path;
    cfg.mla_prefill_xclbin_path = mla_prefill_xclbin_path;
    cfg.npu_min_tokens = 16;
    raon::XrtNpuLinearExecutor npu_exec(pool, cfg);
    if (!npu_exec.is_prefill_switch_active()) {
        std::cerr << "FAIL: is_prefill_switch_active() returned false\n";
        return false;
    }

    raon::XrtNpuLinearExecutor::SwitchBenchResult sw{};
    if (!npu_exec.benchmark_control_packet_switches(sw)) {
        std::cerr << "FAIL: benchmark_control_packet_switches() returned false\n";
        return false;
    }
    std::cout << "  [NPU SWITCH PREFILL mm<->mla] warm_pair=" << sw.prefill_warm_pair_us
              << " us (" << (sw.prefill_warm_pair_us * 0.5) << " us/sw), cold_mla="
              << sw.prefill_cold_mla_us << " us, checked_runs=" << sw.prefill_checked_runs << "\n";
    if (sw.prefill_checked_runs < 1000) {
        std::cerr << "FAIL: prefill_checked_runs < 1000\n";
        return false;
    }
    if (sw.decode_checked_runs > 0) {
        std::cout << "  [NPU SWITCH DECODE dec_q4k<->dec_mla] pm=" << sw.decode_pm_switch_us
                  << " us, warm=" << sw.decode_warm_switch_us
                  << " us, cold=" << sw.decode_cold_us
                  << " us, checked_runs=" << sw.decode_checked_runs << "\n";
        if (sw.decode_checked_runs < 1000) {
            std::cerr << "FAIL: decode_checked_runs < 1000\n";
            return false;
        }
    }
    std::cout << "[PASS] Control-packet switching (1,000+ checked alternating runlists)\n";
    return true;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    try {
    std::cout << std::unitbuf;
    if (argc < 4) {
        std::cerr << "Usage: raon_core_test <q4nx_model_dir> <oracle_summary_json> <out_dir>"
                     " [--npu <mm.xclbin_path>] [--lm-head <lm_head.xclbin_path>] [--decode-gemv <decode_gemv.xclbin_path>] [--mla-prefill <mla_prefill.xclbin_path>] [--dump-mtp <bin_path>] [--bench] [--test-long-ctx] [--test-prefix-cache]\n";
        return 1;
    }

    const std::filesystem::path model_dir = argv[1];
    const std::filesystem::path summary_path = argv[2];
    const std::filesystem::path out_dir = argv[3];
    std::string mm_xclbin_path;
    std::string lm_head_xclbin_path;
    std::string decode_gemv_xclbin_path;
    std::string mla_prefill_xclbin_path;
    std::string dump_mtp_path;
    bool run_bench = false;
    bool test_long_ctx = false;
    bool test_prefix_cache = false;
    bool skip_unit = false;

    for (int i = 4; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--npu" && i + 1 < argc) {
            mm_xclbin_path = argv[++i];
        } else if (arg == "--lm-head" && i + 1 < argc) {
            lm_head_xclbin_path = argv[++i];
        } else if (arg == "--decode-gemv" && i + 1 < argc) {
            decode_gemv_xclbin_path = argv[++i];
        } else if (arg == "--mla-prefill" && i + 1 < argc) {
            mla_prefill_xclbin_path = argv[++i];
        } else if (arg == "--dump-mtp" && i + 1 < argc) {
            dump_mtp_path = argv[++i];
        } else if (arg == "--bench") {
            run_bench = true;
        } else if (arg == "--test-long-ctx") {
            test_long_ctx = true;
        } else if (arg == "--test-prefix-cache") {
            test_prefix_cache = true;
        } else if (arg == "--skip-unit") {
            skip_unit = true;
        }
    }

    std::filesystem::create_directories(out_dir);

    std::ifstream sum_in(summary_path);
    if (!sum_in) {
        std::cerr << "Cannot open oracle summary: " << summary_path << "\n";
        return 1;
    }
    const nlohmann::json summary = nlohmann::json::parse(sum_in);
    const std::vector<int32_t> prompt_ids = summary.at("input_ids").get<std::vector<int32_t>>();
    const int32_t expected_top1 = summary.at("top_16_next_tokens").at(0).at("id").get<int32_t>();

#ifdef RAON_HAS_XRT
    if (!mm_xclbin_path.empty() && !skip_unit) {
        std::cout << "Running direct NPU vs CPU Q4_K GEMM tests...\n";
        if (!run_npu_gemm_unit_tests(model_dir, mm_xclbin_path)) {
            return 10;
        }
        if (!lm_head_xclbin_path.empty()) {
            std::cout << "Running direct NPU vs CPU Q8_NPU lm_head test...\n";
            if (!run_lm_head_unit_test(model_dir, mm_xclbin_path, lm_head_xclbin_path)) {
                return 11;
            }
        }
        if (!decode_gemv_xclbin_path.empty()) {
            std::cout << "Running direct NPU vs CPU unified decode GEMV + MLP + lm_head tests...\n";
            if (!run_decode_gemv_unit_tests(model_dir, mm_xclbin_path, decode_gemv_xclbin_path)) {
                return 12;
            }
        }
        if (!mla_prefill_xclbin_path.empty()) {
            std::cout << "Running direct NPU vs CPU MLA prefill attention tests...\n";
            if (!run_mla_prefill_unit_test(mm_xclbin_path, mla_prefill_xclbin_path)) {
                return 13;
            }
            const char* no_sw = std::getenv("RAON_NO_SWITCH");
            if (!(no_sw && std::string(no_sw) == "1")) {
                std::cout << "Running M11A control-packet switch & 1,000+ runlist stress tests...\n";
                if (!run_control_packet_switch_tests(
                        mm_xclbin_path, decode_gemv_xclbin_path, mla_prefill_xclbin_path)) {
                    return 14;
                }
            }
        }
    }
#endif

    raon::RaonModel model;
    const auto t_load0 = std::chrono::steady_clock::now();
    model.load(model_dir.string(), 8192);
#ifdef RAON_HAS_XRT
    if (!mm_xclbin_path.empty()) {
        raon::XrtExecutorConfig xcfg;
        xcfg.mm_xclbin_path = mm_xclbin_path;
        xcfg.lm_head_xclbin_path = lm_head_xclbin_path;
        xcfg.decode_gemv_xclbin_path = decode_gemv_xclbin_path;
        xcfg.mla_prefill_xclbin_path = mla_prefill_xclbin_path;
        xcfg.npu_min_tokens = 16;
        model.set_linear_executor(
            std::make_unique<raon::XrtNpuLinearExecutor>(model.thread_pool(), xcfg));
    }
#endif
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    const bool npu_active = model.linear_executor()->is_npu_active();
    const bool lm_head_npu_active = model.linear_executor()->is_lm_head_npu_active();
    const bool decode_gemv_npu_active = model.linear_executor()->is_decode_gemv_npu_active();
    const bool mla_prefill_npu_active = model.linear_executor()->is_mla_prefill_npu_active();
    const bool mla_decode_npu_active = model.linear_executor()->is_mla_decode_npu_active();
    const bool prefill_switch_active = model.linear_executor()->is_prefill_switch_active();
    const bool decode_split_switch_active = model.linear_executor()->is_decode_split_switch_active();
    const auto& topo = model.thread_pool().topology();
    std::cout << "Loaded model in " << load_ms << " ms (npu_active=" << (npu_active ? "true" : "false")
              << ", lm_head_npu_active=" << (lm_head_npu_active ? "true" : "false")
              << ", decode_gemv_npu_active=" << (decode_gemv_npu_active ? "true" : "false")
              << ", mla_prefill_npu_active=" << (mla_prefill_npu_active ? "true" : "false")
              << ", mla_decode_npu_active=" << (mla_decode_npu_active ? "true" : "false")
              << ", prefill_switch=" << (prefill_switch_active ? "true" : "false")
              << ", decode_split_switch=" << (decode_split_switch_active ? "true" : "false") << ")\n";
    std::cout << "Runtime policy: threads=" << model.thread_pool().num_threads()
              << ", game_mode=" << (model.thread_pool().game_mode() ? "true" : "false")
              << ", hybrid_cpu=" << (topo.is_hybrid ? "true" : "false")
              << ", ecore_mask=0x" << std::hex << topo.ecore_mask
              << ", affinity=0x" << model.thread_pool().affinity_mask() << std::dec
              << ", priority=" << model.thread_pool().priority_name()
              << ", decode_gemv_min_bytes=" << model.linear_executor()->decode_gemv_min_bytes()
              << ", mla_decode_min_kv=" << model.linear_executor()->mla_decode_min_kv()
              << ", mtp_shortlist=" << model.mtp_shortlist_rows()
              << ", pl_ngram=" << model.prompt_lookup_ngram()
              << ", prefix_cache_mb=" << (model.prefix_cache_budget_bytes() / (1024.0 * 1024.0))
              << "\n";

    // 1. Prefill full prompt & trace last-token layers
    std::unordered_map<std::string, std::vector<float>> traced;
    auto trace_cb = [&](const std::string& name, const float* data, size_t count) {
        traced[name].assign(data, data + count);
    };

    const uint64_t disp_before = model.linear_executor()->npu_dispatch_count();
    const auto t_pre0 = std::chrono::steady_clock::now();
    const raon::bf16_t* logits_pre = model.prefill(prompt_ids.data(), prompt_ids.size(), trace_cb);
    const auto t_pre1 = std::chrono::steady_clock::now();
    const double pre_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    const uint64_t disp_prefill = model.linear_executor()->npu_dispatch_count() - disp_before;

    const size_t V = model.config().vocab_size;
    std::vector<raon::bf16_t> logits_pre_copy(logits_pre, logits_pre + V);
    std::vector<float> logits_f32(V);
    bool all_finite = true;
    for (size_t i = 0; i < V; ++i) {
        logits_f32[i] = raon::bf16_to_f32(logits_pre_copy[i]);
        if (!std::isfinite(logits_f32[i])) all_finite = false;
    }
    if (!all_finite) {
        std::cerr << "FAIL: Non-finite logits detected\n";
        return 2;
    }

    const int32_t top1_pre = static_cast<int32_t>(argmax_bf16(logits_pre_copy.data(), V));
    std::cout << "Prefill (" << prompt_ids.size() << " tok) in " << pre_ms << " ms ("
              << (prompt_ids.size() * 1000.0 / pre_ms) << " tok/s, npu_dispatches=" << disp_prefill
              << ") -> top1=" << top1_pre << " (oracle=" << expected_top1 << ")\n";

    write_f32_bin(out_dir / "cpp_last_logits.bin", logits_f32.data(), V);
    for (const auto& [name, vec] : traced) {
        write_f32_bin(out_dir / ("cpp_" + name + ".bin"), vec.data(), vec.size());
    }

    if (top1_pre != expected_top1) {
        std::cerr << "FAIL: top1 mismatch: got " << top1_pre << " expected " << expected_top1 << "\n";
        return 3;
    }
    if (npu_active && prompt_ids.size() >= 16 && disp_prefill < 103) {
        std::cerr << "FAIL: expected >=103 NPU dispatches for prefill, got " << disp_prefill << "\n";
        return 3;
    }

    // 2. Checkpoint & restore exactness test + greedy 24-token generation
    const int32_t ckpt_len = model.checkpoint();
    if (ckpt_len != static_cast<int32_t>(prompt_ids.size())) {
        std::cerr << "FAIL: checkpoint len mismatch: " << ckpt_len << "\n";
        return 4;
    }

    std::vector<int32_t> gen_ids;
    gen_ids.push_back(top1_pre);
    int32_t cur = top1_pre;
    const auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 1; step < 24; ++step) {
        if (cur == 259202 || cur == 259200) break;
        const raon::bf16_t* lg = model.forward(cur);
        cur = static_cast<int32_t>(argmax_bf16(lg, V));
        gen_ids.push_back(cur);
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const double dec_toks = (gen_ids.size() > 1) ? ((gen_ids.size() - 1) * 1000.0 / dec_ms) : 0.0;
    std::cout << "Decode (" << (gen_ids.size() - 1) << " tok) in " << dec_ms << " ms (" << dec_toks << " tok/s)\n";

    model.restore();
    std::vector<raon::bf16_t> first_run_logits(V);
    std::unordered_map<std::string, std::vector<float>> first_trace;
    auto record_first = [&](const std::string& name, const float* data, size_t count) {
        first_trace[name].assign(data, data + count);
    };
    {
        const raon::bf16_t* lg = model.forward(top1_pre, record_first);
        std::memcpy(first_run_logits.data(), lg, V * sizeof(raon::bf16_t));
    }
    for (int det_it = 1; det_it <= 10; ++det_it) {
        model.restore();
        std::unordered_map<std::string, std::vector<float>> cur_trace;
        auto record_cur = [&](const std::string& name, const float* data, size_t count) {
            cur_trace[name].assign(data, data + count);
        };
        const raon::bf16_t* second_run_logits = model.forward(top1_pre, record_cur);
        if (std::memcmp(first_run_logits.data(), second_run_logits, V * sizeof(raon::bf16_t)) != 0) {
            for (const char* key : {"embed_tokens", "per_layer_inputs", "layer_0_rda", "layer_3_mla", "layer_11_mla", "layer_23_mla", "final_norm"}) {
                const auto it1 = first_trace.find(key);
                const auto it2 = cur_trace.find(key);
                if (it1 != first_trace.end() && it2 != cur_trace.end() &&
                    it1->second.size() == it2->second.size() &&
                    std::memcmp(it1->second.data(), it2->second.data(), it1->second.size() * sizeof(float)) != 0) {
                    size_t td = 0;
                    float tmax = 0.0f;
                    for (size_t i = 0; i < it1->second.size(); ++i) {
                        if (it1->second[i] != it2->second[i]) {
                            ++td;
                            tmax = std::max(tmax, std::abs(it1->second[i] - it2->second[i]));
                        }
                    }
                    std::cerr << "  [TRACE DIFF iter=" << det_it << "] stage=" << key
                              << " ndiff=" << td << "/" << it1->second.size() << " max_diff=" << tmax << "\n";
                    break;
                }
            }
            size_t ndiff = 0;
            float max_d = 0.0f;
            for (size_t i = 0; i < V; ++i) {
                if (first_run_logits[i] != second_run_logits[i]) {
                    ++ndiff;
                    const float d = std::abs(raon::bf16_to_f32(first_run_logits[i]) - raon::bf16_to_f32(second_run_logits[i]));
                    if (d > max_d) max_d = d;
                }
            }
            std::cerr << "FAIL: restore() did not produce bit-identical logits at iter=" << det_it
                      << " (ndiff=" << ndiff << "/" << V << ", max_diff=" << max_d
                      << ", argmax1=" << argmax_bf16(first_run_logits.data(), V)
                      << ", argmax2=" << argmax_bf16(second_run_logits, V) << ")\n";
            return 5;
        }
    }
    std::cout << "[PASS] checkpoint()/restore() bit-exactness verified (10 iterations)\n";

    // 3b. WY chunk-parallel RDA vs Serial RDA numerical parity on L=28 and L=512 (CPU exact check)
    if (!npu_active) {
        for (size_t check_len : {prompt_ids.size(), size_t{512}}) {
            std::vector<int32_t> ids(check_len);
            for (size_t i = 0; i < check_len; ++i) {
                ids[i] = prompt_ids[i % prompt_ids.size()];
            }
            std::unordered_map<std::string, std::vector<float>> trace_ser, trace_wy;
            auto cb_ser = [&](const std::string& name, const float* data, size_t count) {
                trace_ser[name].assign(data, data + count);
            };
            auto cb_wy = [&](const std::string& name, const float* data, size_t count) {
                trace_wy[name].assign(data, data + count);
            };

            model.clear_context();
            model.set_use_wy_rda(false);
            model.set_use_unabsorbed_mla(false);
            const raon::bf16_t* lg_ser = model.prefill(ids.data(), ids.size(), cb_ser);
            std::vector<raon::bf16_t> ser_copy(lg_ser, lg_ser + V);
            const int32_t top1_ser = static_cast<int32_t>(argmax_bf16(ser_copy.data(), V));

            model.clear_context();
            model.set_use_wy_rda(true);
            model.set_use_unabsorbed_mla(false);
            const raon::bf16_t* lg_wy = model.prefill(ids.data(), ids.size(), cb_wy);
            const int32_t top1_wy = static_cast<int32_t>(argmax_bf16(lg_wy, V));
            const double wy_cos = cosine_bf16(ser_copy.data(), lg_wy, V);
            float wy_max_diff = 0.0f;
            for (size_t i = 0; i < V; ++i) {
                wy_max_diff = std::max(
                    wy_max_diff,
                    std::fabs(raon::bf16_to_f32(ser_copy[i]) - raon::bf16_to_f32(lg_wy[i])));
            }
            double layer0_cos = 0.0;
            for (const char* tag : {"layer_0_rda", "layer_3_mla", "layer_11_mla", "layer_23_mla"}) {
                const auto& a = trace_ser[tag];
                const auto& b = trace_wy[tag];
                double dot = 0.0, na = 0.0, nb = 0.0, md = 0.0;
                for (size_t i = 0; i < a.size(); ++i) {
                    dot += static_cast<double>(a[i]) * b[i];
                    na += static_cast<double>(a[i]) * a[i];
                    nb += static_cast<double>(b[i]) * b[i];
                    md = std::max(md, std::fabs(static_cast<double>(a[i]) - b[i]));
                }
                const double c = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
                if (std::string(tag) == "layer_0_rda") layer0_cos = c;
                std::cout << "  [" << tag << " L=" << check_len << "] cos=" << c << " max_diff=" << md << "\n";
            }
            std::cout << "[PASS] WY vs Serial RDA parity (L=" << check_len << "): top1="
                      << top1_wy << " (serial=" << top1_ser << ") cos=" << wy_cos
                      << " max_abs_diff=" << wy_max_diff << "\n";
            if (layer0_cos < 0.99998 || top1_wy != top1_ser || wy_cos < 0.999) {
                std::cerr << "FAIL: WY vs Serial RDA parity check failed at L=" << check_len << "\n";
                return 6;
            }
        }

        // 3c. Unabsorbed vs Absorbed MLA parity check on L=128 and L=512 (CPU check)
        for (size_t check_len : {size_t{128}, size_t{512}}) {
            std::vector<int32_t> ids(check_len);
            for (size_t i = 0; i < check_len; ++i) {
                ids[i] = prompt_ids[i % prompt_ids.size()];
            }
            model.clear_context();
            model.set_use_wy_rda(true);
            model.set_use_unabsorbed_mla(false);
            const raon::bf16_t* lg_abs = model.prefill(ids.data(), ids.size());
            std::vector<raon::bf16_t> abs_copy(lg_abs, lg_abs + V);
            const int32_t top1_abs = static_cast<int32_t>(argmax_bf16(abs_copy.data(), V));

            model.clear_context();
            model.set_use_unabsorbed_mla(true);
            const raon::bf16_t* lg_unabs = model.prefill(ids.data(), ids.size());
            const int32_t top1_unabs = static_cast<int32_t>(argmax_bf16(lg_unabs, V));
            const double mla_cos = cosine_bf16(abs_copy.data(), lg_unabs, V);
            std::cout << "[PASS] Unabsorbed vs Absorbed MLA parity (L=" << check_len << "): top1="
                      << top1_unabs << " (absorbed=" << top1_abs << ") cos=" << mla_cos << "\n";
            if (top1_unabs != top1_abs || mla_cos < 0.995) {
                std::cerr << "FAIL: Unabsorbed vs Absorbed MLA parity failed at L=" << check_len << "\n";
                return 6;
            }
        }
        model.set_use_unabsorbed_mla(true);
    } else if (mla_prefill_npu_active) {
        // 3d. Full-model L=512 NPU Unabsorbed MLA vs Absorbed CPU MLA parity
        const size_t check_len = 512;
        std::vector<int32_t> ids(check_len);
        for (size_t i = 0; i < check_len; ++i) {
            ids[i] = prompt_ids[i % prompt_ids.size()];
        }
        model.clear_context();
        model.set_use_wy_rda(true);
        model.set_use_unabsorbed_mla(false);
        const raon::bf16_t* lg_abs = model.prefill(ids.data(), ids.size());
        std::vector<raon::bf16_t> abs_copy(lg_abs, lg_abs + V);
        const int32_t top1_abs = static_cast<int32_t>(argmax_bf16(abs_copy.data(), V));

        model.clear_context();
        model.set_use_unabsorbed_mla(true);
        const raon::bf16_t* lg_unabs = model.prefill(ids.data(), ids.size());
        const int32_t top1_unabs = static_cast<int32_t>(argmax_bf16(lg_unabs, V));
        const double mla_cos = cosine_bf16(abs_copy.data(), lg_unabs, V);
        std::cout << "[PASS] Full-model L=512 NPU MLA vs Absorbed CPU MLA: top1="
                  << top1_unabs << " (absorbed=" << top1_abs << ") cos=" << mla_cos << "\n";
        if (top1_unabs != top1_abs || mla_cos < 0.995) {
            std::cerr << "FAIL: Full-model L=512 NPU MLA vs Absorbed parity failed\n";
            return 6;
        }
    }

    // 3. Prefill N vs Prefill (N-1) + Forward 1 consistency check
    model.clear_prefix_cache();
    model.clear_context();
    model.prefill(prompt_ids.data(), prompt_ids.size() - 1);
    const raon::bf16_t* logits_split = model.forward(prompt_ids.back());
    float max_diff = 0.0f;
    for (size_t i = 0; i < V; ++i) {
        const float d = std::fabs(raon::bf16_to_f32(logits_split[i]) - raon::bf16_to_f32(logits_pre_copy[i]));
        if (d > max_diff) max_diff = d;
    }
    const int32_t top1_split = static_cast<int32_t>(argmax_bf16(logits_split, V));
    const double split_cos = cosine_bf16(logits_split, logits_pre_copy.data(), V);
    std::cout << "[PASS] prefill(N) vs prefill(N-1)+forward(1) top1=" << top1_split
              << " cos=" << split_cos << " max_abs_diff=" << max_diff << "\n";
    const double min_split_cos = npu_active ? 0.98 : 0.999;
    if (top1_split != expected_top1 || split_cos < min_split_cos) {
        std::cerr << "FAIL: split prefill/forward parity mismatch\n";
        return 6;
    }

    // 3e. M7B/M7C MTP standalone test, greedy 64-token equivalence A/B, and speculative checkpoint/restore
    if (model.has_mtp()) {
        std::cout << "Running M7B/M7C MTP parity dump, 64-token A/B equivalence, and checkpoint/restore tests...\n";
        model.clear_prefix_cache();
        model.clear_context();
        const raon::bf16_t* lg_mtp_pre = model.prefill(prompt_ids.data(), prompt_ids.size());
        const int32_t t0_id = static_cast<int32_t>(argmax_bf16(lg_mtp_pre, V));
        std::vector<raon::bf16_t> mtp_lg_bf16(V);
        const int32_t mtp_draft0 = model.mtp_step_for_test(t0_id, model.last_hidden_normed(), mtp_lg_bf16.data());
        for (size_t i = 0; i < V; ++i) {
            if (!std::isfinite(raon::bf16_to_f32(mtp_lg_bf16[i]))) {
                std::cerr << "FAIL: non-finite MTP logit at idx=" << i << "\n";
                return 23;
            }
        }
        std::cout << "  [M7B MTP single-step] input_tok=" << t0_id << " -> draft_top1=" << mtp_draft0 << "\n";
        if (model.mtp_shortlist_rows() > 0) {
            const int32_t mtp_draft_sl = model.mtp_step_for_test(t0_id, model.last_hidden_normed(), nullptr);
            std::vector<uint8_t> allowed(V, 0);
            for (size_t i = 0; i < V; ++i) {
                if (model.is_in_mtp_shortlist(static_cast<int32_t>(i))) {
                    allowed[i] = 1;
                }
            }
            for (const int32_t tid : prompt_ids) {
                if (tid >= 0 && static_cast<size_t>(tid) < V) {
                    allowed[static_cast<size_t>(tid)] = 1;
                }
            }
            if (t0_id >= 0 && static_cast<size_t>(t0_id) < V) {
                allowed[static_cast<size_t>(t0_id)] = 1;
            }
            int32_t expected_sl = 0;
            float expected_score = -1e30f;
            for (size_t i = 0; i < V; ++i) {
                if (!allowed[i]) continue;
                const float s = raon::bf16_to_f32(mtp_lg_bf16[i]);
                if (s > expected_score) {
                    expected_score = s;
                    expected_sl = static_cast<int32_t>(i);
                }
            }
            const float sl_score = raon::bf16_to_f32(mtp_lg_bf16[static_cast<size_t>(mtp_draft_sl)]);
            if (mtp_draft_sl != expected_sl && std::fabs(sl_score - expected_score) > 0.25f) {
                std::cerr << "FAIL: M9A MTP shortlist+overlay mismatch got=" << mtp_draft_sl
                          << " (" << sl_score << ") expected=" << expected_sl
                          << " (" << expected_score << ")\n";
                return 23;
            }
            std::cout << "  [PASS] M9A MTP shortlist + context overlay parity (rows="
                      << model.mtp_shortlist_rows() << ", draft=" << mtp_draft_sl
                      << ", expected=" << expected_sl << ", score=" << sl_score << ")\n";
        }
        if (!dump_mtp_path.empty()) {
            std::vector<float> mtp_lg_f32(V);
            for (size_t i = 0; i < V; ++i) mtp_lg_f32[i] = raon::bf16_to_f32(mtp_lg_bf16[i]);
            write_f32_bin(dump_mtp_path, mtp_lg_f32.data(), V);
            std::cout << "  [M7B] dumped FP32 MTP logits to " << dump_mtp_path << "\n";
        }

        const size_t n_dec = 64;
        auto run_greedy_64 = [&](bool enable_mtp, std::vector<int32_t>& out_ids,
                                 std::vector<std::vector<raon::bf16_t>>* out_logits, double& out_ms,
                                 raon::RaonModel::SpeculationStats& out_stats) {
            out_ids.clear();
            if (out_logits) out_logits->clear();
            model.set_mtp_enabled(enable_mtp);
            model.reset_speculation_stats();
            model.clear_prefix_cache();
            model.clear_context();
            const raon::bf16_t* lg0 = model.prefill(prompt_ids.data(), prompt_ids.size());
            int32_t tok = static_cast<int32_t>(argmax_bf16(lg0, V));
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t s = 0; s < n_dec; ++s) {
                const raon::bf16_t* lg = model.forward(tok);
                if (out_logits) {
                    out_logits->emplace_back(lg, lg + V);
                }
                tok = static_cast<int32_t>(argmax_bf16(lg, V));
                out_ids.push_back(tok);
            }
            const auto t1 = std::chrono::steady_clock::now();
            out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            out_stats = model.speculation_stats();
        };

        std::vector<int32_t> ids_off, ids_on;
        std::vector<std::vector<raon::bf16_t>> lg_off, lg_on;
        double ms_off = 0.0, ms_on = 0.0;
        raon::RaonModel::SpeculationStats st_off{}, st_on{};
        run_greedy_64(false, ids_off, &lg_off, ms_off, st_off);
        run_greedy_64(true, ids_on, &lg_on, ms_on, st_on);

        size_t matched = 0;
        int first_mismatch = -1;
        for (size_t s = 0; s < n_dec; ++s) {
            if (ids_off[s] == ids_on[s]) {
                ++matched;
            } else if (first_mismatch < 0) {
                first_mismatch = static_cast<int>(s);
            }
        }
        const double acc_rate = (st_on.cycles > 0) ? (100.0 * st_on.hits / static_cast<double>(st_on.cycles)) : 0.0;
        const double tps_off = n_dec * 1000.0 / ms_off;
        const double tps_on = n_dec * 1000.0 / ms_on;
        std::cout << "  [M7C 64-tok A/B] MTP=OFF: " << ms_off << " ms (" << tps_off << " tok/s)"
                  << " | MTP=ON: " << ms_on << " ms (" << tps_on << " tok/s, speedup="
                  << (tps_on / tps_off) << "x)\n"
                  << "  [M7C Stats] match=" << matched << "/" << n_dec
                  << ", cycles=" << st_on.cycles << ", hits=" << st_on.hits
                  << ", misses=" << st_on.misses << ", accept_rate=" << acc_rate << "%\n";
        double min_prefix_cos = 1.0;
        const size_t print_limit = static_cast<size_t>(first_mismatch >= 0 ? first_mismatch + 2 : 12);
        const size_t n_cmp = std::min(lg_off.size(), lg_on.size());
        for (size_t s = 0; s < n_cmp; ++s) {
            const double c = cosine_bf16(lg_off[s].data(), lg_on[s].data(), V);
            if (first_mismatch < 0 || s <= static_cast<size_t>(first_mismatch)) {
                min_prefix_cos = std::min(min_prefix_cos, c);
            }
            const bool show_step =
                (s <= print_limit && s < 16) ||
                (first_mismatch >= 0 && s >= static_cast<size_t>(first_mismatch) &&
                 s <= static_cast<size_t>(first_mismatch) + 1);
            if (show_step) {
                std::cout << "    step " << s << ": cos=" << c
                          << " off=" << ids_off[s] << " on=" << ids_on[s]
                          << " off_logit[off]=" << raon::bf16_to_f32(lg_off[s][ids_off[s]])
                          << " off_logit[on]=" << raon::bf16_to_f32(lg_off[s][ids_on[s]])
                          << " on_logit[off]=" << raon::bf16_to_f32(lg_on[s][ids_off[s]])
                          << " on_logit[on]=" << raon::bf16_to_f32(lg_on[s][ids_on[s]]) << "\n";
            }
        }
        if (first_mismatch >= 0) {
            const size_t fm = static_cast<size_t>(first_mismatch);
            const float tie_gap = std::fabs(
                raon::bf16_to_f32(lg_off[fm][ids_off[fm]]) -
                raon::bf16_to_f32(lg_off[fm][ids_on[fm]]));
            if (min_prefix_cos < 0.995 || tie_gap > 0.5f) {
                std::cerr << "FAIL: M7C greedy 64-tok numerical divergence at step=" << first_mismatch
                          << " min_cos=" << min_prefix_cos << " tie_gap=" << tie_gap << "\n";
                return 24;
            }
            std::cout << "  [M7C NOTE] Token tie-break flip at step=" << first_mismatch
                      << " (tie_gap=" << tie_gap << ", min_cos_up_to_flip=" << min_prefix_cos
                      << ", Q4K M=2 vs M=1 BF16 rounding)\n";
        }

        // Speculative checkpoint/restore exactness with trace == nullptr (spec_.valid == true at checkpoint)
        model.set_mtp_enabled(true);
        model.clear_prefix_cache();
        model.clear_context();
        const raon::bf16_t* p_lg = model.prefill(prompt_ids.data(), prompt_ids.size());
        int32_t ck_tok0 = static_cast<int32_t>(argmax_bf16(p_lg, V));
        const raon::bf16_t* ck_lg1 = model.forward(ck_tok0);
        int32_t ck_tok1 = static_cast<int32_t>(argmax_bf16(ck_lg1, V));
        model.checkpoint();

        std::vector<std::vector<raon::bf16_t>> spec_ref_logits(4, std::vector<raon::bf16_t>(V));
        {
            int32_t tok = ck_tok1;
            for (size_t k = 0; k < 4; ++k) {
                const raon::bf16_t* lg = model.forward(tok);
                std::memcpy(spec_ref_logits[k].data(), lg, V * sizeof(raon::bf16_t));
                tok = static_cast<int32_t>(argmax_bf16(lg, V));
            }
        }
        model.restore();
        {
            int32_t tok = ck_tok1;
            for (size_t k = 0; k < 4; ++k) {
                const raon::bf16_t* lg = model.forward(tok);
                if (std::memcmp(spec_ref_logits[k].data(), lg, V * sizeof(raon::bf16_t)) != 0) {
                    std::cerr << "FAIL: speculative checkpoint/restore logits mismatch at step=" << k << "\n";
                    return 25;
                }
                tok = static_cast<int32_t>(argmax_bf16(lg, V));
            }
        }
        std::cout << "[PASS] M7B/M7C MTP parity, 64-token equivalence (" << tps_on
                  << " vs " << tps_off << " tok/s), and speculative checkpoint/restore passed\n";

        // 3f. M11B Zero-Cost Prompt-Lookup (n=4, k=1) 32-token parity & MTP-skip A/B test
        {
            model.clear_prefix_cache();
            model.clear_context();
            model.set_mtp_enabled(false);
            model.set_prompt_lookup_ngram(0);
            const raon::bf16_t* seed_lg = model.prefill(prompt_ids.data(), prompt_ids.size());
            std::vector<int32_t> seed_gen(16);
            int32_t s_tok = static_cast<int32_t>(argmax_bf16(seed_lg, V));
            for (size_t i = 0; i < seed_gen.size(); ++i) {
                seed_gen[i] = s_tok;
                s_tok = static_cast<int32_t>(argmax_bf16(model.forward(s_tok), V));
            }
            std::vector<int32_t> pl_prompt;
            pl_prompt.reserve(prompt_ids.size() * 3 + seed_gen.size() * 2);
            for (int rep = 0; rep < 2; ++rep) {
                pl_prompt.insert(pl_prompt.end(), prompt_ids.begin(), prompt_ids.end());
                pl_prompt.insert(pl_prompt.end(), seed_gen.begin(), seed_gen.end());
            }
            pl_prompt.insert(pl_prompt.end(), prompt_ids.begin(), prompt_ids.end());

            constexpr size_t kPlSteps = 32;
            auto run_pl_decode = [&](bool mtp_on, size_t pl_n, double& out_ms, double& out_mtp_ms,
                                     raon::RaonModel::SpeculationStats& out_spec,
                                     std::vector<int32_t>& out_toks) {
                model.clear_prefix_cache();
                model.clear_context();
                model.set_mtp_enabled(mtp_on);
                model.set_prompt_lookup_ngram(pl_n);
                model.set_profiling(true);
                const raon::bf16_t* lg = model.prefill(pl_prompt.data(), pl_prompt.size());
                model.reset_profile();
                model.reset_speculation_stats();
                out_toks.resize(kPlSteps);
                int32_t tok = static_cast<int32_t>(argmax_bf16(lg, V));
                const auto t0 = std::chrono::steady_clock::now();
                for (size_t i = 0; i < kPlSteps; ++i) {
                    out_toks[i] = tok;
                    tok = static_cast<int32_t>(argmax_bf16(model.forward(tok), V));
                }
                out_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                out_mtp_ms = model.profile_stats().mtp_ms;
                out_spec = model.speculation_stats();
                model.set_profiling(false);
            };

            double ms_off = 0.0, mtp_off = 0.0;
            double ms_pl0 = 0.0, mtp_pl0 = 0.0;
            double ms_pl4 = 0.0, mtp_pl4 = 0.0;
            raon::RaonModel::SpeculationStats st_off{}, st_pl0{}, st_pl4{};
            std::vector<int32_t> toks_off, toks_pl0, toks_pl4;
            run_pl_decode(false, 0, ms_off, mtp_off, st_off, toks_off);
            run_pl_decode(true, 0, ms_pl0, mtp_pl0, st_pl0, toks_pl0);
            run_pl_decode(true, 4, ms_pl4, mtp_pl4, st_pl4, toks_pl4);

            // Restore default settings before remaining tests.
            model.set_mtp_enabled(true);
            model.set_prompt_lookup_ngram(4);

            size_t match_pl0_pl4 = 0;
            for (size_t i = 0; i < kPlSteps; ++i) {
                if (toks_pl0[i] == toks_pl4[i]) ++match_pl0_pl4;
            }
            const double tps_pl0 = (kPlSteps * 1000.0) / ms_pl0;
            const double tps_pl4 = (kPlSteps * 1000.0) / ms_pl4;
            std::cout << "  [M11B Prompt-Lookup A/B 32-tok] PL=OFF: " << ms_pl0 << " ms ("
                      << tps_pl0 << " tok/s, mtp=" << mtp_pl0 << " ms)"
                      << " | PL=ON(n=4): " << ms_pl4 << " ms (" << tps_pl4 << " tok/s, mtp="
                      << mtp_pl4 << " ms, pl_drafts=" << st_pl4.pl_drafts
                      << ", pl_hits=" << st_pl4.pl_hits << ", cyc=" << st_pl4.cycles
                      << ", hits=" << st_pl4.hits << "), match_vs_pl0="
                      << match_pl0_pl4 << "/" << kPlSteps << "\n";
            if (match_pl0_pl4 != kPlSteps) {
                std::cerr << "FAIL: M11B Prompt-Lookup token mismatch vs PL=OFF ("
                          << match_pl0_pl4 << "/" << kPlSteps << ")\n";
                return 26;
            }
            if (st_pl4.pl_drafts == 0) {
                std::cerr << "FAIL: M11B Prompt-Lookup did not trigger on repeated-context prompt\n";
                return 27;
            }
            std::cout << "[PASS] M11B Prompt-Lookup (n=4, k=1) 32/32 exact parity and MTP bypass passed\n";
        }
    }

    // 4. NPU >255 consecutive dispatches stability test (3 * 103 = 309 launches)
    if (npu_active && prompt_ids.size() >= 16) {
        const uint64_t stress_start_disp = model.linear_executor()->npu_dispatch_count();
        for (int iter = 0; iter < 3; ++iter) {
            model.clear_context();
            model.clear_prefix_cache();
            const raon::bf16_t* lg = model.prefill(prompt_ids.data(), prompt_ids.size());
            const int32_t t1 = static_cast<int32_t>(argmax_bf16(lg, V));
            if (t1 != expected_top1) {
                std::cerr << "FAIL: NPU stress iter " << iter << " top1 mismatch " << t1 << "\n";
                return 7;
            }
        }
        const uint64_t stress_disps = model.linear_executor()->npu_dispatch_count() - stress_start_disp;
        std::cout << "[PASS] NPU >255-dispatch stress test passed (" << stress_disps << " consecutive launches)\n";
    }

    // 5. Optional prefill benchmark & per-stage profiling
    nlohmann::json bench_json = nlohmann::json::object();
    if (run_bench) {
        std::cout << "Running prefill + decode benchmarks...\n";
        model.set_profiling(true);
        const char* env_all_len = std::getenv("RAON_BENCH_ALL_LENGTHS");
        const bool all_lengths = npu_active || (env_all_len && std::string(env_all_len) == "1");
        const std::vector<size_t> lengths = all_lengths
            ? std::vector<size_t>{28, 128, 512, 2048, 4096}
            : std::vector<size_t>{28, 128, 512};
        for (size_t L : lengths) {
            std::vector<int32_t> ids(L);
            for (size_t i = 0; i < L; ++i) {
                ids[i] = prompt_ids[i % prompt_ids.size()];
            }
            model.clear_context();
            model.clear_prefix_cache();
            model.reset_profile();
            const auto tb0 = std::chrono::steady_clock::now();
            model.prefill(ids.data(), ids.size());
            const auto tb1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            const double tps = L * 1000.0 / ms;
            const auto ps = model.profile_stats();
            std::cout << "  [BENCH L=" << L << "] " << ms << " ms (" << tps << " tok/s)"
                      << " | emb=" << ps.embed_ple_ms
                      << " mhc=" << ps.mhc_ms
                      << " rda_proj=" << ps.rda_qkv_proj_ms
                      << " rda_core=" << ps.rda_core_ms
                      << " mla_proj=" << ps.mla_proj_ms
                      << " mla_attn=" << ps.mla_attn_ms
                      << " mlp=" << ps.mlp_ms
                      << " ple=" << ps.ple_gate_ms
                      << " lm=" << ps.lm_head_ms;
            if (npu_active) {
                std::cout << " | npu(h2d=" << ps.npu.h2d_ms
                          << " ert=" << ps.npu.ert_ms
                          << " d2h=" << ps.npu.d2h_ms
                          << " disps=" << ps.npu.npu_dispatches
                          << " cpu_fb=" << ps.npu.cpu_fallback_q4k_calls << ")";
            }
            std::cout << "\n";
            bench_json[std::to_string(L)] = {
                {"ms", ms},
                {"tok_per_s", tps},
                {"embed_ple_ms", ps.embed_ple_ms},
                {"mhc_ms", ps.mhc_ms},
                {"rda_qkv_proj_ms", ps.rda_qkv_proj_ms},
                {"rda_core_ms", ps.rda_core_ms},
                {"mla_proj_ms", ps.mla_proj_ms},
                {"mla_attn_ms", ps.mla_attn_ms},
                {"mlp_ms", ps.mlp_ms},
                {"ple_gate_ms", ps.ple_gate_ms},
                {"lm_head_ms", ps.lm_head_ms},
                {"npu_h2d_ms", ps.npu.h2d_ms},
                {"npu_ert_ms", ps.npu.ert_ms},
                {"npu_d2h_ms", ps.npu.d2h_ms},
                {"npu_dispatches", ps.npu.npu_dispatches},
                {"npu_cpu_fallback_calls", ps.npu.cpu_fallback_q4k_calls},
            };
        }

        // Profile decode over 32 tokens after L=512 context (MTP ON when loaded, else M=1)
        model.clear_context();
        model.clear_prefix_cache();
        model.reset_speculation_stats();
        {
            std::vector<int32_t> ctx512(512);
            for (size_t i = 0; i < 512; ++i) ctx512[i] = prompt_ids[i % prompt_ids.size()];
            const raon::bf16_t* lg0 = model.prefill(ctx512.data(), ctx512.size());
            cur = static_cast<int32_t>(argmax_bf16(lg0, V));
        }
        model.reset_profile();
        const auto td0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 32; ++s) {
            const raon::bf16_t* lg = model.forward(cur);
            cur = static_cast<int32_t>(argmax_bf16(lg, V));
        }
        const auto td1 = std::chrono::steady_clock::now();
        const double dec32_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        const double dec32_tps = 32.0 * 1000.0 / dec32_ms;
        const auto dps = model.profile_stats();
        const auto dspec = model.speculation_stats();
        std::cout << "  [BENCH DECODE 32tok @ctx=512] " << dec32_ms << " ms (" << dec32_tps << " tok/s)"
                  << " | emb=" << dps.embed_ple_ms
                  << " mhc=" << dps.mhc_ms
                  << " rda_proj=" << dps.rda_qkv_proj_ms
                  << " rda_core=" << dps.rda_core_ms
                  << " mla_proj=" << dps.mla_proj_ms
                  << " mla_attn=" << dps.mla_attn_ms
                  << " mlp=" << dps.mlp_ms
                  << " ple=" << dps.ple_gate_ms
                  << " lm=" << dps.lm_head_ms
                  << " mtp=" << dps.mtp_ms;
        if (npu_active) {
            std::cout << " | npu(h2d=" << dps.npu.h2d_ms
                      << " ert=" << dps.npu.ert_ms
                      << " d2h=" << dps.npu.d2h_ms
                      << " disps=" << dps.npu.npu_dispatches
                      << " cpu_fb=" << dps.npu.cpu_fallback_q4k_calls << ")";
        }
        if (dspec.cycles > 0) {
            std::cout << " | spec(cyc=" << dspec.cycles << " hit=" << dspec.hits << " miss=" << dspec.misses
                      << " pl=" << dspec.pl_drafts << "/" << dspec.pl_hits << ")";
        }
        std::cout << "\n";
        bench_json["decode_32_at_512"] = {
            {"ms", dec32_ms},
            {"tok_per_s", dec32_tps},
            {"embed_ple_ms", dps.embed_ple_ms},
            {"mhc_ms", dps.mhc_ms},
            {"rda_qkv_proj_ms", dps.rda_qkv_proj_ms},
            {"rda_core_ms", dps.rda_core_ms},
            {"mla_proj_ms", dps.mla_proj_ms},
            {"mla_attn_ms", dps.mla_attn_ms},
            {"mlp_ms", dps.mlp_ms},
            {"ple_gate_ms", dps.ple_gate_ms},
            {"lm_head_ms", dps.lm_head_ms},
            {"mtp_ms", dps.mtp_ms},
            {"npu_h2d_ms", dps.npu.h2d_ms},
            {"npu_ert_ms", dps.npu.ert_ms},
            {"npu_d2h_ms", dps.npu.d2h_ms},
            {"npu_dispatches", dps.npu.npu_dispatches},
            {"npu_cpu_fallback_calls", dps.npu.cpu_fallback_q4k_calls},
            {"spec_cycles", dspec.cycles},
            {"spec_hits", dspec.hits},
            {"spec_misses", dspec.misses},
        };
        // Also profile decode over 32 tokens after L=2048 context
        model.clear_context();
        model.clear_prefix_cache();
        model.reset_speculation_stats();
        {
            std::vector<int32_t> ctx2k(2048);
            for (size_t i = 0; i < 2048; ++i) ctx2k[i] = prompt_ids[i % prompt_ids.size()];
            const raon::bf16_t* lg0 = model.prefill(ctx2k.data(), ctx2k.size());
            cur = static_cast<int32_t>(argmax_bf16(lg0, V));
        }
        model.reset_profile();
        const auto td2k0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 32; ++s) {
            const raon::bf16_t* lg = model.forward(cur);
            cur = static_cast<int32_t>(argmax_bf16(lg, V));
        }
        const auto td2k1 = std::chrono::steady_clock::now();
        const double dec2k_ms = std::chrono::duration<double, std::milli>(td2k1 - td2k0).count();
        const double dec2k_tps = 32.0 * 1000.0 / dec2k_ms;
        const auto dps2k = model.profile_stats();
        const auto dspec2k = model.speculation_stats();
        std::cout << "  [BENCH DECODE 32tok @ctx=2048] " << dec2k_ms << " ms (" << dec2k_tps << " tok/s)"
                  << " | emb=" << dps2k.embed_ple_ms
                  << " mhc=" << dps2k.mhc_ms
                  << " rda_proj=" << dps2k.rda_qkv_proj_ms
                  << " rda_core=" << dps2k.rda_core_ms
                  << " mla_proj=" << dps2k.mla_proj_ms
                  << " mla_attn=" << dps2k.mla_attn_ms
                  << " mlp=" << dps2k.mlp_ms
                  << " ple=" << dps2k.ple_gate_ms
                  << " lm=" << dps2k.lm_head_ms
                  << " mtp=" << dps2k.mtp_ms;
        if (npu_active) {
            std::cout << " | npu(h2d=" << dps2k.npu.h2d_ms
                      << " ert=" << dps2k.npu.ert_ms
                      << " d2h=" << dps2k.npu.d2h_ms
                      << " disps=" << dps2k.npu.npu_dispatches
                      << " cpu_fb=" << dps2k.npu.cpu_fallback_q4k_calls << ")";
        }
        if (dspec2k.cycles > 0) {
            std::cout << " | spec(cyc=" << dspec2k.cycles << " hit=" << dspec2k.hits << " miss=" << dspec2k.misses
                      << " pl=" << dspec2k.pl_drafts << "/" << dspec2k.pl_hits << ")";
        }
        std::cout << "\n";
        bench_json["decode_32_at_2048"] = {
            {"ms", dec2k_ms},
            {"tok_per_s", dec2k_tps},
            {"mla_attn_ms", dps2k.mla_attn_ms},
            {"mtp_ms", dps2k.mtp_ms},
            {"spec_cycles", dspec2k.cycles},
            {"spec_hits", dspec2k.hits},
            {"pl_drafts", dspec2k.pl_drafts},
            {"pl_hits", dspec2k.pl_hits},
        };
        model.set_profiling(false);
    }

    // 6. Optional v2 M5A long-context verification (8K, 16K, Absorbed Delta parity, Shared-KV decode, 262K alloc)
    if (test_long_ctx) {
        std::cout << "Running long-context Split-KV, Absorbed Delta & 262K allocation tests...\n";
        model.update_max_length(16384 + 64);
        model.set_profiling(true);

        // 6a. Long-Prefix (4096) + Short-Delta (64) parity: Absorbed vs Split-KV Unabsorbed
        std::vector<int32_t> prefix4k(4096);
        std::vector<int32_t> delta64(64);
        for (size_t i = 0; i < prefix4k.size(); ++i) prefix4k[i] = prompt_ids[i % prompt_ids.size()];
        for (size_t i = 0; i < delta64.size(); ++i) delta64[i] = prompt_ids[(i + 5) % prompt_ids.size()];

        model.clear_context();
        model.clear_prefix_cache();
        model.prefill(prefix4k.data(), prefix4k.size());
        model.checkpoint();

        auto set_delta_env = [](const char* val) {
#ifdef _WIN32
            _putenv_s("RAON_MLA_ABSORBED_DELTA_MAX_T", val);
#else
            setenv("RAON_MLA_ABSORBED_DELTA_MAX_T", val, 1);
#endif
        };

        set_delta_env("0");
        model.reset_profile();
        const auto td_unab0 = std::chrono::steady_clock::now();
        const raon::bf16_t* lg_unab = model.prefill(delta64.data(), delta64.size());
        const auto td_unab1 = std::chrono::steady_clock::now();
        const std::vector<raon::bf16_t> logits_unab(lg_unab, lg_unab + V);
        const int32_t top1_unab = static_cast<int32_t>(argmax_bf16(logits_unab.data(), V));
        const double ms_unab = std::chrono::duration<double, std::milli>(td_unab1 - td_unab0).count();

        model.restore();
        model.clear_prefix_cache();
        set_delta_env("128");
        model.reset_profile();
        const auto td_abs0 = std::chrono::steady_clock::now();
        const raon::bf16_t* lg_abs = model.prefill(delta64.data(), delta64.size());
        const auto td_abs1 = std::chrono::steady_clock::now();
        const std::vector<raon::bf16_t> logits_abs(lg_abs, lg_abs + V);
        const int32_t top1_abs = static_cast<int32_t>(argmax_bf16(logits_abs.data(), V));
        const double ms_abs = std::chrono::duration<double, std::milli>(td_abs1 - td_abs0).count();

        const double delta_cos = cosine_bf16(logits_unab.data(), logits_abs.data(), V);
        std::cout << "[PASS] Long-Prefix+Short-Delta (ctx=4096, T=64) Absorbed vs Split-KV: top1="
                  << top1_abs << " (unab=" << top1_unab << ") cos=" << delta_cos
                  << " ms_abs=" << ms_abs << " vs ms_unab=" << ms_unab << "\n";
        if (top1_abs != top1_unab || delta_cos < 0.995) {
            std::cerr << "FAIL: Long-Prefix Short-Delta parity mismatch\n";
            return 14;
        }

        // 6b. Full-model L=8192 (2 windows) and L=16384 (4 windows) Split-KV prefill + Shared-KV 8-tok decode
        for (size_t L : {size_t{8192}, size_t{16384}}) {
            std::vector<int32_t> ids(L);
            for (size_t i = 0; i < L; ++i) ids[i] = prompt_ids[i % prompt_ids.size()];
            model.clear_context();
            model.clear_prefix_cache();
            model.reset_profile();
            const auto tb0 = std::chrono::steady_clock::now();
            const raon::bf16_t* lg_l = model.prefill(ids.data(), ids.size());
            const auto tb1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
            const double tps = L * 1000.0 / ms;
            const auto ps = model.profile_stats();
            const int32_t next_tok = static_cast<int32_t>(argmax_bf16(lg_l, V));
            const uint64_t max_expected_fb =
                (model.has_mtp() && model.linear_executor()->decode_gemv_min_bytes() > 0) ? (L / 512) : 0;
            if (npu_active && ps.npu.cpu_fallback_q4k_calls > max_expected_fb) {
                std::cerr << "FAIL: unexpected CPU Q4_K fallback during L=" << L << " prefill ("
                          << ps.npu.cpu_fallback_q4k_calls << " > " << max_expected_fb << ")\n";
                return 15;
            }
            for (size_t i = 0; i < V; ++i) {
                if (!std::isfinite(raon::bf16_to_f32(lg_l[i]))) {
                    std::cerr << "FAIL: non-finite logit at L=" << L << "\n";
                    return 16;
                }
            }
            std::cout << "  [LONG L=" << L << "] " << ms << " ms (" << tps << " tok/s)"
                      << " | mla_attn=" << ps.mla_attn_ms << " mla_proj=" << ps.mla_proj_ms
                      << " rda_core=" << ps.rda_core_ms << " disps=" << ps.npu.npu_dispatches
                      << " top1=" << next_tok << "\n";

            model.reset_profile();
            const auto td0 = std::chrono::steady_clock::now();
            int32_t tok = next_tok;
            for (int dstep = 0; dstep < 8; ++dstep) {
                const raon::bf16_t* d_lg = model.forward(tok);
                tok = static_cast<int32_t>(argmax_bf16(d_lg, V));
            }
            const auto td1 = std::chrono::steady_clock::now();
            const double d_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            const auto dps = model.profile_stats();
            std::cout << "  [SHARED-KV DECODE 8tok @ctx=" << L << "] " << d_ms << " ms ("
                      << (8.0 * 1000.0 / d_ms) << " tok/s) | mla_attn=" << dps.mla_attn_ms << "\n";
            bench_json["long_" + std::to_string(L)] = {
                {"ms", ms},
                {"tok_per_s", tps},
                {"mla_attn_ms", ps.mla_attn_ms},
                {"decode_8_tok_per_s", 8.0 * 1000.0 / d_ms},
                {"decode_8_mla_attn_ms", dps.mla_attn_ms},
            };
        }

        // 6c. Validate full 262,144-token persistent KV allocation
        model.clear_context();
        model.update_max_length(262144);
        if (model.max_context_length() != 262144) {
            std::cerr << "FAIL: max_context_length() did not reach 262144\n";
            return 17;
        }
        std::cout << "[PASS] update_max_length(262144) succeeded (1.69 GiB MLA latent cache ready)\n";
        // Also profile decode over 32 tokens after L=2048 context
        model.clear_context();
        model.clear_prefix_cache();
        model.reset_speculation_stats();
        {
            std::vector<int32_t> ctx2k(2048);
            for (size_t i = 0; i < 2048; ++i) ctx2k[i] = prompt_ids[i % prompt_ids.size()];
            const raon::bf16_t* lg0 = model.prefill(ctx2k.data(), ctx2k.size());
            cur = static_cast<int32_t>(argmax_bf16(lg0, V));
        }
        model.reset_profile();
        const auto td2k0 = std::chrono::steady_clock::now();
        for (int s = 0; s < 32; ++s) {
            const raon::bf16_t* lg = model.forward(cur);
            cur = static_cast<int32_t>(argmax_bf16(lg, V));
        }
        const auto td2k1 = std::chrono::steady_clock::now();
        const double dec2k_ms = std::chrono::duration<double, std::milli>(td2k1 - td2k0).count();
        const double dec2k_tps = 32.0 * 1000.0 / dec2k_ms;
        const auto dps2k = model.profile_stats();
        const auto dspec2k = model.speculation_stats();
        std::cout << "  [BENCH DECODE 32tok @ctx=2048] " << dec2k_ms << " ms (" << dec2k_tps << " tok/s)"
                  << " | emb=" << dps2k.embed_ple_ms
                  << " mhc=" << dps2k.mhc_ms
                  << " rda_proj=" << dps2k.rda_qkv_proj_ms
                  << " rda_core=" << dps2k.rda_core_ms
                  << " mla_proj=" << dps2k.mla_proj_ms
                  << " mla_attn=" << dps2k.mla_attn_ms
                  << " mlp=" << dps2k.mlp_ms
                  << " ple=" << dps2k.ple_gate_ms
                  << " lm=" << dps2k.lm_head_ms
                  << " mtp=" << dps2k.mtp_ms;
        if (npu_active) {
            std::cout << " | npu(h2d=" << dps2k.npu.h2d_ms
                      << " ert=" << dps2k.npu.ert_ms
                      << " d2h=" << dps2k.npu.d2h_ms
                      << " disps=" << dps2k.npu.npu_dispatches
                      << " cpu_fb=" << dps2k.npu.cpu_fallback_q4k_calls << ")";
        }
        if (dspec2k.cycles > 0) {
            std::cout << " | spec(cyc=" << dspec2k.cycles << " hit=" << dspec2k.hits << " miss=" << dspec2k.misses
                      << " pl=" << dspec2k.pl_drafts << "/" << dspec2k.pl_hits << ")";
        }
        std::cout << "\n";
        bench_json["decode_32_at_2048"] = {
            {"ms", dec2k_ms},
            {"tok_per_s", dec2k_tps},
            {"mla_attn_ms", dps2k.mla_attn_ms},
            {"mtp_ms", dps2k.mtp_ms},
            {"spec_cycles", dspec2k.cycles},
            {"spec_hits", dspec2k.hits},
            {"pl_drafts", dspec2k.pl_drafts},
            {"pl_hits", dspec2k.pl_hits},
        };
        model.set_profiling(false);
    }

    // 7. M5B Multi-Slot Internal Prefix Tree Cache verification (World -> Faction -> NPC + FLM chunked + LRU)
    if (test_prefix_cache || test_long_ctx) {
        std::cout << "Running M5B Prefix Tree Cache multi-entity & LRU tests...\n";
        model.update_max_length(16384);
        const size_t saved_budget = model.prefix_cache_budget_bytes();
        const size_t saved_stride = model.prefix_cache_stride_tokens();

        const size_t world_len = npu_active ? 2048 : 256;
        const size_t faction_len = npu_active ? 1024 : 128;
        const size_t npc_len = npu_active ? 256 : 64;
        const size_t flp_len = 32;
        const size_t test_stride = npu_active ? 1024 : 128;

        auto make_block = [&](size_t len, size_t offset) {
            std::vector<int32_t> v(len);
            for (size_t i = 0; i < len; ++i) {
                v[i] = prompt_ids[(i + offset) % prompt_ids.size()];
            }
            return v;
        };
        const auto world = make_block(world_len, 0);
        const auto faction_a = make_block(faction_len, 3);
        const auto faction_b = make_block(faction_len, 9);
        const auto npc1 = make_block(npc_len, 1);
        const auto npc2 = make_block(npc_len, 7);
        const auto npc3 = make_block(npc_len, 13);
        const auto followup = make_block(flp_len, 17);

        auto concat = [](std::initializer_list<const std::vector<int32_t>*> parts) {
            std::vector<int32_t> out;
            for (const auto* p : parts) out.insert(out.end(), p->begin(), p->end());
            return out;
        };

        const auto p_npc1 = concat({&world, &faction_a, &npc1});
        const auto p_npc2 = concat({&world, &faction_a, &npc2});
        const auto p_npc3 = concat({&world, &faction_b, &npc3});

        // Compute cold oracle logits (cache disabled)
        model.set_prefix_cache_budget_bytes(0);
        auto run_cold = [&](const std::vector<int32_t>& seq, std::vector<raon::bf16_t>& out_logits) {
            model.clear_context();
            const raon::bf16_t* lg = model.prefill(seq.data(), seq.size());
            out_logits.assign(lg, lg + V);
        };
        std::vector<raon::bf16_t> cold_npc2, cold_npc3, cold_npc1_flp;
        run_cold(p_npc2, cold_npc2);
        run_cold(p_npc3, cold_npc3);

        model.clear_context();
        const raon::bf16_t* lg_c1 = model.prefill(p_npc1.data(), p_npc1.size());
        int32_t c1_tok = static_cast<int32_t>(argmax_bf16(lg_c1, V));
        std::vector<int32_t> npc1_dec_tokens;
        npc1_dec_tokens.reserve(8);
        for (int s = 0; s < 8; ++s) {
            npc1_dec_tokens.push_back(c1_tok);
            const raon::bf16_t* d_lg = model.forward(c1_tok);
            c1_tok = static_cast<int32_t>(argmax_bf16(d_lg, V));
        }
        auto p_npc1_flp = concat({&p_npc1, &npc1_dec_tokens, &followup});
        run_cold(p_npc1_flp, cold_npc1_flp);

        // Enable Prefix Tree Cache
        model.set_prefix_cache_budget_bytes(1024ULL * 1024ULL * 1024ULL);
        model.set_prefix_cache_stride_tokens(test_stride);
        model.clear_context();
        model.clear_prefix_cache();
        model.reset_prefix_cache_stats();

        // Turn 1 (Cold): World + FactionA + NPC1 + 8 decode steps
        const auto t1_0 = std::chrono::steady_clock::now();
        const raon::bf16_t* w_lg1 = model.prefill(p_npc1.data(), p_npc1.size());
        const auto t1_1 = std::chrono::steady_clock::now();
        const double cold1_ms = std::chrono::duration<double, std::milli>(t1_1 - t1_0).count();
        int32_t w_tok = static_cast<int32_t>(argmax_bf16(w_lg1, V));
        for (int s = 0; s < 8; ++s) {
            const raon::bf16_t* d_lg = model.forward(w_tok);
            w_tok = static_cast<int32_t>(argmax_bf16(d_lg, V));
        }

        // Turn 2: switch to NPC2 in same FactionA -> expect World+FactionA reuse
        model.clear_context();
        const auto s_before2 = model.prefix_cache_stats();
        const auto t2_0 = std::chrono::steady_clock::now();
        const raon::bf16_t* w_lg2 = model.prefill(p_npc2.data(), p_npc2.size());
        const auto t2_1 = std::chrono::steady_clock::now();
        const double warm2_ms = std::chrono::duration<double, std::milli>(t2_1 - t2_0).count();
        const auto s_after2 = model.prefix_cache_stats();
        const uint64_t reused2 = s_after2.reused_tokens - s_before2.reused_tokens;
        const double cos2 = cosine_bf16(w_lg2, cold_npc2.data(), V);
        const int32_t top2_warm = static_cast<int32_t>(argmax_bf16(w_lg2, V));
        const int32_t top2_cold = static_cast<int32_t>(argmax_bf16(cold_npc2.data(), V));
        std::cout << "  [PREFIX Turn2 World+FactionA->NPC2] reused=" << reused2 << "/" << p_npc2.size()
                  << " tok, " << warm2_ms << " ms (vs cold " << cold1_ms << " ms, speedup="
                  << (cold1_ms / warm2_ms) << "x), cos=" << cos2
                  << ", top1=" << top2_warm << " (cold=" << top2_cold << ")\n";
        if (reused2 != world_len + faction_len || top2_warm != top2_cold || cos2 < 0.999) {
            std::cerr << "FAIL: Prefix cache Turn 2 check failed\n";
            return 18;
        }

        // Turn 3: switch to NPC3 in FactionB -> expect World reuse
        model.clear_context();
        const auto s_before3 = model.prefix_cache_stats();
        const auto t3_0 = std::chrono::steady_clock::now();
        const raon::bf16_t* w_lg3 = model.prefill(p_npc3.data(), p_npc3.size());
        const auto t3_1 = std::chrono::steady_clock::now();
        const double warm3_ms = std::chrono::duration<double, std::milli>(t3_1 - t3_0).count();
        const auto s_after3 = model.prefix_cache_stats();
        const uint64_t reused3 = s_after3.reused_tokens - s_before3.reused_tokens;
        const double cos3 = cosine_bf16(w_lg3, cold_npc3.data(), V);
        const int32_t top3_warm = static_cast<int32_t>(argmax_bf16(w_lg3, V));
        const int32_t top3_cold = static_cast<int32_t>(argmax_bf16(cold_npc3.data(), V));
        std::cout << "  [PREFIX Turn3 World+FactionB->NPC3] reused=" << reused3 << "/" << p_npc3.size()
                  << " tok, " << warm3_ms << " ms, cos=" << cos3
                  << ", top1=" << top3_warm << " (cold=" << top3_cold << ")\n";
        if (reused3 != world_len || top3_warm != top3_cold || cos3 < 0.999) {
            std::cerr << "FAIL: Prefix cache Turn 3 check failed\n";
            return 19;
        }

        // Turn 4: return to NPC1 + its 8 decoded tokens + follow-up (tests clear_context auto-save!)
        model.clear_context();
        const auto s_before4 = model.prefix_cache_stats();
        const auto t4_0 = std::chrono::steady_clock::now();
        const raon::bf16_t* w_lg4 = model.prefill(p_npc1_flp.data(), p_npc1_flp.size());
        const auto t4_1 = std::chrono::steady_clock::now();
        const double warm4_ms = std::chrono::duration<double, std::milli>(t4_1 - t4_0).count();
        const auto s_after4 = model.prefix_cache_stats();
        const uint64_t reused4 = s_after4.reused_tokens - s_before4.reused_tokens;
        const double cos4 = cosine_bf16(w_lg4, cold_npc1_flp.data(), V);
        const int32_t top4_warm = static_cast<int32_t>(argmax_bf16(w_lg4, V));
        const int32_t top4_cold = static_cast<int32_t>(argmax_bf16(cold_npc1_flp.data(), V));
        std::cout << "  [PREFIX Turn4 Return->NPC1+Decode+Followup] reused=" << reused4 << "/"
                  << p_npc1_flp.size() << " tok, " << warm4_ms << " ms, cos=" << cos4
                  << ", top1=" << top4_warm << " (cold=" << top4_cold << ")\n";
        const double min_turn4_cos = npu_active ? 0.995 : 0.999;
        if (reused4 != p_npc1.size() + 8 || top4_warm != top4_cold || cos4 < min_turn4_cos) {
            std::cerr << "FAIL: Prefix cache Turn 4 return auto-save check failed\n";
            return 20;
        }

        // Turn 5: FLM-style two-chunk prefill after clear_context()
        model.clear_context();
        const uint64_t disp_c0_before = model.linear_executor()->npu_dispatch_count();
        const auto s_before5a = model.prefix_cache_stats();
        const auto tc0_0 = std::chrono::steady_clock::now();
        model.prefill(p_npc2.data(), world_len);
        const auto tc0_1 = std::chrono::steady_clock::now();
        const double c0_ms = std::chrono::duration<double, std::milli>(tc0_1 - tc0_0).count();
        const uint64_t disp_c0 = model.linear_executor()->npu_dispatch_count() - disp_c0_before;
        const uint64_t reused5a = model.prefix_cache_stats().reused_tokens - s_before5a.reused_tokens;

        const auto s_before5b = model.prefix_cache_stats();
        const raon::bf16_t* w_lg5 = model.prefill(p_npc2.data() + world_len, faction_len + npc_len);
        const uint64_t reused5b = model.prefix_cache_stats().reused_tokens - s_before5b.reused_tokens;
        const double cos5 = cosine_bf16(w_lg5, cold_npc2.data(), V);
        std::cout << "  [PREFIX Turn5 FLM 2-chunk] chunk0 reused=" << reused5a << "/" << world_len
                  << " (" << c0_ms << " ms, npu_disps=" << disp_c0 << "), chunk1 reused="
                  << reused5b << "/" << (faction_len + npc_len) << ", cos=" << cos5 << "\n";
        if (reused5a != world_len || disp_c0 > 1 || reused5b != faction_len + npc_len || cos5 < 0.9999) {
            std::cerr << "FAIL: Prefix cache FLM 2-chunk simulation failed\n";
            return 21;
        }

        // Turn 6: Tight-budget LRU eviction check (fits ancestor chain + 1 leaf, evicting older siblings)
        const size_t lru_budget_bytes = (npu_active ? 88ULL : 64ULL) * 1024ULL * 1024ULL;
        model.clear_context();
        model.clear_prefix_cache();
        model.set_prefix_cache_budget_bytes(lru_budget_bytes);
        for (size_t k = 0; k < 4; ++k) {
            auto tail = make_block(npc_len, 20 + k * 7);
            auto branch = concat({&world, &tail});
            model.clear_context();
            model.prefill(branch.data(), branch.size());
        }
        const auto lru_stats = model.prefix_cache_stats();
        std::cout << "  [PREFIX LRU " << (lru_budget_bytes / (1024 * 1024))
                  << "MiB budget] stored_nodes=" << lru_stats.stored_nodes
                  << ", evictions=" << lru_stats.evictions
                  << ", used_mb=" << (lru_stats.used_bytes / (1024.0 * 1024.0)) << "\n";
        if (lru_stats.evictions == 0 || lru_stats.used_bytes > lru_budget_bytes) {
            std::cerr << "FAIL: Prefix cache LRU eviction did not enforce budget\n";
            return 22;
        }

        bench_json["prefix_cache"] = {
            {"world_len", world_len},
            {"faction_len", faction_len},
            {"npc_len", npc_len},
            {"cold1_ms", cold1_ms},
            {"warm_turn2_ms", warm2_ms},
            {"warm_turn2_speedup", cold1_ms / warm2_ms},
            {"warm_turn2_reused", reused2},
            {"warm_turn2_cos", cos2},
            {"warm_turn3_ms", warm3_ms},
            {"warm_turn3_reused", reused3},
            {"warm_turn3_cos", cos3},
            {"warm_turn4_ms", warm4_ms},
            {"warm_turn4_reused", reused4},
            {"warm_turn4_cos", cos4},
            {"lru_evictions", lru_stats.evictions},
        };

        model.set_prefix_cache_budget_bytes(saved_budget);
        model.set_prefix_cache_stride_tokens(saved_stride);
        model.clear_prefix_cache();
        std::cout << "[PASS] M5B Prefix Tree Cache multi-entity, FLM-chunked & LRU tests passed\n";
    }

    nlohmann::json out_meta = {
        {"npu_active", npu_active},
        {"lm_head_npu_active", lm_head_npu_active},
        {"decode_gemv_npu_active", decode_gemv_npu_active},
        {"mla_prefill_npu_active", mla_prefill_npu_active},
        {"npu_prefill_dispatches", disp_prefill},
        {"top1_id", top1_pre},
        {"prefill_ms", pre_ms},
        {"decode_tok_per_s", dec_toks},
        {"greedy_generated_ids", gen_ids},
        {"split_max_abs_diff", max_diff},
        {"split_cos", split_cos},
        {"bench", bench_json},
    };
    std::ofstream meta_out(out_dir / "cpp_summary.json");
    meta_out << out_meta.dump(2);

    std::cout << "ALL RAON_CORE C++ TESTS PASSED\n";
    return 0;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        return 99;
    } catch (...) {
        std::cerr << "UNKNOWN EXCEPTION\n";
        return 98;
    }
}
