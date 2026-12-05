#include "raon_model.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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

void write_f32_bin(const std::filesystem::path& path, const float* data, size_t count) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: raon_core_test <q4nx_model_dir> <oracle_summary_json> <out_dir>\n";
        return 1;
    }

    const std::filesystem::path model_dir = argv[1];
    const std::filesystem::path summary_path = argv[2];
    const std::filesystem::path out_dir = argv[3];
    std::filesystem::create_directories(out_dir);

    std::ifstream sum_in(summary_path);
    if (!sum_in) {
        std::cerr << "Cannot open oracle summary: " << summary_path << "\n";
        return 1;
    }
    const nlohmann::json summary = nlohmann::json::parse(sum_in);
    const std::vector<int32_t> prompt_ids = summary.at("input_ids").get<std::vector<int32_t>>();
    const int32_t expected_top1 = summary.at("top_16_next_tokens").at(0).at("id").get<int32_t>();

    raon::RaonModel model;
    const auto t_load0 = std::chrono::steady_clock::now();
    model.load(model_dir.string(), 4096);
    const auto t_load1 = std::chrono::steady_clock::now();
    const double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
    std::cout << "Loaded model in " << load_ms << " ms\n";

    // 1. Prefill full prompt & trace last-token layers
    std::unordered_map<std::string, std::vector<float>> traced;
    auto trace_cb = [&](const std::string& name, const float* data, size_t count) {
        traced[name].assign(data, data + count);
    };

    const auto t_pre0 = std::chrono::steady_clock::now();
    const raon::bf16_t* logits_pre = model.prefill(prompt_ids.data(), prompt_ids.size(), trace_cb);
    const auto t_pre1 = std::chrono::steady_clock::now();
    const double pre_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();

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
              << (prompt_ids.size() * 1000.0 / pre_ms) << " tok/s) -> top1=" << top1_pre
              << " (oracle=" << expected_top1 << ")\n";

    write_f32_bin(out_dir / "cpp_last_logits.bin", logits_f32.data(), V);
    for (const auto& [name, vec] : traced) {
        write_f32_bin(out_dir / ("cpp_" + name + ".bin"), vec.data(), vec.size());
    }

    if (top1_pre != expected_top1) {
        std::cerr << "FAIL: top1 mismatch: got " << top1_pre << " expected " << expected_top1 << "\n";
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

    // Capture first 4 tokens post-checkpoint and verify restore() reproduces bit-exact logits
    model.restore();
    std::vector<raon::bf16_t> first_run_logits(V);
    {
        const raon::bf16_t* lg = model.forward(top1_pre);
        std::memcpy(first_run_logits.data(), lg, V * sizeof(raon::bf16_t));
    }
    model.restore();
    const raon::bf16_t* second_run_logits = model.forward(top1_pre);
    if (std::memcmp(first_run_logits.data(), second_run_logits, V * sizeof(raon::bf16_t)) != 0) {
        std::cerr << "FAIL: restore() did not produce bit-identical logits\n";
        return 5;
    }
    std::cout << "[PASS] checkpoint()/restore() bit-exactness verified\n";

    // 3. Prefill N vs Prefill (N-1) + Forward 1 consistency check
    model.clear_context();
    model.prefill(prompt_ids.data(), prompt_ids.size() - 1);
    const raon::bf16_t* logits_split = model.forward(prompt_ids.back());
    float max_diff = 0.0f;
    for (size_t i = 0; i < V; ++i) {
        const float d = std::fabs(raon::bf16_to_f32(logits_split[i]) - raon::bf16_to_f32(logits_pre_copy[i]));
        if (d > max_diff) max_diff = d;
    }
    std::cout << "[PASS] prefill(N) vs prefill(N-1)+forward(1) max_abs_diff=" << max_diff << "\n";
    if (max_diff > 1e-3f) {
        std::cerr << "FAIL: split prefill/forward mismatch > 1e-3\n";
        return 6;
    }

    nlohmann::json out_meta = {
        {"top1_id", top1_pre},
        {"prefill_ms", pre_ms},
        {"decode_tok_per_s", dec_toks},
        {"greedy_generated_ids", gen_ids},
        {"split_max_abs_diff", max_diff},
    };
    std::ofstream meta_out(out_dir / "cpp_summary.json");
    meta_out << out_meta.dump(2);

    std::cout << "ALL RAON_CORE C++ TESTS PASSED\n";
    return 0;
}
