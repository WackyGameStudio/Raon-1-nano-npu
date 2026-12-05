#include "raon_model.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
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
        const int8_t* qg = q + g * kQ4nxGroup;
        bf16_t* og = out_bf16 + g * kQ4nxGroup;
        for (size_t i = 0; i < kQ4nxGroup; ++i) {
            og[i] = f32_to_bf16_rne(static_cast<float>(qg[i]) * sg);
        }
    }
}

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
    ple_table_ = q4nx_.get_q8_rowmajor("model.per_layer_inputs.table");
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

    layers_.clear();
    layers_.resize(cfg_.num_hidden_layers);
    int rda_idx = 0;
    int mla_idx = 0;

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
            lw.mla_cache_idx = mla_idx++;
            lw.mla.qkv_a_g_proj = q4nx_.get_q4k(sa + "qkv_a_g_proj.weight");
            lw.mla.q_b_proj = q4nx_.get_q4k(sa + "q_b_proj.weight");
            lw.mla.kv_b_proj = q4nx_.get_q4k(sa + "kv_b_proj.weight");
            lw.mla.o_proj = q4nx_.get_q4k(sa + "o_proj.weight");
            lw.mla.w_uk = q4nx_.get_q8_rowmajor(sa + "w_uk");
            lw.mla.w_uv = q4nx_.get_q8_rowmajor(sa + "w_uv");
            lw.mla.q_a_norm = q4nx_.get_bf16(sa + "q_a_layernorm.weight");
            lw.mla.kv_a_norm = q4nx_.get_bf16(sa + "kv_a_layernorm.weight");
        }
    }

    const size_t rda_proj = cfg_.rda_num_heads * cfg_.rda_head_dim;  // 2048
    const size_t rda_state_per_layer = cfg_.rda_num_heads * cfg_.rda_head_dim * cfg_.rda_head_dim;
    const size_t conv_per_layer = 3 * rda_proj * (cfg_.rda_conv_kernel - 1);
    conv_states_.assign(static_cast<size_t>(rda_idx) * conv_per_layer, 0.0f);
    rda_states_.assign(static_cast<size_t>(rda_idx) * rda_state_per_layer, 0.0f);

    max_ctx_len_ = std::min(max_context_length, cfg_.max_position_embeddings);
    const size_t latent_width = cfg_.kv_lora_rank + cfg_.qk_rope_head_dim;  // 576
    mla_latent_cache_.resize(static_cast<size_t>(mla_idx));
    for (auto& buf : mla_latent_cache_) {
        buf.assign(static_cast<size_t>(max_ctx_len_) * latent_width, 0);
    }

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

    clear_context();
    loaded_ = true;
    prepare_weights_for_executor();
}

void RaonModel::set_linear_executor(std::unique_ptr<ILinearExecutor> executor) {
    if (!executor) {
        throw std::invalid_argument("set_linear_executor requires non-null executor");
    }
    linear_ = std::move(executor);
    if (loaded_) {
        prepare_weights_for_executor();
    }
}

void RaonModel::prepare_weights_for_executor() {
    if (!linear_ || !loaded_) return;
    linear_->prepare_q4k_weight(ple_emb_proj_);
    for (const auto& lw : layers_) {
        linear_->prepare_q4k_weight(lw.mlp_gate_up);
        linear_->prepare_q4k_weight(lw.mlp_down);
        if (lw.is_rda) {
            linear_->prepare_q4k_weight(lw.rda.qkvgf_a_proj);
            linear_->prepare_q4k_weight(lw.rda.o_proj);
        } else {
            linear_->prepare_q4k_weight(lw.mla.qkv_a_g_proj);
            linear_->prepare_q4k_weight(lw.mla.q_b_proj);
            linear_->prepare_q4k_weight(lw.mla.o_proj);
        }
    }
}

void RaonModel::clear_context() {
    current_ctx_len_ = 0;
    std::fill(conv_states_.begin(), conv_states_.end(), 0.0f);
    std::fill(rda_states_.begin(), rda_states_.end(), 0.0f);
    snapshot_.valid = false;
}

void RaonModel::set_context_length(int32_t context_length) {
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
    snapshot_.valid = true;
    snapshot_.ctx_len = current_ctx_len_;
    snapshot_.conv_states = conv_states_;
    snapshot_.rda_states = rda_states_;
    return current_ctx_len_;
}

int32_t RaonModel::restore() {
    if (!snapshot_.valid) {
        throw std::runtime_error("restore() called before checkpoint()");
    }
    current_ctx_len_ = snapshot_.ctx_len;
    std::copy(snapshot_.conv_states.begin(), snapshot_.conv_states.end(), conv_states_.begin());
    std::copy(snapshot_.rda_states.begin(), snapshot_.rda_states.end(), rda_states_.begin());
    return current_ctx_len_;
}

void RaonModel::run_mhc_route(
    const bf16_t* stream_bf16,
    const MhcWeights& w,
    float* h_pre_out,
    float* h_post_out,
    float* h_res_out) {
    const size_t n = cfg_.raon_mhc_streams;  // 4
    const size_t flat_dim = n * cfg_.hidden_size;  // 6144
    std::vector<float> flat_f32(flat_dim);
    double sum_sq = 0.0;
    for (size_t i = 0; i < flat_dim; ++i) {
        const float v = bf16_to_f32(stream_bf16[i]);
        flat_f32[i] = v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sum_sq / static_cast<double>(flat_dim)) + cfg_.raon_mhc_selector_eps);

    linear_->linear_q8_rowmajor_f32(flat_f32.data(), w.phi, mhc_phi_buf_.data(), 1);
    for (size_t i = 0; i < 17; ++i) {
        mhc_phi_buf_[i] *= inv;
    }

    for (size_t i = 0; i < 4; ++i) {
        h_pre_out[i] = sigmoid_f32(w.alpha_pre * mhc_phi_buf_[i] + w.b_pre[i]);
        h_post_out[i] = cfg_.raon_mhc_post_factor * sigmoid_f32(w.alpha_post * mhc_phi_buf_[4 + i] + w.b_post[i]);
    }

    float Z[3][3];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const int idx = r * 3 + c;
            Z[r][c] = w.alpha_z * mhc_phi_buf_[8 + idx] + w.b_z[idx];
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

    const float gamma = sigmoid_f32(w.eta);
    const float inv_one_plus_rho = 1.0f / (1.0f + rho);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const float phi = B[i][j] + E[i][j] * inv_one_plus_rho;
            const float eye = (i == j) ? 1.0f : 0.0f;
            h_res_out[i * 4 + j] = (1.0f - gamma) * eye + gamma * phi;
        }
    }
}

void RaonModel::run_mhc_aggregate(
    const bf16_t* stream_bf16,
    const float* h_pre,
    bf16_t* branch_in) {
    const size_t H = cfg_.hidden_size;
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;
    const float w0 = h_pre[0], w1 = h_pre[1], w2 = h_pre[2], w3 = h_pre[3];
    for (size_t d = 0; d < H; ++d) {
        const float sum = w0 * bf16_to_f32(s0[d]) + w1 * bf16_to_f32(s1[d]) +
                          w2 * bf16_to_f32(s2[d]) + w3 * bf16_to_f32(s3[d]);
        branch_in[d] = f32_to_bf16_rne(sum);
    }
}

void RaonModel::run_mhc_mix(
    const bf16_t* stream_bf16,
    const bf16_t* branch_out,
    const float* h_post,
    const float* h_res,
    bf16_t* stream_out) {
    const size_t H = cfg_.hidden_size;
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;

    for (size_t d = 0; d < H; ++d) {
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

void RaonModel::run_rda_core_step(
    size_t layer_idx,
    const bf16_t* branch_in,
    const bf16_t* rda_in_proj,
    bf16_t* rda_out) {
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
    linear_->linear_bf16_f32(branch_in, r.b_w_proj, rda_bw_buf_.data(), 1);

    float* conv_base = conv_states_.data() + static_cast<size_t>(lw.rda_state_idx) * (3 * proj * 3);
    run_short_conv_step(q_raw, r.q_conv1d, conv_base, rda_q_buf_.data());
    run_short_conv_step(k_raw, r.k_conv1d, conv_base + proj * 3, rda_k_buf_.data());
    run_short_conv_step(v_raw, r.v_conv1d, conv_base + 2 * proj * 3, rda_v_buf_.data());

    float* state_base = rda_states_.data() + static_cast<size_t>(lw.rda_state_idx) * (n_heads * hd * hd);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    pool_.parallel_for(n_heads, 4, [&](size_t h_begin, size_t h_end) {
        for (size_t h = h_begin; h < h_end; ++h) {
            const size_t h_off = h * hd;

            // L2 norm in FP32 (eps=1e-6), round to BF16, then scale q
            double q_sq = 0.0, k_sq = 0.0;
            float q_tmp[128], k_tmp[128];
            for (size_t d = 0; d < hd; ++d) {
                const float qv = bf16_to_f32(rda_q_buf_[h_off + d]);
                const float kv = bf16_to_f32(rda_k_buf_[h_off + d]);
                q_tmp[d] = qv;
                k_tmp[d] = kv;
                q_sq += static_cast<double>(qv) * static_cast<double>(qv);
                k_sq += static_cast<double>(kv) * static_cast<double>(kv);
            }
            const float inv_q = 1.0f / std::sqrt(static_cast<float>(q_sq) + 1e-6f);
            const float inv_k = 1.0f / std::sqrt(static_cast<float>(k_sq) + 1e-6f);

            float q_vec[128], k_vec[128];
            for (size_t d = 0; d < hd; ++d) {
                q_vec[d] = bf16_to_f32(f32_to_bf16_rne(q_tmp[d] * inv_q)) * q_scale;
                k_vec[d] = bf16_to_f32(f32_to_bf16_rne(k_tmp[d] * inv_k));
            }

            // Dual gates & value rescaling
            const float beta_raw = rda_bw_buf_[h];
            const float rda_delta = rda_bw_buf_[n_heads + h];
            const float beta = bf16_to_f32(f32_to_bf16_rne(sigmoid_f32(beta_raw)));
            const float ratio = std::exp(logsigmoid_f32(beta_raw + rda_delta) - logsigmoid_f32(beta_raw));

            float v_vec[128];
            for (size_t d = 0; d < hd; ++d) {
                v_vec[d] = bf16_to_f32(f32_to_bf16_rne(bf16_to_f32(rda_v_buf_[h_off + d]) * ratio));
            }

            // Per-channel decay exp(log_alpha) along K
            const float exp_a = std::exp(r.A_log[h]);
            float alpha_vec[128];
            for (size_t d = 0; d < hd; ++d) {
                const float scaled = exp_a * (rda_decay_buf_[h_off + d] + r.dt_bias[h_off + d]);
                const float log_alpha = cfg_.rda_gate_lower_bound * sigmoid_f32(scaled);
                alpha_vec[d] = std::exp(log_alpha);
            }

            // Recurrent delta update over S[V, K]
            float* S = state_base + h * (hd * hd);
            float out_h[128];
            for (size_t v_idx = 0; v_idx < hd; ++v_idx) {
                float* s_row = S + v_idx * hd;
                float pred = 0.0f;
                for (size_t k_idx = 0; k_idx < hd; ++k_idx) {
                    const float decayed = s_row[k_idx] * alpha_vec[k_idx];
                    s_row[k_idx] = decayed;
                    pred += decayed * k_vec[k_idx];
                }
                const float err = v_vec[v_idx] - pred;
                const float b_err = beta * err;
                float o_val = 0.0f;
                for (size_t k_idx = 0; k_idx < hd; ++k_idx) {
                    const float updated = s_row[k_idx] + b_err * k_vec[k_idx];
                    s_row[k_idx] = updated;
                    o_val += updated * q_vec[k_idx];
                }
                // Match torch_recurrent_rda return dtype rounding before o_norm
                out_h[v_idx] = bf16_to_f32(f32_to_bf16_rne(o_val));
            }

            // Per-head RMSNorm + sigmoid output gate in FP32, single BF16 rounding
            float normed[128];
            rms_norm_f32_to_f32(out_h, r.o_norm.data, normed, hd, cfg_.rms_norm_eps);
            for (size_t d = 0; d < hd; ++d) {
                const float g = sigmoid_f32(bf16_to_f32(g_raw[h_off + d]));
                rda_out[h_off + d] = f32_to_bf16_rne(normed[d] * g);
            }
        }
    });
}

void RaonModel::run_rda_step(
    size_t layer_idx,
    const bf16_t* branch_in,
    bf16_t* branch_out) {
    const auto& r = layers_[layer_idx].rda;
    linear_->linear_q4k(branch_in, r.qkvgf_a_proj, rda_in_proj_buf_.data(), 1);
    run_rda_core_step(layer_idx, branch_in, rda_in_proj_buf_.data(), rda_out_buf_.data());
    linear_->linear_q4k(rda_out_buf_.data(), r.o_proj, branch_out, 1);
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
}

void RaonModel::run_mla_attn_step(
    size_t layer_idx,
    size_t kv_len,
    const bf16_t* q_buf,
    const bf16_t* g_raw,
    bf16_t* ctx_out) {
    const auto& lw = layers_[layer_idx];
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

    pool_.parallel_for(n_heads, 8, [&](size_t h_begin, size_t h_end) {
        std::vector<float> scores(kv_len);
        float q_abs[512];
        float q_pe_f[64];
        float attn_lat[512];

        for (size_t h = h_begin; h < h_end; ++h) {
            const bf16_t* qh = q_buf + h * q_hd;
            for (size_t i = 0; i < qk_pe; ++i) {
                q_pe_f[i] = bf16_to_f32(qh[qk_nope + i]);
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
                    const float coeff = qd * uk_row_s[g];
                    const int8_t* qg = uk_row_q + g * kQ4nxGroup;
                    float* dst_g = q_abs + g * kQ4nxGroup;
                    for (size_t i = 0; i < kQ4nxGroup; ++i) {
                        dst_g[i] += coeff * static_cast<float>(qg[i]);
                    }
                }
            }

            // Causal attention scores over latent KV cache
            float max_score = -INFINITY;
            for (size_t t = 0; t < kv_len; ++t) {
                const bf16_t* slot = cache_base + t * latent_width;
                float dot = 0.0f;
                for (size_t r = 0; r < kv_lora; ++r) {
                    dot += q_abs[r] * bf16_to_f32(slot[r]);
                }
                for (size_t p = 0; p < qk_pe; ++p) {
                    dot += q_pe_f[p] * bf16_to_f32(slot[kv_lora + p]);
                }
                const float s = dot * softmax_scale;
                scores[t] = s;
                if (s > max_score) max_score = s;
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
                const float p = bf16_to_f32(f32_to_bf16_rne(scores[t]));
                const bf16_t* slot = cache_base + t * latent_width;
                for (size_t r = 0; r < kv_lora; ++r) {
                    attn_lat[r] += p * bf16_to_f32(slot[r]);
                }
            }

            // Project latent context back to head output: ctx[d] = sum_r W_UV[h, d, r] * attn_lat[r]
            const int8_t* uv_q = m.w_uv.q + h * (v_dim * kv_lora);
            const float* uv_s = m.w_uv.scale + h * (v_dim * uv_groups);
            bf16_t* dst_ctx = ctx_out + h * v_dim;
            const bf16_t* gh = g_raw + h * v_dim;
            for (size_t d = 0; d < v_dim; ++d) {
                const int8_t* uv_row_q = uv_q + d * kv_lora;
                const float* uv_row_s = uv_s + d * uv_groups;
                float val = 0.0f;
                for (size_t g = 0; g < uv_groups; ++g) {
                    const int8_t* qg = uv_row_q + g * kQ4nxGroup;
                    const float* ag = attn_lat + g * kQ4nxGroup;
                    float sub = 0.0f;
                    for (size_t i = 0; i < kQ4nxGroup; ++i) {
                        sub += static_cast<float>(qg[i]) * ag[i];
                    }
                    val += sub * uv_row_s[g];
                }
                const bf16_t ctx_bf16 = f32_to_bf16_rne(val);
                const bf16_t gate_bf16 = f32_to_bf16_rne(sigmoid_f32(bf16_to_f32(gh[d])));
                dst_ctx[d] = f32_to_bf16_rne(bf16_to_f32(ctx_bf16) * bf16_to_f32(gate_bf16));
            }
        }
    });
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

void RaonModel::run_ple_gate(
    size_t layer_idx,
    const float* per_layer_vec,
    bf16_t* stream_bf16) {
    const auto& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;             // 1536
    const size_t ple = cfg_.per_layer_embedding_dim;  // 256

    std::vector<float> mean_f32(H);
    const bf16_t* s0 = stream_bf16;
    const bf16_t* s1 = stream_bf16 + H;
    const bf16_t* s2 = stream_bf16 + 2 * H;
    const bf16_t* s3 = stream_bf16 + 3 * H;
    for (size_t d = 0; d < H; ++d) {
        const float m = 0.25f * (bf16_to_f32(s0[d]) + bf16_to_f32(s1[d]) +
                                 bf16_to_f32(s2[d]) + bf16_to_f32(s3[d]));
        mean_f32[d] = bf16_to_f32(f32_to_bf16_rne(m));
    }

    std::vector<float> gated(ple);
    linear_->linear_q8_rowmajor_f32(mean_f32.data(), lw.ple_gate, gated.data(), 1);
    for (size_t k = 0; k < ple; ++k) {
        gated[k] = bf16_to_f32(f32_to_bf16_rne(gelu_tanh_f32(gated[k]) * per_layer_vec[k]));
    }

    std::vector<float> delta_raw(H);
    linear_->linear_q8_rowmajor_f32(gated.data(), lw.ple_proj, delta_raw.data(), 1);

    std::vector<bf16_t> delta_bf16(H);
    rms_norm_f32_to_bf16(delta_raw.data(), lw.ple_out_norm.data, delta_bf16.data(), H, cfg_.rms_norm_eps);

    for (size_t d = 0; d < H; ++d) {
        const float dv = bf16_to_f32(delta_bf16[d]);
        for (size_t s = 0; s < 4; ++s) {
            stream_bf16[s * H + d] = f32_to_bf16_rne(bf16_to_f32(stream_bf16[s * H + d]) + dv);
        }
    }
}

void RaonModel::compute_ple_token(
    int32_t token_id,
    const bf16_t* ple_proj_tok,
    float* per_layer_out) {
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    decode_q8_row(ple_table_, token_id, per_layer_out);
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

const bf16_t* RaonModel::compute_final_logits(
    const bf16_t* stream_bf16,
    const LayerTraceCallback& trace) {
    const size_t H = cfg_.hidden_size;
    for (size_t d = 0; d < H; ++d) {
        const float m = 0.25f * (bf16_to_f32(stream_bf16[d]) + bf16_to_f32(stream_bf16[H + d]) +
                                 bf16_to_f32(stream_bf16[2 * H + d]) + bf16_to_f32(stream_bf16[3 * H + d]));
        branch_in_buf_[d] = f32_to_bf16_rne(m);
    }
    rms_norm_bf16_to_bf16(branch_in_buf_.data(), final_norm_.data, branch_out_buf_.data(), H, cfg_.rms_norm_eps);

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

const bf16_t* RaonModel::step_token(int32_t token_id, bool emit_logits, const LayerTraceCallback& trace) {
    if (static_cast<uint32_t>(current_ctx_len_) >= max_ctx_len_) {
        throw std::runtime_error("Context length exceeded max_context_length");
    }

    const size_t H = cfg_.hidden_size;
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const size_t I = cfg_.intermediate_size;

    // 1. Embedding lookup
    decode_q8_row_to_bf16(embed_tokens_, token_id, embed_buf_.data());
    if (trace) {
        std::vector<float> tmp(H);
        for (size_t i = 0; i < H; ++i) tmp[i] = bf16_to_f32(embed_buf_[i]);
        trace("embed_tokens", tmp.data(), H);
    }

    // 2. Per-layer inputs: (RMSNorm(W_mp @ embed) + sqrt(256)*table[id]) / sqrt(2)
    linear_->linear_q4k(embed_buf_.data(), ple_emb_proj_, ple_proj_buf_.data(), 1);
    compute_ple_token(token_id, ple_proj_buf_.data(), ple_per_layer_buf_.data());
    if (trace) {
        trace("per_layer_inputs", ple_per_layer_buf_.data(), L_tot * ple);
    }

    // 3. Expand to 4 residual streams
    for (size_t s = 0; s < cfg_.raon_mhc_streams; ++s) {
        std::memcpy(stream_buf_.data() + s * H, embed_buf_.data(), H * sizeof(bf16_t));
    }

    float h_pre[4], h_post[4], h_res[16];
    for (size_t L = 0; L < L_tot; ++L) {
        const auto& lw = layers_[L];

        // Attention Raon-mHC site
        run_mhc_route(stream_buf_.data(), lw.attn_mhc, h_pre, h_post, h_res);
        run_mhc_aggregate(stream_buf_.data(), h_pre, branch_in_buf_.data());
        rms_norm_bf16_to_bf16(branch_in_buf_.data(), lw.input_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);
        if (lw.is_rda) {
            run_rda_step(L, branch_in_buf_.data(), branch_out_buf_.data());
        } else {
            run_mla_step(L, branch_in_buf_.data(), branch_out_buf_.data());
        }
        run_mhc_mix(stream_buf_.data(), branch_out_buf_.data(), h_post, h_res, stream_next_buf_.data());
        stream_buf_.swap(stream_next_buf_);

        // MLP Raon-mHC site
        run_mhc_route(stream_buf_.data(), lw.mlp_mhc, h_pre, h_post, h_res);
        run_mhc_aggregate(stream_buf_.data(), h_pre, branch_in_buf_.data());
        rms_norm_bf16_to_bf16(branch_in_buf_.data(), lw.post_attn_norm.data, branch_in_buf_.data(), H, cfg_.rms_norm_eps);

        linear_->linear_q4k(branch_in_buf_.data(), lw.mlp_gate_up, mlp_gate_up_buf_.data(), 1);
        for (size_t i = 0; i < I; ++i) {
            const float g = silu_f32(bf16_to_f32(mlp_gate_up_buf_[i]));
            const float u = bf16_to_f32(mlp_gate_up_buf_[I + i]);
            mlp_act_buf_[i] = f32_to_bf16_rne(g * u);
        }
        linear_->linear_q4k(mlp_act_buf_.data(), lw.mlp_down, branch_out_buf_.data(), 1);

        run_mhc_mix(stream_buf_.data(), branch_out_buf_.data(), h_post, h_res, stream_next_buf_.data());
        stream_buf_.swap(stream_next_buf_);

        // Layer-level PLE input gate (after MLP mHC mix)
        run_ple_gate(L, ple_per_layer_buf_.data() + L * ple, stream_buf_.data());

        if (trace && (L == 0 || L == 3 || L == 11 || L == 23)) {
            std::vector<float> tmp(cfg_.raon_mhc_streams * H);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32(stream_buf_[i]);
            const std::string tag = L == 0 ? "layer_0_rda" : ("layer_" + std::to_string(L) + "_mla");
            trace(tag, tmp.data(), tmp.size());
        }
    }

    ++current_ctx_len_;

    if (!emit_logits) {
        return nullptr;
    }

    return compute_final_logits(stream_buf_.data(), trace);
}

const bf16_t* RaonModel::prefill(
    const int32_t* tokens, size_t count, const LayerTraceCallback& trace) {
    if (count == 0) {
        throw std::invalid_argument("prefill() requires at least 1 token");
    }
    if (static_cast<uint64_t>(current_ctx_len_) + count > max_ctx_len_) {
        throw std::runtime_error("Context length exceeded max_context_length");
    }
    if (count == 1) {
        return step_token(tokens[0], true, trace);
    }

    constexpr size_t kChunkTokens = 512;
    const size_t H = cfg_.hidden_size;
    const size_t L_tot = cfg_.num_hidden_layers;
    const size_t ple = cfg_.per_layer_embedding_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t S = cfg_.raon_mhc_streams;  // 4
    const size_t rda_proj = cfg_.rda_num_heads * cfg_.rda_head_dim;  // 2048
    const size_t rda_in_dim = 4 * rda_proj + cfg_.rda_decay_rank;   // 8320
    const size_t q_lora = cfg_.q_lora_rank;
    const size_t kv_lora = cfg_.kv_lora_rank;
    const size_t qk_pe = cfg_.qk_rope_head_dim;
    const size_t mla_in_dim = mla_in_proj_buf_.size();                                                 // 5248 (includes 64-row Q4NX alignment pad)
    const size_t mla_q_dim = cfg_.num_attention_heads * (cfg_.qk_nope_head_dim + qk_pe);               // 6144
    const size_t mla_ctx_dim = cfg_.num_attention_heads * cfg_.v_head_dim;                              // 4096
    const size_t mla_g_off = q_lora + kv_lora + qk_pe;

    const size_t first_chunk = std::min(kChunkTokens, count);
    std::vector<bf16_t> embed_batch(first_chunk * H);
    std::vector<bf16_t> ple_proj_batch(first_chunk * L_tot * ple);
    std::vector<float> ple_per_layer_batch(first_chunk * L_tot * ple);
    std::vector<bf16_t> stream_batch(first_chunk * S * H);
    std::vector<bf16_t> stream_next_batch(first_chunk * S * H);
    std::vector<bf16_t> branch_in_batch(first_chunk * H);
    std::vector<bf16_t> branch_out_batch(first_chunk * H);
    std::vector<bf16_t> rda_in_batch(first_chunk * rda_in_dim);
    std::vector<bf16_t> rda_out_batch(first_chunk * rda_proj);
    std::vector<bf16_t> mla_in_batch(first_chunk * mla_in_dim);
    std::vector<bf16_t> mla_q_lat_batch(first_chunk * q_lora);
    std::vector<bf16_t> mla_q_batch(first_chunk * mla_q_dim);
    std::vector<bf16_t> mla_ctx_batch(first_chunk * mla_ctx_dim);
    std::vector<bf16_t> mlp_gate_up_batch(first_chunk * 2 * I);
    std::vector<bf16_t> mlp_act_batch(first_chunk * I);
    std::vector<float> h_pre_batch(first_chunk * 4);
    std::vector<float> h_post_batch(first_chunk * 4);
    std::vector<float> h_res_batch(first_chunk * 16);

    const bf16_t* final_logits = nullptr;

    for (size_t pos = 0; pos < count; pos += kChunkTokens) {
        const size_t T = std::min(kChunkTokens, count - pos);
        const bool is_last_chunk = (pos + T == count);
        const size_t ctx_start = static_cast<size_t>(current_ctx_len_);

        // 1. Embeddings + batched PLE projection
        for (size_t t = 0; t < T; ++t) {
            decode_q8_row_to_bf16(embed_tokens_, tokens[pos + t], embed_batch.data() + t * H);
        }
        if (trace && is_last_chunk) {
            const bf16_t* last_emb = embed_batch.data() + (T - 1) * H;
            std::vector<float> tmp(H);
            for (size_t i = 0; i < H; ++i) tmp[i] = bf16_to_f32(last_emb[i]);
            trace("embed_tokens", tmp.data(), H);
        }

        linear_->linear_q4k(embed_batch.data(), ple_emb_proj_, ple_proj_batch.data(), T);
        for (size_t t = 0; t < T; ++t) {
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
        if (trace && is_last_chunk) {
            trace("per_layer_inputs", ple_per_layer_batch.data() + (T - 1) * (L_tot * ple), L_tot * ple);
        }

        // 2. Layer-by-layer batched forward
        for (size_t L = 0; L < L_tot; ++L) {
            const auto& lw = layers_[L];

            // Attention mHC route + aggregate + input RMSNorm
            for (size_t t = 0; t < T; ++t) {
                const bf16_t* st = stream_batch.data() + t * (S * H);
                float* hpre = h_pre_batch.data() + t * 4;
                run_mhc_route(st, lw.attn_mhc, hpre, h_post_batch.data() + t * 4, h_res_batch.data() + t * 16);
                run_mhc_aggregate(st, hpre, branch_in_batch.data() + t * H);
                rms_norm_bf16_to_bf16(
                    branch_in_batch.data() + t * H, lw.input_norm.data,
                    branch_in_batch.data() + t * H, H, cfg_.rms_norm_eps);
            }

            if (lw.is_rda) {
                linear_->linear_q4k(branch_in_batch.data(), lw.rda.qkvgf_a_proj, rda_in_batch.data(), T);
                for (size_t t = 0; t < T; ++t) {
                    run_rda_core_step(
                        L,
                        branch_in_batch.data() + t * H,
                        rda_in_batch.data() + t * rda_in_dim,
                        rda_out_batch.data() + t * rda_proj);
                }
                linear_->linear_q4k(rda_out_batch.data(), lw.rda.o_proj, branch_out_batch.data(), T);
            } else {
                linear_->linear_q4k(branch_in_batch.data(), lw.mla.qkv_a_g_proj, mla_in_batch.data(), T);
                for (size_t t = 0; t < T; ++t) {
                    prepare_mla_q_and_kv(
                        lw, ctx_start + t,
                        mla_in_batch.data() + t * mla_in_dim,
                        mla_q_lat_batch.data() + t * q_lora);
                }
                linear_->linear_q4k(mla_q_lat_batch.data(), lw.mla.q_b_proj, mla_q_batch.data(), T);
                for (size_t t = 0; t < T; ++t) {
                    run_mla_attn_step(
                        L,
                        ctx_start + t + 1,
                        mla_q_batch.data() + t * mla_q_dim,
                        mla_in_batch.data() + t * mla_in_dim + mla_g_off,
                        mla_ctx_batch.data() + t * mla_ctx_dim);
                }
                linear_->linear_q4k(mla_ctx_batch.data(), lw.mla.o_proj, branch_out_batch.data(), T);
            }

            // Attention mHC mix + MLP mHC route + aggregate + post_attn RMSNorm
            for (size_t t = 0; t < T; ++t) {
                run_mhc_mix(
                    stream_batch.data() + t * (S * H),
                    branch_out_batch.data() + t * H,
                    h_post_batch.data() + t * 4,
                    h_res_batch.data() + t * 16,
                    stream_next_batch.data() + t * (S * H));
                const bf16_t* st = stream_next_batch.data() + t * (S * H);
                float* hpre = h_pre_batch.data() + t * 4;
                run_mhc_route(st, lw.mlp_mhc, hpre, h_post_batch.data() + t * 4, h_res_batch.data() + t * 16);
                run_mhc_aggregate(st, hpre, branch_in_batch.data() + t * H);
                rms_norm_bf16_to_bf16(
                    branch_in_batch.data() + t * H, lw.post_attn_norm.data,
                    branch_in_batch.data() + t * H, H, cfg_.rms_norm_eps);
            }
            stream_batch.swap(stream_next_batch);

            // Batched MLP Gate+Up -> SwiGLU -> Batched MLP Down
            linear_->linear_q4k(branch_in_batch.data(), lw.mlp_gate_up, mlp_gate_up_batch.data(), T);
            for (size_t t = 0; t < T; ++t) {
                const bf16_t* gu = mlp_gate_up_batch.data() + t * (2 * I);
                bf16_t* act = mlp_act_batch.data() + t * I;
                for (size_t i = 0; i < I; ++i) {
                    const float g = silu_f32(bf16_to_f32(gu[i]));
                    const float u = bf16_to_f32(gu[I + i]);
                    act[i] = f32_to_bf16_rne(g * u);
                }
            }
            linear_->linear_q4k(mlp_act_batch.data(), lw.mlp_down, branch_out_batch.data(), T);

            // MLP mHC mix + PLE gate
            for (size_t t = 0; t < T; ++t) {
                bf16_t* next_st = stream_next_batch.data() + t * (S * H);
                run_mhc_mix(
                    stream_batch.data() + t * (S * H),
                    branch_out_batch.data() + t * H,
                    h_post_batch.data() + t * 4,
                    h_res_batch.data() + t * 16,
                    next_st);
                run_ple_gate(L, ple_per_layer_batch.data() + (t * L_tot + L) * ple, next_st);
            }
            stream_batch.swap(stream_next_batch);

            if (trace && is_last_chunk && (L == 0 || L == 3 || L == 11 || L == 23)) {
                const bf16_t* last_st = stream_batch.data() + (T - 1) * (S * H);
                std::vector<float> tmp(S * H);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = bf16_to_f32(last_st[i]);
                const std::string tag = L == 0 ? "layer_0_rda" : ("layer_" + std::to_string(L) + "_mla");
                trace(tag, tmp.data(), tmp.size());
            }
        }

        current_ctx_len_ += static_cast<int32_t>(T);

        if (is_last_chunk) {
            final_logits = compute_final_logits(stream_batch.data() + (T - 1) * (S * H), trace);
        }
    }
    return final_logits;
}

const bf16_t* RaonModel::forward(int32_t token, const LayerTraceCallback& trace) {
    return step_token(token, true, trace);
}

}  // namespace raon
