#pragma once

#include "bf16_math.hpp"
#include "linear_executor.hpp"
#include "prefix_cache.hpp"
#include "raon_q4nx.hpp"
#include "thread_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace raon {

struct RaonConfig {
    uint32_t hidden_size = 1536;
    uint32_t intermediate_size = 6144;
    uint32_t num_hidden_layers = 24;
    uint32_t num_attention_heads = 32;
    uint32_t vocab_size = 259840;
    uint32_t max_position_embeddings = 262144;
    float rms_norm_eps = 1e-6f;
    float mla_latent_norm_eps = 1e-6f;
    float raon_mhc_selector_eps = 1e-5f;
    float raon_mhc_post_factor = 2.0f;
    uint32_t raon_mhc_streams = 4;

    uint32_t q_lora_rank = 512;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_head_dim = 128;
    uint32_t qk_rope_head_dim = 64;
    uint32_t v_head_dim = 128;

    uint32_t rda_num_heads = 16;
    uint32_t rda_head_dim = 128;
    uint32_t rda_conv_kernel = 4;
    uint32_t rda_decay_rank = 128;
    float rda_gate_lower_bound = -5.0f;

    uint32_t per_layer_embedding_dim = 256;
    std::vector<bool> is_rda_layer;
};

using LayerTraceCallback = std::function<void(const std::string& name, const float* data, size_t count)>;

class RaonModel {
public:
    RaonModel();
    ~RaonModel();

    void load(const std::string& model_dir, uint32_t max_context_length);

    /// Replace the active linear executor (e.g., XrtNpuLinearExecutor) and
    /// pre-prepare Q4_K weights on it when the model is already loaded.
    void set_linear_executor(std::unique_ptr<ILinearExecutor> executor);
    void prepare_weights_for_executor();
    ILinearExecutor* linear_executor() noexcept { return linear_.get(); }
    const ILinearExecutor* linear_executor() const noexcept { return linear_.get(); }
    FixedThreadPool& thread_pool() noexcept { return pool_; }

    void clear_context();
    void set_context_length(int32_t context_length);
    void update_max_length(uint32_t max_length);
    int32_t get_current_context_length() const noexcept { return current_ctx_len_; }

    /// Toggle WY chunk-parallel vector-decay RDA kernel during prefill (default true).
    void set_use_wy_rda(bool enable);
    bool use_wy_rda() const noexcept { return use_wy_rda_; }

    /// Toggle NPU-expanded unabsorbed MLA attention during prefill when kv_len >= 64 (default true).
    void set_use_unabsorbed_mla(bool enable);
    bool use_unabsorbed_mla() const noexcept { return use_unabsorbed_mla_; }

    /// Automatic internal Prefix Tree Cache controls (Option A: survives clear_context()).
    void clear_prefix_cache();
    void set_prefix_cache_budget_bytes(size_t bytes);
    void set_prefix_cache_stride_tokens(size_t stride) noexcept;
    void set_prefix_cache_min_tokens(size_t min_tokens) noexcept;
    void reset_prefix_cache_stats() noexcept;
    PrefixCacheStats prefix_cache_stats() const noexcept;
    size_t prefix_cache_budget_bytes() const noexcept { return prefix_cache_.budget_bytes(); }
    size_t prefix_cache_stride_tokens() const noexcept { return prefix_cache_.stride_tokens(); }

    struct RaonProfileStats {
        size_t last_tokens = 0;
        double total_ms = 0.0;
        double embed_ple_ms = 0.0;
        double mhc_ms = 0.0;
        double rda_qkv_proj_ms = 0.0;
        double rda_core_ms = 0.0;
        double mla_proj_ms = 0.0;
        double mla_attn_ms = 0.0;
        double mlp_ms = 0.0;
        double ple_gate_ms = 0.0;
        double lm_head_ms = 0.0;
        double mtp_ms = 0.0;
        NpuTimingStats npu;
    };

    void set_profiling(bool enable) noexcept { profiling_ = enable; }
    bool is_profiling() const noexcept { return profiling_; }
    void reset_profile() noexcept;
    RaonProfileStats profile_stats() const noexcept;

    struct SpeculationStats {
        uint64_t cycles = 0;
        uint64_t hits = 0;
        uint64_t misses = 0;
        uint64_t pl_drafts = 0;
        uint64_t pl_hits = 0;
    };

    bool has_mtp() const noexcept { return has_mtp_; }
    bool is_mtp_active() const noexcept { return has_mtp_ && mtp_enabled_ && !lm_head_is_q8_; }
    void set_mtp_enabled(bool enable) noexcept { mtp_enabled_ = enable; spec_.valid = false; }
    size_t prompt_lookup_ngram() const noexcept { return pl_ngram_; }
    void set_prompt_lookup_ngram(size_t n) noexcept;
    size_t mtp_shortlist_rows() const noexcept {
        return (mtp_shortlist_enabled_ && mtp_shortlist_q4k_.data) ? mtp_shortlist_q4k_.rows : 0;
    }
    void set_mtp_shortlist_enabled(bool enable) noexcept { mtp_shortlist_enabled_ = enable; }
    bool is_in_mtp_shortlist(int32_t token_id) const noexcept;
    SpeculationStats speculation_stats() const noexcept { return spec_stats_; }
    void reset_speculation_stats() noexcept { spec_stats_ = {}; }

    /// Prefill `tokens` and return pointer to BF16 logits (`vocab_size` elements) for the last token.
    const bf16_t* prefill(const int32_t* tokens, size_t count, const LayerTraceCallback& trace = nullptr);

    /// Decode one token and return pointer to BF16 logits (`vocab_size` elements).
    const bf16_t* forward(int32_t token, const LayerTraceCallback& trace = nullptr);

    /// Run single-step MTP (layer 24) without touching target speculation state, returning argmax draft token
    /// and optionally writing BF16 logits (`vocab_size` elements) to `out_logits`.
    int32_t mtp_step_for_test(int32_t next_token, const bf16_t* prev_hidden_normed, bf16_t* out_logits = nullptr);

    /// Pointer to latest normalized target hidden state (`hidden_size` BF16 elements).
    const bf16_t* last_hidden_normed() const noexcept { return last_hidden_buf_.data(); }

    /// Save reversible state snapshot (19.27 MiB RDA+ShortConv + MLA seq_len) and return context length.
    int32_t checkpoint();

    /// Restore most recent snapshot and return restored context length.
    int32_t restore();

    const RaonConfig& config() const noexcept { return cfg_; }
    uint32_t max_context_length() const noexcept { return max_ctx_len_; }

private:
    struct MhcWeights {
        Q8RowMajorView phi;
        float alpha_pre = 1.0f;
        float alpha_post = 1.0f;
        float b_pre[4]{};
        float b_post[4]{};
        float alpha_z = 1.0f;
        float b_z[9]{};
        float eta = 0.0f;
    };

    struct RdaWeights {
        Q4KView qkvgf_a_proj;
        Q4KView o_proj;
        Q8RowMajorView f_b_proj;
        BF16View b_w_proj;
        BF16View q_conv1d;
        BF16View k_conv1d;
        BF16View v_conv1d;
        const float* A_log = nullptr;
        const float* dt_bias = nullptr;
        BF16View o_norm;
    };

    struct MlaWeights {
        Q4KView qkv_a_g_proj;
        Q4KView q_b_proj;
        Q4KView kv_b_proj;
        Q4KView o_proj;
        Q8RowMajorView w_uk;  // [32*128, 512]
        Q8RowMajorView w_uv;  // [32*128, 512]
        BF16View q_a_norm;
        BF16View kv_a_norm;
    };

    struct LayerWeights {
        bool is_rda = true;
        int mla_cache_idx = -1;
        int rda_state_idx = -1;

        BF16View input_norm;
        BF16View post_attn_norm;
        MhcWeights attn_mhc;
        MhcWeights mlp_mhc;

        Q4KView mlp_gate_up;
        Q4KView mlp_down;

        Q8RowMajorView ple_gate;
        Q8RowMajorView ple_proj;
        BF16View ple_out_norm;

        RdaWeights rda;
        MlaWeights mla;
    };

    struct StateSnapshot {
        bool valid = false;
        int32_t ctx_len = 0;
        std::vector<float> conv_states;
        std::vector<float> rda_states;
        std::vector<int32_t> active_tokens;
        std::vector<bf16_t> last_hidden;
    };

    struct MtpWeights {
        Q4KView eh_proj;
        BF16View enorm;
        BF16View hnorm;
        BF16View shared_head_norm;
        LayerWeights block;
    };

    struct SpeculationState {
        bool valid = false;
        bool used_pl = false;
        int32_t draft_token = 0;
        std::vector<bf16_t> prev_hidden;
        std::vector<bf16_t> shadow_hidden;
        std::vector<bf16_t> shadow_stream;
        std::vector<bf16_t> shadow_logits;
    };

    struct PrefillScratch {
        size_t cap_t = 0;
        std::vector<bf16_t> embed_batch;
        std::vector<bf16_t> ple_proj_batch;
        std::vector<float> ple_per_layer_batch;
        std::vector<bf16_t> stream_batch;
        std::vector<bf16_t> stream_next_batch;
        std::vector<bf16_t> branch_in_batch;
        std::vector<bf16_t> branch_out_batch;
        std::vector<bf16_t> rda_in_batch;
        std::vector<bf16_t> rda_out_batch;
        std::vector<bf16_t> mla_in_batch;
        std::vector<bf16_t> mla_q_lat_batch;
        std::vector<bf16_t> mla_q_batch;
        std::vector<bf16_t> mla_ctx_batch;
        std::vector<bf16_t> mlp_gate_up_batch;
        std::vector<bf16_t> mlp_act_batch;
        std::vector<float> mhc_flat_batch;
        std::vector<float> mhc_phi_batch;
        std::vector<float> h_pre_batch;
        std::vector<float> h_post_batch;
        std::vector<float> h_res_batch;
        std::vector<float> ple_mean_batch;
        std::vector<float> ple_gated_batch;
        std::vector<float> ple_delta_raw_batch;
        std::vector<bf16_t> kv_lat_win;
        std::vector<std::vector<bf16_t>> kv_exp_group;
    };

    void ensure_prefill_scratch(size_t max_t);

    void run_mhc_route(
        const bf16_t* stream_bf16,
        const MhcWeights& w,
        float* h_pre_out,
        float* h_post_out,
        float* h_res_out);

    void run_mhc_aggregate(
        const bf16_t* stream_bf16,
        const float* h_pre,
        bf16_t* branch_in);

    void run_mhc_mix(
        const bf16_t* stream_bf16,
        const bf16_t* branch_out,
        const float* h_post,
        const float* h_res,
        bf16_t* stream_out);

    void run_short_conv_step(
        const bf16_t* raw_x,
        const BF16View& w,
        float* conv_hist,
        bf16_t* out);

    void run_rda_core_step(
        size_t layer_idx,
        const bf16_t* branch_in,
        const bf16_t* rda_in_proj,
        bf16_t* rda_out,
        bool bw_precomputed = false);

    void run_rda_core_step_m2(
        size_t layer_idx,
        const bf16_t* branch_in_2,
        const bf16_t* rda_in_proj_2,
        bf16_t* rda_out_2,
        bool bw_precomputed = false);

    void run_rda_step(
        size_t layer_idx,
        const bf16_t* branch_in,
        bf16_t* branch_out);

    void prepare_mla_q_and_kv(
        const LayerWeights& lw,
        size_t ctx_pos,
        const bf16_t* mla_in_proj,
        bf16_t* q_lat_out);

    void run_mla_attn_step_for_layer(
        const LayerWeights& lw,
        size_t kv_len,
        const bf16_t* q_buf,
        const bf16_t* g_raw,
        bf16_t* ctx_out);

    void run_mla_attn_step(
        size_t layer_idx,
        size_t kv_len,
        const bf16_t* q_buf,
        const bf16_t* g_raw,
        bf16_t* ctx_out);

    void run_mla_step(
        size_t layer_idx,
        const bf16_t* branch_in,
        bf16_t* branch_out);

    void run_ple_gate(
        size_t layer_idx,
        const float* per_layer_vec,
        bf16_t* stream_bf16);

    void compute_normed_hidden(const bf16_t* stream_bf16, bf16_t* out_normed);
    void compute_normed_hidden_with_weight(
        const bf16_t* stream_bf16, const bf16_t* norm_weight, bf16_t* out_normed);

    void mtp_populate_kv_range(
        const bf16_t* next_embeds,
        const bf16_t* prev_hiddens,
        size_t mtp_pos_start,
        size_t count);

    void init_mtp_shortlist();
    void reset_mtp_ctx_extras() noexcept;
    void refresh_mtp_ctx_extras();
    int32_t mtp_shortlist_local_to_vocab(size_t local_idx) const noexcept;

    bool try_prompt_lookup_draft(int32_t cur_token, int32_t& out_draft) const noexcept;

    int32_t mtp_predict_next_token(
        int32_t cur_token,
        const bf16_t* prev_hidden_bf16,
        size_t mtp_pos,
        bf16_t* out_logits_opt = nullptr);

    const bf16_t* step_2_tokens(int32_t tok0, int32_t tok1, bool draft_from_pl = false);

    void run_mhc_route_batch(
        const bf16_t* stream_batch,
        size_t T,
        const MhcWeights& w,
        float* mhc_flat_batch,
        float* mhc_phi_batch,
        float* h_pre_batch,
        float* h_post_batch,
        float* h_res_batch);

    void run_mhc_agg_norm_batch(
        const bf16_t* stream_batch,
        size_t T,
        const float* h_pre_batch,
        const BF16View& norm_w,
        bf16_t* branch_in_batch);

    void run_mhc_mix_batch(
        const bf16_t* stream_batch,
        const bf16_t* branch_out_batch,
        size_t T,
        const float* h_post_batch,
        const float* h_res_batch,
        bf16_t* stream_out_batch);

    void run_rda_batch(
        size_t layer_idx,
        size_t T,
        const bf16_t* branch_in_batch,
        const bf16_t* rda_in_batch,
        bf16_t* rda_out_batch);

    void run_mla_batch(
        size_t layer_idx,
        size_t ctx_start,
        size_t T,
        const bf16_t* mla_q_batch,
        const bf16_t* mla_in_batch,
        size_t mla_in_dim,
        size_t g_offset,
        bf16_t* mla_ctx_batch);

    void run_mla_unabsorbed_batch(
        size_t layer_idx,
        size_t ctx_start,
        size_t T,
        const bf16_t* mla_q_batch,
        const bf16_t* mla_in_batch,
        size_t mla_in_dim,
        size_t g_offset,
        bf16_t* mla_ctx_batch);

    void run_ple_gate_batch(
        size_t layer_idx,
        size_t T,
        const float* ple_per_layer_batch,
        size_t L_tot,
        bf16_t* stream_batch,
        float* mean_batch,
        float* gated_batch,
        float* delta_raw_batch);

    void compute_ple_token(
        int32_t token_id,
        const bf16_t* ple_proj_tok,
        float* per_layer_out);

    void finish_ple_token(
        const bf16_t* ple_proj_tok,
        float* per_layer_out) noexcept;

    void decode_ple_row(int32_t token_id, float* out_f32) const noexcept;

    const bf16_t* compute_final_logits(
        const bf16_t* stream_bf16,
        const LayerTraceCallback& trace);

    const bf16_t* step_token(int32_t token_id, bool emit_logits, const LayerTraceCallback& trace);

    bool loaded_ = false;

    RaonConfig cfg_;
    uint32_t max_ctx_len_ = 32768;
    int32_t current_ctx_len_ = 0;

    Q4NXReader q4nx_;
    FixedThreadPool pool_;
    std::unique_ptr<ILinearExecutor> linear_;

    // Model-level weights
    Q8RowMajorView embed_tokens_;
    bool ple_table_is_q4_ = false;
    Q8RowMajorView ple_table_;
    Q4RowMajorView ple_table_q4_;
    Q4KView ple_emb_proj_;
    BF16View ple_proj_norm_;
    BF16View final_norm_;
    bool lm_head_is_q8_ = true;
    Q8NpuView lm_head_q8_;
    Q4KView lm_head_q4k_;

    std::vector<LayerWeights> layers_;

    // Hybrid KV / Recurrent states
    // 18 RDA layers: conv_states [18 * 3 * 2048 * 3], rda_states [18 * 16 * 128 * 128]
    std::vector<float> conv_states_;
    std::vector<float> rda_states_;
    // 6 MLA layers: latent_kv [6][max_ctx_len * 576] BF16 (6.75 KiB / token)
    std::vector<std::vector<bf16_t>> mla_latent_cache_;
    std::vector<size_t> mla_kv_dirty_from_;
    StateSnapshot snapshot_;
    PrefixTreeCache prefix_cache_;
    std::vector<int32_t> active_tokens_;
    std::vector<int32_t> mla_resident_tokens_;
    bool last_step_has_logits_ = false;
    PrefillScratch prefill_scratch_;

    // Reusable per-token scratch buffers
    std::vector<bf16_t> logits_buf_;
    std::vector<bf16_t> stream_buf_;
    std::vector<bf16_t> stream_next_buf_;
    std::vector<bf16_t> branch_in_buf_;
    std::vector<bf16_t> branch_out_buf_;
    std::vector<bf16_t> embed_buf_;
    std::vector<bf16_t> ple_proj_buf_;
    std::vector<float> ple_per_layer_buf_;
    std::vector<bf16_t> rda_in_proj_buf_;
    std::vector<bf16_t> rda_q_buf_;
    std::vector<bf16_t> rda_k_buf_;
    std::vector<bf16_t> rda_v_buf_;
    std::vector<bf16_t> rda_out_buf_;
    std::vector<float> rda_decay_buf_;
    std::vector<float> rda_bw_buf_;
    std::vector<bf16_t> mla_in_proj_buf_;
    std::vector<bf16_t> mla_q_lat_buf_;
    std::vector<bf16_t> mla_q_buf_;
    std::vector<bf16_t> mla_ctx_buf_;
    std::vector<bf16_t> mlp_gate_up_buf_;
    std::vector<bf16_t> mlp_act_buf_;
    std::vector<float> mhc_phi_buf_;
    std::vector<float> mhc_flat_buf_;
    std::vector<float> ple_mean_buf_;
    std::vector<float> ple_gated_buf_;
    std::vector<float> ple_delta_raw_buf_;
    std::vector<bf16_t> ple_delta_bf16_buf_;
    std::vector<bf16_t> mla_step_q_full_buf_;
    std::vector<float> mla_step_attn_lat_buf_;
    std::vector<float> mla_step_scores_buf_;
    std::vector<float> mla_shared_q_abs_buf_;
    std::vector<float> mla_shared_q_pe_buf_;
    std::vector<float> mla_shared_part_m_buf_;
    std::vector<float> mla_shared_part_l_buf_;
    std::vector<float> mla_shared_part_y_buf_;

    // MTP (layer 24) + M=2 internal 1-token lookahead state
    bool has_mtp_ = false;
    bool mtp_enabled_ = true;
    bool mtp_shortlist_enabled_ = true;
    size_t pl_ngram_ = 4;
    MtpWeights mtp_;
    std::vector<int8_t> mtp_shortlist_q4k_data_;
    Q4KView mtp_shortlist_q4k_{};
    size_t mtp_sl_band1_rows_ = 0;
    size_t mtp_sl_band2_start_ = 0;
    size_t mtp_sl_band2_rows_ = 0;
    size_t mtp_sl_special_start_ = 0;
    size_t mtp_sl_special_rows_ = 0;
    std::vector<int32_t> mtp_ctx_extra_ids_;
    std::vector<uint8_t> mtp_ctx_extra_seen_;
    size_t mtp_ctx_extra_scanned_ = 0;
    std::vector<float> conv_states_shadow_;
    std::vector<float> rda_states_shadow_;
    std::vector<bf16_t> last_hidden_buf_;
    SpeculationState spec_;
    SpeculationStats spec_stats_{};
    std::vector<bf16_t> mtp_logits_buf_;
    std::vector<bf16_t> mtp_embed_buf_;
    std::vector<bf16_t> mtp_eh_in_buf_;
    std::vector<bf16_t> mtp_stream_buf_;
    std::vector<bf16_t> mtp_stream_next_buf_;

    // M=2 decode scratch buffers (2 tokens contiguous per tensor)
    std::vector<bf16_t> m2_embed_buf_;
    std::vector<bf16_t> m2_ple_proj_buf_;
    std::vector<float> m2_ple_per_layer_buf_;
    std::vector<bf16_t> m2_stream_buf_;
    std::vector<bf16_t> m2_stream_next_buf_;
    std::vector<bf16_t> m2_branch_in_buf_;
    std::vector<bf16_t> m2_branch_out_buf_;
    std::vector<bf16_t> m2_rda_in_proj_buf_;
    std::vector<bf16_t> m2_rda_out_buf_;
    std::vector<bf16_t> m2_mla_in_proj_buf_;
    std::vector<bf16_t> m2_mla_q_lat_buf_;
    std::vector<bf16_t> m2_mla_q_buf_;
    std::vector<bf16_t> m2_mla_ctx_buf_;
    std::vector<bf16_t> m2_mlp_gate_up_buf_;
    std::vector<bf16_t> m2_mlp_act_buf_;
    std::vector<bf16_t> m2_normed_buf_;
    std::vector<float> m2_mla_attn_lat_buf_;
    std::vector<bf16_t> m2_mla_q_abs_buf_;
    std::vector<float> m2_mhc_flat_buf_;
    std::vector<float> m2_mhc_phi_buf_;
    std::vector<float> m2_rda_fa_buf_;
    std::vector<float> m2_rda_decay_buf_;
    std::vector<float> m2_rda_bw_buf_;
    std::vector<float> m2_ple_mean_buf_;
    std::vector<float> m2_ple_gated_buf_;
    std::vector<float> m2_ple_delta_raw_buf_;
    std::vector<bf16_t> mtp_kv_eh_buf_;
    std::vector<bf16_t> mtp_kv_hidden_buf_;
    std::vector<bf16_t> mtp_kv_stream_buf_;
    std::vector<bf16_t> mtp_kv_branch_buf_;
    std::vector<bf16_t> mtp_kv_mla_in_buf_;
    std::vector<float> mtp_kv_mhc_flat_;
    std::vector<float> mtp_kv_mhc_phi_;
    std::vector<float> mtp_kv_h_pre_;
    std::vector<float> mtp_kv_h_post_;
    std::vector<float> mtp_kv_h_res_;

    bool use_wy_rda_ = true;
    bool use_unabsorbed_mla_ = true;
    bool profiling_ = false;
    RaonProfileStats profile_{};
};

}  // namespace raon
