#pragma once

#include "bf16_math.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace raon {

struct PrefixCacheStats {
    uint64_t hits = 0;
    uint64_t full_hits = 0;
    uint64_t misses = 0;
    uint64_t reused_tokens = 0;
    uint64_t zero_copy_mla_tokens = 0;
    uint64_t inserts = 0;
    uint64_t evictions = 0;
    size_t stored_nodes = 0;
    size_t used_bytes = 0;
    size_t budget_bytes = 0;
};

struct PrefixMatch {
    uint64_t node_id = 0;
    size_t matched_len = 0;
    bool has_logits = false;
};

/// Tree-structured multi-slot prefix cache for hybrid RDA + MLA models.
/// Stores O(1) RDA+ShortConv state at each tree node plus delta-only MLA latent KV
/// (`[parent.total_len .. node.total_len)`), avoiding redundant KV duplication
/// across shared World / Faction / NPC prefixes.
class PrefixTreeCache {
public:
    PrefixTreeCache();

    bool enabled() const noexcept { return budget_bytes_ > 0; }
    size_t budget_bytes() const noexcept { return budget_bytes_; }
    size_t stride_tokens() const noexcept { return stride_tokens_; }
    size_t min_tokens() const noexcept { return min_tokens_; }

    void set_budget_bytes(size_t bytes);
    void set_stride_tokens(size_t stride) noexcept { stride_tokens_ = stride; }
    void set_min_tokens(size_t min_tok) noexcept { min_tokens_ = min_tok; }

    void clear();
    void reset_stats() noexcept;

    PrefixMatch find_longest_match(
        const int32_t* seq,
        size_t seq_len,
        size_t min_len = 1,
        bool require_logits_or_stream_on_exact = true);

    bool insert(
        const int32_t* seq,
        size_t total_len,
        const std::vector<float>& conv_states,
        const std::vector<float>& rda_states,
        const std::vector<std::vector<bf16_t>>& mla_latent_cache,
        size_t mla_latent_width,
        const bf16_t* last_stream,
        size_t stream_elems,
        const bf16_t* last_logits,
        size_t vocab_size);

    /// Restore node state into active model buffers.
    /// Skips copying `[0 .. resident_prefix_len)` in `mla_latent_cache` when already resident.
    /// Returns restored token length (`node.total_len`), or 0 if node was missing.
    size_t restore_into(
        uint64_t node_id,
        std::vector<float>& conv_states,
        std::vector<float>& rda_states,
        std::vector<std::vector<bf16_t>>& mla_latent_cache,
        size_t mla_latent_width,
        size_t resident_prefix_len,
        bf16_t* stream_out,
        size_t stream_elems,
        bf16_t* logits_out,
        size_t vocab_size);

    void record_hit(size_t reused_tokens, bool full_hit) noexcept {
        ++stats_.hits;
        if (full_hit) ++stats_.full_hits;
        stats_.reused_tokens += reused_tokens;
    }

    void record_miss() noexcept { ++stats_.misses; }

    PrefixCacheStats stats() const noexcept;

private:
    struct Node {
        uint64_t id = 0;
        uint64_t parent_id = 0;
        size_t total_len = 0;
        std::vector<int32_t> tokens;
        std::vector<uint64_t> children;
        std::vector<float> conv_states;
        std::vector<float> rda_states;
        std::vector<bf16_t> mla_delta;
        std::vector<bf16_t> last_stream;
        std::vector<bf16_t> last_logits;
        bool has_logits = false;
        uint64_t last_access_tick = 0;
        size_t mem_bytes = 0;
    };

    void init_root();
    void touch_path(uint64_t node_id) noexcept;
    bool evict_until(size_t target_max_used_bytes, uint64_t protected_leaf_id);
    static size_t compute_node_bytes(const Node& n) noexcept;

    size_t budget_bytes_ = 1024ULL * 1024ULL * 1024ULL;
    size_t stride_tokens_ = 1024;
    size_t min_tokens_ = 64;

    uint64_t next_id_ = 1;
    uint64_t access_tick_ = 0;
    size_t used_bytes_ = 0;
    std::unordered_map<uint64_t, Node> nodes_;
    PrefixCacheStats stats_{};
};

}  // namespace raon
