#include "prefix_cache.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace raon {

PrefixTreeCache::PrefixTreeCache() {
    if (const char* env_mb = std::getenv("RAON_PREFIX_CACHE_MB")) {
        char* end = nullptr;
        const double parsed_mb = std::strtod(env_mb, &end);
        if (end != env_mb && parsed_mb >= 0.0) {
            budget_bytes_ = static_cast<size_t>(parsed_mb * 1024.0 * 1024.0);
        }
    }
    if (const char* env_stride = std::getenv("RAON_PREFIX_STRIDE")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env_stride, &end, 10);
        if (end != env_stride) {
            stride_tokens_ = static_cast<size_t>(parsed);
        }
    }
    if (const char* env_min = std::getenv("RAON_PREFIX_MIN_TOKENS")) {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(env_min, &end, 10);
        if (end != env_min && parsed > 0) {
            min_tokens_ = static_cast<size_t>(parsed);
        }
    }
    init_root();
}

void PrefixTreeCache::init_root() {
    nodes_.clear();
    Node root;
    root.id = 0;
    root.parent_id = 0;
    root.total_len = 0;
    nodes_.emplace(0, std::move(root));
    used_bytes_ = 0;
    next_id_ = 1;
}

void PrefixTreeCache::set_budget_bytes(size_t bytes) {
    budget_bytes_ = bytes;
    if (budget_bytes_ == 0) {
        clear();
        return;
    }
    evict_until(budget_bytes_, 0);
}

void PrefixTreeCache::clear() {
    init_root();
}

void PrefixTreeCache::reset_stats() noexcept {
    const size_t stored = nodes_.size() > 0 ? (nodes_.size() - 1) : 0;
    stats_ = PrefixCacheStats{};
    stats_.stored_nodes = stored;
    stats_.used_bytes = used_bytes_;
    stats_.budget_bytes = budget_bytes_;
}

PrefixCacheStats PrefixTreeCache::stats() const noexcept {
    PrefixCacheStats out = stats_;
    out.stored_nodes = nodes_.size() > 0 ? (nodes_.size() - 1) : 0;
    out.used_bytes = used_bytes_;
    out.budget_bytes = budget_bytes_;
    return out;
}

size_t PrefixTreeCache::compute_node_bytes(const Node& n) noexcept {
    return n.tokens.size() * sizeof(int32_t) +
           n.conv_states.size() * sizeof(float) +
           n.rda_states.size() * sizeof(float) +
           n.mla_delta.size() * sizeof(bf16_t) +
           n.last_stream.size() * sizeof(bf16_t) +
           n.last_logits.size() * sizeof(bf16_t);
}

void PrefixTreeCache::touch_path(uint64_t node_id) noexcept {
    const uint64_t tick = ++access_tick_;
    uint64_t cur = node_id;
    while (cur != 0) {
        auto it = nodes_.find(cur);
        if (it == nodes_.end()) break;
        it->second.last_access_tick = tick;
        cur = it->second.parent_id;
    }
}

bool PrefixTreeCache::evict_until(size_t target_max_used_bytes, uint64_t protected_leaf_id) {
    if (used_bytes_ <= target_max_used_bytes) return true;

    std::unordered_set<uint64_t> protected_ids;
    protected_ids.insert(0);
    uint64_t p = protected_leaf_id;
    while (p != 0) {
        protected_ids.insert(p);
        auto it = nodes_.find(p);
        if (it == nodes_.end()) break;
        p = it->second.parent_id;
    }

    while (used_bytes_ > target_max_used_bytes) {
        uint64_t victim_id = 0;
        uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();
        for (const auto& [id, node] : nodes_) {
            if (id == 0 || !node.children.empty()) continue;
            if (protected_ids.count(id)) continue;
            if (node.last_access_tick < best_tick ||
                (node.last_access_tick == best_tick && id < victim_id)) {
                best_tick = node.last_access_tick;
                victim_id = id;
            }
        }
        if (victim_id == 0) {
            return false;
        }

        auto vit = nodes_.find(victim_id);
        const uint64_t parent_id = vit->second.parent_id;
        used_bytes_ -= vit->second.mem_bytes;
        nodes_.erase(vit);
        ++stats_.evictions;

        auto pit = nodes_.find(parent_id);
        if (pit != nodes_.end()) {
            auto& ch = pit->second.children;
            ch.erase(std::remove(ch.begin(), ch.end(), victim_id), ch.end());
        }
    }
    return true;
}

PrefixMatch PrefixTreeCache::find_longest_match(
    const int32_t* seq,
    size_t seq_len,
    size_t min_len,
    bool require_logits_or_stream_on_exact) {
    PrefixMatch best;
    if (!enabled() || seq == nullptr || seq_len == 0) {
        return best;
    }

    uint64_t cur_id = 0;
    size_t pos = 0;
    while (true) {
        auto it = nodes_.find(cur_id);
        if (it == nodes_.end()) break;
        uint64_t matched_child = 0;
        for (uint64_t cid : it->second.children) {
            const auto cit = nodes_.find(cid);
            if (cit == nodes_.end()) continue;
            const auto& c = cit->second;
            const size_t seg_len = c.tokens.size();
            if (seg_len == 0 || pos + seg_len > seq_len) continue;
            if (c.tokens[0] != seq[pos]) continue;
            if (std::memcmp(c.tokens.data(), seq + pos, seg_len * sizeof(int32_t)) == 0) {
                matched_child = cid;
                pos += seg_len;
                const bool exact_end = (pos == seq_len);
                const bool can_serve_exact = c.has_logits || !c.last_stream.empty();
                if (pos >= min_len && !(require_logits_or_stream_on_exact && exact_end && !can_serve_exact)) {
                    best.node_id = cid;
                    best.matched_len = pos;
                    best.has_logits = c.has_logits;
                }
                break;
            }
        }
        if (matched_child == 0) break;
        cur_id = matched_child;
    }

    if (best.node_id != 0) {
        touch_path(best.node_id);
    }
    return best;
}

bool PrefixTreeCache::insert(
    const int32_t* seq,
    size_t total_len,
    const std::vector<float>& conv_states,
    const std::vector<float>& rda_states,
    const std::vector<std::vector<bf16_t>>& mla_latent_cache,
    size_t mla_latent_width,
    const bf16_t* last_stream,
    size_t stream_elems,
    const bf16_t* last_logits,
    size_t vocab_size) {
    if (!enabled() || seq == nullptr || total_len < min_tokens_) {
        return false;
    }

    // Walk down existing tree as far as possible.
    uint64_t parent_id = 0;
    size_t pos = 0;
    while (true) {
        auto it = nodes_.find(parent_id);
        if (it == nodes_.end()) break;
        uint64_t next_child = 0;
        for (uint64_t cid : it->second.children) {
            const auto cit = nodes_.find(cid);
            if (cit == nodes_.end()) continue;
            const auto& c = cit->second;
            const size_t seg_len = c.tokens.size();
            if (seg_len == 0 || pos + seg_len > total_len) continue;
            if (c.tokens[0] != seq[pos]) continue;
            if (std::memcmp(c.tokens.data(), seq + pos, seg_len * sizeof(int32_t)) == 0) {
                next_child = cid;
                pos += seg_len;
                break;
            }
        }
        if (next_child == 0) break;
        parent_id = next_child;
    }

    // Exact node already cached: optionally attach logits/stream if missing.
    if (pos == total_len && parent_id != 0) {
        touch_path(parent_id);
        auto pit = nodes_.find(parent_id);
        if (pit != nodes_.end()) {
            auto& pnode = pit->second;
            if (last_stream != nullptr && stream_elems > 0 && pnode.last_stream.empty()) {
                const size_t add_bytes = stream_elems * sizeof(bf16_t);
                if (add_bytes <= budget_bytes_ && evict_until(budget_bytes_ - add_bytes, parent_id)) {
                    pnode.last_stream.assign(last_stream, last_stream + stream_elems);
                    pnode.mem_bytes += add_bytes;
                    used_bytes_ += add_bytes;
                }
            }
            if (!pnode.has_logits && last_logits != nullptr && vocab_size > 0) {
                const size_t add_bytes = vocab_size * sizeof(bf16_t);
                if (add_bytes <= budget_bytes_ && evict_until(budget_bytes_ - add_bytes, parent_id)) {
                    pnode.last_logits.assign(last_logits, last_logits + vocab_size);
                    pnode.has_logits = true;
                    pnode.mem_bytes += add_bytes;
                    used_bytes_ += add_bytes;
                }
            }
        }
        return true;
    }

    const size_t delta_len = total_len - pos;
    const size_t num_mla = mla_latent_cache.size();

    Node node;
    node.id = next_id_++;
    node.parent_id = parent_id;
    node.total_len = total_len;
    node.tokens.assign(seq + pos, seq + total_len);
    node.conv_states = conv_states;
    node.rda_states = rda_states;
    node.mla_delta.resize(num_mla * delta_len * mla_latent_width);
    for (size_t l = 0; l < num_mla; ++l) {
        const bf16_t* src = mla_latent_cache[l].data() + pos * mla_latent_width;
        bf16_t* dst = node.mla_delta.data() + l * delta_len * mla_latent_width;
        std::memcpy(dst, src, delta_len * mla_latent_width * sizeof(bf16_t));
    }
    if (last_stream != nullptr && stream_elems > 0) {
        node.last_stream.assign(last_stream, last_stream + stream_elems);
    }
    if (last_logits != nullptr && vocab_size > 0) {
        node.last_logits.assign(last_logits, last_logits + vocab_size);
        node.has_logits = true;
    }
    node.mem_bytes = compute_node_bytes(node);

    if (node.mem_bytes > budget_bytes_) {
        return false;
    }
    if (!evict_until(budget_bytes_ - node.mem_bytes, parent_id)) {
        return false;
    }

    // Reparent any existing child under parent_id whose token slice strictly extends new node's delta.
    auto pit = nodes_.find(parent_id);
    if (pit == nodes_.end()) {
        return false;
    }
    auto& parent_children = pit->second.children;
    for (size_t idx = 0; idx < parent_children.size();) {
        const uint64_t cid = parent_children[idx];
        auto cit = nodes_.find(cid);
        if (cit == nodes_.end()) {
            parent_children.erase(parent_children.begin() + idx);
            continue;
        }
        auto& c = cit->second;
        if (c.tokens.size() > delta_len &&
            std::memcmp(c.tokens.data(), node.tokens.data(), delta_len * sizeof(int32_t)) == 0) {
            const size_t old_delta = c.tokens.size();
            const size_t new_delta = old_delta - delta_len;
            c.tokens.erase(c.tokens.begin(), c.tokens.begin() + delta_len);
            std::vector<bf16_t> trimmed_mla(num_mla * new_delta * mla_latent_width);
            for (size_t l = 0; l < num_mla; ++l) {
                const bf16_t* src = c.mla_delta.data() + (l * old_delta + delta_len) * mla_latent_width;
                bf16_t* dst = trimmed_mla.data() + l * new_delta * mla_latent_width;
                std::memcpy(dst, src, new_delta * mla_latent_width * sizeof(bf16_t));
            }
            c.mla_delta = std::move(trimmed_mla);
            const size_t new_child_bytes = compute_node_bytes(c);
            used_bytes_ -= (c.mem_bytes - new_child_bytes);
            c.mem_bytes = new_child_bytes;
            c.parent_id = node.id;
            node.children.push_back(cid);
            parent_children.erase(parent_children.begin() + idx);
        } else {
            ++idx;
        }
    }

    const uint64_t inserted_id = node.id;
    used_bytes_ += node.mem_bytes;
    parent_children.push_back(inserted_id);
    nodes_.emplace(inserted_id, std::move(node));
    touch_path(inserted_id);
    ++stats_.inserts;
    return true;
}

size_t PrefixTreeCache::restore_into(
    uint64_t node_id,
    std::vector<float>& conv_states,
    std::vector<float>& rda_states,
    std::vector<std::vector<bf16_t>>& mla_latent_cache,
    size_t mla_latent_width,
    size_t resident_prefix_len,
    bf16_t* stream_out,
    size_t stream_elems,
    bf16_t* logits_out,
    size_t vocab_size) {
    auto target_it = nodes_.find(node_id);
    if (target_it == nodes_.end() || node_id == 0) {
        return 0;
    }

    const Node& target = target_it->second;
    std::copy(target.conv_states.begin(), target.conv_states.end(), conv_states.begin());
    std::copy(target.rda_states.begin(), target.rda_states.end(), rda_states.begin());

    if (stream_out != nullptr && !target.last_stream.empty() && target.last_stream.size() == stream_elems) {
        std::memcpy(stream_out, target.last_stream.data(), stream_elems * sizeof(bf16_t));
    }
    if (logits_out != nullptr && target.has_logits && target.last_logits.size() == vocab_size) {
        std::memcpy(logits_out, target.last_logits.data(), vocab_size * sizeof(bf16_t));
    }

    // Collect ancestor chain in root -> target order for delta MLA reconstruction.
    std::vector<const Node*> chain;
    uint64_t cur = node_id;
    while (cur != 0) {
        auto it = nodes_.find(cur);
        if (it == nodes_.end()) break;
        chain.push_back(&it->second);
        cur = it->second.parent_id;
    }
    std::reverse(chain.begin(), chain.end());

    const size_t num_mla = mla_latent_cache.size();
    for (const Node* n : chain) {
        const size_t delta_len = n->tokens.size();
        const size_t seg_end = n->total_len;
        const size_t seg_start = seg_end - delta_len;
        if (seg_end <= resident_prefix_len) {
            stats_.zero_copy_mla_tokens += delta_len;
            continue;
        }
        const size_t copy_start = std::max(seg_start, resident_prefix_len);
        const size_t skipped = copy_start - seg_start;
        stats_.zero_copy_mla_tokens += skipped;
        const size_t copy_len = seg_end - copy_start;
        for (size_t l = 0; l < num_mla; ++l) {
            const bf16_t* src = n->mla_delta.data() + (l * delta_len + skipped) * mla_latent_width;
            bf16_t* dst = mla_latent_cache[l].data() + copy_start * mla_latent_width;
            std::memcpy(dst, src, copy_len * mla_latent_width * sizeof(bf16_t));
        }
    }

    touch_path(node_id);
    return target.total_len;
}

}  // namespace raon
