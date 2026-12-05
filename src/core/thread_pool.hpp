#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace raon {

/// Hardware core topology (detects hybrid P-core / E-core bitmasks on Windows).
struct CpuTopology {
    uint64_t all_mask = 0;
    uint64_t ecore_mask = 0;
    uint64_t pcore_mask = 0;
    size_t ecore_physical_count = 0;
    size_t pcore_physical_count = 0;
    bool is_hybrid = false;
};

enum class ThreadPriorityLevel {
    Normal = 0,
    BelowNormal = 1,
    Idle = 2,
};

struct ThreadPoolPolicy {
    bool game_mode = false;
    uint64_t affinity_mask = 0;
    ThreadPriorityLevel priority = ThreadPriorityLevel::Normal;
    std::string affinity_mode = "auto";
};

inline bool parse_env_truthy(const char* v) noexcept {
    if (!v || !*v) return false;
    std::string s;
    for (const char* p = v; *p; ++p) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

inline const char* priority_level_name(ThreadPriorityLevel level) noexcept {
    switch (level) {
        case ThreadPriorityLevel::BelowNormal: return "below_normal";
        case ThreadPriorityLevel::Idle: return "idle";
        case ThreadPriorityLevel::Normal:
        default: return "normal";
    }
}

/// Detect physical P-core vs E-core masks via `GetLogicalProcessorInformationEx`.
inline CpuTopology detect_cpu_topology() {
    CpuTopology topo;
#ifdef _WIN32
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return topo;

    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len)) {
        return topo;
    }

    struct CoreRec {
        uint8_t eff;
        uint64_t mask;
    };
    std::vector<CoreRec> cores;
    uint8_t min_eff = (std::numeric_limits<uint8_t>::max)();
    uint8_t max_eff = 0;

    DWORD off = 0;
    while (off < len) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Size == 0) break;
        if (info->Relationship == RelationProcessorCore &&
            info->Processor.GroupCount >= 1 &&
            info->Processor.GroupMask[0].Group == 0) {
            const uint64_t mask = static_cast<uint64_t>(info->Processor.GroupMask[0].Mask);
            const uint8_t eff = info->Processor.EfficiencyClass;
            topo.all_mask |= mask;
            min_eff = std::min(min_eff, eff);
            max_eff = std::max(max_eff, eff);
            cores.push_back({eff, mask});
        }
        off += info->Size;
    }

    if (cores.empty()) return topo;
    if (min_eff < max_eff) {
        topo.is_hybrid = true;
        for (const auto& c : cores) {
            if (c.eff == min_eff) {
                topo.ecore_mask |= c.mask;
                ++topo.ecore_physical_count;
            } else {
                topo.pcore_mask |= c.mask;
                ++topo.pcore_physical_count;
            }
        }
    } else {
        topo.pcore_mask = topo.all_mask;
        topo.pcore_physical_count = cores.size();
    }
#endif
    return topo;
}

/// Bounded worker thread pool using condition-variable blocking wait
/// (avoids OpenMP spin-wait contention with NPU submission threads),
/// with optional game-coexistence E-core pinning and lowered priority.
class FixedThreadPool {
public:
    class ScopedCallerPolicy {
    public:
        ScopedCallerPolicy() noexcept = default;
        ScopedCallerPolicy(uint64_t affinity_mask, ThreadPriorityLevel priority) noexcept {
#ifdef _WIN32
            HANDLE h = GetCurrentThread();
            if (affinity_mask != 0) {
                prev_mask_ = SetThreadAffinityMask(h, static_cast<DWORD_PTR>(affinity_mask));
            }
            if (priority != ThreadPriorityLevel::Normal) {
                prev_prio_ = GetThreadPriority(h);
                const int target_prio = (priority == ThreadPriorityLevel::Idle)
                    ? THREAD_PRIORITY_IDLE
                    : THREAD_PRIORITY_BELOW_NORMAL;
                prio_changed_ = (SetThreadPriority(h, target_prio) != 0);
            }
#else
            (void)affinity_mask;
            (void)priority;
#endif
        }

        ~ScopedCallerPolicy() {
            restore();
        }

        ScopedCallerPolicy(const ScopedCallerPolicy&) = delete;
        ScopedCallerPolicy& operator=(const ScopedCallerPolicy&) = delete;

        ScopedCallerPolicy(ScopedCallerPolicy&& other) noexcept
#ifdef _WIN32
            : prev_mask_(other.prev_mask_),
              prev_prio_(other.prev_prio_),
              prio_changed_(other.prio_changed_) {
            other.prev_mask_ = 0;
            other.prio_changed_ = false;
        }
#else
        {}
#endif

        ScopedCallerPolicy& operator=(ScopedCallerPolicy&& other) noexcept {
            if (this != &other) {
                restore();
#ifdef _WIN32
                prev_mask_ = other.prev_mask_;
                prev_prio_ = other.prev_prio_;
                prio_changed_ = other.prio_changed_;
                other.prev_mask_ = 0;
                other.prio_changed_ = false;
#endif
            }
            return *this;
        }

    private:
        void restore() noexcept {
#ifdef _WIN32
            HANDLE h = GetCurrentThread();
            if (prev_mask_ != 0) {
                SetThreadAffinityMask(h, prev_mask_);
                prev_mask_ = 0;
            }
            if (prio_changed_) {
                SetThreadPriority(h, prev_prio_);
                prio_changed_ = false;
            }
#endif
        }

#ifdef _WIN32
        DWORD_PTR prev_mask_ = 0;
        int prev_prio_ = THREAD_PRIORITY_NORMAL;
        bool prio_changed_ = false;
#endif
    };

    explicit FixedThreadPool(size_t num_threads = 0)
        : topology_(detect_cpu_topology()) {
        policy_ = resolve_policy(topology_);

        if (num_threads == 0) {
            if (const char* env = std::getenv("RAON_CPU_THREADS")) {
                const int parsed = std::atoi(env);
                if (parsed > 0) {
                    num_threads = static_cast<size_t>(parsed);
                }
            }
        }
        if (num_threads == 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            if (policy_.game_mode && topology_.is_hybrid && topology_.ecore_physical_count > 0) {
                num_threads = std::min<size_t>(4, topology_.ecore_physical_count);
            } else {
                num_threads = hw >= 4 ? 4 : (hw > 0 ? hw : 1);
            }
        }
        worker_count_ = num_threads;
        // Total participants = 1 caller + (worker_count_ - 1) background workers.
        for (size_t i = 1; i < worker_count_; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~FixedThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) {
                w.join();
            }
        }
    }

    FixedThreadPool(const FixedThreadPool&) = delete;
    FixedThreadPool& operator=(const FixedThreadPool&) = delete;

    size_t num_threads() const noexcept { return worker_count_; }
    bool game_mode() const noexcept { return policy_.game_mode; }
    uint64_t affinity_mask() const noexcept { return policy_.affinity_mask; }
    ThreadPriorityLevel priority() const noexcept { return policy_.priority; }
    const char* priority_name() const noexcept { return priority_level_name(policy_.priority); }
    const CpuTopology& topology() const noexcept { return topology_; }
    const ThreadPoolPolicy& policy() const noexcept { return policy_; }

    ScopedCallerPolicy scoped_caller_policy() const noexcept {
        return ScopedCallerPolicy(policy_.affinity_mask, policy_.priority);
    }

    template <typename Fn>
    void parallel_for(size_t total_items, size_t grain, Fn&& fn) {
        if (total_items == 0) return;
        const size_t chunks = (total_items + grain - 1) / grain;
        if (worker_count_ <= 1 || chunks <= 1) {
            fn(0, total_items);
            return;
        }

        std::function<void(size_t, size_t)> task_fn = [&](size_t b, size_t e) { fn(b, e); };
        {
            std::lock_guard<std::mutex> lock(mu_);
            task_ = &task_fn;
            total_chunks_ = chunks;
            grain_ = grain;
            total_items_ = total_items;
            next_chunk_.store(0, std::memory_order_relaxed);
            active_workers_ = workers_.size();
            ++epoch_;
        }
        cv_work_.notify_all();

        // Caller participates directly in chunk execution.
        run_chunks();

        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [this]() { return active_workers_ == 0; });
        task_ = nullptr;
    }

private:
    static ThreadPoolPolicy resolve_policy(const CpuTopology& topo) {
        ThreadPoolPolicy pol;
        if (parse_env_truthy(std::getenv("RAON_GAME_MODE"))) {
            pol.game_mode = true;
            pol.priority = ThreadPriorityLevel::BelowNormal;
            pol.affinity_mode = "ecore";
            pol.affinity_mask = topo.is_hybrid ? topo.ecore_mask : 0;
        }

        if (const char* env_aff = std::getenv("RAON_CPU_AFFINITY"); env_aff && *env_aff) {
            std::string mode;
            for (const char* p = env_aff; *p; ++p) {
                mode.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
            }
            if (mode == "auto" || mode == "none") {
                pol.affinity_mode = mode;
                pol.affinity_mask = 0;
            } else if (mode == "ecore" || mode == "ecores") {
                pol.affinity_mode = "ecore";
                pol.affinity_mask = topo.is_hybrid ? topo.ecore_mask : 0;
            } else if (mode == "pcore" || mode == "pcores") {
                pol.affinity_mode = "pcore";
                pol.affinity_mask = topo.is_hybrid ? topo.pcore_mask : 0;
            } else {
                char* end = nullptr;
                const unsigned long long parsed = std::strtoull(env_aff, &end, 0);
                if (end != env_aff) {
                    pol.affinity_mode = env_aff;
                    pol.affinity_mask = static_cast<uint64_t>(parsed);
                }
            }
        }

        if (const char* env_prio = std::getenv("RAON_CPU_PRIORITY"); env_prio && *env_prio) {
            std::string p;
            for (const char* c = env_prio; *c; ++c) {
                p.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*c))));
            }
            if (p == "below_normal" || p == "belownormal" || p == "low") {
                pol.priority = ThreadPriorityLevel::BelowNormal;
            } else if (p == "idle") {
                pol.priority = ThreadPriorityLevel::Idle;
            } else if (p == "normal") {
                pol.priority = ThreadPriorityLevel::Normal;
            }
        }
        return pol;
    }

    void apply_current_thread_policy() const noexcept {
#ifdef _WIN32
        HANDLE h = GetCurrentThread();
        if (policy_.affinity_mask != 0) {
            SetThreadAffinityMask(h, static_cast<DWORD_PTR>(policy_.affinity_mask));
        }
        if (policy_.priority == ThreadPriorityLevel::BelowNormal) {
            SetThreadPriority(h, THREAD_PRIORITY_BELOW_NORMAL);
        } else if (policy_.priority == ThreadPriorityLevel::Idle) {
            SetThreadPriority(h, THREAD_PRIORITY_IDLE);
        }
#endif
    }

    void run_chunks() {
        while (true) {
            const size_t c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
            if (c >= total_chunks_) break;
            const size_t begin = c * grain_;
            const size_t end = std::min(begin + grain_, total_items_);
            (*task_)(begin, end);
        }
    }

    void worker_loop() {
        apply_current_thread_policy();
        size_t local_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_work_.wait(lock, [&]() { return stop_ || epoch_ != local_epoch; });
                if (stop_) return;
                local_epoch = epoch_;
            }
            run_chunks();
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (--active_workers_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    CpuTopology topology_;
    ThreadPoolPolicy policy_;
    size_t worker_count_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    size_t epoch_ = 0;
    size_t active_workers_ = 0;
    std::atomic<size_t> next_chunk_{0};
    size_t total_chunks_ = 0;
    size_t grain_ = 1;
    size_t total_items_ = 0;
    const std::function<void(size_t, size_t)>* task_ = nullptr;
};

}  // namespace raon
