#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace raon {

/// Bounded worker thread pool using condition-variable blocking wait
/// (avoids OpenMP spin-wait contention with NPU submission threads).
class FixedThreadPool {
public:
    explicit FixedThreadPool(size_t num_threads = 0) {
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
            num_threads = hw >= 4 ? 4 : (hw > 0 ? hw : 1);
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
