// Parallel-for helper backed by a persistent thread pool: splits [0, n) into
// disjoint contiguous chunks across worker threads. Results are bit-identical
// to serial execution whenever the per-index work is independent (no shared
// accumulators). The pool workers spin briefly then sleep on a condition
// variable, so wake latency is microseconds without burning CPU while idle.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#if defined(_MSC_VER) && !defined(__clang__)
#include <immintrin.h>
#endif
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// windef.h legacy macros collide with ordinary identifiers downstream
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#endif

namespace gr {

namespace detail {

class Pool {
   public:
    // thread-local flag: set while executing inside a pool dispatch (caller or worker)
    static bool& depth_guard() {
        static thread_local bool v = false;
        return v;
    }
    static bool in_worker() { return depth_guard(); }

    int nthreads = 1;

    static Pool& instance() {
        // Intentionally leaked: workers are detached and process exit
        // terminates them. Avoids static-destruction-order issues.
        static Pool* p = new Pool();
        return *p;
    }

    // Runs fn(lo, hi) over contiguous disjoint chunks covering [0, n).
    // The calling thread participates as worker 0. Bit-identical to serial
    // execution as long as chunks write disjoint memory.
    // Reentrancy guard: the dispatch slots are single-instance, so a nested
    // run() from inside a worker (or from a thread already inside run on this
    // thread) executes inline instead - bitwise identical since chunking is
    // only a work-distribution detail.
    void run(size_t n, const std::function<void(size_t, size_t)>& fn) {
        if (in_worker()) {
            fn(0, n);
            return;
        }
        depth_guard() = true;
        struct Guard {
            ~Guard() { depth_guard() = false; }
        } guard;
        fn_ = &fn;
        n_ = n;
        done_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(m_);
            {
                std::lock_guard<std::mutex> ek(exc_m_);
                worker_exc_ = nullptr;
            }
            gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        // The caller participates as worker 0, but even if its chunk throws the
        // dispatch must be drained: workers still reference fn_, which points at
        // the caller's stack frame - returning early would leave them executing
        // a dangling reference.
        std::exception_ptr caller_exc;
        try {
            exec(0);
        } catch (...) {
            caller_exc = std::current_exception();
        }
        int need = nthreads - 1;
        while (done_.load(std::memory_order_acquire) < need) {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
            _mm_pause();
#else
            __builtin_ia32_pause();
#endif
#endif
        }
        fn_ = nullptr;
        std::exception_ptr worker_exc;
        {
            std::lock_guard<std::mutex> ek(exc_m_);
            worker_exc = worker_exc_;
            worker_exc_ = nullptr;
        }
        if (worker_exc) std::rethrow_exception(worker_exc);
        if (caller_exc) std::rethrow_exception(caller_exc);
    }

   private:
    Pool() {
        // Use physical cores, not logical: spinning workers on hyperthread
        // siblings of busy cores degrade both the spinners and the workers
        // catastrophically (measured 10x dispatch overhead at 16 vs 8
        // threads on an 8-core Ryzen).
        unsigned hw = std::thread::hardware_concurrency();
        unsigned physical = 0;
#ifdef _WIN32
        {
            DWORD len = 0;
            GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
            if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && len) {
                std::vector<char> buf(len);
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
                if (GetLogicalProcessorInformationEx(RelationProcessorCore, info, &len)) {
                    unsigned count = 0;
                    for (DWORD off = 0; off < len; off += info->Size, info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off)) {
                        if (info->Relationship == RelationProcessorCore) ++count;
                    }
                    physical = count;
                }
            }
        }
#endif
        if (!physical) physical = hw;
        nthreads = (int)std::min(physical ? physical : 1, 16u);
        if (const char* env = std::getenv("GR_THREADS")) {
            int v = std::atoi(env);
            if (v >= 1) nthreads = std::min(v, 16);
        }
        for (int t = 1; t < nthreads; ++t) {
            std::thread([this, t] { worker(t); }).detach();
        }
    }

    void exec(int t) {
        size_t n = n_;
        size_t chunk = (n + (size_t)nthreads - 1) / (size_t)nthreads;
        size_t lo = (size_t)t * chunk;
        size_t hi = std::min(n, lo + chunk);
        if (lo < hi) {
            depth_guard() = true;
            struct Guard {
                ~Guard() { depth_guard() = false; }
            } guard;
            (*fn_)(lo, hi);
        }
    }

    void worker(int t) {
        uint64_t seen = 0;
        for (;;) {
            // Spin with pause for a few milliseconds: dispatch bursts in the
            // hot loops are only microseconds apart, so workers must stay
            // hot. Falling asleep costs milliseconds of scheduling latency
            // per wake, which would erase the parallel speedup entirely.
            long long spins = 0;
            while (gen_.load(std::memory_order_acquire) == seen) {
                if (++spins < 2000000) {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_MSC_VER) && !defined(__clang__)
                    _mm_pause();
#else
                    __builtin_ia32_pause();
#endif
#endif
                } else {
                    std::unique_lock<std::mutex> lk(m_);
                    cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen; });
                    break;
                }
            }
            seen = gen_.load(std::memory_order_acquire);
            if (fn_) {
                // An exception escaping a worker thread is std::terminate; capture
                // it instead and let the dispatcher rethrow after draining.
                try {
                    exec(t);
                } catch (...) {
                    std::lock_guard<std::mutex> ek(exc_m_);
                    if (!worker_exc_) worker_exc_ = std::current_exception();
                }
            }
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    const std::function<void(size_t, size_t)>* volatile fn_ = nullptr;
    volatile size_t n_ = 0;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::mutex m_;
    std::condition_variable cv_;
    std::mutex exc_m_;
    std::exception_ptr worker_exc_;
};

}  // namespace detail

template <typename F>
inline void parallel_for(size_t n, F&& f, size_t min_parallel = 4096) {
    if (n < min_parallel) {
        f(0, n);
        return;
    }
    detail::Pool& pool = detail::Pool::instance();
    if (pool.nthreads <= 1) {
        f(0, n);
        return;
    }
    std::function<void(size_t, size_t)> fn = f;
    pool.run(n, fn);
}

}  // namespace gr
