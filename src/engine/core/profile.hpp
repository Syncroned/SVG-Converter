// Aggregate in-process profiler: RAII timers accumulate total time per tag.
// Active only when GR_PROFILE is set; report printed at process exit.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace gr::prof {

// POD-only fixed slots: no allocation, no locking, no static-destruction
// ordering issues. Instrumented regions are single-threaded by design.
struct Slot {
    char tag[40];
    double ms;
    unsigned long long calls;
};
inline Slot* slots() {
    static Slot arr[96]{};
    return arr;
}
inline bool enabled() {
    static bool e = std::getenv("GR_PROFILE") != nullptr;
    return e;
}
inline void add(const char* tag, double ms) {
    Slot* arr = slots();
    for (int i = 0; i < 96; ++i) {
        if (!arr[i].tag[0] || std::strcmp(arr[i].tag, tag) == 0) {
            if (!arr[i].tag[0]) std::strncpy(arr[i].tag, tag, 39);
            arr[i].ms += ms;
            arr[i].calls += 1;
            return;
        }
    }
}
struct Timer {
    const char* tag;
    bool on;
    std::chrono::steady_clock::time_point t0;
    explicit Timer(const char* t) : tag(t), on(enabled()), t0(std::chrono::steady_clock::now()) {}
    ~Timer() {
        if (on) add(tag, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
};
inline void report() {
    if (!enabled()) return;
    for (int iter = 0; iter < 96; ++iter) {
        // simple selection sort print by descending ms
    }
    bool used[96]{};
    for (;;) {
        int best = -1;
        for (int i = 0; i < 96; ++i) {
            if (!slots()[i].tag[0] || used[i]) continue;
            if (best < 0 || slots()[i].ms > slots()[best].ms) best = i;
        }
        if (best < 0) break;
        used[best] = true;
        std::fprintf(stderr, "[prof] %-32s %10.1f ms  x%llu\n", slots()[best].tag, slots()[best].ms,
                     slots()[best].calls);
    }
}

}  // namespace gr::prof

#define GR_PROF_SCOPE(tag) gr::prof::Timer _grprof_##__LINE__(tag)
