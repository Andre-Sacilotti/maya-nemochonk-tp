// Project Maya - nemochonk
//
// Stress of nc::thread_pool with more workers than free CPUs: every batch must run every index exactly once and
// return. A late worker of batch g that claims a ticket of batch g + 1 loses a chunk and wait() spins forever.
#include "nc_threads.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char ** argv) {
    const double secs    = argc > 1 ? std::atof(argv[1]) : 5.0;
    const int    threads = argc > 2 ? std::atoi(argv[2]) : 14;
    const int    spin_us = argc > 3 ? std::atoi(argv[3]) : 50;
    std::atomic<long long> batches{0};
    std::atomic<bool>      over{false};
    std::thread dog([&] {
        long long last = -1;
        int       same = 0;
        while (!over.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            const long long b = batches.load();
            same = b == last ? same + 1 : 0;
            last = b;
            if (same >= 12) {  // 3 s without one batch
                std::printf("HANG after %lld batches\n", b);
                std::fflush(stdout);
                std::_Exit(3);
            }
        }
    });
    nc::thread_pool  pool(threads, {}, spin_us);
    std::vector<int> hits(64);
    const auto       t0 = std::chrono::steady_clock::now();
    int              rc = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs && rc == 0) {
        const int64_t n = 1 + batches.load() % 40;
        for (auto & h : hits) { h = 0; }
        pool.parallel_for(n, [&](int64_t b, int64_t e) { for (int64_t i = b; i < e; ++i) { ++hits[(size_t) i]; } }, 0);
        for (int64_t i = 0; i < n; ++i) {
            if (hits[(size_t) i] != 1) { std::printf("FAIL index %lld ran %d times\n", (long long) i, hits[(size_t) i]); rc = 1; break; }
        }
        ++batches;
    }
    over = true;
    dog.join();
    if (rc == 0) { std::printf("ok: %lld batches\n", batches.load()); }
    return rc;
}
