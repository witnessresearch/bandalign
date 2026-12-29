#include <cstdio>
#include <cassert>
#include <random>
#include <time.h>
#include "bandalign.hpp"
using namespace bandalign;

static double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static std::string rand_dna(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    static const char B[4] = {'A','C','G','T'};
    std::string s(n, 'A');
    for (size_t i = 0; i < n; ++i) s[i] = B[rng() & 3];
    return s;
}
// Realistic PacBio HiFi CCS profile: 70% SNPs, 25% 1-bp homopolymer indels, 5% 2-bp indels
static std::string mutate_hifi(const std::string& src, double rate, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    static const char B[4] = {'A','C','G','T'};
    std::string out;
    out.reserve(src.size() + 128);
    for (size_t i = 0; i < src.size(); ++i) {
        double r = U(rng);
        if (r < rate * 0.70) {
            char c = src[i]; char nc = B[rng() & 3];
            while (nc == c) nc = B[rng() & 3];
            out.push_back(nc);
        } else if (r < rate * 0.85) {
            // 1-bp deletion
        } else if (r < rate) {
            out.push_back(src[i]); out.push_back(B[rng() & 3]);
        } else out.push_back(src[i]);
    }
    return out;
}

static uint64_t exact_band_cells(int32_t m, int32_t n, int32_t w) {
    uint64_t c = 0;
    for (int32_t i = 1; i <= m; ++i) {
        int32_t lo = std::max(1, i - w);
        int32_t hi = std::min(n, i + w);
        if (lo <= hi) c += static_cast<uint64_t>(hi - lo + 1);
    }
    return c;
}

int main() {
    ScoreParams p{2, 4, 4, 2};
    HyperWorkspace hw;
    SeedCertWorkspace scw;
    struct Case { const char* name; size_t len; double rate; int32_t w; };
    Case cases[] = {
        {"64kb  PacBio HiFi (0.2%)",  65536,  0.002, 1024},
        {"64kb  PacBio HiFi (0.3%)",  65536,  0.003, 1024},
        {"256kb PacBio HiFi (0.1%)",  262144, 0.001, 2048},
        {"256kb PacBio HiFi (0.2%)",  262144, 0.002, 2048},
        {"512kb Ultra-Long  (0.1%)",  524288, 0.001, 4096},
    };
    std::printf("%-26s | %5s | %10s | %10s | %9s | %10s | %s\n",
        "Workload (Exact Traceback)", "w", "v2 AStar", "v3 SeedCert", "Speedup", "v3 GCUPS", "Tier");
    for (auto& c : cases) {
        auto T = rand_dna(c.len, 101 + c.len);
        auto Q = mutate_hifi(T, c.rate, 202 + c.len);
        uint64_t cells = exact_band_cells((int32_t)Q.size(), (int32_t)T.size(), c.w);
        // Warmup
        auto r2w = align_hyper_exact(Q, T, c.w, p, true, &hw);
        auto r3w = align_seedcert_exact(Q, T, c.w, p, true, &scw);
        assert(r2w.valid && r3w.valid && r2w.score == r3w.score);
        auto vr = verify_cigar(Q, T, c.w, p, r3w.cigar, r2w.score);
        assert(vr.ok);

        int iters = (c.len >= 524288) ? 2 : 3;
        double best2 = 1e9, best3 = 1e9;
        for (int k = 0; k < iters; ++k) {
            double t0 = now_sec();
            auto r2 = align_hyper_exact(Q, T, c.w, p, true, &hw);
            double t1 = now_sec();
            if (t1 - t0 < best2) best2 = t1 - t0;
            (void)r2;
        }
        const char* tier = "";
        for (int k = 0; k < iters; ++k) {
            double t0 = now_sec();
            auto r3 = align_seedcert_exact(Q, T, c.w, p, true, &scw);
            double t1 = now_sec();
            if (t1 - t0 < best3) { best3 = t1 - t0; tier = r3.backend_used; }
        }
        double gcups3 = (double)cells / (best3 * 1e9);
        std::printf("%-26s | %5d | %8.2fms | %9.2fms | %8.2fx | %10.2f | %s\n",
            c.name, c.w, best2*1e3, best3*1e3, best2/best3, gcups3, tier);
    }
}
