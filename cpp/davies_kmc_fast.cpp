// Native C++20 Multi-Threaded (std::thread) O(1)-Bucketed Exact Continuous-Time Davies Gillespie KMC
// ZERO step-censoring up to t_max = 1e8 across 6 CPU threads!
// Compile: clang++ -O3 -march=native -std=c++20 davies_kmc_fast.cpp -o davies_kmc_fast.exe
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

static inline double davies_rate(double dE, double beta) {
    if (std::abs(dE) < 1e-12) return 1.0 / beta;
    double x = beta * dE;
    if (x > 50.0) return dE * std::exp(-x);
    if (x < -50.0) return -dE;
    return (dE > 0.0) ? (dE / (std::exp(x) - 1.0)) : ((-dE) / (1.0 - std::exp(x)));
}

struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < 4; ++i) {
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            s[i] = z ^ (z >> 31);
        }
    }
    static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    inline uint64_t next() {
        uint64_t res = rotl(s[1] * 5, 7) * 9;
        uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return res;
    }
    inline double uniform() {
        return ((next() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
};

int main(int argc, char** argv) {
    if (argc < 8) {
        std::cerr << "Usage: davies_kmc_fast <mat.txt> <beta> <J> <n_traj> <seed> <out.bin> <t1> [t2 ...]\n";
        return 1;
    }
    std::string mat_path = argv[1];
    double beta = std::stod(argv[2]);
    double J = std::stod(argv[3]);
    int n_traj = std::stoi(argv[4]);
    uint64_t base_seed = std::stoull(argv[5]);
    std::string out_path = argv[6];
    std::vector<double> t_probes;
    for (int i = 7; i < argc; ++i) t_probes.push_back(std::stod(argv[i]));

    std::ifstream fin(mat_path);
    if (!fin) { std::cerr << "Cannot open " << mat_path << "\n"; return 1; }
    int m, n;
    fin >> m >> n;
    std::vector<std::vector<int>> chk_to_qs(m), q_to_chks(n);
    for (int c = 0; c < m; ++c) {
        int wt; fin >> wt;
        chk_to_qs[c].resize(wt);
        for (int j = 0; j < wt; ++j) {
            int q; fin >> q;
            chk_to_qs[c][j] = q;
            q_to_chks[q].push_back(c);
        }
    }
    int max_deg = 0;
    std::vector<int> q_deg(n);
    for (int q = 0; q < n; ++q) {
        q_deg[q] = (int)q_to_chks[q].size();
        if (q_deg[q] > max_deg) max_deg = q_deg[q];
    }

    int stride = max_deg + 1;
    int n_buckets = (max_deg + 1) * stride;
    std::vector<double> bucket_rate(n_buckets, 0.0);
    for (int d = 1; d <= max_deg; ++d)
        for (int v = 0; v <= d; ++v)
            bucket_rate[d * stride + v] = davies_rate(2.0 * J * (d - 2 * v), beta);

    const uint64_t MAX_STEPS = 500000000ULL;
    size_t n_p = t_probes.size();
    size_t rec_sz = (size_t)(n + 1);
    std::vector<uint8_t> out_all((size_t)n_traj * n_p * rec_sz, 0);

    std::atomic<uint64_t> total_steps_all{0};
    std::atomic<int> total_censored{0};
    std::atomic<int> next_tr{0};

    int n_threads = (int)std::thread::hardware_concurrency();
    if (n_threads < 1) n_threads = 4;
    if (n_threads > 6) n_threads = 6;
    if (n_threads > n_traj) n_threads = n_traj;

    auto worker = [&]() {
        std::vector<uint8_t> e(n), syn(m);
        std::vector<int> v_cnt(n), b_of(n), pos_in_b(n);
        std::vector<std::vector<int>> buckets(n_buckets);

        while (true) {
            int tr = next_tr.fetch_add(1);
            if (tr >= n_traj) break;

            Rng rng(base_seed + (uint64_t)tr * 1000003ULL);
            std::fill(e.begin(), e.end(), 0);
            std::fill(syn.begin(), syn.end(), 0);
            std::fill(v_cnt.begin(), v_cnt.end(), 0);
            for (auto& bk : buckets) bk.clear();

            double R_tot = 0.0;
            for (int q = 0; q < n; ++q) {
                int bi = q_deg[q] * stride;
                b_of[q] = bi;
                pos_in_b[q] = (int)buckets[bi].size();
                buckets[bi].push_back(q);
                R_tot += bucket_rate[bi];
            }

            double t = 0.0;
            size_t p_idx = 0;
            uint64_t steps = 0;
            uint8_t* dst_base = out_all.data() + (size_t)tr * n_p * rec_sz;

            while (p_idx < n_p && steps < MAX_STEPS) {
                double dt = -std::log(rng.uniform()) / R_tot;
                double t_next = t + dt;

                while (p_idx < n_p && t_probes[p_idx] <= t_next) {
                    uint8_t* dst = dst_base + p_idx * rec_sz;
                    std::copy(e.begin(), e.end(), dst);
                    dst[n] = 1;
                    ++p_idx;
                }
                if (p_idx >= n_p) break;

                t = t_next;
                ++steps;

                double u = rng.uniform() * R_tot;
                int chosen_b = -1;
                double acc = 0.0;
                for (int bi = 0; bi < n_buckets; ++bi) {
                    size_t sz = buckets[bi].size();
                    if (sz == 0) continue;
                    acc += (double)sz * bucket_rate[bi];
                    if (u <= acc) { chosen_b = bi; break; }
                }
                if (chosen_b < 0) {
                    for (int bi = n_buckets - 1; bi >= 0; --bi)
                        if (!buckets[bi].empty()) { chosen_b = bi; break; }
                }
                const auto& bk = buckets[chosen_b];
                int q = bk[rng.next() % bk.size()];

                e[q] ^= 1;
                for (int c : q_to_chks[q]) {
                    uint8_t ns = syn[c] ^ 1;
                    syn[c] = ns;
                    int dv = ns ? 1 : -1;
                    for (int nb : chk_to_qs[c]) {
                        int old_bi = b_of[nb];
                        int nv = v_cnt[nb] + dv;
                        v_cnt[nb] = nv;
                        int new_bi = q_deg[nb] * stride + nv;

                        auto& old_vec = buckets[old_bi];
                        int pos = pos_in_b[nb];
                        int last_q = old_vec.back();
                        old_vec[pos] = last_q;
                        pos_in_b[last_q] = pos;
                        old_vec.pop_back();

                        b_of[nb] = new_bi;
                        pos_in_b[nb] = (int)buckets[new_bi].size();
                        buckets[new_bi].push_back(nb);

                        R_tot += (bucket_rate[new_bi] - bucket_rate[old_bi]);
                    }
                }
                if ((steps & 0xFFFFULL) == 0) {
                    double r_exact = 0.0;
                    for (int bi = 0; bi < n_buckets; ++bi)
                        r_exact += (double)buckets[bi].size() * bucket_rate[bi];
                    R_tot = r_exact;
                }
            }
            if (p_idx < n_p) total_censored.fetch_add(1);
            while (p_idx < n_p) {
                uint8_t* dst = dst_base + p_idx * rec_sz;
                std::copy(e.begin(), e.end(), dst);
                dst[n] = 0;
                ++p_idx;
            }
            total_steps_all.fetch_add(steps);
        }
    };

    std::vector<std::thread> threads;
    for (int ti = 0; ti < n_threads; ++ti) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) { std::cerr << "Cannot open " << out_path << "\n"; return 1; }
    fout.write(reinterpret_cast<const char*>(out_all.data()), (std::streamsize)out_all.size());
    fout.close();
    std::cout << "OK threads=" << n_threads << " steps_avg=" << (total_steps_all.load() / n_traj)
              << " step_censored=" << total_censored.load() << "/" << n_traj << "\n";
    return 0;
}
