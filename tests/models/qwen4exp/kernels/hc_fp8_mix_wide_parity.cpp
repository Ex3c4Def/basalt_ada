// tests/models/qwen4exp/kernels/hc_fp8_mix_wide_parity.cpp - the 2048-wide hc read on its FP8 copies (hc_fp8_mix.cu), GPU,
// synthetic (no model), at the A3B shape (4 streams of 2048, rank 256, the injection rows):
//
//   1. a token's outputs (mixed, R_out, inject_out) are bitwise the same in every window: alone (the stream route) and
//      in windows of 2 to 64 tokens at the start and at the end of the window (the stream route up to 4 tokens, the
//      encoded route's down product past it), with and without the pending write;
//   2. mixed, R_out and inject_out against a double-precision read of the same E4M3 matrices (the activations' E4M3
//      rounding is the kernels' own, so this bounds the error, it does not pin bits).
//
//     build/hc_fp8_mix_wide_parity
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {
constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, TM = 64;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}
double e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return s ? -v : v;
}
// a code of magnitude 1/16 .. 3.75 with a random sign (no NaN, no subnormal)
uint8_t code(std::mt19937& rng) { return (uint8_t) ((rng() & 0x80u) | ((3 + rng() % 7) << 3) | (rng() & 7u)); }

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}
}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device\n"); return 77; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    // the E4M3 copies: codes, then one BF16 scale a row (as the pack stores them)
    std::vector<uint8_t> cd((size_t) LR * D), cu((size_t) D * LR);
    std::vector<uint16_t> sd(LR), su(D), wi((size_t) HC * D);
    for (auto& c : cd) c = code(rng);
    for (auto& c : cu) c = code(rng);
    for (auto& s : sd) s = bf16(0.006f * (1.0f + 0.2f * std::fabs(nd(rng))));
    for (auto& s : su) s = bf16(0.05f * (1.0f + 0.2f * std::fabs(nd(rng))));
    for (auto& w : wi) w = bf16(0.01f * nd(rng));
    std::vector<float> wn(D), R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC);
    for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    uint8_t *dcd = up(cd), *dcu = up(cu);
    uint16_t *dsd = up(sd), *dsu = up(su), *dwi = up(wi);
    float *dwn = up(wn), *dR = up(R), *dbo = up(bo), *dinj = up(inj);
    K::hc_fp8_mix_register(dcd, dcd, dsd);   // keyed by the codes, as the verify registers the pack's copies
    K::hc_fp8_mix_register(dcu, dcu, dsu);
    float *dmix, *dRo, *dio;
    CK(cudaMalloc(&dmix, (size_t) TM * N * 4));
    CK(cudaMalloc(&dRo, (size_t) TM * D * 4));
    CK(cudaMalloc(&dio, (size_t) TM * HC * 4));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    // tokens [t0, t0 + T) as one window; the outputs land at the tokens' own rows
    auto read = [&](int t0, int T, bool apply) {
        K::HcFusedArgs a;
        a.T = T;
        a.n_embd = N;
        a.R = dR + (size_t) t0 * D;
        a.R_out = dRo + (size_t) t0 * D;
        a.apply = apply;
        a.bo_prev = dbo + (size_t) t0 * N;
        a.inj_prev = dinj + (size_t) t0 * HC;
        a.w_norm = dwn;
        a.w_down = (const uint16_t*) dcd;
        a.w_up = (const uint16_t*) dcu;
        a.w_inject = dwi;
        a.inject_out = dio + (size_t) t0 * HC;
        a.mixed = dmix + (size_t) t0 * N;
        if (!K::hc_fp8_mix_read(a, st)) { std::printf("FAIL: the copies are not registered\n"); std::exit(1); }
    };
    int bad = 0;
    for (const bool apply : {false, true}) {
        // every token alone (the stream route)
        CK(cudaMemset(dRo, 0, (size_t) TM * D * 4));
        for (int t = 0; t < TM; ++t) read(t, 1, apply);
        CK(cudaStreamSynchronize(st));
        const auto m1 = down(dmix, (size_t) TM * N), r1 = down(dRo, (size_t) TM * D), i1 = down(dio, (size_t) TM * HC);
        for (const int T : {2, 3, 4, 5, 8, 13, 16, 17, 32, 64}) {
            for (const int t0 : {0, TM - T}) {
                CK(cudaMemset(dmix, 0xff, (size_t) TM * N * 4));
                CK(cudaMemset(dRo, 0, (size_t) TM * D * 4));
                CK(cudaMemset(dio, 0xff, (size_t) TM * HC * 4));
                read(t0, T, apply);
                CK(cudaStreamSynchronize(st));
                const auto m = down(dmix, (size_t) TM * N), r = down(dRo, (size_t) TM * D), i = down(dio, (size_t) TM * HC);
                long dm = 0, dr = 0, di = 0;
                for (int t = t0; t < t0 + T; ++t) {
                    dm += std::memcmp(&m[(size_t) t * N], &m1[(size_t) t * N], (size_t) N * 4) != 0;
                    if (apply) dr += std::memcmp(&r[(size_t) t * D], &r1[(size_t) t * D], (size_t) D * 4) != 0;
                    di += std::memcmp(&i[(size_t) t * HC], &i1[(size_t) t * HC], (size_t) HC * 4) != 0;
                }
                const bool ok = dm == 0 && dr == 0 && di == 0;
                bad += !ok;
                std::printf("%s apply %d window %2d at %2d (%s route): tokens differing from alone: mixed %ld, R_out %ld, inject %ld\n",
                            ok ? "ok  " : "FAIL", (int) apply, T, t0, T <= 4 ? "stream " : "encoded", dm, dr, di);
            }
        }
        // the alone outputs against a double-precision read of the same matrices
        double em = 0, mm = 0, ei = 0, mi = 0, er = 0, mr = 0;
        for (int t = 0; t < TM; t += 9) {
            std::vector<double> Rp(D), xn(D), lo(LR);
            double rs[HC];
            for (int c = 0; c < HC; ++c) {
                const double w = apply ? 2.0 / (1.0 + std::exp(-(double) inj[(size_t) t * HC + c] / HC)) : 0.0;
                double ss = 0;
                for (int n = 0; n < N; ++n) {
                    const size_t k = (size_t) c * N + n;
                    Rp[k] = (double) R[(size_t) t * D + k] + (double) bo[(size_t) t * N + n] * w;
                    ss += Rp[k] * Rp[k];
                }
                rs[c] = 1.0 / std::sqrt(ss / N + 1e-6);
                for (int n = 0; n < N; ++n) xn[(size_t) c * N + n] = Rp[(size_t) c * N + n] * rs[c] * wn[(size_t) c * N + n];
            }
            for (int r = 0; r < LR; ++r) {
                double v = 0;
                for (int k = 0; k < D; ++k) v += e4m3(cd[(size_t) r * D + k]) * xn[k];
                v *= f32(sd[r]) / HC;
                lo[r] = v / (1.0 + std::exp(-v));
            }
            for (int c = 0; c < HC; ++c) {
                double v = 0;
                for (int k = 0; k < D; ++k) v += (double) f32(wi[(size_t) c * D + k]) * xn[k];
                ei = std::max(ei, std::fabs(v - i1[(size_t) t * HC + c]));
                mi = std::max(mi, std::fabs(v));
            }
            for (int n = 0; n < N; ++n) {
                double m = 0;
                for (int c = 0; c < HC; ++c) {
                    const int j = c * N + n;
                    double g = 0;
                    for (int r = 0; r < LR; ++r) g += e4m3(cu[(size_t) j * LR + r]) * lo[r];
                    g *= f32(su[j]);
                    m += xn[j] / (1.0 + std::exp(-g));
                    if (apply) {
                        er = std::max(er, std::fabs(Rp[j] - r1[(size_t) t * D + j]));
                        mr = std::max(mr, std::fabs(Rp[j]));
                    }
                }
                m /= HC;
                em = std::max(em, std::fabs(m - m1[(size_t) t * N + n]));
                mm = std::max(mm, std::fabs(m));
            }
        }
        const bool ok = em / mm < 3e-2 && ei / mi < 3e-2 && (!apply || er / mr < 1e-6);
        bad += !ok;
        std::printf("%s apply %d against double: mixed rel %.3e, inject rel %.3e, R_out rel %.3e (of the largest value)\n",
                    ok ? "ok  " : "FAIL", (int) apply, em / mm, ei / mi, apply ? er / mr : 0.0);
    }
    std::printf(bad ? "hc_fp8_mix_parity: FAILED\n" : "hc_fp8_mix_parity: all passed\n");
    return bad ? 1 : 0;
}
