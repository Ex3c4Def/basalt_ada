// tests/models/museglimmer/attn_parity.cpp - the prompt attention against a CPU reference in double over the same fp16
// queries, keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate; the same over
// int8 and E4M3 caches, whose decoded values the reference reads; the last rows of a call alone give the same bits.
// Exits 77 without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// One position's keys (or values) x [KV][HD] into its int8 or E4M3 cell (kernels.hpp kv_cell_bytes), x then the values
// the kernel decodes from it: a code times its scale, rounded to fp16.
void to_cell(mg::KvType t, float* x, int n_kv, uint8_t* cell) {
    constexpr int HD = mg::kHeadDim, GR = mg::kKvGroup;
    for (int h = 0; h < n_kv; ++h)
        for (int g = 0; g < HD; g += GR) {
            float* v = x + h * HD + g;
            if (t == mg::KvType::F8) {
                for (int i = 0; i < GR; ++i) {
                    const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(v[i], __NV_SATFINITE, __NV_E4M3);
                    cell[h * HD + g + i] = c;
                    v[i] = __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3)));
                }
                continue;
            }
            float amax = 0.f;
            for (int i = 0; i < GR; ++i) amax = std::max(amax, std::fabs(v[i]));
            const __half sc = __float2half_rn(amax / 127.0f);
            const float s = __half2float(sc);
            std::memcpy(cell + n_kv * HD + (h * (HD / GR) + g / GR) * 2, &sc, 2);
            for (int i = 0; i < GR; ++i) {
                const int c = std::max(-127, std::min(127, (int) std::nearbyint(v[i] / s)));
                cell[h * HD + g + i] = (uint8_t) (int8_t) c;
                v[i] = __half2float(__float2half_rn((float) c * s));
            }
        }
}

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std, mg::KvType kt = mg::KvType::F16) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const size_t cb = (size_t) mg::kv_cell_bytes(kt, KV, HD);
    std::vector<uint8_t> kc((size_t) cap * cb), vc(kc.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
        uint8_t *kp = &kc[(size_t) (p % cap) * cb], *vp = &vc[(size_t) (p % cap) * cb];
        if (kt != mg::KvType::F16) {
            to_cell(kt, &kf[(size_t) (p * KV * HD)], KV, kp);
            to_cell(kt, &vf[(size_t) (p * KV * HD)], KV, vp);
            continue;
        }
        for (int i = 0; i < KV * HD; ++i) {
            const __half k = __float2half_rn(kf[(size_t) (p * KV * HD + i)]), v = __float2half_rn(vf[(size_t) (p * KV * HD + i)]);
            std::memcpy(kp + 2 * i, &k, 2);
            std::memcpy(vp + 2 * i, &v, 2);
        }
    }
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap, a.kv_type = kt;
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaDeviceSynchronize());
    std::vector<float> out(q.size()), again(q.size());
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost));
    mg::attn_prompt(a, rows, nullptr);
    ck(cudaMemcpy(again.data(), dout, again.size() * 4, cudaMemcpyDeviceToHost));
    // the last rows in a call of their own: the same bits
    const int tail = std::min(rows, 37), head = rows - tail;
    const size_t row = (size_t) H * HD;
    std::vector<float> alone(tail * row);
    mg::AttnPrompt b = a;
    b.q = dq + head * row, b.gate = dg + head * row, b.pos0 = pos0 + head;
    ck(cudaMemset(dout, 0, out.size() * 4));
    mg::attn_prompt(b, tail, nullptr);
    ck(cudaMemcpy(alone.data(), dout, alone.size() * 4, cudaMemcpyDeviceToHost));
    // the reference on every 7th row (and the last): fp16 q, k, v as the kernel reads them, everything else in double
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += fp16(qr[i]) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    check(std::memcmp(alone.data(), out.data() + head * row, alone.size() * 4) == 0, "the last rows alone: the same bits");
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    for (mg::KvType t : {mg::KvType::I8, mg::KvType::F8}) {
        const bool i8 = t == mg::KvType::I8;
        run(i8 ? "int8, sliding window 2048, ring of 4128" : "fp8, sliding window 2048, ring of 4128", 2048, 4128, 3000, 300, 0.25, t);
        run(i8 ? "int8, global, rows 2048..2347" : "fp8, global, rows 2048..2347", 0, 2048 + 300, 2048, 300, 0.25, t);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
