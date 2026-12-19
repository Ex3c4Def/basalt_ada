// src/models/museglimmer/kernels/attn_prompt_ada.cuh - the prompt attention below compute capability 9.0, which has no
// tensor copies and no mbarriers (attn_prompt.cu's kernel there). Included by attn_prompt.cu, whose helpers, tile layout
// and arguments it uses. Every thread stages its 16-byte pieces with cp.async, the tiles ahead in a ring, and a block
// barrier a tile takes the place of the stage barriers; with no producer warp all eight warps compute (so a block holds
// more positions). An int8, E4M3 or NVFP4 cache's raw rows come into the ring and the whole block converts each tile into
// one of two fp16 stages. The tiles, their values and a row's arithmetic are the other kernel's, so are a row's bits.
#pragma once

constexpr int kAdaConsumers = 8;

__device__ __forceinline__ void cp16z(void* dst, const void* src, int n) {   // 16 bytes, the first n from src, then zeros
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(su32(dst)), "l"(src), "r"(n) : "memory");
}

// kRing tiles ahead: fp16 tiles themselves (F16), else raw ones beside two fp16 stages
template <int KF, int kKeys, int kRing> struct AdaCfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = kAdaConsumers * 32;
    static constexpr int kStages = kDirect ? kRing : 2;
    static constexpr int kStage = 2 * kKeys * HD * 2;
    static constexpr int kRowB = kDirect ? HD * 2 : KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr bool kScales = KF == (int) KvType::I8 || KF == (int) KvType::N4;
    static constexpr int kRawCodes = 2 * kKeys * kRowB;
    static constexpr int kRaw = kRawCodes + (kScales ? 2 * kKeys * 16 : 0);
    static constexpr int kRawAt = kStages * kStage;
    static constexpr size_t smem() { return (size_t) kRawAt + (kDirect ? 0 : kRing * kRaw); }
};

template <int KF, int kKeys, int kRing>
__global__ void __launch_bounds__(AdaCfg<KF, kKeys, kRing>::kThreads, 1)
    attn_prompt_ada_kernel(const __grid_constant__ PromptArgs a, int rows, int cells) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __trap();   // never launched from compute capability 9.0 on
#else
    using C = AdaCfg<KF, kKeys, kRing>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8, kStages = C::kStages;
    extern __shared__ __align__(1024) uint8_t sm[];
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], the longest key runs first
    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kAdaConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const bool computes = wp < (P * G + 15) / 16;   // the warp holds rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    // tile i into ring slot i % kRing (one copy group a call, empty past the last tile); cells past the written ones are zeros
    const auto fetch = [&](int i) {
        if (t0 + i <= t1) {
            const int c0 = cell0(t0 + i);
            uint8_t* st = C::kDirect ? sm + (i % kRing) * C::kStage : sm + C::kRawAt + (i % kRing) * C::kRaw;
            const auto row_at = [&](int part, int cell) {   // a cell's keys (part 0) or values
                return static_cast<const uint8_t*>(part ? cache.v : cache.k) + cell * (part ? cache.vcs : cache.cs);
            };
            constexpr int per_row = C::kRowB / 16, n = 2 * kKeys * per_row;
            static_assert(n % C::kThreads == 0, "whole rounds of the block's threads");
#pragma unroll
            for (int it = 0; it < n / C::kThreads; ++it) {
                const int x = tid + it * C::kThreads, row = x / per_row, c = x - row * per_row, part = row >= kKeys, rr = row - part * kKeys;
                const bool ok = c0 + rr < cells;
                const uint8_t* src = row_at(part, ok ? c0 + rr : 0) + h * C::kRowB + c * 16;
                uint8_t* dst = C::kDirect ? st + part * kKeys * HD * 2 + sw<kKeys>(rr, 8 * c) * 2 : st + row * C::kRowB + c * 16;
                cp16z(dst, src, ok ? 16 : 0);
            }
            if constexpr (C::kScales)
                if (tid < 2 * kKeys) {
                    const int part = tid >= kKeys, rr = tid - part * kKeys;
                    const bool ok = c0 + rr < cells;
                    cp16z(st + C::kRawCodes + tid * 16, row_at(part, ok ? c0 + rr : 0) + n_kv * C::kRowB, ok ? 16 : 0);
                }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };
    // ring slot i % kRing's raw rows into fp16 stage i % 2, as attn_prompt_kernel converts them
    const auto convert = [&](int i) {
        const uint8_t* raw = sm + C::kRawAt + (i % kRing) * C::kRaw;
        __half* kt = reinterpret_cast<__half*>(sm + (i % kStages) * C::kStage);
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;   // 8-code pieces
        static_assert(n % C::kThreads == 0, "whole rounds of the block's threads");
#pragma unroll
        for (int it = 0; it < n / C::kThreads; ++it) {
            const int x = tid + it * C::kThreads, row = x / per_row, c = x - row * per_row;
            uint4 out;
            if constexpr (KF == (int) KvType::N4) {
                out = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + row * C::kRowB + 4 * c),
                                  raw[C::kRawCodes + row * 16 + h * (HD / kKvGroup4) + c / 2]);
            } else if constexpr (KF == (int) KvType::F8) {
                const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                 *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
            } else {   // code c exactly as fp16 (0x6400 | (c ^ 0x80) is 1024 + c + 128), times the scale rounded once
                const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                const __half* scales = reinterpret_cast<const __half*>(raw + C::kRawCodes + row * 16);
                const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                unsigned q[4];
                q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                    q[k] = *reinterpret_cast<const unsigned*>(&v);
                }
                out = make_uint4(q[0], q[1], q[2], q[3]);
            }
            const int part = row >= kKeys, rr = row - part * kKeys;
            *reinterpret_cast<uint4*>(kt + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
        }
    };
    // tile i as fp16 in stage i % kStages, for every warp. Past the first barrier no warp reads tile i - 2 any more, whose
    // stage takes tile i (raw rings, converted) or the copies of tile i + kRing - 2 (the ring of fp16 tiles); the copy
    // groups issued after tile i's are kRing - 1 and kRing - 3.
    const auto tile_in = [&](int i) {
        if constexpr (C::kDirect) {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(kRing - 3) : "memory");
            __syncthreads();
            fetch(i + kRing - 2);
        } else {
            asm volatile("cp.async.wait_group %0;\n" ::"n"(kRing - 1) : "memory");
            __syncthreads();
            convert(i);
            __syncthreads();
            fetch(i + kRing);
        }
    };
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
#pragma unroll 1
    for (int i = 0; i < (C::kDirect ? kRing - 2 : kRing); ++i) fetch(i);
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const auto keys_of = [&](int i) { return reinterpret_cast<const __half*>(sm + (i % kStages) * C::kStage); };
    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    };
    float sc[NK][4] = {};
    tile_in(0);
    if (computes) qk(keys_of(0), sc);
#pragma unroll 1
    for (int i = 0; t0 + i <= t1; ++i) {
        const int tile = t0 + i;
        float sn[NK][4] = {};
        if (tile < t1) {
            tile_in(i + 1);
            if (computes) qk(keys_of(i + 1), sn);
        }
        if (computes) soft_pv(tile, sc, keys_of(i) + kKeys * HD);
#pragma unroll
        for (int x = 0; x < NK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
#endif
}
