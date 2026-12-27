// src/prefill/i8_planes_gemm_ada.cuh - the bit-plane head product below compute capability 9.0 (no tensor or bulk copies,
// no mbarrier transaction counts). Included inside i8_planes_gemm.cu's private namespace.
//
// gemm_planes_kernel's tiles, decode, fragments and epilogue, with the consumer warps loading the stages themselves by
// cp.async in commit groups: at every K-tile the next activation tile (zero past the tokens, as the tensor map fills it)
// and a quarter of the next K-group's planes. The int32 sums are exact, so every output has gemm_planes_kernel's bits.
// The activations' pointer rides in the unused descriptor's first word.

__device__ __forceinline__ void cp16z(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

template <class C>
__global__ void __launch_bounds__(C::NT - 32, 1) gemm_planes_ada_kernel(const __grid_constant__ PlanesArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __trap();   // gemm_planes_kernel runs from compute capability 9.0
#else
    namespace i8p = basalt::kernels::i8p;
    constexpr int NC = C::NT - 32, kStage = C::BR * i8p::kGroup, kQuarter = kStage / i8p::kGroupTiles / 16;
    constexpr int kSb = i8p::kSuperGroupHiBytes + i8p::kSuperGroupLowBytes;
    static_assert(kQuarter % NC == 0 && C::BT * (BK / 16) % NC == 0);
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char *act = raw, *wt = raw + C::ACT;
    const int tile = (int) blockIdx.x, first = tile / (p.group * p.row_tiles) * p.group;
    const int gsz = min(p.group, p.tok_tiles - first), in = tile - first * p.row_tiles;
    const int row0 = (in / gsz) * C::BR, tok0 = (first + in % gsz) * C::BT, sb0 = row0 / i8p::kSuperRows;
    const int8_t* a_src = reinterpret_cast<const int8_t*>(p.act_tm.w[0]);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wtk = warp / C::WR, wrw = warp % C::WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int gid = lane >> 2, tid4 = lane & 3;
    const int dr0 = tid >> 4, dblk = tid & 15, dkt = dblk >> 2, dj = dblk & 3;
    auto load_act = [&](int an) {
        unsigned char* dst = act + (an & 1) * C::BT * BK;
#pragma unroll
        for (int i = tid; i < C::BT * (BK / 16); i += NC) {
            const int r = i >> 3, c = (i & 7) * 16;
            const bool ok = tok0 + r < p.ntok;
            cp16z(dst + sw(r, c), a_src + (ok ? (int64_t) (tok0 + r) * i8p::kIn + an * BK + c : 0), ok);
        }
    };
    // quarter q of K-group kg's stage: each superblock's 6-bit planes, then its low plane
    auto load_w = [&](int kg, int q) {
        unsigned char* dst = wt + (kg & 1) * kStage;
#pragma unroll
        for (int i = q * kQuarter + tid; i < (q + 1) * kQuarter; i += NC) {
            const int u = i * 16 / kSb, o = i * 16 - u * kSb;
            const size_t src = (size_t) (sb0 + u) * i8p::kSuperBytes +
                               (o < i8p::kSuperGroupHiBytes
                                    ? (size_t) kg * i8p::kSuperGroupHiBytes + o
                                    : i8p::kSuperLowOff + (size_t) kg * i8p::kSuperGroupLowBytes + (o - i8p::kSuperGroupHiBytes));
            cp16z(dst + i * 16, p.w + src, true);
        }
    };
    auto read_rows = [&](const unsigned char* sb, int r, uint32_t (&q)[8]) {
        const unsigned char* tb = sb + r * i8p::kGroupHiBytes + dkt * i8p::kTileHiBytes;
        const i8p::Block b{*reinterpret_cast<const uint4*>(tb + dj * 16), *reinterpret_cast<const uint2*>(tb + 64 + dj * 8),
                           *reinterpret_cast<const uint2*>(sb + i8p::kSuperGroupHiBytes + r * i8p::kGroupLowBytes + dblk * 8)};
        i8p::codes(b, q);
    };
    auto write_row = [&](unsigned char* sb, int r, const uint32_t (&q)[8]) {
        unsigned char* dst = sb + dkt * (i8p::kSuperRows * BK);
        *reinterpret_cast<uint4*>(dst + sw(r, dj * 32)) = make_uint4(q[0], q[1], q[2], q[3]);
        *reinterpret_cast<uint4*>(dst + sw(r, dj * 32 + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
    };
#pragma unroll
    for (int q = 0; q < i8p::kGroupTiles; ++q) load_w(0, q);
    load_act(0);
    asm volatile("cp.async.commit_group;" ::: "memory");
    int acc[C::MT][C::MR][4] = {};
    for (int kg = 0; kg < i8p::kGroups; ++kg) {
        unsigned char* wstage = wt + (kg & 1) * kStage;
#pragma unroll
        for (int kt_l = 0; kt_l < i8p::kGroupTiles; ++kt_l) {
            const int an = kg * i8p::kGroupTiles + kt_l;
            // into the slots the barrier below freed: the activation tile and the K-group read two steps ago
            if (an + 1 < i8p::kTiles) load_act(an + 1);
            if (kg + 1 < i8p::kGroups) load_w(kg + 1, kt_l);
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if (kt_l == 0) {   // the whole K-group decoded in place: every thread two rows' blocks of each superblock
#pragma unroll
                for (int u = 0; u < C::BR / i8p::kSuperRows; ++u) {
                    uint32_t q0[8], q1[8];
                    read_rows(wstage + u * kSb, dr0, q0);
                    read_rows(wstage + u * kSb, dr0 + 16, q1);
                    __syncthreads();
                    write_row(wstage + u * kSb, dr0, q0);
                    write_row(wstage + u * kSb, dr0 + 16, q1);
                }
                __syncthreads();
            }
            const unsigned char* as = act + (an & 1) * C::BT * BK;
            unsigned af[2][C::MT][4], bf[2][C::MR][2];
            auto load_k = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&b)[C::MR][2]) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
                    ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2) {
                    const int r_base = wrw * C::WROW + mr * 8;
                    const unsigned char* wb = wstage + (r_base >> 5) * kSb + kt_l * (i8p::kSuperRows * BK);
                    ldsm4(b[mr][0], b[mr][1], b[mr + 1][0], b[mr + 1][1], su(wb + sw((r_base & 31) + b_row, ks * 32 + b_col)));
                }
            };
            load_k(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < 4) load_k(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        mma_s8(acc[mt][mr], af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3],
                               bf[slot][mr][0], bf[slot][mr][1]);
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = tok0 + wtk * C::WTOK + mt * 16 + gid + h * 8;
            if (tk >= p.ntok) continue;
            const float sa = __ldg(p.a_scale + tk);
#pragma unroll
            for (int mr = 0; mr < C::MR; ++mr) {
                const int r = row0 + wrw * C::WROW + mr * 8 + 2 * tid4;
                if (r >= p.rows) continue;
                const float2 swv = __ldg(reinterpret_cast<const float2*>(p.w_scale + r));
                i8_store2(p.dst, p.ld, tk, r,
                          make_float2(i8_value(acc[mt][mr][2 * h], sa, swv.x), i8_value(acc[mt][mr][2 * h + 1], sa, swv.y)),
                          p.epi);
            }
        }
#endif
}
