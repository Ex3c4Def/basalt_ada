// src/models/qwen4exp/kernels/i8p_head_ada.cuh - the head's screen and exact passes below compute capability 9.0 (no bulk
// copies, no mbarrier transaction counts). Included inside i8p_head.cu's private namespace.
//
// The screen gives a warp a row, lane L its blocks L and L + 32, the next row loaded while this one is computed, on int8
// dot products; its upper edges and the threshold's rule are i8p_screen_kernel's. Every row's exact pass is
// i8p_rows_kernel's resident wave, whose sums are exact, so every logit has i8p_exact_kernel's bits.

// Flush one warp's disjoint chunk of rows' maximum lower edges into the histogram (lane j holds column j's).
template <int NC>
__device__ __forceinline__ void emit_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (lane == j && !bad[j] && lmax[j] > __int_as_float(0xff800000)) {
            const float m = fminf(fmaxf(lmax[j], -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[j][bin], 1u);
        }
        lmax[j] = __int_as_float(0xff800000);
    }
}

// Every row's upper edge into y; each warp flushes disjoint row-chunk maximum lower edges to the histogram, and the last
// block turns the histogram into the columns' thresholds: the lower edge of the bin holding the K-th largest chunk
// maximum, at or below the K-th largest lower edge and so at or below the K-th largest exact logit.  Warps and chunks
// hold disjoint rows, so their maxima are K distinct rows' edges.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_screen_ada_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                    const int8_t* x, const float* xs, float* __restrict__ y, int n_out,
                                                    int ld, const int* __restrict__ k, VScratch* __restrict__ vs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __trap();   // i8p_screen_kernel runs from compute capability 9.0
#else
    __shared__ __align__(16) int4 sx[kCols][2][i8p::kBlocks];
    __shared__ int off[kCols][2];   // the sum's offsets of the lower and the upper edge: -128 sum x + 3 sum_{x<0|x>0} x
    __shared__ float sa[kCols];
    __shared__ int bad[kCols];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    i8p::Block cur[2], nxt[2];
    if (keep != 0 && row0 < n_out) load_row<false, true>(w, row0, lane, cur);   // constant
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    load_x<NC>(x, sx);
    if (tid < NC) {
        sa[tid] = xs[tid];
        bad[tid] = (__float_as_uint(sa[tid]) & 0x7f800000u) == 0x7f800000u;   // not finite: every row exact
    }
    __syncthreads();
    // the column sums: a warp a column, lane L its blocks L and L + 32 (|x| <= 127)
    for (int j = warp; j < NC; j += WPB) {
        int sum = 0, sabs = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int4 v = sx[j][h][lane + 32 * i];
                const int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sum = __dp4a(vv[c], 0x01010101, sum);
                    sabs = __dp4a((int) __vabs4((unsigned) vv[c]), 0x01010101, sabs);
                }
            }
        sum = __reduce_add_sync(0xffffffffu, sum);
        sabs = __reduce_add_sync(0xffffffffu, sabs);
        if (lane == 0) {   // sum_{x<0} x = (sum - sum |x|) / 2, sum_{x>0} x = (sum + sum |x|) / 2: both exact
            off[j][0] = -128 * sum + 3 * ((sum - sabs) / 2);
            off[j][1] = -128 * sum + 3 * ((sum + sabs) / 2);
        }
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    const int lo = lane < NC ? off[lane][0] : 0, hi = lane < NC ? off[lane][1] : 0;
    const float sal = lane < NC ? sa[lane] : 0.0f;
    for (int row = row0; row < n_out; row += stride) {
        if (row + stride < n_out) load_row<false, true>(w, row + stride, lane, nxt);
        uint32_t h[2][8];
        i8p::hi6(cur[0], h[0]);
        i8p::hi6(cur[1], h[1]);
        int c = 0;   // lane j: column j's sum of (u >> 2) x
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            int v = dot_block(h[0], sx[j][0][lane], sx[j][1][lane], 0);
            v = dot_block(h[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v);
            v = __reduce_add_sync(0xffffffffu, v);
            if (lane == j) c = v;
        }
        if (lane < NC) {
            const float swr = __ldg(sw + row);
            y[(size_t) lane * ld + row] = i8_value(4 * c + hi, sal, swr);
            const float l = i8_value(4 * c + lo, sal, swr);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) lmax[j] = fmaxf(lmax[j], l);
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
        if (++sub_cnt == chunk) {
            emit_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_max<NC>(lmax, bad, lane, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kI8pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without a finite scale: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
#endif
}

// One resident wave of each kernel, per device: the screen's for eight columns at every column count (its blocks, so its
// thresholds, do not depend on the window's width), the exact pass's for its own column count.
template <int NC>
void grids_ada(int& screen, int& rows) {
    static std::atomic<int> g[64][2];
    const int dev = opt_in_device("i8p head");
    if (g[dev][1].load(std::memory_order_acquire) == 0) {
        int sms = 0, a = 0, b = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, i8p_screen_ada_kernel<kCols>, NT, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, i8p_rows_kernel<NC>, NT, 0);
        g[dev][0].store((sms > 0 ? sms : 1) * (a > 0 ? a : 1), std::memory_order_relaxed);
        g[dev][1].store((sms > 0 ? sms : 1) * (b > 0 ? b : 1), std::memory_order_release);
    }
    screen = g[dev][0].load(std::memory_order_relaxed);
    rows = g[dev][1].load(std::memory_order_relaxed);
}

// launch<NC> below compute capability 9.0
template <int NC>
void launch_ada(const uint8_t* w, const float* sw, const int8_t* x, const float* xs, float* y, int n_rows, int ld,
                const int32_t* ids, const int* k, VScratch* vs, cudaStream_t s) {
    int screen = 0, grid = 0;
    grids_ada<NC>(screen, grid);
    if (k != nullptr)
        launch_pdl(i8p_screen_ada_kernel<NC>, dim3((unsigned) screen), dim3(NT), 0, s, w, sw, x, xs, y, n_rows, ld, k, vs);
    if ((long long) grid * kListCap < n_rows) grid = (n_rows + kListCap - 1) / kListCap;
    const int per_block = (n_rows + grid - 1) / grid;
    grid = (n_rows + per_block - 1) / per_block;
    launch_pdl(i8p_rows_kernel<NC>, dim3((unsigned) grid), dim3(NT), 0, s, w, sw, x, xs, y, n_rows, ld, ids, per_block, k,
               (const VScratch*) vs);
}
