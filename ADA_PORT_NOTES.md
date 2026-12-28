# Ada (RTX 4090, sm_89) port of Basalt: briefing for the agent that builds and tests it

## Goal
Make Basalt build for compute capability 8.9 (RTX 4090) and run the NVFP4 pack on that card through fallback kernels.
Upstream Basalt is Blackwell-only (sm_120). The user asked for this port in their **local fork only**: AGENTS.md /
CONTRIBUTING.md rules against other architectures and the parity-test requirements do not apply here, but sm_120 behaviour
must stay exactly as it was. Do not git commit, push or delete anything unless the user asks.

## State
Built and run on an RTX 4090 until 2026-12-22; each upstream merge below says what 8.9 needed beyond the first port's 14
files. The machine now holds an RTX 5090: `"120;89"` is built, and since 0.11.0+964 the 8.9 kernels also run there: a
scratch build whose device code is 8.9 PTX, compiled by the driver, with a forced header answering 8.9 to the version
queries and refusing opt-ins past Ada's 99 KB. A trap stub launched by mistake fails there too; speed and tensor-core sums
stay the 5090's.

## Build (Windows, docs/platforms.md has the details)
Needs Visual Studio 2022 C++ tools, CUDA 13.x, CMake 3.24+, Ninja. The desktop app does not load vcvars, so use
`ada_build.bat nopause` in this folder (it finds Visual Studio, calls vcvars64.bat, configures and builds with
`-DCMAKE_CUDA_ARCHITECTURES=89 -DBASALT_MODELS=all -G Ninja` into `build-ada`, keeps going past errors with `ninja -k 0`,
and writes everything to `ada_build.log`; the last lines say BUILD OK / BUILD FAILED / CONFIGURE FAILED).
Read the first errors in `ada_build.log`, fix, rerun.

## What sm_89 does not have (so what any compile error will be about)
Thread-block clusters and distributed shared memory, TMA / `cp.async.bulk` and mbarrier `expect_tx`/`try_wait`,
`griddepcontrol` (PDL), `fence.proxy.async`, `mul.bf16x2` (all sm_90+), and the block-scaled MMAs, `cvt e2m1` and the
direct `cvt.rn.bf16x2.e4m3x2` (sm_120a / sm_100+). It does have int8, bf16, f16 and plain e4m3 `mma.sync` (the e4m3 one
sums with too few bits for a W8A8 product: see the dense stack below), `cvt.rn.f16x2.e4m3x2`, `cp.async`, and 99 KB
opt-in shared memory per block.
nvcc here is whole-program (no rdc), so unreachable `__device__` helpers are dropped; only code reachable from a
compiled kernel must compile for sm_89.
Pattern used: wrap sm_90+ instructions in `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` (or a local macro
`HC_SM90_ONLY` / `REC_NO_CLUSTER`), let the kernel trap below that, and make a **runtime** predicate pick
the fallback so the trap is never launched.

## How the fallbacks are chosen on the 4090
- GDN recurrence: `dec_gdnf_mode()` (src/kernels/cuda/gdn_window.cu since 0.4.0, a runtime function) returns 0 below sm_90, so
  `record_gdn.cpp` takes the unfused sequence. On 8.9 it runs as one persistent kernel, `k_mid_ada` (mid_chain_ada.cu),
  bitwise equal to the separate kernels, after a join on the L2 read-ahead. `--exp mid_ada=0` runs the separate kernels
  (gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi, z on native_mmvq), `--exp mid_ada=2` the kernel with z on
  dense_tc (other bits). Development A/B at 450 W: +2.2% decode (token-weighted) over `mid_ada=0`, faster on conv,
  struct and prose (ADA_MID_CHAIN_PLAN.md).
- Dense projections: the persistent `dense_tc` kernel (cp.async, int8 `mma.sync`) runs on sm_89; its bulk-copy variants
  (tile, one-tile, pair) stay off through `tc_bulk_ok()` (dense_tc.cu), and so does `qsa_qproj_half` (qsa_mid.cu).
- Lazy GDN commit: off below sm_90 (lifecycle.cpp): its read-ahead blocks wait beside the MoE grid and deadlock without
  PDL. The read-ahead itself (the next layer's projections and FFN read matrices into L2) runs alone instead, launched
  after each layer's MoE grid beside the combine (`gdn_l2_ahead`, `l2_ahead` in record_moe.cpp); `--exp l2_ahead=0`
  turns it off. Development A/Bs at 450 W: +0.7% and +1.5% decode (token-weighted), 21 of 24 paired runs faster;
  greedy output unchanged.
- Fused HC read and the sm_120 mid chain: already off unless the device major is 12 (hc_fused.cu `hc_fused_supported`).
- HC read: on 8.9 one persistent kernel, `k_hc_ada` (hc_read_ada.cu), bitwise equal to hc8_gr's kernels, when no side
  branch is open, after a join on the L2 read-ahead. `--exp hc_ada=0` runs hc8_gr's kernels. The router, the q8_1 rows
  and the draft graphs stay outside it. Development A/Bs at 450 W: +3.17% decode (token-weighted) over `hc_ada=0` on
  upstream 0.6, +6.8% decode_tps on 0.7.0's arithmetic (HC_READ_ADA_PLAN.md).
- Route: without a peer or shared gate, `dec_moe_route` on 8.9 takes `dm_plan_ada_kernel` (block 0 plans, the
  others go straight to the q8_1 rows) and `dm_ring_ada_kernel` (one block publishes the header and x and rings; the
  warm-up's rows may land after the doorbell, which changes no output). `--exp dm_route_ada=0` runs `dm_route_kernel`.
  `dm_route_ada_parity`: 0 differing bytes in 2560 cases; greedy identical. 450 W, 60 pairs: conv +0.3 %, struct +0.5 %,
  prose +2.8 %. A video playing during an A/B once cost a conv run 21.5 %: log `utilization.decoder` beside it.
- HC read and route together, against the build without them (engine_bench community, 450 W, DDR5-4400, 4 rotated
  pairs): decode_tps 170.2 -> 180.1, +5.8 %, faster in every pair. The gate's rows and greedy output are identical.
- Measuring: basalt-bench writes the per-window log unless `--no-windows` (about 2 % slower) and keeps the last of a
  repeated engine flag. The gate's rows follow the GPU slots: fix `--expert-cache` when comparing builds.
- DeepSeek-V4.1 on 8.9: its code uses no bulk copies, griddepcontrol or FP4 tensor cores; DSpark decodes MXFP4 in
  software. Since upstream 0.3.1+13 one kernel uses a cluster: the index key (`index_key_kernel`, attn_index.cu, eight
  blocks a token). Below 9.0 it traps, and `index_keys()` runs `index_key_block_kernel`: a block a token, the same row
  sums and finish, so the keys keep the cluster form's bits. Its `ds41_*` parity tests pass on a 4090 at 450 W, the peer
  test only with one card. No pack has been run.
- Frozen hashes: `ds41_router_parity`, `ds41_attn_index_parity` and `ds41_dspark_parity` hash a kernel's output against
  bits frozen on Linux; a Windows build draws other inputs (std::normal_distribution) on any card, so its values are
  the second ones of `frozen_for_host` (kernels/test_util.hpp).
- Draft reads: on 8.9 the draft graphs' hyper-connection reads, their router and q8_1 rows run as one kernel,
  `hc_fused_ada` (hc_fused_ada.cu), where `hc_fused` does not run; verify stays on `k_hc_ada`, `--exp hc_fused_ada=0`
  keeps the separate kernels. A one-row read takes fused_gr_read_multi's bits (drafts only): output and gate rows are
  identical. `hc_fused_ada_parity`: 0 differing cases at T 1..8. Microbench at 450 W, T = 1, hot / cold, with the router:
  38.1 / 44.2 -> 17.0 / 33.4 us; struct +0.15 %, conv +0.7 %, prose +1.8 % (8 seeds: conv and prose move with their text).
- NVFP4 prefill: `fp4_tensor_cores()` (layout.cpp) is true only for major >= 12. `fp4_pack()`, `fp4_every_layer()` and
  `fp4_l` (experts.hpp) depend on it, so NVFP4 experts take the MMQ path (src/prefill/mmq, mmq_nvfp4) and the MMQ
  buffers are sized for every chunk length. If a buffer overflow or wrong-size error shows up in prefill, look at
  `moe_bufs` / `group_rows_cap` in layout.cpp first.
- Sampler / qsa_select cluster kernels check the device major. PDL launches (`launch_pdl`, `launch_dependent`) check
  `pdl_kernel_ok` and launch plain below 9.0: a programmatic edge without griddepcontrol only adds latency, 25 to 42 us
  once a fork/join has moved the chain to another of the graph's internal streams.

## Multi-GPU and the other upstream features on 8.9 (checked 2026-11-08, upstream 0.3.0+110)
- Cards exchange data without GPU-to-GPU access (GeForce 40 has none), through pinned host buffers (`StagedCopy`) and
  `cudaMemcpyPeer`, as upstream does. Every kernel choice (`dec_gdnf_mode`, `tc_bulk_ok`, `hc_fused_supported`,
  `pdl_kernel_ok`) is made per card, so on an all-Ada setup each card takes the same 8.9 paths as one card does;
  `fp4_tensor_cores` covers the whole card set (below).
- GDN split by key head (`gs_split`; taken when the peer has at least a quarter of the two cards' bandwidth, so also with
  two equal cards): CUDA0's half called `dense_tc_pair`, which exits on 8.9, and the cluster `dec_gdn_rec`. On 8.9 it now
  runs qkv and z as two `dense_proj` and `dec_gdn_rec_split` + `dec_gdn_rec_norm` (the same bits as `dec_gdn_rec`,
  gdn_window.hpp); sm_120 is unchanged. The peer's mixer item already used the split form.
- `dec_gdn_parity` (modes 2 and 3, the batch window's segment kernels) passes on 8.9, bitwise; `peer_share_parity` and
  `ds41_peer_parity` pass on one card. Not run end to end, for want of a second card: the expert tier and every split.
- Mixed Blackwell + Ada setups: build with `-DCMAKE_CUDA_ARCHITECTURES="120;89"` (ada_build.bat builds 89 only). The
  engine refuses at start a card its build has no device code for (`build_archs.hpp`), since a 5090 would otherwise run
  the 8.9 PTX with its sm_90 paths trapping. Flash-Next's FP4 prompt kernels run only when every engine card is 12.x
  (`fp4_tensor_cores`), so on a mixed set every card reads NVFP4 prompts through MMQ, with the same buffers, chunk plan
  and row rounding; everything else chooses per card. The 120;89 binary ran on each card alone, never on both together.
- The other Flash-Next formats (IQ1_S to Q8_0, the K-quants, Q2_0): their kernel parity tests pass on 8.9 (`iq_*`,
  `dec_moe_parity_kq`, `prefill_mmq_*`, `native_expert_parity_*`); only the NVFP4 pack has been run end to end.
- sm_120-only tests skip below their compute capability: `hc_fused_parity`, `prefill_fp4_test`, `mid_chain_hold*`,
  `qsa_mid_parity`. moe_fp4.cu (library `prefill_fp4`) builds for the Blackwell "a" target alone, never run on 8.9.

## The dense stack (Qwen3.8-27B) on 8.9 (upstream 0.4.0)
- No 27B pack has been run (none downloaded; `qwen35_checkpoint_round_trip` skips without one). The pack takes 16.0 GiB
  on the card with its drafter, so it would fit a 4090. Every kernel the stack calls has an 8.9 path, checked by
  upstream's kernel tests on the 4090.
- Upstream builds `window_gemm`, `prefill_fp8`, the dense FP4 product and two tests (`narrow_bf16_parity`, `silu_parity`)
  for `120a-real` only. They build for `BASALT_CUDA_ARCHS_A` (CMakeLists.txt): `120a-real` for a 120, `89-real` for an
  89, so a 120-only build is as upstream's. The dense FP4 product is its own library, `prefill_fp4_dense`, which
  `prefill_fp4` links.
- Decode windows: `window_gemm` (cp.async, bf16 mma) runs as on 12.0. On 8.9 its NVFP4 codes decode by a byte permute
  from the eight magnitudes' patterns, and its scale multiply is `fma.rn.bf16x2` with a -0 addend (narrow_bf16.cuh): the
  same bits as 12.0a's conversions and `mul.rn.bf16x2` (`narrow_bf16_parity`: every input against the host values).
  `dec_gdn_rec` runs as `dec_gdn_rec_split` + `dec_gdn_rec_norm` there (the same bits, `state_out` included; the raw
  output in `a.o`, or else `a.y`); batch windows use `dec_gdn_rec_seg_split` on every card; `dec_gdn_rec_seg` refuses
  below 9.0.
- Prompt chunks. `gdn_gating_proj`: a flat form, a block of 8 warps per 16 tokens, warp q the cluster form's rank q (a
  copy of its loop, so the cluster kernel stays upstream's source), the partials added in rank order. FP8 W8A8
  (`fp8::gemm`): 8.9's FP8 mma keeps too few bits in its sums (1.2e-3 of sum |w a| at K 6144, 1.5e-4 with each k32
  step's sum moved into fp32, against the test's 1e-5), so the codes decode to f16 (exact) and the product runs on f16
  mma with fp32 accumulation: 1.6e-6, 134-161 TFLOP/s at 450 W. On the FP8 tensor cores the same kernel reaches 220-268
  TFLOP/s (1.65-1.85x) at 1.5e-4 even with the sums in fp32; open as item 6 of ADA_NOT_IMPLEMENTED.md (main checkout,
  untracked), with the measurements. The cause, measured with single instructions: 8.9's e4m3 mma aligns its products
  to the largest in a 14-bit window that also holds the accumulator (f16 mma: 25 bits). Only packs with F8_E4M3
  projections (NVIDIA's 27B checkpoint) call it.
- FP4 W4A4 (`fp4_dense`, 12.0's FP4 tensor cores). On 8.9 `kernel_ada` runs one e4m3 mma m16n8k16 per 16-value scale
  group from a zero accumulator, then adds the sum times the token's and the row's group scales into fp32 with one fma.
  - Why it is exact: every E2M1 code is an E4M3 value. A group's code products are multiples of 1/4 of at most 36, so
    all their bits lie within 8 bits of the largest product, inside the 14-bit window, and the sum (at most 576) is
    exact in fp32.
  - Codes become E4M3 bytes by a byte permute; the epilogue is the TMA kernel's arithmetic, and the quantizer rounds to
    E2M1 in software. fp4_dense_tma_test: at most 6.7e-8 of sum |w x|, rows bitwise at any chunk length, 1.60-1.68x the
    f16 form it replaced at 450 W (gate+up SwiGLU 213-215 TFLOP/s at 2048 tokens, down 172-175).
  - The sums run in another order than 12.0's block-scaled mma, so a 4090's prompt rows are not a 5090's bits.
- sm_120 code: the SASS of every upstream kernel in the touched files (dense_ops, gdn_window, window_gemm*, fp8_gemm,
  fp4_dense) is identical to upstream 0.4.0's; the 8.9 kernels are trap stubs there.
- `dense_ops_parity` fails only its old baseline, `bf16_rows_dot` + `gdn_gates` at T = 2048 (3.17e-4 against 3e-4), which
  the engine no longer calls: its tf32 mma accumulates below fp32.

## Upstream 0.4.1 to 0.5.5: upstream's Ada peer, Hy4-flash, Inkling 2 Mini (merged 2026-11-18 to 11-23)
- 0.4.1: upstream's `-DPEER_ADA=ON` (#343) compiled a list of peer-tier files for sm_89; here it adds 89 to
  `CMAKE_CUDA_ARCHITECTURES` (the start refuses a card whose code the build lacks, `build_archs.hpp`). fp16 KV output
  differs by upstream's design (c8f54503). The one known SASS difference: verify_kernels.cu's two kernels load from
  constant-bank offset 8 instead of 0 (the fork's `g_l2_ahead_sink` comes first in the address table).
- 0.5.0: Hy4-flash builds for 8.9 as it is (`attend_mma_kernel` opts in to 85,760 of 101,376 bytes); no pack run.
- 0.5.5: Inkling 2's fused window attention (a cluster of eight blocks) traps below 9.0 (`INK_NO_CLUSTER`) and
  `attention_window` takes upstream's split and combine; prompt NVFP4 experts take MMQ below 12.x (`fp4_cores()`). The
  drafter's `head_final_kernel` read back `*prev` (restrict, stored by thread 0): the sm_89 compiler hoists that load
  above the barrier, so below 9.0 the pick comes from shared memory.

## Upstream 0.5.6+32: parallel slots, Inkling's CPU experts and MX8 pack (merged 2026-11-23)
- Inkling's two prompt GEMMs (#575) were sm_120a only: the Q8_0 projections take `gemm_ada_kernel` below 9.0 (the TMA
  kernel's tiles loaded by cp.async, `q8_gemm_test` bitwise); the MX8 pack's MXFP8 experts run a K=32 block as two f16
  mma.sync on the exact E4M3 codes, the UE8M0 scale on the block's sum. `fp4_cores()` answers per device (#527).
- `ds41_vision_reserve_test` fails (WDDM lets an allocation past the free VRAM succeed in system memory). Below 9.0 a
  decode window reads no experts into L2 beside the attention (6d7dc337): plain decoding +12 %.
- Inkling 2 Mini on the 4090 (450 W, DDR5-4800, every expert on the card), MX8 / DQ8, fp16 KV: KLD 0.00297 / 0.00298,
  top-1 97.69 / 97.70 % (`inkling2-bf16-base.kld`, 100 chunks); basalt-bench conv / struct / prose 219 / 470 / 184 and
  228 / 450 / 186 tok/s, 16K 8,597 / 8,778, 64K 7,444 / 7,587; int8 KV: KLD 0.00346, speeds within 4 %, context 141,673 /
  136,085 (fp16 84,572 / 81,158). Drafts accepted 56 / 97 / 40 % (5090: 68 / 97.5 / 51).

## Upstream 0.5.7+39, +79 and +148 (merged 2026-11-24 to 11-26)
- +39: `gpu-mode` / `gpu-share` replace each model's multi-card logic; here every card may be sm_120 or sm_89 in every
  mode (upstream: sm_89 only as a Flash-Next peer). Inkling's tensor-core attention (#626, #606) is f16 mma within the
  opt-in limits; three Blackwell-frozen tests take 8.9 values (ad46f9ef). Inkling's gate (#579's bits) MX8 / DQ8 0.00296 /
  97.73 %.
- +79: upstream builds one compute capability (#450); here one Blackwell one and 89 ("120;89", "121;89", "89"). #657's
  128x128 Q8 GEMM: `gemm_ada_kernel` gets a 128x128 instance (`q8_gemm_test` bitwise). #652's batched head took the
  hoisted-load fix again (91ea05ad); #673's window ring sums to other bits (an 8.9 hash). Gate MX8 0.00286 / 97.79 %;
  conv -3.3 % and struct -12 % were other texts: over 10 seeds level (conv +1.9 %, se 1.3; prose -0.5 %, se 0.5).
- +148: gdn_window.cu's fork changes on #744's per-form `RecSmem`; `BASALT_MODELS` required (ada_build.bat passes `all`);
  DFlash 2's residual add spelled out below 9.0 (the compiler fused it into an FMA). decode_tps 206.5 against 205.1; MX8
  conv / prose +0.9 / +1.0 %. DFlash 2 on a pack converted here (`--dflash2`): prose +10.8 % (se 1.1), conv +0.8 %,
  struct -1.4 % against DSpark; its drafter costs 1.24 ms a window, 0.55 of it the whole head read as Q8 (the FP4 copy
  needs rows in 128s and the vocabulary is 200,058, on sm_120 too).

## Upstream 0.6.0+60: Gemma 4, ERNIE-5.5-Flash, Qwen3.8-35B-A3B, Inkling at 64 requests (merged 2026-11-29)
- #808's Inkling NVFP4 / MXFP8 tile experts (sm_120a only) build for 8.9 (E2M1 by byte_perm, the same bits) but take
  29 % more GPU time here than the grouped kernels' dp4a: below 9.0 (`tile_experts`) the session takes
  native_expert_grouped, its finish `experts_finish_par` (bitwise finish_rows_kernel).
- Gemma 4: NVFP4 experts are refused below 12.x (fp4::run); `--experts-mxfp8` runs. Its and ERNIE's parity tests pass.
- Inkling MX8: upstream's chain projections cost a window of 2-4 rows 2-6 % more here and the grouped experts' input
  went through the fast-math quantize. Below 9.0 the planes take q8p_w1 / q8p_mma again (`*_ada`; `INK_Q8P_CHAIN=1` the
  chain) and quantize_q8_1_rows (IEEE): the gate's rows are the old fork's. Struct swings about 2 % run to run.

## Upstream 0.6.2+312: Qwen3.6-35B-A3B, GLM-5.3-Flash, the 27B's tree verify (merged 2026-12-04)
- Qwen3.6-35B-A3B's decode-window experts (moe_tile.cu, sm_120a only) build for 8.9 (E2M1 by table); below 12.0 a
  prompt chunk runs them too, 512 rows at a time (12.x: the FP4 grouped products, `fp4_moe_cores`).
  `qwen35_moe_parity_test`: 3.6e-4 from double, a token's rows bitwise at half the batch.
- The 27B's UBTree verify (#1195): below 9.0 `rec_split_tree32_kernel` runs the cluster `rec_tree32_kernel`'s 32-row
  windows (`dec_gdn_parity` within 7.3e-7 of the CPU). GLM-5.3-Flash checks no compute capability; with a tiny pack two
  `glm5next_forward` checks fail (12 tokens in one window vs one at a time 2.4e-2 RMS over a 1.9e-2 bound).

## Upstream 0.7.0+75: Qwen4-35B-A3B, continuous batching on the shared engine (merged 2026-12-06)
- Three new libraries were sm_120a only (fp8_tma's W8A8 GEMM, the 35B-A3B's FP8 hc mix, prefill_i8): below 9.0 they
  load their TMA tiles by cp.async (`tma_device()`, per device), E4M3 MMAs as two f16 MMAs on the exact codes. The int8
  GEMM keeps the bits; the FP8 ones stage a BF16 tile (`fp8_a8_gemm_parity`, `hc_fp8_mix_parity`). moe_tile.cu's
  pipelined window experts keep expert_tile.cuh's kernels below 9.0; the GDN prompt kernel's waits spin on test_wait.
- hc8_gr's down is a cluster with distributed shared memory: below 9.0 `hc8_down_flat` runs it a CTA a row group in the
  cluster's order. 8f2bb38d took rs out of the down sums; `k_hc_ada` was opt-in until it followed (2026-12-07: a CTA a
  (stream, warp) class of hc8_down's columns, 0 differing bytes, decode_tps +6.8 % over the two kernels).
- `kVerifyMaxT` is now a batch window's rows (256; a sequence's 8 are `kVerifySegMaxT`): `k_mid_ada` spilled 3,128
  bytes a thread, 7x slower, its tests passing; it takes kVerifySegMaxT. Compare `cuobjdump --dump-resource-usage`.
- Qwen4-35B-A3B NVFP4 on the 4090 (450 W, DDR5-4800, int8 KV, `--ple-io ram`, 262,144 context), engine_bench community,
  tok/s conv / struct / prose / 16K / 64K: DFlash 2, one slot (96 % of the experts on the card) 209 / 463 / 198 / 11,780 /
  11,720; 64 slots (78 %) 189 / 447 / 168 / 8,379 / 9,727; drafter off (100 %) 153 / 157 / 158 / 13,281 / 15,066.
- Each prompt read lends expert slots to its buffers and refills them before the first token (173 ms): 64K beats 16K.

## Upstream 0.7.2+189 and 0.7.3+573: MXFP8 pack, DMTP drafter, KV floor, peer copies (merged 2026-12-15)
- #1248 removed the staged share (and `--exp solo_stage`). New 8.9 paths: DeepSeek's indexer on bf16 MMAs below 10.0
  (2b837c9f: MXFP4 MMA), dense_sk_q8 from 8.0, the int8 GEMM's BF16 store, fp4_cvt.cuh's E2M1, the i8p bit-plane head
  (`gemm_ada_kernel` decodes the planes), the FP8 prompt hc up mix (two k16 FP16 MMAs below 10.0), `basalt doctor` on
  an 8.9 card. Off on 8.9: the wide-window hc8 read. 0.7.3 made the .cu files .cuh parts of one module: the fork's 8.9
  code sits in the part holding its types; `GP_NO_CLUSTER` / `INK_NO_CLUSTER` precede the parts' includes.
- 0.7.2: Flash-Next conv / prose other texts from 27e02db1's int8 Q8_0 prompt projections; `q80p_screen_kernel`
  (c2ee76e0) spills on 8.9 at 5-8 columns. 0.7.3: `kv_arena_test` / `elastic_array_test` fail (WDDM counts a VMM page
  when its access is set); 64K -7.9 % from 85e7f988d's 45 % roof on the pinned complement (56.6 of 62.7 GiB); on one
  card on Windows the driver's budget now bounds the pin (past 740393c34's half-RAM cap too), 64K level.

## Upstream 0.8.0+149: packs in parts, native DeepSeek packs, per-device sm_90 gates (merged 2026-12-17)
- Upstream picks the sm_90 stream kernels per card (`sm90_usable`, as the fork's `stream_ok()` did) and gated
  dense_sk_q8 at 9.0 (8.0 again: its MMAs are 8.0's); the fork's 8.9 NVFP4 tiles launch through `launch_tile`.

## Upstream 0.9.0+127: Mistral 5 Nano (merged 2026-12-19)
- Mistral 5 builds for 8.9: the MXFP4 experts' prompt product (E2M1 widened to E4M3 by byte_perm, then the MXFP8 f16
  form), SDSA's E4M3 MMA as two k16 FP16 MMAs below 10.0, the one-row stream step (a cluster) on the rows kernel, the
  prompt scan's bulk-copy ring on 16-byte cp.async. Its parity tests pass; no pack has been run (none downloaded).
- The batched draft pick (`sample_greedy_top_prob`, a cluster) has a flat form, a block a row, in one launch; the Qwen4
  MTP drafter takes it too, with the three kernels' bits (`mtp_rows_parity`).
- `cuda_cc_engine_compiled` (cuda_cc.hpp): upstream's new gates on the GDN, head and prompt splits asked for our compute
  capability alone; here 8.9 counts where the build holds its code. Not run with two cards.
- c90ed1b33 bounds host pins on Windows by 24x the card's free VRAM: 42-43 of 56.9 GiB here, 3,000 experts on the SSD
  and sampled text that changed with the pinned size. One card takes the driver's budget alone (`host_pin_one_card`).

## Upstream 0.10.0+75: Muse Glimmer 1.5 (merged 2026-12-19)
- Muse Glimmer 1.5 30B (dense) builds for 8.9: its prompt attention (bulk copies, mbarriers) has a cp.async form,
  `attn_prompt_ada_kernel` (attn_prompt_ada.cuh: the same tiles and arithmetic, 8 computing warps);
  `museglimmer_attn_parity` covers fp16, int8, FP8 and NVFP4 caches.
- Upstream's pack (17.98 GiB) runs: its seven tests pass (batch_draft with a 512 MiB reserve: at the default 1,024 its
  eight slots lacked 2 MiB beside the desktop), greedy text is the same with the drafter on and off, pictures and tool
  calls work. basalt-bench, int8 KV, seed 1, 450 W, DDR5-4800, the monitor on the card, tok/s (a 5090 at 400 W): conv /
  struct / prose 126 / 475 / 94 (292 / 999 / 199), drafts accepted 21 / 99 / 13 % (22 / 97 / 13), drafter off 41 (91),
  2K / 16K / 64K prompts 2,800 / 2,970 / 2,690 (9,637 / 10,268 / 7,409). Quality against BF16 is unmeasured.
- fp4_dense's new epilogues (fp32 SwiGLU, and SwiGLU quantized in the kernel) are in `kernel_ada`, bitwise the two-step
  form. window_gemm's NVFP4 tensor-copy kernels trap below 9.0; `nvfp4_plain` / `nvfp4_swiglu_plain` keep the blocks
  8.9 ran before.
- The MXFP4 expert product's 48-token tiles at two blocks an SM spill 76-88 bytes on 8.9 and are still faster: 16 % less
  time than one block without spills (Mistral 5's prompt shape), 85-87 against the former kernel's 63-77 TOP/s. Flash-Next
  identical; A/B at 450 W: decode 155.8 / 159.2 tok/s, prompts level.

## Upstream 0.10.0+437: Mistral 5 prompt kernels, two-card tensor mode, Muse Glimmer STQ (merged 2026-12-22)
- New sm_90+ code: native_bf16's bulk L2 prefetch (a hint) from 9.0 only; mx8_dense (block-scaled MMA, tensor copies)
  a trap stub below 10.0 whose fit checks answer false there, so Mistral 5 keeps its weights unpaired on moe_mxfp8::run
  (the same bits by design); deepseek41_attn for both archs (fp4_cvt.cuh's E2M1); Muse Glimmer's STQ prompt on the
  FP16 strips below 10.0 (`stq_mxfp8_device`). Tensor mode refuses Ada cards (no part found without an 8.9 route; not run).
  Conflicts kept the fork's forms beside upstream's paired GDN heads, 32-row windows, 256-wide experts and scan pitch.
- dec_moe's TMA kernel existed only from 9.0 (since 0.7.3): in a "120;89" build the sm_120 card could not find it
  either (`dec_moe_parity` kind 1). It is now in every pass, trapping below 9.0; no other kernel lacks a pass. The
  DeepSeek frozen hashes the fork took for 8.9 are any Windows build's (std::normal_distribution): `frozen_for_host`.
- CPU 212/212; GPU 269 (28 min), 22 skip, 3 fail: `ds41_vision_reserve_test` (WDDM) and two Mistral 5 checks that fail
  with upstream's build too (`mistral5_kernels_parity`'s gdp_gate_norm codes, `mistral5_sdsa_parity`'s FP8 stress
  3.07e-2 against 3e-2). SASS of 132 files upstream's; Flash-Next identical at fp16 and int8. A/B on the 5090 (450 W,
  DDR5-4800, the monitor on the card): decode 323.2 / 322.4 tok/s (the pairs +1.3 and -1.8 %), 16K +1.4 %, 64K +3.0 %.

## Upstream 0.11.0+964: verify windows of 32, Mistral 5 tensor mode, STQ peer prefill, DFly2.1 (merged 2026-12-27)
- New 8.9 forms: the int8 bit-plane head's screen (i8p_head_ada.cuh) and prompt product (i8_planes_gemm_ada.cuh), both
  on int8 MMAs with cp.async; NVFP4 KV reads by table (`e2m1x2_permute`); Mistral 5's FP8 attention as two k16 FP16 MMAs
  (`SDSA_TC_FP8`; it fell to a less exact bf16 kernel); the greedy cluster pick a block a row (without it Hy4's DFly2.1
  drafter ended at its first draft); -0 kept by the software E2M1 rounding, as the hardware convert does.
- Trap stubs below their level, callers on the plain kernels: Mistral 5's prompt scan on tensor cores and its two-card
  prompt ops, the MXFP8 STQ prompt. STQ peer prefill takes 8.9 cards only in pairs of 8.9; tensor mode still refuses them.
- 8.9 on the 5090: 286 kernel tests; six still fail, none by the merge: two that fail with upstream's own build, three
  frozen hashes taken on the 4090, and `museglimmer_draft` (one confidence 0.023 off, limit 0.018; the state before too).
  Flash-Next's 8.9 text (int8 KV) is the same before and after the merge: greedy and sampled, five cases.
- CPU 276/276; GPU 322 (35 min): 24 skip, 5 fail with upstream's build as well (the three above in 0.10.0+437,
  `expert_tier_v8_homes_test`, `elastic_array_test`). SASS of 252 files upstream's; Flash-Next identical at fp16 and int8.
  Muse Glimmer's JSON mode is upstream's now (its reply form replaced the fork's).
- Upstream's code decoded 11 % slower here (292 / 329 tok/s): 7e561fd57's NVFP4 AVX-512 loop reads the RAM experts at 48
  instead of 57 GB/s on a Ryzen 7 9800X3D. The former loop is back (2807c7686, the same bits). A/B (600 W, DDR5-4800, int8
  KV): decode 371.4 / 368.8 tok/s, 16K -4.8 %, 64K -2.9 % (upstream's own build reads prompts as slowly; cause not found).

## Upstream 0.11.0+1013: fused Qwen4 decode kernels, two-minute build, two-card Muse Glimmer (merged 2026-12-28)
- No new 8.9 kernel was needed: upstream's fused router and small-window dense kernels run there as they are. Its build
  refactor broke fork code outside the conflicts: `launch_tile` takes PDL as a run-time argument, headers no longer bring
  <stdexcept> (`throw_runtime`, `throw_invalid`), and `fp8_a8_gemm_bf16` is gone with its half of the parity test.
- `combine_stream_down`'s Parts mode (Qwen4-35B-A3B's FP8 HC read, one or two rows) spills 64-184 bytes on 8.9, 0-48
  before; its cost on a real 8.9 card is unmeasured.
- CPU 279, none fail; GPU 326 (32 min): 24 skip, 4 fail with upstream's build as well (the two Mistral 5 checks,
  `ds41_vision_reserve_test`, `elastic_array_test`). 8.9 on the 5090: 290 kernel tests, the same six fail as above. SASS of
  257 files upstream's; Flash-Next identical at fp16 and int8, and its 8.9 text at int8.
- A/B, four pairs (600 W, DDR5-4800, int8 KV): decode 337.6 / 340.8 tok/s, 16K -0.7 %, 64K +0.3 %. Conv alone was slower
  in all four (-3.7 % on average, against 7 % between runs of one build; level at a fixed text with swaps off). About
  100 MiB less VRAM is free after loading (78-223 MiB against 219 and more; the server warns below 256; cause not
  looked for).

## When a new build fails on the card
An illegal-instruction or launch failure means a `__trap()` stub was launched: rerun with `CUDA_LAUNCH_BLOCKING=1`
(and `compute-sanitizer`) to find the kernel, then the runtime predicate that should have excluded it.
