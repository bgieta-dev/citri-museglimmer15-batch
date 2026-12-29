# muse_prompt_attention_full4_short: speed-up research

Question: why 79 ms per [16,4] verify at 30k (13 layers), and what lifts it. Target: RX 7900 XTX (Navi31), RADV; bench host Mesa per `benchmark-muse-glimmer.md` is 25.2.8 / 26.2.4 (which one produced the 79 ms: unknown). Retrieved 2026-12-29. Static reading only, nothing run on the GPU.

## Ranked changes

| # | change | expected gain (estimate) | how to measure |
|---|--------|--------------------------|----------------|
| 1 | Diagnose before tuning: is 79 ms taken with `CITRI_JOIN_ALL=1` / per-dispatch timestamps (each lane alone), and what are VGPRs / waves per SIMD of this SPIR-V | none itself; decides 2-5 | `RADV_DEBUG=shaderstats`; `MESA_VK_TRACE=rgp` + `RADV_THREAD_TRACE_INSTRUCTION_TIMING`; wall time of the 16 dispatches joined vs overlapped |
| 2 | If VGPRs > 240: cut to <=240 (6 waves/SIMD), or <=216 (7); no spills/scratch. 10 code words live per thread (`codesK[5]`,`codesV[5]`) plus 8 query B operands plus 8 accumulators are candidates | large only if it spills now (earlier variant: 305 VGPRs, 2 WG/WGP); else 0 | shaderstats, `diagnostics/bench-muse-attention` |
| 3 | Fewer splits for lane schedules (`SHORT_FULL_SPLITS` 48 -> 16-24): 16 overlapped lanes already give >288 workgroups | mostly the merge (op 13, 15 ms): maybe 2-10 ms; kernel itself ~0 | verify profile of op 13 + full4; output not bit-identical |
| 4 | Dequant in fewer VALU: confirm ACO emits `v_cvt_f32_ubyte*`; fold `(n+off)*scale` to fma or packed f16 | <= ~13% (dequant was 0.42 of 3.3 ms in the prompt kernel) | ablation: replace decode by constant; ISA dump; instruction count |
| 5 | Interleave next-chunk `w[]` loads between matrix instructions; verify `s_waitcnt` placement | 0-20%; AMD got 1.27x on gfx1100 GEMM, repo got 4-6% from a fetch wait fix | RGP instruction timing |

Do not bother: double buffering (repo: no gain; AMD: one buffer 1.10x faster than two on gfx1100 at 63 KB), LDS bank padding/permutation (already padded; AMD: identical timings at 16-element K), 16 waves (repo: -4..-5% layer, no batch gain), KEYS=64 (AMD K-deepening 1.04x on gfx1100), merging lanes (no shared K/V), wave specialization FA-3 style (underperforms on AMD per HipKittens, CDNA data). No source found for a 2x lever for RADV flash attention beyond fixing occupancy/spill or work distribution.

## Arithmetic [INFERENCE]
- Heads H assumed 32 (2 K/V heads x 16); not verified from GGUF metadata. Scale linearly.
- Matrix work: 16 lanes x 13 x 4 tok x H x 30000 x 128 x 2 (QK, PV) x 2 FLOP = 0.41 TFLOP => ~3.7 ms at 112 T/s (power-limited). 79 ms is ~20x that.
- KV read: 160 B per position per K/V head => ~2 GB => ~2.7 ms at 737 GB/s.
- Scaling the single-session figure (1.54 ms, 8 rows, 59k, 13 layers, `benchmark-muse-glimmer.md:259`; wording "still costs") to 16 lanes at 30k gives ~10 ms. So 79 ms points to a lane-path or measurement problem, not a hardware limit.
- Occupancy: 1536 wave32 VGPRs/SIMD, granule 24 => 240 VGPRs = 6 waves, 216 = 7, 192 = 8. LDS here = 4736 words + 512 B = 19.5 KB => 3 workgroups per CU (CU mode, 64 KiB) => 6 waves/SIMD, so LDS also caps at 6 unless staged+probe <= 16 KiB.
- The card has 96 CUs / 48 WGPs, not 144 CUs; "144" in the benchmark doc is resident workgroups (3 per WGP, WGP mode).
- Per lane, non-empty workgroups = ~47 splits x H/16 = ~94. Alone that undersubscribes (~2 waves/SIMD); 16 overlapped (~1500) fill the card. `schedule_lane_attention` marks them barrier-free unless `CITRI_JOIN_ALL=1`.

## Facts
- Peak FP16 matrix 129.1 TFLOP/s measured, int8 135.4; data-moving kernels drop clock to ~2.53 GHz; reads 737 GB/s; on RDNA3 matrix and VALU issue from the same SIMD. [src: repo `benchmark-muse-glimmer.md:371-375`]
- Prompt full layer ablation: matrix 1.84 ms, LDS operand loads +0.61, softmax +0.40, dequant +0.42; 240 VGPRs = max for 6 waves. [src: repo `benchmark-muse-glimmer.md:387`]
- Tried without gain (prompt attention): two staging buffers, 36/72 splits, 1-4 tiles ahead, 16 waves. [src: repo `benchmark-muse-glimmer.md:271-276`]
- Navi31: 768 wave64 VGPRs/SIMD, granularity = that/64, max alloc 256. [src: https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/src/amd/common/ac_gpu_info.c] (mirror, main, date unknown)
- Mesa >= 25.3 runs LDS shaders in CU mode. [src: https://github.com/chaotic-cx/mesa-mirror/commit/dd2f34c7772]
- RADV on GFX11 replicates 16-element A/B fragments into lanes 16..31; accumulators take 1 VGPR per element. [src: https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/src/amd/vulkan/nir/radv_nir_lower_cooperative_matrix.c]
- `RADV_DEBUG=shaderstats`, `MESA_VK_TRACE=rgp` exist. [src: https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/docs/envvars.rst]
- AMD FP16 GEMM on gfx1100 (HIP, W7800, 2026-10-16): hipBLASLt 63-70% of peak; software-pipelined prefetch 1.27x; one LDS buffer 1.10x over two (waves/SIMD 2->4); K depth 1.04x; padding vs XOR permutation equal. [src: https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html]
- hipEngine working ladder (decode kernels): <=96 VGPRs 16 waves, 192 8, >256 4-5; split-K only helps an undersubscribed grid. [src: https://raw.githubusercontent.com/shisa-ai/hipEngine/main/docs/RDNA3-TUNING-GUIDE.md]
- llama.cpp coopmat1 FA on discrete RDNA3: 4 subgroups, 16x16 rows per subgroup, K/V not staged for F16/BF16 flip path, q_in_regs off for hsk>64; 4-bit KV not covered. AMD scalar path: wave32 + row_split 2 + Q in registers ~2x over wave64 with dummy shmem limiter; occupancy limited to 4 subgroups/SIMD by a dummy LDS array (values "guessed, tested on RDNA2"). [src: https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp] (master, 2026-12-29)
- llama.cpp issue 33276 (2026-11-29): f16 PV sum overflows; not relevant (FP32 accumulators). [src: https://github.com/ggml-org/llama.cpp/issues/33276]
- HipKittens: producer/consumer wave specialization underperforms on CDNA3/4 (static VGPR split); 8-wave ping-pong or 4-wave interleave instead. [src: https://arxiv.org/html/2511.08083] (CDNA, not RDNA)

## Conflicts
- AMD blog: one LDS buffer beats two (large tile, HIP, LDS-bound). hipEngine lists double-buffered tile as a prefetch candidate. Repo measured no gain for this kernel family; repo ranks higher.

## Blocked
- gitlab.freedesktop.org commit and raw pages: bot check; used GitHub mirror.

## Unverified
- H=32; VGPR/waves of full4_short; how the 79 ms was timed; all gain estimates; AMD ISA guide not read; FlashAttention-2/3 papers not used as evidence (only NVIDIA context).
