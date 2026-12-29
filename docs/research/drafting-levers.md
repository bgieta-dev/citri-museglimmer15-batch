# Drafting levers for batched DFlash2 decoding

Question: remaining throughput levers for 16-session batched DFlash2 decoding (Muse Glimmer 1.5 30B INT4, one RX 7900 XTX, `[16,4]` lanes, ~80 ms verify at 30k).
Target: this repo, working tree read 2026-12-29. Sources retrieved 2026-12-29. Nothing was run on the GPU.

## What the engine already does (repo)

- DDTree-like best-first draft tree with calibrated chances (`DFlash2.tree`, `TRUST` fit on 8,500 rounds), used for lanes too: `muse_decoding.rb` `propose` -> `lib/.../rx7900xtx/dflash2.rb`. So "tree vs independent rows" is already answered: rows of a lane branch. [primary: repo]
- `[16,4]` = anchor + 3 draft nodes per session, so at most 4 tokens per round per session (3 accepted + 1 from target). `muse_batch.rb` `LAYOUTS`.
- Penalty requests use one sampled chain, not the tree (`muse_decoding.rb`).
- Upstream numbers (solo): tree +2.8% (temp 1), +7.4% (greedy) over cutoffs; branches +4.0/+7.7%; drafter overstates deep branches; online relearning of corrections -2.4..+0.9% (`benchmark-muse-glimmer.md`, "The likeliest tree").
- Lane forecast scores 7 proposals per lane (`MuseDrafter::PROPOSALS = 7`), but a lane tree has 3 nodes, so depth <= 3.

## Facts from sources

- DFlash: one forward pass per 16-token block, conditioned on target hidden features; EAGLE-3 drafts autoregressively with a shallow (1-layer) drafter. SGLang B200, concurrency 1->32, speedup falls (Qwen3-8B Math500 5.1x -> 2.8x). Paper notes long blocks raise verify cost at large batch; reducing block size can help (left as future work). https://arxiv.org/abs/2602.06036 (2026-02-05) [primary]
- DDTree: best-first heap tree from the diffusion marginals maximizes expected accepted length under the factorized drafter distribution; marginals are not path-conditioned; speedup peaks at budget 256-512 on Qwen3-8B/H200, batch of one. https://arxiv.org/abs/2604.12989 (2026-04-14) [primary]
- DFlash 2: adds coherent path selection over per-position candidates and two-tap dynamic convolution. https://paperswithcode.co/paper/109466 (2026-08-17) [single, aggregator summary]
- llama.cpp DFlash2 merged, PR #27342 (2026-08-27); PR table is concurrency 1 only (Qwen3.8-27B, M5 Pro: 1.77-1.85x). https://github.com/ggml-org/llama.cpp/pull/27342 [primary]
- Meta: DFlash2 "helps most for single requests and small batches"; keep n-max 15; shorter drafts slower in their tests (llama.cpp/vLLM/SGLang, not this engine). https://dev.meta.ai/docs/muse-glimmer/spec-decode (undated) [primary]
- D-cut: at high concurrency, ranks draft positions across requests by prefix-product confidence and verifies a global budget picked from a profiled cost curve; average speedup 1.26x -> 1.65x at high concurrency; at bs 64 plain DFlash falls below autoregressive (Qwen3-8B, H20). Confidence-acceptance is monotonic but not calibrated. https://arxiv.org/html/2607.14647v1 (2026-07) [primary, CUDA]
- CurveK: online shared draft length from per-position acceptance estimates of the batch, throughput peak of (1+L(k))/(1+k c_r). https://arxiv.org/html/2612.05252 (2026-12) [primary, AR drafters / CUDA]
- TETRIS: selects draft tokens to verify across a batch. https://aclanthology.org/2025.acl-long.1598.pdf (2025) [snippet only]
- Hybrid Spark: model drafter + n-gram copy; per request one chain picked on GPU, copy chain needs a fitted acceptance estimator; long copies (>30 token match) >99% acceptance per position, short copies 86-96%. Gains are on editing workloads and against DSpark, not DFlash2. https://arxiv.org/html/2611.05611v1 (2026-11) [primary, version mismatch]
- DFlash2 + n-gram chaining for vLLM: author puts chaining at ~10% single-stream (RTX, 160k context). https://github.com/Dmtrii-tesla/dflash2-ngram-vllm [single]
- llama.cpp `draft-dflash` (v1) acceptance collapses under 8-16 concurrent sequences on gfx1151; closed "not planned". https://github.com/ggml-org/llama.cpp/issues/27117 (2026-08) [primary; DFlash v1]

## Published Glimmer benchmarks

No published measurement of llama.cpp DFlash2 with batched *drafting and verify* comparable to 16 x 32k on a 7900 XTX was found.
- RTX 4090, llama.cpp ef5421c, one slot: 219-242 decode tok/s, acceptance 33-37% on exact-answer tasks; flag shown is `--spec-type draft-dflash`. https://ramgpt.org/articles/muse-glimmer-15-30b-rtx4090-dflash2-benchmark/ (2026-12-28) [single, 3rd party]
- Aggregator of 65 runs: 2x DGX Spark llama.cpp 8K x 8 concurrency 64.1 tok/s; vLLM DGX Spark C64 code 1273 tok/s aggregate. https://github.com/lifeidle/muse-glimmer-1.5-30b-benchmarks (data 2026-12-20) [single, aggregator; other hardware]

## Ranked experiments (gains are [INFERENCE] guesses, not measured)

Common protocol: `tools/run_sessions.rb --concurrency 16 --context 32768 --batch`, seeds 1-4, temperature 0 and 1, predictable + prose prompts. Report tok/s, tokens per round per session, ms per round split draft / verify / CPU. Same committed text is not guaranteed across layouts, so compare >=4 seeds; check answers with `tools/quality.rb`.

0. Instrument (gate for all below). Per round and lane: accepted depth, chosen nodes' calibrated chance, branch hit; drafter ms at 16 lanes. Gain 0. Decides: if mean accepted depth is near 3, rows are the cap; if near 1, rows 3-4 are waste.
1. Score only 3 lattice rows per lane in the 16-lane forecast. Identical tree (3 nodes cannot reach depth > 3; verify by equal ids). Head rows 112 -> 48 per round. Gain 1-4% if the lane head is several ms. Measure: `tools/drafter_time.rb` with `CITRI_PROFILE_MODE=4` before/after.
2. Offline replay: rows-per-lane sweep and global budget (D-cut/CurveK). From logs of exp 0, with the lane's lattice saved, grow 7-node trees per lane, then simulate uniform 1/3/7 nodes and a global best-first merge of all lanes' nodes by calibrated chance (best-first order makes the merge trivial). Combine with measured ms per layout. No GPU kernel work. Gates 3 and 4.
3. Per-round layout choice `[16,2]` / `[16,4]` / `[16,8]` from summed node chances vs measured ms (throughput max of expected tokens / round ms, like `WIDE_GAIN`/pace solo). Needs `[16,2]`, `[16,8]` kernels. Gain 0-20%, sign depends on cost curve: first measure verify ms for the three layouts; if `[16,2]` costs > ~75% of `[16,4]`, drop the narrow side.
4. Ragged rows per lane at fixed 64 (give confident lanes 6, weak lanes 2). Only if exp 2 shows >10% more tokens per round than uniform. Cost: lane kernels assume fixed rows per lane; large change. Gain 5-20% tokens/round.
5. Copy (n-gram) candidates as tree nodes. With 3 nodes a copy chain mostly duplicates the tree; value appears only with chains longer than 3, i.e. after exp 3/4. Replay offline first: fraction of rounds where context suffix match predicts tokens the tree missed. Gain ~0-5% on prose, more on edit/code-rewrite. Free of drafter cost (CPU).
6. Refit `TRUST` on 16-lane, depth<=3 logs (batched kernels round differently). Upstream found small effects; gain 0-2%. Measure in replay.

Not worth it here:
- Skip / prune low-confidence lanes alone: fixed lane layout dispatches the same work unless the layout shrinks.
- Extra small-model drafter: needs VRAM (~24 GB already at 16 sessions) and a matching-trained drafter; DFlash2 forecast is already shared across lanes.
- Sharing target hidden states across sessions: DFlash already reuses the target's tapped features; cross-session reuse only with identical prefixes (prefill, not verify).
- EAGLE-3 / Medusa drafters: need training for this target; autoregressive (EAGLE-3) drafting costs a pass per depth.

## Unverified

- All gain figures. TETRIS from snippet. DFlash 2 paper itself not read. Medusa only abstract (https://arxiv.org/abs/2401.10774); EAGLE-3 only via DFlash paper.
- Current 16-lane acceptance and drafter time: not found in repo docs.
