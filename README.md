# Citri for Muse Glimmer 1.5, with batched decoding

An experimental fork of [kazuho/citri-museglimmer15-rx7900xtx](https://github.com/kazuho/citri-museglimmer15-rx7900xtx), which runs Meta's Muse Glimmer 1.5 30B (INT4) with a DFlash drafter on one RX 7900 XTX. All of the engine is Kazuho Oku's work; this fork adds one thing.

Upstream `--parallel` makes requests take turns, so total throughput does not grow with more requests. With `--enable-batch-decode`, up to sixteen requests decode in the same GPU run: 4 sessions as a `[4,4]` lane layout (16 rows), 5 to 8 as `[8,4]` (32 rows), 9 to 16 as `[16,4]` (64 rows). With `--parallel 8`, `--context-size 131072` is required for 8 resident sessions to fit in 24 GB; with `--parallel 16`, use `--context-size 49152` (32768 is the largest that still leaves headroom for 16 sessions at ~24 GB total).

## Results

Total generated tokens/s across all requests, on one RX 7900 XTX (Mesa 25.2.8), against upstream `b8746f5` with the same models and flags.

| Load | Upstream | This fork | Change |
| --- | ---: | ---: | ---: |
| Short prompt, 1 request | 88 | 86 | 0.97x |
| Short prompt, 2 requests | 101 | 140 | 1.40x |
| Short prompt, 4 requests | 96 | 212 | 2.21x |
| 18k-token prompt, 1 request | 160 | 110 | n/a |
| 18k-token prompt, 4 requests | 143 | 286 | 2.01x |
| Short prompt, 8 requests | 106 | 238 | 2.25x |
| 18k-token prompt, 8 requests | 178 | 310 | 1.74x |
| 32k-token prompt, 8 requests | - | 332 | - |
| Short prompt, 16 requests | 95 | 304 | 3.20x |
| 18k-token prompt, 16 requests | 129 | 367 | 2.84x |
| 32k-token prompt, 16 requests | 134 | 389 | 2.91x |
| 49k-token prompt, 16 requests | — | 265 | — |

Re-measured 2026-12-29 after span-4 lane attention, the shared 32-column drafter head, the `[8,4]` eight-lane layout, shared 8-lane BF16 projections, the `[16,4]` sixteen-lane layout and splitting the 256-token verify projections into two 128-token dispatches (8/16-request rows and the 18k 16-request row; the 4-request, 1-request and 49k rows predate the split). The 18k 1-request row is not comparable: this fork's run stopped after 206 of 700 tokens. The 1-request rows are noisy (single runs, temperature 1); the 4-, 8- and 16-request rows are the batching gain. 16-request rows use `run_sessions.rb` (32k prompt, 512 tokens each, seeds 1 and 2) because the HTTP bench only drives up to 8 concurrent requests.

- Conditions: `--parallel 4` (4-request rows) or `--parallel 8 --gpu-sessions 8 --context-size 131072 --disable-vision` (8-request rows), temperature 1, 700 tokens per answer, models `Plato-v2-Fast` INT4 with the `Plato-v4` DFlash drafter from [smoothovalrock](https://huggingface.co/smoothovalrock/Muse-Glimmer-1.5-30B-Plato-v2-GGUF) (check their licence). 16-request rows use a 32k or 49k prompt and 512 tokens per answer at temperature 1, seeds 1, 2 (`tools/run_sessions.rb --concurrency 16 --context 32768 --batch`).
- Short-prompt rows are the mean of two runs, 18k rows are one run. Throughput depends heavily on the text, as it does with any drafter.
- Prompt processing is unchanged (18k tokens in 15.6 s on both).
- Tried, no gain (reverted): KSPLIT=2 on the 64-token verify kernels; 64-token vchunks instead of 128; full-cache lane attention with 24 instead of 48 splits; ring attention with 6 or 16 instead of 12 splits.
- Reproduce with `python3 tools/http_bench.py NAME` against a server on port 8090.

## Output is not identical to solo decoding

A request decoded in a batch can produce different tokens than the same request alone, also at temperature 0: the batched kernels round differently. On 46 short tasks with checkable answers, accuracy was (4-lane = 4 sessions, 8-lane = 8 sessions, 16-lane = 16 sessions):

| Setting | Alone | 4 lanes | 8 lanes | 16 lanes |
| --- | ---: | ---: | ---: | ---: |
| Temperature 0 | 0.978 | 0.957 | 0.913 | 0.957 |
| Temperature 1, seed 1 | 0.891 | 0.957 | 0.804 | 0.826 |
| Temperature 1, seed 2 | 0.891 | 0.935 | 0.826 | 0.891 |

This is a small sample. It shows no large loss, not that the two are equal. Do not use batching if you need reproducible output.

## Requirements

- RX 7900 XTX (24 GB). Nothing else was tested.
- Linux with Ruby 3.2 or later and its headers, Git, CMake, GNU Make, a C and C++ compiler with OpenMP, Vulkan headers and loader, and `glslc` from shaderc 2025.2 or later.

## Build and run

Both forks are needed, side by side, with the core in a directory named `citri`.

```sh
gem install rack rackup webrick rake
git clone https://github.com/bgieta-dev/citri-batch.git citri
git clone https://github.com/bgieta-dev/citri-museglimmer15-batch.git
git -C citri submodule update --init
git -C citri-museglimmer15-batch submodule update --init
(cd citri && rake chat_ui)
cd citri-museglimmer15-batch
rake
ruby ../citri/bin/citri -I lib -e MuseGlimmer15/RX7900XTX --listen 127.0.0.1:8080 \
  --parallel 4 --enable-batch-decode --disable-vision
```

Model files are chosen with `-m` and `--draft`; without them the upstream defaults are downloaded. The server has no authentication, so keep it on loopback.

## When batching is off

The server prints a warning and takes turns, as upstream does, when:

- there is no drafter, or the drafter shares GPU memory;
- image input is on (pass `--disable-vision`);
- `--parallel` is 1;
- the GPU holds fewer sessions than `--parallel`.

A request that is close to the end of its context window also decodes alone.

## Notes

- `tools/cpu-check.sh` (needs `CITRI_HOST`) and `tools/gpu-window.sh` are development scripts that assume the author's setup.
- All other options and the underlying engine benchmarks are described [upstream](https://github.com/kazuho/citri-museglimmer15-rx7900xtx) and in [benchmark-muse-glimmer.md](benchmark-muse-glimmer.md).

## Licence

MIT, as upstream. Copyright (c) 2026 Kazuho Oku.
