# Public Benchmark Suite

`run_public_bench.py` is a Python 3 standard-library-only harness (zero third-party packages) that measures any OpenAI-compatible server on the **identical client wall clock**:

1. **12-prompt suite** (`public_prompts.json`): coding, systems, math, reasoning, concise facts, grammar-constrained JSON Schema (`json_schema_extract`), and streaming `stop` enforcement (`stop_sequence_check`).
2. **Multi-depth Needle-in-a-Haystack** (`4K` / `16K` / `64K` tokens): client prefill tok/s, TTFT, and exact needle recovery.
3. **Independent-turn KV prefix cache**: cold vs warm TTFT across two unrelated user turns sharing a `~5.6K–5.9K`-token system prompt.
4. **Serving checks**: `seed` determinism and divergence, zero `X-Slipstone-Ignored` header on sampling parameters, 3-way concurrent FIFO `200 OK`, and continuous `0.5 s` `nvidia-smi` peak VRAM sampling on Linux.

Checked-in sanitized reports live in [results/](results/) (`0.2.1` CUDA/Inkling reports plus Apple M6 Bonsai Metal 4 reports). Pass `--sanitize` when generating reports intended for public sharing (omits host platform details and full reply text while keeping `output_sha256` and all checks), and pass `--strict` to exit `1` if any schema, stop, needle, or queue check fails.

---

## Reproducing the published runs

### 1. Ternary-Bonsai-2.5-27B on NVIDIA CUDA (`262K` ctx, sampled, reasoning off)

Start the server (MTP):
```sh
slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --bind 127.0.0.1:8080 --ctx-size 262144 --max-output-tokens 24576 \
  --draft-len 7 --draft-adapt --prefill-batch 256 \
  --sample --sampled-draft --prefix-slots 4
```
(For the plain non-speculative baseline, replace `--draft-len 7 --draft-adapt --sampled-draft` with `--draft-len 0`.)

Run the harness in a second terminal:
```sh
python3 benchmarks/run_public_bench.py \
  --base-url http://127.0.0.1:8080 \
  --model bonsai-2.5-27b \
  --label slipstone-bonsai-mtp-sampled \
  --mode sampled --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.05 --seed 42 \
  --reasoning-effort none \
  --needle-depths 4096 16384 65536 \
  --prefix-tokens 4096 \
  --sanitize --strict \
  --out /tmp/slipstone-bonsai-mtp-sampled.json
```

### 2. Inkling 2 Mini on Apple Silicon Metal 4 (`1M` ctx, greedy)

Start the server (DFlash2):
```sh
slipstone serve \
  --model models/inkling \
  --bind 127.0.0.1:8080 --ctx-size 1048576 \
  --dflash2-dir models/inkling-dflash2/dflash2 --dflash2-softcap 30.0 --draft-len auto
```
(For plain greedy, omit the three `--dflash2*` / `--draft-len` flags.)

Run the harness:
```sh
python3 benchmarks/run_public_bench.py \
  --base-url http://127.0.0.1:8080 \
  --model inkling-2-mini \
  --label slipstone-inkling-m6-dflash2 \
  --mode greedy \
  --needle-depths 4096 16384 65536 \
  --prefix-tokens 4096 \
  --sanitize --strict \
  --out /tmp/slipstone-inkling-m6-dflash2.json
```

To verify exact greedy parity between `dflash2` and `plain`, compare `output_sha256` across all 12 prompts in the two JSON files.

### 3. Inkling 2 Mini on NVIDIA CUDA (`196K` ctx, `dspark Q8_0`, greedy)

Start the server:
```sh
slipstone serve \
  --model models/inkling \
  --bind 127.0.0.1:8080 --ctx-size 196608 \
  --draft-gguf models/dspark-Inkling-2-Mini-Q8_0.gguf
```

Run the harness:
```sh
python3 benchmarks/run_public_bench.py \
  --base-url http://127.0.0.1:8080 \
  --model inkling-2-mini \
  --label slipstone-inkling-cuda \
  --mode greedy --reasoning-effort low \
  --needle-depths 4096 16384 65536 \
  --prefix-tokens 4096 \
  --sanitize --strict \
  --out /tmp/slipstone-inkling-cuda.json
```

### 4. Ternary-Bonsai-2.5-27B on Apple Silicon Metal 4 (`64K` ctx, sampled, reasoning off)

Start the server (MTP, `q4_0` KV):
```sh
slipstone serve \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --alias bonsai-2.5-27b \
  --bind 127.0.0.1:8080 --ctx-size 65536 \
  --draft-len 7 --draft-adapt --sample --sampled-draft \
  --prefix-slots 4 --prefix-ram-mib 512 --max-sessions 4
```
(For the plain non-speculative baseline in [results/slipstone-bonsai-metal-plain-sampled.json](results/slipstone-bonsai-metal-plain-sampled.json), replace `--draft-len 7 --draft-adapt --sampled-draft` with `--no-mtp`, and run `run_public_bench.py` with `--label slipstone-bonsai-metal-plain-sampled --needle-depths --skip-prefix-cache --out /tmp/slipstone-bonsai-metal-plain-sampled.json`.)

Run the harness in a second terminal (use `--needle-depths 4096 16384` at `64K` ctx since the `64K` needle prompt exceeds `65,536` tokens):
```sh
python3 benchmarks/run_public_bench.py \
  --base-url http://127.0.0.1:8080 \
  --model bonsai-2.5-27b \
  --label slipstone-bonsai-metal-mtp-sampled \
  --mode sampled --reasoning-effort none \
  --needle-depths 4096 16384 \
  --prefix-tokens 4096 \
  --sanitize --strict \
  --out /tmp/slipstone-bonsai-metal-mtp-sampled.json
```

For the built-in 64K single-process greedy + sampled MTP benchmark:
```sh
slipstone bench \
  --model models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf \
  --ctx-size 65536 --max-tokens 128 --draft-len 7 --sampled-draft \
  --out /tmp/slipstone-bonsai-metal-bench-64k.json
```

To compare opt-in `Twig` tree speculation on Metal 4, add `--tree-draft` to `slipstone bench` or `slipstone serve`. To test `.slipsnap` (`SinkState` + `KVTC`) prefix compression and disk hibernation on Bonsai (Metal 4 or CUDA), add `--prefix-codec balanced --snapshot-dir /tmp/slipstone-snaps` (after `mkdir -m 700 /tmp/slipstone-snaps`) and inspect `"snapshot_cache"` in `GET /v1/stats`.

If your server uses `--api-key`, set `SLIPSTONE_API_KEY` in your environment before running `run_public_bench.py`.

---

## Differential parity harness (`diff_parity.py`)

`diff_parity.py` is a zero-dependency Python 3 stdlib tool for checking token-by-token logprob, JSON Schema, and warm prefix-cache parity across OpenAI-compatible servers (such as Slipstone vs vLLM or `llama-server`):

```sh
# 1. Offline self-test (in-process loopback mocks; no GPU needed)
python3 benchmarks/diff_parity.py --self-test

# 2. Cold vs warm prefix-cache parity on a running Slipstone server
python3 benchmarks/diff_parity.py prefix \
  --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
  --max-tokens 64 --top-logprobs 10

# 3. Cross-engine parity against a live reference OpenAI-compatible endpoint
python3 benchmarks/diff_parity.py compare \
  --ref-url http://127.0.0.1:8000 --ref-model bonsai-2.5-27b \
  --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
  --max-tokens 64 --top-logprobs 10

# 4. Single-GPU two-pass cross-engine parity (record reference, swap servers, compare)
python3 benchmarks/diff_parity.py record \
  --ref-url http://127.0.0.1:8000 --ref-model bonsai-2.5-27b \
  --max-tokens 64 --top-logprobs 10 --sweep-lengths 512,2048 --out /tmp/ref-run.json
python3 benchmarks/diff_parity.py compare \
  --ref-file /tmp/ref-run.json \
  --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
  --max-tokens 64 --top-logprobs 10 --sweep-lengths 512,2048 --out /tmp/diff-compare.json

# 5. Same-seed repeatability & seed+1 sanity check (`--deterministic` mode)
python3 benchmarks/diff_parity.py repeatability \
  --cand-url http://127.0.0.1:8080 --cand-model bonsai-2.5-27b \
  --trials 3 --max-tokens 64 --top-logprobs 10
```

Exits `0` when every prompt passes exact token-match, symmetric KL, chosen-logprob drift, probability cosine, strict JSON Schema, and (in `prefix` mode) warm cache-hit thresholds, and `1` on any divergence or missing logprob/schema violation. Reports `first_divergence_diagnostics` (`ref_top1_margin`, `cand_top1_margin`, `near_tie_flip`, `sym_kl_nats`, `prob_cosine`) whenever two engines diverge on a near-tie. A sanitized single-GPU two-pass comparison between `slipstone --deterministic` and Prism ML `llama-server` (`prism-b12232`) is checked into [results/diff-parity-bonsai-cuda-vs-llama.json](results/diff-parity-bonsai-cuda-vs-llama.json).
