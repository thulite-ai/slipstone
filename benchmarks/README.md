# Public Benchmark Suite

`run_public_bench.py` is a Python 3 standard-library-only harness (zero third-party packages) that measures any OpenAI-compatible server on the **identical client wall clock**:

1. **12-prompt suite** (`public_prompts.json`): coding, systems, math, reasoning, concise facts, grammar-constrained JSON Schema (`json_schema_extract`), and streaming `stop` enforcement (`stop_sequence_check`).
2. **Multi-depth Needle-in-a-Haystack** (`4K` / `16K` / `64K` tokens): client prefill tok/s, TTFT, and exact needle recovery.
3. **Independent-turn KV prefix cache**: cold vs warm TTFT across two unrelated user turns sharing a `~5.6K–5.9K`-token system prompt.
4. **Serving checks**: `seed` determinism and divergence, zero `X-Slipstone-Ignored` header on sampling parameters, 3-way concurrent FIFO `200 OK`, and continuous `0.5 s` `nvidia-smi` peak VRAM sampling on Linux.

Checked-in `0.2.1` sanitized reports live in [results/](results/). Pass `--sanitize` when generating reports intended for public sharing (omits host platform details and full reply text while keeping `output_sha256` and all checks), and pass `--strict` to exit `1` if any schema, stop, needle, or queue check fails.

---

## Reproducing the published `0.2.1` runs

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

If your server uses `--api-key`, set `SLIPSTONE_API_KEY` in your environment before running `run_public_bench.py`.
