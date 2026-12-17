# Contributing

Thanks for looking. Before starting a large change or a new model architecture, open an issue first so we can agree on scope. A few rules keep this codebase the way it is.

## The rules

1. **No dependencies.** The workspace is three crates and nothing else.
   `sh scripts/check-zero-deps.sh` must pass. If you need something a crate
   would give you, write the small piece you need.
2. **Unsafe only in `crates/engine/src/ffi`**, and every `unsafe` block gets
   a `// SAFETY:` comment saying why it holds. `crates/engine/tests/lints.rs`
   reads every `.rs` file of the three crates (`src/`, `tests/`,
   `examples/`, `benches/`, `build.rs`) as code, comments and literals
   aside, and fails on an `unsafe` or a loosened `unsafe_code` lint outside
   `src/ffi`, or on a file it can't read.
3. **Kernels are authored directly as PTX and MSL text.** No `nvcc`, no build
   scripts, no generated binaries in the tree. `crates/engine/tests/kernel_verify.rs`
   statically audits every PTX and MSL module in `crates/engine` during `cargo test`.
4. **Fail closed.** Code that reads a file, a request or a model refuses
   what it doesn't understand instead of guessing.
5. **Every change keeps `cargo fmt`, `cargo clippy -D warnings` and the
   tests clean** on Linux, and `cargo clippy` clean for
   `aarch64-apple-darwin`.

## Checks to run

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
sh scripts/check-zero-deps.sh
sh scripts/leak-scan.sh
python3 benchmarks/diff_parity.py --self-test
sh scripts/build-release.sh
sh scripts/smoke.sh ./target/release/slipstone
# Fuzzing (zero-dep CI corpus runs inside `cargo test --workspace --locked`)
cargo test --release --locked -p slipstone-engine --test fuzz_corpus -- --ignored --nocapture
```

`scripts/build-release.sh` builds the release binary with local paths
(the checkout, `CARGO_HOME`, `HOME` and the toolchain's `rust-src` copy)
mapped out of it, then fails if `strings` finds an absolute home path in
it. Ship only binaries it built. `leak-scan.sh` holds generic checks only;
point `SLIPSTONE_LEAK_EXTRA` at a pattern file kept outside the
repository to scan the tree (and, with `build-release.sh`, the binary)
for names of your own.

On Linux without a Mac you can still type-check the Metal code:

```sh
rustup target add aarch64-apple-darwin
cargo clippy --workspace --all-targets --target aarch64-apple-darwin -- -D warnings
```

## GPU and real-model tests

Tests that need a GPU look for one and return early when there isn't one,
so `cargo test` passes on any machine. On an NVIDIA box (compute
capability 8.0 or newer) they run the kernels against `f64` CPU
references. On an Apple Silicon Mac with Metal 4 the Metal tests do the
same; set `SLIPSTONE_REQUIRE_METAL=1` to fail instead of skipping if a
Metal 4 device is unavailable. You can also compare numerical traces
across backends with `slipstone trace record` and `slipstone trace compare`.

Tests that need real model files read their paths from the environment.
Most are `#[ignore]`d; a few that only check files when present return early
and pass when the variable is unset, so a green `cargo test` does not mean
the real-model checks ran:

| Variable | What it points at |
|---|---|
| `SLIPSTONE_TEST_BONSAI_GGUF` | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` |
| `SLIPSTONE_TEST_INKLING_DIR` | an Inkling 2 Mini checkpoint from `slipstone repack` |
| `SLIPSTONE_TEST_INKLING_TOKENIZER_DIR` | the folder with Inkling 2 Mini's `tokenizer.json` |
| `SLIPSTONE_TEST_DSPARK_GGUF`, `SLIPSTONE_TEST_DSPARK_Q4_GGUF`, `SLIPSTONE_TEST_DSPARK_DIR` | the dspark drafter GGUFs |
| `SLIPSTONE_TEST_DFLASH2_DIR` | the NVFP4 DFlash2 drafter folder |
| `SLIPSTONE_TEST_MMPROJ_GGUF` | `mmproj-BF16.gguf` |
| `SLIPSTONE_TEST_QWEN36_GGUF` | a Qwen3.6-35B-A3B GGUF (layout checks only) |
| `SLIPSTONE_TEST_REFERENCE_TOKENIZER`, `SLIPSTONE_TEST_REFERENCE_MODEL`, `SLIPSTONE_TEST_JSON_DIR`, `SLIPSTONE_TEST_GO_SRC` | reference data for the tokenizer and JSON parity tests |

Run the ignored ones with `cargo test --release -- --ignored <name>`.

## Licence

slipstone is MIT OR Apache-2.0. By sending a change you agree it's licensed
the same way.
