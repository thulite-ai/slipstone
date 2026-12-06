//! our own engine for the model Inkling 2 Mini, its text side: everything between text and
//! token ids, ported one to one from the patched Ollama 0.40.17 Go engine (build
//! 0.40.17 with local patches). Ported from Ollama (MIT licence), see LICENSE-ollama; each module names
//! the Go file it was ported from.
//!
//! * [`tokenizer`]: `mlxrunner/tokenizer` (`tokenizer.json` loading, the pre-tokenizer stages,
//!   NFC, byte-level and `SentencePiece` BPE, decode) and `mlxrunner/utf8_buffer.go`.
//! * [`renderers`]: model/renderers/inkling2.go, with what it needs of renderer.go and json.go:
//!   messages, tools and the thinking setting to the exact prompt.
//! * [`parsers`]: model/parsers/inkling2.go, with what it needs of parsers.go: the streamed text
//!   back into thinking, answer and tool calls.
//! * [`think_budget`]: the plain logic of `mlxrunner/think_budget.go`.
//! * [`api`]: the minimum of Ollama's api types these need, as plain structs.
//! * [`go_json`]: the parts of Go's encoding/json the Go code's bytes depend on.
//!
//! No tensors, no MLX, no I/O but the vocabulary bytes a caller hands in.
#![forbid(unsafe_code)]

/// The minimum of Ollama's api and types/model packages, as plain structs.
pub mod api;
/// The parts of Go's encoding/json (and the renderer's json.go) the Go code's bytes depend on.
pub mod go_json;
/// The Inkling 2 output parser.
pub mod parsers;
/// The Inkling 2 prompt renderer.
pub mod renderers;
/// The plain logic of the opt-in thinking budget.
pub mod think_budget;
/// The tokenizer for Hugging Face tokenizer.json vocabularies.
pub mod tokenizer;

pub use go_json::Error;
