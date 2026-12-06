// The plain logic of Ollama's mlxrunner/think_budget.go (the opt-in thinking
// cap): the environment switches, the counting, and the decision when the cap is hit.
// Ported from Ollama (MIT licence), see LICENSE-ollama.
//
// Not here: `forceTokenLogits` (the logit mask is a tensor operation:
// the caller masks the logits to the token `next_forced` returns) and the body of
// `grammarAllowsSequence` (the grammar's accept-and-roll-back probe, behind [`GrammarProbe`]).
// Go's `slog` lines are not written: this crate logs nothing.
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "a one-to-one port of Go's counters: token counts far below i64's range, and an index kept below the close sequence's length, as in the Go code"
)]

use crate::Error;
use crate::api::ThinkBudgetFrame;
use crate::tokenizer::Tokenizer;

/// The refusal of a hexadecimal `SLIPSTONE_THINK_MAX_FRACTION`.
pub const HEX_FRACTION_REFUSED: &str =
    "SLIPSTONE_THINK_MAX_FRACTION: hexadecimal spelling is not accepted";

/// The refusal of a `SLIPSTONE_THINK_MAX_FRACTION` that contains an underscore.
pub const UNDERSCORE_FRACTION_REFUSED: &str =
    "SLIPSTONE_THINK_MAX_FRACTION: underscore spelling is not accepted";

/// `thinkBudgetConfig`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ThinkBudgetConfig {
    /// `enabled`.
    pub enabled: bool,
    /// `hasFraction`.
    pub has_fraction: bool,
    /// `maxFraction`.
    pub max_fraction: f64,
    /// `reserveTokens`.
    pub reserve_tokens: i64,
}

/// The runner's environment reader: `SLIPSTONE_THINK_MAX_FRACTION` and `SLIPSTONE_THINK_RESERVE_TOKENS` from the
/// environment. Both unset leaves the cap completely disabled.
///
/// # Errors
/// As [`think_budget_config_from`].
pub fn think_budget_config_from_env() -> Result<ThinkBudgetConfig, Error> {
    let fraction = std::env::var("SLIPSTONE_THINK_MAX_FRACTION").unwrap_or_default();
    let reserve = std::env::var("SLIPSTONE_THINK_RESERVE_TOKENS").unwrap_or_default();
    think_budget_config_from(&fraction, &reserve)
}

/// The parsing half of The runner's environment reader, for the two variables' values (empty when
/// unset). A value Go ignores (with a warning there) is ignored here.
///
/// # Errors
/// Two named departures from Go, for the two spellings Go's `strconv.ParseFloat` accepts and
/// Rust's `f64` parser does not (Go 1.26.10 strconv/number.go:71-72; internal/strconv/atof.go
/// `readFloat` and `underscoreOK`): a fraction that, after an optional sign, begins with `0x` or
/// `0X` is refused with [`HEX_FRACTION_REFUSED`], and one that contains an underscore with
/// [`UNDERSCORE_FRACTION_REFUSED`] (also where Go refuses it, as in `_0.5` or `0.5_`). This crate
/// refuses them loudly instead of parsing them, and never reads them as "no cap". Every other
/// spelling, the reserve count's included, gives Go's outcome (the tests walk them).
pub fn think_budget_config_from(fraction: &str, reserve: &str) -> Result<ThinkBudgetConfig, Error> {
    let mut cfg = ThinkBudgetConfig::default();
    let s = fraction.trim();
    let unsigned = s.strip_prefix(['+', '-']).unwrap_or(s);
    if unsigned.starts_with("0x") || unsigned.starts_with("0X") {
        return Err(Error(HEX_FRACTION_REFUSED.to_owned()));
    }
    if s.contains('_') {
        return Err(Error(UNDERSCORE_FRACTION_REFUSED.to_owned()));
    }
    if !s.is_empty()
        && let Ok(f) = s.parse::<f64>()
        && !f.is_nan()
        && !f.is_infinite()
        && f > 0.0
        && f < 1.0
    {
        cfg.has_fraction = true;
        cfg.max_fraction = f;
        cfg.enabled = true;
    }
    let s = reserve.trim();
    if !s.is_empty()
        && let Ok(n) = s.parse::<i64>()
        && n >= 0
    {
        cfg.reserve_tokens = n;
        if n > 0 {
            cfg.enabled = true;
        }
    }
    Ok(cfg)
}

/// `thinkBudgetPhase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThinkBudgetPhase {
    /// `thinkPhaseClosed`.
    Closed,
    /// `thinkPhaseWaitOpen`.
    WaitOpen,
    /// `thinkPhaseActive`.
    Active,
    /// `thinkPhaseForcing`.
    Forcing,
}

/// The grammar's side of `grammarAllowsSequence`: whether the grammar, from its current state,
/// accepts every token of `tokens`, leaving its state as it was. A grammar that is not
/// constraining answers `true`. The grammar piece implements it.
pub trait GrammarProbe {
    /// `grammarAllowsSequence(g, tokens)`.
    fn allows_sequence(&mut self, tokens: &[i32]) -> bool;
}

/// `thinkBudget`: whether a request is inside a thinking frame and, once the thinking budget is
/// reached, which of the model's exact thinking-close tokens to force next.
pub struct ThinkBudget<'t> {
    tok: &'t Tokenizer,
    phase: ThinkBudgetPhase,
    open: String,
    open_buf: String,
    natural_close: Vec<String>,
    max_close_len: usize,
    tail: String,
    close_tokens: Vec<i32>,
    max_think: i64,
    generated: i64,
    force_idx: usize,
    triggered: bool,
}

/// `newThinkBudget` with the configuration read from the environment.
///
/// # Errors
/// A setting [`think_budget_config_from_env`] refuses.
pub fn new_think_budget<'t>(
    frame: Option<&ThinkBudgetFrame>,
    tok: Option<&'t Tokenizer>,
    requested_num_predict: i64,
    effective_num_predict: i64,
) -> Result<Option<ThinkBudget<'t>>, Error> {
    Ok(new_think_budget_with(
        think_budget_config_from_env()?,
        frame,
        tok,
        requested_num_predict,
        effective_num_predict,
    ))
}

/// `newThinkBudget`: a per-request controller, or `None` when disabled, unframed, or the
/// requested output budget has no headroom to cap. `requested_num_predict` is the caller's
/// pre-cap `NumPredict`; `effective_num_predict` the post-context-cap limit.
#[must_use]
pub fn new_think_budget_with<'t>(
    cfg: ThinkBudgetConfig,
    frame: Option<&ThinkBudgetFrame>,
    tok: Option<&'t Tokenizer>,
    requested_num_predict: i64,
    effective_num_predict: i64,
) -> Option<ThinkBudget<'t>> {
    let (frame, tok) = (frame?, tok?);
    if !cfg.enabled || frame.force_close.is_empty() {
        return None;
    }
    if requested_num_predict <= 0 || effective_num_predict <= 0 {
        return None;
    }

    let close_tokens = tok.encode(&frame.force_close, false);
    if close_tokens.is_empty() {
        return None;
    }
    let vocab_size = tok.vocab_size();
    for &id in &close_tokens {
        if id < 0 || usize::try_from(id).map_or(true, |i| i >= vocab_size) {
            return None;
        }
    }

    let mut reserve = cfg.reserve_tokens;
    if cfg.has_fraction {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_precision_loss,
            reason = "Go's int(math.Floor(f * float64(n))) for a token count"
        )]
        let frac_limit = (cfg.max_fraction * effective_num_predict as f64).floor() as i64;
        let frac_reserve = effective_num_predict - frac_limit;
        if frac_reserve > reserve {
            reserve = frac_reserve;
        }
    }
    if reserve <= 0 || effective_num_predict <= reserve {
        return None;
    }
    let close_len = i64::try_from(close_tokens.len()).ok()?;
    let max_think = effective_num_predict - reserve - close_len;
    if max_think <= 0 {
        return None;
    }

    let mut natural_close = Vec::with_capacity(frame.natural_close.len());
    let mut max_close_len = 0;
    for m in &frame.natural_close {
        if m.is_empty() {
            continue;
        }
        natural_close.push(m.clone());
        if m.len() > max_close_len {
            max_close_len = m.len();
        }
    }

    let mut phase = ThinkBudgetPhase::Active;
    if !frame.starts_in_thinking {
        if frame.open.is_empty() {
            return None;
        }
        phase = ThinkBudgetPhase::WaitOpen;
    }

    Some(ThinkBudget {
        tok,
        phase,
        open: frame.open.clone(),
        open_buf: String::new(),
        natural_close,
        max_close_len,
        tail: String::new(),
        close_tokens,
        max_think,
        generated: 0,
        force_idx: 0,
        triggered: false,
    })
}

impl ThinkBudget<'_> {
    /// `active`.
    #[must_use]
    pub fn active(&self) -> bool {
        self.phase != ThinkBudgetPhase::Closed
    }

    /// `mustPark`: speculative decoding must park into pipelined single-token decoding so
    /// forced close tokens can be logit-masked in lockstep.
    #[must_use]
    pub fn must_park(&self) -> bool {
        self.phase == ThinkBudgetPhase::Forcing
            || (self.phase == ThinkBudgetPhase::Active && self.generated >= self.max_think)
    }

    /// `draftCap`: bounds the next speculative round's draft length so one round (up to d+1
    /// tokens) cannot overshoot the cap; `-1` when uncapped.
    #[must_use]
    pub fn draft_cap(&self) -> i64 {
        if self.phase == ThinkBudgetPhase::Closed {
            return -1;
        }
        if self.phase == ThinkBudgetPhase::Forcing {
            return 0;
        }
        (self.max_think - self.generated - 1).max(0)
    }

    /// `observe`: advances the tracker over one committed output token.
    pub fn observe(&mut self, id: i32) {
        match self.phase {
            ThinkBudgetPhase::WaitOpen => {
                self.generated += 1;
                self.open_buf.push_str(&self.tok.decode(&[id]));
                if self.open_buf.starts_with(&self.open) {
                    let remainder = self.open_buf[self.open.len()..].to_owned();
                    self.open_buf.clear();
                    self.phase = ThinkBudgetPhase::Active;
                    if !remainder.is_empty() {
                        self.consume_thinking_text(&remainder);
                    }
                } else if !self.open.starts_with(&self.open_buf) {
                    // The model started directly in answer or tool-call framing.
                    self.open_buf.clear();
                    self.phase = ThinkBudgetPhase::Closed;
                }
            }
            ThinkBudgetPhase::Active => {
                self.generated += 1;
                let text = self.tok.decode(&[id]);
                self.consume_thinking_text(&text);
            }
            ThinkBudgetPhase::Closed | ThinkBudgetPhase::Forcing => {}
        }
    }

    fn consume_thinking_text(&mut self, text: &str) {
        self.tail.push_str(text);
        for marker in &self.natural_close {
            if self.tail.contains(marker.as_str()) {
                self.tail.clear();
                self.phase = ThinkBudgetPhase::Closed;
                return;
            }
        }
        let keep = self.max_close_len.saturating_sub(1);
        if keep > 0 {
            if self.tail.len() > keep {
                // Go cuts at a byte; the kept tail only ever has to match an ASCII marker,
                // so the cut moves forward to the next scalar boundary.
                let mut cut = self.tail.len() - keep;
                while !self.tail.is_char_boundary(cut) {
                    cut += 1;
                }
                self.tail = self.tail[cut..].to_owned();
            }
        } else {
            self.tail.clear();
        }
    }

    /// `nextForced`: the next close token to force-sample, or `None` when sampling should
    /// proceed normally. `grammar` is `None` for a request without one.
    pub fn next_forced(&mut self, grammar: Option<&mut dyn GrammarProbe>) -> Option<i32> {
        match self.phase {
            ThinkBudgetPhase::Active => {
                if self.generated < self.max_think {
                    return None;
                }
                if let Some(g) = grammar
                    && !g.allows_sequence(&self.close_tokens)
                {
                    // Go: "thinking budget cap skipped: grammar disallows close sequence".
                    self.phase = ThinkBudgetPhase::Closed;
                    return None;
                }
                self.phase = ThinkBudgetPhase::Forcing;
                self.force_idx = 0;
                self.triggered = true;
                self.force_next()
            }
            ThinkBudgetPhase::Forcing => self.force_next(),
            ThinkBudgetPhase::Closed | ThinkBudgetPhase::WaitOpen => None,
        }
    }

    #[allow(
        clippy::unnecessary_wraps,
        reason = "Go's forceNext returns (id, ok) to nextForced"
    )]
    fn force_next(&mut self) -> Option<i32> {
        let tok = self.close_tokens[self.force_idx];
        self.force_idx += 1;
        if self.force_idx >= self.close_tokens.len() {
            self.phase = ThinkBudgetPhase::Closed;
        }
        Some(tok)
    }

    /// Whether the cap fired (`triggered`).
    #[must_use]
    pub fn triggered(&self) -> bool {
        self.triggered
    }

    /// The close sequence's token ids (`closeTokens`).
    #[must_use]
    pub fn close_tokens(&self) -> &[i32] {
        &self.close_tokens
    }

    /// The thinking-token cap (`maxThink`).
    #[must_use]
    pub fn max_think(&self) -> i64 {
        self.max_think
    }
}

impl std::fmt::Debug for ThinkBudget<'_> {
    /// Counts only: the generated text it holds, and token IDs, are not printed (nor the
    /// tokenizer).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThinkBudget")
            .field("phase", &self.phase)
            .field("open", &crate::go_json::ByteCount(self.open.len()))
            .field("open_buf", &crate::go_json::ByteCount(self.open_buf.len()))
            .field("natural_close", &self.natural_close.len())
            .field("max_close_len", &self.max_close_len)
            .field("tail", &crate::go_json::ByteCount(self.tail.len()))
            .field("close_tokens", &self.close_tokens.len())
            .field("max_think", &self.max_think)
            .field("generated", &self.generated)
            .field("force_idx", &self.force_idx)
            .field("triggered", &self.triggered)
            .finish()
    }
}

#[cfg(test)]
mod tests;
