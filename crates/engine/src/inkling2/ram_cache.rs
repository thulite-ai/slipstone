//! Warm conversation checkpoints in host memory instead of device memory:
//! a bounded pool of engine (and drafter) state copies, each the words of
//! [`super::engine::EngineCheckpoint`]'s state buffers (every visit's four
//! short-convolution states and every sliding-window visit's KV ring, in
//! the engine's order) and optionally a [`super::engine::dspark`] drafter's,
//! with the prompt tokens below the position they were saved at.
//!
//! A global visit's KV rows are never in a checkpoint: they stay in the
//! device cache where the prefill wrote them. So the pool tracks the
//! tokens those rows hold (`live`, as [`super::serve::PrefixCache`] does),
//! and a checkpoint at position `pos` restores for a prompt only when
//!
//! 1. `0 < pos < prompt.len()` (the prompt's last token must still run for
//!    its logits),
//! 2. its tokens are `prompt[..pos]`, and
//! 3. the live rows `0..pos` still hold those same tokens.
//!
//! [`RamPrefixPool::plan_restore`] picks the longest such checkpoint
//! ([`RamPlan`]); the caller uploads it ([`RamPrefixPool::take_for_upload`],
//! which checks its shape and fingerprint first) and prefills the rest. A
//! checkpoint whose rows were overwritten is not dropped: it restores
//! again once the rows hold its tokens again (two branches of one
//! conversation taken in turn), and ages out by least recent use.
//!
//! Every slot's bytes (its tokens and its words) count against a byte cap
//! as well as a slot cap; a new checkpoint evicts the least recently used
//! until both hold, and takes the first evicted slot's buffers for its own
//! (same layout, same lengths), so a steady server stops allocating.
#![forbid(unsafe_code)]

use core::fmt;

/// FNV-1a's 64-bit offset basis: each fingerprint lane's start.
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a's 64-bit prime: each fingerprint lane's multiplier.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// The default slot cap: sixteen warm conversations, the agent workflows'
/// branches and turns a desktop server keeps at once.
pub const DEFAULT_MAX_SLOTS: usize = 16;

/// The default byte cap (2 GiB): sixteen checkpoints of Inkling 2 Mini's
/// state (about 118 MiB each, 1.84 GiB) and their tokens. A server sets
/// its own from the host's free memory.
pub const DEFAULT_MAX_BYTES: usize = 2 << 30;

/// The bytes a stored word takes.
const WORD_BYTES: usize = 4;

/// Why the pool refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RamPoolError {
    /// A pool of no slots.
    NoSlots,
    /// A byte count past `usize`.
    Overflow,
    /// A checkpoint larger than the byte cap on its own.
    TooLarge {
        /// Its bytes.
        needs: usize,
        /// The cap.
        max: usize,
    },
    /// Buffers of another layout (count, length or drafter presence).
    Shape(String),
    /// A checkpoint at position 0 (nothing to reuse).
    EmptyPrefix,
    /// A save at a position other than the live rows' end.
    Position {
        /// The engine's position.
        pos: usize,
        /// The live rows.
        live: usize,
    },
    /// No checkpoint in that slot.
    NoSlot(usize),
    /// The live rows no longer hold the checkpoint's tokens.
    Stale(usize),
    /// The words no longer match their fingerprint (the slot is dropped).
    Corrupt(usize),
    /// The caller's fill failed (the slot is not stored).
    Fill(String),
}

impl fmt::Display for RamPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RamPoolError::NoSlots => f.write_str("a checkpoint pool of no slots"),
            RamPoolError::Overflow => f.write_str("a checkpoint byte count past usize"),
            RamPoolError::TooLarge { needs, max } => {
                write!(f, "a checkpoint of {needs} bytes over a cap of {max}")
            }
            RamPoolError::Shape(what) => write!(f, "a checkpoint of another layout: {what}"),
            RamPoolError::EmptyPrefix => f.write_str("a checkpoint at position 0"),
            RamPoolError::Position { pos, live } => {
                write!(f, "a save at position {pos} over {live} live rows")
            }
            RamPoolError::NoSlot(i) => write!(f, "no checkpoint in slot {i}"),
            RamPoolError::Stale(i) => write!(f, "checkpoint {i}'s rows were overwritten"),
            RamPoolError::Corrupt(i) => write!(f, "checkpoint {i} fails its fingerprint"),
            RamPoolError::Fill(why) => write!(f, "the checkpoint fill failed: {why}"),
        }
    }
}

impl std::error::Error for RamPoolError {}

/// The word lengths of an engine's state buffers, in order, and of its
/// drafter's (if it has one): every slot's buffers have exactly these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamLayout {
    engine: Vec<usize>,
    drafter: Option<Vec<usize>>,
    engine_words: usize,
    drafter_words: usize,
}

/// The total of `lens`, refusing an empty list, a zero length and an
/// overflow.
fn total_words(what: &str, lens: &[usize]) -> Result<usize, RamPoolError> {
    if lens.is_empty() {
        return Err(RamPoolError::Shape(format!("no {what} buffers")));
    }
    lens.iter().try_fold(0usize, |sum, &n| {
        if n == 0 {
            return Err(RamPoolError::Shape(format!("an empty {what} buffer")));
        }
        sum.checked_add(n).ok_or(RamPoolError::Overflow)
    })
}

/// Whether `bufs` has exactly the lengths `lens`.
fn shaped<B: AsRef<[u32]>>(lens: &[usize], bufs: &[B]) -> bool {
    lens.len() == bufs.len() && lens.iter().zip(bufs).all(|(&n, b)| b.as_ref().len() == n)
}

impl RamLayout {
    /// A layout of `engine`'s word lengths and optionally `drafter`'s.
    ///
    /// # Errors
    ///
    /// `Shape` for an empty list or a zero length; `Overflow` past `usize`
    /// (words or bytes).
    pub fn new(engine: Vec<usize>, drafter: Option<Vec<usize>>) -> Result<Self, RamPoolError> {
        let engine_words = total_words("engine", &engine)?;
        let drafter_words = match &drafter {
            Some(d) => total_words("drafter", d)?,
            None => 0,
        };
        let layout = RamLayout {
            engine,
            drafter,
            engine_words,
            drafter_words,
        };
        layout.slot_bytes(1, true)?;
        Ok(layout)
    }

    /// The engine's buffer lengths, in words.
    #[must_use]
    pub fn engine(&self) -> &[usize] {
        &self.engine
    }

    /// The drafter's buffer lengths, in words (`None`: no drafter).
    #[must_use]
    pub fn drafter(&self) -> Option<&[usize]> {
        self.drafter.as_deref()
    }

    /// Zeroed buffers of the engine's shape (a staging copy to download
    /// into).
    #[must_use]
    pub fn staging_engine(&self) -> Vec<Vec<u32>> {
        self.engine.iter().map(|&n| vec![0; n]).collect()
    }

    /// Zeroed buffers of the drafter's shape (`None`: no drafter).
    #[must_use]
    pub fn staging_drafter(&self) -> Option<Vec<Vec<u32>>> {
        self.drafter
            .as_ref()
            .map(|d| d.iter().map(|&n| vec![0; n]).collect())
    }

    /// The bytes a slot of `tokens` tokens holds, with or without the
    /// drafter's words.
    ///
    /// # Errors
    ///
    /// `Overflow` past `usize`.
    pub fn slot_bytes(&self, tokens: usize, drafter: bool) -> Result<usize, RamPoolError> {
        let draft = if drafter { self.drafter_words } else { 0 };
        tokens
            .checked_add(self.engine_words)
            .and_then(|w| w.checked_add(draft))
            .and_then(|w| w.checked_mul(WORD_BYTES))
            .ok_or(RamPoolError::Overflow)
    }
}

/// The pool's caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamLimits {
    /// The most checkpoints held.
    pub max_slots: usize,
    /// The most bytes held (tokens and words), never exceeded.
    pub max_bytes: usize,
}

impl Default for RamLimits {
    fn default() -> Self {
        RamLimits {
            max_slots: DEFAULT_MAX_SLOTS,
            max_bytes: DEFAULT_MAX_BYTES,
        }
    }
}

/// The warm-prefix plan for one prompt: upload checkpoint `slot` (none:
/// start from position 0) and prefill the prompt from `from`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RamPlan {
    /// The checkpoint to upload.
    pub slot: Option<usize>,
    /// The prompt's tokens taken from the warm prefix (the checkpoint's
    /// position).
    pub from: usize,
}

/// A checked checkpoint to upload ([`RamPrefixPool::take_for_upload`]).
#[derive(Clone, Copy, Debug)]
pub struct RamUpload<'a> {
    /// The position to restore.
    pub pos: usize,
    /// The engine's state words, buffer by buffer.
    pub engine: &'a [Vec<u32>],
    /// The drafter's, if saved with it.
    pub drafter: Option<&'a [Vec<u32>]>,
}

/// One stored image span inside a cached prefix: its token range and full
/// 256-bit SHA-256 digest so prefix reuse never depends on a truncated 31-bit
/// row key (#26).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageDigestSpan {
    /// First token index of the image in the prompt.
    pub start: usize,
    /// Number of image rows/tokens.
    pub count: usize,
    /// Full SHA-256 digest of the raw image bytes.
    pub digest: [u8; 32],
}

fn image_spans_match_prefix(
    a: &[ImageDigestSpan],
    b: &[ImageDigestSpan],
    prefix_len: usize,
) -> bool {
    let mut ai = a.iter().filter(|s| s.start < prefix_len);
    let mut bi = b.iter().filter(|s| s.start < prefix_len);
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) if x == y => {}
            _ => return false,
        }
    }
}

fn image_lcp_limit(a: &[ImageDigestSpan], b: &[ImageDigestSpan], lcp: usize) -> usize {
    let mut limit = lcp;
    let mut ai = a.iter().filter(|s| s.start < limit);
    let mut bi = b.iter().filter(|s| s.start < limit);
    loop {
        match (ai.next(), bi.next()) {
            (None, None) => break,
            (Some(x), Some(y)) if x == y => {}
            (Some(x), Some(y)) => {
                limit = limit.min(x.start.min(y.start));
                break;
            }
            (Some(x), None) => {
                limit = limit.min(x.start);
                break;
            }
            (None, Some(y)) => {
                limit = limit.min(y.start);
                break;
            }
        }
    }
    limit
}

/// One stored checkpoint.
#[derive(Debug)]
struct Slot {
    tokens: Vec<u32>,
    images: Vec<ImageDigestSpan>,
    engine_words: Vec<Vec<u32>>,
    drafter_words: Option<Vec<Vec<u32>>>,
    fingerprint: u64,
    last_used: u64,
    bytes: usize,
}

/// Four FNV-1a lanes over word pairs: a deterministic checksum fast
/// enough for a checkpoint's 118 MiB (four independent multiply chains).
/// A changed word changes its lane's state, and every later step and the
/// fold are bijections of it, so any one corrupted word is caught.
#[derive(Clone, Copy, Debug)]
struct Fingerprint {
    lanes: [u64; 4],
}

fn mix(lane: u64, v: u64) -> u64 {
    (lane ^ v).wrapping_mul(FNV_PRIME)
}

fn pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn count(n: usize) -> u64 {
    u64::try_from(n).unwrap_or(u64::MAX)
}

impl Fingerprint {
    fn new() -> Self {
        Fingerprint {
            lanes: [FNV_BASIS, FNV_BASIS ^ 1, FNV_BASIS ^ 2, FNV_BASIS ^ 3],
        }
    }

    fn one(&mut self, v: u64) {
        let [a, ..] = &mut self.lanes;
        *a = mix(*a, v);
    }

    /// `w`'s length, then its words.
    fn words(&mut self, w: &[u32]) {
        self.one(count(w.len()));
        let (chunks, rest) = w.as_chunks::<8>();
        let [first, second, third, fourth] = &mut self.lanes;
        for &[w0, w1, w2, w3, w4, w5, w6, w7] in chunks {
            *first = mix(*first, pair(w0, w1));
            *second = mix(*second, pair(w2, w3));
            *third = mix(*third, pair(w4, w5));
            *fourth = mix(*fourth, pair(w6, w7));
        }
        for &word in rest {
            self.one(u64::from(word));
        }
    }

    fn buffers(&mut self, bufs: &[Vec<u32>]) {
        self.one(count(bufs.len()));
        for b in bufs {
            self.words(b);
        }
    }

    fn finish(self) -> u64 {
        self.lanes.iter().fold(FNV_BASIS, |h, &l| {
            let h = mix(h, l);
            h ^ (h >> 29)
        })
    }
}

/// The fingerprint of a checkpoint's tokens, shapes and words.
fn fingerprint(tokens: &[u32], engine: &[Vec<u32>], drafter: Option<&[Vec<u32>]>) -> u64 {
    let mut f = Fingerprint::new();
    f.words(tokens);
    f.buffers(engine);
    match drafter {
        Some(d) => {
            f.one(1);
            f.buffers(d);
        }
        None => f.one(0),
    }
    f.finish()
}

/// What a check of one slot found.
enum Verdict {
    Missing,
    Stale,
    Shape,
    Corrupt,
    Good,
}

/// A bounded host-memory pool of warm-prefix checkpoints over one engine
/// layout, and the tokens the engine's global KV rows hold.
#[derive(Debug)]
pub struct RamPrefixPool {
    limits: RamLimits,
    layout: RamLayout,
    slots: Vec<Option<Slot>>,
    live: Vec<u32>,
    live_images: Vec<ImageDigestSpan>,
    used: usize,
    clock: u64,
}

impl RamPrefixPool {
    /// An empty pool of `layout`'s checkpoints under `limits`.
    ///
    /// # Errors
    ///
    /// `NoSlots` for a slot cap of 0; `TooLarge` for a byte cap below one
    /// one-token checkpoint with the drafter (the pool could hold none).
    pub fn new(limits: RamLimits, layout: RamLayout) -> Result<Self, RamPoolError> {
        if limits.max_slots == 0 {
            return Err(RamPoolError::NoSlots);
        }
        let needs = layout.slot_bytes(1, layout.drafter.is_some())?;
        if needs > limits.max_bytes {
            return Err(RamPoolError::TooLarge {
                needs,
                max: limits.max_bytes,
            });
        }
        Ok(RamPrefixPool {
            limits,
            layout,
            slots: Vec::new(),
            live: Vec::new(),
            live_images: Vec::new(),
            used: 0,
            clock: 0,
        })
    }

    /// The caps.
    #[must_use]
    pub const fn limits(&self) -> RamLimits {
        self.limits
    }

    /// The layout every slot has.
    #[must_use]
    pub const fn layout(&self) -> &RamLayout {
        &self.layout
    }

    /// The tokens the global rows hold.
    #[must_use]
    pub fn live(&self) -> &[u32] {
        &self.live
    }

    /// The bytes held (tokens and words of every slot).
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.used
    }

    /// The checkpoints held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Whether no checkpoint is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Each slot's position (`None`: empty).
    #[must_use]
    pub fn positions(&self) -> Vec<Option<usize>> {
        self.slots
            .iter()
            .map(|s| s.as_ref().map(|s| s.tokens.len()))
            .collect()
    }

    fn tick(&mut self) -> u64 {
        self.clock = self.clock.saturating_add(1);
        self.clock
    }

    /// The plan for `prompt`: the longest checkpoint below the prompt's end
    /// whose tokens begin the prompt and are still the live rows'. The live
    /// tokens are cut to the plan's start (the prefill overwrites the rows
    /// from there), and the checkpoint counts as used.
    pub fn plan_restore(&mut self, prompt: &[u32]) -> RamPlan {
        self.plan_restore_with_images(prompt, &[])
    }

    /// Like [`Self::plan_restore`], additionally verifying full 256-bit image
    /// digests for every image span within the restored prefix (#26).
    pub fn plan_restore_with_images(
        &mut self,
        prompt: &[u32],
        images: &[ImageDigestSpan],
    ) -> RamPlan {
        let token_lcp = self
            .live
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let lcp = image_lcp_limit(&self.live_images, images, token_lcp);
        let best = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|s| (i, s)))
            .filter(|(_, s)| {
                let pos = s.tokens.len();
                pos > 0
                    && pos < prompt.len()
                    && pos <= lcp
                    && prompt.get(..pos) == Some(s.tokens.as_slice())
                    && image_spans_match_prefix(&s.images, images, pos)
                    && image_spans_match_prefix(&s.images, &self.live_images, pos)
            })
            .max_by_key(|(_, s)| s.tokens.len())
            .map(|(i, s)| (i, s.tokens.len()));
        let plan = match best {
            Some((i, pos)) => {
                let now = self.tick();
                if let Some(Some(s)) = self.slots.get_mut(i) {
                    s.last_used = now;
                }
                RamPlan {
                    slot: Some(i),
                    from: pos,
                }
            }
            None => RamPlan {
                slot: None,
                from: 0,
            },
        };
        self.live.truncate(plan.from);
        self.live_images
            .retain(|span| span.start.saturating_add(span.count) <= plan.from);
        plan
    }

    fn verdict(&self, slot: usize) -> Verdict {
        let Some(Some(s)) = self.slots.get(slot) else {
            return Verdict::Missing;
        };
        let pos = s.tokens.len();
        if pos == 0
            || self.live.get(..pos) != Some(s.tokens.as_slice())
            || !image_spans_match_prefix(&s.images, &self.live_images, pos)
        {
            return Verdict::Stale;
        }
        let drafter_ok = match (&self.layout.drafter, &s.drafter_words) {
            (_, None) => true,
            (Some(lens), Some(bufs)) => shaped(lens, bufs),
            (None, Some(_)) => false,
        };
        if !drafter_ok || !shaped(&self.layout.engine, &s.engine_words) {
            return Verdict::Shape;
        }
        if fingerprint(&s.tokens, &s.engine_words, s.drafter_words.as_deref()) != s.fingerprint {
            return Verdict::Corrupt;
        }
        Verdict::Good
    }

    /// Checkpoint `slot`'s words to upload, checked first: still on the
    /// live rows, the layout's shape and its fingerprint. The slot stays
    /// for later prompts.
    ///
    /// # Errors
    ///
    /// `NoSlot` for an empty slot; `Stale` when the live rows no longer
    /// hold its tokens; `Shape` and `Corrupt` (the slot dropped) for words
    /// changed since they were stored.
    pub fn take_for_upload(&mut self, slot: usize) -> Result<RamUpload<'_>, RamPoolError> {
        match self.verdict(slot) {
            Verdict::Missing => return Err(RamPoolError::NoSlot(slot)),
            Verdict::Stale => return Err(RamPoolError::Stale(slot)),
            Verdict::Shape => {
                self.forget(slot);
                return Err(RamPoolError::Shape(format!("checkpoint {slot}'s buffers")));
            }
            Verdict::Corrupt => {
                self.forget(slot);
                return Err(RamPoolError::Corrupt(slot));
            }
            Verdict::Good => {}
        }
        let Some(Some(s)) = self.slots.get(slot) else {
            return Err(RamPoolError::NoSlot(slot));
        };
        Ok(RamUpload {
            pos: s.tokens.len(),
            engine: &s.engine_words,
            drafter: s.drafter_words.as_deref(),
        })
    }

    /// `prompt` prefilled: the rows hold it.
    pub fn record_prefill(&mut self, prompt: &[u32]) {
        self.record_prefill_with_images(prompt, &[]);
    }

    /// `prompt` prefilled along with its full 256-bit image digests (#26).
    pub fn record_prefill_with_images(&mut self, prompt: &[u32], images: &[ImageDigestSpan]) {
        prompt.clone_into(&mut self.live);
        self.live_images.clear();
        self.live_images.extend(
            images
                .iter()
                .copied()
                .filter(|span| span.start.saturating_add(span.count) <= prompt.len()),
        );
    }

    /// The decode stepped `tokens` (the rows hold them after the rest).
    pub fn record_stepped(&mut self, tokens: &[u32]) {
        self.live.extend_from_slice(tokens);
    }

    /// The rows are unknown (a failed generation, an engine reset): no
    /// checkpoint restores until a prefill records them again.
    pub fn invalidate_live(&mut self) {
        self.live.clear();
        self.live_images.clear();
    }

    /// Drop checkpoint `slot` (nothing if empty).
    pub fn forget(&mut self, slot: usize) {
        let _ = self.remove(slot);
    }

    /// Drop every checkpoint and the live rows.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.live.clear();
        self.live_images.clear();
        self.used = 0;
    }

    fn remove(&mut self, slot: usize) -> Option<Slot> {
        let s = self.slots.get_mut(slot)?.take()?;
        self.used = self.used.saturating_sub(s.bytes);
        Some(s)
    }

    /// The least recently used slot.
    fn lru(&self) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|s| (i, s.last_used)))
            .min_by_key(|&(_, used)| used)
            .map(|(i, _)| i)
    }

    /// Whether `needs` more bytes or one more slot would pass a cap.
    fn over(&self, needs: usize) -> bool {
        self.len() >= self.limits.max_slots
            || self
                .used
                .checked_add(needs)
                .is_none_or(|t| t > self.limits.max_bytes)
    }

    /// Save the engine's state at `pos` (the live rows' end) into a slot:
    /// the one already at these tokens, else after evicting the least
    /// recently used until both caps hold. `fill` writes the engine's words
    /// (and the drafter's, with `drafter`) into buffers of the layout's
    /// shape, reused from the replaced or first evicted slot when it has
    /// them. The slot's index.
    ///
    /// # Errors
    ///
    /// `EmptyPrefix` at position 0; `Position` off the live rows' end;
    /// `Shape` for a drafter the layout lacks or buffers `fill` resized;
    /// `TooLarge` past the byte cap alone; `Fill` for `fill`'s error (the
    /// evicted slots stay evicted).
    pub fn store_with<E: fmt::Display>(
        &mut self,
        pos: usize,
        drafter: bool,
        fill: impl FnOnce(&mut [Vec<u32>], Option<&mut [Vec<u32>]>) -> Result<(), E>,
    ) -> Result<usize, RamPoolError> {
        if pos == 0 {
            return Err(RamPoolError::EmptyPrefix);
        }
        if pos != self.live.len() {
            return Err(RamPoolError::Position {
                pos,
                live: self.live.len(),
            });
        }
        if drafter && self.layout.drafter.is_none() {
            return Err(RamPoolError::Shape("a drafter the layout lacks".into()));
        }
        let needs = self.layout.slot_bytes(pos, drafter)?;
        if needs > self.limits.max_bytes {
            return Err(RamPoolError::TooLarge {
                needs,
                max: self.limits.max_bytes,
            });
        }
        let same = self.slots.iter().position(|s| {
            s.as_ref()
                .is_some_and(|s| s.tokens == self.live && s.images == self.live_images)
        });
        let mut spare = same.and_then(|i| self.remove(i));
        while self.over(needs) {
            let Some(i) = self.lru() else {
                break;
            };
            let evicted = self.remove(i);
            if spare.is_none() {
                spare = evicted;
            }
        }
        if self.over(needs) {
            return Err(RamPoolError::TooLarge {
                needs,
                max: self.limits.max_bytes,
            });
        }
        let (mut engine, mut draft) = match spare {
            Some(s) if shaped(&self.layout.engine, &s.engine_words) => {
                (s.engine_words, s.drafter_words)
            }
            _ => (self.layout.staging_engine(), None),
        };
        draft = match (drafter, draft, &self.layout.drafter) {
            (false, ..) | (true, _, None) => None,
            (true, Some(d), Some(lens)) if shaped(lens, &d) => Some(d),
            (true, _, Some(_)) => self.layout.staging_drafter(),
        };
        fill(&mut engine, draft.as_deref_mut()).map_err(|e| RamPoolError::Fill(e.to_string()))?;
        let draft_ok = match (&draft, &self.layout.drafter) {
            (Some(d), Some(lens)) => shaped(lens, d),
            (None, _) => true,
            (Some(_), None) => false,
        };
        if !draft_ok || !shaped(&self.layout.engine, &engine) {
            return Err(RamPoolError::Shape("buffers the fill resized".into()));
        }
        let tokens = self.live.clone();
        let images = self.live_images.clone();
        let fp = fingerprint(&tokens, &engine, draft.as_deref());
        let now = self.tick();
        let slot = Slot {
            tokens,
            images,
            engine_words: engine,
            drafter_words: draft,
            fingerprint: fp,
            last_used: now,
            bytes: needs,
        };
        let i = same
            .or_else(|| self.slots.iter().position(Option::is_none))
            .unwrap_or_else(|| {
                self.slots.push(None);
                self.slots.len().saturating_sub(1)
            });
        if let Some(s) = self.slots.get_mut(i) {
            *s = Some(slot);
        }
        self.used = self.used.checked_add(needs).ok_or(RamPoolError::Overflow)?;
        Ok(i)
    }

    /// [`RamPrefixPool::store_with`] copying `engine`'s buffers (and
    /// `drafter`'s), refused before anything is evicted when their shape is
    /// not the layout's.
    ///
    /// # Errors
    ///
    /// `Shape` for buffers of another shape; as [`RamPrefixPool::store_with`].
    pub fn store_from_buffers(
        &mut self,
        pos: usize,
        engine: &[&[u32]],
        drafter: Option<&[&[u32]]>,
    ) -> Result<usize, RamPoolError> {
        if !shaped(&self.layout.engine, engine) {
            return Err(RamPoolError::Shape("engine buffers".into()));
        }
        match (drafter, &self.layout.drafter) {
            (Some(d), Some(lens)) if !shaped(lens, d) => {
                return Err(RamPoolError::Shape("drafter buffers".into()));
            }
            (Some(_), None) => {
                return Err(RamPoolError::Shape("a drafter the layout lacks".into()));
            }
            _ => {}
        }
        self.store_with(pos, drafter.is_some(), |e, d| {
            for (dst, src) in e.iter_mut().zip(engine) {
                dst.copy_from_slice(src);
            }
            if let (Some(dst), Some(src)) = (d, drafter) {
                for (dst, src) in dst.iter_mut().zip(src) {
                    dst.copy_from_slice(src);
                }
            }
            Ok::<(), RamPoolError>(())
        })
    }
}

#[cfg(test)]
#[path = "tests_ram_cache.rs"]
mod tests;
