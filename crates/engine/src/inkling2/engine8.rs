//! The engine's state checkpoints, for a served conversation's warm
//! prefix: everything a position's decode reads that later positions
//! overwrite, copied on the device by Phase 8's word copy. That is each
//! visit's four short-convolution states and every sliding-window visit's
//! KV ring; a global visit's cache keeps each position's row where it was
//! written, so a checkpoint at position `p` needs only the rows below `p`
//! unchanged (the caller's prefix: the tokens below `p` the same).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    reason = "byte counts of buffers the engine allocated"
)]

use super::{DeviceSlice, Inkling2CudaEngine, Refusal, VisitCache, bad};
use crate::ffi::cuda::{Buffer, Context, Stream};

/// A copy of an engine's position and state ([`Inkling2CudaEngine::checkpoint`]).
#[derive(Debug)]
pub struct EngineCheckpoint {
    words: Vec<DeviceSlice<u32>>,
    pos: Option<usize>,
}

impl EngineCheckpoint {
    /// The position saved (`None`: nothing saved yet).
    #[must_use]
    pub const fn position(&self) -> Option<usize> {
        self.pos
    }

    /// Device bytes the checkpoint holds.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.words.iter().map(|w| w.len() * 4).sum()
    }

    /// Forget the saved state (a later restore refuses).
    pub fn clear(&mut self) {
        self.pos = None;
    }
}

impl Inkling2CudaEngine {
    /// The buffers a checkpoint copies, in order.
    fn state_buffers(&self) -> Vec<&Buffer> {
        let mut out = Vec::new();
        for v in &self.visits {
            for s in [&v.k_state, &v.v_state, &v.attn_state, &v.ffn_state] {
                out.push(s.buffer());
            }
            if v.window > 0 {
                match &v.cache {
                    VisitCache::Q8(c) => {
                        for m in [&c.k, &c.v] {
                            out.extend([m.q.buffer(), m.scales.buffer(), m.biases.buffer()]);
                        }
                    }
                    VisitCache::Q4(c) => out.extend(c.words().into_iter().map(DeviceSlice::buffer)),
                }
            }
        }
        out
    }

    /// An empty checkpoint the size of this engine's state.
    ///
    /// # Errors
    ///
    /// `Shape` for a state buffer of a size not a whole number of words; as
    /// the allocations.
    pub fn checkpoint(&self, ctx: &Context) -> Result<EngineCheckpoint, Refusal> {
        let words = self
            .state_buffers()
            .into_iter()
            .map(|b| {
                if b.bytes() % 4 != 0 {
                    return Err(bad(format!("a state buffer of {} bytes", b.bytes())));
                }
                DeviceSlice::<u32>::zeroed(ctx, (b.bytes() / 4).max(1))
            })
            .collect::<Result<Vec<_>, Refusal>>()?;
        Ok(EngineCheckpoint { words, pos: None })
    }

    fn copy_kernels(&self) -> Result<&super::Inkling2P8Kernels, Refusal> {
        self.kernels
            .k8
            .as_ref()
            .ok_or_else(|| bad("checkpoints need the Phase 8 kernels"))
    }

    /// Queue the copy of the engine's state and position into `cp`.
    ///
    /// # Errors
    ///
    /// `Shape` without the Phase 8 kernels or for a checkpoint of another
    /// engine's shape; as the copies.
    pub fn save_checkpoint(
        &self,
        stream: &Stream,
        cp: &mut EngineCheckpoint,
    ) -> Result<(), Refusal> {
        let k8 = self.copy_kernels()?;
        let bufs = self.state_buffers();
        if bufs.len() != cp.words.len() {
            return Err(bad("a checkpoint of another engine"));
        }
        cp.pos = None;
        for (b, w) in bufs.into_iter().zip(&cp.words) {
            k8.copy_words(stream, (b, 0), (w.buffer(), 0), b.bytes() / 4)?;
        }
        cp.pos = Some(self.pos);
        Ok(())
    }

    /// Queue the copy of `cp`'s state back and take its position. The
    /// caller owns the prefix: every global row below that position must
    /// hold the tokens it held when `cp` was saved.
    ///
    /// # Errors
    ///
    /// `Shape` without the Phase 8 kernels, for an empty checkpoint or one
    /// of another engine's shape; as the copies.
    pub fn restore_checkpoint(
        &mut self,
        stream: &Stream,
        cp: &EngineCheckpoint,
    ) -> Result<(), Refusal> {
        let pos = cp.pos.ok_or_else(|| bad("an empty checkpoint"))?;
        let k8 = self.copy_kernels()?;
        let bufs = self.state_buffers();
        if bufs.len() != cp.words.len() {
            return Err(bad("a checkpoint of another engine"));
        }
        for (b, w) in bufs.into_iter().zip(&cp.words) {
            k8.copy_words(stream, (w.buffer(), 0), (b, 0), b.bytes() / 4)?;
        }
        self.pos = pos;
        Ok(())
    }

    /// Each state buffer's length in words, in the checkpoint's order: a
    /// host pool's layout ([`super::super::ram_cache::RamLayout::new`]).
    ///
    /// # Errors
    ///
    /// `Shape` for a state buffer of a size not a whole number of words.
    pub fn state_word_lens(&self) -> Result<Vec<usize>, Refusal> {
        word_lens(&self.state_buffers())
    }

    /// Wait for `stream`, then copy the engine's state into `out` (host
    /// words, one vector a state buffer of exactly its length) straight
    /// from device memory: a host checkpoint, no device copy kept. The
    /// position saved.
    ///
    /// # Errors
    ///
    /// `Shape` for buffers of another count or length; as the stream and
    /// the copies.
    pub fn download_state(&self, stream: &Stream, out: &mut [Vec<u32>]) -> Result<usize, Refusal> {
        let bufs = self.state_buffers();
        same_shape("engine", &bufs, out.iter().map(Vec::len))?;
        stream.synchronize()?;
        for (b, w) in bufs.into_iter().zip(out) {
            b.download_words(0, w)?;
        }
        Ok(self.pos)
    }

    /// Wait for `stream`, copy a host checkpoint's words back into the
    /// state buffers and take position `pos`. The caller owns the prefix,
    /// as for [`Self::restore_checkpoint`].
    ///
    /// # Errors
    ///
    /// `Shape` for words of another count or length, or a position past a
    /// global visit's capacity; as the stream and the copies.
    pub fn upload_state(
        &mut self,
        stream: &Stream,
        words: &[Vec<u32>],
        pos: usize,
    ) -> Result<(), Refusal> {
        if self
            .visits
            .iter()
            .any(|v| v.window == 0 && pos > v.capacity)
        {
            return Err(bad(format!("a host checkpoint at {pos} past the capacity")));
        }
        let bufs = self.state_buffers();
        same_shape("engine", &bufs, words.iter().map(Vec::len))?;
        stream.synchronize()?;
        for (b, w) in bufs.into_iter().zip(words) {
            b.upload_words(0, w)?;
        }
        self.pos = pos;
        Ok(())
    }
}

/// Each buffer's length in words.
pub(super) fn word_lens(bufs: &[&Buffer]) -> Result<Vec<usize>, Refusal> {
    bufs.iter()
        .map(|b| {
            if b.bytes() % 4 == 0 && b.bytes() > 0 {
                Ok(b.bytes() / 4)
            } else {
                Err(bad(format!("a state buffer of {} bytes", b.bytes())))
            }
        })
        .collect()
}

/// Whether host words of `lens` match `bufs` one for one.
pub(super) fn same_shape(
    what: &str,
    bufs: &[&Buffer],
    lens: impl ExactSizeIterator<Item = usize>,
) -> Result<(), Refusal> {
    if lens.len() != bufs.len() {
        return Err(bad(format!(
            "host words of {} buffers for {} {what} state buffers",
            lens.len(),
            bufs.len()
        )));
    }
    for (b, n) in bufs.iter().zip(lens) {
        if n.checked_mul(4) != Some(b.bytes()) {
            return Err(bad(format!(
                "{n} host words for a {what} state buffer of {} bytes",
                b.bytes()
            )));
        }
    }
    Ok(())
}
