//! `Twig` factorized token-level tree speculative verification for hybrid
//! **Gated DeltaNet + Full Attention + Native MTP** engines.
//!
//! Tree speculative decoding on recurrent/SSM models (such as Qwen 3.5 / Bonsai
//! 2.5's 48 Gated DeltaNet layers) naively requires cloning the full `150 MiB`
//! recurrent state at every branch node (`> 1.5 GiB` for a 10-node tree).
//! Instead, this module implements:
//!
//! 1. **Compact topological tree layouts** ([`TwigTree`], `N <= MAX_TWIG_NODES = 16`)
//!    whose internal nodes at every depth level form a contiguous slice `[start..start+m]`
//!    so `blk.64` MTP tree drafting runs batched level-by-level in one GPU command buffer
//!    with zero host-device synchronization.
//! 2. **Division-free factorized GDN tree recurrence** (reference `f64` oracle
//!    [`reference_gdn_tree_factorized_f64`] verified against full state-cloning
//!    [`reference_gdn_tree_cloning_f64`]): reads the pre-round GDN state `S_0` once,
//!    never writes intermediate tree states to memory, and computes backward cumulative
//!    decay products purely by multiplication (exact even when `g == 0.0`).
//! 3. **Exact multi-branch SpecInfer residual verification** ([`verify_twig_sampled`])
//!    supporting without-replacement sibling proposals `Q^(j)(. | t_0..t_{j-1})` while
//!    preserving the verifier's exact marginal target distribution `P` identically across
//!    the full vocabulary, alongside deterministic greedy/fixed-seed tree verification
//!    ([`verify_twig_deterministic`]).
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "architecture and paper names such as DeltaNet, SpecInfer, and Twig"
)]

use super::bonsai_sample::{SampleParams, probs, uniform};
use super::reference::{GdnState, gdn_conv_silu_step, gdn_qk_l2norm, silu_f64};

/// Maximum nodes in one `Twig` speculative verify tree (`1` root + up to `15` drafts).
/// Fits comfortably inside one `BM = 16/32` Metal 4 MPP tile and uses `u32` ancestor bitmasks.
pub const MAX_TWIG_NODES: usize = 16;

// Draft RNG keys use `base_pos * 32 + child_slot + 1` in `bonsai_draft_tree_select_b`,
// which stays collision-free across consecutive positions iff `MAX_TWIG_NODES < 31`.
const _: () = assert!(MAX_TWIG_NODES < 31);

/// Mix a monotonic retry epoch into a sampled round seed so retrying at a
/// previously visited absolute sequence position (after `rewind_round`,
/// `restore_prefix`, or `reset` with a mutated `DraftHead`) never correlates its
/// acceptance/residual uniforms with discarded proposal draws or sibling indices.
///
/// Identity when `retry_epoch == 0` so fresh un-rewound runs remain unchanged;
/// for `retry_epoch >= 1`, applies a full non-linear SplitMix64 avalanche with an
/// independent domain constant so retry epochs cannot cancel linearly against
/// `pos * C` in `uniform` or sibling indices in [`verify_twig_sampled`].
#[must_use]
pub const fn sampled_retry_seed(seed: u64, retry_epoch: u64) -> u64 {
    if retry_epoch == 0 {
        return seed;
    }
    let mut z = seed ^ retry_epoch.wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x94D0_49BB_1331_11EB;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Default node budget for `Twig` speculative verification on Apple Silicon Metal 4
/// (matches `ptq1_0_gemm_mpp8`'s `BM = 8` matrix tile with zero extra trunk GEMM cost).
pub const DEFAULT_TWIG_NODES: usize = 8;

/// Maximum branching factor (drafted siblings) per internal tree node.
pub const MAX_TWIG_CHILDREN: usize = 2;

/// Maximum internal parents drafted concurrently in one batched `blk.64` tree level.
pub const MAX_TWIG_LEVEL_WIDTH: usize = 4;

/// Sentinel parent index for the root node (`node 0`).
pub const NO_PARENT: i32 = -1;

/// Sentinel child slot index when a parent has only 1 child.
pub const NO_CHILD: u32 = u32::MAX;

/// Domain separation masks for `Twig` tree draft, accept, and residual draws.
pub const TWIG_DRAFT_SEED_MASK: u64 = 0x2468_ACE0_1357_9BDF;
const TWIG_ACCEPT_SEED_MASK: u64 = 0xA5A5_5A5A_C3C3_3C3C;
const TWIG_RESIDUAL_SEED_MASK: u64 = 0x5A5A_A5A5_3C3C_C3C3;

/// One batched `blk.64` MTP drafting level: a contiguous range of internal parent
/// nodes `parent_start .. parent_start + parents.len()` all sharing the same tree
/// `depth` (and therefore the exact same RoPE position `base_pos + depth`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwigDraftLevel {
    /// Logical depth of every parent node in this level (`0` for root).
    pub depth: u32,
    /// First node index in this contiguous parent range.
    pub parent_start: usize,
    /// Number of internal parent nodes in this level (`1..=MAX_TWIG_LEVEL_WIDTH`).
    pub parent_count: usize,
    /// For each parent `r` in `0..parent_count`, the node index of its parent
    /// (for reading `mtp_h_tree[grandparent]`; `0` for root which reads `pending_h`).
    pub parent_of_parent: [u32; MAX_TWIG_LEVEL_WIDTH],
    /// Primary child node slot for each parent `r` (`0..MAX_TWIG_NODES`).
    pub child1: [u32; MAX_TWIG_LEVEL_WIDTH],
    /// Optional secondary (without-replacement alt) child node slot (`NO_CHILD` if none).
    pub child2: [u32; MAX_TWIG_LEVEL_WIDTH],
    /// Ancestor bitmask for each parent `r` (for `blk.64` tree-masked GQA).
    pub parent_anc_mask: [u32; MAX_TWIG_LEVEL_WIDTH],
}

/// Validated, topologically ordered speculative draft tree (`1 <= n_nodes <= MAX_TWIG_NODES`).
///
/// Fields are private so callers can only construct valid acyclic trees via
/// [`Self::from_parents`], [`Self::bonsai_default`], [`Self::bonsai_wide`], or [`Self::linear`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwigTree {
    n_nodes: usize,
    max_depth: usize,
    parents: [i32; MAX_TWIG_NODES],
    depths: [u32; MAX_TWIG_NODES],
    anc_masks: [u32; MAX_TWIG_NODES],
    children: Vec<Vec<usize>>,
    draft_levels: Vec<TwigDraftLevel>,
}

/// Outcome of verifying one `Twig` draft tree against the 64-layer trunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwigVerifyResult {
    /// Winning path of node indices starting at root `0` (`len == 1 + n_accept`).
    /// For every `k`, `depths[win_nodes[k]] == k` and `win_nodes[k] >= k`.
    pub win_nodes: Vec<usize>,
    /// Emitted tokens (`1..=1 + n_accept`; ends early with `stop_tok` if hit).
    pub emitted: Vec<u32>,
    /// Number of accepted draft steps (`win_nodes.len() - 1`).
    pub n_accept: usize,
    /// Number of drafted tokens evaluated along the realized path (for stats).
    pub path_drafted: usize,
    /// Whether an alternate (non-primary, child index `>= 1`) branch was taken!
    pub took_alt_branch: bool,
}

impl TwigTree {
    /// Total nodes including root (`node 0`).
    #[must_use]
    pub const fn n_nodes(&self) -> usize {
        self.n_nodes
    }

    /// Maximum logical depth (`max_i depths[i]`).
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Parent index of each node (`0..n_nodes`; `parents[0] == -1`, `0 <= parents[i] < i`).
    #[must_use]
    pub fn parents(&self) -> &[i32] {
        self.parents.get(..self.n_nodes).unwrap_or(&[])
    }

    /// Logical depth of each node (`0..n_nodes`; `depths[0] == 0`).
    #[must_use]
    pub fn depths(&self) -> &[u32] {
        self.depths.get(..self.n_nodes).unwrap_or(&[])
    }

    /// Inclusive root-to-node ancestor bitmasks (`0..n_nodes`).
    #[must_use]
    pub fn anc_masks(&self) -> &[u32] {
        self.anc_masks.get(..self.n_nodes).unwrap_or(&[])
    }

    /// Ordered children of `node` (primary first, optional secondary second).
    #[must_use]
    pub fn children(&self, node: usize) -> &[usize] {
        self.children.get(node).map_or(&[], Vec::as_slice)
    }

    /// Batched `blk.64` drafting levels (`0..max_depth`).
    #[must_use]
    pub fn draft_levels(&self) -> &[TwigDraftLevel] {
        &self.draft_levels
    }

    /// Construct and validate a [`TwigTree`] from a topological parent slice
    /// (`parents[0] == -1`, `0 <= parents[i] < i` for `i > 0`, `len in 1..=MAX_TWIG_NODES`).
    ///
    /// Also verifies that at every depth level `d`, the internal nodes (nodes with
    /// at least one child) form a contiguous index slice of width `<= MAX_TWIG_LEVEL_WIDTH`
    /// and that every node has at most `MAX_TWIG_CHILDREN` children.
    ///
    /// # Errors
    ///
    /// Returns a static error message if any tree invariant is violated.
    #[allow(
        clippy::too_many_lines,
        reason = "validates topological order, bitmasks, and contiguous draft levels in one pass"
    )]
    pub fn from_parents(parent_list: &[i32]) -> Result<Self, &'static str> {
        let n = parent_list.len();
        if n == 0 || n > MAX_TWIG_NODES {
            return Err("twig tree node count must be in 1..=MAX_TWIG_NODES");
        }
        if parent_list.first().copied() != Some(NO_PARENT) {
            return Err("twig tree root node 0 must have parent -1");
        }
        let mut parents = [NO_PARENT; MAX_TWIG_NODES];
        let mut depths = [0_u32; MAX_TWIG_NODES];
        let mut anc_masks = [0_u32; MAX_TWIG_NODES];
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];

        anc_masks[0] = 1_u32;
        let mut max_depth = 0_usize;
        for (i, &p) in parent_list.iter().enumerate().skip(1) {
            if p < 0 {
                return Err("non-root twig node must have non-negative parent");
            }
            let pu = usize::try_from(p).map_err(|_| "parent index conversion overflow")?;
            if pu >= i {
                return Err("twig tree must be in strict topological order (parent < node)");
            }
            if let Some(slot) = parents.get_mut(i) {
                *slot = p;
            }
            let d = depths
                .get(pu)
                .copied()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or("twig depth overflow")?;
            if let Some(slot) = depths.get_mut(i) {
                *slot = d;
            }
            let p_mask = anc_masks.get(pu).copied().unwrap_or(0);
            if let Some(slot) = anc_masks.get_mut(i) {
                *slot = p_mask | (1_u32 << i);
            }
            if let Some(ch) = children.get_mut(pu) {
                ch.push(i);
                if ch.len() > MAX_TWIG_CHILDREN {
                    return Err("twig node exceeds MAX_TWIG_CHILDREN");
                }
            }
            let du = d as usize;
            if du > max_depth {
                max_depth = du;
            }
        }

        // Build contiguous level-by-level `blk.64` drafting descriptors.
        let mut draft_levels = Vec::with_capacity(max_depth);
        for d in 0..max_depth {
            let d_u32 = u32::try_from(d).map_err(|_| "depth u32 overflow")?;
            let level_parents: Vec<usize> = (0..n)
                .filter(|&u| {
                    depths.get(u).copied() == Some(d_u32)
                        && children.get(u).is_some_and(|c| !c.is_empty())
                })
                .collect();
            if level_parents.is_empty() {
                continue;
            }
            if level_parents.len() > MAX_TWIG_LEVEL_WIDTH {
                return Err("twig draft level exceeds MAX_TWIG_LEVEL_WIDTH");
            }
            let start = level_parents.first().copied().unwrap_or(0);
            for (offset, &u) in level_parents.iter().enumerate() {
                if u != start.saturating_add(offset) {
                    return Err("internal nodes at a draft level must have contiguous indices");
                }
            }
            let mut parent_of_parent = [0_u32; MAX_TWIG_LEVEL_WIDTH];
            let mut child1 = [NO_CHILD; MAX_TWIG_LEVEL_WIDTH];
            let mut child2 = [NO_CHILD; MAX_TWIG_LEVEL_WIDTH];
            let mut parent_anc_mask = [0_u32; MAX_TWIG_LEVEL_WIDTH];
            for (r, &u) in level_parents.iter().enumerate() {
                let gp = parents.get(u).copied().unwrap_or(NO_PARENT);
                if let Some(slot) = parent_of_parent.get_mut(r) {
                    *slot = u32::try_from(gp).unwrap_or(0);
                }
                let ch = children.get(u).map_or(&[][..], Vec::as_slice);
                if let Some(slot) = child1.get_mut(r) {
                    *slot = ch
                        .first()
                        .and_then(|&c| u32::try_from(c).ok())
                        .unwrap_or(NO_CHILD);
                }
                if let Some(slot) = child2.get_mut(r) {
                    *slot = ch
                        .get(1)
                        .and_then(|&c| u32::try_from(c).ok())
                        .unwrap_or(NO_CHILD);
                }
                if let Some(slot) = parent_anc_mask.get_mut(r) {
                    *slot = anc_masks.get(u).copied().unwrap_or(0);
                }
            }
            draft_levels.push(TwigDraftLevel {
                depth: d_u32,
                parent_start: start,
                parent_count: level_parents.len(),
                parent_of_parent,
                child1,
                child2,
                parent_anc_mask,
            });
        }

        Ok(Self {
            n_nodes: n,
            max_depth,
            parents,
            depths,
            anc_masks,
            children,
            draft_levels,
        })
    }

    /// Build a pruned, level-contiguous [`TwigTree`] from a canonical `(parent, depth)` table.
    fn from_canonical(canonical: &[(i32, usize)], max_depth: usize, max_nodes: usize) -> Self {
        let cap_nodes = max_nodes.clamp(1, canonical.len().min(MAX_TWIG_NODES));
        let max_table_depth = canonical.iter().map(|&(_, d)| d).max().unwrap_or(0);
        let cap_depth = max_depth.min(max_table_depth);
        if cap_depth == 0 || cap_nodes == 1 {
            return Self::linear(0);
        }
        if cap_nodes == 2 {
            return Self::linear(1);
        }

        let mut kept_old: Vec<usize> = Vec::with_capacity(cap_nodes);
        for (old_idx, &(p, d)) in canonical.iter().enumerate() {
            if kept_old.len() >= cap_nodes {
                break;
            }
            if d > cap_depth {
                continue;
            }
            if p >= 0 {
                let pu = usize::try_from(p).unwrap_or(usize::MAX);
                if !kept_old.contains(&pu) {
                    continue;
                }
            }
            kept_old.push(old_idx);
        }

        let mut is_internal = [false; MAX_TWIG_NODES];
        for &old_u in &kept_old {
            let has_child = kept_old.iter().any(|&old_c| {
                canonical
                    .get(old_c)
                    .is_some_and(|&(p, _)| usize::try_from(p).ok() == Some(old_u))
            });
            if let Some(slot) = is_internal.get_mut(old_u) {
                *slot = has_child;
            }
        }

        kept_old.sort_by_key(|&old_u| {
            let d = canonical.get(old_u).map_or(0, |&(_, d)| d);
            let internal_rank = usize::from(!is_internal.get(old_u).copied().unwrap_or(false));
            (d, internal_rank, old_u)
        });

        let mut old_to_new = [usize::MAX; MAX_TWIG_NODES];
        for (new_idx, &old_idx) in kept_old.iter().enumerate() {
            if let Some(slot) = old_to_new.get_mut(old_idx) {
                *slot = new_idx;
            }
        }
        let mut parents = Vec::with_capacity(kept_old.len());
        for &old_idx in &kept_old {
            let old_p = canonical.get(old_idx).map_or(NO_PARENT, |&(p, _)| p);
            if old_p < 0 {
                parents.push(NO_PARENT);
            } else {
                let new_p = usize::try_from(old_p)
                    .ok()
                    .and_then(|u| old_to_new.get(u).copied())
                    .and_then(|np| i32::try_from(np).ok())
                    .unwrap_or(0);
                parents.push(new_p);
            }
        }
        Self::from_parents(&parents).unwrap_or_else(|_| Self::linear(0))
    }

    /// Build the default Metal 4 `Twig` speculative draft tree (`Twig-8A`, up to
    /// `8` nodes / depth `4`, fitting inside `ptq1_0_gemm_mpp8`'s `BM = 8` matrix
    /// tile with only `4` `blk.64` drafting levels `[0]`, `[1,2]`, `[3]`, `[6]`):
    /// - Depth 0: `0` (root) -> `1` (primary), `2` (alt)
    /// - Depth 1: `1` -> `3` (primary), `4` (alt leaf); `2` -> `5` (follow-on leaf)
    /// - Depth 2: `3` -> `6` (primary)
    /// - Depth 3: `6` -> `7` (primary leaf)
    ///
    /// Gracefully prunes to any `max_depth` and `max_nodes` (e.g. near context end).
    #[must_use]
    pub fn bonsai_default(max_depth: usize, max_nodes: usize) -> Self {
        const CANONICAL_8: [(i32, usize); 8] = [
            (-1, 0), // 0: root
            (0, 1),  // 1: primary depth 1 (internal)
            (0, 1),  // 2: alt depth 1 (internal)
            (1, 2),  // 3: primary depth 2 from 1 (internal)
            (1, 2),  // 4: alt depth 2 from 1 (leaf)
            (2, 2),  // 5: primary depth 2 from 2 (leaf)
            (3, 3),  // 6: primary depth 3 from 3 (internal)
            (6, 4),  // 7: primary depth 4 from 6 (leaf)
        ];
        Self::from_canonical(&CANONICAL_8, max_depth, max_nodes)
    }

    /// Build the wide 16-node depth-7 `Twig` speculative draft tree (`7` batched
    /// `blk.64` levels of widths `[1, 2, 3, 2, 1, 1, 1]`), pruned to `max_depth`
    /// (`<= 7`) and `max_nodes` (`<= 16`).
    #[must_use]
    pub fn bonsai_wide(max_depth: usize, max_nodes: usize) -> Self {
        const CANONICAL_16: [(i32, usize); 16] = [
            (-1, 0), // 0: root
            (0, 1),  // 1: primary depth 1 (internal)
            (0, 1),  // 2: alt depth 1 (internal)
            (1, 2),  // 3: primary depth 2 from 1 (internal)
            (1, 2),  // 4: alt depth 2 from 1 (internal)
            (2, 2),  // 5: primary depth 2 from 2 (internal)
            (3, 3),  // 6: primary depth 3 from 3 (internal)
            (5, 3),  // 7: primary depth 3 from 5 (internal)
            (3, 3),  // 8: alt depth 3 from 3 (leaf)
            (4, 3),  // 9: primary depth 3 from 4 (leaf)
            (6, 4),  // 10: primary depth 4 from 6 (internal)
            (6, 4),  // 11: alt depth 4 from 6 (leaf)
            (7, 4),  // 12: primary depth 4 from 7 (leaf)
            (10, 5), // 13: primary depth 5 from 10 (internal)
            (13, 6), // 14: primary depth 6 from 13 (internal)
            (14, 7), // 15: primary depth 7 from 14 (leaf)
        ];
        Self::from_canonical(&CANONICAL_16, max_depth, max_nodes)
    }

    /// Build a degenerate linear chain of `k` drafts (`1 + k` nodes, `0 -> 1 -> ... -> k`).
    #[must_use]
    pub fn linear(k: usize) -> Self {
        let n = k.saturating_add(1).min(MAX_TWIG_NODES);
        let mut parents = Vec::with_capacity(n);
        parents.push(NO_PARENT);
        for i in 1..n {
            parents.push(i32::try_from(i.saturating_sub(1)).unwrap_or(0));
        }
        // Linear chain is always valid by construction.
        Self::from_parents(&parents).unwrap_or_else(|_| Self {
            n_nodes: 1,
            max_depth: 0,
            parents: [NO_PARENT; MAX_TWIG_NODES],
            depths: [0; MAX_TWIG_NODES],
            anc_masks: {
                let mut m = [0; MAX_TWIG_NODES];
                m[0] = 1;
                m
            },
            children: vec![Vec::new()],
            draft_levels: Vec::new(),
        })
    }

    /// Return the root-to-`node` path `[0, ..., node]` in ascending depth order.
    #[must_use]
    pub fn path_to(&self, node: usize) -> Vec<usize> {
        if node >= self.n_nodes {
            return Vec::new();
        }
        let mut rev = Vec::with_capacity(self.max_depth.saturating_add(1));
        let mut cur = node;
        for _ in 0..=self.n_nodes {
            rev.push(cur);
            let p = self.parents.get(cur).copied().unwrap_or(NO_PARENT);
            if p < 0 {
                break;
            }
            let Ok(pu) = usize::try_from(p) else {
                break;
            };
            if pu >= cur {
                break;
            }
            cur = pu;
        }
        rev.reverse();
        rev
    }
}

/// Deterministic tree verification for greedy (`sampler == None`) or fixed-seed
/// greedy-drafted sampling (`!sampled_draft`).
///
/// Given `chosen[u]` (the verifier's target token at every node `u in 0..tree.n_nodes()`,
/// where `chosen[u]` depends only on `P_u` and `(seed, base_pos + 1 + depth[u])`) and
/// `draft_tokens[0..tree.n_nodes()]`:
/// walks down from root `0`, accepting any child `c` whose `draft_tokens[c] == chosen[u]`,
/// and stops immediately on mismatch, leaf, or `stop_tok`.
///
/// Preserves the batched verifier's exact chosen token sequence while accepting
/// alternate top-2 branches whenever the primary draft misses (on Metal, batched
/// FP16-staged verify and factorized GDN can still differ from plain FP32 decode
/// at floating-point near-ties).
#[must_use]
pub fn verify_twig_deterministic(
    tree: &TwigTree,
    draft_tokens: &[u32],
    chosen: &[u32],
    stop_tok: Option<u32>,
) -> TwigVerifyResult {
    let mut win_nodes = Vec::with_capacity(tree.max_depth.saturating_add(1));
    let mut emitted = Vec::with_capacity(tree.max_depth.saturating_add(1));
    win_nodes.push(0);
    let mut cur = 0_usize;
    let mut n_accept = 0_usize;
    let mut path_drafted = 0_usize;
    let mut took_alt_branch = false;

    for _ in 0..=tree.n_nodes {
        let Some(&v_tok) = chosen.get(cur) else {
            break;
        };
        emitted.push(v_tok);
        if stop_tok == Some(v_tok) {
            break;
        }
        let ch = tree.children.get(cur).map_or(&[][..], Vec::as_slice);
        if ch.is_empty() {
            break;
        }
        path_drafted = path_drafted.saturating_add(1);
        let mut matched: Option<(usize, usize)> = None;
        for (ci, &child_idx) in ch.iter().enumerate() {
            if draft_tokens.get(child_idx).copied() == Some(v_tok) {
                matched = Some((ci, child_idx));
                break;
            }
        }
        if let Some((ci, child_idx)) = matched {
            if ci > 0 {
                took_alt_branch = true;
            }
            n_accept = n_accept.saturating_add(1);
            win_nodes.push(child_idx);
            cur = child_idx;
        } else {
            break;
        }
    }

    TwigVerifyResult {
        win_nodes,
        emitted,
        n_accept,
        path_drafted,
        took_alt_branch,
    }
}

/// Draw an index in `0..p.len()` from normalized probabilities `p` using `u in [0, 1)`.
fn draw_probs_slice(p: &[f64], u: f64) -> usize {
    let sum: f64 = p.iter().sum();
    if sum <= 0.0 || p.is_empty() {
        return 0;
    }
    let aim = u * sum;
    let mut run = 0.0_f64;
    let before = p.iter().take_while(|&&x| {
        run += x;
        aim >= run
    });
    before.count().min(p.len().saturating_sub(1))
}

/// Exact lossless multi-branch SpecInfer residual tree verification for sampled
/// decode (`--sampled-draft --tree-draft`).
///
/// At each node `u` (logical depth `d`, absolute target position `abs_pos = base_pos + 1 + d`):
/// - Computes exact target probabilities `P^(0) = P_u` over `target_vals[u]` under `params`.
/// - For each child `j` (`c = children[u][j]`) with drafted token `t_j = draft_tokens[c]`
///   and proposal `Q^(j) = (draft_q_probs[c], draft_q_ids[c])` (where child `j > 0` may be
///   drawn without replacement from `Q(. | t_0..t_{j-1})`, or skipped when its proposal
///   support is empty `sum(Q^(j)) == 0`):
///   - Accepts `t_j` with probability `min(1, P^(j)(t_j) / Q^(j)(t_j))`.
///   - On rejection, updates `P^(j+1)(x) = max(0, P^(j)(x) - Q^(j)(x)) / Z` (normalized
///     to sum to `1.0`) before testing the next sibling `j + 1`.
/// - If all children reject (or `u` is a leaf), draws the fallback/bonus token from the
///   exact final normalized residual `P^(m)`.
///
/// For EVERY token `x` in the full vocabulary and ANY tree branching factor (including
/// without-replacement sibling proposals), the unconditional emission probability at
/// every verified position equals `P_u(x)` identically.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "verifies full tree state across target top-k, draft proposals, seed, and stop token"
)]
pub fn verify_twig_sampled(
    tree: &TwigTree,
    params: &SampleParams,
    draft_tokens: &[u32],
    target_vals: &[f32],
    target_ids: &[u32],
    target_k: usize,
    draft_q_probs: &[f32],
    draft_q_ids: &[u32],
    draft_k: usize,
    seed: u64,
    base_pos: usize,
    stop_tok: Option<u32>,
) -> TwigVerifyResult {
    let mut win_nodes = Vec::with_capacity(tree.max_depth.saturating_add(1));
    let mut emitted = Vec::with_capacity(tree.max_depth.saturating_add(1));
    win_nodes.push(0);
    let mut cur = 0_usize;
    let mut n_accept = 0_usize;
    let mut path_drafted = 0_usize;
    let mut took_alt_branch = false;

    for _ in 0..=tree.n_nodes {
        let depth = usize::try_from(tree.depths.get(cur).copied().unwrap_or(0)).unwrap_or(0);
        let abs_pos = u64::try_from(base_pos.saturating_add(1).saturating_add(depth)).unwrap_or(0);
        let t_start = cur.saturating_mul(target_k);
        let t_end = t_start.saturating_add(target_k);
        let (Some(t_vals), Some(t_ids)) = (
            target_vals.get(t_start..t_end),
            target_ids.get(t_start..t_end),
        ) else {
            break;
        };

        let mut p_cur = probs(params, t_vals);
        let n_p = p_cur.len().min(t_ids.len());
        if n_p == 0 {
            break;
        }
        p_cur.truncate(n_p);

        let ch = tree.children.get(cur).map_or(&[][..], Vec::as_slice);
        if ch.is_empty() {
            // Reached a leaf: draw exact bonus token from P_cur.
            let u_bonus = uniform(seed ^ TWIG_RESIDUAL_SEED_MASK, abs_pos);
            let at = draw_probs_slice(&p_cur, u_bonus);
            if let Some(&tok) = t_ids.get(at) {
                emitted.push(tok);
            }
            break;
        }

        path_drafted = path_drafted.saturating_add(1);
        let mut accepted_child: Option<(usize, usize, u32)> = None;
        for (ci, &child_idx) in ch.iter().enumerate() {
            let Some(&d_tok) = draft_tokens.get(child_idx) else {
                continue;
            };
            let q_start = child_idx.saturating_mul(draft_k);
            let q_end = q_start.saturating_add(draft_k);
            let (Some(q_probs), Some(q_toks)) = (
                draft_q_probs.get(q_start..q_end),
                draft_q_ids.get(q_start..q_end),
            ) else {
                continue;
            };
            let q_sum: f64 = q_probs
                .iter()
                .take(q_toks.len())
                .map(|&v| {
                    if v.is_finite() {
                        f64::from(v.max(0.0))
                    } else {
                        0.0
                    }
                })
                .sum();
            if q_sum <= 0.0 {
                // Empty conditional proposal support (e.g. primary child had probability 1.0).
                continue;
            }
            let q_norm = |tok: u32| -> f64 {
                q_toks
                    .iter()
                    .zip(q_probs.iter())
                    .filter(|&(&id, _)| id == tok)
                    .map(|(_, &qp)| {
                        if qp.is_finite() {
                            f64::from(qp.max(0.0))
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
                    / q_sum
            };

            let p_d = t_ids
                .iter()
                .take(n_p)
                .position(|&id| id == d_tok)
                .and_then(|i| p_cur.get(i).copied())
                .unwrap_or(0.0);
            let q_d = q_norm(d_tok);
            let mut z = (seed ^ TWIG_ACCEPT_SEED_MASK).wrapping_add(
                u64::try_from(ci)
                    .unwrap_or(0)
                    .wrapping_mul(0x6C62_272E_07BB_0143),
            );
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let accept_seed = z ^ (z >> 31);
            let r = uniform(accept_seed, abs_pos);
            if q_d > 0.0 && r * q_d < p_d {
                accepted_child = Some((ci, child_idx, d_tok));
                break;
            }

            // Rejected child `ci`: update `p_cur` to the exact normalized residual
            // `max(0, P^(ci) - Q^(ci)) / Z` before checking sibling `ci + 1`.
            let mut next_p = Vec::with_capacity(n_p);
            let mut rsum = 0.0_f64;
            for (&tid, &pp) in t_ids.iter().zip(p_cur.iter()).take(n_p) {
                let diff = (pp - q_norm(tid)).max(0.0);
                next_p.push(diff);
                rsum += diff;
            }
            if rsum > 0.0 {
                for x in &mut next_p {
                    *x /= rsum;
                }
                p_cur = next_p;
            } else {
                // Degenerate exact-match rounding edge: preserve current normalized `p_cur`
                // and fall through cleanly to sampling from it.
                break;
            }
        }

        if let Some((ci, child_idx, d_tok)) = accepted_child {
            emitted.push(d_tok);
            if stop_tok == Some(d_tok) {
                break;
            }
            if ci > 0 {
                took_alt_branch = true;
            }
            n_accept = n_accept.saturating_add(1);
            win_nodes.push(child_idx);
            cur = child_idx;
        } else {
            let u_res = uniform(seed ^ TWIG_RESIDUAL_SEED_MASK, abs_pos);
            let at = draw_probs_slice(&p_cur, u_res);
            if let Some(&tok) = t_ids.get(at) {
                emitted.push(tok);
            }
            break;
        }
    }

    TwigVerifyResult {
        win_nodes,
        emitted,
        n_accept,
        path_drafted,
        took_alt_branch,
    }
}

/// Exact `f64` tree-cloning reference oracle for Gated DeltaNet over a [`TwigTree`]:
/// literally clones `(conv_hist, ssm_state)` at every branch node and runs standard
/// sequential [`gdn_conv_silu_step`], [`gdn_qk_l2norm`], and [`gdn_recurrence_step`].
///
/// Returns `(outputs_per_node, states_per_node)` where `outputs_per_node[i]` has
/// length `nv * head_dim` (`[nv, head_dim]`).
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::too_many_arguments,
    reason = "reference test oracle indexed by validated tree/head dimensions"
)]
pub fn reference_gdn_tree_cloning_f64(
    tree: &TwigTree,
    init_state: &GdnState,
    qkv_in: &[f32],
    conv_w: &[f32],
    decay: &[f32],
    beta: &[f32],
    nk: usize,
    nv: usize,
    head_dim: usize,
    conv_k: usize,
    eps: f32,
    tiled_hk: bool,
) -> (Vec<Vec<f64>>, Vec<GdnState>) {
    let conv_c = 2 * nk * head_dim + nv * head_dim;
    let init_ssm_f64: Vec<f64> = init_state.ssm_state.iter().map(|&x| f64::from(x)).collect();
    let mut states_ssm_f64: Vec<Vec<f64>> = Vec::with_capacity(tree.n_nodes);
    let mut states: Vec<GdnState> = Vec::with_capacity(tree.n_nodes);
    let mut outputs: Vec<Vec<f64>> = Vec::with_capacity(tree.n_nodes);

    for i in 0..tree.n_nodes {
        let p = tree.parents.get(i).copied().unwrap_or(NO_PARENT);
        let (mut st, mut ssm_f64) = if p < 0 {
            (init_state.clone(), init_ssm_f64.clone())
        } else {
            let pu = usize::try_from(p).unwrap_or(0);
            (
                states
                    .get(pu)
                    .cloned()
                    .unwrap_or_else(|| init_state.clone()),
                states_ssm_f64
                    .get(pu)
                    .cloned()
                    .unwrap_or_else(|| init_ssm_f64.clone()),
            )
        };
        let qkv_row = qkv_in.get(i * conv_c..(i + 1) * conv_c).unwrap_or(&[]);
        let conv_out = gdn_conv_silu_step(qkv_row, &mut st.conv_history, conv_w, conv_k);
        let q_raw = conv_out.get(..nk * head_dim).unwrap_or(&[]);
        let k_raw = conv_out
            .get(nk * head_dim..2 * nk * head_dim)
            .unwrap_or(&[]);
        let v_raw = conv_out.get(2 * nk * head_dim..).unwrap_or(&[]);
        let (q_norm, k_norm) = gdn_qk_l2norm(q_raw, k_raw, nk, head_dim, eps);
        let g_row = decay.get(i * nv..(i + 1) * nv).unwrap_or(&[]);
        let b_row = beta.get(i * nv..(i + 1) * nv).unwrap_or(&[]);

        // Standard GDN recurrence in exact f64 (supporting both tiled and contiguous hk mapping).
        let mut y_i = vec![0.0_f64; nv * head_dim];
        for hv in 0..nv {
            let hk = if tiled_hk { hv % nk } else { hv / (nv / nk) };
            let sbase = hv * head_dim * head_dim;
            let s_slice = ssm_f64
                .get_mut(sbase..sbase + head_dim * head_dim)
                .unwrap_or(&mut []);
            let k_h = k_norm
                .get(hk * head_dim..(hk + 1) * head_dim)
                .unwrap_or(&[]);
            let q_h = q_norm
                .get(hk * head_dim..(hk + 1) * head_dim)
                .unwrap_or(&[]);
            let v_h = v_raw.get(hv * head_dim..(hv + 1) * head_dim).unwrap_or(&[]);
            let g = f64::from(g_row.get(hv).copied().unwrap_or(0.0));
            let b = f64::from(b_row.get(hv).copied().unwrap_or(0.0));
            for row in 0..head_dim {
                let srow = s_slice
                    .get_mut(row * head_dim..(row + 1) * head_dim)
                    .unwrap_or(&mut []);
                let mut pred = 0.0_f64;
                for (sv, &kv) in srow.iter_mut().zip(k_h) {
                    *sv *= g;
                    pred += *sv * f64::from(kv);
                }
                let delta = (f64::from(v_h.get(row).copied().unwrap_or(0.0)) - pred) * b;
                let mut out_v = 0.0_f64;
                for ((sv, &kv), &qv) in srow.iter_mut().zip(k_h).zip(q_h) {
                    *sv += f64::from(kv) * delta;
                    out_v += *sv * f64::from(qv);
                }
                if let Some(dst) = y_i.get_mut(hv * head_dim + row) {
                    *dst = out_v;
                }
            }
        }
        #[allow(clippy::cast_possible_truncation, reason = "GdnState stores f32")]
        {
            st.ssm_state = ssm_f64.iter().map(|&x| x as f32).collect();
        }
        outputs.push(y_i);
        states.push(st);
        states_ssm_f64.push(ssm_f64);
    }
    (outputs, states)
}

/// Pure-Rust `f64` mirror of the **division-free factorized `Twig` GDN tree algorithm**
/// (`gdn_conv_silu_tree` + `gdn_step_tree`), verifying that reading `init_state` once
/// with zero state copies and pure-multiplication backward `cum_g` matches full tree
/// state cloning [`reference_gdn_tree_cloning_f64`] identically even when `g == 0.0`.
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "reference mirror of the GPU Twig factorized GDN tree recurrence"
)]
pub fn reference_gdn_tree_factorized_f64(
    tree: &TwigTree,
    init_state: &GdnState,
    qkv_in: &[f32],
    conv_w: &[f32],
    decay: &[f32],
    beta: &[f32],
    nk: usize,
    nv: usize,
    head_dim: usize,
    conv_k: usize,
    eps: f32,
    tiled_hk: bool,
) -> Vec<Vec<f64>> {
    let conv_c = 2 * nk * head_dim + nv * head_dim;
    let keep = conv_k.saturating_sub(1);

    // 1. Tree conv1d + SiLU without mutating `init_state.conv_history`.
    let mut conv_all = vec![0.0_f32; tree.n_nodes * conv_c];
    for i in 0..tree.n_nodes {
        let p1 = tree.parents.get(i).copied().unwrap_or(NO_PARENT);
        let p2 = if p1 >= 0 {
            tree.parents
                .get(usize::try_from(p1).unwrap_or(0))
                .copied()
                .unwrap_or(NO_PARENT)
        } else {
            NO_PARENT
        };
        let p3 = if p2 >= 0 {
            tree.parents
                .get(usize::try_from(p2).unwrap_or(0))
                .copied()
                .unwrap_or(NO_PARENT)
        } else {
            NO_PARENT
        };
        for c in 0..conv_c {
            let get_node = |node: i32| -> f64 {
                let u = usize::try_from(node).unwrap_or(0);
                f64::from(qkv_in.get(u * conv_c + c).copied().unwrap_or(0.0))
            };
            let get_hist = |slot: usize| -> f64 {
                f64::from(
                    init_state
                        .conv_history
                        .get(slot * conv_c + c)
                        .copied()
                        .unwrap_or(0.0),
                )
            };
            let cur = f64::from(qkv_in.get(i * conv_c + c).copied().unwrap_or(0.0));
            let wb = c * conv_k;
            let w =
                |k_idx: usize| -> f64 { f64::from(conv_w.get(wb + k_idx).copied().unwrap_or(0.0)) };
            let acc = match keep {
                3 => {
                    let (t0, t1, t2) = if p1 < 0 {
                        (get_hist(0), get_hist(1), get_hist(2))
                    } else if p2 < 0 {
                        (get_hist(1), get_hist(2), get_node(p1))
                    } else if p3 < 0 {
                        (get_hist(2), get_node(p2), get_node(p1))
                    } else {
                        (get_node(p3), get_node(p2), get_node(p1))
                    };
                    t0 * w(0) + t1 * w(1) + t2 * w(2) + cur * w(3)
                }
                2 => {
                    let (t0, t1) = if p1 < 0 {
                        (get_hist(0), get_hist(1))
                    } else if p2 < 0 {
                        (get_hist(1), get_node(p1))
                    } else {
                        (get_node(p2), get_node(p1))
                    };
                    t0 * w(0) + t1 * w(1) + cur * w(2)
                }
                1 => {
                    let t0 = if p1 < 0 { get_hist(0) } else { get_node(p1) };
                    t0 * w(0) + cur * w(1)
                }
                _ => cur * w(0),
            };
            #[allow(
                clippy::cast_possible_truncation,
                reason = "conv output matches f32 buffer"
            )]
            if let Some(dst) = conv_all.get_mut(i * conv_c + c) {
                *dst = silu_f64(acc) as f32;
            }
        }
    }

    // 2. Per-node Q/K L2 norm.
    let mut q_all = Vec::with_capacity(tree.n_nodes);
    let mut k_all = Vec::with_capacity(tree.n_nodes);
    for i in 0..tree.n_nodes {
        let row = conv_all.get(i * conv_c..(i + 1) * conv_c).unwrap_or(&[]);
        let (qn, kn) = gdn_qk_l2norm(
            row.get(..nk * head_dim).unwrap_or(&[]),
            row.get(nk * head_dim..2 * nk * head_dim).unwrap_or(&[]),
            nk,
            head_dim,
            eps,
        );
        q_all.push(qn);
        k_all.push(kn);
    }

    // 3. Division-free factorized GDN recurrence reading `init_state.ssm_state` ONCE per (hv, row).
    let mut outputs = vec![vec![0.0_f64; nv * head_dim]; tree.n_nodes];
    for hv in 0..nv {
        let hk = if tiled_hk { hv % nk } else { hv / (nv / nk) };
        let sbase = hv * head_dim * head_dim;
        for row in 0..head_dim {
            let s0 = init_state
                .ssm_state
                .get(sbase + row * head_dim..sbase + (row + 1) * head_dim)
                .unwrap_or(&[]);
            let mut deltas = [0.0_f64; MAX_TWIG_NODES];

            for i in 0..tree.n_nodes {
                // Collect root-to-`i` path `[0, ..., i]` and backward cumulative decay products.
                let mut rev_path = [0_usize; MAX_TWIG_NODES];
                let mut len = 0_usize;
                let mut u = i;
                loop {
                    if let Some(slot) = rev_path.get_mut(len) {
                        *slot = u;
                    }
                    len += 1;
                    let p = tree.parents.get(u).copied().unwrap_or(NO_PARENT);
                    if p < 0 {
                        break;
                    }
                    u = usize::try_from(p).unwrap_or(0);
                }
                let mut path = [0_usize; MAX_TWIG_NODES];
                for t in 0..len {
                    if let Some(dst) = path.get_mut(t) {
                        *dst = rev_path.get(len - 1 - t).copied().unwrap_or(0);
                    }
                }
                let d = len - 1;
                let mut cum_g = [1.0_f64; MAX_TWIG_NODES];
                for t in (0..d).rev() {
                    let child_node = path.get(t + 1).copied().unwrap_or(0);
                    let g_child =
                        f64::from(decay.get(child_node * nv + hv).copied().unwrap_or(0.0));
                    let next_c = cum_g.get(t + 1).copied().unwrap_or(1.0);
                    if let Some(slot) = cum_g.get_mut(t) {
                        *slot = next_c * g_child;
                    }
                }
                let g_root = f64::from(decay.get(hv).copied().unwrap_or(0.0));
                let total_g = cum_g.first().copied().unwrap_or(1.0) * g_root;

                // Reconstruct `g_i * S_{parent(i)}[row, :]` directly in a single vector!
                let mut p_row: Vec<f64> = s0.iter().map(|&sv| f64::from(sv) * total_g).collect();
                for t in 0..d {
                    let anc = path.get(t).copied().unwrap_or(0);
                    let w = cum_g.get(t).copied().unwrap_or(0.0)
                        * deltas.get(anc).copied().unwrap_or(0.0);
                    let k_anc = k_all
                        .get(anc)
                        .and_then(|v| v.get(hk * head_dim..(hk + 1) * head_dim))
                        .unwrap_or(&[]);
                    for (dst, &ka) in p_row.iter_mut().zip(k_anc) {
                        *dst += w * f64::from(ka);
                    }
                }

                let k_i = k_all
                    .get(i)
                    .and_then(|v| v.get(hk * head_dim..(hk + 1) * head_dim))
                    .unwrap_or(&[]);
                let q_i = q_all
                    .get(i)
                    .and_then(|v| v.get(hk * head_dim..(hk + 1) * head_dim))
                    .unwrap_or(&[]);
                let v_val = f64::from(
                    conv_all
                        .get(i * conv_c + 2 * nk * head_dim + hv * head_dim + row)
                        .copied()
                        .unwrap_or(0.0),
                );
                let b_i = f64::from(beta.get(i * nv + hv).copied().unwrap_or(0.0));

                let pred: f64 = p_row
                    .iter()
                    .zip(k_i)
                    .map(|(&pv, &kv)| pv * f64::from(kv))
                    .sum();
                let d_i = (v_val - pred) * b_i;
                if let Some(slot) = deltas.get_mut(i) {
                    *slot = d_i;
                }
                let mut out_v = 0.0_f64;
                for ((pv, &kv), &qv) in p_row.iter_mut().zip(k_i).zip(q_i) {
                    *pv += f64::from(kv) * d_i;
                    out_v += *pv * f64::from(qv);
                }
                if let Some(dst) = outputs
                    .get_mut(i)
                    .and_then(|v| v.get_mut(hv * head_dim + row))
                {
                    *dst = out_v;
                }
            }
        }
    }
    outputs
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "unit test fixtures and exact probability verification"
)]
mod tests {
    use super::*;

    #[test]
    fn bonsai_default_tree_invariants_hold_for_all_pruned_sizes() {
        for max_depth in 0..=7 {
            for max_nodes in 1..=MAX_TWIG_NODES {
                for tree in [
                    TwigTree::bonsai_default(max_depth, max_nodes),
                    TwigTree::bonsai_wide(max_depth, max_nodes),
                ] {
                    assert!(tree.n_nodes >= 1 && tree.n_nodes <= max_nodes);
                    assert!(tree.max_depth <= max_depth);
                    assert_eq!(tree.parents[0], NO_PARENT);
                    assert_eq!(tree.depths[0], 0);
                    assert_eq!(tree.anc_masks[0], 1);
                    let rebuilt = TwigTree::from_parents(&tree.parents[..tree.n_nodes]).unwrap();
                    assert_eq!(rebuilt, tree);
                    for i in 1..tree.n_nodes {
                        let p = usize::try_from(tree.parents[i]).unwrap();
                        assert!(p < i);
                        assert_eq!(tree.depths[i], tree.depths[p] + 1);
                        assert_ne!(tree.anc_masks[i] & (1 << i), 0);
                        assert_ne!(tree.anc_masks[i] & (1 << p), 0);
                        assert_ne!(tree.anc_masks[i] & 1, 0);
                    }
                }
            }
        }
        let def = TwigTree::bonsai_default(7, DEFAULT_TWIG_NODES);
        assert_eq!(def.n_nodes, 8);
        assert_eq!(def.max_depth, 4);
        assert_eq!(def.draft_levels.len(), 4);
        assert_eq!(def.children[0], vec![1, 2]);
        assert_eq!(def.children[1], vec![3, 4]);
        assert_eq!(def.children[2], vec![5]);
        assert_eq!(def.children[3], vec![6]);
        assert_eq!(def.children[6], vec![7]);

        let wide = TwigTree::bonsai_wide(7, 16);
        assert_eq!(wide.n_nodes, 16);
        assert_eq!(wide.max_depth, 7);
        assert_eq!(wide.draft_levels.len(), 7);
        assert_eq!(wide.children[0], vec![1, 2]);
        assert_eq!(wide.children[1], vec![3, 4]);
        assert_eq!(wide.children[2], vec![5]);
    }

    #[test]
    fn twig_factorized_gdn_matches_state_cloning_oracle_including_zero_decay() {
        let tree = TwigTree::bonsai_wide(7, 16);
        let (nk, nv, hd, conv_k) = (2_usize, 4_usize, 8_usize, 4_usize);
        let conv_c = 2 * nk * hd + nv * hd;

        let mut init = GdnState::zeros(nk, nv, hd, conv_k);
        for (idx, v) in init.conv_history.iter_mut().enumerate() {
            *v = (((idx as f64) * 0.137).sin() * 0.4) as f32;
        }
        for (idx, v) in init.ssm_state.iter_mut().enumerate() {
            *v = (((idx as f64) * 0.071 + 0.5).cos() * 0.3) as f32;
        }

        let qkv: Vec<f32> = (0..tree.n_nodes * conv_c)
            .map(|i| (((i as f64) * 0.193).sin() * 0.6) as f32)
            .collect();
        let conv_w: Vec<f32> = (0..conv_c * conv_k)
            .map(|i| (((i as f64) * 0.251).cos() * 0.5) as f32)
            .collect();
        let mut decay: Vec<f32> = (0..tree.n_nodes * nv)
            .map(|i| 0.4 + 0.5 * (((i as f64) * 0.31).sin().abs() as f32))
            .collect();
        // Inject exact `g == 0.0` resets at internal branch nodes (node 1 head 0,
        // node 3 head 2, node 5 head 1) to prove division-free exactness!
        decay[nv] = 0.0;
        decay[3 * nv + 2] = 0.0;
        decay[5 * nv + 1] = 0.0;
        let beta: Vec<f32> = (0..tree.n_nodes * nv)
            .map(|i| 0.15 + 0.7 * (((i as f64) * 0.17).cos().abs() as f32))
            .collect();

        for tiled_hk in [false, true] {
            let (ref_out, _ref_states) = reference_gdn_tree_cloning_f64(
                &tree, &init, &qkv, &conv_w, &decay, &beta, nk, nv, hd, conv_k, 1e-6, tiled_hk,
            );
            let fac_out = reference_gdn_tree_factorized_f64(
                &tree, &init, &qkv, &conv_w, &decay, &beta, nk, nv, hd, conv_k, 1e-6, tiled_hk,
            );
            assert_eq!(ref_out.len(), fac_out.len());
            for (node, (r, f)) in ref_out.iter().zip(&fac_out).enumerate() {
                let max_err = r
                    .iter()
                    .zip(f)
                    .map(|(&a, &b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-12,
                    "factorized GDN tree mismatch at node {node} (tiled={tiled_hk}): max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn twig_sampled_verification_preserves_exact_target_distribution_analytically_and_empirically()
    {
        // Depth-1 width-2 tree (`0 -> {1, 2}`) with without-replacement sibling proposals
        // over a 5-token vocab (where draft shortlist only sees 4 of the 5 tokens — testing
        // partial support Q(tok 4) == 0!).
        let tree = TwigTree::from_parents(&[-1, 0, 0]).unwrap();
        let params = SampleParams {
            temp: 1.0,
            top_k: 5,
            top_p: 1.0,
            min_p: 0.0,
        };
        let target_logits = [2.1_f32, 1.5, 0.9, 0.4, -0.2];
        let target_ids = [10_u32, 20, 30, 40, 50];
        let p_exact = probs(&params, &target_logits);

        // Intentionally sharper/skewed proposal Q over only 4 of the 5 tokens (token 50
        // omitted, modeling sharper `0.80 * temp` drafting with partial shortlist support!).
        let q_ids = [10_u32, 20, 30, 40];
        let q_base = [0.75_f64, 0.15, 0.07, 0.03];

        // 1. Exact analytical verification of the without-replacement 2-child law:
        //    Sum over all (t1, t2 != t1) draws with exact conditional probabilities.
        let mut p_marginal = [0.0_f64; 5];
        for (i1, &t1) in q_ids.iter().enumerate() {
            let p_draw_t1 = q_base[i1];
            let p_t1 = p_exact[i1];
            let alpha1 = if q_base[i1] > 0.0 {
                (p_t1 / q_base[i1]).min(1.0)
            } else {
                0.0
            };
            // Branch A: child 1 accepted.
            p_marginal[i1] += p_draw_t1 * alpha1;

            // Branch B: child 1 rejected -> residual P^(1) and conditional Q^(2)(. | t1).
            let mut p1 = [0.0_f64; 5];
            let mut z1 = 0.0_f64;
            for k in 0..5 {
                let qk = if k < 4 { q_base[k] } else { 0.0 };
                p1[k] = (p_exact[k] - qk).max(0.0);
                z1 += p1[k];
            }
            for x in &mut p1 {
                *x /= z1;
            }
            let rem_q = 1.0 - q_base[i1];
            for (i2, &t2) in q_ids.iter().enumerate() {
                if t2 == t1 {
                    continue;
                }
                let q2_t2 = q_base[i2] / rem_q;
                let w_pair = p_draw_t1 * (1.0 - alpha1) * q2_t2;
                let alpha2 = (p1[i2] / q2_t2).min(1.0);
                p_marginal[i2] += w_pair * alpha2;

                let mut p2 = [0.0_f64; 5];
                let mut z2 = 0.0_f64;
                for k in 0..5 {
                    let q2k = if k < 4 && k != i1 {
                        q_base[k] / rem_q
                    } else {
                        0.0
                    };
                    p2[k] = (p1[k] - q2k).max(0.0);
                    z2 += p2[k];
                }
                for k in 0..5 {
                    p_marginal[k] += w_pair * (1.0 - alpha2) * (p2[k] / z2);
                }
            }
        }
        for k in 0..5 {
            assert!(
                (p_marginal[k] - p_exact[k]).abs() < 1e-12,
                "analytical marginal mismatch at token {k}: got {} expected {}",
                p_marginal[k],
                p_exact[k]
            );
        }

        // 2. Empirical Monte Carlo verification of `verify_twig_sampled` itself (40,000 draws).
        let n_trials = 40_000_usize;
        let mut counts = [0_usize; 5];
        let mut alt_accepts = 0_usize;
        let mut all_t_vals = vec![0.0_f32; 3 * 5];
        let mut all_t_ids = vec![0_u32; 3 * 5];
        for r in 0..3 {
            all_t_vals[r * 5..(r + 1) * 5].copy_from_slice(&target_logits);
            all_t_ids[r * 5..(r + 1) * 5].copy_from_slice(&target_ids);
        }
        for trial in 0..n_trials {
            let seed = 0xCAFE_BABE_u64.wrapping_add(trial as u64);
            let u1 = uniform(seed ^ TWIG_DRAFT_SEED_MASK, 1);
            let i1 = draw_probs_slice(&q_base, u1);
            let rem_q = 1.0 - q_base[i1];
            let mut q2 = [0.0_f64; 4];
            for k in 0..4 {
                if k != i1 {
                    q2[k] = q_base[k] / rem_q;
                }
            }
            let u2 = uniform(seed ^ TWIG_DRAFT_SEED_MASK, 2);
            let i2 = draw_probs_slice(&q2, u2);
            assert_ne!(i1, i2);

            let draft_tokens = [999_u32, q_ids[i1], q_ids[i2]];
            let mut dq_probs = vec![0.0_f32; 3 * 4];
            let mut dq_ids = vec![0_u32; 3 * 4];
            for k in 0..4 {
                dq_probs[4 + k] = q_base[k] as f32;
                dq_ids[4 + k] = q_ids[k];
                dq_probs[8 + k] = q2[k] as f32;
                dq_ids[8 + k] = q_ids[k];
            }
            let res = verify_twig_sampled(
                &tree,
                &params,
                &draft_tokens,
                &all_t_vals,
                &all_t_ids,
                5,
                &dq_probs,
                &dq_ids,
                4,
                seed,
                100,
                None,
            );
            let tok = res.emitted[0];
            let pos = target_ids.iter().position(|&id| id == tok).unwrap();
            counts[pos] += 1;
            if res.took_alt_branch {
                alt_accepts += 1;
            }
        }
        assert!(
            alt_accepts > 2000,
            "expected substantial alt-branch rescues, got {alt_accepts}"
        );
        // Pearson chi-square with 4 dof: 99.99% critical value is 23.51.
        let mut chi2 = 0.0_f64;
        for k in 0..5 {
            let exp = p_exact[k] * (n_trials as f64);
            let diff = (counts[k] as f64) - exp;
            chi2 += (diff * diff) / exp;
        }
        assert!(
            chi2 < 23.5,
            "verify_twig_sampled distribution drifted from exact P: chi2={chi2:.2}, counts={counts:?}, p={p_exact:?}"
        );
    }

    #[test]
    fn twig_deterministic_verifier_accepts_alt_branch_and_respects_stop_token() {
        let tree = TwigTree::bonsai_default(4, 10);
        // Node 0 -> {1, 2}; node 2 -> {5}; node 5 -> {7}.
        let mut drafts = vec![0_u32; tree.n_nodes];
        drafts[0] = 100;
        drafts[1] = 10;
        drafts[2] = 20; // alt child of 0!
        let c5 = tree.children[2][0];
        drafts[c5] = 30;
        let mut chosen = vec![999_u32; tree.n_nodes];
        chosen[0] = 20; // matches alt child 2!
        chosen[2] = 30; // matches child c5 of 2!
        chosen[c5] = 40; // mismatch/bonus

        let res = verify_twig_deterministic(&tree, &drafts, &chosen, None);
        assert!(res.took_alt_branch);
        assert_eq!(res.n_accept, 2);
        assert_eq!(res.win_nodes, vec![0, 2, c5]);
        assert_eq!(res.emitted, vec![20, 30, 40]);

        // Stopping on token 30 must emit 30 and leave `win_nodes` at `[0, 2]` (`n_accept == 1`)!
        let res_stop = verify_twig_deterministic(&tree, &drafts, &chosen, Some(30));
        assert!(res_stop.took_alt_branch);
        assert_eq!(res_stop.n_accept, 1);
        assert_eq!(res_stop.win_nodes, vec![0, 2]);
        assert_eq!(res_stop.emitted, vec![20, 30]);
    }

    #[test]
    fn twig_sampled_rewind_retry_epoch_eliminates_shortlist_mutation_bias() {
        // Two-round distribution regression:
        // Target P is exact 50/50 over tokens {A=10, B=20}.
        // Round 1 proposes Q1 concentrated on A (1.0 on A, 0.0 on B), modeling B missing
        // from DraftHead; if Round 1 rejects A and draws B, B is added to DraftHead so after
        // rewind, Round 2 proposes Q2 concentrated on B (0.0 on A, 1.0 on B) at the exact
        // same absolute position `abs_pos`.
        // Reusing the same RNG seed biases Round 2 to ~100% A; advancing `retry_epoch` via
        // `sampled_retry_seed` restores an exact unbiased 50/50 distribution.
        let tree = TwigTree::linear(1);
        let params = SampleParams {
            temp: 1.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
        };
        let target_vals = [0.0_f32, 0.0, 0.0, 0.0];
        let target_ids = [10_u32, 20, 10, 20];
        let drafts_first = [999_u32, 10];
        let drafts_second = [999_u32, 20];
        let prop_first = [0.0_f32, 0.0, 1.0, 0.0];
        let prop_second = [0.0_f32, 0.0, 0.0, 1.0];
        let q_ids = [10_u32, 20, 10, 20];

        let n_trials = 20_000_usize;
        let mut reused_a = 0_usize;
        let mut epoch_a = 0_usize;
        for trial in 0..n_trials {
            let seed = 0x511B_CAFE_0000_0000_u64.wrapping_add(trial as u64);
            let r1 = verify_twig_sampled(
                &tree,
                &params,
                &drafts_first,
                &target_vals,
                &target_ids,
                2,
                &prop_first,
                &q_ids,
                2,
                seed,
                77,
                None,
            );
            // Round 1 introduces B into shortlist iff A was rejected (r1 emitted B=20).
            let (r2_drafts, r2_q) = if r1.emitted[0] == 20 {
                (&drafts_second, &prop_second)
            } else {
                (&drafts_first, &prop_first)
            };

            // Control: reusing the identical seed collapses to ~100% A!
            let r2_reused = verify_twig_sampled(
                &tree,
                &params,
                r2_drafts,
                &target_vals,
                &target_ids,
                2,
                r2_q,
                &q_ids,
                2,
                seed,
                77,
                None,
            );
            if r2_reused.emitted[0] == 10 {
                reused_a += 1;
            }

            // Fix: advancing retry epoch via `sampled_retry_seed(seed, 1)` stays 50/50!
            let r2_epoch = verify_twig_sampled(
                &tree,
                &params,
                r2_drafts,
                &target_vals,
                &target_ids,
                2,
                r2_q,
                &q_ids,
                2,
                sampled_retry_seed(seed, 1),
                77,
                None,
            );
            if r2_epoch.emitted[0] == 10 {
                epoch_a += 1;
            }
        }
        // Control proves the bug would collapse to ~100% A without retry_epoch isolation.
        assert_eq!(reused_a, n_trials);
        // With `sampled_retry_seed(seed, 1)`, 20K trials of 50/50 (std = 70.7) pass chi2 < 15.1 (99.99%).
        let expected = (n_trials as f64) * 0.5;
        let diff = (epoch_a as f64) - expected;
        let chi2 = (diff * diff) / expected + (diff * diff) / expected;
        assert!(
            chi2 < 15.1,
            "sampled_retry_seed drifted from exact 50/50 after rewind: epoch_a={epoch_a}/{n_trials}, chi2={chi2:.2}"
        );
    }

    #[test]
    fn twig_sampled_two_child_rewind_has_no_sibling_uniform_collision() {
        // Two-child tree (`parents = [-1, 0, 0]`) shortlist-mutation regression:
        // Target P is exact 50/50 over {B=20, C=30} with P(A=10) = 0.
        // Round 0 proposes ordered siblings [A, B] (Q^(0)=1 on A, Q^(1)=1 on B).
        // When B is rejected and C is emitted via residual, C enters the shortlist as
        // primary child so Round 1 proposes ordered siblings [C, A].
        // If epoch=1 collided with sibling=1's uniform, C would always be rejected and
        // marginal P(B) would inflate toward 75/25; with domain-separated SplitMix64
        // `sampled_retry_seed` and non-linear sibling mixing, Round 1 stays exact 50/50.
        let tree = TwigTree::from_parents(&[-1, 0, 0]).unwrap();
        let params = SampleParams {
            temp: 1.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
        };
        // 3 nodes, topk = 2: node 0 target is 50/50 over {B=20, C=30}.
        let target_vals = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0];
        let target_ids = [20_u32, 30, 20, 30, 20, 30];
        let drafts_r0 = [999_u32, 10, 20]; // child0=A, child1=B
        let drafts_r1 = [999_u32, 30, 10]; // child0=C, child1=A
        // Proposal slices per node (n_nodes=3, q_topk=2):
        // r0: node 1 has Q^(0)=1.0 on A(10), node 2 has Q^(1)=1.0 on B(20).
        let q_probs_r0 = [0.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let q_ids_r0 = [10_u32, 20, 10, 20, 20, 10];
        // r1: node 1 has Q^(0)=1.0 on C(30), node 2 has Q^(1)=1.0 on A(10).
        let q_probs_r1 = [0.0_f32, 0.0, 1.0, 0.0, 1.0, 0.0];
        let q_ids_r1 = [30_u32, 10, 30, 10, 10, 30];

        let n_trials = 20_000_usize;
        let mut epoch_b = 0_usize;
        for trial in 0..n_trials {
            let seed = 0x7A11_BEEF_0000_0000_u64.wrapping_add(trial as u64);
            let r0 = verify_twig_sampled(
                &tree,
                &params,
                &drafts_r0,
                &target_vals,
                &target_ids,
                2,
                &q_probs_r0,
                &q_ids_r0,
                2,
                seed,
                113,
                None,
            );
            let (d1, qp1, qi1) = if r0.emitted[0] == 30 {
                (&drafts_r1, &q_probs_r1, &q_ids_r1)
            } else {
                (&drafts_r0, &q_probs_r0, &q_ids_r0)
            };
            let r1 = verify_twig_sampled(
                &tree,
                &params,
                d1,
                &target_vals,
                &target_ids,
                2,
                qp1,
                qi1,
                2,
                sampled_retry_seed(seed, 1),
                113,
                None,
            );
            if r1.emitted[0] == 20 {
                epoch_b += 1;
            }
        }
        let expected = (n_trials as f64) * 0.5;
        let diff = (epoch_b as f64) - expected;
        let chi2 = 2.0 * (diff * diff) / expected;
        assert!(
            chi2 < 15.1,
            "two-child rewind collided with sibling uniform: epoch_b={epoch_b}/{n_trials}, chi2={chi2:.2}"
        );
    }
}
