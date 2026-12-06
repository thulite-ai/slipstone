//! Tree speculation's CPU core: a drafted token tree of at most
//! [`MAX_TREE_NODES`] nodes verified in the one batched pass that verifies
//! a linear draft today ([`MAX_BATCH_ROWS`] rows), with everything the
//! device needs to run it exactly and everything the commit needs after it.
//!
//! - [`DraftTree`]: the nodes in topological order. Node 0 is the anchor
//!   (the last committed token, no parent, depth 0); every other node's
//!   parent comes before it and its depth is its parent's plus one; two
//!   children of one parent never carry the same token, so at most one
//!   child can match the target's choice. [`DraftTree::from_parents`]
//!   checks all of it; [`DraftTree::linear`] is today's chain as a tree;
//!   [`plan_tree`] splits the chain in two where the drafter is unsure.
//! - [`TreeLayout`]: the tree as the verify kernels read it, in one upload
//!   ([`TreeLayout::words`]): each row's ancestor bits (the attention mask
//!   over the batch's rows), its position offset (its depth, so a node's
//!   `RoPE` and KV position is the anchor's plus its depth), and for each
//!   of Inkling 2's four-tap short convolutions the four inputs a row's
//!   output reads, along its own ancestor chain rather than the rows
//!   before it.
//! - [`verify_tree`]: the target's greedy choice after every node walks the
//!   tree from the anchor; the walk's tokens are the ones plain greedy
//!   decoding emits, the matched path's rows are moved down to contiguous
//!   KV slots ([`TreeCommit::kv_moves`], each source at or after its
//!   destination, so moving them in order overwrites nothing still to be
//!   read), and [`TreeCommit::conv_tail`] names the three inputs each
//!   convolution state keeps.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "indices and depths of a tree of at most eight nodes, each checked on construction"
)]

use std::fmt;

use super::p7::MAX_BATCH_ROWS;
use crate::Refusal;

/// Most nodes a drafted tree holds, the anchor among them: one verify
/// batch's rows.
pub const MAX_TREE_NODES: usize = MAX_BATCH_ROWS;

/// Inputs a short convolution's output reads (Inkling 2's `conv_taps`).
pub const CONV_TAPS: usize = 4;

/// Inputs a convolution state keeps between batches (`CONV_TAPS - 1`).
pub const STATE_TAPS: usize = CONV_TAPS - 1;

/// [`TreeLayout::words`]' length: the masks, the offsets, then the
/// convolution sources row by row.
pub const LAYOUT_WORDS: usize = MAX_TREE_NODES * (2 + CONV_TAPS);

/// Why a tree, a plan or a verification is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeRefusal {
    /// No nodes (a tree holds its anchor at least).
    Empty,
    /// More nodes than one verify batch's rows.
    TooMany {
        /// The nodes given.
        nodes: usize,
    },
    /// Tokens and parents of different lengths.
    Lengths {
        /// Tokens given.
        tokens: usize,
        /// Parents given.
        parents: usize,
    },
    /// The anchor (node 0) given a parent.
    RootParent {
        /// The parent given.
        parent: usize,
    },
    /// A node after the anchor without a parent.
    Orphan {
        /// The node.
        node: usize,
    },
    /// A parent at or after its child (out of range, or a cycle).
    BadParent {
        /// The node.
        node: usize,
        /// Its parent.
        parent: usize,
    },
    /// Two children of one parent with the same token.
    DuplicateSibling {
        /// The later child.
        node: usize,
        /// The earlier one.
        sibling: usize,
        /// Their token.
        token: u32,
    },
    /// Greedy choices for a different number of nodes than the tree has.
    Predictions {
        /// The tree's nodes.
        nodes: usize,
        /// The choices given.
        predictions: usize,
    },
    /// A planner input out of range.
    Plan(&'static str),
}

impl fmt::Display for TreeRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("an empty draft tree"),
            Self::TooMany { nodes } => {
                write!(f, "a draft tree of {nodes} nodes (1 to {MAX_TREE_NODES})")
            }
            Self::Lengths { tokens, parents } => {
                write!(f, "{tokens} tokens and {parents} parents")
            }
            Self::RootParent { parent } => write!(f, "the anchor given parent {parent}"),
            Self::Orphan { node } => write!(f, "node {node} without a parent"),
            Self::BadParent { node, parent } => {
                write!(f, "node {node}'s parent {parent} is not before it")
            }
            Self::DuplicateSibling {
                node,
                sibling,
                token,
            } => write!(
                f,
                "nodes {sibling} and {node} share a parent and token {token}"
            ),
            Self::Predictions { nodes, predictions } => {
                write!(
                    f,
                    "{predictions} greedy choices for a tree of {nodes} nodes"
                )
            }
            Self::Plan(why) => write!(f, "a tree plan: {why}"),
        }
    }
}

impl std::error::Error for TreeRefusal {}

impl From<TreeRefusal> for Refusal {
    fn from(why: TreeRefusal) -> Self {
        super::shape("tree", why.to_string())
    }
}

/// A drafted token tree, checked: see the module's notes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftTree {
    n: usize,
    token: [u32; MAX_TREE_NODES],
    /// Each node's parent (the anchor's own index for the anchor).
    parent: [usize; MAX_TREE_NODES],
    depth: [usize; MAX_TREE_NODES],
}

impl DraftTree {
    /// A tree from its tokens and each node's parent (`None` for the anchor
    /// alone), in topological order.
    ///
    /// # Errors
    ///
    /// Every [`TreeRefusal`] but `Predictions` and `Plan`: no nodes, more
    /// than [`MAX_TREE_NODES`], lengths that differ, a parent on the anchor
    /// or none on another node, a parent not before its child, or two
    /// children of one parent sharing a token.
    pub fn from_parents(tokens: &[u32], parents: &[Option<usize>]) -> Result<Self, TreeRefusal> {
        let n = tokens.len();
        if n != parents.len() {
            return Err(TreeRefusal::Lengths {
                tokens: n,
                parents: parents.len(),
            });
        }
        if n == 0 {
            return Err(TreeRefusal::Empty);
        }
        if n > MAX_TREE_NODES {
            return Err(TreeRefusal::TooMany { nodes: n });
        }
        if let Some(parent) = parents[0] {
            return Err(TreeRefusal::RootParent { parent });
        }
        let mut tree = Self {
            n,
            token: [0; MAX_TREE_NODES],
            parent: [0; MAX_TREE_NODES],
            depth: [0; MAX_TREE_NODES],
        };
        tree.token[0] = tokens[0];
        for node in 1..n {
            let parent = parents[node].ok_or(TreeRefusal::Orphan { node })?;
            if parent >= node {
                return Err(TreeRefusal::BadParent { node, parent });
            }
            let token = tokens[node];
            if let Some(sibling) =
                (1..node).find(|&s| tree.parent[s] == parent && tree.token[s] == token)
            {
                return Err(TreeRefusal::DuplicateSibling {
                    node,
                    sibling,
                    token,
                });
            }
            tree.token[node] = token;
            tree.parent[node] = parent;
            tree.depth[node] = tree.depth[parent] + 1;
        }
        Ok(tree)
    }

    /// Today's linear draft as a tree: the anchor, then each draft the
    /// child of the one before.
    ///
    /// # Errors
    ///
    /// [`TreeRefusal::TooMany`] past [`MAX_TREE_NODES`] nodes.
    pub fn linear(anchor: u32, drafts: &[u32]) -> Result<Self, TreeRefusal> {
        let tokens: Vec<u32> = core::iter::once(anchor)
            .chain(drafts.iter().copied())
            .collect();
        let parents: Vec<Option<usize>> = (0..tokens.len()).map(|i| i.checked_sub(1)).collect();
        Self::from_parents(&tokens, &parents)
    }

    /// The nodes, the anchor among them (1 to [`MAX_TREE_NODES`]).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.n
    }

    /// Never: a tree holds its anchor.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The tokens, node by node.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.token[..self.n]
    }

    /// Node `i`'s token, `None` past the tree.
    #[must_use]
    pub fn token(&self, i: usize) -> Option<u32> {
        (i < self.n).then(|| self.token[i])
    }

    /// Node `i`'s parent: `None` for the anchor and past the tree.
    #[must_use]
    pub fn parent(&self, i: usize) -> Option<usize> {
        (i > 0 && i < self.n).then(|| self.parent[i])
    }

    /// Node `i`'s depth (the anchor's 0), `None` past the tree.
    #[must_use]
    pub fn depth(&self, i: usize) -> Option<usize> {
        (i < self.n).then(|| self.depth[i])
    }

    /// The deepest node's depth.
    #[must_use]
    pub fn max_depth(&self) -> usize {
        self.depth[..self.n].iter().copied().max().unwrap_or(0)
    }

    /// Node `i`'s children, in order.
    pub fn children(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        (1..self.n).filter(move |&c| self.parent[c] == i)
    }

    /// Node `cur`'s child carrying `token`: at most one, by construction.
    #[must_use]
    pub fn child_with(&self, cur: usize, token: u32) -> Option<usize> {
        self.children(cur).find(|&c| self.token[c] == token)
    }

    /// The device's view of the tree.
    #[must_use]
    pub fn layout(&self) -> TreeLayout {
        let mut layout = TreeLayout {
            n: self.n,
            anc_mask: [0; MAX_TREE_NODES],
            pos_off: [0; MAX_TREE_NODES],
            conv_src: [[0; CONV_TAPS]; MAX_TREE_NODES],
        };
        for i in 0..self.n {
            // The ancestor chain, the node itself first; parents precede
            // their children, so every bit set is at or below bit i.
            let mut mask = 0u32;
            let mut a = i;
            loop {
                mask |= 1 << a;
                if a == 0 {
                    break;
                }
                a = self.parent[a];
            }
            layout.anc_mask[i] = mask;
            layout.pos_off[i] = small_u32(self.depth[i]);
            layout.conv_src[i] = self.conv_sources(i);
        }
        layout
    }

    /// Node `i`'s four convolution inputs, oldest first: its ancestors (the
    /// anchor's included) and itself as rows, the state's last inputs
    /// (`-1` the latest) where the chain runs out.
    fn conv_sources(&self, i: usize) -> [i32; CONV_TAPS] {
        let mut src = [0i32; CONV_TAPS];
        let mut a = Some(i);
        let mut state = 0i32;
        for slot in (0..CONV_TAPS).rev() {
            if let Some(row) = a {
                src[slot] = small_i32(row);
                a = (row > 0).then(|| self.parent[row]);
            } else {
                state -= 1;
                src[slot] = state;
            }
        }
        src
    }

    /// Expected drafted tokens accepted a round when the target picks node
    /// `i`'s token with probability `p[i]` once its parent is reached (`p[0]`
    /// unread), independently: each node counts by the chance its whole path
    /// is chosen (siblings carry distinct tokens, so those chances add).
    ///
    /// # Errors
    ///
    /// [`TreeRefusal::Predictions`] when `p` is not a probability a node.
    pub fn expected_accepted(&self, p: &[f64]) -> Result<f64, TreeRefusal> {
        if p.len() != self.n {
            return Err(TreeRefusal::Predictions {
                nodes: self.n,
                predictions: p.len(),
            });
        }
        let mut reach = [0f64; MAX_TREE_NODES];
        reach[0] = 1.0;
        let mut total = 0.0;
        for i in 1..self.n {
            reach[i] = reach[self.parent[i]] * p[i];
            total += reach[i];
        }
        Ok(total)
    }
}

/// A tree as the verify kernels read it; rows past [`TreeLayout::n`] are
/// zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeLayout {
    /// The rows in use.
    pub n: usize,
    /// Bit `j` of row `i`: node `j` is node `i` or one of its ancestors
    /// (never for `j > i`), the rows row `i`'s attention may read.
    pub anc_mask: [u32; MAX_TREE_NODES],
    /// Row `i`'s position past the anchor's (its depth).
    pub pos_off: [u32; MAX_TREE_NODES],
    /// Row `i`'s four convolution inputs, oldest first: `>= 0` a batch row,
    /// `-1`, `-2`, `-3` the convolution state's latest, second and third
    /// latest input (the last three before the batch).
    pub conv_src: [[i32; CONV_TAPS]; MAX_TREE_NODES],
}

impl TreeLayout {
    /// The layout in one upload: the eight masks, the eight offsets, then
    /// each row's four convolution sources (two's complement).
    #[must_use]
    pub fn words(&self) -> [u32; LAYOUT_WORDS] {
        let mut w = [0u32; LAYOUT_WORDS];
        w[..MAX_TREE_NODES].copy_from_slice(&self.anc_mask);
        w[MAX_TREE_NODES..2 * MAX_TREE_NODES].copy_from_slice(&self.pos_off);
        for (i, src) in self.conv_src.iter().enumerate() {
            for (k, &s) in src.iter().enumerate() {
                w[2 * MAX_TREE_NODES + i * CONV_TAPS + k] = s.cast_unsigned();
            }
        }
        w
    }
}

/// What a verified tree commits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeCommit {
    /// The matched path's rows: the anchor, then each accepted node
    /// (strictly increasing).
    pub accepted_rows: Vec<usize>,
    /// The tokens the round emits: each accepted node's, then the target's
    /// own choice after the last (as many as `accepted_rows`).
    pub emitted_tokens: Vec<u32>,
    /// `(src_row, dst_slot)` for every kept row, `dst_slot` ascending from
    /// 0: row `src_row`'s KV moves to the anchor's position plus
    /// `dst_slot`. `src_row >= dst_slot` always, so the moves done in order
    /// never overwrite a row still to be read (`src_row == dst_slot` moves
    /// nothing).
    pub kv_moves: Vec<(usize, usize)>,
    /// The three inputs each convolution state keeps, oldest first, in
    /// [`TreeLayout::conv_src`]'s terms (batch rows, or the old state's).
    pub conv_tail: [i32; STATE_TAPS],
}

impl TreeCommit {
    /// Rows kept (the anchor and the accepted drafts).
    #[must_use]
    pub fn kept(&self) -> usize {
        self.accepted_rows.len()
    }

    /// Drafted tokens accepted.
    #[must_use]
    pub fn accepted_drafts(&self) -> usize {
        self.accepted_rows.len().saturating_sub(1)
    }

    /// The target's own token ending the round.
    #[must_use]
    pub fn bonus(&self) -> Option<u32> {
        self.emitted_tokens.last().copied()
    }
}

/// Verify `tree` against the target's greedy choices, `best_id[i]` the
/// token the target picks after node `i`: from the anchor, follow the child
/// carrying the target's choice while there is one, then emit the target's
/// choice after the last node reached.
///
/// # Errors
///
/// [`TreeRefusal::Predictions`] when `best_id` is not one choice a node.
pub fn verify_tree(tree: &DraftTree, best_id: &[u32]) -> Result<TreeCommit, TreeRefusal> {
    if best_id.len() != tree.n {
        return Err(TreeRefusal::Predictions {
            nodes: tree.n,
            predictions: best_id.len(),
        });
    }
    let mut accepted_rows = vec![0];
    let mut emitted_tokens = Vec::with_capacity(tree.max_depth() + 1);
    let mut cur = 0;
    loop {
        let want = best_id[cur];
        emitted_tokens.push(want);
        match tree.child_with(cur, want) {
            Some(c) => {
                accepted_rows.push(c);
                cur = c;
            }
            None => break,
        }
    }
    let kv_moves = accepted_rows
        .iter()
        .enumerate()
        .map(|(dst, &src)| (src, dst))
        .collect();
    let src = tree.conv_sources(cur);
    let mut conv_tail = [0; STATE_TAPS];
    conv_tail.copy_from_slice(&src[CONV_TAPS - STATE_TAPS..]);
    Ok(TreeCommit {
        accepted_rows,
        emitted_tokens,
        kv_moves,
        conv_tail,
    })
}

/// The drafter's two most likely tokens at one depth of its main path (the
/// path of its top choices), with their probabilities.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftStep {
    /// The top choice (the main path's token at this depth).
    pub top1: u32,
    /// Its probability.
    pub p1: f32,
    /// The runner-up (a branch's first token).
    pub top2: u32,
    /// Its probability.
    pub p2: f32,
}

/// How [`plan_tree`] spends a tree's nodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitPolicy {
    /// Nodes in all, the anchor among them (1 to [`MAX_TREE_NODES`]).
    pub nodes: usize,
    /// A depth may branch when its runner-up is at least this fraction of
    /// its top choice (`p2 >= min_ratio * p1`; a logit margin `m` is the
    /// ratio `exp(-m)`, [`SplitPolicy::with_logit_margin`]).
    pub min_ratio: f32,
    /// The deepest depth a branch may start at (1 or 2).
    pub max_split_depth: usize,
}

impl SplitPolicy {
    /// A policy branching where the logits' margin `logit1 - logit2` is at
    /// most `margin`.
    #[must_use]
    pub fn with_logit_margin(nodes: usize, margin: f32, max_split_depth: usize) -> Self {
        Self {
            nodes,
            min_ratio: (-margin).exp(),
            max_split_depth,
        }
    }
}

/// Plan a round's tree: the main path of the drafter's top choices
/// (`main[d]` the choices at depth `d + 1`) and, where a depth at most
/// `policy.max_split_depth` is unsure enough, a second branch from its
/// runner-up continued by `branch` (each token with the drafter's
/// probability, drafted from the runner-up on; empty for the runner-up
/// alone). The branch starts at the unsure depth whose runner-up is the
/// likeliest path; the nodes then go to the likeliest paths of the two, the
/// main path first on ties, so each round's expected acceptance is the most
/// the two paths give. With no depth unsure enough the tree is the main
/// path alone, today's linear draft.
///
/// # Errors
///
/// [`TreeRefusal::Plan`] for nodes outside 1 to [`MAX_TREE_NODES`], a split
/// depth outside 1 to 2, a probability outside 0 to 1 or a split ratio that
/// is not a number at least 0 (`NaN` among them).
pub fn plan_tree(
    anchor: u32,
    main: &[DraftStep],
    branch: &[(u32, f32)],
    policy: SplitPolicy,
) -> Result<DraftTree, TreeRefusal> {
    if policy.nodes == 0 || policy.nodes > MAX_TREE_NODES {
        return Err(TreeRefusal::Plan("nodes outside 1 to 8"));
    }
    if !(1..=2).contains(&policy.max_split_depth) {
        return Err(TreeRefusal::Plan("a split depth outside 1 to 2"));
    }
    let unit = |p: f32| (0.0..=1.0).contains(&p);
    if !branch.iter().all(|&(_, p)| unit(p)) {
        return Err(TreeRefusal::Plan("a probability outside 0 to 1"));
    }
    let budget = policy.nodes - 1;
    let main_reach = main_reach(main);
    let Some(d) = split_depth(main, policy)? else {
        let drafts: Vec<u32> = main.iter().take(budget).map(|s| s.top1).collect();
        return DraftTree::linear(anchor, &drafts);
    };
    let head = if d == 0 { 1.0 } else { main_reach[d - 1] } * f64::from(main[d].p2);
    let mut alt_reach = vec![head];
    let mut alt_tokens = vec![main[d].top2];
    for &(t, p) in branch {
        alt_reach.push(alt_reach[alt_reach.len() - 1] * f64::from(p));
        alt_tokens.push(t);
    }
    // Merge the two paths by reach. The branch's parent (main depth `d`,
    // the anchor for `d == 0`) is at least as likely as its first node, so
    // with ties to the main path it is always taken first.
    let mut tokens = vec![anchor];
    let mut parents = vec![None];
    let mut main_rows: Vec<usize> = Vec::with_capacity(budget);
    let mut alt_last = None;
    let (mut mi, mut ai) = (0, 0);
    while tokens.len() <= budget {
        let take_main = match (main_reach.get(mi), alt_reach.get(ai)) {
            (Some(m), Some(a)) => m >= a,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        let row = tokens.len();
        if take_main {
            tokens.push(main[mi].top1);
            parents.push(Some(main_rows.last().copied().unwrap_or(0)));
            main_rows.push(row);
            mi += 1;
        } else {
            let parent = match (alt_last, d) {
                (Some(last), _) => last,
                (None, 0) => 0,
                (None, _) => *main_rows
                    .get(d - 1)
                    .ok_or(TreeRefusal::Plan("a branch before its parent"))?,
            };
            tokens.push(alt_tokens[ai]);
            parents.push(Some(parent));
            alt_last = Some(row);
            ai += 1;
        }
    }
    DraftTree::from_parents(&tokens, &parents)
}

/// Each depth's chance that the main path is chosen through it (the
/// products of its top choices' probabilities).
fn main_reach(main: &[DraftStep]) -> Vec<f64> {
    let mut reach = Vec::with_capacity(main.len());
    let mut r = 1.0f64;
    for s in main {
        r *= f64::from(s.p1);
        reach.push(r);
    }
    reach
}

/// The depth (0 for the anchor's child) [`plan_tree`] branches at for
/// `policy`: of the unsure depths up to `policy.max_split_depth` (a
/// runner-up other than the top choice, at least `policy.min_ratio` of
/// it), the one whose runner-up is the likeliest path; `None` when no depth
/// is unsure enough (the tree is the main path alone).
///
/// # Errors
///
/// [`TreeRefusal::Plan`] for a probability outside 0 to 1 or a ratio that
/// is not a number at least 0 (`NaN` among them), and the policy's other
/// ranges as [`plan_tree`]'s.
pub fn split_depth(main: &[DraftStep], policy: SplitPolicy) -> Result<Option<usize>, TreeRefusal> {
    if policy.nodes == 0 || policy.nodes > MAX_TREE_NODES {
        return Err(TreeRefusal::Plan("nodes outside 1 to 8"));
    }
    if !(1..=2).contains(&policy.max_split_depth) {
        return Err(TreeRefusal::Plan("a split depth outside 1 to 2"));
    }
    if !(policy.min_ratio.is_finite() && policy.min_ratio >= 0.0) {
        return Err(TreeRefusal::Plan(
            "a split ratio that is not a number at least 0",
        ));
    }
    let unit = |p: f32| (0.0..=1.0).contains(&p);
    if !main.iter().all(|s| unit(s.p1) && unit(s.p2)) {
        return Err(TreeRefusal::Plan("a probability outside 0 to 1"));
    }
    let reach_main = main_reach(main);
    let mut split: Option<(usize, f64)> = None;
    for (d, s) in main.iter().enumerate().take(policy.max_split_depth) {
        let unsure = s.top2 != s.top1 && s.p2 > 0.0 && s.p2 >= policy.min_ratio * s.p1;
        let before = if d == 0 { 1.0 } else { reach_main[d - 1] };
        let reach = before * f64::from(s.p2);
        if unsure && split.is_none_or(|(_, best)| reach > best) {
            split = Some((d, reach));
        }
    }
    Ok(split.map(|(d, _)| d))
}

fn small_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

fn small_i32(v: usize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

#[cfg(test)]
#[path = "tests_tree.rs"]
mod tests;
