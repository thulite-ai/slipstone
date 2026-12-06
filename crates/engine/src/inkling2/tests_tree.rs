//! Tree speculation's CPU core without a device: refusals of every
//! malformed tree, the exact layout of fixed trees (the linear chain, two
//! branches), the planner's splits, and thousands of random trees against
//! random greedy targets, each checked against references built another
//! way (the tokens against step-by-step greedy decoding, the masks against
//! parent walks, the convolution sources and kept state against a
//! sequential four-tap history, the KV moves against an in-place copy).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::float_cmp,
    clippy::many_single_char_names,
    reason = "test fixtures"
)]

use super::*;

/// `SplitMix64`, so every run draws the same trees.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn tree(tokens: &[u32], parents: &[Option<usize>]) -> DraftTree {
    DraftTree::from_parents(tokens, parents).unwrap()
}

/// `[anchor, a1, b1, a2, a3, b2, a4, b3]`: a main path of four drafts and
/// a branch of three from the anchor.
fn two_branch() -> DraftTree {
    tree(
        &[100, 11, 21, 12, 13, 22, 14, 23],
        &[
            None,
            Some(0),
            Some(0),
            Some(1),
            Some(3),
            Some(2),
            Some(4),
            Some(5),
        ],
    )
}

#[test]
fn malformed_trees_are_refused() {
    let r = DraftTree::from_parents;
    assert_eq!(r(&[], &[]), Err(TreeRefusal::Empty));
    assert_eq!(
        r(&[1, 2], &[None]),
        Err(TreeRefusal::Lengths {
            tokens: 2,
            parents: 1
        })
    );
    let nine: Vec<u32> = (0..9).collect();
    let chain: Vec<Option<usize>> = (0..9).map(|i: usize| i.checked_sub(1)).collect();
    assert_eq!(r(&nine, &chain), Err(TreeRefusal::TooMany { nodes: 9 }));
    assert_eq!(
        DraftTree::linear(0, &[1, 2, 3, 4, 5, 6, 7, 8]),
        Err(TreeRefusal::TooMany { nodes: 9 })
    );
    assert_eq!(
        r(&[1, 2], &[Some(1), Some(0)]),
        Err(TreeRefusal::RootParent { parent: 1 })
    );
    assert_eq!(
        r(&[1, 2, 3], &[None, Some(0), None]),
        Err(TreeRefusal::Orphan { node: 2 })
    );
    // A self-parent, a forward parent (a cycle through 1 and 2), and a
    // parent past the tree.
    assert_eq!(
        r(&[1, 2], &[None, Some(1)]),
        Err(TreeRefusal::BadParent { node: 1, parent: 1 })
    );
    assert_eq!(
        r(&[1, 2, 3], &[None, Some(2), Some(1)]),
        Err(TreeRefusal::BadParent { node: 1, parent: 2 })
    );
    assert_eq!(
        r(&[1, 2, 3], &[None, Some(0), Some(7)]),
        Err(TreeRefusal::BadParent { node: 2, parent: 7 })
    );
    assert_eq!(
        r(&[1, 5, 6, 5], &[None, Some(0), Some(1), Some(0)]),
        Err(TreeRefusal::DuplicateSibling {
            node: 3,
            sibling: 1,
            token: 5
        })
    );
    // The same token under different parents, or equal to its parent's, is
    // a tree.
    assert!(r(&[5, 5, 6, 5], &[None, Some(0), Some(0), Some(2)]).is_ok());
    let refusal: Refusal = TreeRefusal::Empty.into();
    assert!(matches!(refusal, Refusal::Shape { kernel: "tree", .. }));
}

#[test]
fn a_linear_tree_is_todays_chain() {
    let t = DraftTree::linear(9, &[1, 2, 3, 4, 5, 6, 7]).unwrap();
    assert_eq!(t.len(), MAX_TREE_NODES);
    assert!(!t.is_empty());
    assert_eq!(t.max_depth(), 7);
    let l = t.layout();
    for i in 0..8 {
        assert_eq!(l.anc_mask[i], (1u32 << (i + 1)) - 1, "row {i}");
        assert_eq!(l.pos_off[i], i as u32);
        let want: [i32; 4] = core::array::from_fn(|k| i as i32 - 3 + k as i32);
        assert_eq!(l.conv_src[i], want, "row {i}");
    }
    // A linear chain's sources are today's: rows i-3..=i, the state's
    // three before the batch.
    assert_eq!(l.conv_src[0], [-3, -2, -1, 0]);
    assert_eq!(l.conv_src[2], [-1, 0, 1, 2]);
    // Every draft matched: seven drafts and the target's eighth token.
    let all = verify_tree(&t, &[1, 2, 3, 4, 5, 6, 7, 42]).unwrap();
    assert_eq!(all.accepted_rows, (0..8).collect::<Vec<_>>());
    assert_eq!(all.emitted_tokens, vec![1, 2, 3, 4, 5, 6, 7, 42]);
    assert!(all.kv_moves.iter().all(|&(s, d)| s == d));
    assert_eq!(all.conv_tail, [5, 6, 7]);
    // The first draft missed: the anchor kept, the target's token emitted.
    let none = verify_tree(&t, &[8, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    assert_eq!(none.accepted_rows, vec![0]);
    assert_eq!(none.emitted_tokens, vec![8]);
    assert_eq!(none.bonus(), Some(8));
    assert_eq!(none.accepted_drafts(), 0);
    assert_eq!(none.conv_tail, [-2, -1, 0]);
    let one = DraftTree::linear(9, &[]).unwrap();
    assert_eq!(verify_tree(&one, &[3]).unwrap().emitted_tokens, vec![3]);
}

#[test]
fn two_branches_lay_out_along_their_own_chains() {
    let t = two_branch();
    let l = t.layout();
    assert_eq!(l.n, 8);
    assert_eq!(
        l.anc_mask,
        [
            0b0000_0001,
            0b0000_0011,
            0b0000_0101,
            0b0000_1011,
            0b0001_1011,
            0b0010_0101,
            0b0101_1011,
            0b1010_0101,
        ]
    );
    assert_eq!(l.pos_off, [0, 1, 1, 2, 3, 2, 4, 3]);
    // b1 (row 2) reads the anchor, not a1 (row 1).
    assert_eq!(l.conv_src[2], [-2, -1, 0, 2]);
    assert_eq!(l.conv_src[5], [-1, 0, 2, 5]);
    assert_eq!(l.conv_src[7], [0, 2, 5, 7]);
    assert_eq!(l.conv_src[6], [1, 3, 4, 6]);
    let w = l.words();
    assert_eq!(w.len(), LAYOUT_WORDS);
    assert_eq!(w[..8], l.anc_mask);
    assert_eq!(w[8..16], l.pos_off);
    assert_eq!(w[16 + 2 * 4..16 + 3 * 4], [u32::MAX - 1, u32::MAX, 0, 2]);
    assert_eq!(t.children(0).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(t.child_with(0, 21), Some(2));
    assert_eq!(t.child_with(1, 21), None);
    assert_eq!(t.parent(0), None);
    assert_eq!(t.parent(5), Some(2));
    assert_eq!(t.parent(8), None);
    assert_eq!(t.token(8), None);
    assert_eq!(t.depth(7), Some(3));

    // The branch wins: anchor, b1, b2, then the target's own token.
    let c = verify_tree(&t, &[21, 0, 22, 0, 0, 99, 0, 0]).unwrap();
    assert_eq!(c.accepted_rows, vec![0, 2, 5]);
    assert_eq!(c.emitted_tokens, vec![21, 22, 99]);
    assert_eq!(c.kv_moves, vec![(0, 0), (2, 1), (5, 2)]);
    assert_eq!(c.conv_tail, [0, 2, 5]);
    assert_eq!(c.kept(), 3);
    // A token that a non-child carries is not accepted: after a1 the
    // target picks 22 (b2's token, under b1), so a1's round ends there.
    let c = verify_tree(&t, &[11, 22, 0, 0, 0, 0, 0, 0]).unwrap();
    assert_eq!(c.accepted_rows, vec![0, 1]);
    assert_eq!(c.emitted_tokens, vec![11, 22]);
    assert_eq!(c.conv_tail, [-1, 0, 1]);
    // Wrong lengths are refused.
    assert_eq!(
        verify_tree(&t, &[0; 7]),
        Err(TreeRefusal::Predictions {
            nodes: 8,
            predictions: 7
        })
    );
}

fn step(top1: u32, p1: f32, top2: u32, p2: f32) -> DraftStep {
    DraftStep { top1, p1, top2, p2 }
}

fn policy(nodes: usize) -> SplitPolicy {
    SplitPolicy {
        nodes,
        min_ratio: 0.4,
        max_split_depth: 2,
    }
}

#[test]
fn the_planner_splits_where_the_drafter_is_unsure() {
    let unsure: Vec<DraftStep> = (0..7).map(|d| step(10 + d, 0.5, 20 + d, 0.25)).collect();
    let cont = [(31, 0.5), (32, 0.5), (33, 0.5)];
    let t = plan_tree(100, &unsure, &cont, policy(8)).unwrap();
    // Four main drafts and three on the branch from the anchor.
    assert_eq!(t.tokens(), &[100, 10, 11, 20, 12, 31, 13, 32]);
    let parents: Vec<_> = (0..8).map(|i| t.parent(i)).collect();
    assert_eq!(
        parents,
        vec![
            None,
            Some(0),
            Some(1),
            Some(0),
            Some(2),
            Some(3),
            Some(4),
            Some(5)
        ]
    );
    // Sure drafts stay a chain.
    let sure: Vec<DraftStep> = (0..7).map(|d| step(10 + d, 0.9, 20 + d, 0.05)).collect();
    let t = plan_tree(100, &sure, &cont, policy(8)).unwrap();
    assert_eq!(
        t,
        DraftTree::linear(100, &[10, 11, 12, 13, 14, 15, 16]).unwrap()
    );
    // Unsure at depth 2 only: the branch hangs off a1.
    let mut late = sure.clone();
    late[1] = step(11, 0.5, 21, 0.45);
    let t = plan_tree(100, &late, &[], policy(8)).unwrap();
    let b = (0..8).find(|&i| t.token(i) == Some(21)).unwrap();
    assert_eq!(t.parent(b), Some(1));
    assert_eq!(t.depth(b), Some(2));
    // Past the deepest split depth no branch starts.
    let t = plan_tree(
        100,
        &late,
        &[],
        SplitPolicy {
            max_split_depth: 1,
            ..policy(8)
        },
    )
    .unwrap();
    assert_eq!(t.max_depth(), 7);
    // A runner-up equal to the top choice never branches (a duplicate).
    let same = [step(10, 0.5, 10, 0.5)];
    assert_eq!(plan_tree(1, &same, &[], policy(8)).unwrap().len(), 2);
    // Budgets: one node is the anchor alone; short drafts end early.
    assert_eq!(plan_tree(1, &unsure, &cont, policy(1)).unwrap().len(), 1);
    assert_eq!(plan_tree(1, &unsure[..1], &[], policy(8)).unwrap().len(), 3);
    for bad in [
        policy(0),
        policy(9),
        SplitPolicy {
            max_split_depth: 3,
            ..policy(8)
        },
    ] {
        assert!(matches!(
            plan_tree(1, &unsure, &[], bad),
            Err(TreeRefusal::Plan(_))
        ));
    }
    for p in [f32::NAN, -0.1, 1.5] {
        assert!(plan_tree(1, &[step(1, p, 2, 0.1)], &[], policy(8)).is_err());
        assert!(plan_tree(1, &unsure, &[(1, p)], policy(8)).is_err());
    }
    let m = SplitPolicy::with_logit_margin(8, 2.0_f32.ln(), 2);
    assert!((m.min_ratio - 0.5).abs() < 1e-6);
    // A ratio that is not a number at least 0 is refused, by the split
    // and the planner alike (a NaN would compare false and never branch).
    for r in [f32::NAN, -0.1, f32::INFINITY, f32::NEG_INFINITY] {
        let bad = SplitPolicy {
            min_ratio: r,
            ..policy(8)
        };
        assert!(matches!(
            split_depth(&unsure, bad),
            Err(TreeRefusal::Plan(_))
        ));
        assert!(matches!(
            plan_tree(1, &unsure, &cont, bad),
            Err(TreeRefusal::Plan(_))
        ));
    }
}

/// The split depth: the depth whose runner-up reaches furthest (the main
/// path's chance of reaching it times the runner-up's), within the deepest
/// split depth, none for sure drafts or runner-ups equal to the top choice;
/// a ratio of 0 branches wherever a runner-up differs.
#[test]
fn the_split_is_the_runner_up_that_reaches_furthest() {
    let p = policy(8);
    let unsure: Vec<DraftStep> = (0..4).map(|d| step(10 + d, 0.5, 20 + d, 0.25)).collect();
    // Depth 1's runner-up reaches 0.25, depth 2's 0.5 * 0.25.
    assert_eq!(split_depth(&unsure, p), Ok(Some(0)));
    let mut deep = unsure.clone();
    deep[0] = step(10, 0.9, 20, 0.05);
    deep[1] = step(11, 0.5, 21, 0.45);
    assert_eq!(split_depth(&deep, p), Ok(Some(1)));
    let one = SplitPolicy {
        max_split_depth: 1,
        ..p
    };
    assert_eq!(split_depth(&deep, one), Ok(None));
    let sure: Vec<DraftStep> = (0..4).map(|d| step(10 + d, 0.9, 20 + d, 0.05)).collect();
    assert_eq!(split_depth(&sure, p), Ok(None));
    let zero = SplitPolicy {
        min_ratio: 0.0,
        ..p
    };
    assert_eq!(split_depth(&sure, zero), Ok(Some(0)));
    assert_eq!(split_depth(&[step(10, 0.5, 10, 0.5)], zero), Ok(None));
    assert_eq!(split_depth(&[step(10, 0.5, 20, 0.0)], zero), Ok(None));
    assert_eq!(split_depth(&[], p), Ok(None));
    assert!(split_depth(&[step(10, 1.5, 20, 0.1)], p).is_err());
}

/// The coding prompts' confidence curve (`p1 = 0.50`, `p2 = 0.25` at each
/// depth, the branch continued at `0.50`): the planned tree beats the
/// linear chain of the same eight rows, by the exact expectation and by a
/// simulated target drawing its tokens with those probabilities.
#[test]
fn a_two_branch_tree_accepts_more_than_a_chain() {
    let steps: Vec<DraftStep> = (0..7).map(|d| step(10 + d, 0.5, 20 + d, 0.25)).collect();
    let cont: Vec<(u32, f32)> = (0..6).map(|d| (30 + d, 0.5)).collect();
    let planned = plan_tree(100, &steps, &cont, policy(8)).unwrap();
    let chain = DraftTree::linear(100, &[10, 11, 12, 13, 14, 15, 16]).unwrap();
    // A node's chance once its parent is reached: 0.5 on the main path,
    // 0.25 for the branch's first node, 0.5 after it.
    let probs = |t: &DraftTree| -> Vec<f64> {
        (0..t.len())
            .map(|i| match t.token(i).unwrap() {
                20..=29 => 0.25,
                _ => 0.5,
            })
            .collect()
    };
    let tree_e = planned.expected_accepted(&probs(&planned)).unwrap();
    let chain_e = chain.expected_accepted(&probs(&chain)).unwrap();
    assert!((tree_e - 1.375).abs() < 1e-12, "{tree_e}");
    assert!((chain_e - 0.992_187_5).abs() < 1e-12, "{chain_e}");
    // Tokens a round: 2.375 against 1.99.
    assert!(1.0 + tree_e > 1.0 + chain_e + 0.35);

    // The simulated target: after the main path's depth-d node it picks the
    // main token with 0.5, the runner-up with 0.25, else something drafted
    // nowhere; on the branch it continues with 0.5.
    let mut rng = Rng(7);
    let rounds = 20_000;
    let (mut tree_acc, mut chain_acc) = (0usize, 0usize);
    for _ in 0..rounds {
        // One draw for each depth of each path, shared by the two trees.
        let main: Vec<u64> = (0..8).map(|_| rng.next() % 4).collect();
        let alt: Vec<u64> = (0..8).map(|_| rng.next() % 2).collect();
        let pick = |t: &DraftTree| -> Vec<u32> {
            (0..t.len())
                .map(|i| {
                    let tok = t.token(i).unwrap();
                    let d = t.depth(i).unwrap();
                    let on_branch = (20..40).contains(&tok);
                    if on_branch {
                        if alt[d] == 0 { 30 + d as u32 - 1 } else { 999 }
                    } else {
                        match main[d] {
                            0 | 1 => 10 + d as u32,
                            2 => 20 + d as u32,
                            _ => 999,
                        }
                    }
                })
                .collect()
        };
        tree_acc += verify_tree(&planned, &pick(&planned))
            .unwrap()
            .accepted_drafts();
        chain_acc += verify_tree(&chain, &pick(&chain))
            .unwrap()
            .accepted_drafts();
    }
    let tree_mean = tree_acc as f64 / f64::from(rounds);
    let chain_mean = chain_acc as f64 / f64::from(rounds);
    eprintln!(
        "expected drafts a round: tree {tree_e}, chain {chain_e}; simulated: tree {tree_mean}, chain {chain_mean}"
    );
    assert!((tree_mean - tree_e).abs() < 0.05, "{tree_mean}");
    assert!((chain_mean - chain_e).abs() < 0.05, "{chain_mean}");
    assert!(tree_mean > chain_mean + 0.3, "{tree_mean} {chain_mean}");
}

/// A random tree of 1 to 8 nodes, tokens from a small alphabet so targets
/// match often: each node's parent is drawn among the nodes before it with
/// a token left for another child (node `i - 1` has none yet), and a
/// duplicate sibling's token is redrawn.
fn random_tree(rng: &mut Rng) -> (Vec<u32>, Vec<Option<usize>>) {
    let n = 1 + rng.below(MAX_TREE_NODES);
    let mut tokens = vec![rng.below(4) as u32];
    let mut parents = vec![None];
    for i in 1..n {
        let p = loop {
            let p = rng.below(i);
            if (1..i).filter(|&s| parents[s] == Some(p)).count() < 4 {
                break p;
            }
        };
        let token = loop {
            let t = rng.below(4) as u32;
            if !(1..i).any(|s| parents[s] == Some(p) && tokens[s] == t) {
                break t;
            }
        };
        tokens.push(token);
        parents.push(Some(p));
    }
    (tokens, parents)
}

/// Node `i`'s path from the anchor (the anchor first), by parent walks.
fn path(parents: &[Option<usize>], i: usize) -> Vec<usize> {
    let mut chain = vec![i];
    let mut a = i;
    while let Some(p) = parents[a] {
        chain.push(p);
        a = p;
    }
    chain.reverse();
    chain
}

/// A greedy target over a small vocabulary: the next token is a hash of
/// the seed and the whole context.
fn target(seed: u64, context: &[u32]) -> u32 {
    let mut h = seed ^ 0xcbf2_9ce4_8422_2325;
    for &t in context {
        h = (h ^ u64::from(t)).wrapping_mul(0x0100_0000_01b3);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h >> 40) % 5) as u32
}

#[test]
fn random_trees_verify_as_greedy_decoding() {
    let mut rng = Rng(0x7EE5);
    let mut checked = 0;
    let mut accepted_any = 0;
    let mut branch_wins = 0;
    for round in 0..4000u64 {
        let (tokens, parents) = random_tree(&mut rng);
        let t = DraftTree::from_parents(&tokens, &parents).unwrap();
        let n = tokens.len();
        let l = t.layout();
        let paths: Vec<Vec<usize>> = (0..n).map(|i| path(&parents, i)).collect();

        // Masks: exactly the walked ancestors, the node itself among them,
        // nothing after it, closed under ancestry; offsets are depths.
        for i in 0..n {
            let want: u32 = paths[i].iter().map(|&a| 1u32 << a).sum();
            assert_eq!(l.anc_mask[i], want, "round {round} row {i}");
            assert_ne!(l.anc_mask[i] & (1 << i), 0);
            assert_eq!(l.anc_mask[i] >> (i + 1), 0);
            for j in 0..n {
                if l.anc_mask[i] & (1 << j) != 0 {
                    assert_eq!(l.anc_mask[j] & !l.anc_mask[i], 0, "transitive");
                }
            }
            assert_eq!(l.pos_off[i] as usize, paths[i].len() - 1);
            assert_eq!(t.depth(i), Some(paths[i].len() - 1));
        }
        for i in n..MAX_TREE_NODES {
            assert_eq!((l.anc_mask[i], l.pos_off[i], l.conv_src[i]), (0, 0, [0; 4]));
        }

        // Convolution sources against a sequential history: the state's
        // three inputs (-3, -2, -1), then the node's path rows; a row's
        // output reads the last four.
        for i in 0..n {
            let mut history: Vec<i32> = vec![-3, -2, -1];
            history.extend(paths[i].iter().map(|&r| r as i32));
            assert_eq!(
                l.conv_src[i][..],
                history[history.len() - 4..],
                "round {round} row {i}"
            );
        }

        // A target conditioned on a random prefix and the path's tokens.
        let seed = rng.next();
        let prefix: Vec<u32> = (0..rng.below(4)).map(|_| rng.below(5) as u32).collect();
        let context = |i: usize| -> Vec<u32> {
            let mut c = prefix.clone();
            c.extend(paths[i].iter().map(|&r| tokens[r]));
            c
        };
        let best: Vec<u32> = (0..n).map(|i| target(seed, &context(i))).collect();
        let commit = verify_tree(&t, &best).unwrap();

        // Greedy decoding step by step from the anchor: emit the target's
        // token; carry on while the context so far is some node's path.
        let mut ctx = context(0);
        let mut greedy = Vec::new();
        let mut reached = 0;
        loop {
            let next = target(seed, &ctx);
            greedy.push(next);
            ctx.push(next);
            let deeper = (0..n).find(|&j| context(j) == ctx);
            match deeper {
                Some(j) => reached = j,
                None => break,
            }
        }
        assert_eq!(commit.emitted_tokens, greedy, "round {round}");
        assert_eq!(commit.accepted_rows, paths[reached], "round {round}");
        assert_eq!(commit.kept(), commit.emitted_tokens.len());
        assert!(commit.accepted_rows.windows(2).all(|w| w[0] < w[1]));

        // The KV moves: in destination order, never from below their
        // destination, and done in place they leave the path's rows packed.
        let mut slots: Vec<usize> = (0..n).collect();
        for (k, &(src, dst)) in commit.kv_moves.iter().enumerate() {
            assert_eq!(dst, k);
            assert!(src >= dst, "round {round}");
            slots[dst] = slots[src];
        }
        assert_eq!(slots[..commit.kept()], commit.accepted_rows[..]);

        // The kept state: the last three of the winning path's history.
        let mut history: Vec<i32> = vec![-3, -2, -1];
        history.extend(commit.accepted_rows.iter().map(|&r| r as i32));
        assert_eq!(commit.conv_tail[..], history[history.len() - 3..]);
        assert_eq!(commit.conv_tail[..], l.conv_src[reached][1..]);

        checked += 1;
        accepted_any += usize::from(commit.kept() > 1);
        branch_wins += usize::from(commit.accepted_rows.windows(2).any(|w| w[1] != w[0] + 1));
    }
    assert!(checked >= 1000);
    // The draws exercise acceptance and wins off the first chain.
    eprintln!("checked {checked}, accepted {accepted_any}, off-chain wins {branch_wins}");
    assert!(accepted_any > 1000, "{accepted_any}");
    assert!(branch_wins > 500, "{branch_wins}");
}

#[test]
fn every_planned_tree_is_valid_and_verifies() {
    let mut rng = Rng(42);
    for _ in 0..2000 {
        let depth = rng.below(8);
        let main: Vec<DraftStep> = (0..depth)
            .map(|_| {
                let p1 = 0.3 + 0.7 * (rng.below(1000) as f32 / 1000.0);
                let p2 = (1.0 - p1) * (rng.below(1000) as f32 / 1000.0);
                step(rng.below(6) as u32, p1, rng.below(6) as u32, p2)
            })
            .collect();
        let branch: Vec<(u32, f32)> = (0..rng.below(7))
            .map(|_| (rng.below(6) as u32, rng.below(1001) as f32 / 1000.0))
            .collect();
        let nodes = 1 + rng.below(MAX_TREE_NODES);
        let p = SplitPolicy {
            nodes,
            min_ratio: rng.below(100) as f32 / 100.0,
            max_split_depth: 1 + rng.below(2),
        };
        let t = plan_tree(9, &main, &branch, p).unwrap();
        assert!(t.len() <= nodes);
        // The main path's drafts are spent first; a branch only adds.
        assert!(t.len() >= nodes.min(1 + main.len()));
        // A tree has at most two leaves (the main path and one branch).
        let leaves = (0..t.len())
            .filter(|&i| t.children(i).next().is_none())
            .count();
        assert!(leaves <= 2);
        let best: Vec<u32> = (0..t.len()).map(|_| rng.below(6) as u32).collect();
        let c = verify_tree(&t, &best).unwrap();
        assert_eq!(c.kept(), c.emitted_tokens.len());
    }
}
