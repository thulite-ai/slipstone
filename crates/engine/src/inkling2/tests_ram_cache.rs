//! The host-memory checkpoint pool without a device: the longest valid
//! prefix (never the whole prompt), two branches of one conversation
//! sharing a prefix in turn, the refusal of a checkpoint whose global rows
//! were overwritten, the live rows forgotten, both caps under least
//! recently used eviction with each evicted slot's buffers reused, shape
//! and fingerprint refusals, and a random walk against a plain model.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    reason = "test fixtures"
)]

use super::*;

/// Two engine buffers (3 and 5 words) and one drafter buffer (2 words).
fn layout() -> RamLayout {
    RamLayout::new(vec![3, 5], Some(vec![2])).unwrap()
}

fn pool(max_slots: usize, max_bytes: usize) -> RamPrefixPool {
    RamPrefixPool::new(
        RamLimits {
            max_slots,
            max_bytes,
        },
        layout(),
    )
    .unwrap()
}

/// A deterministic state for `tokens` and `seed`, buffer by buffer.
fn state(tokens: &[u32], seed: u32, lens: &[usize]) -> Vec<Vec<u32>> {
    let mut x = tokens
        .iter()
        .fold(seed.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995, |h, &t| {
            (h ^ t).wrapping_mul(0x0100_0193)
        });
    lens.iter()
        .map(|&n| {
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 17;
                    x ^= x << 5;
                    x
                })
                .collect()
        })
        .collect()
}

fn refs(bufs: &[Vec<u32>]) -> Vec<&[u32]> {
    bufs.iter().map(Vec::as_slice).collect()
}

/// Store a checkpoint at the live rows' end, with the drafter's words when
/// `drafter`.
fn save(p: &mut RamPrefixPool, seed: u32, drafter: bool) -> usize {
    let live = p.live().to_vec();
    let e = state(&live, seed, &[3, 5]);
    let d = state(&live, seed ^ 0xffff, &[2]);
    let (er, dr) = (refs(&e), refs(&d));
    p.store_from_buffers(live.len(), &er, drafter.then_some(dr.as_slice()))
        .unwrap()
}

/// The bytes of one slot of `tokens` tokens.
fn bytes(tokens: usize, drafter: bool) -> usize {
    4 * (tokens + 8 + if drafter { 2 } else { 0 })
}

fn upload_pos(p: &mut RamPrefixPool, slot: usize) -> usize {
    p.take_for_upload(slot).unwrap().pos
}

#[test]
fn pools_and_layouts_of_nothing_are_refused() {
    let none = RamPrefixPool::new(
        RamLimits {
            max_slots: 0,
            max_bytes: 1 << 20,
        },
        layout(),
    );
    assert_eq!(none.unwrap_err(), RamPoolError::NoSlots);
    assert!(matches!(
        RamLayout::new(Vec::new(), None),
        Err(RamPoolError::Shape(_))
    ));
    assert!(matches!(
        RamLayout::new(vec![3, 0], None),
        Err(RamPoolError::Shape(_))
    ));
    assert!(matches!(
        RamLayout::new(vec![3], Some(Vec::new())),
        Err(RamPoolError::Shape(_))
    ));
    assert_eq!(
        RamLayout::new(vec![usize::MAX, 1], None).unwrap_err(),
        RamPoolError::Overflow
    );
    // Words that fit `usize` but whose bytes do not.
    assert_eq!(
        RamLayout::new(vec![usize::MAX >> 2], None).unwrap_err(),
        RamPoolError::Overflow
    );
    // A byte cap below one one-token checkpoint holds nothing.
    let small = RamPrefixPool::new(
        RamLimits {
            max_slots: 4,
            max_bytes: bytes(1, true) - 1,
        },
        layout(),
    );
    assert_eq!(
        small.unwrap_err(),
        RamPoolError::TooLarge {
            needs: bytes(1, true),
            max: bytes(1, true) - 1
        }
    );
    let d = RamLimits::default();
    assert_eq!(
        (d.max_slots, d.max_bytes),
        (DEFAULT_MAX_SLOTS, DEFAULT_MAX_BYTES)
    );
    const { assert!(DEFAULT_MAX_BYTES >= DEFAULT_MAX_SLOTS * 118 * (1 << 20)) };
}

#[test]
fn the_longest_valid_prefix_is_below_the_prompts_end() {
    let mut p = pool(8, 1 << 20);
    let toks: Vec<u32> = (1..=10).collect();
    p.record_prefill(&toks[..3]);
    let s3 = save(&mut p, 1, true);
    p.record_stepped(&toks[3..6]);
    let s6 = save(&mut p, 2, true);
    p.record_stepped(&toks[6..10]);
    let s10 = save(&mut p, 3, true);
    assert_eq!(p.len(), 3);
    assert_eq!(
        p.used_bytes(),
        bytes(3, true) + bytes(6, true) + bytes(10, true)
    );

    // The whole prompt held: its last token must still run, so 6, not 10.
    let plan = p.plan_restore(&toks);
    assert_eq!(
        plan,
        RamPlan {
            slot: Some(s6),
            from: 6
        }
    );
    assert_eq!(p.live(), &toks[..6]);
    assert_eq!(upload_pos(&mut p, s6), 6);

    p.record_prefill(&toks);
    let mut longer = toks.clone();
    longer.push(11);
    assert_eq!(
        p.plan_restore(&longer),
        RamPlan {
            slot: Some(s10),
            from: 10
        }
    );
    p.record_prefill(&toks);
    assert_eq!(p.plan_restore(&toks[..4]).slot, Some(s3));
    p.record_prefill(&toks);
    // A checkpoint at exactly the prompt's end is never taken.
    assert_eq!(
        p.plan_restore(&toks[..3]),
        RamPlan {
            slot: None,
            from: 0
        }
    );
    assert_eq!(p.live(), []);
    p.record_prefill(&toks);
    assert_eq!(p.plan_restore(&[]).slot, None);
    p.record_prefill(&toks);
    assert_eq!(p.plan_restore(&[1]).slot, None);
    // A prompt that differs from the first token on.
    p.record_prefill(&toks);
    assert_eq!(p.plan_restore(&[9, 9, 9, 9, 9, 9, 9]).slot, None);
}

#[test]
fn two_branches_share_their_prefix_in_turn() {
    let mut p = pool(8, 1 << 20);
    let shared: Vec<u32> = vec![100, 101, 102, 200, 201];
    let a = [300, 301];
    let b = [400, 401];
    let cat = |x: &[u32], y: &[u32]| -> Vec<u32> { x.iter().chain(y).copied().collect() };

    // Branch A: the shared prefix and A's turn, a checkpoint at each end.
    p.record_prefill(&shared);
    let at_shared = save(&mut p, 7, true);
    p.record_stepped(&a);
    let at_a = save(&mut p, 8, true);
    p.record_stepped(&[9]);

    // Branch B restores the shared prefix: rows 0..5 still hold it.
    let prompt_b = cat(&shared, &b);
    let plan = p.plan_restore(&prompt_b);
    assert_eq!(
        plan,
        RamPlan {
            slot: Some(at_shared),
            from: 5
        }
    );
    let up = p.take_for_upload(at_shared).unwrap();
    assert_eq!(up.pos, 5);
    assert_eq!(up.engine, state(&shared, 7, &[3, 5]).as_slice());
    assert_eq!(
        up.drafter.unwrap(),
        state(&shared, 7 ^ 0xffff, &[2]).as_slice()
    );
    p.record_prefill(&prompt_b);
    let at_b = save(&mut p, 9, false);
    assert!(p.take_for_upload(at_b).unwrap().drafter.is_none());

    // A's checkpoint no longer matches the rows (B overwrote 5 and 6).
    assert_eq!(
        p.take_for_upload(at_a).unwrap_err(),
        RamPoolError::Stale(at_a)
    );
    let prompt_a2 = cat(&cat(&shared, &a), &[10]);
    assert_eq!(p.plan_restore(&prompt_a2).slot, Some(at_shared));

    // Once A's tokens are back in the rows its checkpoint restores again.
    p.record_prefill(&prompt_a2);
    let prompt_a3 = cat(&cat(&shared, &a), &[11, 12]);
    assert_eq!(
        p.plan_restore(&prompt_a3),
        RamPlan {
            slot: Some(at_a),
            from: 7
        }
    );
    assert_eq!(upload_pos(&mut p, at_a), 7);
    assert_eq!(p.len(), 3);
}

#[test]
fn overwritten_global_rows_refuse_the_checkpoint() {
    let mut p = pool(8, 1 << 20);
    let toks: Vec<u32> = (1..=8).collect();
    p.record_prefill(&toks[..6]);
    let s6 = save(&mut p, 1, true);
    // Another prompt overwrote row 2: positions 0 and 1 alone still match.
    let mut other = toks.clone();
    other[2] = 99;
    p.record_prefill(&other);
    let plan = p.plan_restore(&toks);
    assert_eq!(
        plan,
        RamPlan {
            slot: None,
            from: 0
        }
    );
    p.record_prefill(&other);
    assert_eq!(p.take_for_upload(s6).unwrap_err(), RamPoolError::Stale(s6));
    // Rows that end before the checkpoint's position refuse it too.
    p.record_prefill(&toks[..5]);
    assert_eq!(p.plan_restore(&toks).slot, None);
    p.record_prefill(&toks[..5]);
    assert_eq!(p.take_for_upload(s6).unwrap_err(), RamPoolError::Stale(s6));
    // The slot is kept: the same rows again and it restores.
    p.record_prefill(&toks);
    assert_eq!(p.plan_restore(&toks).slot, Some(s6));
}

#[test]
fn forgotten_rows_restore_nothing_until_prefilled_again() {
    let mut p = pool(8, 1 << 20);
    let toks: Vec<u32> = (1..=6).collect();
    p.record_prefill(&toks[..4]);
    let s = save(&mut p, 3, true);
    p.invalidate_live();
    assert_eq!(p.live(), []);
    assert_eq!(
        p.plan_restore(&toks),
        RamPlan {
            slot: None,
            from: 0
        }
    );
    assert_eq!(p.take_for_upload(s).unwrap_err(), RamPoolError::Stale(s));
    // A save needs the rows known.
    assert_eq!(
        p.store_from_buffers(4, &refs(&state(&toks, 0, &[3, 5])), None)
            .unwrap_err(),
        RamPoolError::Position { pos: 4, live: 0 }
    );
    p.record_prefill(&toks);
    assert_eq!(p.plan_restore(&toks).slot, Some(s));
    p.clear();
    assert!(p.is_empty());
    assert_eq!(p.used_bytes(), 0);
    assert_eq!(p.take_for_upload(s).unwrap_err(), RamPoolError::NoSlot(s));
    assert_eq!(p.take_for_upload(99).unwrap_err(), RamPoolError::NoSlot(99));
}

/// Prefill `toks` into its own conversation and save there.
fn conversation(p: &mut RamPrefixPool, toks: &[u32], seed: u32, drafter: bool) -> usize {
    p.record_prefill(toks);
    save(p, seed, drafter)
}

#[test]
fn the_slot_cap_evicts_the_least_recently_used_and_reuses_its_buffers() {
    let mut p = pool(3, 1 << 20);
    let c = |k: u32| -> Vec<u32> { vec![k, k + 1, k + 2] };
    let s1 = conversation(&mut p, &c(10), 1, true);
    let s2 = conversation(&mut p, &c(20), 2, true);
    let s3 = conversation(&mut p, &c(30), 3, true);
    assert_eq!((s1, s2, s3), (0, 1, 2));
    // Conversation 1 used again: 2 is now the least recently used.
    p.record_prefill(&c(10));
    assert_eq!(p.plan_restore(&[10, 11, 12, 13]).slot, Some(s1));
    let ptrs: Vec<*const u32> = p.slots[s2]
        .as_ref()
        .unwrap()
        .engine_words
        .iter()
        .map(Vec::as_ptr)
        .collect();
    let caps: Vec<usize> = p.slots[s2]
        .as_ref()
        .unwrap()
        .engine_words
        .iter()
        .map(Vec::capacity)
        .collect();
    let d_ptr = p.slots[s2]
        .as_ref()
        .unwrap()
        .drafter_words
        .as_ref()
        .unwrap()[0]
        .as_ptr();
    let s4 = conversation(&mut p, &c(40), 4, true);
    assert_eq!(s4, s2, "the evicted slot's index");
    assert_eq!(p.len(), 3);
    assert_eq!(
        p.positions(),
        vec![Some(3), Some(3), Some(3)],
        "three slots"
    );
    let held = p.slots[s4].as_ref().unwrap();
    assert_eq!(held.tokens, c(40));
    let now: Vec<*const u32> = held.engine_words.iter().map(Vec::as_ptr).collect();
    let now_caps: Vec<usize> = held.engine_words.iter().map(Vec::capacity).collect();
    assert_eq!(
        now, ptrs,
        "the evicted buffers were reused, not reallocated"
    );
    assert_eq!(now_caps, caps);
    assert_eq!(held.drafter_words.as_ref().unwrap()[0].as_ptr(), d_ptr);
    assert_eq!(held.engine_words, state(&c(40), 4, &[3, 5]));
    // 1 survived (used most recently before 4), 3 is next.
    p.record_prefill(&c(10));
    assert_eq!(p.plan_restore(&[10, 11, 12, 13]).slot, Some(s1));
    let s5 = conversation(&mut p, &c(50), 5, true);
    assert_eq!(s5, s3);
    assert_eq!(p.used_bytes(), 3 * bytes(3, true));
}

#[test]
fn the_byte_cap_is_never_passed_with_slots_of_varying_sizes() {
    // Room for two four-token checkpoints with the drafter, exactly.
    let cap = 2 * bytes(4, true);
    let mut p = pool(16, cap);
    let a = conversation(&mut p, &[1, 2, 3, 4], 1, true);
    let b = conversation(&mut p, &[5, 6, 7, 8], 2, true);
    assert_eq!(p.used_bytes(), cap);
    assert_eq!((a, b), (0, 1));
    // A one-token checkpoint without the drafter still needs room: a goes.
    let c = conversation(&mut p, &[9], 3, false);
    assert_eq!(c, a);
    assert_eq!(p.used_bytes(), bytes(4, true) + bytes(1, false));
    assert!(p.used_bytes() <= cap);
    // A larger one evicts both of the others (b, then c).
    let toks: Vec<u32> = (20..20 + 4 + 4 + 8 + 2).collect();
    let big = conversation(&mut p, &toks, 4, true);
    assert_eq!(p.len(), 1);
    assert_eq!(p.used_bytes(), bytes(toks.len(), true));
    assert_eq!(p.used_bytes(), cap);
    assert_eq!(big, c, "the lowest free index");
    // Larger than the cap alone: refused, nothing evicted.
    let huge: Vec<u32> = (0..=toks.len() as u32).collect();
    p.record_prefill(&huge);
    let e = state(&huge, 0, &[3, 5]);
    let d = state(&huge, 0, &[2]);
    let err = p
        .store_from_buffers(huge.len(), &refs(&e), Some(&refs(&d)))
        .unwrap_err();
    assert_eq!(
        err,
        RamPoolError::TooLarge {
            needs: bytes(huge.len(), true),
            max: cap
        }
    );
    assert_eq!(p.len(), 1);
    assert_eq!(p.used_bytes(), cap);
}

#[test]
fn the_same_prefix_is_replaced_in_place() {
    let mut p = pool(4, 1 << 20);
    let s = conversation(&mut p, &[1, 2, 3], 1, false);
    let ptr = p.slots[s].as_ref().unwrap().engine_words[1].as_ptr();
    let again = save(&mut p, 2, true);
    assert_eq!(again, s);
    assert_eq!(p.len(), 1);
    assert_eq!(p.used_bytes(), bytes(3, true));
    let held = p.slots[s].as_ref().unwrap();
    assert_eq!(held.engine_words[1].as_ptr(), ptr);
    assert_eq!(held.engine_words, state(&[1, 2, 3], 2, &[3, 5]));
    let again = save(&mut p, 3, false);
    assert_eq!(again, s);
    assert_eq!(p.used_bytes(), bytes(3, false));
}

#[test]
fn buffers_of_another_shape_are_refused_before_any_eviction() {
    let mut p = pool(1, 1 << 20);
    let kept = conversation(&mut p, &[1, 2], 1, true);
    p.record_prefill(&[7, 8, 9]);
    let e = state(&[7], 0, &[3, 5]);
    let d = state(&[7], 0, &[2]);
    let short = state(&[7], 0, &[3, 4]);
    let three = state(&[7], 0, &[3, 5, 1]);
    let d_long = state(&[7], 0, &[3]);
    for (engine, drafter) in [
        (refs(&short), None),
        (refs(&three), None),
        (refs(&e[..1]), None),
        (refs(&e), Some(refs(&d_long))),
        (refs(&e), Some(Vec::new())),
    ] {
        let err = p
            .store_from_buffers(3, &engine, drafter.as_deref())
            .unwrap_err();
        assert!(matches!(err, RamPoolError::Shape(_)), "{err}");
        assert_eq!(p.positions(), vec![Some(2)], "nothing evicted");
    }
    // A drafter for a pool without one.
    let mut bare = RamPrefixPool::new(
        RamLimits::default(),
        RamLayout::new(vec![3, 5], None).unwrap(),
    )
    .unwrap();
    bare.record_prefill(&[1, 2]);
    assert!(matches!(
        bare.store_from_buffers(2, &refs(&e), Some(&refs(&d))),
        Err(RamPoolError::Shape(_))
    ));
    assert!(matches!(
        bare.store_with(2, true, |_, _| Ok::<(), String>(())),
        Err(RamPoolError::Shape(_))
    ));
    assert_eq!(bare.store_from_buffers(2, &refs(&e), None).unwrap(), 0);
    assert!(bare.take_for_upload(0).unwrap().drafter.is_none());
    // Position 0, and a position off the rows' end.
    p.record_prefill(&[]);
    assert_eq!(
        p.store_from_buffers(0, &refs(&e), None).unwrap_err(),
        RamPoolError::EmptyPrefix
    );
    p.record_prefill(&[7, 8, 9]);
    assert_eq!(
        p.store_from_buffers(2, &refs(&e), None).unwrap_err(),
        RamPoolError::Position { pos: 2, live: 3 }
    );
    assert_eq!(p.positions(), vec![Some(2)]);
    assert_eq!(kept, 0);
}

#[test]
fn a_fill_that_resizes_or_fails_stores_nothing() {
    let mut p = pool(2, 1 << 20);
    p.record_prefill(&[1, 2, 3]);
    let err = p
        .store_with(3, true, |e, _| {
            e[0].push(1);
            Ok::<(), String>(())
        })
        .unwrap_err();
    assert!(matches!(err, RamPoolError::Shape(_)), "{err}");
    let err = p
        .store_with(3, true, |_, d| {
            d.unwrap()[0].pop();
            Ok::<(), String>(())
        })
        .unwrap_err();
    assert!(matches!(err, RamPoolError::Shape(_)), "{err}");
    let err = p
        .store_with(3, false, |_, d| {
            assert!(d.is_none());
            Err("the download failed")
        })
        .unwrap_err();
    assert_eq!(err, RamPoolError::Fill("the download failed".into()));
    assert!(p.is_empty());
    assert_eq!(p.used_bytes(), 0);
    let s = p
        .store_with(3, true, |e, d| {
            e[1][4] = 5;
            d.unwrap()[0][1] = 6;
            Ok::<(), String>(())
        })
        .unwrap();
    let up = p.take_for_upload(s).unwrap();
    assert_eq!(up.engine, [vec![0, 0, 0], vec![0, 0, 0, 0, 5]].as_slice());
    assert_eq!(up.drafter.unwrap(), [vec![0, 6]].as_slice());
}

#[test]
fn corrupted_or_reshaped_words_are_refused_and_dropped() {
    let mut p = pool(4, 1 << 20);
    let toks = [1, 2, 3, 4];
    // Each corruption on its own slot.
    let corrupt: [fn(&mut Slot); 6] = [
        |s| s.engine_words[0][1] ^= 1 << 31,
        |s| s.engine_words[1][4] = s.engine_words[1][4].wrapping_add(1),
        |s| s.drafter_words.as_mut().unwrap()[0][0] ^= 1,
        |s| s.engine_words.swap(0, 1),
        |s| s.engine_words[1].push(0),
        |s| s.drafter_words.as_mut().unwrap().push(vec![0]),
    ];
    for (k, f) in corrupt.iter().enumerate() {
        p.record_prefill(&toks);
        let s = save(&mut p, k as u32, true);
        assert_eq!(upload_pos(&mut p, s), 4);
        f(p.slots[s].as_mut().unwrap());
        let err = p.take_for_upload(s).unwrap_err();
        if k < 3 {
            assert_eq!(err, RamPoolError::Corrupt(s), "{k}");
        } else {
            assert!(matches!(err, RamPoolError::Shape(_)), "{k}: {err}");
        }
        assert!(p.is_empty(), "{k}: dropped");
        assert_eq!(p.used_bytes(), 0);
        assert_eq!(p.take_for_upload(s).unwrap_err(), RamPoolError::NoSlot(s));
    }
    // A wrong-length buffer left in an evicted slot is not reused.
    let mut q = pool(1, 1 << 20);
    conversation(&mut q, &[1], 1, true);
    q.slots[0].as_mut().unwrap().engine_words[0].push(0);
    let s = conversation(&mut q, &[2], 2, true);
    assert_eq!(upload_pos(&mut q, s), 1);
}

#[test]
fn the_fingerprint_sees_every_word_and_shape() {
    let tokens = [5u32, 6, 7];
    let engine = state(&tokens, 1, &[3, 17]);
    let drafter = state(&tokens, 2, &[9]);
    let base = fingerprint(&tokens, &engine, Some(&drafter));
    assert_eq!(base, fingerprint(&tokens, &engine, Some(&drafter)));
    assert_ne!(base, fingerprint(&tokens, &engine, None));
    assert_ne!(base, fingerprint(&[5, 6], &engine, Some(&drafter)));
    for b in 0..engine.len() {
        for w in 0..engine[b].len() {
            for bit in [0, 13, 31] {
                let mut e = engine.clone();
                e[b][w] ^= 1 << bit;
                assert_ne!(
                    base,
                    fingerprint(&tokens, &e, Some(&drafter)),
                    "{b} {w} {bit}"
                );
            }
        }
    }
    // The same words split differently between buffers.
    let mut moved = engine.clone();
    let x = moved[1].remove(0);
    moved[0].push(x);
    assert_ne!(base, fingerprint(&tokens, &moved, Some(&drafter)));
    // Two words swapped across lanes.
    let mut swapped = engine.clone();
    swapped[1].swap(0, 2);
    if swapped != engine {
        assert_ne!(base, fingerprint(&tokens, &swapped, Some(&drafter)));
    }
}

/// A plain model of the pool: the checkpoints as a list, scanned whole.
#[derive(Default)]
struct Model {
    live: Vec<u32>,
    held: Vec<(usize, Vec<u32>, bool, u32, u64)>,
    clock: u64,
}

impl Model {
    fn bytes(&self) -> usize {
        self.held.iter().map(|h| bytes(h.1.len(), h.2)).sum()
    }
}

#[test]
fn a_random_walk_matches_a_plain_model() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rand = move |n: u64| -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let (mut restored, mut evicted) = (0usize, 0usize);
    for round in 0..40u32 {
        let max_slots = 1 + rand(6) as usize;
        let max_bytes = bytes(12, true) * (1 + rand(5) as usize);
        let mut p = pool(max_slots, max_bytes);
        let mut m = Model::default();
        for step in 0..300u32 {
            // Prompts over a small alphabet, so prefixes are shared often;
            // half of them a cut of the live rows and a new tail (the next
            // turn of a conversation, or another branch of it).
            let len = rand(8) as usize;
            let mut prompt: Vec<u32> = if rand(2) == 0 {
                let cut = rand(m.live.len().min(12) as u64 + 1) as usize;
                m.live[..cut].to_vec()
            } else {
                Vec::new()
            };
            prompt.extend((0..len).map(|_| rand(3) as u32));
            match rand(10) {
                0..=3 => {
                    // The plan, against a whole scan of the model.
                    let lcp = m
                        .live
                        .iter()
                        .zip(&prompt)
                        .take_while(|(a, b)| a == b)
                        .count();
                    let want = m
                        .held
                        .iter()
                        .filter(|h| {
                            let n = h.1.len();
                            n < prompt.len() && n <= lcp && h.1 == prompt[..n]
                        })
                        .max_by_key(|h| h.1.len())
                        .map(|h| (h.0, h.1.len()));
                    let plan = p.plan_restore(&prompt);
                    assert_eq!(
                        (plan.slot, plan.from),
                        want.map_or((None, 0), |(i, n)| (Some(i), n)),
                        "{round}/{step}"
                    );
                    m.live.truncate(plan.from);
                    if let Some(i) = plan.slot {
                        restored += 1;
                        m.clock += 1;
                        let h = m.held.iter_mut().find(|h| h.0 == i).unwrap();
                        h.4 = m.clock;
                        let (toks, drafter, s) = (h.1.clone(), h.2, h.3);
                        let up = p.take_for_upload(i).unwrap();
                        assert_eq!(up.pos, toks.len());
                        assert_eq!(up.engine, state(&toks, s, &[3, 5]).as_slice());
                        assert_eq!(up.drafter.is_some(), drafter);
                    }
                    p.record_prefill(&prompt);
                    m.live.clone_from(&prompt);
                }
                4 | 5 => {
                    let drafter = rand(2) == 0;
                    let live = m.live.clone();
                    let e = state(&live, step, &[3, 5]);
                    let d = state(&live, step ^ 0xffff, &[2]);
                    let got = p.store_from_buffers(
                        live.len(),
                        &refs(&e),
                        drafter.then(|| refs(&d)).as_deref(),
                    );
                    let needs = bytes(live.len(), drafter);
                    if live.is_empty() {
                        assert_eq!(got.unwrap_err(), RamPoolError::EmptyPrefix);
                    } else if needs > max_bytes {
                        assert!(matches!(got, Err(RamPoolError::TooLarge { .. })));
                    } else {
                        let i = got.unwrap();
                        m.held.retain(|h| h.1 != live);
                        while m.held.len() >= max_slots || m.bytes() + needs > max_bytes {
                            let lru = m
                                .held
                                .iter()
                                .enumerate()
                                .min_by_key(|(_, h)| h.4)
                                .unwrap()
                                .0;
                            m.held.remove(lru);
                            evicted += 1;
                        }
                        m.clock += 1;
                        assert!(m.held.iter().all(|h| h.0 != i), "{round}/{step}");
                        m.held.push((i, live, drafter, step, m.clock));
                    }
                }
                6 => {
                    let stepped: Vec<u32> = (0..rand(3)).map(|_| rand(3) as u32).collect();
                    p.record_stepped(&stepped);
                    m.live.extend_from_slice(&stepped);
                }
                7 => {
                    p.invalidate_live();
                    m.live.clear();
                }
                _ => {
                    p.record_prefill(&prompt);
                    m.live.clone_from(&prompt);
                }
            }
            assert_eq!(p.live(), m.live.as_slice());
            assert_eq!(p.len(), m.held.len(), "{round}/{step}");
            assert_eq!(p.used_bytes(), m.bytes(), "{round}/{step}");
            assert!(p.used_bytes() <= max_bytes);
            assert!(p.len() <= max_slots);
            let mut want: Vec<Option<usize>> = vec![None; p.positions().len()];
            for h in &m.held {
                want[h.0] = Some(h.1.len());
            }
            assert_eq!(p.positions(), want, "{round}/{step}");
        }
    }
    // The walk restored and evicted often, not vacuously.
    assert!(restored > 300 && evicted > 1000, "{restored} {evicted}");
}

#[test]
fn saves_system_and_prompt_states_and_restores_the_matching_boundary() {
    let mut p = pool(4, 1 << 20);
    let system: Vec<u32> = (1..=32).collect();
    let a = [system.as_slice(), &[70, 71]].concat();
    let b = [system.as_slice(), &[80, 81]].concat();
    let shared = conversation(&mut p, &system, 1, true);
    let end_a = conversation(&mut p, &a, 2, true);
    assert_ne!(shared, end_a);
    assert_eq!(p.len(), 2);
    let plan = p.plan_restore(&b);
    assert_eq!(plan.slot, Some(shared));
    assert_eq!(plan.from, system.len());
    let upload = p.take_for_upload(shared).unwrap();
    assert_eq!(upload.engine, state(&system, 1, &[3, 5]));
    assert_eq!(upload.drafter.unwrap(), state(&system, 1 ^ 0xffff, &[2]));
    let end_b = conversation(&mut p, &b, 3, true);
    let extended = [b.as_slice(), &[90]].concat();
    assert_eq!(p.plan_restore(&extended).slot, Some(end_b));
}

#[test]
fn colliding_31bit_image_keys_with_different_sha256_digests_do_not_reuse_prefix() {
    let mut p = pool(4, 1 << 20);
    // Two prompts share the exact same prefix token keys (including a colliding
    // 31-bit image_key 0x8000_1234 at position 2), but distinct full 256-bit digests (#26).
    let keys = vec![10, 20, 0x8000_1234, 30, 40];
    let img_a = [ImageDigestSpan {
        start: 2,
        count: 1,
        digest: [0xAA; 32],
    }];
    let img_b = [ImageDigestSpan {
        start: 2,
        count: 1,
        digest: [0xBB; 32],
    }];
    p.record_prefill_with_images(&keys, &img_a);
    let e = state(&keys, 1, &[3, 5]);
    let d = state(&keys, 1 ^ 0xffff, &[2]);
    let slot_a = p
        .store_from_buffers(keys.len(), &refs(&e), Some(&refs(&d)))
        .unwrap();

    // Same 256-bit digest restores the cached prefix.
    let extended = vec![10, 20, 0x8000_1234, 30, 40, 50];
    let hit = p.plan_restore_with_images(&extended, &img_a);
    assert_eq!(hit.slot, Some(slot_a));
    assert_eq!(hit.from, keys.len());

    // Re-record live with img_a, then query with img_b (same 31-bit key, different SHA-256):
    // MUST NOT restore across the mismatched image!
    p.record_prefill_with_images(&keys, &img_a);
    let miss = p.plan_restore_with_images(&extended, &img_b);
    assert_eq!(miss.slot, None);
    assert_eq!(miss.from, 0);

    // M25: even when live rows now match img_b (so image_lcp_limit allows full token_lcp),
    // the slot-level 256-bit SHA-256 digest check MUST still reject slot_a (which stored img_a).
    p.record_prefill_with_images(&keys, &img_b);
    let slot_miss = p.plan_restore_with_images(&extended, &img_b);
    assert_eq!(slot_miss.slot, None);
    assert_eq!(slot_miss.from, 0);
}
