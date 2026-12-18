#![expect(clippy::unwrap_used, reason = "bounded grinding fixtures")]
use super::{binary_jolt_launch_whir_grind, Handle, Status, WhirGrindArgs};
use crate::device::{
    whir::nonce_search::GrindPlan, Device, DeviceTable, ProofContext, Shape, TableId,
};
use binary_jolt_transcript::{trace_permutations, LANE_RATE_BYTES};
use std::ops::Range;

use crate::device::whir::grind_vectors::{fixture, fixture_at, g25_seed, native_at};
use binary_jolt_transcript::{PreparedPow, StockKeccakInspection};
use binary_jolt_verifier::grinding::GrindBits;
use jolt_transcript::Transcript;
fn accepts(snapshot: &PreparedPow, bits: GrindBits, nonce: u32) -> bool {
    snapshot.check_word(u64::from(nonce)).trailing_zeros() >= u32::from(bits.get())
}
fn stock_at(seed: &[u8; 32], extra_words: usize) -> StockKeccakInspection {
    let words = [
        742_471_801_862_748_132u64,
        4_215_496_447_109_533_520,
        13_895_106_855_309_323_883,
        10_558_424_367_370_433_167,
    ];
    let session: [u8; 32] = std::array::from_fn(|i| words[i / 8].to_le_bytes()[i % 8]);
    let mut stock = StockKeccakInspection::new(&session);
    stock.absorb(&jolt_transcript::protocol_tag(b"device-pow-v2"));
    stock.absorb(seed);
    for i in 0..extra_words {
        stock.absorb(&(i as u64 + 1).to_le_bytes());
    }
    stock
}

const START: u64 = 513;
const CANDIDATES: usize = 769;
const END: u64 = START + CANDIDATES as u64;
const LANES: usize = 25;
const TRACE_WORDS: usize = 2 * LANES;

extern "C" {
    fn binary_jolt_launch_whir_grind_trace(
        stream: Handle,
        args: *const WhirGrindArgs,
        trace: u64,
        start: u64,
        words: u64,
    ) -> Status;
}

struct Tables {
    proof: ProofContext,
    predicate: TableId<u64>,
    control: TableId<u64>,
}

fn tables(trace: bool) -> (Tables, Option<DeviceTable<u64>>) {
    let mut shape = Shape::new(8, 1, vec![]);
    let predicate = shape.table(LANES, 0..=0).unwrap();
    let control = shape.table(3, 0..=0).unwrap();
    let n = CANDIDATES * TRACE_WORDS;
    let id = trace.then(|| shape.table(n, 0..=0).unwrap());
    let proof = Device::new(0, &shape).unwrap().begin().unwrap();
    let trace = id.map(|id| proof.reserve(id, n).unwrap());
    (
        Tables {
            proof,
            predicate,
            control,
        },
        trace,
    )
}

fn search(
    ctx: &Tables,
    snapshot: &PreparedPow,
    bits: GrindBits,
    range: Range<u64>,
    batch: u32,
    trace: Option<&DeviceTable<u64>>,
) -> Option<u32> {
    let mask = (1u64 << bits.get()) - 1;
    let nonce_word = snapshot.nonce_word_index();
    let plan = GrindPlan::new(range.clone(), mask, nonce_word, batch).unwrap();
    let proof = &ctx.proof;
    let predicate = proof.reserve(ctx.predicate, LANES).unwrap();
    let control = proof.reserve(ctx.control, 3).unwrap();
    proof.write_host(&predicate, snapshot.lanes()).unwrap();
    proof.write_host(&control, &plan.control_words()).unwrap();
    if let Some(table) = trace {
        proof
            .write_host(table, &vec![u64::MAX; table.len()])
            .unwrap();
    }
    let args = WhirGrindArgs {
        predicate: predicate.device().addr() as u64,
        control: control.device_mut().addr() as u64,
        bound: range.end,
        mask,
        nonce_word: nonce_word as u32,
        count_hashes: 1,
        blocks: plan.blocks().unwrap(),
        batch,
    };
    let leases = [&predicate, &control]
        .into_iter()
        .chain(trace)
        .map(DeviceTable::ordered_fields)
        .collect::<Vec<_>>();
    proof
        .launch("WHIR grind", leases.iter(), |stream| {
            // SAFETY: the leased inputs span all lanes and control words. The trace launcher checks its exact length.
            unsafe {
                match trace {
                    Some(table) => binary_jolt_launch_whir_grind_trace(
                        stream,
                        &raw const args,
                        table.device_mut().addr() as u64,
                        range.start,
                        table.len() as u64,
                    ),
                    None => binary_jolt_launch_whir_grind(stream, &raw const args),
                }
            }
        })
        .unwrap();
    let stats = control.to_host().unwrap().try_into().unwrap();
    let (nonce, checks) = plan.validate_reply(stats).unwrap();
    if trace.is_some() {
        assert_eq!((nonce, checks), (None, CANDIDATES as u64));
    }
    nonce.map(|n| u32::try_from(n).unwrap())
}
fn check_interval(
    ctx: &Tables,
    seed: &[u8; 32],
    bits: GrindBits,
    range: Range<u64>,
) -> Option<u32> {
    assert!(range.end <= bits.nonce_bound());
    let pow = fixture(seed);
    let expected = range
        .clone()
        .map(|n| n as u32)
        .find(|&n| accepts(&pow, bits, n));
    for batch in [1, 7, 8, 64, 256, 7] {
        assert_eq!(
            search(ctx, &pow, bits, range.clone(), batch, None),
            expected,
            "{range:?}, batch {batch}"
        );
    }
    expected
}

// keep: (d) the least valid nonce wins across batch races, empty suffixes and the u32 endpoint.
#[test]
#[ignore = "device suite: requires CUDA"]
fn device_grind_nonce_races_and_endpoints() {
    let (ctx, _) = tables(false);
    for extra in 0..=LANE_RATE_BYTES / 8 {
        let seed = [0x93; 32];
        let snapshot = fixture_at(&seed, extra);
        let expected =
            binary_jolt_kernels::oracle::grinding_search(|| stock_at(&seed, extra), 4, 0..2048)
                .unwrap()
                .unwrap();
        for batch in [1, 7, 256] {
            let hit = search(
                &ctx,
                &snapshot,
                GrindBits::new(4).unwrap(),
                0..2048,
                batch,
                None,
            );
            assert_eq!(hit, Some(expected), "extra={extra}, batch={batch}");
        }
        for nonce in [0, expected, u32::MAX] {
            assert_eq!(
                snapshot.check_word(u64::from(nonce)),
                binary_jolt_kernels::oracle::grinding_check(stock_at(&seed, extra), nonce)
            );
        }
        let mut successor = stock_at(&seed, extra);
        successor.absorb(&u64::from(expected).to_le_bytes());
        let mut bytes = [0; 8];
        successor.squeeze(&mut bytes);
        assert_eq!(
            u64::from_le_bytes(bytes),
            snapshot.check_word(u64::from(expected))
        );
        let mut live = native_at(&seed, extra);
        live.check_public_grind(4, Some(u64::from(expected)))
            .unwrap();
        assert_eq!(
            binary_jolt_transcript::inspect_prover_lane(&live),
            successor.inspect()
        );
        let actual_next: [u8; 16] = live.verifier_message();
        let mut expected_next = [0; 16];
        successor.squeeze(&mut expected_next);
        assert_eq!(actual_next, expected_next);
        assert_eq!(
            binary_jolt_transcript::inspect_prover_lane(&live),
            successor.inspect()
        );
    }

    let bits1 = GrindBits::new(1).unwrap();
    let bits4 = GrindBits::new(4).unwrap();
    let bits14 = GrindBits::new(14).unwrap();
    let bits25 = GrindBits::new(25).unwrap();
    let zero_seed = (0..32)
        .map(|byte| {
            let mut seed = [0; 32];
            seed[0] = byte;
            seed
        })
        .find(|seed| accepts(&fixture(seed), bits1, 0))
        .unwrap();
    assert_eq!(check_interval(&ctx, &zero_seed, bits1, 0..1), Some(0));

    let high_seed = std::array::from_fn(|i| (i as u8).wrapping_mul(37) | 0x80);
    for seed in [[0; 32], [0xff; 32], high_seed] {
        for bits in [bits1, bits4] {
            assert!(check_interval(&ctx, &seed, bits, 0..bits.nonce_bound()).is_some());
        }
        let _ = check_interval(&ctx, &seed, bits4, 0..17);
        let _ = check_interval(&ctx, &seed, bits4, 13..97);
        let shifted = check_interval(&ctx, &seed, bits4, 257..1000);
        assert!(matches!(shifted, Some(nonce) if nonce >= 257));
    }
    // Adjacent lanes can race to publish their hits.
    let mut racing_seed = [0; 32];
    racing_seed[0] = 30;
    assert!(accepts(&fixture(&racing_seed), bits4, 14));
    assert_eq!(check_interval(&ctx, &racing_seed, bits4, 0..64), Some(13));
    // With batch 8 the earliest hit is last in the first warp's claim.
    // Another warp can report 1672 first.
    let bits9 = GrindBits::new(9).unwrap();
    assert!(accepts(&fixture(&[0; 32]), bits9, 1672));
    assert_eq!(
        check_interval(&ctx, &[0; 32], bits9, 1237..1673),
        Some(1492)
    );
    assert!(accepts(&fixture(&[0; 32]), bits14, 16001));
    assert_eq!(
        check_interval(&ctx, &[0; 32], bits14, 15994..16002),
        Some(16001)
    );
    assert_eq!(check_interval(&ctx, &[0; 32], bits25, 0..17), None);
    let endpoint = u64::from(u32::MAX)..1u64 << 32;
    assert_eq!(
        check_interval(&ctx, &[0; 32], bits25, endpoint.clone()),
        None
    );
    assert_eq!(
        check_interval(&ctx, &g25_seed(), bits25, endpoint),
        Some(u32::MAX)
    );
}

// keep: (d) compare all preimages and post-permutation lanes across rate boundaries.
#[test]
#[ignore = "device suite: requires CUDA"]
fn device_whir_grind_preserves_permutation_suffix() {
    let (ctx, trace) = tables(true);
    let trace = trace.unwrap();
    let ((), summary) = trace_permutations(|| {
        for (extra, word, batch) in [(3, 15, 1), (4, 0, 2), (5, 1, 1)] {
            let prepared = fixture_at(&[0x93; 32], extra);
            assert_eq!(prepared.nonce_word_index(), word);
            let _ = search(
                &ctx,
                &prepared,
                GrindBits::new(25).unwrap(),
                START..END,
                batch,
                Some(&trace),
            );
            let words = trace.to_host().unwrap();
            for (nonce, record) in (START..END).zip(words.as_chunks::<TRACE_WORDS>().0) {
                let (input, output) = record.split_at(LANES);
                let input: [u64; LANES] = input.try_into().unwrap();
                let output: [u64; LANES] = output.try_into().unwrap();
                assert_eq!(input[prepared.nonce_word_index()], nonce);
                prepared.trace_candidate(input, output);
            }
        }
    })
    .unwrap();
    assert_eq!(summary.starts, 3);
    assert_eq!(summary.forks, 3);
    assert_eq!(summary.permutations, 2);
    assert_eq!(summary.candidates, 3 * CANDIDATES as u64);
}
