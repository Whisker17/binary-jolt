//! Joint admission for legacy rounded JETH cuts and Epoch 5 capture counts.

use super::{
    continuation_advice_benchmark, header_fixture_for, VerifierPreprocessing, WhirBits,
    MIXED_CONFIGURATION,
};
use crate::admission::descriptor::{JointAdmission, JointCut};
use crate::bitz::bigint::BigintHeader;
use crate::bitz::piop::{BigintCounts, RecordCounts};
use crate::bitz::plan::BIGINT_LAYOUT_SEARCHES;
use crate::continuation::Role;
use crate::error::BinaryJoltVerifierError;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::{FamilyKind, Layout};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct CorpusBlock {
    block: u64,
    trace_bits: u8,
    hash_suite: Option<u16>,
    input_sha256: String,
    cuts: Vec<CorpusCut>,
}

#[derive(Deserialize)]
struct CorpusCut {
    rows: u64,
    ram: u8,
    #[serde(flatten)]
    census: Census,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Census {
    Capture {
        counts: [u32; 29],
    },
    Legacy {
        families: [u8; 4],
        m: RecordCounts,
        bigint: BigintCounts,
    },
}

#[derive(Debug, Default, PartialEq, Eq)]
struct CutTotals {
    rows: u64,
    flags: [u64; 6],
    m: RecordCounts,
    bigint: BigintCounts,
}

impl CorpusCut {
    fn inputs(
        &self,
        preprocessing: &VerifierPreprocessing<WhirBits>,
        trace_bits: u8,
    ) -> (FamilyDescriptor, BigintHeader) {
        let metadata = preprocessing.program().metadata();
        let layout = Layout::new_with_configuration(
            metadata.geometry.log_K_bytecode(),
            usize::from(self.ram),
            metadata.lowest_address,
            MIXED_CONFIGURATION,
        )
        .unwrap();
        let (exponents, header) = match self.census {
            Census::Legacy {
                families: [keccak, direct_m, general_m, bigint_slot],
                m: integer_counts,
                bigint: counts,
            } => {
                assert_eq!([direct_m, general_m, bigint_slot], [0; 3]);
                (
                    [keccak, 0, 0, 0, 0, 0],
                    BigintHeader {
                        counts,
                        integer_counts,
                    },
                )
            }
            Census::Capture { counts } => {
                let counts = counts.map(u64::from);
                assert!(counts.iter().sum::<u64>() <= self.rows);
                let (&[_, short, sponge, _, load, store], classes) =
                    counts.split_first_chunk().unwrap();
                let (&integer_counts, bigint) = classes.split_first_chunk().unwrap();
                // Exponent-only descriptors require the family minimum for each present slot.
                let slot = |kind: FamilyKind, count: u64| {
                    let records = kind.spec().records;
                    match records.size_byte(count as usize) {
                        0 => 0,
                        byte => byte.max(records.n_min() + 1),
                    }
                };
                // The joint benchmark has no GF or Zbc slots. Both still count in block totals.
                let exponents = [
                    slot(FamilyKind::Keccak, short),
                    slot(FamilyKind::Keccak, sponge),
                    0,
                    0,
                    slot(FamilyKind::StraddleLoad, load),
                    slot(FamilyKind::StraddleStore, store),
                ];
                (
                    exponents,
                    BigintHeader {
                        counts: bigint.try_into().unwrap(),
                        integer_counts,
                    },
                )
            }
        };
        let native = FamilyDescriptor::new(
            &layout,
            usize::from(trace_bits),
            &metadata.families,
            &exponents,
        )
        .unwrap();
        (native, header)
    }
}

impl CorpusBlock {
    fn corpus() -> impl Iterator<Item = Self> {
        include_str!("../../../continuation_corpus.jsonl")
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
    }

    fn role(&self, index: usize) -> Role {
        match (index == 0, index + 1 == self.cuts.len()) {
            (true, true) => Role::Single,
            (true, false) => Role::First,
            (false, true) => Role::Last,
            (false, false) => Role::Middle,
        }
    }
}

// keep: (d) Epoch 5 places both Keccak partitions and both straddles before M and Bigint
#[test]
fn capture_counts_follow_record_ids() {
    let counts: [u32; 29] = std::array::from_fn(|i| if i == 2 { 513 } else { i as u32 });
    let cut: CorpusCut = serde_json::from_value(json!({
        "rows": 1024, "ram": 26, "index": 0, "counts": counts
    }))
    .unwrap();
    let row = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    let (preprocessing, _, _) = header_fixture_for(&row, true);
    let (native, header) = cut.inputs(&preprocessing, 25);
    assert_eq!(native.exponents(), [10, 11, 0, 0, 3, 4]);
    assert_eq!(header.integer_counts, std::array::from_fn(|i| i as u64 + 6));
    assert_eq!(header.counts, std::array::from_fn(|i| i as u64 + 19));
}

// keep: (e) repeated probes must preserve placements and schedules and reject overfull headers
#[test]
fn prepared_joint_admission_matches_the_corpus() {
    let row = continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap();
    let (preprocessing, _, _) = header_fixture_for(&row, true);
    for block in CorpusBlock::corpus() {
        for (index, cut) in block.cuts.iter().enumerate() {
            let (native, header) = cut.inputs(&preprocessing, block.trace_bits);
            let role = block.role(index);
            let empty = FamilyDescriptor::new(
                native.layout(),
                native.log_T(),
                &preprocessing.program().metadata().families,
                &[0; 6],
            )
            .unwrap();
            let base =
                |probe: &BigintHeader| row.check_joint_budget(&preprocessing, &native, role, probe);
            let expected = base(&header).unwrap();
            let mut m_only = header;
            m_only.counts.fill(0);
            let m_plan = base(&m_only).unwrap().arithmetic;
            let mut overfull = header;
            *overfull.counts.first_mut().unwrap() = 1 + (1 << block.trace_bits);
            let rejection = |error| {
                if let BinaryJoltVerifierError::InvalidHeader(reason) = error {
                    Some(reason)
                } else {
                    None
                }
            };
            let reason = base(&overfull).err().and_then(rejection).unwrap();

            let paired_role = match role {
                Role::First => Role::Single,
                Role::Single => Role::First,
                Role::Middle => Role::Last,
                Role::Last => Role::Middle,
            };
            let paired_expected = row
                .check_joint_budget(&preprocessing, &native, paired_role, &header)
                .unwrap();

            BIGINT_LAYOUT_SEARCHES.set(0);
            let mut fixed = JointCut::new(&empty);
            assert!(fixed.prepared.is_some());
            let mut check = |probe_role: Role, probe: &BigintHeader| {
                fixed.check(&row, &preprocessing, &native, probe_role, probe)
            };
            let compare = |actual: JointAdmission| {
                assert_eq!(actual.families.live_counts(), header);
                assert_eq!(actual.families, expected.families);
                assert_eq!(actual.families.words(), expected.families.words());
                assert_eq!(actual.arithmetic, expected.arithmetic);
            };
            compare(check(role, &header).unwrap());
            let paired_actual = check(paired_role, &header).unwrap();
            assert_eq!(paired_actual.families, paired_expected.families);
            assert_eq!(
                paired_actual.families.words(),
                paired_expected.families.words()
            );
            assert_eq!(paired_actual.arithmetic, paired_expected.arithmetic);
            assert_eq!(check(role, &m_only).unwrap().arithmetic, m_plan);
            assert_eq!(
                check(role, &overfull).err().and_then(rejection),
                Some(reason)
            );
            compare(check(role, &header).unwrap());
            assert_eq!(BIGINT_LAYOUT_SEARCHES.get(), 1);
        }
    }
}

// keep: (e) cut-cached admission matches fresh admission across roles, native transitions, and rejections
#[test]
fn prepared_joint_differential_across_roles_native_changes_and_rejections() {
    use super::{
        bigint_header, keccak_exponents, rows, Addon, Configuration, DomainError, HashSuite,
        IntegerClass, RV64IM_ZICCLSM_XKECCAK,
    };
    use crate::admission::descriptor::RecordKey;
    use binary_jolt_arith::integer::MOpcode;

    let compare_result = |actual: Result<JointAdmission, BinaryJoltVerifierError>,
                          expected: Result<JointAdmission, BinaryJoltVerifierError>,
                          label: &str| match (actual, expected) {
        (Ok(a), Ok(e)) => {
            assert_eq!(a.families, e.families, "{label}: families");
            assert_eq!(a.families.words(), e.families.words(), "{label}: words");
            assert_eq!(
                a.families.records().unwrap(),
                e.families.records().unwrap(),
                "{label}: records"
            );
            assert_eq!(
                a.families.digest(HashSuite::Sha3_256),
                e.families.digest(HashSuite::Sha3_256),
                "{label}: digest"
            );
            assert_eq!(a.arithmetic, e.arithmetic, "{label}: arithmetic");
        }
        (Err(a), Err(e)) => assert_eq!(format!("{a:?}"), format!("{e:?}"), "{label}: error"),
        (a, e) => assert_eq!(
            a.is_ok(),
            e.is_ok(),
            "{label}: mismatch actual={:?} expected={:?}",
            a.err(),
            e.err()
        ),
    };

    for row in [
        continuation_advice_benchmark(MIXED_CONFIGURATION).unwrap(),
        rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap(),
        continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
    ] {
        let (view, _, ram) = header_fixture_for(&row, false);
        let metadata = view.program().metadata();
        let config = row.fields().configuration;
        let build_native = |ram_bits: u8, t: usize, exponents: &[u8]| {
            let layout = Layout::new_with_configuration(
                metadata.geometry.log_K_bytecode(),
                usize::from(ram_bits),
                metadata.lowest_address,
                config,
            )
            .unwrap();
            FamilyDescriptor::new(&layout, t, &metadata.families, exponents).unwrap()
        };
        let zero_exp = vec![0; config.family_slots().count()];
        let keccak_exp = keccak_exponents(&metadata.families, 16);
        let n_base = build_native(ram, 25, &zero_exp);
        let n_keccak = build_native(ram, 25, &keccak_exp);
        let n_ram_up = build_native(ram + 1, 25, &keccak_exp);
        let n_small_t = build_native(ram, 6, &zero_exp);

        let mut cut = JointCut::new(&n_base);
        assert_eq!(cut.prepared.is_some(), config.xbigint());

        let m_only = BigintHeader {
            counts: Default::default(),
            integer_counts: MOpcode::ALL.map(|op| if op == MOpcode::MUL { 37 } else { 0 }),
        };
        let mut mixed = m_only;
        if config.xbigint() {
            *mixed.counts.first_mut().unwrap() = 5;
            *mixed.counts.get_mut(1).unwrap() = 3;
        }
        // Consecutive roles exercise LastAdmission reuse; native and RAM changes invalidate it.
        for (label, native, header) in [
            ("base-m", &n_base, m_only),
            ("base-mixed", &n_base, mixed),
            ("keccak-mixed", &n_keccak, mixed),
            ("ram-up-mixed", &n_ram_up, mixed),
            ("fallback-small-t", &n_small_t, m_only),
            ("return-keccak", &n_keccak, mixed),
        ] {
            for role in [Role::First, Role::Single, Role::Middle, Role::Last] {
                let expected = row.check_joint_budget(&view, native, role, &header);
                let actual = cut.check(&row, &view, native, role, &header);
                compare_result(actual, expected, label);
            }
        }

        // Narrowed tile cap with identical digest must not hit the cached passing admission.
        let tight = row.with_test_tile_cap(1);
        compare_result(
            cut.check(&tight, &view, &n_keccak, Role::Single, &mixed),
            tight.check_joint_budget(&view, &n_keccak, Role::Single, &mixed),
            "tight-tile-cap",
        );

        // Epoch-5 reserved-record live-cycle charging: native Keccak (2^15) + M > 2^15 rejects.
        let n_t15 = build_native(ram, 15, &keccak_exp);
        let mut cut_t15 = JointCut::new(&n_t15);
        let over_reserved = BigintHeader {
            counts: Default::default(),
            integer_counts: MOpcode::ALL.map(|op| u64::from(op == MOpcode::MUL)),
        };
        let expected_reserved = row.check_joint_budget(&view, &n_t15, Role::First, &over_reserved);
        assert!(matches!(
            expected_reserved,
            Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Resource("live cycles")
            ))
        ));
        compare_result(
            cut_t15.check(&row, &view, &n_t15, Role::First, &over_reserved),
            expected_reserved,
            "reserved-slot-cycles",
        );

        // Per-class cap, live-cycle overflow, and u64::MAX declarations reject identically.
        if config.xbigint() {
            let class = RecordKey::bigint(IntegerClass::bigint_arithmetic(0).unwrap());
            let cap = row
                .fields()
                .record_domains
                .iter()
                .find(|domain| domain.key == class)
                .unwrap()
                .max_real_records;
            for bad in [bigint_header(cap + 1), bigint_header(u64::MAX)] {
                compare_result(
                    cut.check(&row, &view, &n_keccak, Role::First, &bad),
                    row.check_joint_budget(&view, &n_keccak, Role::First, &bad),
                    "bad-bigint-header",
                );
            }
            // Valid probe immediately after rejections still matches fresh admission.
            compare_result(
                cut.check(&row, &view, &n_keccak, Role::First, &mixed),
                row.check_joint_budget(&view, &n_keccak, Role::First, &mixed),
                "recover-after-reject",
            );
        }
    }
}

// keep: (c) measured JETH cuts fit joint admission bounds
#[test]
fn pinned_jeth_corpus_cuts_fit_joint_admission() {
    let configuration = MIXED_CONFIGURATION;
    let row = continuation_advice_benchmark(configuration).unwrap();
    let (preprocessing, _, _) = { header_fixture_for(&row, true) };
    let mut inputs = BTreeMap::new();

    let mut corpus = CorpusBlock::corpus().peekable();
    let (suites, m1_blocks): (&[Option<u16>], &[u64]) =
        if corpus.peek().unwrap().hash_suite.is_some() {
            (&[Some(1), Some(2)], &[26_437_503, 26_477_495, 26_480_386])
        } else {
            (&[None], &[])
        };
    for block in corpus {
        let (digest, sizes) = inputs
            .entry(block.block)
            .or_insert_with(|| (block.input_sha256.clone(), BTreeMap::new()));
        assert_eq!(digest, &block.input_sha256);
        assert!(digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert!(
            matches!(block.trace_bits, 25 | 26)
                || (block.hash_suite.is_some() && matches!(block.trace_bits, 23 | 24))
        );
        assert!(!block.cuts.is_empty());

        let mut totals = CutTotals::default();
        for (index, cut) in block.cuts.iter().enumerate() {
            let role = block.role(index);
            assert!((1..=1_u64 << block.trace_bits).contains(&cut.rows));
            let (native, header) = cut.inputs(&preprocessing, block.trace_bits);
            let result = row.check_joint_budget(&preprocessing, &native, role, &header);
            assert!(
                result.is_ok(),
                "block {} at T{}, cut {index}: {:?}",
                block.block,
                block.trace_bits,
                result.err(),
            );
            totals.rows += cut.rows;
            assert_eq!(
                block.hash_suite.is_some(),
                matches!(cut.census, Census::Capture { .. })
            );
            if let Census::Capture { counts } = cut.census {
                for (total, count) in totals.flags.iter_mut().zip(counts) {
                    *total += u64::from(count);
                }
            }
            for (total, count) in totals.m.iter_mut().zip(header.integer_counts) {
                *total += count;
            }
            for (total, count) in totals.bigint.iter_mut().zip(header.counts) {
                *total += count;
            }
        }
        assert!(sizes
            .insert((block.trace_bits, block.hash_suite), totals)
            .is_none());
    }
    assert_eq!(inputs.len(), 57);
    for block in m1_blocks {
        assert!(inputs.contains_key(block), "missing M1 block {block}");
    }
    for (block, (_, sizes)) in inputs {
        let first = if m1_blocks.contains(&block) { 23 } else { 25 };
        let expected = (first..=26).flat_map(|bits| suites.iter().map(move |&suite| (bits, suite)));
        assert!(sizes.keys().copied().eq(expected), "block {block}");
        let reference = sizes.values().next().unwrap();
        for totals in sizes.values() {
            assert_eq!(totals, reference, "block {block}");
        }
    }
}
