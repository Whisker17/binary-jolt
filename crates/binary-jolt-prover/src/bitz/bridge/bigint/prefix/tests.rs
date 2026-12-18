#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixture setup on admitted port geometry"
)]

use super::super::Run;
use crate::bitz::bridge::sources::{ColumnValues, ReadColumns, SourceColumn};
use crate::bitz::piop::BigintRows;
use crate::error::BinaryJoltProverError;
use crate::family::BigintRecords;
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use crate::plane::BinaryJoltWitness;
use binary_jolt_arith::integer::bigint::WideViewKind;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration, Layout, PortBytecode, PortFixture};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_kernels::router::cycle::{SparseCycleColumn, SparseCycleError};
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::bridge::bigint::lane_tags;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
use binary_jolt_verifier::bitz::leaves::{BigintNativeEndpoint, NormalizedLeaves};
use binary_jolt_verifier::bitz::plan::IntegerClass;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::WhirBits;
use common::constants::RAM_START_ADDRESS;
use jolt_field::{Zero, F128};
use std::sync::Arc;
use support::binary_fixture::{prepare_elf_padded_with_scheme, Prepared};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

mod support {
    use crate::witness_fixtures::asm;

    #[expect(dead_code, reason = "the shared fixture includes other guest profiles")]
    pub(super) mod binary_fixture {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/binary_multiply.rs"
        ));
    }

    pub(super) fn halt() -> u32 {
        asm::jolt_success()
    }
}

/// MULMOD with two calls and INVMOD with one, at these trace cycles.
const CLASSES: [(usize, &[usize]); 2] = [(0, &[40, 90]), (1, &[150])];
const LOG_T: u8 = 8;

struct Fixture {
    prepared: Prepared<WhirBits>,
    configuration: Configuration,
}

impl Fixture {
    fn new() -> Self {
        let configuration = Configuration::RV64I.with(Addon::Xbigint);
        let row = rows::fixture(configuration, 1).unwrap();
        let elf = build_elf64(&[support::halt()], &[], StrtabOrder::GnuLd);
        let prepared = prepare_elf_padded_with_scheme::<WhirBits>(
            &elf,
            configuration,
            ProgramMode::Public,
            &[],
            (),
            Some(LOG_T),
            &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        );
        Self {
            prepared,
            configuration,
        }
    }

    /// The statement with both classes planned in port mode.
    fn checked(&self) -> CheckedInputs<'_, WhirBits> {
        let Prepared {
            preprocessing,
            statement,
            witness,
        } = &self.prepared;
        let fixture = PortFixture::new(self.configuration).unwrap();
        let layout = Layout::new_with_configuration(8, 6, 0, self.configuration).unwrap();
        let flavour = |ordinal: usize| BigintFlavour::from_index(ordinal as u8).unwrap();
        let calls: Vec<_> = (0_u64..)
            .zip(&CLASSES)
            .map(|(call, &(ordinal, _))| {
                let pc = RAM_START_ADDRESS + 4 * call;
                (fixture.decoder())
                    .decode_instruction(flavour(ordinal).word(), pc, false)
                    .unwrap()
            })
            .collect();
        let code = PortBytecode::preprocess(&calls, &layout, fixture).unwrap();
        let exponents: Vec<_> = (CLASSES.iter())
            .map(|&(ordinal, calls)| {
                let family = RamPortPlan::family(PortCall::Bigint(flavour(ordinal)));
                (family, calls.len().next_power_of_two().ilog2() as u8 + 1)
            })
            .collect();
        let header = BigintHeader {
            counts: std::array::from_fn(|ordinal| {
                (CLASSES.iter())
                    .find(|&&(class, _)| class == ordinal)
                    .map_or(0, |(_, calls)| calls.len() as u64)
            }),
            integer_counts: [0; MOpcode::ALL.len()],
        };
        CheckedInputs::of_header(
            preprocessing,
            statement,
            witness.trace_exponent().unwrap(),
            witness.layout().log_K_ram() as u8,
            &vec![0; self.configuration.families().count()],
            witness.final_pc(),
        )
        .unwrap()
        .with_port_plan(&code, &exponents)
        .unwrap()
        .with_bigint_counts(header)
        .unwrap()
    }
}

/// One endpoint per RAM view of each class, with a distinct weight per offset.
fn endpoints() -> Vec<BigintNativeEndpoint> {
    let mut endpoints = Vec::new();
    for &(ordinal, calls) in &CLASSES {
        let class = IntegerClass::bigint_arithmetic(ordinal).unwrap();
        let lanes = lane_tags(ordinal).unwrap().count();
        let result = (class.views().iter())
            .find(|view| view.kind == WideViewKind::C)
            .unwrap();
        let boundary = (result.offset / u64::BITS) as usize;
        let log_records = calls.len().next_power_of_two().ilog2() as usize;
        for (source, offsets) in [
            (SourceId::RamPre, 0..boundary),
            (SourceId::RamPost, boundary..lanes),
        ] {
            let weights = offsets
                .map(|offset| {
                    let seed = (ordinal << 8 | offset) as u128;
                    let point = vec![F128::from_raw(seed + 5); log_records];
                    let word =
                        std::array::from_fn(|bit| F128::from_raw(seed * 7 + bit as u128 + 11));
                    let window = OmegaTensor::word_window(0, point, &word).unwrap();
                    let term = window.scaled(F128::from_raw(seed + 3));
                    (offset, Omega::tensors(vec![term]).unwrap())
                })
                .collect();
            endpoints.push(BigintNativeEndpoint {
                ordinal,
                source,
                weights,
                value: F128::zero(),
            });
        }
    }
    endpoints
}

/// The run over `witness` with `CLASSES` at their call cycles.
fn register(checked: &CheckedInputs<'_, WhirBits>, witness: Arc<BinaryJoltWitness>) -> Run {
    let records = BigintRecords {
        rows: BigintRows::fixture_classes(),
        pointers: std::array::from_fn(|ordinal| {
            (CLASSES.iter())
                .find(|&&(class, _)| class == ordinal)
                .map_or_else(Vec::new, |(_, calls)| calls.to_vec())
        }),
        witness,
    };
    let leaves = NormalizedLeaves {
        bigint_native: endpoints(),
        ..NormalizedLeaves::default()
    };
    let mut transcript = recorded_fixture(b"rf-e2-pr20-prefix");
    let mut vectors = VectorProver::for_statement(checked.phase_plan().unwrap());
    Run::register(
        checked.families(),
        &records,
        &leaves,
        (&mut transcript, &mut vectors),
    )
    .unwrap()
}

// keep: (e) the prefix returns InvalidBytecode at a tampered membership fetch, and its lazy Imm column reads the fetched rows
#[test]
fn membership_columns_check_their_pointers_and_read_fetched_rows() {
    let fixture = Fixture::new();
    let checked = fixture.checked();
    let mut witness = fixture.prepared.witness.clone();
    let mut run = register(&checked, Arc::new(witness.clone()));
    run.prepare_host().unwrap();
    let host = run.host.as_ref().unwrap();
    let imm = (host.sources.iter())
        .find(|column| column.source == SourceId::Imm)
        .unwrap();
    let cycles = 1 << LOG_T;
    for (cycle, row) in witness.bits()[..cycles].iter().enumerate() {
        let fetched = witness.layout().bytecode_index(row) as usize;
        assert_eq!(
            imm.values.word(cycle),
            witness.bytecode().rows()[fetched].imm
        );
    }
    let index = (witness.bytecode().rows().iter())
        .position(|row| row.variant.is_none())
        .unwrap() as u64;
    let (layout, cycle) = (witness.layout().clone(), CLASSES[0].1[1]);
    let row = &mut Arc::make_mut(&mut witness.bits)[cycle];
    layout.write_bytecode_index(row, index).unwrap();
    assert!(matches!(
        register(&checked, Arc::new(witness)).prepare_host(),
        Err(BinaryJoltProverError::InvalidBytecode { cycle: got, index: invalid })
            if got == cycle && invalid == index
    ));
}

// keep: (b) a mixed M and ported Xbigint join shares the Advice and Imm columns and sums their weights
#[test]
fn joined_cycle_terms_share_a_source_and_sum_its_weights() {
    let (log_t, point) = (4, [5, 7, 11, 13].map(F128::from_raw));
    let entries = |seed: u128| vec![(1, F128::from_raw(seed)), (6, F128::from_raw(seed + 2))];
    let terms = |sources: &[(SourceId, u128)]| RegisterCycleTerms {
        columns: (sources.iter())
            .map(|&(source, _)| SourceColumn {
                source,
                values: ColumnValues::from(vec![0; 1 << log_t]),
            })
            .collect(),
        weights: (sources.iter())
            .map(|&(_, seed)| SparseCycleColumn::new(log_t, entries(seed)).unwrap())
            .collect(),
        reads: ReadColumns::default(),
        completion: Arc::new(CycleCompletion::default()),
        r_bit: vec![F128::from_raw(3); 6],
        extra_weights: None,
        projection: None,
    };
    let mut joined = terms(&[(SourceId::Advice, 3), (SourceId::Imm, 9)]);
    let bigint = terms(&[
        (SourceId::RamPre, 17),
        (SourceId::Imm, 33),
        (SourceId::Advice, 65),
    ]);
    let (slots, _) = joined.join(bigint).unwrap();
    assert_eq!(slots, vec![2, 1, 0]);
    let sources: Vec<_> = joined.columns.iter().map(|column| column.source).collect();
    assert_eq!(sources, [SourceId::Advice, SourceId::Imm, SourceId::RamPre]);
    for (weights, [left, right]) in joined.weights.iter_mut().zip([[3, 65], [9, 33]]) {
        let mut sum = SparseCycleColumn::new(log_t, [entries(left), entries(right)].concat());
        let sum = sum.as_mut().unwrap();
        for &challenge in &point {
            weights.bind(challenge).unwrap();
            sum.bind(challenge).unwrap();
        }
        assert_eq!(weights.value().unwrap(), sum.value().unwrap());
    }
    let mut short = SparseCycleColumn::new(2, Vec::new()).unwrap();
    let long = SparseCycleColumn::new(3, Vec::new()).unwrap();
    let error = short.add(long).unwrap_err();
    assert_eq!(error, SparseCycleError::Domain { left: 4, right: 8 });
}

// keep: (c) The shared RAM prefix gathers message words only on KeccakFXor rows.
#[test]
fn keccak_port_prefix_treats_absent_message_port_as_zero() {
    use super::{port_prefix_exit_fields, PortedProvider};
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_kernels::memory::ports::{
        RamPortAccess, RamPortEvents, RamPortId, RamPortWord,
    };
    use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortProvider};
    use jolt_field::One;

    let provider = PortProvider::Keccak(KeccakPartition::Sponge);
    let word = |record, port| RamPortWord {
        id: RamPortId {
            family: provider.family(),
            record,
            port,
            lane: 0,
        },
        address: 4 * port,
        access: RamPortAccess::Read { old: Some(5) },
    };
    let events = RamPortEvents::new(2, 64, [(0, word(0, 0)), (1, word(1, 1))]).unwrap();
    let r_bit = [F128::zero(); 6];
    let omega = Omega::tensors(vec![
        OmegaTensor::word_window(0, vec![F128::one()], &r_bit).unwrap()
    ])
    .unwrap();
    let providers = [(
        PortedProvider {
            provider,
            words: 25,
            log_records: 1,
            live: 2,
        },
        vec![0, 1],
    )];
    let run = |offset| {
        let mut gather = OffsetGather::new(SourceId::RamPre);
        gather
            .add_port_weight(provider, offset, F128::one(), &omega)
            .unwrap();
        gather.value = F128::one();
        port_prefix_exit_fields([(F128::one(), &gather)], &providers, &events, 2, &r_bit)
    };
    assert_eq!(run(25).unwrap(), [F128::one()]);
    assert!(run(26).is_err());
}

// keep: (c) both resident gathers match replay across a chunk with absent message ports
#[test]
fn resident_hash_tables_match_port_replay() {
    use super::{port_tables, resident_tables, PortedProvider, PORT_CHUNK};
    use crate::bitz::bridge::sources::{GatherTables, Pointers};
    use binary_jolt_arith::keccak::KeccakPartition;
    use binary_jolt_kernels::memory::ports::{
        RamPortAccess, RamPortEvents, RamPortId, RamPortWord,
    };
    use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortProvider};
    use jolt_field::One;

    let live = PORT_CHUNK + 5;
    let trace = live.next_power_of_two();
    let log_records = trace.ilog2() as usize;
    let provider = PortProvider::Keccak(KeccakPartition::Sponge);
    let make_words = |record: usize| {
        let mut out = (0..8)
            .map(|lane| RamPortWord {
                id: RamPortId {
                    family: provider.family(),
                    record,
                    port: 0,
                    lane,
                },
                address: lane,
                access: RamPortAccess::Write {
                    old: Some((record * 17 + lane) as u64),
                    delta: (record * 5 + lane) as u64,
                },
            })
            .collect::<Vec<_>>();
        if record % 2 == 1 {
            out.push(RamPortWord {
                id: RamPortId {
                    family: provider.family(),
                    record,
                    port: 1,
                    lane: 0,
                },
                address: 25,
                access: RamPortAccess::Read {
                    old: Some((record * 11 + 9) as u64),
                },
            });
        }
        out
    };
    let cycles: Vec<usize> = (0..live).collect();
    let events = RamPortEvents::new(
        trace,
        64,
        (0..live).flat_map(|r| make_words(r).into_iter().map(move |w| (r, w))),
    )
    .unwrap();
    let r_bit = std::array::from_fn(|i| F128::from_raw(i as u128 + 3));
    let point = (0..log_records)
        .map(|i| F128::from_raw(i as u128 + 19))
        .collect();
    let tensor = OmegaTensor::word_window(0, point, &r_bit).unwrap();
    let omega = Omega::tensors(vec![tensor]).unwrap();
    let mut gathers = [SourceId::RamPre, SourceId::RamPost].map(OffsetGather::new);
    for gather in &mut gathers {
        for lane in 0..8 {
            gather
                .add_port_weight(provider, lane, F128::one(), &omega)
                .unwrap();
        }
        gather
            .add_port_weight(provider, 25, F128::from_raw(13), &omega)
            .unwrap();
    }
    let class = PortedProvider {
        provider,
        words: 25,
        log_records,
        live,
    };
    let calls = Pointers::sparse(cycles, trace).unwrap();
    let classes = [(class, &calls)];
    let actual = resident_tables(&gathers, &classes, &events).unwrap();
    for (gather, result) in gathers.iter().zip(actual) {
        let mut tables = GatherTables::new();
        let fields = port_tables(gather, &classes, &events, trace, &mut tables).unwrap();
        assert_eq!(result, (tables, fields));
    }
    gathers[0]
        .add_port_weight(provider, 26, F128::one(), &omega)
        .unwrap();
    assert!(resident_tables(&gathers, &classes, &events).is_err());
}
