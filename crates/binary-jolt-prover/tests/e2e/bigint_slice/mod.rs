//! Xbigint arithmetic, header counts and cross-family links.
use crate::{
    asm, bigint_fixture as fixture,
    binary_fixture::{binary_word, prepare_elf_configured_with_scheme},
    bitz::support::{
        checked, execution as check, fixture_admission, header, population::default_gate_fixture,
        prove, recorded, request, Prepared, MODES,
    },
    record_block::RecordBlock,
    wire,
};
use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    integer::MOpcode,
    Addon, KeccakCall, TraceExponent,
};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError},
        Admission,
    },
    error::BinaryJoltVerifierError,
    grinding::PhaseTable,
    program::ProgramMode,
    proof::{inspect, stream::ReadSection, Header},
    statement::CheckedInputs,
    verifier::{read_router, replay_bytes, ByteAdmission, CycleSession},
    whir::{params::ParameterSet, WhirBits},
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use fixture::{Call, MBlock};
use sha2::{Digest, Sha256};
use std::ops::Range;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

mod gates;
mod records;
pub(super) use gates::{bigint_gate_inputs, bigint_with_m_gate_inputs};

fn admission(keccak: bool) -> Admission {
    fixture_admission(fixture::configuration(keccak), ProgramMode::Public)
}

// keep: (c) the largest quotient bit and three live records agree with the front-end census
#[test]
fn bigint_slice_proves_three_live_records_and_highest_quotient_bit() {
    let (prepared, proof) = bigint_gate_fixture();
    assert_eq!(header(&prepared, &proof).counts().unwrap().counts[0], 3);
    check(&prepared, &proof).unwrap();
    let checked = checked(&prepared, &proof);
    let table = PhaseTable::for_checked(&checked).unwrap();
    let params = ParameterSet::trace(header(&prepared, &proof).parameter_set()).unwrap();
    super::grind_audit::check_front_census(&checked, &table, params);
}

fn with_mulmod_count(native: &Header<'_>, count: u32) -> RecordEntries {
    let ty = RecordType::Bigint(BigintFlavour::from_slot(0, false).unwrap());
    assert!(native.records().get(ty).is_some());
    let replacement = RecordEntry::new(ty, count, Some(count)).unwrap();
    RecordEntries::new(native.records().iter().map(|&entry| {
        if entry.ty() == ty {
            replacement
        } else {
            entry
        }
    }))
    .unwrap()
}

fn cycles(prepared: &Prepared, proof: &[u8]) -> CycleSession {
    use binary_jolt_verifier::transcript::RecordedTranscript;
    let checked = checked(prepared, proof);
    let header = header(prepared, proof);
    let geometry = checked.keccak_link_geometry().unwrap();
    let mut router =
        read_router::<_, RecordedTranscript>(&checked, &header, None, &geometry).unwrap();
    router.read_cycles(&checked).unwrap()
}

fn reject_host_change(port: bool) {
    let ((prepared, proof), items) = wire::capture(bigint_gate_fixture);
    let cycle = cycles(&prepared, &proof);
    assert_eq!(cycle.bigint.len(), 1);
    let record = &cycle.bigint[0];
    let round = wire::ranges(&items, "memory.bytecode", "fields")
        .last()
        .unwrap()
        .start;
    // Public bytecode sends its address, the class indicators, then the port fields.
    let exit = wire::ranges(&items, "memory.bytecode", "output")
        .nth(1 + if port { record.read_count() } else { 0 })
        .unwrap()
        .start;
    check(&prepared, &proof).unwrap();
    for at in [round, exit] {
        let mut changed = proof.clone();
        changed[at] ^= 1;
        assert!(check(&prepared, &changed).is_err());
    }
}

// keep: (e) both the hosted record message and the bigint class exit are bound
#[test]
fn hosted_bigint_record_rejects_changed_round_and_exit() {
    reject_host_change(false);
}

// keep: (e) both the Bytecode port message and the sent port field are bound
#[test]
fn hosted_ports_reject_changed_round_and_exit() {
    reject_host_change(true);
}

fn bigint_gate_fixture() -> (Prepared, Vec<u8>) {
    let prepared = bigint_gate_inputs();
    let proof = prove(&prepared);
    (prepared, proof)
}

// keep: (d) Pin the public M + Xbigint proof with both record families live.
#[test]
fn bigint_fixture_proves_with_m() {
    let prepared = bigint_with_m_gate_inputs();
    let proof = prove(&prepared);
    assert_eq!(header(&prepared, &proof).counts().unwrap().counts[0], 1);
    assert_eq!(
        header(&prepared, &proof).counts().unwrap().integer_counts[MOpcode::MUL as usize],
        1
    );
    assert_eq!(cycles(&prepared, &proof).values.ports.flags.len(), 0);
    assert!(prepared.preprocessing.verifier().program().key().is_none());

    check(&prepared, &proof).unwrap();
    assert_eq!(
        hex::encode(Sha256::digest(&proof)),
        "42ca1a754f9c55c1c852edffb044daf95b571a84112a40de267a3eadde056b1b"
    );
}

// keep: (c) Xbigint registration and the sparse prologue have distinct squeeze phases.
#[test]
fn bigint_registration_precedes_the_sparse_prologue() {
    use binary_jolt_verifier::bitz::sparse::PROLOGUE_TAG;
    use binary_jolt_verifier::test_utils::grind_audit::record;
    use binary_jolt_verifier::transcript::RecordedTranscript;
    use jolt_transcript::{BytesMsg, Encoding, TranscriptEvent, WORD_BYTES};

    let configuration = fixture::configuration(false).with(Addon::M);
    let admission = fixture_admission(configuration, ProgramMode::Public);
    let mulw = binary_word(0x3b, 1, 0, 7, 5, 6);
    let prepared = fixture::trace_configured_calls_with_m(
        7,
        &[Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0]); 3],
        configuration,
        MBlock::Run(&[mulw]),
        &admission,
    );
    let key = prepared.preprocessing.verifier();
    let (proof, _, prover) = recorded(&prepared);
    let verifier: RecordedTranscript =
        replay_bytes(request(&prepared, &proof, ByteAdmission::Execution)).unwrap();
    let tag = BytesMsg(PROLOGUE_TAG).encode();
    let prologue = |transcript: &RecordedTranscript| {
        let tags = transcript
            .events()
            .iter()
            .enumerate()
            .filter_map(|(index, event)| {
                matches!(event, TranscriptEvent::Absorb(bytes) if bytes.as_slice() == tag.as_ref())
                    .then_some(index)
            })
            .collect::<Vec<_>>();
        assert_eq!(tags.len(), 1);
        tags[0]
    };
    let start = prologue(&verifier);
    assert_eq!(prologue(&prover), start);
    let spartan = verifier
        .grinds()
        .iter()
        .find(|g| g.event > start + 1 && g.bits != 0)
        .unwrap()
        .event;
    let draws = verifier.draws();
    let prefix = draws.partition_point(|draw| draw.event < start);
    assert_eq!(draws[prefix - 1].event + 1, start);
    assert!(draws[prefix - 1]
        .caller
        .file()
        .ends_with("bitz/bridge/bigint.rs"));
    let prologue_draws = &draws[prefix..draws.partition_point(|draw| draw.event < spartan)];
    assert!(prologue_draws.iter().any(|draw| draw.fields == 6));
    assert!(prologue_draws
        .iter()
        .all(|draw| draw.caller.file().ends_with("bitz/sparse.rs")));
    let grind = verifier
        .grinds()
        .iter()
        .find(|grind| grind.event == start + 1)
        .unwrap();
    assert_eq!(grind.bits, 3);
    assert!(matches!(
        &verifier.events()[start + 1..spartan],
        [TranscriptEvent::Absorb(nonce), TranscriptEvent::Squeeze(WORD_BYTES), draws @ ..]
            if nonce.len() == WORD_BYTES
                && draws.iter().all(|event| matches!(event, TranscriptEvent::Challenges(_)))
    ));
    assert_eq!(
        &prover.events()[start..spartan],
        &verifier.events()[start..spartan]
    );
    let phases = record(key, &prepared.statement, &proof).unwrap();
    let names = phases.iter().map(|phase| phase.name).collect::<Vec<_>>();
    assert!(names
        .windows(3)
        .any(|phase| phase == ["BigintRegistration", "BigintGather", "BitzSparse"]));
}

// keep: (d) the pure Xbigint wire carries the hosted auxiliary endpoint and authenticates its root.
#[test]
fn pure_bigint_auxiliary_root_roundtrips() {
    use binary_jolt_verifier::bitz::{piop::BigintCounts, plan::plan_bigint_records};

    let (count, log_t) = (0..=19)
        .map(|exponent| (1u64 << exponent, (exponent + 3).max(6)))
        .find(|&(count, log_t)| {
            let mut bigint = BigintCounts::default();
            bigint[0] = count;
            plan_bigint_records(&Default::default(), &bigint, log_t)
                .unwrap()
                .is_some_and(|plan| plan.schedule.aux.is_some())
        })
        .unwrap();
    let admission = admission(false);
    let prepared = fixture::trace_repeated_call(
        log_t,
        Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0]),
        count,
        &admission,
    );
    let key = prepared.preprocessing.verifier();
    let proof = prove(&prepared);
    let header = header(&prepared, &proof);
    let counts = header.counts().unwrap();
    assert_eq!(counts.counts[0], count);
    assert!(counts.integer_counts.iter().all(|&count| count == 0));
    let reads = wire::check(&proof, key, &prepared.statement);
    assert!(reads.section_start(ReadSection::AuxiliaryOpening).is_some());
}

fn arithmetic(items: &[Item]) -> Range<usize> {
    let start = items
        .iter()
        .rfind(|item| matches!(item.label, "trace.commitment" | "trace.commitment.samples"))
        .unwrap()
        .range
        .end;
    let end = items
        .iter()
        .find(|item| matches!(item.label, "spartan.f2" | "spartan.outer"))
        .unwrap()
        .range
        .start;
    start..end
}

// keep: (e) a second arithmetic transcript cannot precede the outer proof
#[test]
fn bigint_fixture_rejects_both_arithmetic_sidecars() {
    let integer = default_gate_fixture();
    let (other, other_items) = wire::capture(|| prove(&integer));
    let prepared = bigint_with_m_gate_inputs();
    let (mut proof, items) = wire::capture(|| prove(&prepared));
    let at = arithmetic(&items).end;
    let extra = &other[arithmetic(&other_items)];
    assert_ne!(extra.len(), 0);
    drop(proof.splice(at..at, extra.iter().copied()));
    assert!(check(&prepared, &proof).is_err());
}

// keep: (b) The joint M and Xbigint route exports shared Keccak nonce order and arithmetic work.
#[test]
fn bigint_fixture_proves_all_256_bit_classes_with_m_and_keccak() {
    let configuration = fixture::configuration(true).with(Addon::M);
    let admission = fixture_admission(configuration, ProgramMode::Public);
    let mut calls = vec![Call::Keccak];
    for slot in 0..5 {
        calls.extend([
            Call::MulMod(slot, [u64::MAX; 4], [u64::MAX; 4]),
            Call::InvMod(slot, [2, 0, 0, 0]),
        ]);
    }
    let prepared = fixture::trace_configured_calls(8, &calls, configuration, &admission);
    let expected_output = [
        0x9e10_460b_6c3e_7ea4_u64,
        0xcbc0_b548_b438_e546,
        0xdc28_22db_40c0_ac2e,
        0x1832_2739_7098_d014,
        91,
    ]
    .map(u64::to_le_bytes);
    assert_eq!(
        prepared.statement.device.outputs,
        expected_output.as_flattened()
    );

    let proof = prove(&prepared);
    assert_eq!(header(&prepared, &proof).counts().unwrap().counts, [1; 10]);
    assert_eq!(
        header(&prepared, &proof).counts().unwrap().integer_counts,
        MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL))
    );
    let cycle = cycles(&prepared, &proof);
    assert_eq!(cycle.values.ports.flags.len(), 1);
    assert_eq!(cycle.values.ports.classes.len(), 10);
    assert!(wire::check(
        &proof,
        prepared.preprocessing.verifier(),
        &prepared.statement
    )
    .section_start(ReadSection::Keccak)
    .is_some());

    check(&prepared, &proof).unwrap();
    check_shared_tick_grinding_census(&prepared, &proof, true);
}

// keep: (a) the guest binds all four families in both program modes
#[test]
fn bigint_with_m_keccak_and_gf128_proves_in_both_program_modes() {
    let configuration = fixture::configuration(true)
        .with(Addon::M)
        .with(Addon::Xgf128);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 32,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let layout = MemoryLayout::try_new(&memory).unwrap();
    let output = i32::try_from(RAM_START_ADDRESS - layout.output_start).unwrap();
    let words = [
        asm::auipc(20, 0),
        asm::addi(13, 20, -output),
        asm::auipc(10, 1),
        asm::addi(10, 10, -8),
        asm::addi(11, 10, 64),
        asm::addi(12, 10, 128),
        asm::addi(2, 0, 2),
        asm::addi(4, 0, 7),
        asm::sd(10, 2, 0),
        asm::sd(11, 4, 0),
        BigintFlavour::from_slot(0, false).unwrap().word(),
        asm::ld(7, 12, 0),
        asm::sd(13, 7, 0),
        asm::addi(10, 10, 192),
        asm::addi(11, 10, 32),
        KeccakCall::Sha3_256_64.word(),
        asm::ld(7, 12, 0),
        asm::sd(13, 7, 8),
        asm::addi(2, 0, 3),
        asm::addi(4, 0, 5),
        binary_word(0xb, 0x60, 0, 8, 2, 4),
        asm::sd(13, 8, 16),
        asm::addi(2, 0, 7),
        asm::addi(4, 0, 13),
        binary_word(0x33, 1, 0, 7, 2, 4),
        asm::sd(13, 7, 24),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let expected = [14_u64, 0x7e55_cc6f_aba1_0f07, 15, 91].map(u64::to_le_bytes);
    for mode in MODES {
        let admission = fixture_admission(configuration, mode);
        let prepared = prepare_elf_configured_with_scheme::<WhirBits>(
            &elf,
            configuration,
            mode,
            &[],
            (),
            memory,
            Some(8),
            &admission,
        );
        assert_eq!(prepared.statement.device.outputs, expected.as_flattened());
        let proof = prove(&prepared);
        let cycle = cycles(&prepared, &proof);
        assert!(cycle.values.advice.is_some());
        assert!(cycle.output.reflected.is_some());
        assert_ne!(cycle.values.ports.flags.len(), 0);
        assert!(cycle.bigint_values.is_some());
        assert_eq!(
            header(&prepared, &proof).counts().unwrap().integer_counts[MOpcode::MUL as usize],
            1
        );

        check(&prepared, &proof).unwrap();
    }
}

// keep: (d) an empty population omits the arithmetic payload
#[test]
fn bigint_slice_empty_population_keeps_the_registered_grammar() {
    let admission = admission(false);
    let prepared = fixture::trace(4, &admission);
    let (proof, items) = wire::capture(|| prove(&prepared));
    assert!(header(&prepared, &proof)
        .counts()
        .unwrap()
        .counts
        .iter()
        .all(|&n| n == 0));
    assert!(arithmetic(&items).is_empty());
    check(&prepared, &proof).unwrap();
}

// keep: (e) an extra split field displaces the next scheduled message
#[test]
fn bigint_slice_rejects_trailing_split_value() {
    let admission = admission(false);
    let prepared = single_call(&admission);
    let (mut proof, items) = wire::capture(|| prove(&prepared));
    let end = items
        .iter()
        .find(|item| item.label == "bitz.splits")
        .unwrap()
        .range
        .end;
    drop(proof.splice(end..end, [0; 16]));
    assert!(check(&prepared, &proof).is_err());
}

fn single_call(admission: &Admission) -> Prepared {
    fixture::trace_calls(
        5,
        &[Call::MulMod(0, [2, 0, 0, 0], [7, 0, 0, 0])],
        false,
        admission,
    )
}

// keep: (e) excessive class counts fail both header admission and full verification
#[test]
fn bigint_slice_header_and_verifier_reject_excess_records() {
    let admission = admission(false);
    let prepared = single_call(&admission);
    let mut bytes = prove(&prepared);
    let too_many = (1_u32 << 18) + 1;
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let block = RecordBlock::read(
        &bytes,
        REGISTERED_PREFIX_BYTES + 2,
        header(&prepared, &bytes).records(),
    );
    let id = RecordType::Bigint(flavour).id();
    let field = block.count(id).unwrap();
    bytes[block.capacity(id).unwrap()].copy_from_slice(&too_many.to_le_bytes());
    assert_eq!(&bytes[field.clone()], &1_u32.to_le_bytes());
    bytes[field].copy_from_slice(&too_many.to_le_bytes());
    for result in [
        check(&prepared, &bytes),
        inspect(
            &bytes,
            prepared.preprocessing.verifier(),
            &prepared.statement,
        )
        .map(drop),
    ] {
        assert!(matches!(
            result,
            Err(BinaryJoltVerifierError::Descriptor(
                DomainError::Declarations
            ))
        ));
    }
}

// keep: (e) a live class requires arithmetic and an empty class must omit it
#[test]
fn bigint_slice_requires_arithmetic_exactly_when_live() {
    let admission = admission(false);
    let prepared = single_call(&admission);
    let empty_trace = fixture::trace(5, &admission);
    let (mut live, items) = wire::capture(|| prove(&prepared));
    let (mut empty, empty_items) = wire::capture(|| prove(&empty_trace));
    assert!(check(&prepared, &live[..live.len() - 1]).is_err());
    check(&empty_trace, &empty).unwrap();
    let counts = header(&empty_trace, &empty).counts().unwrap().counts;
    assert!(counts.iter().all(|&count| count == 0));
    assert!(check(&empty_trace, &[empty.as_slice(), &[0; 16]].concat()).is_err());
    let source = arithmetic(&items);
    let target = arithmetic(&empty_items);
    assert!(!source.is_empty());
    assert!(target.is_empty());
    drop(empty.splice(target, live.drain(source)));
    assert!(check(&prepared, &live).is_err());
    assert!(check(&empty_trace, &empty).is_err());
}

// keep: (e) a singleton Xbigint proof round-trips and rejects a wrong hosted scalar
#[test]
fn bigint_slice_one_record_admits_omega_counts_and_checks_coverage() {
    let admission = admission(false);
    let prepared = single_call(&admission);
    let (mut proof, items) = wire::capture(|| prove(&prepared));
    let checked = checked(&prepared, &proof);
    assert!(checked.families().has_bigint_records());
    assert_eq!(checked.port_families().families().len(), 1);
    // The leaf schedule compiles within the term cap; its per-offset inventory and weights
    // are checked against independent evaluation in the verifier's compiler tests.
    assert!(checked.bigint_leaf_terms().unwrap().is_some());

    let native = header(&prepared, &proof);
    let result = CheckedInputs::of_record_header(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        TraceExponent::literal::<3>(),
        native.log_K_ram(),
        with_mulmod_count(&native, 9),
        native.final_pc(),
        false,
    );
    assert!(matches!(
        result,
        Err(BinaryJoltVerifierError::InvalidHeader(
            DomainError::Resource("live cycles")
        ))
    ));

    check(&prepared, &proof).unwrap();
    let at = wire::ranges(&items, "memory.bytecode", "output")
        .nth(1)
        .unwrap()
        .start;
    let mut altered = proof.clone();
    altered[at] ^= 1;
    assert!(matches!(
        check(&prepared, &altered),
        Err(BinaryJoltVerifierError::Batch {
            batch: "memory.bytecode",
            ..
        })
    ));
    let outputs = wire::ranges(&items, "router.cycles", "output").collect::<Vec<_>>();
    let coverage = cycles(&prepared, &proof).bigint_values.unwrap().coverage;
    let field = &outputs[outputs.len() - coverage.len()];
    assert_eq!(wire::values(&proof, field.clone()), [coverage[0]]);
    proof[field.start] ^= 1;
    assert!(check(&prepared, &proof).is_err());
}

// keep: (b) The Xbigint-only route exports shared Keccak nonce order and arithmetic work.
#[test]
fn bigint_slice_shared_tick_grinding_census_matches_verifier() {
    let admission = admission(true);
    let mul = Call::MulMod(0, [2, 0, 0, 0], [7, 0, 0, 0]);
    let prepared =
        fixture::trace_calls(7, &[mul, Call::Keccak, mul, Call::Keccak], true, &admission);
    let proof = prove(&prepared);
    check_shared_tick_grinding_census(&prepared, &proof, false);
}

fn check_shared_tick_grinding_census(prepared: &Prepared, proof: &[u8], has_m: bool) {
    use binary_jolt_planner::grinding_census;
    use binary_jolt_verifier::grinding::{BitzSite, FrontEndSite, PhaseSite, RowSite};

    let native = header(prepared, proof);
    let checked = CheckedInputs::of_record_header(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        TraceExponent::literal::<15>(),
        native.log_K_ram(),
        with_mulmod_count(&native, 1 << 14),
        native.final_pc(),
        false,
    )
    .unwrap();
    assert_eq!(checked.families().integer_placement().is_some(), has_m);
    let table = PhaseTable::for_checked(&checked).unwrap();
    for phase in [PhaseSite::KeccakLow, PhaseSite::BigintRegistration] {
        assert!(table
            .nonce_sites()
            .any(|(site, _)| site == FrontEndSite::Phase(phase)));
    }
    let parameters = ParameterSet::trace(native.parameter_set()).unwrap();
    super::grind_audit::check_front_census(&checked, &table, parameters);
    let census =
        grinding_census(checked.families(), checked.static_geometry(), parameters).unwrap();
    for (prefix, select) in [
        (
            "integer.TickRound ",
            (|site| matches!(site, BitzSite::TickRound { .. })) as fn(_) -> _,
        ),
        ("integer.ExponentChild ", |site| {
            matches!(site, BitzSite::ExponentChild { .. })
        }),
        ("integer.AuxiliaryClosing", |site| {
            site == BitzSite::AuxiliaryClosing
        }),
    ] {
        let expected: Vec<_> = table
            .priced_rows()
            .iter()
            .filter_map(|row| match row.site {
                RowSite::Bitz(site) if select(site) => Some((
                    format!("integer.{site:?}"),
                    u64::from(row.realize(None).unwrap().applied_bits),
                    row.executions as u64,
                )),
                _ => None,
            })
            .collect();
        assert!(!expected.is_empty(), "{prefix}");
        let actual: Vec<_> = census["sites"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| (row["site"].as_str().unwrap(), row))
            .filter(|(name, _)| name.starts_with(prefix))
            .map(|(name, row)| {
                (
                    name.to_owned(),
                    row["bits"].as_u64().unwrap(),
                    row["count"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(actual, expected);
    }
}

// keep: (e) occupied Keccak and Xbigint links bind their own port claims
#[test]
fn bigint_slice_port_link_shape_follows_live_families_on_alternating_trace() {
    let mul = Call::MulMod(0, [2, 0, 0, 0], [7, 0, 0, 0]);
    let keccak = Call::Keccak;
    let alternating = [mul, keccak, mul, keccak];
    let bigint_only = [mul];
    let keccak_only = [keccak];
    let cases: &[(&[Call], usize, usize)] = &[
        (&[], 0, 0),
        (&bigint_only, 1, 0),
        (&keccak_only, 0, 1),
        (&alternating, 2, 2),
    ];
    let admission = admission(true);
    for &(calls, bigints, keccaks) in cases {
        let prepared = fixture::trace_calls(7, calls, true, &admission);
        let (proof, items) = wire::capture(|| prove(&prepared));
        assert_eq!(
            header(&prepared, &proof).counts().unwrap().counts[0],
            bigints as u64
        );
        let cycle = cycles(&prepared, &proof);
        let reads = wire::check(
            &proof,
            prepared.preprocessing.verifier(),
            &prepared.statement,
        );
        assert_eq!(
            reads.section_start(ReadSection::Keccak).is_some(),
            keccaks > 0
        );
        assert_eq!(cycle.bigint_values.is_some(), bigints > 0);
        let values = &cycle.values.ports;
        assert_eq!(values.flags.len(), usize::from(keccaks > 0));
        assert_eq!(values.classes.len(), usize::from(bigints > 0));
        assert_eq!(values.inc_link.is_some(), !calls.is_empty());
        let outputs = wire::ranges(&items, "router.cycles", "output").collect::<Vec<_>>();
        let first = 18
            + usize::from(cycle.values.advice.is_some())
            + usize::from(cycle.values.exit.is_some());
        let mut changed = proof.clone();
        if let Some(inc) = values.inc_link {
            let index = first + values.flags.first().map_or(1, |flag| flag.weights.len());
            let field = outputs[index].clone();
            assert_eq!(wire::values(&proof, field.clone()), [inc]);
            changed[field.start] ^= 1;
            assert!(matches!(
                check(&prepared, &changed),
                Err(BinaryJoltVerifierError::Batch {
                    batch: "router.cycles",
                    ..
                })
            ));
            drop(changed.drain(field));
        } else {
            let end = outputs.last().unwrap().end;
            drop(changed.splice(end..end, [0; 16]));
        }
        assert!(check(&prepared, &changed).is_err());
        let reject = |index: usize, expected| {
            let field = outputs[index].clone();
            assert_eq!(wire::values(&proof, field.clone()), [expected]);
            let mut changed = proof.clone();
            changed[field.start] ^= 1;
            assert!(check(&prepared, &changed).is_err());
        };
        let mut class = first;
        if let Some(flag) = values.flags.first() {
            class += flag.weights.len() + 2;
            reject(class - 1, flag.count);
        }
        if let Some(link) = values.classes.first() {
            reject(class, link.weight);
        }
    }
}
