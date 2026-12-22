#![expect(
    clippy::print_stdout,
    reason = "the byte gate emits route digests and fixture failures fail the test"
)]
use super::super::{
    binary_fixture::{binary_word, guest_words},
    certify,
    keccak_fixture::{literal_guest_with_prelude, prepare_with_scheme, Prepared},
};
use super::{audit_whir, capture, prove_registered, reject_wrong_phase_nonces};
use crate::{asm, continuations::Fixture};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{straddle::Family, Addon, Configuration, SHEET_COLUMNS};
use binary_jolt_isa::{KeccakCall, PortCall};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::bitz::proof::IntegerProof;
use binary_jolt_verifier::proof::{
    inspect, inspect_checked,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    bitz::bridge::certificate::PointerCertificate,
    continuation::Role,
    format::ProofKind,
    grinding::{FrontEndSite, PhaseSite, PhaseTable},
    join::{compose, ChunkProof, ExecutionStatement, FlatDecoded, NoObserver},
    program::ProgramMode,
    stages::memory::read::RamPortPlan,
    transcript::Identity,
    verifier::{verify, Chunk, VerifyRequest},
    whir::{params::ParameterSet, WhirBits},
};
use jolt_field::{One, F128};
use sha2::{Digest, Sha256};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const ZICCLSM: Configuration = Configuration::RV64I.with(Addon::Zicclsm);
const RV64IM: Configuration = Configuration::RV64I.with(Addon::M);
const MODE: ProgramMode = ProgramMode::Committed;

fn pin(route: &str, hash: Sha256, expected: &str) {
    let digest = hex::encode(hash.finalize());
    println!("{route} {digest}");
    assert_eq!(digest, expected, "{route}");
}

fn single(
    route: &'static str,
    elf: &[u8],
    configuration: Configuration,
    kind: ProofKind,
    log_t: Option<u8>,
    expected_digest: &str,
) -> (Prepared<WhirBits>, Vec<u8>, Vec<Item>) {
    let row = rows::fixture(configuration, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let fixture =
        prepare_with_scheme::<WhirBits>(elf, configuration, MODE, &[], log_t, (), &admission);
    let p = fixture.preprocessing.verifier();
    let (proof, log) =
        capture(|| prove_registered(&fixture.preprocessing, &fixture.statement, &fixture.witness));
    assert_eq!(
        inspect(&proof, p, &fixture.statement).unwrap().exponents(),
        fixture.exponents
    );
    assert_eq!(p.descriptor_digest(), Some(row.digest()));
    assert_eq!(ProofKind::inspect(&proof).unwrap().0, kind);
    audit_whir(route, p, &fixture.statement, &proof).unwrap();
    let mut hash = Sha256::new();
    hash.update(&proof);
    println!("{route} proof length {}", proof.len());
    pin(route, hash, expected_digest);
    (fixture, proof, log)
}

pub(crate) fn route_7_zicclsm() {
    let elf = build_elf64(&guest_words(ZICCLSM), &[], StrtabOrder::GnuLd);
    drop(single(
        "route_7_zicclsm",
        &elf,
        ZICCLSM,
        ProofKind::RegisteredNative,
        None,
        "b199155462ce40cf87f6e62a4f7dbfe0dd2f1f15c7faf38c6ee8f4b230ae8465",
    ));
}

pub(crate) fn route_8_rv64im() {
    let elf = build_elf64(&guest_words(RV64IM), &[], StrtabOrder::GnuLd);
    drop(single(
        "route_8_rv64im",
        &elf,
        RV64IM,
        ProofKind::Integer,
        None,
        "45ef158d602fde3b898121a2e59608ecd401892bf72c55193bc625dbf81478f7",
    ));
}

pub(crate) fn exempt_m_round_trip() {
    let mul = binary_word(0x33, 1, 0, 10, 2, 4);
    let elf = build_elf64(&[mul, mul, asm::jolt_success()], &[], StrtabOrder::GnuLd);
    let row = rows::fixture(RV64IM, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let fixture = prepare_with_scheme::<WhirBits>(&elf, RV64IM, MODE, &[], Some(1), (), &admission);
    let p = fixture.preprocessing.verifier();
    let statement = &fixture.statement;
    let (proof, log) =
        capture(|| prove_registered(&fixture.preprocessing, &fixture.statement, &fixture.witness));
    let verify_bytes = |bytes: &[u8]| {
        verify(VerifyRequest::bytes(
            p,
            statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    let reads = ProofReads::capture(|| verify_bytes(&proof)).unwrap();
    reads
        .replay(&proof, || Ok(inspect(&proof, p, statement)?.body_offset()))
        .unwrap();
    let checked = inspect_checked(&proof, p, statement).unwrap();
    let placement = checked.families().integer_placement().unwrap();
    assert_eq!(placement.pointer().unwrap().widths(), &[1]);
    let count = PointerCertificate::planned_read_count(placement);
    assert_eq!(count, 2);
    let outputs = log
        .iter()
        .filter(|i| i.label == "memory.bytecode" && i.kind == "output")
        .skip(1 + SHEET_COLUMNS)
        .collect::<Vec<_>>();
    assert_eq!(outputs.len(), 2);
    assert!(outputs.iter().all(|item| item.range.len() == 16));
    let table = PhaseTable::for_checked(&checked).unwrap();
    let start = log
        .iter()
        .find(|i| i.label == "spartan.f2" || i.label == "spartan.outer")
        .unwrap()
        .range
        .start;
    let end = reads.section_start(ReadSection::MainOpening).unwrap();
    let front = reads
        .nonce_offsets()
        .filter(|(at, _)| (start..end).contains(at))
        .filter(|(at, _)| {
            !log.iter()
                .any(|item| item.range.contains(at) && item.label.starts_with("bitz."))
        })
        .map(|(_, bits)| bits);
    assert!(front.eq(table.nonce_bits()));
    println!(
        "exempt M: {} bytes, 2 pointer fields, {} front-end nonce bytes",
        proof.len(),
        table.nonce_sites().count() * 8
    );
    audit_whir("exempt_m", p, statement, &proof).unwrap();

    // keep: (e) inserting the retired flip before G shifts the remaining proof.
    let g = outputs.last().unwrap().range.start;
    let mut shifted = proof;
    drop(shifted.splice(g..g, F128::one().to_raw().to_le_bytes()));
    assert!(verify_bytes(&shifted).is_err());

    // The standalone arithmetic codec still groups the certificate before the auxiliary tail.
    let _ = crate::integer_proof::with_proof(&[MOpcode::MUL; 2], |integer, context| {
        let placement = context.families().integer_placement().unwrap();
        assert!(
            matches!(integer.coverage.outputs.as_slice(), [fields] if fields.len() == PointerCertificate::planned_read_count(placement))
        );
        let mut payload = integer.encode(context).unwrap();
        assert_eq!(IntegerProof::decode(&payload, context).unwrap(), *integer);
        let tail = integer
            .arithmetic
            .as_ref()
            .unwrap()
            .auxiliary
            .as_ref()
            .map_or(0, |aux| size_of_val(&aux.partials) + aux.opening.len());
        println!("exempt M arithmetic tail {tail} bytes");
        let g = payload.len() - tail - 16;
        drop(payload.splice(g..g, F128::one().to_raw().to_le_bytes()));
        assert!(IntegerProof::decode(&payload, context).is_err());
    });
}

pub(crate) fn route_9_continuation() {
    let route = "route_9_continuation";
    let (fixture, prepared) = Fixture::grinding_gate(2);
    let p = fixture.preprocessing.verifier();
    let mut chunks = Vec::new();
    let mut receipts = Vec::new();
    let mut hash = Sha256::new();
    assert_eq!(prepared.chunks.len(), 2);
    assert_eq!(prepared.snapshots.len(), 1);
    for (chunk, (name, role)) in prepared.chunks.into_iter().zip([
        ("route_9_continuation_first", Role::First),
        ("route_9_continuation_last", Role::Last),
    ]) {
        let statement = chunk.statement;
        assert_eq!(statement.continuation.as_ref().unwrap().role(), role);
        let proof = prove_registered(&fixture.preprocessing, &statement, &chunk.witness);
        assert_eq!(ProofKind::inspect(&proof).unwrap().0, ProofKind::Integer);
        hash.update((proof.len() as u64).to_le_bytes());
        hash.update(&proof);
        receipts.push(
            verify(VerifyRequest::chunk_bytes(
                p,
                &statement,
                &proof,
                Chunk::default(),
            ))
            .unwrap(),
        );
        audit_whir(name, p, &statement, &proof).unwrap();
        chunks.push(ChunkProof { statement, proof });
    }
    let identity = Identity::from_preprocessing(
        p,
        fixture.preprocessing.registered_parameters().unwrap().id(),
    );
    let certificates = certify(
        prepared.snapshots,
        &receipts,
        identity,
        p.snapshot_key_digest(),
    );
    let execution = ExecutionStatement {
        statement: fixture.statement,
        n_max: 2,
    };
    compose(
        FlatDecoded::new(p, &execution, &chunks, &certificates),
        NoObserver,
    )
    .unwrap();
    pin(
        route,
        hash,
        "f5121d83093a3d8fe40d920361e2a8f05f42d89637257c87a09c4a417a192a15",
    );
}

pub(crate) fn route_10_multi_family() {
    let configuration = ZICCLSM.with(Addon::Xkeccak);
    let elf = literal_guest_with_prelude(
        configuration,
        KeccakCall::KeccakF,
        &[asm::addi(5, 0, 7), asm::sd(10, 5, 7), asm::ld(5, 10, 7)],
    );
    let (fixture, proof, log) = single(
        "route_10_multi_family",
        &elf,
        configuration,
        ProofKind::RegisteredNative,
        Some(9),
        "d5b05fe9de449582f91067a7d0b3eb10d54c4b1da60589e0cd3fd86ffbf1c276",
    );
    assert_eq!(fixture.flavours, [KeccakCall::KeccakF]);
    let p = fixture.preprocessing.verifier();
    let checked = inspect_checked(&proof, p, &fixture.statement).unwrap();
    let partitions = checked.families().keccak_ports();
    assert_eq!(partitions.len(), 1);
    let native = partitions.first().unwrap().shape.native_batch().unwrap();
    assert_eq!((native.m(), native.n(), native.low()), (0, 9, 9));
    let chains = checked.chains().unwrap();
    assert_eq!(
        chains.keccak_shape().unwrap().n_log(),
        usize::from(native.n())
    );
    assert!(!chains.has_shared_ticks());
    let keccak = RamPortPlan::family(PortCall::Keccak(KeccakCall::KeccakF));
    let load = Family::StraddleLoad.ram_port_id();
    let store = Family::StraddleStore.ram_port_id();
    assert_eq!(checked.port_plan().fields(true).read(), 5);
    assert!(checked
        .port_plan()
        .accessors()
        .map(|family| family.id)
        .eq([keccak, load, store]));
    assert!(checked
        .port_plan()
        .writers()
        .map(|family| family.id)
        .eq([keccak, store]));

    let table = PhaseTable::for_checked(&checked).unwrap();
    super::check_front_census(
        &checked,
        &table,
        ParameterSet::trace(
            inspect(&proof, p, &fixture.statement)
                .unwrap()
                .parameter_set(),
        )
        .unwrap(),
    );
    for slot in 0..2 {
        assert!(table
            .nonce_sites()
            .any(|(site, _)| site == FrontEndSite::Phase(PhaseSite::StraddleValue(slot))));
    }
    reject_wrong_phase_nonces(p, &fixture.statement, &proof, &table, &log);

    // Each mutation must be refused with the other writer's proof intact.
    let mut outputs = log
        .iter()
        .filter(|i| i.label == "memory.read.wa" && i.kind == "output");
    for writer in [keccak, store] {
        let item = outputs.next().unwrap();
        let mut changed = proof.clone();
        assert_eq!(item.range.len(), 16);
        *changed.get_mut(item.range.start).unwrap() ^= 1;
        assert!(
            verify(VerifyRequest::bytes(
                p,
                &fixture.statement,
                &changed,
                ByteAdmission::Execution,
                Single::default()
            ))
            .is_err(),
            "accepted tampered WA for family {writer}"
        );
    }
    assert!(outputs.next().is_none());
}

pub(crate) fn continuation_middle_replay() {
    let (fixture, prepared) = Fixture::grinding_gate(3);
    let p = fixture.preprocessing.verifier();
    let chunk = prepared
        .chunks
        .into_iter()
        .find(|chunk| {
            chunk
                .statement
                .continuation
                .as_ref()
                .map(|continuation| continuation.role())
                == Some(Role::Middle)
        })
        .unwrap();
    let proof = prove_registered(&fixture.preprocessing, &chunk.statement, &chunk.witness);
    let route = "route_9_continuation_middle";
    audit_whir(route, p, &chunk.statement, &proof).unwrap();
}

pub(crate) fn public_zbc_replay() {
    let configuration = Configuration::RV64I.with(Addon::Zbc);
    let words = guest_words(configuration);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let row = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let fixture = prepare_with_scheme::<WhirBits>(
        &elf,
        configuration,
        ProgramMode::Public,
        &[],
        None,
        (),
        &admission,
    );
    let proof = prove_registered(&fixture.preprocessing, &fixture.statement, &fixture.witness);
    audit_whir(
        "public_zbc",
        fixture.preprocessing.verifier(),
        &fixture.statement,
        &proof,
    )
    .unwrap();
}
