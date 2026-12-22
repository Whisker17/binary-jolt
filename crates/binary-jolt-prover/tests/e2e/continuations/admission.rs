//! The builder admits each chunk ahead of its proof; the sealer proves from that admission.
use binary_jolt_arith::{KeccakCall, Variant};
use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;

use super::{keccak::K5, *};
use crate::bitz::support::chunks::Fixture as ChunkFixture;
use crate::keccak_chunks::Fixture as KeccakFixture;

fn build(mut builder: ChunkBuilder<'_, WhirBits>, facts: &[CycleFacts]) -> Vec<ChunkWitness> {
    let mut chunks: Vec<_> = facts
        .iter()
        .filter_map(|&fact| builder.push(fact).unwrap())
        .collect();
    chunks.push(builder.finish().unwrap());
    assert!(chunks.len() > 1);
    chunks
}

/// The chunks that a prover's builder admits for its sealer.
fn admit(builder: ChunkBuilder<'_, WhirBits>, facts: &[CycleFacts]) -> Vec<ChunkWitness> {
    let prover = builder.into_prover(backend());
    let (builder, _) = prover.with_validated_trace(facts).unwrap().into_parts();
    build(builder, facts)
}

fn keccak_builder(fixture: &KeccakFixture) -> ChunkBuilder<'_, WhirBits> {
    let (p, s) = (&fixture.preprocessing, &fixture.statement);
    let mut builder = builder(p, s, fixture.log_t, None).unwrap();
    builder.queue_port_calls(&fixture.ports).unwrap();
    builder
}

/// Compares admitted chunks with native ones and their proofs byte for byte.
/// Returns how many chunks admission recoded.
fn assert_admission_matches_native<'a>(
    p: &Preprocessing,
    facts: &[CycleFacts],
    builder: impl Fn() -> ChunkBuilder<'a, WhirBits>,
) -> usize {
    let sealer = || builder().into_prover(backend()).into_parts().1;
    let (mut cpu_sealer, mut sealer) = (sealer(), sealer());
    let native = build(builder().with_validated_trace(facts).unwrap(), facts);
    let admitted = admit(builder(), facts);
    assert_eq!(native.len(), admitted.len());
    let mut recoded = 0;
    for (native, chunk) in native.into_iter().zip(admitted) {
        assert_eq!(chunk.statement, native.statement);
        let original = native.witness.layout().clone();
        let native_bits = Arc::clone(native.witness.bits());
        let cpu = cpu_sealer.prove(native).unwrap();
        let checked =
            inspect_checked(&cpu.chunk.proof, p.verifier(), &cpu.chunk.statement).unwrap();
        let layout = chunk.witness.layout();
        assert_eq!(layout, checked.layout());
        if let Some(from) = chunk.admission.as_ref().unwrap().recoded_from() {
            recoded += 1;
            assert_eq!(from, &original);
            let rows = chunk.witness.bits();
            assert_eq!(rows.len(), 1 << checked.log_T());
            for (row, built) in rows.iter().zip(native_bits.iter()) {
                assert_eq!(layout.bytecode_index(row), original.bytecode_index(built));
                assert_eq!(layout.ram_index(row), original.ram_index(built));
                assert_eq!(layout.inc(row), original.inc(built));
            }
        } else {
            assert_eq!(chunk.witness.bits(), &native_bits);
        }
        let sealed = sealer.prove(chunk).unwrap();
        assert_eq!(sealed.chunk.proof, cpu.chunk.proof);
        let block = cpu.chunk.statement.continuation.as_ref().unwrap();
        let bytes = |certificate: SnapshotCertificate| {
            let n = block.snapshot_in().unwrap().n();
            certificate.to_bytes(n).unwrap()
        };
        assert_eq!(
            sealed.certificate.map(bytes),
            cpu.certificate.map(bytes),
            "CPU and producer sealers emitted different certificates"
        );
    }
    recoded
}

// keep: (d) producer admission proves at the recoded layout without changing the native bytes
#[test]
fn producer_admission_preserves_native_chunk_bytes() {
    let gf = Configuration::RV64I.with(Addon::Xgf128);
    // Eight FMUL128 calls per loop fill the product and pointer columns.
    // At log K_ram = 10 they require a different read-address split.
    let mut words = vec![
        asm::addi(6, 0, -1),
        asm::addi(7, 0, 3),
        asm::addi(14, 0, 5),
        asm::addi(15, 0, 2),
        asm::addi(9, 0, 420),
    ];
    words.extend([0xc0e3_050b; 8]);
    words.extend([
        asm::addi(9, 9, -1),
        asm::bne(9, 0, -36),
        asm::jolt_success(),
    ]);
    let mode = ProgramMode::Public;
    let admission = Admission::chunk_fixture::<WhirBits>(gf, mode);
    let fixture = ChunkFixture::with_row(&words, mode, 10, admission.selected_row());
    let (p, facts) = (&fixture.preprocessing, &fixture.facts);
    let build = || builder(p, &fixture.statement, fixture.log_t, Some(&[10; 5])).unwrap();
    assert!(assert_admission_matches_native(p, facts, build) > 0);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let fixture = KeccakFixture::compiled(K5, 7, mode);
        let (p, facts) = (&fixture.preprocessing, &fixture.facts);
        let _ = assert_admission_matches_native(p, facts, || keccak_builder(&fixture));
    }
}

// keep: (e) a supplied port old value must agree with the traced RAM
#[test]
fn supplied_keccak_port_with_wrong_old_word_is_refused() {
    let fixture = KeccakFixture::literal(65, KeccakCall::KeccakF);
    let mut ports = fixture.ports.clone();
    ports[0].ports[0].pre_words[0] ^= 1;
    let builder = builder(
        &fixture.preprocessing,
        &fixture.statement,
        fixture.log_t,
        None,
    )
    .unwrap();
    assert!(matches!(
        builder.with_validated_trace_and_ports(&fixture.facts, &ports, &[]),
        Err(ChunkingError::PortEvent { cycle }) if cycle == ports[0].cycle
    ));
}

/// Proves `witness` as chunk `index` through its stored admission, then freshly.
fn stored_and_fresh(
    p: &Preprocessing,
    execution: &Statement,
    chunks: Vec<ChunkWitness>,
    index: usize,
    witness: &BinaryJoltWitness,
) -> [Result<Vec<u8>, String>; 2] {
    let statement = chunks[index].statement.clone();
    let fresh = prove(p, &statement, witness, backend()).map_err(|error| format!("{error:?}"));
    let log_t = witness.trace_exponent().unwrap();
    let (_, mut sealer) = builder(p, execution, log_t, None)
        .unwrap()
        .into_prover(backend())
        .into_parts();
    let mut chunks = chunks.into_iter();
    for chunk in chunks.by_ref().take(index) {
        let _ = sealer.prove(chunk).unwrap();
    }
    let mut chunk = chunks.next().unwrap();
    chunk.witness = witness.clone();
    let stored = sealer
        .prove(chunk)
        .map(|sealed| sealed.chunk.proof)
        .map_err(|error| match error {
            ChunkingError::Prover(error) => format!("{error:?}"),
            error => format!("{error:?}"),
        });
    [stored, fresh]
}

// keep: (e) the sealer rejects invalid input state and missing Keccak records
#[test]
fn stored_admission_rejects_rebuilt_and_replaced_witnesses() {
    let fixture = KeccakFixture::literal(65, KeccakCall::KeccakF);
    let p = &fixture.preprocessing;
    let admitted = || admit(keccak_builder(&fixture), &fixture.facts);
    let chunks = admitted();
    let rebuild = |witness: &BinaryJoltWitness, registers: Vec<u64>, ram: Vec<(u64, u64)>| {
        let mut rebuilt = BinaryJoltWitness::from_bits_with_registers(
            witness.layout().clone(),
            p.shared_bytecode().clone(),
            Arc::clone(witness.bits()),
            ram,
            witness.final_pc(),
            registers,
        )
        .unwrap();
        rebuilt.replace_integer_records_for_test(Arc::clone(witness.integer_records().unwrap()));
        rebuilt
    };
    let boundary = |witness: &BinaryJoltWitness| {
        (
            witness.initial_registers().to_vec(),
            witness.initial_ram().to_vec(),
        )
    };
    let witness = &chunks[0].witness;
    let (registers, ram) = boundary(witness);
    let (mut wrong_registers, mut wrong_ram) = boundary(witness);
    *wrong_registers.last_mut().unwrap() ^= 1;
    wrong_ram.first_mut().unwrap().1 ^= 1;
    for (registers, ram, expected) in [
        (
            wrong_registers,
            ram,
            BinaryJoltProverError::InitialRegisters,
        ),
        (
            registers,
            wrong_ram,
            BinaryJoltProverError::InitialRamMismatch,
        ),
    ] {
        let rebuilt = rebuild(witness, registers, ram);
        let expected = Err(format!("{expected:?}"));
        assert_eq!(
            stored_and_fresh(p, &fixture.statement, admitted(), 0, &rebuilt),
            [expected.clone(), expected]
        );
    }
    // The same witness without its Keccak records.
    let advice = p
        .bytecode()
        .configuration()
        .selector(Variant::ADVICE)
        .unwrap();
    let index = chunks
        .iter()
        .position(|chunk| chunk.witness.variant_cycles()[advice] != 0)
        .unwrap();
    let (registers, ram) = boundary(&chunks[index].witness);
    let replaced = rebuild(&chunks[index].witness, registers, ram);
    let results = stored_and_fresh(p, &fixture.statement, admitted(), index, &replaced);
    assert!(results.iter().all(Result::is_err));
}

// keep: (c) stored chunks prove the same bytes as fresh proving under each descriptor row
#[test]
fn stored_chunks_match_fresh_proving_under_each_descriptor_row() {
    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let fixture = Fixture::new(configuration, ProgramMode::Public, 10, 3);
    let p = &fixture.preprocessing;
    let mut fields = p.verifier().admission().selected_row().fields().clone();
    fields.sizes.trace_bits = 1 << fixture.log_t.get();
    let alternate = RegistrationDescriptor::new(fields).unwrap();
    assert_ne!(Some(alternate.digest()), p.descriptor_digest());
    let other = Preprocessing::new_descriptor(
        p.bytecode().clone(),
        p.image(),
        MachineConfig::default(),
        (),
        alternate.digest(),
        &Admission::admit(*p.verifier().admission().policy(), &alternate.encode()).unwrap(),
        p.program().metadata().entry_pc,
    )
    .unwrap();
    let [original, changed] = [p, &other].map(|p| {
        let chunks = admit(fixture.builder(), &fixture.facts);
        let witness = chunks[0].witness.clone();
        let [stored, fresh] = stored_and_fresh(p, &fixture.statement, chunks, 0, &witness);
        assert_eq!(stored, fresh);
        fresh.unwrap()
    });
    assert_ne!(original, changed);
}
