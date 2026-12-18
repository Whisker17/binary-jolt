use binary_jolt_arith::{
    family::capacity::{ladder_k, RecordEntries, RecordEntry, RecordType},
    keccak::{KeccakNative, KeccakPartition},
    KeccakCall,
};
use binary_jolt_prover::{
    plane::WitnessTraceRef,
    prover::family_commitment,
    stages::link::keccak::port_link::{prove_link_shards, PortPartition},
};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    grinding::{PhaseTable, VectorProver, VectorVerifier},
    program::ProgramMode,
    proof::inspect,
    stages::link::keccak::{Proof as KeccakNativeProof, Routing},
    statement::CheckedInputs,
    transcript::{preamble, BinaryJoltTranscript, BinaryJoltVerifierTranscript},
    whir::{params::ParameterSet, WhirBits},
};

use super::{fixture, native_batch, stream_roundtrip, Prepared, XKECCAK};
use crate::{asm, wire};

// keep: (a) real traces round-trip through WHIR with one GKR above the old shard boundary
#[test]
fn k1_native_keccak_roundtrip_and_single_gkr() {
    check_k1_roundtrip(9);
    check_k1_roundtrip(18);
    check_k1_native_gkr_above_shard_boundary();
}

// keep: (a) the full m_K = 20 proof verifies with one GKR under production admission
#[test]
#[ignore = "needs a 64 GB host, run: cargo nextest run --locked -p binary-jolt-prover --features test-utils --test e2e --run-ignored only --no-tests=fail -E 'test(=keccak::scale::k1_full_m20_proof)'"]
fn k1_full_m20_proof() {
    check_k1_roundtrip(20);
}

fn prepare_k1(log_t: u8) -> Prepared<WhirBits> {
    let flavour = KeccakCall::Sha3_256_64;
    // Eight calls per iteration leave room for the loop and the final call.
    // The latter crosses the 2^(n-1) boundary, even under exact sizing.
    let mut prelude = vec![asm::addi(5, 0, 1), asm::slli(5, 5, i32::from(log_t) - 4)];
    prelude.extend([flavour.word(); 8]);
    prelude.extend([asm::addi(5, 5, -1), asm::bne(5, 0, -36)]);
    let row = rows::fixture(XKECCAK, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let fixture = fixture::literal_guest_with_prelude(XKECCAK, flavour, &prelude);
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        &fixture,
        XKECCAK,
        ProgramMode::Public,
        &[],
        Some(log_t),
        (),
        &admission,
    );
    let calls = (1u32 << (log_t - 1)) + 1;
    assert_eq!(prepared.flavours.len(), calls as usize);
    let short = RecordType::Keccak(KeccakPartition::Short);
    let entry = RecordEntry::new(short, ladder_k(2, calls).unwrap(), None).unwrap();
    let profile = RecordEntries::new([entry]).unwrap();
    let batch = KeccakNative::from_entries(&profile).unwrap();
    assert_eq!(batch.n(), log_t);
    assert_eq!(native_batch(&prepared.exponents), batch);
    prepared
}

fn check_k1_roundtrip(log_t: u8) {
    let prepared = prepare_k1(log_t);
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let key = prepared.preprocessing.verifier();
    assert_eq!(
        inspect(&proof, key, &prepared.statement)
            .unwrap()
            .exponents(),
        prepared.exponents
    );
    let reads = stream_roundtrip(&proof, key, &prepared.statement);
    let fields = items
        .iter()
        .filter(|i| {
            matches!(
                i.label,
                "keccak.output_lanes" | "keccak.output_flags" | "keccak.split"
            )
        })
        .map(|i| i.range.len() / 16)
        .sum::<usize>();
    assert_eq!(
        reads.keccak_fields() + fields,
        1_053
            + 24 * usize::from(log_t)
            + 2 * usize::from(KeccakPartition::of(prepared.flavours[0]) == KeccakPartition::Short)
    );
}

fn check_k1_native_gkr_above_shard_boundary() {
    const LOG_T: u8 = 19;
    let prepared = prepare_k1(LOG_T);
    let (exponents, family) = family_commitment(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
    )
    .unwrap();
    assert_eq!(exponents, prepared.exponents);
    assert!(family.is_some());
    let checked = CheckedInputs::of_header(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        prepared.witness.trace_exponent().unwrap(),
        prepared.witness.layout().log_K_ram().try_into().unwrap(),
        &exponents,
        prepared.witness.final_pc(),
    )
    .unwrap();
    let tables = checked.families().keccak_ports();
    let geometries = checked.keccak_link_geometry().unwrap();
    assert_eq!((tables.len(), geometries.len()), (1, 1));
    let shape = &tables[0].shape;
    let geometry = &geometries[0];
    let records = prepared.port_records();
    let events = match prepared.witness.trace() {
        WitnessTraceRef::Narrow(trace) => trace.plane_view(),
        WitnessTraceRef::Wide(trace) => trace.plane_view(),
    }
    .ram_port_events();
    let plan = PhaseTable::for_phases(Routing::native_phases(shape.native_batch().unwrap()))
        .unwrap()
        .planned_phases();
    let parameters = ParameterSet::default().id();
    let mut prover = preamble::<_, BinaryJoltTranscript>(&checked, parameters).unwrap();
    let mut vectors = VectorProver::for_statement(plan.clone());
    let partitions = [PortPartition {
        shape,
        geometry,
        records: &records,
    }];
    let (native, _) = prove_link_shards(&partitions, events, (&mut prover, &mut vectors)).unwrap();
    let nonces = vectors.finish().unwrap();
    check_k1_wrapper_len(&native, LOG_T, shape.partition());
    let mut verifier = preamble::<_, BinaryJoltVerifierTranscript>(&checked, parameters).unwrap();
    let mut vectors = VectorVerifier::planned(nonces, plan);
    drop(
        shape
            .native_routing(geometry, (&mut verifier, &mut vectors))
            .unwrap()
            .verify(&native, (&mut verifier, &mut vectors))
            .unwrap(),
    );
    vectors.finish().unwrap();
}

fn check_k1_wrapper_len(native: &KeccakNativeProof, log_t: u8, partition: KeccakPartition) {
    assert_eq!(
        native.output_lanes.iter().flatten().count()
            + native.output_flags.iter().flatten().count()
            + native.reduction.messages.len()
            + native.split.values().count(),
        1_053 + 24 * usize::from(log_t) + 2 * usize::from(partition == KeccakPartition::Short),
    );
}
