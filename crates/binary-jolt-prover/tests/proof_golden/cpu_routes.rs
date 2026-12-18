use crate::fixtures::golden;
use crate::fixtures::memory_config;
use crate::fixtures::prepared;
use crate::fixtures::INPUT_LOOP;
use crate::fixtures::LARGE_LOOP;
use crate::fixtures::PARALLEL_THREADS;
use crate::fixtures::RECURSION;
use crate::golden_values::INPUT_LOOP_TRANSPARENT;
use crate::golden_values::INPUT_LOOP_TRANSPARENT_PUBLIC;
use crate::golden_values::INPUT_LOOP_WHIR;
use crate::golden_values::INPUT_LOOP_WHIR_PUBLIC;
use crate::golden_values::LARGE_LOOP_TRANSPARENT;
use crate::golden_values::LARGE_LOOP_WHIR;
use crate::golden_values::RECURSION_TRANSPARENT;
use crate::golden_values::RECURSION_WHIR;
use crate::real_programs;
use crate::real_programs::Prepared;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::prove_with_parameters;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::commitment::StaticGeometry;
use binary_jolt_verifier::program::{ProgramMode, ProgramShape};
use binary_jolt_verifier::proof::{inspect, stream::ProofReads};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::{verify, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::ParameterSet;
use binary_jolt_verifier::whir::WhirBits;
use rayon::ThreadPoolBuilder;

pub(crate) fn default_parameter_set_is_pinned() {
    assert_eq!(ParameterSet::default().id(), 5);
}

pub(crate) fn input_loop_whir() {
    golden::<WhirBits>(&INPUT_LOOP, ParameterSet::default(), &INPUT_LOOP_WHIR);
}

// keep: (b) the outer proof configuration selects the committed opening grammar
#[test]
fn rv64i_committed_opening_round_trips_with_crossed_static_geometry() {
    let prepared = prepared::<WhirBits>(&INPUT_LOOP, ProgramMode::Committed);
    let key = prepared.preprocessing.verifier();
    let proof = prove_with_parameters::<WhirBits>(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
        &ParameterSet::default(),
    )
    .unwrap();
    let fixture_shape = key.program().shape();
    let mask63 = Configuration::ALL_ON.with(Addon::Xbigint);
    let crossed_shape = ProgramShape::Committed(
        StaticGeometry::configured(
            mask63,
            INPUT_LOOP.bytecode_exponent + 1,
            INPUT_LOOP.image_exponent,
        )
        .unwrap(),
    );
    assert_ne!(fixture_shape, crossed_shape);
    // The caller's alternate geometry can no longer select an encoding.
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::bytes(
            key,
            &prepared.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    })
    .unwrap();
    reads
        .replay(&proof, || {
            Ok(inspect(&proof, key, &prepared.statement)?.body_offset())
        })
        .unwrap();
}

pub(crate) fn input_loop_transparent() {
    golden::<TransparentBits>(&INPUT_LOOP, (), &INPUT_LOOP_TRANSPARENT);
}

pub(crate) fn input_loop_whir_public() {
    golden::<WhirBits>(
        &INPUT_LOOP,
        ParameterSet::default(),
        &INPUT_LOOP_WHIR_PUBLIC,
    );
}

pub(crate) fn input_loop_transparent_public() {
    golden::<TransparentBits>(&INPUT_LOOP, (), &INPUT_LOOP_TRANSPARENT_PUBLIC);
}

pub(crate) fn recursion_whir() {
    golden::<WhirBits>(&RECURSION, ParameterSet::default(), &RECURSION_WHIR);
}

pub(crate) fn recursion_transparent() {
    golden::<TransparentBits>(&RECURSION, (), &RECURSION_TRANSPARENT);
}

pub(crate) fn large_loop_whir() {
    golden::<WhirBits>(&LARGE_LOOP, ParameterSet::default(), &LARGE_LOOP_WHIR);
}

pub(crate) fn large_loop_transparent() {
    golden::<TransparentBits>(&LARGE_LOOP, (), &LARGE_LOOP_TRANSPARENT);
}

/// Two proofs in flight at once, sharing the program preprocessing and one pool, each give the
/// bytes they give alone. Their inputs differ, so input-dependent contamination from the other
/// proof can change the bytes. The pair runs first, so it starts with a cold route cache.
pub(crate) fn concurrent_proofs_match_their_sequential_proofs() {
    let inputs = [LARGE_LOOP.input, 100_000];
    let [first, second] = inputs.map(|input| {
        real_programs::prepare::<WhirBits>(
            LARGE_LOOP.elf,
            memory_config(),
            DecodeMode::Strict,
            &input.to_le_bytes(),
            ProgramMode::Committed,
            (),
            (),
            &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Committed),
        )
        .unwrap()
    });
    assert_eq!(
        first.statement.device.outputs,
        LARGE_LOOP.output.to_le_bytes()
    );
    assert_ne!(
        first.statement.device.outputs,
        second.statement.device.outputs
    );
    assert!(!first.statement.device.panic && !second.statement.device.panic);
    // Both inputs are proved under the first preprocessing, which is sound only if the program
    // key does not depend on the input.
    assert_eq!(
        first.preprocessing.key().unwrap().digest(),
        second.preprocessing.key().unwrap().digest()
    );
    let preprocessing = &first.preprocessing;
    let pool = ThreadPoolBuilder::new()
        .num_threads(PARALLEL_THREADS)
        .build()
        .unwrap();
    let prove = |prepared: &Prepared<WhirBits>| {
        pool.install(|| {
            prove_with_parameters::<WhirBits>(
                preprocessing,
                &prepared.statement,
                &prepared.witness,
                &BinaryJoltBackend::optimized(),
                &ParameterSet::default(),
            )
            .unwrap()
        })
    };
    let concurrent = std::thread::scope(|scope| {
        [&first, &second]
            .map(|prepared| scope.spawn(move || prove(prepared)))
            .map(|proof| proof.join().unwrap())
    });
    for ((input, prepared), proof) in inputs.into_iter().zip([&first, &second]).zip(&concurrent) {
        assert!(
            *proof == prove(prepared),
            "input {input}: the proof made concurrently differs from the proof made alone"
        );
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &prepared.statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
    }
}
