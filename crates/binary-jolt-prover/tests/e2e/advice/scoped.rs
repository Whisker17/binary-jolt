use super::{asm, Fixture, ADVICE_IDENTITY_START};
use binary_jolt_arith::family::work::WorkScope;
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    error::BinaryJoltProverError,
    prover::{prove, ProverPreprocessing},
};
use binary_jolt_trace::adapt_with_keccak_records;
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission,
    },
    advice::{AdviceError, AdvicePolicy},
    bitz::prepared::PinnedArithmetic,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind},
    hosting::Hosting,
    preprocessing::VerifierPreprocessing,
    proof::{
        admit_advised_single,
        stream::{ProofReads, ReadSection},
        AdmittedInteger,
    },
    statement::{
        CheckedInputs, GeneratedIntegerEntry, GeneratedSingleRoute, PinnedIntegerGeometry,
        Statement,
    },
    verifier::{verify, Single, VerifyRequest},
    whir::WhirBits,
};
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_program::execution::{JoltProgram, TraceInputs};
use std::sync::OnceLock;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

mod admission;
mod bigint;
mod chunks;
mod genesis;
mod imported;
mod package;
mod roots;
mod terminal;

use crate::{count_header::wire, record_block::RecordBlock};
use chunks::Traced;

fn trace_program(
    descriptor: &RegistrationDescriptor,
    config: MemoryConfig,
    words: &[u32],
    bytes: &[u8],
    log_t: u8,
    continuations: bool,
) -> Traced {
    trace_program_with_policy(
        descriptor,
        config,
        words,
        bytes,
        log_t,
        continuations,
        DescriptorPolicy::experimental(),
    )
}

fn trace_program_with_policy(
    descriptor: &RegistrationDescriptor,
    config: MemoryConfig,
    words: &[u32],
    bytes: &[u8],
    log_t: u8,
    continuations: bool,
    policy: DescriptorPolicy,
) -> Traced {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        config,
        DecodeMode::Strict,
        (),
        continuations,
        descriptor.fields().configuration,
        &Admission::admit(policy, &descriptor.encode()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        preprocessing.bytecode().configuration(),
        descriptor.fields().configuration
    );
    let memory_config = admitted.memory_config();
    let memory = MemoryLayout::try_new(&memory_config).unwrap();
    let entry_pc = admitted.image().entry_address;
    let profile = preprocessing.bytecode().configuration().source_profile();
    let mut source = SourceTracerBackend::with_row_capacity(64)
        .with_profile(profile)
        .with_misaligned_accesses(true)
        .with_protected_words(admitted.protected_words().clone())
        .trace_keccak(
            &JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa()),
            TraceInputs::new(Vec::new(), bytes.to_vec(), Vec::new(), memory_config),
        )
        .unwrap();
    assert!(!source.device.panic);
    source.device.untrusted_advice.clear();
    let execution = adapt_with_keccak_records(
        preprocessing.bytecode(),
        &preprocessing.image(),
        &memory,
        entry_pc,
        source.trace,
    )
    .unwrap();
    let statement = Statement {
        continuation: None,
        device: source.device,
    };
    Traced {
        log_t: TraceExponent::try_from(u64::from(log_t)).unwrap(),
        preprocessing,
        statement,
        execution,
    }
}

// keep: (b) advised Zbc without M must admit an empty first chunk and a later carryless product
#[test]
fn advised_zbc_without_m_proves_after_a_record_free_chunk() {
    use binary_jolt_arith::{Addon, Configuration, FamilyKind};
    use binary_jolt_verifier::proof::inspect;

    let (config, [base, load, rhs, _, store, halt]) = super::committed::mul_program();
    let mut words = vec![base, load, rhs];
    words.resize(64, asm::addi(0, 0, 0));
    let clmul = crate::binary_fixture::binary_word(0x33, 5, 1, 8, 6, 7);
    words.extend([clmul, store, halt]);
    let input = 23_u64;
    let advice = input.to_le_bytes();
    let configurations = Configuration::ALL
        .into_iter()
        .filter(|c| c.zicclsm() && c.zbc() && !c.m())
        .flat_map(|c| [c, c.with(Addon::Xbigint)]);
    for configuration in configurations {
        let row = rows::continuation_advice_benchmark(configuration).unwrap();
        let traced = trace_program_with_policy(
            &row,
            config,
            &words,
            &advice,
            6,
            configuration.ap(),
            DescriptorPolicy::release(),
        );
        assert_eq!(
            traced.statement.device.outputs,
            (input ^ (input << 1)).to_le_bytes()
        );
        let run = chunks::prove_run(&traced, &advice, 2).unwrap();
        assert_eq!(run.chunks.len(), 2, "{configuration}");
        for (index, chunk) in run.chunks.iter().enumerate() {
            let header = inspect(&chunk.proof, &traced.preprocessing, &chunk.statement).unwrap();
            assert_eq!(header.records().iter().len(), index);
            assert_eq!(
                header
                    .records()
                    .family_capacity(FamilyKind::CarrylessMultiply),
                index as u64,
            );
        }
        package::check_complete_run(&traced, &run);
    }
}

fn fixture(descriptor: &RegistrationDescriptor) -> Fixture {
    let (config, words) = super::committed::mul_program();
    let Traced {
        log_t,
        preprocessing,
        statement,
        execution,
    } = trace_program(descriptor, config, &words, &23_u64.to_le_bytes(), 7, false);
    assert!(execution.facts.len() <= log_t.cycles());
    let final_pc = execution.final_pc();
    Fixture::mul(
        preprocessing,
        statement,
        execution.facts,
        log_t,
        execution.log_K_ram,
        final_pc,
    )
}

fn check_borrowed_single(fixture: &Fixture, wire: &[u8]) {
    let preprocessing = fixture.preprocessing.verifier();
    let statement = &fixture.statement;
    let decoded = admit_advised_single(wire, preprocessing, statement).unwrap();
    check_generated_single_places_once(fixture, wire, &decoded);
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::bytes(
            preprocessing,
            statement,
            wire,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Require),
        ))
    })
    .unwrap();
    let verify = |bytes: &[u8], on_decoded: &mut bool| {
        verify(
            VerifyRequest::required_bytes(preprocessing, statement, bytes)
                .on_decoded(|| *on_decoded = true),
        )
    };
    let mut decoded = false;
    assert_eq!(verify(wire, &mut decoded).unwrap(), 8);
    assert!(decoded);

    let start = reads.section_start(ReadSection::MainOpening).unwrap();
    let end = reads.section_start(ReadSection::AdviceOpening).unwrap();
    let at = reads
        .round_offsets()
        .filter(|at| (start..end).contains(at))
        .last()
        .unwrap();
    let mut changed = wire.to_vec();
    changed[at] ^= 1;
    let mut decoded = false;
    assert!(matches!(
        verify(&changed, &mut decoded),
        Err(BinaryJoltVerifierError::Opening(_))
    ));
    assert!(decoded);
}

/// Decodes `wire` under an exact generated entry built from canonical
/// admission. The joint budget places the unified M bucket, and image binding
/// must reuse that placement instead of searching again.
fn check_generated_single_places_once(
    fixture: &Fixture,
    wire: &[u8],
    online: &AdmittedInteger<'_, '_, WhirBits>,
) {
    static ARITHMETIC: OnceLock<Option<PinnedArithmetic>> = OnceLock::new();
    #[expect(
        clippy::unreadable_literal,
        reason = "verbatim generated geometry export"
    )]
    let geometry: PinnedIntegerGeometry<'static> = include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hosting-single.in"
    ));
    let preprocessing = fixture.preprocessing.verifier();
    let statement = &fixture.statement;
    let proof = online.header();
    let counts = proof.counts().unwrap().integer_counts;
    let checked = CheckedInputs::of_header(
        preprocessing,
        statement,
        proof.log_T(),
        proof.log_K_ram(),
        proof.exponents(),
        proof.final_pc(),
    )
    .unwrap()
    .with_integer_counts(&counts)
    .unwrap();
    let recipe = online.pinned_recipe().unwrap();
    assert!(ARITHMETIC.set(recipe.arithmetic().cloned()).is_ok());
    let entry = GeneratedIntegerEntry {
        route: GeneratedSingleRoute::Advised,
        log_T: proof.log_T().get(),
        counts,
        arithmetic: ARITHMETIC
            .get()
            .unwrap()
            .as_ref()
            .map(|_| (|| Ok(ARITHMETIC.get().unwrap().clone().unwrap())) as fn() -> _),
        log_K_ram: proof.log_K_ram(),
        family_exponents: proof.exponents().to_vec().leak(),
        geometry,
    };
    assert_eq!(
        (entry.geometry.hosting)(),
        Hosting::of_descriptor(checked.families())
            .unwrap()
            .round_geometry()
    );
    let exact = VerifierPreprocessing::committed(
        preprocessing.key().unwrap().clone(),
        (),
        preprocessing.admission(),
    )
    .with_generated_integer_table(Box::leak(Box::new([entry])));
    let work = WorkScope::new();
    let decoded = admit_advised_single(wire, &exact, statement).unwrap();
    assert_eq!(work.unified_layout_searches(), 1);
    let generated_source = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hosting-single.in"
    ))
    .trim_end();
    for proof in [online, &decoded] {
        assert_eq!(
            proof.pinned_geometry_source().unwrap().as_deref(),
            Some(generated_source)
        );
    }
    verify(VerifyRequest::bytes(
        &exact,
        statement,
        wire,
        ByteAdmission::Execution,
        Single(AdvicePolicy::Require),
    ))
    .unwrap();
}

// keep: (b) exact generated advised Single decode places the unified M bucket once
#[test]
fn scoped_single_requires_its_advice_on_typed_wire_and_worker_routes() {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let fixture = fixture(&row);
    assert!(matches!(
        prove(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            &BinaryJoltBackend::optimized()
        ),
        Err(BinaryJoltProverError::Advice(AdviceError::Required))
    ));
    let proof = fixture.proof(&23_u64.to_le_bytes());
    let preprocessing = fixture.preprocessing.verifier();
    let admitted = admit_advised_single(&proof, preprocessing, &fixture.statement).unwrap();
    let advice = admitted.header().advice().unwrap();
    assert_eq!(advice.n_max, 1);
    assert!(admitted
        .checked()
        .prepared_integer()
        .unwrap()
        .plan()
        .is_some());
    fixture
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
    let body_start = wire::advised_native_start(&proof, advice.identity.commitment().samples.len());
    let mut native = Vec::new();
    ProofKind::Integer.write(&mut native);
    native.extend_from_slice(&proof[body_start..]);
    check_borrowed_single(&fixture, &proof);
    for policy in [
        AdvicePolicy::Forbid,
        AdvicePolicy::Permit,
        AdvicePolicy::Require,
    ] {
        assert!(matches!(
            fixture.verify(&native, Single(policy)),
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Format(FormatError::DisallowedKind(3))
            ))
        ));
    }
    assert!(matches!(
        verify(VerifyRequest::bytes(
            preprocessing,
            &fixture.statement,
            &native,
            ByteAdmission::Integer,
            Single::default()
        )),
        Err(BinaryJoltVerifierError::Advice(AdviceError::Required))
    ));
    fixture
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
}
