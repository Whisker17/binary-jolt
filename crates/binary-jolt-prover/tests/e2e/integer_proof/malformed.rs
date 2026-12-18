use super::{codec::prepare, with_multilevel, with_proof, IntegerProof, MOpcode};
use crate::bitz::support::fixture_admission;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::descriptor::envelope::{self, REGISTERED_PREFIX_BYTES};
use binary_jolt_verifier::bitz::plan::{PlanError, PrimeSource};
use binary_jolt_verifier::format::{ProofKind, PREFIX_BYTES};
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::native_nonce;
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    bitz::{front, piop::IntegerLayout},
    error::ProofDecodeError,
    program::ProgramMode,
    statement::CheckedInputs,
    whir::WhirBits,
};
use std::ops::Range;

fn projection(proof: &IntegerProof, source: PrimeSource) -> Vec<u8> {
    let mut out = Vec::new();
    if let PrimeSource::Sampled {
        projection_grind, ..
    } = source
    {
        if let Some(bits) = GrindBits::new(u32::from(projection_grind)) {
            native_nonce::write(
                &mut out,
                bits,
                proof.arithmetic.as_ref().unwrap().prime_nonce.unwrap(),
            )
            .unwrap();
        }
    }
    out
}

// keep: (e) malformed sections fail at their typed decode boundary
#[test]
fn malformed_integer_parts_return_typed_errors() {
    let multi = with_multilevel(|proof, context| {
        let plan = context.prepared().plan().unwrap();
        let bytes = proof.encode(context).unwrap();
        let arithmetic = proof.arithmetic.as_ref().unwrap();
        let aux = arithmetic.auxiliary.as_ref().unwrap();
        let nonce_start = bytes.len()
            - envelope::read_prefix(&bytes, proof.registration, ProofKind::Arithmetic)
                .unwrap()
                .len();
        let nonce = projection(proof, plan.schedule.prime);
        let nonce_end = nonce_start + nonce.len();
        assert_eq!(&bytes[nonce_start..nonce_end], nonce.as_slice());
        let piop = arithmetic.piop.to_bytes().unwrap();
        let value_end = nonce_end + piop.len();
        let value_range = value_end - size_of::<u128>()..value_end;
        assert_eq!(
            &bytes[value_range.clone()],
            &arithmetic.piop.value.to_le_bytes()
        );
        let mut end = nonce_end;
        let mut boundaries = vec![end];
        let coverage = proof.encode_coverage(context).unwrap();
        let aux_partials = size_of_val(&aux.partials);
        let tail = coverage.len() + aux_partials + aux.opening.len();
        for part in [
            piop,
            aux.commitment.clone(),
            arithmetic
                .partials
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            arithmetic.exponent.clone(),
            arithmetic
                .splits
                .iter()
                .flat_map(|v| v.to_raw().to_le_bytes())
                .collect(),
        ] {
            if !part.is_empty() {
                boundaries.push(end + part.len() / 2);
            }
            end += part.len();
            boundaries.push(end);
        }
        let sparse_end = bytes.len() - tail;
        boundaries.extend([
            end,
            end + (sparse_end - end) / 2,
            sparse_end,
            sparse_end + coverage.len() / 2,
        ]);
        let prologue = end..end + size_of::<u64>();
        assert_eq!(
            &bytes[prologue.clone()],
            &arithmetic.prologue_nonce.unwrap().to_le_bytes()
        );
        let reject_field = |range: Range<usize>, value: &[u8]| {
            let mut changed = bytes.clone();
            changed[range].copy_from_slice(value);
            assert_eq!(
                IntegerProof::decode(&changed, context),
                Err(ProofDecodeError::ProofShape)
            );
        };
        reject_field(prologue, &u64::MAX.to_le_bytes());
        end = sparse_end + coverage.len();
        // keep: (e) an extra pointer field before G must not be absorbed by auxiliary opening bytes.
        assert_eq!(proof.coverage.outputs.len(), 1);
        let mut extra = bytes.clone();
        let g = end - size_of::<u128>();
        let _ = extra.splice(g..g, [0; 16]);
        assert!(IntegerProof::decode(&extra, context).is_err());
        for cut in boundaries.into_iter().filter(|&cut| cut < end) {
            assert_eq!(
                IntegerProof::decode(&bytes[..cut], context),
                Err(ProofDecodeError::Truncated)
            );
        }
        assert_eq!(
            IntegerProof::decode(&bytes[..nonce_end], context),
            Err(ProofDecodeError::Truncated)
        );
        reject_field(nonce_start..nonce_end, &u64::MAX.to_le_bytes());
        let PrimeSource::Sampled {
            projection_grind,
            high,
            ..
        } = plan.schedule.prime
        else {
            panic!("sampled fixture");
        };
        let bits = GrindBits::new(u32::from(projection_grind)).unwrap();
        reject_field(nonce_start..nonce_end, &bits.nonce_bound().to_le_bytes());
        reject_field(value_range, &high.to_le_bytes());
        let mut changed = proof.clone();
        changed.arithmetic.as_mut().unwrap().auxiliary = None;
        assert_eq!(changed.encode(context), Err(ProofDecodeError::ProofShape));
        for cut in [end, end + aux_partials / 2] {
            assert_eq!(
                IntegerProof::decode(&bytes[..cut], context),
                Err(ProofDecodeError::Truncated)
            );
        }
        let opening_start = bytes.len() - aux.opening.len();
        for cut in [opening_start, opening_start + aux.opening.len() / 2] {
            assert_eq!(
                IntegerProof::decode(&bytes[..cut], context),
                Err(ProofDecodeError::Scheme)
            );
        }
    });
    let auxiliary = multi.arithmetic.unwrap().auxiliary.unwrap();
    let (empty, _) = with_proof(&[], |proof, context| {
        let bytes = proof.encode(context).unwrap();
        assert_eq!(bytes.len(), REGISTERED_PREFIX_BYTES);
        assert_eq!(
            &bytes[PREFIX_BYTES..],
            &context.families().registration_digest().unwrap().0
        );
        assert_eq!(
            IntegerProof::decode(&[bytes.as_slice(), &[0]].concat(), context),
            Err(ProofDecodeError::TrailingBytes)
        );
    });
    let _ = with_proof(&[MOpcode::MUL], |proof, context| {
        let mut changed = proof.clone();
        changed.arithmetic.as_mut().unwrap().auxiliary = Some(auxiliary);
        assert_eq!(changed.encode(context), Err(ProofDecodeError::ProofShape));
        let mut changed = proof.clone();
        changed.arithmetic = None;
        assert_eq!(changed.encode(context), Err(ProofDecodeError::ProofShape));
        assert_eq!(empty.encode(context), Err(ProofDecodeError::ProofShape));
    });
}

// keep: (a) a statement without M has no integer context
#[test]
fn m_free_statements_have_no_integer_context() {
    let prepared = prepare(
        &[],
        Configuration::RV64I,
        &Admission::fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public),
        None,
    );
    let checked = CheckedInputs::of_statement(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        prepared.witness.trace_exponent().unwrap(),
        prepared.witness.layout().log_K_ram() as u8,
        prepared.witness.final_pc(),
    )
    .unwrap();
    assert!(checked.integer_context().is_err());
}

// keep: (a) integer admission requires a schedule within the planner bounds
#[test]
fn integer_admission_requires_an_arithmetic_schedule() {
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;

    let configuration = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let prepared = prepare(
        &[],
        configuration,
        &fixture_admission(configuration, ProgramMode::Public),
        None,
    );
    let row = rows::benchmark(configuration, 1).unwrap();
    let original = MOpcode::ALL.map(|opcode| match opcode {
        MOpcode::REM => (1 << 24) + 1,
        MOpcode::DIV => (1 << 23) + 1,
        MOpcode::REMU => (1 << 23) - 2,
        _ => 0,
    });
    let selected = front::plan_records(&original, 26).unwrap().unwrap();
    assert_eq!((selected.layout.log_N, selected.shared_width), (34, None));
    let div = |count| MOpcode::ALL.map(|opcode| if opcode == MOpcode::DIV { count } else { 0 });
    for (count, log_n) in [((1 << 26) + 1, 35), (1 << 27, 36)] {
        let selected = front::plan_records(&div(count), 27).unwrap().unwrap();
        assert_eq!(
            (selected.layout.log_N, selected.shared_width),
            (log_n, None)
        );
    }
    let exhausted = div(1 << 28);
    assert_eq!(IntegerLayout::new(&exhausted).unwrap().log_bits(), 37);
    assert_eq!(
        front::plan_records(&exhausted, 28),
        Err(PlanError::LayoutTooLarge {
            needed: 37,
            limit: 36
        })
    );

    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let public = prepared.preprocessing.program().public().unwrap().clone();
    let preprocessing = VerifierPreprocessing::<WhirBits>::public(public, (), &admission)
        .with_descriptor(row.digest())
        .unwrap();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &prepared.statement,
        TraceExponent::literal::<26>(),
        prepared.witness.layout().log_K_ram() as u8,
        prepared.witness.final_pc(),
    )
    .unwrap();
    assert!(checked
        .with_integer_counts(&original)
        .unwrap()
        .integer_context()
        .is_ok());
}
