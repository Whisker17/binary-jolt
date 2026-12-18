#![expect(clippy::unwrap_used, reason = "scheduler fixture setup must succeed")]
use super::*;
use rayon::ThreadPoolBuilder;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct Member(Option<RoundGroupKey>);
impl ProveRounds<F128> for Member {
    fn num_rounds(&self) -> usize {
        1
    }
    fn prove_round(
        &mut self,
        _: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Ok(UnivariatePoly::new(vec![F128::zero(); 2]))
    }
    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}
impl HostedProver for Member {
    fn degrees(&self) -> &[usize] {
        &[1]
    }
    fn serial_group(&self) -> Option<&RoundGroupKey> {
        self.0.as_ref()
    }
    fn input_claim(&self) -> F128 {
        F128::zero()
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

#[test]
fn shared_views_run_serially_with_nested_row_work_and_keep_declaration_order() {
    let keys = [RoundGroupKey::default(), RoundGroupKey::default()];
    let mut members: Vec<_> = (0..64)
        .map(|i| Hosted {
            member: Box::new(Member((i % 4 < 2).then(|| keys[i % 4].clone()))),
            offset: 0,
            coefficient: F128::one(),
            scale: F128::one(),
            claim: F128::from_raw(i as u128),
            bind: None,
            point: Vec::new(),
        })
        .collect();
    let active: Vec<_> = (0..66).map(|_| AtomicBool::new(false)).collect();
    let pool = ThreadPoolBuilder::new().num_threads(12).build().unwrap();
    let groups = SerialGroups::of(&members);
    assert!(groups.is_some());
    let mut order = vec![usize::MAX; members.len()];
    pool.install(|| {
        prepare_members(&mut members, groups.as_ref(), &mut order, |member| {
            let id = member.claim.to_raw() as usize;
            let group = if id % 4 < 2 { id % 4 } else { id + 2 };
            assert!(!active[group].swap(true, Ordering::SeqCst));
            let _: usize = (0..1024).into_par_iter().sum();
            active[group].store(false, Ordering::SeqCst);
            id
        });
    });
    assert_eq!(order, (0..64).collect::<Vec<_>>());
    let claims = members.iter().map(|member| member.claim.to_raw() as usize);
    assert!(claims.eq(0..64));
}

#[derive(Default)]
struct Table(Mutex<Vec<F128>>);
impl SharedFold for Table {
    fn fold(&self, challenge: F128) {
        self.0.lock().unwrap().push(challenge);
    }
}

struct Sharing(Arc<Table>);
impl ProveRounds<F128> for Sharing {
    fn num_rounds(&self) -> usize {
        1
    }
    fn prove_round(
        &mut self,
        _: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Ok(UnivariatePoly::new(vec![F128::zero(); 2]))
    }
    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}
impl HostedProver for Sharing {
    fn degrees(&self) -> &[usize] {
        &[1]
    }
    fn shared_folds(&self) -> Vec<&dyn SharedFold> {
        vec![&*self.0]
    }
    fn input_claim(&self) -> F128 {
        F128::zero()
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(Vec::new())
    }
}

// keep: (b) members that share a table fold it once per round, and only
// members bound in that round fold
#[test]
fn shared_tables_fold_once_per_challenge() {
    let (shared, own) = (Arc::new(Table::default()), Arc::new(Table::default()));
    let challenge = F128::from_raw(7);
    let members: Vec<_> = [
        (&shared, 0, true),
        (&shared, 0, true),
        (&own, 0, true),
        (&shared, 1, true),
        (&own, 0, false),
    ]
    .into_iter()
    .map(|(table, offset, bound)| Hosted {
        member: Box::new(Sharing(Arc::clone(table))),
        offset,
        coefficient: F128::one(),
        scale: F128::one(),
        claim: F128::zero(),
        bind: bound.then_some(challenge),
        point: Vec::new(),
    })
    .collect();
    let _folded = Hosted::fold_shared(&members, 0).unwrap();
    assert_eq!(*shared.0.lock().unwrap(), [challenge]);
    assert_eq!(*own.0.lock().unwrap(), [challenge]);
}

#[cfg(not(target_os = "zkvm"))]
// keep: (d) Inline nonces and a shared prefix exit must leave all transcript calls unchanged.
#[test]
fn stream_interleaves_prefix_exit_and_rounds() {
    use crate::recorder::ClaimRecorder;
    use binary_jolt_transcript::{schedule::Output, sumcheck::BinaryDegreeSchedule};
    use binary_jolt_verifier::transcript::recorded_fixture;
    use jolt_sumcheck::{BatchMember, DegreeSchedule};

    struct Prefix;
    impl ProveRounds<F128> for Prefix {
        fn num_rounds(&self) -> usize {
            1
        }
        fn prove_round(
            &mut self,
            _: Option<F128>,
            _: usize,
            _: F128,
        ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
            Ok(UnivariatePoly::new(vec![F128::one()]))
        }
        fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
            Ok(())
        }
    }
    impl HostedProver for Prefix {
        fn degrees(&self) -> &[usize] {
            &[2]
        }
        fn input_claim(&self) -> F128 {
            F128::zero()
        }
        fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
            Ok(vec![F128::one()])
        }
        fn exits(&self) -> bool {
            true
        }
        fn exit_share(&self, _: &[F128]) -> Result<Vec<F128>, SumcheckError<F128>> {
            Ok(vec![F128::from_raw(7), F128::from_raw(8)])
        }
    }

    let batch = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: F128::zero(),
            coefficient: F128::one(),
            windows: vec![(0, 2)],
        }],
        DegreeSchedule::binary_uniform(2, 1),
    )
    .unwrap();
    let mut output = Output::default();
    let mut stream = HostedRecorder::stream(
        StreamRecorder::new(&mut output, "router.slots")
            .send_inputs(1..2)
            .derived_outputs(0..1),
        vec![Box::new(Prefix), Box::new(Prefix)],
    );
    let mut original = HostedRecorder::new(
        ClaimRecorder::default(),
        vec![Box::new(Prefix), Box::new(Prefix)],
    );
    let mut transcript = recorded_fixture(b"prefix-stream");
    let mut expected = recorded_fixture(b"prefix-stream");
    let inputs = [F128::from_raw(4), F128::from_raw(5)];
    stream.absorb_input_claims(&inputs, &mut transcript);
    original.absorb_input_claims(&inputs, &mut expected);
    stream.schedule(&batch, &mut transcript).unwrap();
    original.schedule(&batch, &mut expected).unwrap();
    for term in [13, 29] {
        let polynomial = UnivariatePoly::new(vec![F128::from_raw(term), F128::one()]);
        assert_eq!(
            stream
                .absorb_round(&polynomial, 1, &mut transcript)
                .unwrap(),
            original
                .absorb_round(&polynomial, 1, &mut expected)
                .unwrap(),
        );
    }
    let outputs = [F128::from_raw(17), F128::from_raw(23)];
    let _ = stream
        .finish_hosted(&outputs, None, &mut transcript)
        .unwrap();
    let (recorded, outcomes) = original
        .finish_hosted(&outputs, None, &mut expected)
        .unwrap();
    assert_eq!(transcript.events(), expected.events());

    let mut wire = Output::default();
    wire.fields("input", &inputs[1..]);
    let [head, tail] = recorded.proof.round_polynomials.as_slice() else {
        unreachable!()
    };
    wire.fields("round", head.coeffs_except_linear_term());
    let [nonce] = recorded.proof.pow_nonces.as_slice() else {
        unreachable!()
    };
    wire.send("nonce", &nonce.to_le_bytes());
    wire.fields("exit", &[outcomes[0].exit_claim.unwrap()]);
    wire.fields("exit", &outcomes[0].exit_fields);
    wire.fields("round", tail.coeffs_except_linear_term());
    wire.fields("outputs", &[outputs[1], F128::one(), F128::one()]);
    assert_eq!(output.into_bytes(), wire.into_bytes());
}
