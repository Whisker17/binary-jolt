use super::*;
use crate::backend::OracleBinding;

/// The binding of a commitment to 128 zero rows under `schedule`.
fn oracle_binding(schedule: Schedule) -> OracleBinding {
    let plan = CommitPlan::with_schedule(BitsGeometry { log_rows: 7 }, schedule).unwrap();
    let rows: Arc<[[u64; 4]]> = vec![[0; 4]; 128].into();
    OwnedCommitInput::new(plan, &rows)
        .unwrap()
        .binding()
        .oracle_binding()
}

// keep: (e) oracle rejects foreign query plans before gathering data
#[test]
fn backend_oracle_query_refuses_a_plan_outside_its_bound_oracle_before_gather() {
    struct QueriesCalled(bool);
    impl LevelZeroQueries for QueriesCalled {
        type Error = Infallible;

        fn gather(
            &mut self,
            _: LevelZeroQueryRequest,
        ) -> Result<QueryReadback, PcsExecutionError<Infallible>> {
            self.0 = true;
            Err(WhirError::MerkleAuthentication { level: 0 }.into())
        }
    }
    let schedule = |t, k, c, d, queries| {
        Schedule::from_levels(BitsGeometry { log_rows: t }, &[(k, c, d, queries, None)]).unwrap()
    };
    let bound = |queries| oracle_binding(schedule(7, 5, 3, 4, queries));
    let count = bound(Queries::Count(3));
    for (oracle_binding, plan, index, positions, expected) in [
        (
            count.clone(),
            schedule(7, 5, 3, 4, Queries::Count(3)),
            1,
            vec![0, 5],
            WhirError::InvalidSchedule { level: 1 },
        ),
        (
            count.clone(),
            schedule(6, 4, 3, 4, Queries::Count(3)),
            0,
            vec![0, 5],
            WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 512,
                actual: 256,
            },
        ),
        (
            count.clone(),
            schedule(7, 5, 3, 5, Queries::Count(3)),
            0,
            vec![0, 5],
            WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 16,
                actual: 32,
            },
        ),
        (
            count,
            schedule(7, 5, 3, 4, Queries::Count(4)),
            0,
            vec![0, 5],
            WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 3,
                actual: 4,
            },
        ),
        (
            bound(Queries::All),
            schedule(7, 5, 3, 4, Queries::Count(16)),
            0,
            (0..16).collect(),
            WhirError::Shape {
                part: WhirPart::Digests,
                expected: 0,
                actual: 8,
            },
        ),
    ] {
        let mut commands = QueriesCalled(false);
        let current = Current::BackendOracle { oracle_binding };
        let plan = QueryPlan::new(&plan.levels()[0], index, &positions).unwrap();
        let Err(PcsExecutionError::Protocol(actual)) =
            HostEngine::new(&mut commands).query(current, plan)
        else {
            panic!("backend_oracle dispatch accepted an incompatible plan");
        };
        assert_eq!(actual, expected);
        assert!(!commands.0, "refusal must precede backend work");
    }
}

// keep: (d) delayed readback keeps leaves and digests in query order
#[test]
fn backend_queries_collect_deferred_replies_in_submission_order() {
    #[derive(Default)]
    struct DeferredQueries {
        pending: Vec<QueryReadback>,
        collections: usize,
    }

    impl LevelZeroQueries for DeferredQueries {
        type Error = Infallible;

        fn gather(
            &mut self,
            _: LevelZeroQueryRequest,
        ) -> Result<QueryReadback, PcsExecutionError<Infallible>> {
            Err(WhirError::InvalidSchedule { level: 0 }.into())
        }

        fn enqueue_gather(
            &mut self,
            request: LevelZeroQueryRequest,
        ) -> Result<QueryReply, PcsExecutionError<Infallible>> {
            let slot = self.pending.len();
            self.pending.push(QueryReadback::new(vec![
                slot as u64;
                request.output_words()
            ]));
            Ok(QueryReply::Deferred(slot))
        }

        fn collect_gathers(&mut self) -> Result<Vec<QueryReadback>, PcsExecutionError<Infallible>> {
            self.collections += 1;
            Ok(std::mem::take(&mut self.pending))
        }
    }

    let geometry = BitsGeometry { log_rows: 7 };
    let schedule = Schedule::from_levels(geometry, &[(5, 3, 4, Queries::Count(3), None)]).unwrap();
    let binding = oracle_binding(schedule.clone());
    let mut commands = DeferredQueries::default();
    let mut engine = HostEngine::new(&mut commands);
    let witnesses = [&[0, 5][..], &[0, 1, 9][..]].map(|positions| {
        let plan = QueryPlan::new(&schedule.levels()[0], 0, positions).unwrap();
        let oracle = Current::BackendOracle {
            oracle_binding: binding.clone(),
        };
        engine.query(oracle, plan).unwrap().witness
    });
    let mut replies = engine.collect_gathers().unwrap();
    for (slot, witness) in witnesses.into_iter().enumerate() {
        let (leaves, digests) = witness.resolve(&mut replies).unwrap();
        assert_eq!(leaves.len(), slot + 2);
        assert!(leaves.lanes().iter().all(|&lane| lane == slot as u64));
        assert!(digests.iter().flatten().all(|&lane| lane == slot as u64));
    }
    assert!(replies.iter().all(Option::is_none));
    assert_eq!(commands.collections, 1);
}
