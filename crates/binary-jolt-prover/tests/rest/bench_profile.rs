#![expect(clippy::unwrap_used, reason = "invalid receipt JSON fails the test")]

#[expect(
    dead_code,
    reason = "the tests exercise attribution and summaries without timing or printing a proof"
)]
#[path = "../../benches/support/profile.rs"]
mod profile;
#[expect(
    dead_code,
    reason = "the tests exercise the span keys and exclusive times without a global subscriber"
)]
#[path = "../../benches/support/stage_timing.rs"]
mod stage_timing;

use profile::{record_phases, summary, Phase, ProfileDetail, Reporter};
use serde_json::Value;
use stage_timing::{exclusive, StageTiming, Total, Totals};
use std::sync::Arc;
use std::{collections::BTreeMap, time::Duration};
use tracing::field::Empty;
use tracing::Dispatch;

#[test]
fn hook_attribution_preserves_totals_and_group_work() {
    let ms = Duration::from_millis;
    let details = [
        ProfileDetail {
            member: "relations::Member<Field>",
            phase: Phase::Prepare,
            round: None,
            elapsed: ms(2),
        },
        ProfileDetail {
            member: "relations::Member<Field>",
            phase: Phase::Rounds,
            round: Some(0),
            elapsed: ms(3),
        },
        ProfileDetail {
            member: "relations::Member<Field>",
            phase: Phase::Rounds,
            round: Some(0),
            elapsed: ms(5),
        },
        ProfileDetail {
            member: "relations::Member<Field>",
            phase: Phase::Rounds,
            round: Some(1),
            elapsed: ms(7),
        },
        ProfileDetail {
            member: "timing::TimedGroup",
            phase: Phase::Rounds,
            round: Some(0),
            elapsed: ms(11),
        },
    ];
    let totals = [ms(2), ms(30), ms(0), ms(0), ms(0)];
    let expected = BTreeMap::from([
        ("reduce.cycles_prepare".to_owned(), ms(2)),
        ("reduce.cycles_rounds".to_owned(), ms(30)),
        ("reduce.cycles_finish".to_owned(), ms(0)),
        ("reduce.cycles_extract".to_owned(), ms(0)),
        ("reduce.cycles_park".to_owned(), ms(0)),
        ("reduce.cycles_Member_prepare".to_owned(), ms(2)),
        ("reduce.cycles_Member_rounds".to_owned(), ms(15)),
        ("reduce.cycles_Member_round0".to_owned(), ms(8)),
        ("reduce.cycles_Member_round1".to_owned(), ms(7)),
        ("reduce.cycles_TimedGroup_rounds".to_owned(), ms(11)),
        ("reduce.cycles_TimedGroup_round0".to_owned(), ms(11)),
        ("reduce.cycles_unattributed_prepare".to_owned(), ms(0)),
        ("reduce.cycles_unattributed_rounds".to_owned(), ms(4)),
        ("reduce.cycles_unattributed_finish".to_owned(), ms(0)),
        ("reduce.cycles_unattributed_extract".to_owned(), ms(0)),
        ("reduce.cycles_unattributed_park".to_owned(), ms(0)),
    ]);
    let mut phases = BTreeMap::new();
    record_phases("reduce.cycles", totals, Some(&details), &mut phases);
    assert_eq!(phases, expected);
    record_phases("reduce.cycles", totals, Some(&details), &mut phases);
    assert_eq!(phases, expected);
}

#[test]
fn aggregate_only_and_missing_details_are_distinct() {
    let totals = [Duration::from_millis(1); Phase::TIMED.len()];
    let mut phases = BTreeMap::new();
    record_phases("spartan.outer", totals, None, &mut phases);
    assert_eq!(phases.len(), Phase::TIMED.len());
    record_phases("spartan.outer", totals, Some(&[]), &mut phases);
    assert_eq!(phases.len(), Phase::TIMED.len() * 2);
    assert_eq!(phases["spartan.outer_unattributed_rounds"], totals[1]);
}

#[test]
fn summaries_use_the_midpoint_for_even_samples() {
    assert_eq!(summary(vec![7.0, 1.0, 3.0]), (3.0, 1.0, 7.0));
    assert_eq!(summary(vec![7.0, 1.0, 3.0, 5.0]), (4.0, 1.0, 7.0));
    assert_eq!(summary(vec![2.0]), (2.0, 2.0, 2.0));
    Reporter::default().finish("empty");
}

#[test]
fn reports_preserve_keys_absent_from_other_samples() {
    let mut reporter = Reporter::default();
    reporter.record(BTreeMap::from([
        ("round0".to_owned(), Duration::from_secs(2)),
        ("round1".to_owned(), Duration::from_secs(8)),
    ]));
    reporter.record(BTreeMap::from([(
        "round0".to_owned(),
        Duration::from_secs(4),
    )]));
    let summaries: Vec<_> = reporter.summaries().collect();
    assert_eq!(
        summaries,
        vec![
            ("round0".to_owned(), 2, 3.0, 2.0, 4.0),
            ("round1".to_owned(), 1, 8.0, 8.0, 8.0),
        ]
    );
}

fn total(millis: u64) -> Total {
    Total {
        wall: Duration::from_millis(millis),
        count: 1,
    }
}

#[test]
fn exclusive_time_subtracts_only_direct_children() {
    let totals: Totals = [
        ("rv64i.spartan.outer", 110),
        ("rv64i.spartan.outer/f2.position", 30),
        ("rv64i.spartan.outer/f2.position/trace.readback", 10),
        ("rv64i.spartan.outer/f2.dense", 50),
        ("rv64i.batch10", 7),
        ("rv64i.spartan.outer/f2.terminal", 25),
    ]
    .into_iter()
    .map(|(key, millis)| (Arc::from(key), total(millis)))
    .collect();
    let millis: Vec<u128> = exclusive(&totals).iter().map(Duration::as_millis).collect();
    assert_eq!(millis, [5, 20, 10, 50, 7, 25]);
}

#[test]
fn spans_are_keyed_by_their_path_on_the_proving_thread() {
    let timing = StageTiming::scoped(|| {
        let _outside = tracing::info_span!("f2.position").entered();
        tracing::info_span!("rv64i.spartan.outer").in_scope(|| {
            for _ in 0..2 {
                tracing::info_span!("f2.position").in_scope(|| {
                    let _readback = tracing::info_span!("trace.readback").entered();
                    std::thread::sleep(Duration::from_millis(2));
                });
            }
            let dispatch = tracing::dispatcher::get_default(Dispatch::clone);
            std::thread::scope(|scope| {
                let worker = scope.spawn(|| {
                    tracing::dispatcher::with_default(&dispatch, || {
                        drop(tracing::info_span!("f2.dense").entered());
                    });
                });
                assert!(worker.join().is_ok());
            });
            std::thread::sleep(Duration::from_millis(2));
        });
    });
    let totals = timing.take();
    let keys: Vec<(&str, u64)> = totals
        .iter()
        .map(|(key, total)| (&**key, total.count))
        .collect();
    assert_eq!(
        keys,
        [
            ("rv64i.spartan.outer", 1),
            ("rv64i.spartan.outer/f2.position", 2),
            ("rv64i.spartan.outer/f2.position/trace.readback", 2),
        ]
    );
    let exclusive = exclusive(&totals);
    assert_eq!(exclusive[0] + totals[1].1.wall, totals[0].1.wall);
    assert_eq!(exclusive[1] + totals[2].1.wall, totals[1].1.wall);
    assert!(exclusive[0] >= Duration::from_millis(2));
    assert!(totals[2].1.wall >= Duration::from_millis(4));
}

#[test]
fn grinding_receipt_keeps_site_identity_zero_nonce_and_search_scope() {
    let timing = StageTiming::scoped(|| {
        tracing::info_span!("rv64i.spartan.outer").in_scope(|| {
            let search = tracing::info_span!("pow.search", bits = 1_u64, nonce = Empty);
            search.in_scope(|| {
                let _ = search.record("nonce", 0_u64);
            });
        });
        tracing::info_span!("rv64i.open").in_scope(|| {
            tracing::info_span!("whir.grind_site", phase = ?"Positions", level = 2_u64, round = 0_u64, bits = 15_u64).in_scope(|| {
                let search = tracing::info_span!("pow.search", bits = 15_u64, nonce = Empty);
                search.in_scope(|| {
                    let _ = search.record("nonce", 256_u64);
                });
            });
        });
    });
    let sites: Value = serde_json::from_str(&timing.take_grinding_json()).unwrap();
    let sites = sites.as_array().unwrap();
    assert_eq!(sites.len(), 2);
    assert_eq!(sites[0]["site"], 0);
    assert_eq!(sites[0]["family"], "front_end");
    assert_eq!(sites[0]["nonce"], 0);
    assert_eq!(sites[0]["minimum_candidates"], 1);
    assert!(sites[0]["transaction_s"].is_null());
    assert_eq!(sites[1]["site"], 1);
    assert_eq!(sites[1]["phase"], "\"Positions\"");
    assert_eq!(sites[1]["level"], 2);
    assert_eq!(sites[1]["round"], 0);
    assert_eq!(sites[1]["bits"], 15);
    assert_eq!(sites[1]["nonce"], 256);
    assert_eq!(sites[1]["minimum_candidates"], 257);
    for site in sites {
        assert_eq!(site["execution"], "cpu");
        assert!(site["hash_count"].is_null());
        assert!(site["search_s"].is_number());
    }
    assert!(sites[1]["transaction_s"].as_f64().unwrap() >= sites[1]["search_s"].as_f64().unwrap());
    assert_eq!(timing.take_grinding_json(), "[]");
}

#[test]
fn checked_serialization_is_in_stage_totals_and_phase_observations() {
    let timing = StageTiming::default();
    for succeeds in [true, false] {
        timing.observe();
        let (result, totals, rows) = timing.serialized(|| {
            let mut result = None;
            timing.in_scope(|| {
                result = Some(tracing::info_span!("rv64i.serialize").in_scope(|| {
                    if succeeds {
                        Ok(vec![42_u8])
                    } else {
                        Err("serialization failed")
                    }
                }));
            });
            result.unwrap()
        });
        assert_eq!(result.is_ok(), succeeds);
        let serialize = totals
            .iter()
            .find(|(key, _)| key.as_ref() == "rv64i.serialize")
            .unwrap();
        assert_eq!(serialize.1.count, 1);
        let rows: Vec<_> = rows
            .iter()
            .filter(|row| row.path.as_ref() == "rv64i.serialize")
            .collect();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].end >= rows[0].start);
        assert!(timing.take().is_empty());
        assert!(timing.take_observations().is_empty());
    }
}

#[expect(
    dead_code,
    reason = "only terminal emission ordering is exercised here"
)]
#[path = "../support/pipeline_metrics.rs"]
mod pipeline_metrics;

#[test]
fn phase_diagnostic_failure_keeps_exactly_one_pipeline_terminal() {
    use pipeline_metrics::{Attempt, Boundary, Execution, ProofClock};

    let mut attempt = Attempt::new();
    attempt.mark(Boundary::ProveEntry(ProofClock::Historical));
    attempt.mark(Boundary::ProofReturn);
    let (terminal, checked) =
        attempt.serialize(42_u64, Execution::Cpu, postcard::to_stdvec, |bytes| {
            postcard::from_bytes::<u64>(bytes)
        });
    let checked = checked.unwrap();
    let mut emitted = Vec::new();
    let result = terminal.emit_then_check(
        |record| {
            emitted.push(record.json());
            Ok(())
        },
        || StageTiming::check_observations(&[]),
    );
    assert!(result
        .unwrap_err()
        .contains("missing entered phase boundary"));
    assert_eq!(emitted.len(), 1);
    let record: Value = serde_json::from_str(&emitted[0]).unwrap();
    assert_eq!(record["attempt_identity"], terminal.identity);
    assert_eq!(record["pipeline_outcome"], "succeeded");
    assert!(record["serialization_s"].is_number());
    assert_eq!(checked.decoded, 42);
}
