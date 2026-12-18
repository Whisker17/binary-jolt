//! Fault-hook tests of the committed opening.

use super::*;
use crate::open::fault::{self, Opening, Point};
use binary_jolt_verifier::whir::params::OracleContext;

// keep: (b) a standalone bridge routes its fault before the first grind
#[test]
fn standalone_trace_bridge_returns_its_armed_error() {
    let fixture = Fixture::new(16, 3);
    let (_, state, mut transcript) = fixture.commit();
    let fault = fault::arm(Opening::Trace, grind(WhirPhase::Bridge, 0, 0));
    assert_eq!(
        open(state, &fixture.opening(), &mut transcript).unwrap_err(),
        WhirError::PhaseProofOfWork {
            phase: WhirPhase::Bridge,
            level: 0,
            round: 0,
        },
    );
    assert!(fault.fired());
}

const fn grind(phase: WhirPhase, level: usize, round: usize) -> Point {
    Point::ProofOfWork {
        phase,
        level,
        round,
    }
}

fn committed_faults(
    fixture: &Fixture,
    selection: &Selection,
    backend_oracle: bool,
) -> Vec<(Opening, Point)> {
    let mut points = vec![(Opening::Committed, grind(WhirPhase::Bridge, 0, 0))];
    let trace = Schedule::public_trace(fixture.geometry, fixture.parameters).unwrap();
    let statics = Schedule::static_opening(fixture.static_geometry).unwrap();
    let mut source = |opening, schedule: &Schedule, entrance: Option<usize>| {
        for (level, parameters) in schedule.levels().iter().enumerate() {
            if level > 0 {
                points.push((opening, grind(WhirPhase::Batch, level, 0)));
            }
            points.extend((0..parameters.k).map(|k| (opening, grind(WhirPhase::Fold, level, k))));
            if entrance != Some(level) {
                let message = if level + 1 < schedule.levels().len() {
                    Point::NextOracle(level)
                } else {
                    Point::FinalValues
                };
                points.push((opening, message));
                points.push((opening, grind(WhirPhase::Positions, level, 0)));
            }
            if !(backend_oracle && opening == Opening::Trace && level == 0) {
                points.push((opening, Point::HostQuery(level)));
            }
            if entrance == Some(level) {
                return;
            }
        }
        let levels = schedule.levels().len();
        for round in 0..schedule.parameters().closing_grind_bits.len() {
            points.push((opening, grind(WhirPhase::Closing, levels, round)));
        }
    };
    match selection {
        Selection::TwoRecursions => {
            source(Opening::Trace, &trace, None);
            source(Opening::Static, &statics, None);
        }
        Selection::Join(schedule) => {
            source(Opening::Trace, &trace, Some(schedule.trace_count - 1));
            source(Opening::Static, &statics, Some(schedule.static_count - 1));
            source(Opening::Committed, &schedule.tail, None);
            points.extend(
                [WhirPhase::Positions, WhirPhase::Batch]
                    .map(|phase| (Opening::Committed, grind(phase, 0, 0))),
            );
        }
    }
    points
}

/// Regression for the committed opening's fault scopes: each reachable hook
/// returns its phase's error through both host and retained-oracle entry points.
// keep: (b) committed opening fault scope and cleanup
#[test]
fn every_committed_opening_fault_returns_its_error_once_in_both_formats() {
    let fixture = Fixture::new(16, 3);
    let cap = GrindBits::new(4).unwrap();
    let (_, trace) = Selection::committed(fixture.context()).unwrap();
    let trace = OracleContext::Geometry(trace.with_grinding_cap(cap));
    for selection in [fixture.selection(), Selection::TwoRecursions] {
        let selection = match selection {
            Selection::Join(join) => Selection::Join(join.with_grinding_cap(cap)),
            Selection::TwoRecursions => Selection::TwoRecursions,
        };
        for backend_oracle in [false, true] {
            let points = committed_faults(&fixture, &selection, backend_oracle);
            for (index, &(opening, point)) in points.iter().enumerate() {
                let occurrence = points[..index]
                    .iter()
                    .filter(|&&previous| previous == (opening, point))
                    .count();
                let case =
                    format!("{selection:?} backend_oracle={backend_oracle} {opening:?} {point:?}");
                let expected = match point {
                    Point::ProofOfWork {
                        phase,
                        level,
                        round,
                    } => WhirError::PhaseProofOfWork {
                        phase,
                        level,
                        round,
                    },
                    Point::NextOracle(_) | Point::HostQuery(_) => WhirError::Allocation {
                        part: WhirPart::Leaves,
                    },
                    Point::FinalValues => WhirError::Allocation {
                        part: WhirPart::FinalValues,
                    },
                };
                let fault = fault::arm_occurrence(opening, point, occurrence);
                // The capped schedule leaves the committed oracle shape intact.
                let error = if backend_oracle {
                    let mut backend = BackendOracle::default();
                    let (_, mut state, mut transcript) = commit_fixture(&mut backend, &fixture);
                    state.core.context = trace.clone();
                    let opened = open_fixture(state, &fixture, selection.clone(), &mut transcript);
                    let Err(PcsExecutionError::Protocol(error)) = opened else {
                        panic!("{case}: a protocol error expected")
                    };
                    assert_eq!(backend.log.lock().unwrap().closed, [(false, true)]);
                    assert!(backend.banks.upgrade().is_none());
                    error
                } else {
                    let (_, mut state, mut transcript) = fixture.commit();
                    state.core.context = trace.clone();
                    fixture
                        .open(state, selection.clone(), &mut transcript)
                        .unwrap_err()
                };
                assert!(fault.fired(), "{case}");
                assert_eq!(error, expected, "{case}");
                let _running = fault::enter(opening);
                assert_eq!(fault::at(point), Ok(()), "the fault must be consumed");
            }
        }
    }
}
