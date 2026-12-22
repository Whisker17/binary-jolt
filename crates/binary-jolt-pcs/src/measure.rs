//! WHIR phase tracing and opening release events.

use binary_jolt_verifier::{grinding::GrindBits, whir::error::WhirPhase};
use std::cell::Cell;
use tracing::level_filters::LevelFilter;
use tracing::span::EnteredSpan;
use tracing::{Level, Span};

/// Timed operations from the specification's Performance table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    LevelZeroEncode,
    LevelZeroTree,
    CommitSample,
    BridgeTables,
    BridgeFirstPass,
    BridgeFirstFold,
    LaterRounds,
    InducedWeights,
    EqualityAndSamples,
    LaterEncodes,
    LaterTrees,
    Queries,
    ProofOfWork,
}

/// Joined-worker snapshots after each stage completes. Released values may
/// leave backing allocations that the opening recycles for later codewords.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleasePoint {
    FirstPass,
    FirstFold,
    LevelFold(usize),
    NextOracle(usize),
    NextSample(usize),
    OldOracle(usize),
    Induction(usize),
}

/// Timers and allocator snapshots are outside the protocol and transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Start(Phase),
    End(Phase),
    Released(ReleasePoint),
}

struct PhaseGuard<'a, F: FnMut(Event)> {
    observer: &'a mut F,
    phase: Phase,
}

impl<F: FnMut(Event)> Drop for PhaseGuard<'_, F> {
    fn drop(&mut self) {
        (self.observer)(Event::End(self.phase));
    }
}

pub(crate) fn run<R>(
    observer: &mut impl FnMut(Event),
    phase: Phase,
    operation: impl FnOnce() -> R,
) -> R {
    observer(Event::Start(phase));
    let _guard = PhaseGuard { observer, phase };
    operation()
}

thread_local! {
    // bind and begin_kept can start later rounds before their caller drops the site.
    static BEFORE_ROUNDS: Cell<Option<EnteredSpan>> = const { Cell::new(None) };
}

pub(crate) enum Site {
    Scoped { _span: EnteredSpan },
    BeforeRounds { previous: Option<EnteredSpan> },
}

impl Drop for Site {
    fn drop(&mut self) {
        if let Self::BeforeRounds { previous } = self {
            drop(BEFORE_ROUNDS.replace(previous.take()));
        }
    }
}

/// PCS-owned coordinates distinguish repeated work in instrumented profiles.
/// Absent rounds and grinding difficulties are omitted, rather than encoded as zero.
pub(crate) fn site(phase: &'static str, level: usize, round: Option<usize>) -> Option<Site> {
    let span = if let Some(round) = round {
        tracing::info_span!("whir.site", phase, level, round)
    } else {
        tracing::info_span!("whir.site", phase, level)
    };
    if span.is_disabled() {
        return None;
    }
    let entered = span.entered();
    Some(match (phase, round) {
        ("fold", Some(0)) | ("induction", None) => Site::BeforeRounds {
            previous: BEFORE_ROUNDS.replace(Some(entered)),
        },
        _ => Site::Scoped { _span: entered },
    })
}

pub(crate) fn grinding_site(
    phase: WhirPhase,
    level: usize,
    round: usize,
    bits: GrindBits,
) -> EnteredSpan {
    tracing::info_span!("whir.site", phase = %phase, level, round, bits = bits.get()).entered()
}

impl Phase {
    /// The phase's tracing span, for profiles of the production entry points.
    fn span(self) -> Span {
        match self {
            Self::LevelZeroEncode => tracing::info_span!("whir.level_zero_encode"),
            Self::LevelZeroTree => tracing::info_span!("whir.level_zero_tree"),
            Self::CommitSample => tracing::info_span!("whir.commit_sample"),
            Self::BridgeTables => tracing::info_span!("whir.bridge_tables"),
            Self::BridgeFirstPass => tracing::info_span!("whir.bridge_first_pass"),
            Self::BridgeFirstFold => tracing::info_span!("whir.bridge_first_fold"),
            Self::LaterRounds => tracing::info_span!("whir.later_rounds"),
            Self::InducedWeights => tracing::info_span!("whir.induced_weights"),
            Self::EqualityAndSamples => tracing::info_span!("whir.equality_and_samples"),
            Self::LaterEncodes => tracing::info_span!("whir.later_encodes"),
            Self::LaterTrees => tracing::info_span!("whir.later_trees"),
            Self::Queries => tracing::info_span!("whir.queries"),
            Self::ProofOfWork => tracing::info_span!("whir.proof_of_work"),
        }
    }
}

/// The production observer: each phase enters its tracing span on the calling thread.
/// Spans are outside the protocol and transcript; without a subscriber they cost a
/// disabled-callsite check.
pub(crate) struct Spans {
    phases: Vec<(Phase, EnteredSpan)>,
    outer_site: Option<EnteredSpan>,
}

impl Default for Spans {
    fn default() -> Self {
        // A Rayon worker can start another opening while it waits inside a fold.
        let outer_site = if LevelFilter::current() >= Level::INFO {
            BEFORE_ROUNDS.take()
        } else {
            None
        };
        Self {
            phases: Vec::new(),
            outer_site,
        }
    }
}

impl Spans {
    pub(crate) fn observe(&mut self, event: Event) {
        match event {
            Event::Start(phase) => {
                if phase == Phase::LaterRounds && LevelFilter::current() >= Level::INFO {
                    // Close before creating the span so tracing selects the right parent.
                    drop(BEFORE_ROUNDS.take());
                }
                let span = phase.span();
                if !span.is_disabled() {
                    self.phases.push((phase, span.entered()));
                }
            }
            Event::End(phase) => {
                drop(self.phases.pop_if(|(open, _)| *open == phase));
            }
            Event::Released(_) => {}
        }
    }
}

impl Drop for Spans {
    fn drop(&mut self) {
        // Early returns can leave several phases open. Vec drops from the front.
        while self.phases.pop().is_some() {}
        if let Some(outer) = self.outer_site.take() {
            BEFORE_ROUNDS.set(Some(outer));
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "test subscriber asserts the qualification metadata contract"
)]
mod tests {
    use super::{grinding_site, run, site, Event as PhaseEvent, Phase, Spans};
    use binary_jolt_verifier::{grinding::GrindBits, whir::error::WhirPhase};
    use std::fmt::Debug;
    use std::panic::catch_unwind;
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};
    use tracing::level_filters::LevelFilter;
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Dispatch, Event, Metadata, Subscriber};

    #[derive(Debug, PartialEq, Eq)]
    enum Value {
        Text(String),
        Number(u64),
    }

    #[derive(Default)]
    struct Fields(Vec<(String, Value)>);

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
            self.0
                .push((field.name().into(), Value::Text(format!("{value:?}"))));
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.0
                .push((field.name().into(), Value::Text(value.into())));
        }

        fn record_u64(&mut self, field: &Field, value: u64) {
            self.0.push((field.name().into(), Value::Number(value)));
        }
    }

    type Recorded = Vec<(&'static str, Fields, usize)>;

    #[derive(Default)]
    struct Stack {
        active: Vec<Id>,
        mismatch: bool,
    }

    struct Capture {
        level: LevelFilter,
        spans: Arc<Mutex<Recorded>>,
        stack: Arc<Mutex<Stack>>,
    }

    impl Subscriber for Capture {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            *metadata.level() <= self.level
        }

        fn max_level_hint(&self) -> Option<LevelFilter> {
            Some(self.level)
        }

        fn new_span(&self, attributes: &Attributes<'_>) -> Id {
            let depth = self.stack.lock().unwrap().active.len();
            let mut fields = Fields::default();
            attributes.record(&mut fields);
            let mut spans = self.spans.lock().unwrap();
            spans.push((attributes.metadata().name(), fields, depth));
            Id::from_u64(spans.len() as u64)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {
            panic!("site metadata must be complete at span creation");
        }

        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn event(&self, _: &Event<'_>) {}
        fn enter(&self, id: &Id) {
            self.stack.lock().unwrap().active.push(id.clone());
        }
        fn exit(&self, id: &Id) {
            // Defer assertions until after unwinding to avoid a second panic.
            let mut stack = self.stack.lock().unwrap();
            stack.mismatch |= stack.active.pop().as_ref() != Some(id);
        }
    }

    fn capture(operation: impl FnOnce()) -> Recorded {
        let spans = Arc::default();
        let stack = Arc::default();
        let capture = |level| Capture {
            level,
            spans: Arc::clone(&spans),
            stack: Arc::clone(&stack),
        };
        // With a single dispatcher, tracing caches the first caller's thread-local
        // interest. Register OFF first so the cache considers both dispatchers.
        let _inactive = Dispatch::new(capture(LevelFilter::OFF));
        tracing::subscriber::with_default(capture(LevelFilter::TRACE), operation);
        let stack = stack.lock().unwrap();
        assert!(!stack.mismatch && stack.active.is_empty());
        let mut recorded = spans.lock().unwrap();
        std::mem::take(&mut *recorded)
    }

    // keep: (b) The first fold and retained induction can start later rounds before returning.
    #[test]
    fn sites_and_phases_exit_in_stack_order() {
        let spans = capture(|| {
            for (name, round) in [("fold", Some(0)), ("induction", None)] {
                let mut phases = Spans::default();
                let first = site(name, 0, round);
                run(&mut |e| phases.observe(e), Phase::BridgeFirstFold, || {
                    let mut nested = Spans::default();
                    nested.observe(PhaseEvent::Start(Phase::LaterRounds));
                    nested.observe(PhaseEvent::Start(Phase::ProofOfWork));
                });
                phases.observe(PhaseEvent::Start(Phase::LaterRounds));
                drop(site("fold", 0, None));
                drop(first);
                phases.observe(PhaseEvent::Start(Phase::ProofOfWork));
                let bits = GrindBits::new(4).unwrap();
                drop(grinding_site(WhirPhase::Fold, 0, 1, bits));
                phases.observe(PhaseEvent::End(Phase::ProofOfWork));
                phases.observe(PhaseEvent::End(Phase::LaterRounds));
            }
        });
        let depths: Vec<_> = spans.iter().map(|(_, _, depth)| *depth).collect();
        assert_eq!(depths, [0, 1, 2, 3, 0, 1, 1, 2].repeat(2));
    }

    // keep: (b) A failed bridge fold must exit its phase before the enclosing site.
    #[test]
    fn phase_exits_before_site_on_unwind() {
        let spans = capture(|| {
            let result = catch_unwind(|| {
                let mut phases = Spans::default();
                let _site = site("fold", 0, Some(0));
                run(&mut |e| phases.observe(e), Phase::BridgeFirstFold, || {
                    panic!("failed fold");
                });
            });
            assert!(result.is_err());
        });
        assert_eq!(spans.len(), 2);
    }

    // keep: (a) tracing consumers receive distinct WHIR site fields
    #[test]
    fn qualification_site_metadata_distinguishes_levels_rounds_and_grinding() {
        let captured = capture(|| {
            // Another test can reach the round-bearing callsite before this thread.
            std::thread::spawn(|| drop(site("final_tail", 3, Some(0))))
                .join()
                .unwrap();
            drop(site("fold", 1, None));
            drop(site("fold", 2, None));
            drop(site("final_tail", 3, Some(0)));
            drop(grinding_site(
                WhirPhase::Positions,
                1,
                0,
                GrindBits::new(17).unwrap(),
            ));
            drop(grinding_site(
                WhirPhase::Closing,
                3,
                1,
                GrindBits::new(4).unwrap(),
            ));
        });
        let observed: Vec<_> = captured
            .iter()
            .map(|(name, fields, _)| {
                assert_eq!(*name, "whir.site");
                &fields.0
            })
            .collect();
        let expected = [
            ("fold", 1, None, None),
            ("fold", 2, None, None),
            ("final_tail", 3, Some(0), None),
            ("positions", 1, Some(0), Some(17)),
            ("closing", 3, Some(1), Some(4)),
        ]
        .map(|(phase, level, round, bits)| {
            let numbers = [("level", Some(level)), ("round", round), ("bits", bits)];
            let numbers = numbers
                .into_iter()
                .filter_map(|(name, value)| Some((name.into(), Value::Number(value?))));
            std::iter::once(("phase".into(), Value::Text(phase.into())))
                .chain(numbers)
                .collect::<Vec<(String, Value)>>()
        });
        assert_eq!(observed, expected.iter().collect::<Vec<_>>());
    }
}
