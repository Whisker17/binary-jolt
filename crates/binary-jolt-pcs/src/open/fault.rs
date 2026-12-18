//! Faults at named points of an opening, for tests. A test arms one fault on
//! its own thread; the next opening of the armed kind that this thread runs
//! fails there once, with an error that phase itself can return.

use binary_jolt_verifier::whir::error::{WhirError, WhirPart, WhirPhase};
use std::cell::Cell;
use std::marker::PhantomData;

/// The opening a fault fires in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opening {
    /// The trace source, including its first-round folds, levels and queries.
    /// Also the entire standalone [`super::open`] or [`super::open_backend_oracle`].
    Trace,
    /// The static source, including its first-round folds, levels and queries.
    /// Also the entire standalone [`super::open_static`].
    Static,
    /// The shared bridge grind and the join positions, batch and complete tail.
    Committed,
}

/// A named point of an opening.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    /// The proof of work of `phase` at `level` and `round`, whether or not the
    /// schedule grinds there: [`WhirError::PhaseProofOfWork`], as a search
    /// that found no nonce.
    ProofOfWork {
        phase: WhirPhase,
        level: usize,
        round: usize,
    },
    /// Once level `level`'s next oracle, its root and its out-of-domain
    /// samples are bound: [`WhirError::Allocation`] of leaves.
    NextOracle(usize),
    /// Once the final values are bound: [`WhirError::Allocation`] of them.
    FinalValues,
    /// Level `level`'s query of a host oracle: [`WhirError::Allocation`] of
    /// its leaves.
    HostQuery(usize),
}

impl Point {
    fn error(self) -> WhirError {
        match self {
            Self::ProofOfWork {
                phase,
                level,
                round,
            } => WhirError::PhaseProofOfWork {
                phase,
                level,
                round,
            },
            Self::NextOracle(_) | Self::HostQuery(_) => WhirError::Allocation {
                part: WhirPart::Leaves,
            },
            Self::FinalValues => WhirError::Allocation {
                part: WhirPart::FinalValues,
            },
        }
    }
}

thread_local! {
    static ARMED: Cell<Option<(Opening, Point, usize)>> = const { Cell::new(None) };
    static FIRED: Cell<bool> = const { Cell::new(false) };
    static RUNNING: Cell<Option<Opening>> = const { Cell::new(None) };
}

/// The one fault armed on this thread until this drops; bound to the thread.
#[must_use]
pub struct Armed(PhantomData<*const ()>);

impl Armed {
    /// Whether the fault fired.
    pub fn fired(&self) -> bool {
        FIRED.get()
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        ARMED.set(None);
        FIRED.set(false);
    }
}

/// Arms a fault at `point` of this thread's next `opening`.
///
/// # Panics
///
/// When this thread already holds an [`Armed`].
pub fn arm(opening: Opening, point: Point) -> Armed {
    arm_matching(opening, point, 0)
}

/// Selects a repeated named point, such as join and tail level-zero positions.
#[cfg(test)]
pub(crate) fn arm_occurrence(opening: Opening, point: Point, occurrence: usize) -> Armed {
    arm_matching(opening, point, occurrence)
}

fn arm_matching(opening: Opening, point: Point, occurrence: usize) -> Armed {
    assert!(
        ARMED.get().is_none() && !FIRED.get(),
        "a fault is already armed on this thread"
    );
    ARMED.set(Some((opening, point, occurrence)));
    Armed(PhantomData)
}

/// The opening this thread is running, until this drops; bound to the thread.
pub(crate) struct Running(Option<Opening>, PhantomData<*const ()>);

impl Drop for Running {
    fn drop(&mut self) {
        RUNNING.set(self.0);
    }
}

pub(crate) fn enter(opening: Opening) -> Running {
    Running(RUNNING.replace(Some(opening)), PhantomData)
}

/// Fails at `point`, once, when this thread's armed fault names it in the
/// opening this thread is running.
pub(crate) fn at(point: Point) -> Result<(), WhirError> {
    match (ARMED.get(), RUNNING.get()) {
        (Some((opening, armed, remaining)), Some(running))
            if armed == point && opening == running =>
        {
            if remaining != 0 {
                ARMED.set(Some((opening, armed, remaining - 1)));
                return Ok(());
            }
            ARMED.set(None);
            FIRED.set(true);
            Err(point.error())
        }
        _ => Ok(()),
    }
}

/// Host witness elements processed by closing on the calling proof thread.
/// Snapshots include CPU openings, so callers compare the interval of one opening.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostClosingWork {
    pub coefficient_elements: usize,
    pub fold_elements: usize,
}

thread_local! {
    static HOST_CLOSING: Cell<HostClosingWork> = const { Cell::new(HostClosingWork {
        coefficient_elements: 0,
        fold_elements: 0,
    }) };
}

impl HostClosingWork {
    pub fn current() -> Self {
        HOST_CLOSING.get()
    }

    /// Resets the calling thread's cumulative host-closing counters.
    pub fn reset() {
        HOST_CLOSING.set(Self::default());
    }

    pub(crate) fn coefficients(elements: usize) {
        let mut work = Self::current();
        work.coefficient_elements += elements;
        HOST_CLOSING.set(work);
    }

    pub(crate) fn fold(elements: usize) {
        let mut work = Self::current();
        work.fold_elements += elements;
        HOST_CLOSING.set(work);
    }
}

#[cfg(test)]
mod tests {
    use super::HostClosingWork;

    // keep: (b) HostClosingWork::reset clears thread-local closing element totals
    #[test]
    fn host_closing_work_reset_clears_totals() {
        HostClosingWork::reset();
        HostClosingWork::coefficients(12);
        HostClosingWork::fold(34);
        assert_eq!(
            HostClosingWork::current(),
            HostClosingWork {
                coefficient_elements: 12,
                fold_elements: 34,
            }
        );
        HostClosingWork::reset();
        assert_eq!(HostClosingWork::current(), HostClosingWork::default());
    }
}
