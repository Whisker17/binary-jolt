use std::sync::{Arc, OnceLock};

pub use binary_jolt_keccak_gkr::Phase;
use binary_jolt_keccak_gkr::{gkr_phases_with_ticks, Shape};
use jolt_transcript::{grind_bits_for_loss, ChallengeSetSize, SECURITY_BITS};

use crate::{nonce::GrindBits, Error};

const FULL_CHALLENGE_SET: ChallengeSetSize = ChallengeSetSize::power_of_two(128);
pub const PRODUCT_CHALLENGE_SET: ChallengeSetSize =
    ChallengeSetSize::from_limbs([0, u64::MAX, 0, 0]);

/// One pinned challenger call. Zero bits means continuation of a protected vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Label,
    Observe { message: usize },
    Sample { coordinate: usize, bits: u32 },
}

/// A phase and the exact call expected there; the adapter checks every call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Event {
    pub phase: Phase,
    pub action: Action,
}

/// One protected Keccak error site. Its error is at most `degree / 2^128`, except the RMFE
/// product row, whose bound is conditional on the redraw: `degree / (2^128 - 2^64)`.
/// Vector continuation coordinates are part of the first coordinate's row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChallengeRow {
    pub phase: Phase,
    pub degree: usize,
    pub bits: u32,
}

impl Event {
    /// Whether a product-point redraw may directly follow this event: only a
    /// layer's product sample, whose redraws use no nonce and no schedule event.
    pub fn admits_redraw(&self) -> bool {
        matches!(
            (self.phase, self.action),
            (Phase::Product { .. }, Action::Sample { coordinate: 0, .. })
        )
    }

    /// The granular challenge rows of the Keccak GKR, using this event's actual grind bits.
    /// Absorptions and later coordinates of a contiguous vector add no row.
    pub fn challenge_row(&self) -> Option<ChallengeRow> {
        let Action::Sample {
            coordinate: 0,
            bits,
        } = self.action
        else {
            return None;
        };
        let (degree, _) = challenge_policy(self.phase)?;
        Some(ChallengeRow {
            phase: self.phase,
            degree,
            bits,
        })
    }
}

fn challenge_policy(phase: Phase) -> Option<(usize, ChallengeSetSize)> {
    let degree = match phase {
        Phase::InitialVector => 16,
        Phase::Product { .. } => 46,
        Phase::PackSegment { .. } | Phase::Position { .. } => 3,
        Phase::Beta { .. }
        | Phase::MiddleRound { .. }
        | Phase::InputPack { .. }
        | Phase::InputSlot { .. } => 2,
        Phase::SliceVector => 6,
        Phase::NativeLabel
        | Phase::NativeShape
        | Phase::OutputLanes
        | Phase::FirstScalar
        | Phase::Terminal { .. }
        | Phase::MiddleWord
        | Phase::Slices => return None,
    };
    let challenges = if matches!(phase, Phase::Product { .. }) {
        PRODUCT_CHALLENGE_SET
    } else {
        FULL_CHALLENGE_SET
    };
    Some((degree, challenges))
}

#[expect(
    clippy::expect_used,
    reason = "Keccak's fixed degrees and challenge sets are within the grinding law's domain"
)]
pub fn difficulty(phase: Phase) -> u32 {
    let Some((loss, challenges)) = challenge_policy(phase) else {
        return 0;
    };
    grind_bits_for_loss(loss as u64, challenges, SECURITY_BITS)
        .expect("admitted Keccak challenge policy")
}

/// Exact Keccak GKR calls and grinding sites; only the specified depth 12 is admitted.
pub fn event_schedule(shape: Shape) -> Result<Vec<Event>, Error> {
    event_schedule_with_ticks(shape, 0)
}

/// Exact challenger calls when selected layers take their rounds from ticks.
pub fn event_schedule_with_ticks(shape: Shape, ticked: u32) -> Result<Vec<Event>, Error> {
    let schedule = EventSchedule::new(shape, ticked)?;
    Ok(build_events(schedule.shape, schedule.ticked))
}

/// Canonical replay events for a native shape and its ticked layers, shared by wire admission
/// and replay.
#[derive(Debug)]
pub struct EventSchedule {
    shape: Shape,
    ticked: u32,
    events: OnceLock<Vec<Event>>,
    nonce_bits: OnceLock<Option<Arc<[GrindBits]>>>,
}

impl EventSchedule {
    const DEPTH: usize = 12;

    pub fn new(shape: Shape, ticked: u32) -> Result<Self, Error> {
        if shape.depth() != Self::DEPTH || shape.ticked_layers(ticked).is_none() {
            return Err(Error::Shape);
        }
        Ok(Self {
            shape,
            ticked,
            events: OnceLock::new(),
            nonce_bits: OnceLock::new(),
        })
    }

    /// Reuse replay data across admissions of the same native shape and tick plan.
    pub fn shared(shape: Shape, ticked: u32) -> Result<&'static Self, Error> {
        const SHAPES: usize = Shape::MAX_LOG_INSTANCES - Shape::MIN_LOG_INSTANCES + 1;
        const TICKS: usize = EventSchedule::DEPTH + 1;
        static SCHEDULES: [[OnceLock<EventSchedule>; TICKS]; SHAPES] =
            [const { [const { OnceLock::new() }; TICKS] }; SHAPES];

        let schedule = Self::new(shape, ticked)?;
        let index = shape.n_log() - Shape::MIN_LOG_INSTANCES;
        let ticks = shape.ticked_layers(ticked).ok_or(Error::Shape)?;
        Ok(SCHEDULES[index][ticks].get_or_init(|| schedule))
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Ordered calls, including framing, with layer rounds omitted where ticks own them.
    pub fn events(&self) -> &[Event] {
        self.events
            .get_or_init(|| build_events(self.shape, self.ticked))
    }

    /// Canonical nonzero nonce widths in replay order.
    pub fn nonce_bits(&self) -> Result<Arc<[GrindBits]>, Error> {
        self.nonce_bits
            .get_or_init(|| {
                self.events()
                    .iter()
                    .filter_map(|event| match event.action {
                        Action::Sample { bits, .. } if bits != 0 => Some(GrindBits::new(bits)),
                        Action::Label | Action::Observe { .. } | Action::Sample { .. } => None,
                    })
                    .collect()
            })
            .clone()
            .ok_or(Error::NonceEncoding)
    }
}

impl PartialEq for EventSchedule {
    fn eq(&self, other: &Self) -> bool {
        (self.shape, self.ticked) == (other.shape, other.ticked)
    }
}
impl Eq for EventSchedule {}

fn build_events(shape: Shape, ticked: u32) -> Vec<Event> {
    let mut events = Vec::new();
    for (phase, messages, samples) in gkr_phases_with_ticks(shape, ticked) {
        if phase == Phase::NativeLabel {
            events.push(Event {
                phase,
                action: Action::Label,
            });
        }
        events.extend((0..messages).map(|message| Event {
            phase,
            action: Action::Observe { message },
        }));
        events.extend((0..samples).map(|coordinate| Event {
            phase,
            action: Action::Sample {
                coordinate,
                bits: if coordinate == 0 {
                    difficulty(phase)
                } else {
                    0
                },
            },
        }));
    }
    events
}
