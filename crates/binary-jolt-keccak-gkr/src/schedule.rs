use crate::keccak::{LANES, LANE_VARS, LOCAL_VARS, WORD_VARS};
use crate::Shape;

/// A step in the GKR reduction's transcript. Layers count backward from the output.
/// Round indices count coordinates from the start of their sumcheck phase.
/// The initial vector draws segment then lane coordinates. The first scalar
/// binds the committed contribution to the initial claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(
    missing_docs,
    reason = "layer and round coordinates are documented on Phase"
)]
pub enum Phase {
    NativeLabel,
    NativeShape,
    OutputLanes,
    InitialVector,
    FirstScalar,
    Product { layer: usize },
    PackSegment { layer: usize, round: usize },
    Position { layer: usize, round: usize },
    Terminal { layer: usize },
    Beta { layer: usize },
    MiddleRound { round: usize },
    MiddleWord,
    InputPack { round: usize },
    InputSlot { round: usize },
    Slices,
    SliceVector,
}

/// Shape-level phases in proof order, with the field-message and sample counts for each phase.
/// A filtered product draw counts as one sample.
#[must_use]
pub fn gkr_phases(shape: Shape) -> Vec<(Phase, usize, usize)> {
    gkr_phases_with_ticks(shape, 0)
}

/// Shared layers keep only the product polynomial and their terminal values.
#[must_use]
pub fn gkr_phases_with_ticks(shape: Shape, ticked: u32) -> Vec<(Phase, usize, usize)> {
    let mut phases = vec![
        (Phase::NativeLabel, 0, 0),
        (Phase::NativeShape, 2, 0),
        (Phase::OutputLanes, LANES, 0),
        (Phase::InitialVector, 0, shape.seg_log() + LANE_VARS),
    ];
    if shape.segments() > 1 {
        phases.push((Phase::FirstScalar, 1, 0));
    }
    for layer in 0..shape.depth() {
        let shared = ticked & (1 << layer) != 0;
        phases.push((Phase::Product { layer }, 47, if shared { 3 } else { 1 }));
        if !shared {
            phases.extend(
                (0..shape.y_vars()).map(|round| (Phase::PackSegment { layer, round }, 2, 1)),
            );
            phases.extend((0..LOCAL_VARS).map(|round| (Phase::Position { layer, round }, 3, 1)));
        }
        phases.extend([
            (Phase::Terminal { layer }, 3, 0),
            (Phase::Beta { layer }, 0, 1),
        ]);
    }
    if shape.segments() > 1 {
        phases.extend((0..shape.slot_log()).map(|round| (Phase::MiddleRound { round }, 2, 1)));
        phases.push((Phase::MiddleWord, 1, 0));
    }
    phases.extend((0..4).map(|round| (Phase::InputPack { round }, 2, 1)));
    phases.extend((0..shape.slot_log()).map(|round| (Phase::InputSlot { round }, 2, 1)));
    phases.extend([
        (Phase::Slices, 1 << WORD_VARS, 0),
        (Phase::SliceVector, 0, WORD_VARS),
    ]);
    phases
}

#[cfg(feature = "prover")]
mod builder {
    use super::{gkr_phases_with_ticks, Phase, Shape, LANES};
    use crate::transcript::PRODUCT_REDRAWS;
    use crate::GKR_DOMAIN;
    use binary_jolt_transcript::schedule::{
        Channel, Error, Failure, FieldPredicate, FieldSource, Op, RoundEncoding, RoundForm,
        Schedule, ValueRange,
    };

    /// The caller's transcript framing and proof-of-work policy.
    #[derive(Clone, Copy)]
    pub struct TranscriptPolicy {
        /// Word to absorb before the length-framed native domain label, if any.
        pub label_prefix: Option<u64>,
        /// Word to absorb before each field message, if any.
        pub field_prefix: Option<u64>,
        /// Proof-of-work difficulty before the first draw of a phase.
        pub grind_bits: fn(Phase) -> u32,
    }

    #[derive(Clone, Copy)]
    pub(crate) enum Computed {
        Message {
            phase: Phase,
            index: usize,
        },
        Claim {
            phase: Phase,
            challenge: Option<u32>,
        },
    }

    #[derive(Clone, Copy)]
    pub(crate) struct Task {
        pub(crate) phase: Phase,
        pub(crate) challenge: u32,
    }

    /// GKR schedule and the producer's slot assignments.
    pub struct GkrSchedule {
        pub(crate) schedule: Schedule,
        pub(crate) shape: Shape,
        pub(crate) fields: Vec<Option<Computed>>,
        pub(crate) tasks: Vec<Task>,
        pub(crate) initial: ValueRange,
        pub(crate) slices: ValueRange,
        pub(crate) boundaries: Vec<usize>,
        pub(crate) ticked: u32,
    }

    impl GkrSchedule {
        pub(crate) const LAYER_PARTS: usize = 4;

        /// Transcript operations over all layers and openings.
        #[must_use]
        pub fn schedule(&self) -> &Schedule {
            &self.schedule
        }
    }

    struct Builder {
        policy: TranscriptPolicy,
        ops: Vec<Op>,
        fields: Vec<Option<Computed>>,
        tasks: Vec<Task>,
        nonces: u32,
    }

    impl Builder {
        // Even the maximum Shape admits fewer than 4096 fields, rounds, or tasks.
        fn fields(&mut self, count: usize, producer: Option<Computed>) -> ValueRange {
            let start = self.fields.len() as u32;
            self.fields.extend(std::iter::repeat_n(producer, count));
            ValueRange {
                start,
                len: count as u32,
            }
        }

        fn absorb(&mut self, start: u32, source: FieldSource) {
            if let Some(word) = self.policy.field_prefix {
                self.ops.push(Op::AbsorbWord(word));
            }
            self.ops.push(Op::Absorb {
                channel: Channel::Public,
                values: ValueRange { start, len: 1 },
                source,
            });
        }

        fn absorb_fields(&mut self, phase: Phase, count: usize) {
            for index in 0..count {
                let (slot, source) = match phase {
                    Phase::NativeShape => (index as u32, FieldSource::Slots),
                    Phase::OutputLanes => (2 + index as u32, FieldSource::Slots),
                    _ => {
                        let field = self.fields(1, Some(Computed::Message { phase, index }));
                        (field.start, FieldSource::Computed)
                    }
                };
                self.absorb(slot, source);
            }
        }

        fn init(&mut self, phase: Phase, challenge: Option<u32>) {
            let from = self
                .fields(1, Some(Computed::Claim { phase, challenge }))
                .start;
            self.ops.push(Op::InitClaim {
                from,
                source: FieldSource::Computed,
            });
        }

        fn draw(&mut self, phase: Phase, count: usize) -> ValueRange {
            let into = self.fields(count, None);
            let bits = (self.policy.grind_bits)(phase);
            if bits != 0 {
                self.ops.push(Op::Grind {
                    bits,
                    nonce: self.nonces,
                });
                self.nonces += 1;
            }
            if matches!(phase, Phase::Product { .. }) {
                self.ops.push(Op::SqueezeFiltered {
                    into: into.start,
                    predicate: FieldPredicate::OutsideSubfield64,
                    max_draws: (1 + PRODUCT_REDRAWS) as u32,
                });
            } else {
                self.ops.push(Op::Squeeze { into });
            }
            into
        }

        fn task(&mut self, computation: Task) {
            self.ops.push(Op::Compute {
                task: self.tasks.len() as u32,
            });
            self.tasks.push(computation);
        }

        fn round(
            &mut self,
            phase: Phase,
            form: RoundForm,
            encoding: RoundEncoding,
            first_scalar: Option<u32>,
        ) -> Result<(), Error> {
            match phase {
                Phase::MiddleRound { round: 0 } => {
                    let from = first_scalar.ok_or(Error {
                        op_index: self.ops.len(),
                        kind: Failure::UnsetValue,
                    })?;
                    self.ops.push(Op::InitClaim {
                        from,
                        source: FieldSource::Slots,
                    });
                }
                Phase::InputPack { round: 0 } => self.init(phase, None),
                _ => {}
            }
            self.ops.push(Op::AbsorbRound {
                round: self.tasks.len() as u32,
                form,
                encoding,
            });
            Ok(())
        }
    }

    /// Build the schedule from validated geometry and the caller's transcript policy.
    ///
    /// # Errors
    /// Returns a schedule error if any slot or operation violates the executor's layout.
    pub fn gkr_schedule(shape: Shape, policy: TranscriptPolicy) -> Result<GkrSchedule, Error> {
        gkr_schedule_with_ticks(shape, policy, 0)
    }

    /// Build a schedule whose selected layers use an external round channel.
    ///
    /// # Errors
    /// Returns a schedule error when an operation violates the executor's layout.
    #[expect(
        clippy::too_many_lines,
        reason = "one pass emits the ordered operations and records their boundaries"
    )]
    pub fn gkr_schedule_with_ticks(
        shape: Shape,
        policy: TranscriptPolicy,
        ticked: u32,
    ) -> Result<GkrSchedule, Error> {
        if shape.ticked_layers(ticked).is_none() {
            return Err(Error {
                op_index: 0,
                kind: Failure::TableShape,
            });
        }
        let mut builder = Builder {
            policy,
            ops: Vec::new(),
            fields: Vec::new(),
            tasks: Vec::new(),
            nonces: 0,
        };
        let encoding = policy
            .field_prefix
            .map_or(RoundEncoding::Private, |prefix| {
                RoundEncoding::PublicWords { prefix }
            });
        let instance = 2 + LANES;
        builder.fields(instance + shape.n_log(), None);
        let mut first_scalar = None;
        let mut initial = None;
        let mut pack = (instance + 4) as u32;
        let mut slices = None;
        let mut boundaries = Vec::with_capacity(GkrSchedule::LAYER_PARTS * shape.depth() + 1);
        for (phase, messages, samples) in gkr_phases_with_ticks(shape, ticked) {
            if matches!(phase, Phase::Terminal { layer } if ticked & (1 << layer) != 0) {
                boundaries.push(builder.ops.len());
            }
            if matches!(
                phase,
                Phase::Product { .. }
                    | Phase::PackSegment { round: 0, .. }
                    | Phase::Terminal { .. }
                    | Phase::Beta { .. }
            ) || (shape.segments() > 1 && phase == (Phase::MiddleRound { round: 0 }))
                || (shape.segments() == 1 && phase == (Phase::InputPack { round: 0 }))
            {
                boundaries.push(builder.ops.len());
            }
            if phase == Phase::NativeLabel {
                builder.ops.extend(policy.label_prefix.map(Op::AbsorbWord));
                builder.ops.push(Op::AbsorbBytes(GKR_DOMAIN));
                continue;
            }
            let form = match phase {
                Phase::PackSegment { round, .. } => Some(RoundForm::EqualityFactored {
                    coordinate: pack + round as u32,
                }),
                Phase::MiddleRound { .. }
                | Phase::Position { .. }
                | Phase::InputPack { .. }
                | Phase::InputSlot { .. } => Some(RoundForm::Plain { degree: messages }),
                _ => None,
            };
            if let Some(form) = form {
                builder.round(phase, form, encoding, first_scalar)?;
            } else {
                if phase == Phase::FirstScalar {
                    first_scalar = Some(builder.fields.len() as u32);
                }
                builder.absorb_fields(phase, messages);
            }
            if samples == 0 {
                continue;
            }
            let into = builder.draw(
                phase,
                if matches!(phase, Phase::Product { .. }) {
                    1
                } else {
                    samples
                },
            );
            let challenge = into.start;
            match phase {
                Phase::InitialVector => initial = Some(into),
                Phase::SliceVector => {
                    slices = Some(into);
                    builder.task(Task { phase, challenge });
                }
                Phase::Product { .. } => {
                    builder.init(phase, Some(challenge));
                    if samples > 1 {
                        let into = builder.fields(samples - 1, None);
                        builder.ops.push(Op::Squeeze { into });
                    }
                }
                _ => {
                    if let Phase::PackSegment { round, .. } = phase {
                        if round + 1 == shape.y_vars() {
                            pack = challenge - round as u32;
                        }
                    }
                    builder.task(Task { phase, challenge });
                }
            }
        }
        let (initial, slices) = initial.zip(slices).ok_or(Error {
            op_index: builder.ops.len(),
            kind: Failure::TableShape,
        })?;
        let mut schedule = Schedule::builder(builder.fields.len() as u32, 0, builder.nonces);
        for op in builder.ops {
            schedule.push(op)?;
        }
        Ok(GkrSchedule {
            schedule: schedule.build(None)?,
            shape,
            fields: builder.fields,
            tasks: builder.tasks,
            initial,
            slices,
            boundaries,
            ticked,
        })
    }
}

#[cfg(feature = "prover")]
pub(crate) use builder::Computed;
#[cfg(feature = "prover")]
pub use builder::{gkr_schedule, gkr_schedule_with_ticks, GkrSchedule, TranscriptPolicy};
