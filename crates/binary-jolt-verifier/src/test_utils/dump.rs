//! Ordered, lossless observations of a single native public-program replay.

use crate::{
    commitment::{BitsCommitmentScheme, BitsGeometry},
    error::BinaryJoltVerifierError,
    grinding::{FrontEndSite, GrindBits, PhaseTable, PlanEntry},
    ids::OpeningId,
    statement::CheckedInputs,
    transcript::{ProtocolTag, RecordedTranscript, SessionTranscript},
    verifier::{replay_bytes, Bytes, Single, VerifyRequest},
    whir::{
        error::WhirPhase,
        fold::FoldChallenges,
        params::{OpeningSite, ParameterSet, TraceContext},
        WhirBits,
    },
};
use jolt_field::F128;
use jolt_transcript::RecordedGrind;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    thread::LocalKey,
};

mod openings;

/// A grind in transcript order, including native zero-bit phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    Native(FrontEndSite),
    Whir(OpeningSite),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Work {
    pub site: Site,
    pub bits: u32,
    pub nonce: Option<u64>,
}

/// Decode submitted words at the prover's absolute wire offsets. The verifier's
/// schedule supplies the difficulties even when replay rejects an earlier round.
pub fn decoded_work<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    proof: &[u8],
    mut offsets: impl Iterator<Item = usize>,
) -> Result<Vec<Work>, BinaryJoltVerifierError> {
    use crate::error::ProofDecodeError;
    let plan = PhaseTable::for_checked(checked)?;
    let mut word = || {
        let at = offsets.next().ok_or(ProofDecodeError::ProofShape)?;
        let bytes = proof
            .get(at..)
            .and_then(|s| s.first_chunk::<8>())
            .ok_or(ProofDecodeError::Truncated)?;
        Ok::<_, ProofDecodeError>(u64::from_le_bytes(*bytes))
    };
    let mut work = Vec::new();
    let mut native = |site, bits: Option<GrindBits>| {
        let nonce = bits.map(|_| word()).transpose()?;
        work.push(Work {
            site: Site::Native(site),
            bits: bits.map_or(0, |b| b.get().into()),
            nonce,
        });
        Ok::<_, ProofDecodeError>(())
    };
    for entry in plan.entries() {
        match *entry {
            PlanEntry::Phase {
                site,
                bits,
                ref tail,
                ..
            } => {
                if let Some(site) = site {
                    native(FrontEndSite::Phase(site), bits)?;
                }
                if let Some((site, _)) = tail {
                    native(FrontEndSite::Phase(*site), None)?;
                }
            }
            PlanEntry::Rounds {
                batch,
                first,
                count,
                bits,
                ..
            } => {
                for index in first..first + count {
                    native(FrontEndSite::Round { batch, index }, bits)?;
                }
            }
        }
    }
    if S::BACKEND_ID == WhirBits::BACKEND_ID {
        let id = checked
            .families()
            .registration_parameter_set()
            .and_then(|id| u8::try_from(id).ok())
            .ok_or(ProofDecodeError::Scheme)?;
        let parameters = ParameterSet::trace(id).map_err(|_| ProofDecodeError::Scheme)?;
        let schedule = TraceContext::new(
            BitsGeometry {
                log_rows: checked.log_T(),
            },
            parameters,
        )
        .map_err(|_| ProofDecodeError::ProofShape)?
        .into_schedule();
        for site in schedule.grind_sites(true, None) {
            if let OpeningSite::Grind {
                bits: Some(bits), ..
            } = site
            {
                work.push(Work {
                    site: Site::Whir(site),
                    bits: bits.get().into(),
                    nonce: Some(word()?),
                });
            }
        }
    }
    if offsets.next().is_some() {
        return Err(ProofDecodeError::ProofShape.into());
    }
    Ok(work)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd)]
pub struct Key {
    pub stage: &'static str,
    pub name: &'static str,
    pub index: usize,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum Value {
    Absorb {
        tag: Option<ProtocolTag>,
        bytes: Vec<u8>,
    },
    Squeeze(Vec<u8>),
    Challenges(Vec<F128>),
    Work {
        bits: u32,
        nonce: Option<u64>,
    },
    Fields(Vec<F128>),
    Opening {
        id: OpeningId,
        value: F128,
        point: Vec<F128>,
    },
    Positions(Vec<usize>),
    Bytes(Vec<u8>),
}

pub type Dump = Vec<(Key, Value)>;

pub(crate) struct Recorder {
    stage: &'static str,
    message: &'static str,
    entries: Vec<(&'static str, &'static str, Value)>,
    events: Vec<usize>,
    grinds: Vec<RecordedGrind>,
}

std::thread_local! {
    static ACTIVE: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

pub(crate) fn record(f: impl FnOnce(&mut Recorder)) {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(recorder) = slot {
            f(recorder);
        }
    });
}

fn scoped<T: 'static, R>(
    slot: &'static LocalKey<RefCell<Option<T>>>,
    value: T,
    run: impl FnOnce() -> R,
) -> R {
    struct Restore<T: 'static>(&'static LocalKey<RefCell<Option<T>>>, Option<T>);
    impl<T: 'static> Drop for Restore<T> {
        fn drop(&mut self) {
            drop(self.0.replace(self.1.take()));
        }
    }
    let _restore = Restore(slot, slot.replace(Some(value)));
    run()
}

pub(crate) mod mutation {
    use super::{scoped, BitsCommitmentScheme};
    use crate::{
        statement::CheckedInputs,
        transcript::{statement_instance, PayloadBuffer, PayloadError},
    };
    use std::{cell::RefCell, sync::Arc};

    #[derive(Clone)]
    pub(crate) enum Change {
        Instance(Arc<PayloadBuffer>),
        Message {
            remaining: usize,
            byte: usize,
            xor: Arc<[u8]>,
        },
    }

    std::thread_local! {
        static CHANGE: RefCell<Option<Change>> = const { RefCell::new(None) };
    }

    pub(crate) fn current() -> Option<Change> {
        CHANGE.with_borrow(Clone::clone)
    }

    pub(crate) fn apply(change: &mut Option<Change>, bytes: &mut [u8]) {
        let Some(Change::Message {
            remaining,
            byte,
            xor,
        }) = change
        else {
            return;
        };
        // Public prover grinding bypasses the script. Skip nonce absorbs on both sides.
        if bytes.len() == 8 {
            return;
        }
        if *remaining == 0 {
            for (target, mask) in bytes.iter_mut().skip(*byte).zip(xor.iter()) {
                *target ^= *mask;
            }
            *change = None;
        } else {
            *remaining -= 1;
        }
    }

    /// Bind the proof to another checked header while leaving prover self-checks intact.
    pub fn with_recorded_statement<S: BitsCommitmentScheme, R>(
        checked: &CheckedInputs<'_, S>,
        run: impl FnOnce() -> R,
    ) -> Result<R, PayloadError> {
        let instance = statement_instance(checked)?;
        Ok(scoped(&CHANGE, Change::Instance(Arc::new(instance)), run))
    }

    /// Each session owns its cursor, so rolling back a public trial restores it.
    pub fn with_recorded_change<R>(
        remaining: usize,
        byte: usize,
        xor: &[u8],
        run: impl FnOnce() -> R,
    ) -> R {
        scoped(
            &CHANGE,
            Change::Message {
                remaining,
                byte,
                xor: xor.into(),
            },
            run,
        )
    }
}

/// Replay a one-sheet RV64I public proof, retaining the prefix on rejection.
/// Member indices follow the batch declaration. Field blocks use transcript
/// order, and opening points use Rust's low-variable-first coordinates.
pub fn verify_dump<S: BitsCommitmentScheme>(
    request: VerifyRequest<S, Bytes<'_, S>, Single>,
) -> (Result<(), BinaryJoltVerifierError>, Dump) {
    capture(|| replay_bytes::<RecordedTranscript, _>(request).map(drop))
}

/// Resume observation at the counted opening boundary of a replayed prefix.
pub fn opening_dump<R>(
    prefix: &[(Key, Value)],
    transcript: &mut RecordedTranscript,
    run: impl FnOnce(&mut RecordedTranscript) -> R,
) -> (R, Dump) {
    capture(|| {
        record(|recorder| {
            for (key, value) in prefix {
                if matches!(value, Value::Work { .. }) {
                    continue;
                }
                if matches!(
                    value,
                    Value::Absorb { .. } | Value::Challenges(_) | Value::Squeeze(_)
                ) {
                    recorder.events.push(recorder.entries.len());
                }
                recorder.entries.push((key.stage, key.name, value.clone()));
            }
            assert_eq!(recorder.events.len(), transcript.events().len());
            recorder.stage("open");
        });
        let result = run(transcript);
        record(|recorder| recorder.sync(transcript));
        result
    })
}

fn capture<R>(run: impl FnOnce() -> R) -> (R, Dump) {
    scoped(
        &ACTIVE,
        Recorder {
            stage: "commit",
            message: "commitment",
            entries: Vec::new(),
            events: Vec::new(),
            grinds: Vec::new(),
        },
        || {
            let result = run();
            let dump = ACTIVE.take().map(Recorder::finish).unwrap_or_default();
            (result, dump)
        },
    )
}

impl Recorder {
    pub(crate) fn session(&mut self, id: &[u8], instance: &[u8]) {
        self.put("session", Value::Bytes(id.to_vec()));
        self.put("instance", Value::Bytes(instance.to_vec()));
    }

    pub(crate) fn reduction(&mut self, claim: F128, point: &[F128]) {
        self.scalar("claim.final", claim);
        self.fields("point", point);
        self.message("claimed");
    }

    pub(crate) fn stage(&mut self, stage: &'static str) {
        self.stage = stage;
        self.message = "input";
    }

    pub(crate) fn message(&mut self, name: &'static str) {
        self.message = name;
    }

    pub(crate) fn put(&mut self, name: &'static str, value: Value) {
        self.entries.push((self.stage, name, value));
    }

    pub(crate) fn fields(&mut self, name: &'static str, values: &[F128]) {
        self.put(name, Value::Fields(values.to_vec()));
    }

    pub(crate) fn scalar(&mut self, name: &'static str, value: F128) {
        self.fields(name, &[value]);
    }

    pub(crate) fn absorb(&mut self, bytes: &[u8]) {
        let tag = ProtocolTag::ALL
            .into_iter()
            .find(|tag| bytes == tag.bytes());
        let name = if bytes.len() == 8 {
            "nonce"
        } else if tag.is_some() && self.message == "input" {
            "tag"
        } else {
            self.message
        };
        self.events.push(self.entries.len());
        self.put(
            name,
            Value::Absorb {
                tag: tag.filter(|_| name == "tag"),
                bytes: bytes.to_vec(),
            },
        );
    }

    pub(crate) fn draw(&mut self, fields: &[F128]) {
        self.events.push(self.entries.len());
        self.put("draw", Value::Challenges(fields.to_vec()));
    }

    pub(crate) fn squeeze(&mut self, bytes: &[u8]) {
        self.events.push(self.entries.len());
        self.put("squeeze", Value::Squeeze(bytes.to_vec()));
    }

    pub(crate) fn sync(&mut self, transcript: &impl SessionTranscript) {
        self.grinds = transcript.recorded_grinds().to_vec();
    }

    pub(crate) fn round_message(&mut self, phase: WhirPhase) {
        self.message(if phase == WhirPhase::Closing {
            "whir.closing.round"
        } else {
            "whir.round"
        });
    }

    pub(crate) fn fold(&mut self, phase: WhirPhase, round: FoldChallenges) {
        let name = if phase == WhirPhase::Closing {
            "whir.closing.challenge"
        } else {
            "whir.fold"
        };
        match round {
            FoldChallenges::Scalar { a } => self.scalar(name, a),
            FoldChallenges::Affine { a, b } => self.fields(name, &[a, b]),
        }
    }

    pub(crate) fn positions(&mut self, positions: &[usize]) {
        self.put("whir.positions", Value::Positions(positions.to_vec()));
    }

    pub(crate) fn hints<'a>(
        &mut self,
        leaves: impl Iterator<Item = &'a [u64]>,
        digests: &[[u64; 4]],
    ) {
        let bytes = |words: &[u64]| {
            words
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        };
        self.put(
            "whir.leaves",
            Value::Bytes(leaves.flatten().flat_map(|x| x.to_le_bytes()).collect()),
        );
        self.put("whir.siblings", Value::Bytes(bytes(digests.as_flattened())));
    }

    fn finish(mut self) -> Dump {
        for grind in self.grinds.into_iter().rev() {
            let at = self
                .events
                .get(grind.event)
                .copied()
                .unwrap_or(self.entries.len());
            let stage = self.entries.get(at).map_or(self.stage, |entry| entry.0);
            self.entries.insert(
                at,
                (
                    stage,
                    "pow",
                    Value::Work {
                        bits: grind.bits,
                        nonce: grind.nonce,
                    },
                ),
            );
        }
        let mut indices = BTreeMap::new();
        let mut seen = BTreeSet::new();
        self.entries
            .into_iter()
            .map(|(stage, name, value)| {
                let index = indices.entry((stage, name)).or_insert(0);
                let key = Key {
                    stage,
                    name,
                    index: *index,
                };
                *index += 1;
                assert!(seen.insert(key), "duplicate dump key {key:?}");
                (key, value)
            })
            .collect()
    }
}
