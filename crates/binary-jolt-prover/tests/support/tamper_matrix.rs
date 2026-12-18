use binary_jolt_transcript::{schedule::Item, RegrindingTranscript};
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    bitz::{
        auxiliary::{AuxError, AuxSource},
        exponent::BitzError,
        front::FrontError,
        leaves::LeavesError,
        piop::PiopError,
        placement::commit_preamble,
        plan::BitzVersion,
        prime::{self, PrimeError},
    },
    commitment::{BitsCommitmentScheme, BitsGeometry},
    error::{BinaryJoltVerifierError, ProofDecodeError},
    hash_suite::HashSuite,
    preprocessing::VerifierPreprocessing,
    program::ProgramMode,
    proof::{
        admit_integer, inspect,
        stream::{ProofReads, ReadSection},
    },
    stages::reduce::cycles::columns::PARTIALS,
    statement::{CheckedInputs, Statement},
    transcript::{BinaryJoltTranscript, BinaryJoltVerifierTranscript},
    verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest},
    whir::{
        error::{WhirError, WhirPhase},
        join::JoinContext,
        join_schedule::Selection,
        params::{ParameterSet, TraceOpening},
        WhirBits,
    },
};

type Error = BinaryJoltVerifierError;

/// One changed field of an integer proof that carries an auxiliary root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tamper {
    TraceRoot,
    TraceSample,
    TraceLeaf,
    OpeningSample,
    StaticLeaf,
    AuxRoot,
    AuxSample,
    AuxLeaf,
    AuxReduction,
    Split,
}

impl Tamper {
    pub const ALL: [Self; 10] = [
        Self::TraceRoot,
        Self::TraceSample,
        Self::TraceLeaf,
        Self::OpeningSample,
        Self::StaticLeaf,
        Self::AuxRoot,
        Self::AuxSample,
        Self::AuxLeaf,
        Self::AuxReduction,
        Self::Split,
    ];
}

/// The two rejections of one tampered proof.
struct Rejection {
    /// A fresh prime nonce and fresh public PoW nonces at every grind site, so
    /// the change reaches its relation check.
    relation: Error,
    /// First honest outer coefficient or claim outside the reground field.
    invalid_outer_residue: Option<usize>,
    /// The production transcript. Replay, ordinary, integer and, for a keyed
    /// program, pinned verification must agree on the first failure.
    production: Error,
}

fn whir(error: &Error, expected: impl FnOnce(&WhirError) -> bool) -> bool {
    matches!(error, Error::Opening(source) if source.downcast_ref::<WhirError>().is_some_and(expected))
}

impl Rejection {
    /// Whether both rejections are the checks this matrix pins for `case`.
    fn expected(&self, case: Tamper) -> bool {
        let merkle =
            |error: &WhirError| matches!(error, WhirError::MerkleAuthentication { level: 0 });
        let (relation, production) = (&self.relation, &self.production);
        match case {
            // A changed root or commit sample reseeds the prime; the honest Fq rounds then fail.
            Tamper::TraceRoot | Tamper::TraceSample => {
                let expected = match self.invalid_outer_residue {
                    Some(offset) => matches!(
                        relation,
                        Error::Wire { at, error: ProofDecodeError::ProofShape } if *at == offset
                    ),
                    None => matches!(relation, Error::Integer(FrontError::Piop(PiopError::OuterCheck))),
                };
                expected && matches!(
                    production,
                    Error::Integer(FrontError::Prime(PrimeError::GrindFailed))
                )
            }
            Tamper::TraceLeaf | Tamper::StaticLeaf => {
                whir(relation, merkle) && whir(production, merkle)
            }
            // Both opening routes derive leaf and sibling counts from the fresh
            // positions. The stream has no transmitted counts to reject first.
            Tamper::OpeningSample => {
                whir(relation, merkle) && whir(production, |error| {
                    matches!(
                        error,
                        WhirError::PhaseProofOfWork {
                            phase: WhirPhase::Positions,
                            level: 0,
                            round: 0
                        }
                    )
                })
            }
            Tamper::AuxRoot | Tamper::AuxSample => {
                matches!(
                    relation,
                    Error::Integer(FrontError::Exponent(BitzError::LayerProduct { layer: 0 }))
                ) && matches!(
                    production,
                    Error::Integer(FrontError::Exponent(BitzError::Transcript(_)))
                )
            }
            Tamper::AuxLeaf => [relation, production].into_iter().all(|error| {
                matches!(
                    error,
                    Error::Integer(FrontError::Auxiliary(AuxError::Whir(
                        WhirError::MerkleAuthentication { level: 0 }
                    )))
                )
            }),
            Tamper::AuxReduction => [relation, production].into_iter().all(|error| {
                matches!(error, Error::Batch { batch: "spartan.outer", source }
                    if matches!(source.as_ref(), Error::TerminalMismatch { batch: "spartan.outer" }))
            }),
            Tamper::Split => [relation, production].into_iter().all(|error| {
                matches!(
                    error,
                    Error::Integer(FrontError::Leaves(LeavesError::SplitSum { claim: 0 }))
                )
            }),
        }
    }
}

/// Offsets come from the honest execution. A changed proof cannot select its own mutation.
pub struct Subject<'a> {
    preprocessing: &'a VerifierPreprocessing<WhirBits>,
    statement: &'a Statement,
    wire: Vec<u8>,
    items: Vec<Item>,
    reads: ProofReads,
}

impl<'a> Subject<'a> {
    pub fn new(
        preprocessing: &'a VerifierPreprocessing<WhirBits>,
        statement: &'a Statement,
        wire: Vec<u8>,
        items: Vec<Item>,
    ) -> Self {
        let reads = ProofReads::capture(|| {
            verify(VerifyRequest::bytes(
                preprocessing,
                statement,
                &wire,
                ByteAdmission::Execution,
                Single::default(),
            ))
        })
        .unwrap();
        let subject = Self {
            preprocessing,
            statement,
            wire,
            items,
            reads,
        };
        let admitted = admit_integer(
            &subject.wire,
            preprocessing,
            statement,
            AdvicePolicy::Forbid,
            None,
        )
        .unwrap();
        let mode = preprocessing.program().mode();
        let opening = admitted.checked().trace_opening();
        assert!(
            matches!(
                (mode, opening),
                (ProgramMode::Public, TraceOpening::BeforeAuxiliary)
                    | (ProgramMode::Committed, TraceOpening::Committed { .. })
            ),
            "{mode:?} selected {opening:?}"
        );
        let plan = admitted
            .checked()
            .prepared_integer()
            .unwrap()
            .plan()
            .unwrap();
        assert!(
            AuxSource::new(&plan.schedule.levels, plan.schedule.aux.as_ref())
                .unwrap()
                .is_some()
        );
        let _ = replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
            preprocessing,
            statement,
            &subject.wire,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .unwrap();
        subject.paths(&subject.wire, Ok(()));
        subject
    }

    fn first(&self, label: &str) -> Option<usize> {
        self.items
            .iter()
            .find(|item| item.label == label)
            .map(|item| item.range.start)
    }

    fn tampered(&self, case: Tamper) -> Option<Vec<u8>> {
        let mut bytes = self.wire.clone();
        let at = match case {
            Tamper::TraceRoot => self.first("trace.commitment")?,
            Tamper::TraceSample => self.first("trace.commitment.samples")?,
            Tamper::TraceLeaf | Tamper::StaticLeaf => {
                let admitted = admit_integer(
                    &self.wire,
                    self.preprocessing,
                    self.statement,
                    AdvicePolicy::Forbid,
                    None,
                )
                .unwrap();
                return change_original_opening(
                    &mut bytes,
                    &self.items,
                    case == Tamper::StaticLeaf,
                    admitted.checked(),
                )
                .then_some(bytes);
            }
            Tamper::OpeningSample => self.reads.main_opening_sample()?,
            Tamper::AuxRoot => self.first("bitz.auxiliary")?,
            Tamper::AuxSample => self.first("bitz.auxiliary.samples")?,
            Tamper::AuxLeaf => {
                let start = self.reads.section_start(ReadSection::AuxiliaryOpening)?;
                self.items
                    .iter()
                    .find(|item| item.label == "whir.leaves" && item.range.start >= start)?
                    .range
                    .start
            }
            Tamper::AuxReduction => {
                self.items
                    .iter()
                    .rev()
                    .filter(|item| item.label == "spartan.outer" && item.kind == "output")
                    .nth(PARTIALS - 1)?
                    .range
                    .start
            }
            Tamper::Split => self.first("bitz.splits")?,
        };
        bytes[at] ^= 1;
        Some(bytes)
    }

    // Prime projection is checked separately from the public transcript PoW sites.
    fn regrind_prime(&self, bytes: &mut [u8]) -> u128 {
        let admitted = admit_integer(
            bytes,
            self.preprocessing,
            self.statement,
            AdvicePolicy::Forbid,
            None,
        )
        .unwrap();
        let checked = admitted.checked();
        let geometry = BitsGeometry {
            log_rows: checked.families().placement().log_rows(),
        };
        let header = admitted.header();
        let commitment = WhirBits::read_stream_commitment(
            &mut header.stream(),
            geometry,
            checked.trace_opening(),
            header.parameter_set(),
        )
        .unwrap();
        let plan = checked.prepared_integer().unwrap().plan().unwrap();
        let mut transcript =
            commit_preamble::<WhirBits, BinaryJoltTranscript>(checked, header.parameter_set())
                .unwrap();
        let _ = WhirBits::verify_commit(
            &(),
            HashSuite::Sha3_256,
            geometry,
            checked.trace_opening(),
            &commitment,
            &mut transcript,
        )
        .unwrap();
        let prime =
            prime::prove_planned(&mut transcript, &plan.schedule, &BitzVersion::DEFAULT).unwrap();
        assert_eq!(prime.nonce.is_some(), self.first("integer.prime").is_some());
        if let Some(word) = prime.nonce {
            let at = self.first("integer.prime").unwrap();
            bytes[at..at + 8].copy_from_slice(&u64::from(word).to_le_bytes());
        }
        prime.modulus.value()
    }

    fn invalid_outer_residue(&self, q: u128) -> Option<usize> {
        let last = self
            .items
            .iter()
            .rposition(|item| item.label == "integer.piop.claims")
            .unwrap();
        self.items[..=last]
            .iter()
            .filter(|item| item.kind == "residue")
            .find(|item| {
                u128::from_le_bytes(self.wire[item.range.clone()].try_into().unwrap()) >= q
            })
            .map(|item| item.range.start)
    }

    /// Checks that every entry point rejects `case` with its pinned check;
    /// `false` when the proof has no such field.
    pub fn check(&self, case: Tamper) -> bool {
        let Some(rejection) = self.reject(case) else {
            return false;
        };
        let mode = self.preprocessing.program().mode();
        assert!(
            rejection.expected(case),
            "{mode:?} {case:?}: {:?} / {:?}",
            rejection.relation,
            rejection.production
        );
        true
    }

    fn reject(&self, case: Tamper) -> Option<Rejection> {
        let wire = self.tampered(case)?;
        let mut reground = wire.clone();
        let q = self.regrind_prime(&mut reground);
        let relation = replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
            self.preprocessing,
            self.statement,
            &reground,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .err()
        .unwrap_or_else(|| panic!("{case:?}: accepted with fresh public PoW nonces"));
        let production =
            replay_bytes::<BinaryJoltVerifierTranscript<'static>, _>(VerifyRequest::bytes(
                self.preprocessing,
                self.statement,
                &wire,
                ByteAdmission::Execution,
                Single::default(),
            ))
            .err()
            .unwrap_or_else(|| panic!("{case:?}: accepted natively"));
        self.paths(&wire, Err(format!("{production:?}")));
        Some(Rejection {
            relation,
            invalid_outer_residue: self.invalid_outer_residue(q),
            production,
        })
    }

    fn paths(&self, wire: &[u8], expected: Result<(), String>) {
        let (preprocessing, statement) = (self.preprocessing, self.statement);
        let outcome = |result: Result<(), Error>| result.map_err(|error| format!("{error:?}"));
        assert_eq!(
            outcome(verify(VerifyRequest::bytes(
                preprocessing,
                statement,
                wire,
                ByteAdmission::Execution,
                Single::default()
            ))),
            expected,
            "ordinary"
        );
        let mut decoded = false;
        let borrowed = verify(
            VerifyRequest::bytes(
                preprocessing,
                statement,
                wire,
                ByteAdmission::Integer,
                Single::default(),
            )
            .on_decoded(|| {
                decoded = true;
            }),
        );
        assert!(decoded, "borrowed decode");
        assert_eq!(outcome(borrowed), expected, "borrowed");
        if preprocessing.key().is_none() {
            return;
        }
        let recipe = admit_integer(
            &self.wire,
            preprocessing,
            statement,
            AdvicePolicy::Forbid,
            None,
        )
        .unwrap()
        .pinned_recipe()
        .unwrap();
        let mut decoded = false;
        let pinned = verify(
            VerifyRequest::bytes(
                preprocessing,
                statement,
                wire,
                ByteAdmission::PinnedInteger(recipe),
                Single::default(),
            )
            .on_decoded(|| {
                decoded = true;
            }),
        );
        assert!(decoded, "pinned decode");
        assert_eq!(outcome(pinned), expected, "pinned");
    }
}

/// In a join the two prefixes precede both entrance hint blocks.
pub fn change_original_opening(
    wire: &mut [u8],
    items: &[Item],
    static_source: bool,
    checked: &CheckedInputs<'_, WhirBits>,
) -> bool {
    let index = if let TraceOpening::Committed { statics } = checked.trace_opening() {
        let header = inspect(wire, checked.preprocessing(), checked.statement()).unwrap();
        let (selection, schedule) = Selection::committed(JoinContext {
            geometry: BitsGeometry {
                log_rows: checked.families().placement().log_rows(),
            },
            static_geometry: statics,
            parameters: ParameterSet::trace(header.parameter_set()).unwrap(),
        })
        .unwrap();
        match (selection, static_source) {
            (Selection::TwoRecursions, false) => 0,
            (Selection::TwoRecursions, true) => schedule.levels().len(),
            (Selection::Join(plan), false) if plan.trace_count == 1 => plan.static_count - 1,
            (Selection::Join(_), false) => 0,
            (Selection::Join(plan), true) if plan.static_count == 1 => plan.trace_count,
            (Selection::Join(plan), true) => plan.trace_count - 1,
        }
    } else if static_source {
        return false;
    } else {
        0
    };
    let leaf = items
        .iter()
        .filter(|item| item.label == "whir.leaves")
        .nth(index)
        .unwrap();
    wire[leaf.range.start] ^= 1;
    true
}
