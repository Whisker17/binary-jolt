//! Family projections in the resident Bytecode batch. A family binds its tables
//! once. All its members read the same local challenges where their windows overlap.

use std::ffi::c_void;
use std::fmt::Debug;

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::backend::MemoryBytecodeInputs;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::state::{PortReplayState, ProofScope};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::bitz::bridge::ports::{OwnedPortPrefix, PortPrefix};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{
    PhaseSite, PhaseTable, RoundBatch, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::proof::PortBatchProof;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::link::{binary, keccak_port::link::LINK_MEMBER_COUNT};
use binary_jolt_verifier::stages::reduce::ports::{prepare_ports, LateInputs, PortFamilies};
use binary_jolt_verifier::stages::router::cycles::ports::PortLinks;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;

use super::super::outer::Slots;
use super::super::ram::batch::{BoundMember, LocalStep, Projection};
use super::ScheduleError;
use crate::device::{DeviceTable, ExpandedTrace, ProofContext};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Family {
    Keccak(KeccakPartition),
    IntegerM,
    Binary { kind: u16 },
    BigintRecord { class: usize },
    Port { id: usize },
}

/// Members in verifier order. Only the sender writes the shared terminal fields.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Group {
    pub family: Family,
    pub degrees: Vec<Vec<usize>>,
    pub sender: usize,
    pub fields: usize,
}

impl Group {
    pub fn widths(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.degrees.len()).map(|i| if i == self.sender { self.fields } else { 0 })
    }

    /// The checked hosting includes the late port schedule and prepared integer rounds.
    pub fn for_statement<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Vec<Self>, ScheduleError> {
        let malformed = || ScheduleError::at(0, Failure::ClaimShape);
        let hosting = checked.hosting().map_err(|_| malformed())?;
        Self::for_descriptor(
            checked.families(),
            &hosting,
            checked.port_families(),
            checked.port_links(),
        )
    }

    /// Derives canonical Bytecode hosted groups directly from verifier-owned
    /// family, hosting, port-family, and port-link descriptors.
    pub fn for_descriptor(
        descriptor: &FamilyDescriptor,
        hosting: &Hosting,
        ports: &PortFamilies,
        links: &PortLinks,
    ) -> Result<Vec<Self>, ScheduleError> {
        let malformed = || ScheduleError::at(0, Failure::ClaimShape);
        let mut profiles = hosting.members(RoundBatch::Bytecode);
        let mut groups = Vec::new();
        let mut add = |family, count, sender, fields| {
            let degrees: Vec<_> = profiles.by_ref().take(count).map(<[_]>::to_vec).collect();
            if sender >= count || degrees.len() != count {
                return Err(malformed());
            }
            groups.push(Self {
                family,
                degrees,
                sender,
                fields,
            });
            Ok(())
        };
        // The Keccak GroupFlags check sends last. Binary and port carriers send first.
        for table in descriptor.keccak_ports() {
            add(
                Family::Keccak(table.shape.partition()),
                LINK_MEMBER_COUNT,
                LINK_MEMBER_COUNT - 1,
                table.shape.link_outputs().len(),
            )?;
        }
        if let Some(placement) = descriptor
            .integer_placement()
            .filter(|p| p.pointer().is_some() && p.log_records().is_some())
        {
            add(
                Family::IntegerM,
                1,
                0,
                PointerCertificate::planned_read_count(placement),
            )?;
        }
        for shape in binary::shapes(descriptor).map_err(|_| malformed())? {
            add(
                Family::Binary { kind: shape.kind() },
                shape.degrees().map_err(|_| malformed())?.len(),
                0,
                shape.record_outputs(),
            )?;
        }
        if let Some(placement) = descriptor.bigint_placement() {
            for class in placement.classes() {
                add(
                    Family::BigintRecord {
                        class: class.ordinal(),
                    },
                    1,
                    0,
                    BigintRecordReduction::planned_read_count(class),
                )?;
            }
        }
        if ports.families().len() != ports.schedule().fields.len() {
            return Err(malformed());
        }
        for (geometry, &fields) in ports.families().iter().zip(&ports.schedule().fields) {
            let id = geometry.id;
            let address = links.flags.iter().any(|link| link.family == id);
            let class = links.classes.iter().any(|link| link.family == id);
            // A class checks both LinkAddr and LinkWeights.
            let count =
                geometry.family.members().len() + usize::from(address) + 2 * usize::from(class);
            add(Family::Port { id }, count, 0, fields)?;
        }
        if profiles.next().is_some() {
            return Err(malformed());
        }
        Ok(groups)
    }
}

/// Proof-scoped leases and the public draws preceding the hosted prelude.
#[derive(Clone, Copy)]
pub struct Sources<'a> {
    pub context: &'a ProofContext,
    pub proof: ProofScope,
    pub trace: &'a ExpandedTrace,
    pub committed: Option<&'a DeviceTable<F128>>,
    pub upstream: &'a MemoryBytecodeInputs<'a>,
    pub before_host: &'a BinaryJoltTranscript,
    pub ports: &'a dyn PortChecks,
    pub port_replay: Option<&'a PortReplayState>,
    /// Shared full 32-width Lagrange interpolation table (`32 × 32 × 32` F128s) across port groups.
    pub port_interpolation: Option<&'a DeviceTable<F128>>,
    /// Shared fault latch (`u32[4]`, checked `fault[0] == 0` after `run_batch`) across port groups.
    pub port_fault: Option<&'a DeviceTable<u32>>,
    /// Shared RAM port `Prefix` tensor packet for `Pushed` port columns across port groups.
    pub port_prefix: Option<&'a DeviceTable<F128>>,
}

pub type CheckVisitor<'a> =
    dyn FnMut(&[&dyn HostedMember]) -> Result<(), BinaryJoltProverError> + 'a;

/// The port projection supplies the prefix and the transcript at the start
/// of the port draws, after any Keccak and binary draws.
pub struct PortReplay<'a, 'v> {
    pub prefix: Option<&'a PortPrefix<'a>>,
    pub r_bit: &'a [F128],
    pub late: LateInputs<'a>,
    pub transcript: &'a mut BinaryJoltTranscript,
    pub vectors: &'a mut VectorVerifier<'v>,
}

impl Sources<'_> {
    /// The first port sender verifies the whole suffix, including any Bigint
    /// prefix, regardless of which family supplied that sender.
    pub(crate) fn verify_port_suffix(
        &self,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let shape_err =
            || BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, Failure::ClaimShape)));
        let replay_state = self.port_replay.ok_or_else(shape_err)?;
        let r_bit = self
            .upstream
            .router_slots
            .x
            .get(..6)
            .ok_or_else(shape_err)?;
        let prefix = replay_state.prefix.as_ref().map(OwnedPortPrefix::as_prefix);
        let mut transcript = replay_state.clone_transcript();
        let mut vectors =
            VectorVerifier::planned(replay_state.nonces.clone(), replay_state.plan.clone());
        let replay = PortReplay {
            prefix: prefix.as_ref(),
            r_bit,
            late: LateInputs {
                draws: &self.upstream.router_cycles.ports,
                values: &replay_state.values,
                r_3: self.upstream.router_cycles.r_3(),
                keccak_addresses: &replay_state.keccak_addresses,
            },
            transcript: &mut transcript,
            vectors: &mut vectors,
        };
        self.ports
            .verify_ports(self.upstream, replay, wires, visit)?;
        vectors
            .finish()
            .map_err(|e| BinaryJoltVerifierError::from(e).into())
    }
}

/// Keeps the proof-time checked statement available to type-erased projections.
pub trait PortChecks {
    fn verify_ports(
        &self,
        upstream: &MemoryBytecodeInputs<'_>,
        replay: PortReplay<'_, '_>,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError>;

    /// Replays verifier-owned `prepare_ports` from the exact pre-port transcript
    /// state using `PhaseTable::hosted` and `VectorProver` for `PhaseSite::Ports`.
    fn verify_ports_prover(
        &self,
        upstream: &MemoryBytecodeInputs<'_>,
        prefix: Option<&PortPrefix<'_>>,
        late: LateInputs<'_>,
        transcript: &mut BinaryJoltTranscript,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError>;
}

impl<S: BitsCommitmentScheme> PortChecks for CheckedInputs<'_, S> {
    fn verify_ports(
        &self,
        upstream: &MemoryBytecodeInputs<'_>,
        replay: PortReplay<'_, '_>,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let proof = PortBatchProof {
            program_shape: Some(self.program_shape()),
            fields: wires.iter().map(|wire| wire.to_vec()).collect(),
        };
        let (result, _) = prepare_ports(
            self,
            (upstream.memory_read, upstream.memory_value),
            replay.prefix,
            (replay.r_bit, replay.late, Some(upstream.router_cycles)),
            Some(&proof),
            replay.transcript,
            replay.vectors,
            |_, checks| Ok(visit(checks)),
        )?;
        result
    }

    fn verify_ports_prover(
        &self,
        upstream: &MemoryBytecodeInputs<'_>,
        prefix: Option<&PortPrefix<'_>>,
        late: LateInputs<'_>,
        transcript: &mut BinaryJoltTranscript,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let hosting = self.hosting().map_err(BinaryJoltVerifierError::from)?;
        let table = PhaseTable::hosted(
            self.log_T(),
            self.layout(),
            self.program_shape().log_image_words(),
            &hosting,
        )
        .map_err(BinaryJoltVerifierError::from)?;
        let plan = table
            .planned_phases()
            .into_iter()
            .filter(|phase| phase.site() == PhaseSite::Ports)
            .collect();
        let mut vectors = VectorProver::for_statement(plan);
        let r_bit =
            upstream.router_slots.x.get(..6).ok_or_else(|| {
                BinaryJoltProverError::Device("missing router_slots r_bit".into())
            })?;
        let proof = PortBatchProof {
            program_shape: Some(self.program_shape()),
            fields: wires.iter().map(|wire| wire.to_vec()).collect(),
        };
        let (result, _) = prepare_ports(
            self,
            (upstream.memory_read, upstream.memory_value),
            prefix,
            (r_bit, late, Some(upstream.router_cycles)),
            Some(&proof),
            transcript,
            &mut vectors,
            |_, checks| Ok(visit(checks)),
        )?;
        let _ = vectors.finish().map_err(BinaryJoltVerifierError::from)?;
        result
    }
}

/// The scheduler reserves the largest request once for all groups. Scratch
/// expires after each enqueue. Persistent folds belong to the group's plan.
pub trait ProjectionPlan: Debug + Send + Sync {
    fn scratch_fields(&self) -> usize;

    /// Bind the proof's resident sources and any small challenge-dependent metadata.
    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError>;
}

pub trait ResidentProjection {
    /// Leases shared by the group's local members, including any fold banks.
    fn inputs(&self) -> Vec<&DeviceTable<F128>>;

    /// Enqueue on the given stream without synchronizing. The first active
    /// member may bind shared columns for all members at this challenge.
    fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure>;

    /// Visit this group's checks once while the verifier's borrows are live.
    /// For ports the first producer receives the entire port suffix and visits
    /// all its checks together, as required by the verifier's prepare_ports.
    fn with_checks(
        &self,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError>;
}

#[derive(Clone, Copy, Debug)]
pub enum Operation {
    /// Write the weighted compressed coefficients, followed by the linear term.
    Round { round: usize, degree: u8 },
    /// Write unweighted fields. Scalar members reach this step without a round.
    Outputs { fields: usize },
}

/// All pointers are device addresses valid for the duration of this stream submission.
pub struct Step<'a> {
    pub operation: Operation,
    pub destination: *mut c_void,
    pub stream: *mut c_void,
    pub scratch: Option<(*mut c_void, usize)>,
    pub(crate) slots: &'a Projection<'a, 'a>,
}

impl Step<'_> {
    pub fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        self.slots.input(table)
    }

    /// Includes the zero-extension scale from earlier idle rounds.
    pub fn coefficient(&self) -> Result<*const c_void, Failure> {
        if matches!(self.operation, Operation::Outputs { .. }) {
            return Err(Failure::UnsetValue);
        }
        self.slots.draw(0)
    }

    pub fn challenge(&self, round: usize) -> Result<*const c_void, Failure> {
        self.slots
            .draw(round.checked_add(1).ok_or(Failure::UnsetValue)?)
    }

    /// Previous common round's challenge (or the final batch challenge during `Outputs`).
    pub fn previous_challenge(&self) -> Option<*const c_void> {
        self.slots.previous_challenge()
    }
}

pub(crate) fn bind<'a>(
    producer: &'a dyn ResidentProjection,
    group: &'a Group,
    scratch: Option<&'a DeviceTable<F128>>,
) -> Vec<BoundMember<'a>> {
    group
        .degrees
        .iter()
        .enumerate()
        .map(|(member, degrees)| {
            let mut inputs = Vec::new();
            if member == 0 {
                inputs = producer.inputs();
                inputs.extend(scratch);
            }
            BoundMember {
                inputs,
                emit: Box::new(move |slots: &Projection<'_, '_>, local| {
                    let (operation, width) = match local {
                        LocalStep::Round(round) => {
                            let degree = degrees
                                .get(round)
                                .and_then(|&d| u8::try_from(d).ok())
                                .ok_or(Failure::RoundWidth)?;
                            (Operation::Round { round, degree }, degree)
                        }
                        LocalStep::Outputs { first: 0, len }
                            if member == group.sender && len == group.fields =>
                        {
                            (Operation::Outputs { fields: len }, 0)
                        }
                        LocalStep::Outputs { .. } => return Err(Failure::TableShape),
                    };
                    let (destination, stream) = slots.destination();
                    let scratch = scratch
                        .map(|table| slots.input(table).map(|p| (p.cast_mut(), table.len())))
                        .transpose()?;
                    let status = producer.enqueue(
                        member,
                        Step {
                            operation,
                            destination,
                            stream,
                            scratch,
                            slots,
                        },
                    )?;
                    Ok((status, width))
                }),
            }
        })
        .collect()
}
