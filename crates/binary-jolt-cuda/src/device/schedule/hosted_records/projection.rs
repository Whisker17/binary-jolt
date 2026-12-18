//! `ProjectionPlan` / `ResidentProjection` implementation for `Family::Keccak`
//! and `Family::Binary` groups inside `RecordBytecodeLayout`, executing
//! directly on `cuda/device/hosted_records.cu` via [`RecordImage::lower_strict`]
//! and [`RecordCore`].

use std::ops::RangeInclusive;

use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::link::keccak::port_link::link_member_columns;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::link::binary::gf::RecordReduction;
use binary_jolt_verifier::stages::link::binary::shapes as binary_shapes;
use binary_jolt_verifier::stages::link::keccak_port::link::{
    KeccakPortLinkDraw, LinkCheck, LinkMember, LinkOutput,
};
use binary_jolt_verifier::stages::link::pointer::{MirrorCoefficients, PointerLayout};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;

use super::super::bytecode::projection::{
    CheckVisitor, Family, Group, Operation, ProjectionPlan, ResidentProjection, Sources, Step,
};
use super::lower::{binary_equality_chunks, LeafShape, MemberShape, OutputShape};
use super::{Cuda, RecordCaps, RecordCore, RecordImage, RecordRegions, RecordStep};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, GpuError, Shape, TableId};

const ZERO: F128 = F128::from_raw(0);

fn invalid() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

fn device_err(msg: &'static str) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(msg.into())
}

fn zero_mirror(layout: &PointerLayout) -> Vec<MirrorCoefficients> {
    layout
        .chunks()
        .iter()
        .map(|chunk| MirrorCoefficients {
            mirror: layout.needs_mirror(chunk).then_some(ZERO),
            padding: ZERO,
        })
        .collect()
}

#[derive(Clone, Copy, Debug)]
struct MemberSlot {
    inputs: TableId<F128>,
    meta: TableId<F128>,
    levels: TableId<F128>,
    caps: RecordCaps,
}

/// Arena plan for one `Keccak` or `Binary` group inside `RecordBytecodeLayout`.
#[derive(Debug)]
pub struct HostedRecordProjectionPlan {
    group: Group,
    members: Vec<MemberSlot>,
    scratch: TableId<F128>,
    scratch_cap: usize,
}

impl HostedRecordProjectionPlan {
    /// Bounds [`RecordImage::lower_strict`] with full prefixes and all terms.
    /// Short prefixes reduce input and fold storage. Zero columns can also
    /// remove terms and their metadata.
    pub(crate) fn member_caps(
        group: &Group,
        descriptor: &FamilyDescriptor,
    ) -> Result<Vec<RecordCaps>, ScheduleError> {
        if group.degrees.is_empty() || group.sender >= group.degrees.len() {
            return Err(invalid());
        }
        match group.family {
            Family::Keccak(partition) => {
                let table = descriptor
                    .keccak_ports()
                    .iter()
                    .find(|table| table.shape.partition() == partition)
                    .ok_or_else(invalid)?;
                let shape = &table.shape;
                let rounds = shape.record_bits();
                let domain = 1_usize
                    .checked_shl(u32::try_from(rounds).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?;
                let draw = KeccakPortLinkDraw {
                    rho: [ZERO; 2],
                    prefix: ZERO,
                    certificate: zero_mirror(shape.cycle_layout()),
                };
                let members = shape
                    .link_template(&draw, ZERO, ZERO)
                    .map_err(|_| invalid())?;
                let wire = shape.link_outputs();
                if members.len() != group.degrees.len() || wire.len() != group.fields {
                    return Err(invalid());
                }
                members
                    .iter()
                    .zip(&group.degrees)
                    .enumerate()
                    .map(|(index, (member, degrees))| {
                        let check = member.check();
                        if check.rounds() != degrees.len() {
                            return Err(invalid());
                        }
                        let sends = check.relation() == RecordRelation::GroupFlags;
                        if sends != (index == group.sender) {
                            return Err(invalid());
                        }
                        let columns = link_member_columns(member, &wire);
                        let leaf = LeafShape {
                            binds: rounds,
                            prefix: domain,
                            period: 1,
                            lookup: 0,
                            index_bytes: 0,
                        };
                        let terms = check.terms();
                        MemberShape {
                            rounds,
                            leaves: vec![leaf; columns.len()],
                            columns: columns.len(),
                            terms: terms.len(),
                            term_factors: terms.iter().map(|term| term.factors.len()).sum(),
                            outputs: OutputShape::Columns(if sends { wire.len() } else { 0 }),
                        }
                        .caps()
                        .map_err(|_| invalid())
                    })
                    .collect()
            }
            Family::Binary { kind } => {
                let (entry_index, shape) = binary_shapes(descriptor)
                    .map_err(|_| invalid())?
                    .into_iter()
                    .enumerate()
                    .find(|(_, shape)| shape.kind() == kind)
                    .ok_or_else(invalid)?;
                let rounds = shape.rounds();
                let domain = 1_usize
                    .checked_shl(u32::try_from(rounds).map_err(|_| invalid())?)
                    .ok_or_else(invalid)?;
                let rects = descriptor
                    .binary()
                    .get(entry_index)
                    .map(|entry| entry.rects.clone())
                    .ok_or_else(invalid)?;
                let r_cycle = vec![ZERO; descriptor.log_T()];
                let mirror = vec![ZERO; MirrorCoefficients::draws(shape.pointer())];
                let reduction = RecordReduction::new(
                    shape.clone(),
                    rects,
                    0,
                    (&[ZERO; 6], &r_cycle, &r_cycle),
                    (Omega::default(), ZERO, ZERO),
                    ZERO,
                    vec![ZERO; rounds],
                    &mirror,
                )
                .map_err(|_| invalid())?;
                let output_count = reduction.read_count();
                let [degrees] = group.degrees.as_slice() else {
                    return Err(invalid());
                };
                if reduction.degrees() != degrees.as_slice()
                    || output_count != group.fields
                    || group.sender != 0
                {
                    return Err(invalid());
                }
                let chunks = binary_equality_chunks(rounds);
                let full_columns = (RecordReduction::PUBLIC - 1) + output_count;
                let mut leaves = Vec::with_capacity(chunks.len() + full_columns);
                for range in chunks {
                    let bits = range.len();
                    leaves.push(LeafShape {
                        binds: bits,
                        prefix: 1_usize << bits,
                        period: 1,
                        lookup: 0,
                        index_bytes: 0,
                    });
                }
                leaves.resize(
                    leaves.len() + full_columns,
                    LeafShape {
                        binds: rounds,
                        // A full RecordColumn stores its last value in the tail.
                        prefix: domain - 1,
                        period: 1,
                        lookup: 0,
                        index_bytes: 0,
                    },
                );
                let terms = reduction.terms();
                let caps = MemberShape {
                    rounds,
                    leaves,
                    columns: RecordReduction::PUBLIC + output_count,
                    terms: terms.len(),
                    term_factors: terms.iter().map(|term| term.factors.len()).sum(),
                    outputs: OutputShape::Columns(output_count),
                }
                .caps()
                .map_err(|_| invalid())?;
                Ok(vec![caps])
            }
            _ => Err(invalid()),
        }
    }

    /// Declares transient `stage..=stage` tables in `shape` for `group`.
    pub fn declare(
        shape: &mut Shape,
        group: &Group,
        descriptor: &FamilyDescriptor,
        stage: u32,
    ) -> Result<Self, ScheduleError> {
        let member_caps = Self::member_caps(group, descriptor)?;
        let scratch_cap = member_caps
            .iter()
            .map(|caps| caps.scratch)
            .max()
            .ok_or_else(invalid)?;
        let live = RangeInclusive::new(stage, stage);
        shape.declaring(|shape| {
            let mut members = Vec::with_capacity(member_caps.len());
            for caps in member_caps {
                members.push(MemberSlot {
                    inputs: shape.table(caps.inputs, live.clone())?,
                    meta: shape.table(caps.meta, live.clone())?,
                    levels: shape.table(caps.levels, live.clone())?,
                    caps,
                });
            }
            let scratch = shape.table(scratch_cap, live)?;
            Ok(Self {
                group: group.clone(),
                members,
                scratch,
                scratch_cap,
            })
        })
    }
}

enum MemberCheck<'a> {
    Keccak {
        member: &'a LinkMember,
        wire: &'a [LinkOutput],
        input: F128,
    },
    Binary {
        reduction: &'a RecordReduction,
    },
}

struct PreparedMember<'a> {
    image: RecordImage,
    inputs: DeviceTable<F128>,
    meta: DeviceTable<F128>,
    levels: DeviceTable<F128>,
    check: MemberCheck<'a>,
}

struct ResidentHostedRecordProjection<'a> {
    family: Family,
    members: Vec<PreparedMember<'a>>,
    scratch: DeviceTable<F128>,
}

impl ProjectionPlan for HostedRecordProjectionPlan {
    fn scratch_fields(&self) -> usize {
        self.scratch_cap
    }

    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        if members.len() != self.members.len() {
            return Err(device_err("hosted record member count mismatch"));
        }
        let ctx = sources.context;
        let to_err = |e: GpuError| BinaryJoltProverError::Device(Box::new(e));
        let mut prepared = Vec::with_capacity(members.len());
        for (index, (member, slot)) in members.iter().zip(&self.members).enumerate() {
            let spec = member
                .device_spec()
                .ok_or_else(|| device_err("hosted record member missing device spec"))?;
            let check = match (self.group.family, &spec) {
                (Family::Keccak(_), HostedDeviceSpec::KeccakLink(link)) => {
                    let (link_member, link_wire) = link
                        .check
                        .ok_or_else(|| device_err("keccak link spec missing verifier check"))?;
                    MemberCheck::Keccak {
                        member: link_member,
                        wire: link_wire,
                        input: member.input_claim(),
                    }
                }
                (Family::Binary { kind }, HostedDeviceSpec::BinaryRecord(bin)) => {
                    if bin.reduction.shape().kind() != kind
                        || bin.first_output != RecordReduction::PUBLIC
                        || bin.reduction.read_count() != self.group.fields
                        || bin.reduction.input_claim() != member.input_claim()
                    {
                        return Err(device_err(
                            "binary member disagrees with the verifier reduction",
                        ));
                    }
                    MemberCheck::Binary {
                        reduction: bin.reduction,
                    }
                }
                _ => return Err(device_err("hosted record spec family mismatch")),
            };
            let image = RecordImage::lower_strict(&spec, &self.group.degrees[index])
                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
            let actual = image.caps();
            if !slot.caps.fits(actual) || actual.scratch > self.scratch_cap {
                return Err(device_err(
                    "lowered hosted record exceeds declared arena caps",
                ));
            }
            let input_slice = if image.inputs.is_empty() {
                std::slice::from_ref(&ZERO)
            } else {
                &image.inputs
            };
            let meta_slice = if image.meta.is_empty() {
                std::slice::from_ref(&ZERO)
            } else {
                &image.meta
            };
            let inputs = DeviceTable::from_host(ctx, slot.inputs, input_slice)
                .map_err(to_err)?
                .into_read_only();
            let meta = DeviceTable::from_host(ctx, slot.meta, meta_slice)
                .map_err(to_err)?
                .into_read_only();
            let levels = ctx.reserve(slot.levels, actual.levels).map_err(to_err)?;
            prepared.push(PreparedMember {
                image,
                inputs,
                meta,
                levels,
                check,
            });
        }
        let scratch = ctx
            .reserve(self.scratch, self.scratch_cap)
            .map_err(to_err)?;
        Ok(Box::new(ResidentHostedRecordProjection {
            family: self.group.family,
            members: prepared,
            scratch,
        }))
    }
}

impl ResidentProjection for ResidentHostedRecordProjection<'_> {
    fn inputs(&self) -> Vec<&DeviceTable<F128>> {
        let mut tables = Vec::with_capacity(self.members.len() * 3 + 1);
        for member in &self.members {
            tables.push(&member.inputs);
            tables.push(&member.meta);
            tables.push(&member.levels);
        }
        tables.push(&self.scratch);
        tables
    }

    fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
        let entry = self.members.get(member).ok_or(Failure::TableShape)?;
        let local = match step.operation {
            Operation::Round { round, degree } => RecordStep::Round {
                round,
                degree: usize::from(degree),
            },
            Operation::Outputs { fields } => RecordStep::Terminal {
                first: 0,
                len: fields,
            },
        };
        let regions = RecordRegions {
            inputs: &entry.inputs,
            meta: &entry.meta,
            levels: &entry.levels,
            scratch: &self.scratch,
        };
        let core = RecordCore::for_batch(&entry.image, regions).map_err(|_| Failure::TableShape)?;
        core.emit(step.slots, &Cuda, local)
            .map(|(status, _)| status)
    }

    fn with_checks(
        &self,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let [wire] = wires else {
            return Err(device_err("hosted record check expects one group wire"));
        };
        match self.family {
            Family::Keccak(_) => {
                let mut checks = Vec::with_capacity(self.members.len());
                for entry in &self.members {
                    let MemberCheck::Keccak {
                        member,
                        wire: link_wire,
                        input,
                    } = entry.check
                    else {
                        return Err(device_err("mismatched keccak check variant"));
                    };
                    checks.push(
                        LinkCheck::new(member.clone(), input, wire, link_wire)
                            .map_err(BinaryJoltVerifierError::from)?,
                    );
                }
                let refs: Vec<&dyn HostedMember> =
                    checks.iter().map(|c| c as &dyn HostedMember).collect();
                visit(&refs)
            }
            Family::Binary { .. } => {
                let [entry] = self.members.as_slice() else {
                    return Err(device_err("binary record group expects one member"));
                };
                let MemberCheck::Binary { reduction } = entry.check else {
                    return Err(device_err("mismatched binary check variant"));
                };
                let check = reduction
                    .member(wire.to_vec())
                    .map_err(BinaryJoltVerifierError::from)?;
                visit(&[&check])
            }
            _ => Err(device_err("unsupported family in hosted record projection")),
        }
    }
}
