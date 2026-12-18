//! Resident GF and CL projections in the joint Bytecode loop. All offsets
//! except the cold recipe are measured in F128 fields.

mod packed;
mod resident;
pub use resident::{Allocation, Endpoints, Prepared, Session};
#[cfg(test)]
pub(super) mod oracle;
#[cfg(test)]
mod tests;

use super::HostedRecordError;
use crate::device::schedule::bytecode::projection::{Family, Group};
use crate::device::schedule::bytecode::DEGREE;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::ROW_WORDS;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::stages::hosted::HostSchedule;
use binary_jolt_verifier::stages::link::binary::{shapes, BinaryRecordShape};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use jolt_field::{Field, F128};
use packed::LUT_FIELDS;
use std::ops::Range;

const BLOCKS: usize = 1024;
const NODES: usize = 16;
const SPLIT: usize = 3 * 1024;
const ALIGN: usize = 256 / size_of::<F128>();
const INVALID: HostedRecordError = HostedRecordError::Shape("binary projection geometry");

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct Packet {
    gf: u32,
    n: u32,
    d: u32,
    width: u32,
    depth: u32,
    start: u32,
    recipe: u32,
    interpolation: u32,
    draws: u32,
    scales: u32,
    initial: u32,
    messages: u32,
    sender: u32,
    point: u32,
    tensors: u32,
    checks: u32,
    lut: u32,
    equality: u32,
    partials: u32,
    tail: u32,
    banks: [u32; 2],
    strides: [u32; 2],
}
const _: () = assert!(size_of::<Packet>() == 96);

/// Table window and constant-adjusted scalar. All claims in a family share one point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub rect: Rect,
    pub table: Range<usize>,
    pub value: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ranges {
    pub kind: u16,
    pub window: Range<usize>,
    pub degrees: Vec<usize>,
    /// r_bit, r3, r5, record draws, eight alpha slots, r_link.
    pub draws: Range<usize>,
    /// W[3], count, z_link, and for GF only IncHiAt.
    pub upstream: Range<usize>,
    pub scales: Range<usize>,
    pub inputs: Range<usize>,
    /// Per local round, one 16-field slot per member in compressed wire order.
    pub messages: Range<usize>,
    pub sender: Range<usize>,
    pub point: Range<usize>,
    pub claims: Vec<Tensor>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    packets: [Packet; 2],
    groups: Vec<Ranges>,
    descriptor: FamilyDescriptor,
    recipe: Vec<u64>,
    rounds: usize,
    depth: usize,
    folds: usize,
    workspace: usize,
    frame: usize,
    result: usize,
}

fn take(end: &mut usize, count: usize) -> Range<usize> {
    let start = *end;
    *end += count;
    start..*end
}

fn bank(end: &mut usize, count: usize) -> u32 {
    take(end, count.next_multiple_of(ALIGN)).start as u32
}

fn planes(s: &BinaryRecordShape, depth: usize) -> [usize; 2] {
    if s.records() <= depth {
        return [0; 2];
    }
    let rows = 1_usize << (s.records() - depth);
    [rows, rows / 2].map(|n| n.next_multiple_of(ALIGN))
}

// Interpolate the small reduced sums, never a table of record coefficients.
fn interpolation(words: &mut Vec<u64>, width: usize) -> Result<(), HostedRecordError> {
    for j in 0..width {
        let mut poly = [F128::from_raw(0); NODES];
        let mut denominator = F128::from_raw(1);
        poly[0] = denominator;
        for i in (0..width).filter(|&i| i != j) {
            let node = F128::from_raw(i as u128);
            denominator *= F128::from_raw((i ^ j) as u128);
            for k in (1..width).rev() {
                poly[k] = poly[k] * node + poly[k - 1];
            }
            poly[0] *= node;
        }
        let scale = denominator.inverse().ok_or(INVALID)?;
        for coefficient in poly {
            let raw = (coefficient * scale).to_raw();
            words.extend([raw as u64, (raw >> 64) as u64]);
        }
    }
    words.resize(words.len() + 2 * NODES * (NODES - width), 0);
    Ok(())
}

impl Plan {
    /// Use the whole checked batch, including later classes and ports, to
    /// right-align the binary windows.
    pub fn for_statement<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
        fold_bytes: u64,
    ) -> Result<Option<Self>, HostedRecordError> {
        let descriptor = checked.families();
        let mut groups = Group::for_statement(checked).map_err(|_| INVALID)?;
        let native = vec![(usize::from(DEGREE), 2); descriptor.layout().log_K_bytecode()];
        let profiles: Vec<_> = groups
            .iter()
            .flat_map(|g| g.degrees.iter().map(Vec::as_slice))
            .collect();
        let rounds = HostSchedule::new(&native, &profiles)
            .map_err(|_| INVALID)?
            .rounds();
        groups.retain(|g| matches!(g.family, Family::Binary { .. }));
        Self::new(descriptor, &groups, rounds, fold_bytes)
    }

    pub(crate) fn new(
        descriptor: &FamilyDescriptor,
        groups: &[Group],
        rounds: usize,
        fold_bytes: u64,
    ) -> Result<Option<Self>, HostedRecordError> {
        // Virtual binary records have no operand or flag lanes for the specialized G3 kernel.
        if !descriptor.binary().is_empty() {
            return Err(HostedRecordError::Unsupported);
        }
        Self::layout(descriptor, groups, rounds, fold_bytes)
    }

    fn layout(
        descriptor: &FamilyDescriptor,
        groups: &[Group],
        rounds: usize,
        fold_bytes: u64,
    ) -> Result<Option<Self>, HostedRecordError> {
        let shapes = shapes(descriptor).map_err(|_| INVALID)?;
        if shapes.len() != groups.len() || shapes.len() > 2 || rounds > 32 {
            return Err(INVALID);
        }
        if shapes.is_empty() {
            return Ok(None);
        }
        let log_rows = descriptor.placement().log_rows();
        if rounds < descriptor.layout().log_K_bytecode()
            || log_rows > 27
            || descriptor.log_T() > 26
            || shapes.iter().any(|s| {
                s.records() > rounds
                    || s.records() > 26
                    || s.record_outputs() > 50
                    || s.pointer().bits() != descriptor.log_T()
            })
        {
            return Err(INVALID);
        }
        let (depth, folds) = (2..=5)
            .find_map(|k| {
                let fields = shapes
                    .iter()
                    .map(|s| planes(s, k).iter().sum::<usize>() * s.record_outputs())
                    .sum::<usize>();
                (fields as u64 * 16 <= fold_bytes).then_some((k, fields))
            })
            .ok_or(HostedRecordError::Shape("binary fold lease too small"))?;
        let mut plan = Self {
            packets: [Packet::default(); 2],
            groups: Vec::new(),
            recipe: Vec::new(),
            descriptor: descriptor.clone(),
            rounds,
            depth,
            folds,
            workspace: 0,
            frame: rounds,
            result: shapes.iter().map(BinaryRecordShape::record_outputs).sum(),
        };
        let mut senders = 0;
        for (i, (s, group)) in shapes.iter().zip(groups).enumerate() {
            let family = &descriptor.binary()[i];
            let degrees = s.degrees().map_err(|_| INVALID)?;
            let members = 1;
            let n = s.records();
            let d = s.pointer().chunks().len();
            let width = s.record_outputs();
            if group.family != (Family::Binary { kind: s.kind() })
                || group.sender != 0
                || group.fields != width
                || degrees != group.degrees
                || degrees.len() != members
                || !(1..=12).contains(&d)
                || (i != 0 && s.kind() <= shapes[i - 1].kind())
            {
                return Err(INVALID);
            }
            let expected = [s.gf_degree().map_err(|_| INVALID)?];
            if degrees
                .iter()
                .zip(expected)
                .any(|(profile, degree)| profile.len() != n || profile.iter().any(|&v| v != degree))
            {
                return Err(INVALID);
            }
            let recipe = plan.recipe.len() as u32;
            plan.recipe
                .extend(packed::recipe(s, family, 1 << log_rows)?);
            if !plan.recipe.len().is_multiple_of(2) {
                plan.recipe.push(0);
            }
            let matrix = plan.recipe.len() as u32;
            for nodes in [d + 3, d + 2, 4] {
                interpolation(&mut plan.recipe, nodes)?;
            }
            let draws = take(
                &mut plan.frame,
                6 + 2 * descriptor.log_T() + (6 + 2 * d) + 8 + n,
            );
            let upstream = take(&mut plan.frame, 1);
            let scales = take(&mut plan.frame, members);
            let inputs = take(&mut plan.result, members);
            let messages = take(&mut plan.result, members * n * NODES);
            let sender = take(&mut senders, width);
            let point = take(&mut plan.result, n);
            let tensors = plan.result;
            let widths = s.group_widths();
            let mut claims = Vec::with_capacity(width);
            for tile in packed::read_tiles(s) {
                let table = take(&mut plan.result, widths[tile]);
                let value = take(&mut plan.result, 1).start;
                claims.push(Tensor {
                    rect: family.rects[tile],
                    table,
                    value,
                });
            }
            let checks = take(&mut plan.result, 1);
            let strides = planes(s, depth);
            let window = rounds - n..rounds;
            // Immutable phase stamps through send, followed by one per tensor.
            let stamps = 1 + 2 * n + usize::from(n != 0) + 1 + width;
            let work = &mut plan.workspace;
            plan.packets[i] = Packet {
                gf: u32::from(s.is_gf()),
                n: n as u32,
                d: d as u32,
                width: width as u32,
                depth: depth as u32,
                start: window.start as u32,
                recipe,
                interpolation: matrix,
                draws: draws.start as u32,
                scales: scales.start as u32,
                initial: inputs.start as u32,
                messages: messages.start as u32,
                sender: sender.start as u32,
                point: point.start as u32,
                tensors: tensors as u32,
                checks: checks.start as u32,
                lut: bank(work, LUT_FIELDS),
                equality: bank(work, SPLIT),
                partials: bank(
                    work,
                    (1usize << n).div_ceil(32).min(BLOCKS) * members * NODES,
                ),
                tail: bank(work, 2 * width + stamps),
                banks: strides.map(|v| bank(work, v * width)),
                strides: strides.map(|v| v as u32),
            };
            plan.groups.push(Ranges {
                kind: s.kind(),
                window,
                degrees: expected[..members].to_vec(),
                draws,
                upstream,
                scales,
                inputs,
                messages,
                sender,
                point,
                claims,
            });
        }
        if plan.result > (2 << 20) / 16
            || plan.recipe.len() > (1 << 20) / 8
            || plan.workspace - folds > (6 << 20) / 16
            || plan.workspace > u32::MAX as usize
        {
            return Err(INVALID);
        }
        Ok(Some(plan))
    }

    pub fn ranges(&self) -> &[Ranges] {
        &self.groups
    }
    pub fn fold_depth(&self) -> usize {
        self.depth
    }
    pub fn fold_bytes(&self) -> u64 {
        self.folds as u64 * 16
    }
    pub fn workspace_fields(&self) -> usize {
        self.workspace
    }
    pub fn result_fields(&self) -> usize {
        self.result
    }
    /// First the common challenges, then each family's draw, upstream and
    /// effective batch weight slots. The driver supplies the idle-round scale.
    pub fn frame_fields(&self) -> usize {
        self.frame
    }
    pub fn committed_fields(&self) -> usize {
        (ROW_WORDS / 2) << self.descriptor.placement().log_rows()
    }
    pub fn receipt(&self, family: usize) -> Option<usize> {
        self.packets
            .get(family)
            .filter(|_| family < self.groups.len())
            .map(|p| p.checks as usize)
    }
}
