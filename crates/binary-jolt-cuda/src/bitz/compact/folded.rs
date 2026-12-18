#![expect(
    unsafe_code,
    reason = "BitZ kernels borrow the proof stream and its leased tables"
)]

use std::{ffi::c_void, ptr};

use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_transcript::schedule::{Failure, Op};
use binary_jolt_verifier::bitz::piop::{IntegerLayout, OuterChallenges};
use jolt_field::F128;
use thiserror::Error;

use crate::device::schedule::{Producer, ProducerStep, SchedulePlan};
use crate::device::{DeviceTable, GpuError, PlanError, ProofContext, Shape, TableId, BITZ_FRONT};
use crate::prime_word::{PrimeConstants, PrimeWord};

use super::launch::{CompactArgs, CompactOp};
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(crate) use super::records::FixtureLayout;
pub(crate) use super::records::{PayloadWriter, RecordMetadata, RecordTables, ScatterReceipt};
use super::{BitzZerocheckError, CompactLayout, FoldedRecordLayout, FoldedRecords, Geometry};

#[cfg(all(test, feature = "test-utils"))]
pub(crate) mod tests;

type Handle = *mut c_void;
type Status = i32;
pub(crate) const SUCCESS: Status = 0;

#[derive(Debug, Error)]
pub(crate) enum ZerocheckError {
    #[error(transparent)]
    Geometry(#[from] BitzZerocheckError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

#[cfg(all(test, feature = "test-utils"))]
fn recipe_request(fq: &ProofPrime<'_>, jobs: usize, pointers: [u64; 4]) -> CompactArgs {
    let mut p = [0; 12];
    p[1..5].copy_from_slice(&pointers);
    let mut n = [0; 8];
    n[0] = jobs as u64;
    CompactArgs {
        constants: PrimeConstants::new(fq.modulus()),
        p,
        n,
        challenge: PrimeWord::default(),
        operation: CompactOp::WideForms,
        // The coefficient prepass has no endpoint and no initial triple bank.
        endpoint_one: 1,
        challenge_slot: 0,
    }
}

/// # Safety
/// Each job must refer to valid digits and a unique in-bounds field of the
/// supplied equation or term table. Both output tables must be writable.
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(super) unsafe fn lower(
    ctx: &ProofContext,
    fq: &ProofPrime<'_>,
    jobs: usize,
    tables: [&DeviceTable<F128>; 4],
) -> Result<(), GpuError> {
    let args = recipe_request(fq, jobs, tables.map(|t| t.device().addr() as u64));
    ctx.launch("BitZ recipe coefficients", tables.into_iter(), |stream| {
        // SAFETY: the private uploader built the job list and its disjoint targets together.
        SchedulePlan::bitz_launch("binary_jolt_launch_bitz_compact", || unsafe {
            binary_jolt_launch_bitz_compact(stream, &raw const args)
        })
    })
}

pub(crate) struct RecordShape<'a> {
    compact: &'a CompactLayout,
    layout: Option<&'a IntegerLayout>,
    bank_words: [usize; 2],
    initial_words: usize,
}

impl<'a> From<&'a FoldedRecordLayout> for RecordShape<'a> {
    fn from(m: &'a FoldedRecordLayout) -> Self {
        Self {
            compact: &m.compact,
            layout: None,
            bank_words: m.bank_words,
            initial_words: 0,
        }
    }
}

impl<'a> From<&'a RecordMetadata> for RecordShape<'a> {
    fn from(m: &'a RecordMetadata) -> Self {
        Self {
            compact: m.compact(),
            layout: Some(m.layout()),
            bank_words: m.bank_words(),
            initial_words: m.initial_words(),
        }
    }
}

pub(crate) enum OuterInput<'a> {
    Native(&'a FoldedRecords, &'a FoldedRecordLayout),
    Borrowed(RecordTables<'a>, &'a RecordMetadata),
}

impl<'a> From<(&'a FoldedRecords, &'a FoldedRecordLayout)> for OuterInput<'a> {
    fn from((tables, layout): (&'a FoldedRecords, &'a FoldedRecordLayout)) -> Self {
        Self::Native(tables, layout)
    }
}

impl<'a> From<(RecordTables<'a>, &'a RecordMetadata)> for OuterInput<'a> {
    fn from((tables, layout): (RecordTables<'a>, &'a RecordMetadata)) -> Self {
        Self::Borrowed(tables, layout)
    }
}

#[derive(Debug)]
pub(crate) struct FoldedZerocheckLayout {
    layout: IntegerLayout,
    initial: Option<(TableId<F128>, usize)>,
    grids: Vec<Geometry>,
    lengths: [usize; 6],
    tables: [TableId<F128>; 6],
}

impl FoldedZerocheckLayout {
    pub(crate) fn declare<'a>(
        shape: &mut Shape,
        layout: &IntegerLayout,
        records: impl Into<RecordShape<'a>>,
    ) -> Result<Self, ZerocheckError> {
        let records = records.into();
        if records.layout.is_some_and(|bound| bound != layout)
            || layout.is_bigint() != (records.initial_words != 0)
        {
            return Err(BitzZerocheckError::Geometry.into());
        }
        let grids = (0..=layout.log_slots())
            .map(|r| Geometry::new(layout, records.compact, r))
            .collect::<Result<Vec<_>, _>>()?;
        let first = grids.first().ok_or(BitzZerocheckError::Geometry)?;
        let [even, odd] = records.bank_words;
        let coordinates = layout.log_slots() + layout.equation_slots();
        let lengths = [
            coordinates,
            even,
            odd,
            first.eq_tasks as usize,
            2 * first.partial_blocks() as usize,
            5,
        ];
        let mut table = |words: usize| shape.table(words.max(1), BITZ_FRONT..=BITZ_FRONT);
        let [coords, even, odd, equality, partials, result] = lengths;
        let initial = match records.initial_words {
            0 => None,
            words => Some((table(words)?, words)),
        };
        Ok(Self {
            layout: layout.clone(),
            initial,
            grids,
            lengths,
            tables: [
                table(coords)?,
                table(even)?,
                table(odd)?,
                table(equality)?,
                table(partials)?,
                table(result)?,
            ],
        })
    }

    pub(crate) fn stage<'a, 'q, R, L>(
        &'a self,
        ctx: &ProofContext,
        fq: &ProofPrime<'q>,
        records: R,
        layout: L,
        challenges: &OuterChallenges<'q>,
    ) -> Result<FoldedZerocheck<'a>, ZerocheckError>
    where
        (R, L): Into<OuterInput<'a>>,
    {
        let (records, equation_count, class_count) = match (records, layout).into() {
            OuterInput::Native(tables, m) if !self.layout.is_bigint() => {
                (tables.into(), m.equation_count, m.compact.blocks().len())
            }
            OuterInput::Borrowed(tables, m) if &self.layout == m.layout() => {
                tables
                    .validate(m, fq, ctx)
                    .map_err(BitzZerocheckError::from)?;
                (tables, m.equation_count(), m.compact().blocks().len())
            }
            _ => return Err(BitzZerocheckError::Geometry.into()),
        };
        let [coord, even, odd, eq, parts, result] = self.tables;
        let [coordinates, even_words, odd_words, eq_words, part_words, result_words] = self.lengths;
        let draw = challenges
            .tau
            .iter()
            .chain(&challenges.eta)
            .map(|&r| F128::from_raw(montgomery(fq, r).value()))
            .collect::<Vec<_>>();
        if draw.len() != coordinates
            || challenges.tau.len() + 1 != self.grids.len()
            || challenges.eta.first() != Some(&fq.one())
        {
            return Err(BitzZerocheckError::Geometry.into());
        }
        let inverse = challenges
            .tau
            .iter()
            .map(|&tau| FqRoundForm::outer(fq, tau))
            .collect();
        let result_table = ctx.reserve(result, result_words)?;
        ctx.write_host(&result_table, &[F128::from_raw(0); 5])?;
        Ok(FoldedZerocheck {
            layout: self,
            records,
            equation_count,
            class_count,
            initial: self
                .initial
                .map(|(id, words)| ctx.reserve(id, words))
                .transpose()?,
            claim_width: challenges.eta.len(),
            constants: PrimeConstants::new(fq.modulus()),
            forms: inverse,
            coords: DeviceTable::from_host(ctx, coord, &draw)?,
            banks: [
                ctx.reserve(even, even_words.max(1))?,
                ctx.reserve(odd, odd_words.max(1))?,
            ],
            equality: ctx.reserve(eq, eq_words)?,
            partials: ctx.reserve(parts, part_words.max(1))?,
            result: result_table,
        })
    }
}

pub(crate) struct FoldedZerocheck<'a> {
    layout: &'a FoldedZerocheckLayout,
    records: RecordTables<'a>,
    initial: Option<DeviceTable<F128>>,
    equation_count: usize,
    class_count: usize,
    claim_width: usize,
    constants: PrimeConstants,
    forms: Vec<FqRoundForm>,
    coords: DeviceTable<F128>,
    banks: [DeviceTable<F128>; 2],
    equality: DeviceTable<F128>,
    partials: DeviceTable<F128>,
    result: DeviceTable<F128>,
}

impl FoldedZerocheck<'_> {
    fn common(&self) -> [&DeviceTable<F128>; 10] {
        let [payload, classes, equations, terms, _] = self.records.primary();
        [
            payload,
            classes,
            equations,
            terms,
            &self.coords,
            &self.banks[0],
            &self.banks[1],
            &self.equality,
            &self.partials,
            &self.result,
        ]
    }

    pub(crate) fn tables(&self) -> Vec<&DeviceTable<F128>> {
        self.common()
            .into_iter()
            .chain(self.records.secondary())
            .chain(&self.initial)
            .collect()
    }
}

pub(crate) struct ZerocheckProducer<'a>(
    pub(crate) &'a FoldedZerocheck<'a>,
    pub(crate) Vec<&'a DeviceTable<F128>>,
);

impl Producer for ZerocheckProducer<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.1
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let kernel = self.0;
        let (wire, stream) = step.destination();
        let [payload, classes, equations, terms, coords, even, odd, equality, partials, result] =
            addresses(&step, kernel.common())?;
        if step.modulus().map(|q| q.value()) != Some(kernel.constants.q.value()) {
            return Err(Failure::Sink);
        }
        let optional = |table: Option<&DeviceTable<F128>>| {
            table.map_or(Ok(0), |t| step.input(t).map(|ptr| ptr.addr() as u64))
        };
        let wide = optional(kernel.records.secondary())?;
        let initial = optional(kernel.initial.as_ref())?;
        let terminal = matches!(step.op(), Op::Absorb { .. });
        let round = match step.op() {
            Op::AbsorbRound { round, .. } if (round as usize) < kernel.forms.len() => {
                round as usize
            }
            Op::Absorb { values, .. } if values.len as usize == 3 * kernel.claim_width => {
                kernel.forms.len()
            }
            _ => return Err(Failure::Sink),
        };
        let previous = previous(&step, round)?;
        let launch = |bound: usize, op, endpoint: bool| -> Result<Status, Failure> {
            let g = kernel.layout.grids.get(bound).ok_or(Failure::Sink)?;
            let tasks = match op {
                CompactOp::WideForms => {
                    kernel.initial.as_ref().ok_or(Failure::Sink)?.len() as u64 / 3
                }
                CompactOp::Equality => g.eq_tasks,
                CompactOp::FirstRound | CompactOp::Round => g.round_tasks,
                CompactOp::Bind => g.bind_tasks,
                CompactOp::Reduce => 2,
                CompactOp::Terminal => (3 * kernel.claim_width) as u64,
            };
            let bank = |index| {
                if kernel.layout.lengths[1 + index] == 0 {
                    0
                } else {
                    [even, odd][index]
                }
            };
            let request = CompactArgs {
                constants: kernel.constants,
                p: [
                    payload,
                    classes,
                    equations,
                    terms,
                    coords,
                    bank(bound % 2),
                    bank((bound + 1) % 2),
                    equality,
                    partials,
                    if terminal { wire.addr() as u64 } else { result },
                    if op == CompactOp::WideForms { wide } else { 0 },
                    if bound == 0 { initial } else { 0 },
                ],
                n: [
                    tasks,
                    kernel.class_count as u64,
                    kernel.equation_count as u64,
                    kernel.claim_width as u64,
                    bound as u64,
                    kernel.forms.len() as u64,
                    g.inner,
                    g.blocks(),
                ],
                challenge: PrimeWord::default(),
                operation: op,
                endpoint_one: u32::from(endpoint),
                challenge_slot: if op == CompactOp::Bind {
                    previous.addr() as u64
                } else {
                    0
                },
            };
            // SAFETY: the layout sized each leased buffer for these checked kernel bounds.
            Ok(SchedulePlan::bitz_launch(
                "binary_jolt_launch_bitz_compact",
                || unsafe { binary_jolt_launch_bitz_compact(stream, &raw const request) },
            ))
        };
        // A singleton has no round producer. Its terminal still reads the wide triples.
        if round == 0 && kernel.initial.is_some() {
            let status = launch(0, CompactOp::WideForms, false)?;
            if status != SUCCESS {
                return Ok((status, 0));
            }
        }
        if let Some(bound) = round.checked_sub(1) {
            let status = launch(bound, CompactOp::Bind, false)?;
            if status != SUCCESS {
                return Ok((status, 0));
            }
        }
        if terminal {
            return Ok((launch(round, CompactOp::Terminal, false)?, 0));
        }
        let form = *kernel.forms.get(round).ok_or(Failure::Sink)?;
        let op = if round == 0 {
            CompactOp::FirstRound
        } else {
            CompactOp::Round
        };
        let mut status = launch(round, CompactOp::Equality, false)?;
        if status == SUCCESS {
            status = launch(round, op, matches!(form, FqRoundForm::OuterZero))?;
        }
        if status == SUCCESS
            && kernel
                .layout
                .grids
                .get(round)
                .ok_or(Failure::Sink)?
                .partial_blocks()
                != 0
        {
            status = launch(round, CompactOp::Reduce, false)?;
        }
        if status == SUCCESS {
            status = enqueue_wire(
                stream,
                &kernel.constants,
                result,
                result + 32,
                previous,
                wire,
                form,
            );
        }
        Ok((status, 2))
    }
}

pub(crate) fn montgomery<'q>(fq: &ProofPrime<'q>, value: Residue<'q>) -> PrimeWord {
    PrimeWord::new(fq.to_canonical(fq.mul(value, fq.radix())))
}

pub(crate) fn addresses<const N: usize>(
    step: &ProducerStep<'_>,
    tables: [&DeviceTable<F128>; N],
) -> Result<[u64; N], Failure> {
    let mut addresses = [0; N];
    for (address, table) in addresses.iter_mut().zip(tables) {
        *address = step.input(table)?.addr() as u64;
    }
    Ok(addresses)
}

pub(crate) fn previous(step: &ProducerStep<'_>, round: usize) -> Result<*const c_void, Failure> {
    round.checked_sub(1).map_or(Ok(ptr::null()), |draw| {
        let challenge = step.challenge(draw).ok_or(Failure::UnsetValue)?;
        step.scalar(challenge).map(|(pointer, _, _)| pointer)
    })
}

#[derive(Clone, Copy)]
pub(crate) enum FqRoundForm {
    Inner,
    Outer { tau: PrimeWord, inverse: PrimeWord },
    OuterZero,
}

impl FqRoundForm {
    fn outer<'q>(fq: &ProofPrime<'q>, tau: Residue<'q>) -> Self {
        fq.inverse(tau)
            .ok()
            .map_or(Self::OuterZero, |inverse| Self::Outer {
                tau: montgomery(fq, tau),
                inverse: montgomery(fq, inverse),
            })
    }
}

pub(crate) fn enqueue_wire(
    stream: Handle,
    constants: &PrimeConstants,
    statistics: u64,
    polynomial: u64,
    previous: *const c_void,
    wire: Handle,
    form: FqRoundForm,
) -> Status {
    let zero = PrimeWord::default();
    let (form, tau, inverse) = match form {
        FqRoundForm::Inner => (0, zero, zero),
        FqRoundForm::Outer { tau, inverse } => (1, tau, inverse),
        FqRoundForm::OuterZero => (2, zero, zero),
    };
    // SAFETY: the producer leases the two statistics and three polynomial fields,
    // and the schedule reserves the challenge and three wire fields.
    SchedulePlan::bitz_launch("binary_jolt_launch_bitz_fq_wire", || unsafe {
        binary_jolt_launch_bitz_fq_wire(
            stream,
            constants,
            ptr::without_provenance(statistics as usize),
            ptr::without_provenance_mut(polynomial as usize),
            previous,
            wire,
            tau,
            inverse,
            form,
        )
    })
}

unsafe extern "C" {
    fn binary_jolt_launch_bitz_compact(stream: Handle, args: *const CompactArgs) -> Status;
    fn binary_jolt_launch_bitz_fq_wire(
        stream: Handle,
        constants: *const PrimeConstants,
        statistics: *const c_void,
        polynomial: Handle,
        previous: *const c_void,
        wire: Handle,
        tau: PrimeWord,
        inverse: PrimeWord,
        form: u32,
    ) -> Status;
}
