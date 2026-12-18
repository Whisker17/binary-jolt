//! The additive `Exit` term of the Branch selector with expansion rows,
//! `Branch·ShouldBranch + Exit`: the per-cycle flags the Branch member of the
//! router cycle group carries, and the term's share of the Branch fold.

use crate::error::BinaryJoltProverError;
use crate::plane::{BinaryWitnessView, DigitWord};
use crate::state::BinaryProofState;
use binary_jolt_arith::BytecodeRow;
use binary_jolt_kernels::router::shape::{RouterShape, SlotVariable, WordSource};
use binary_jolt_kernels::source::layout::TraceLayout;
use jolt_field::{Zero, F128};
use jolt_kernels::KernelError;
use rayon::prelude::*;

/// Cycles one task fetches in order.
const FETCH_CHUNK: usize = 1 << 14;

/// The O(1) preflight of the host replay route: a replay shorter than the
/// witness's cycles is refused before any lift, as [`exit_flags`] refuses it.
pub(super) fn check_cycle_index<D: DigitWord>(
    session: &BinaryProofState<D>,
    witness: BinaryWitnessView<'_>,
) -> Result<(), KernelError<F128>> {
    let reader = session.cycle_reader(witness)?;
    if reader.cycles() < witness.cycle_count() {
        return Err(KernelError::backend(BinaryJoltProverError::CycleIndex {
            cycle: reader.cycles(),
            rows: reader.cycles(),
        }));
    }
    Ok(())
}

/// The error of the earliest cycle whose fetched row no cycle may fetch, with
/// the bytecode index it names: the one constructor of the host rule and of
/// the device lift's recovered mark.
fn invalid_bytecode(cycle: usize, index: u64) -> KernelError<F128> {
    KernelError::backend(BinaryJoltProverError::InvalidBytecode { cycle, index })
}

/// The fetched row's `exit` flag for every cycle, the additive selector term
/// the Branch member of the cycle group carries with expansion rows.
pub(super) fn exit_flags<D: DigitWord>(
    session: &BinaryProofState<D>,
    witness: BinaryWitnessView<'_>,
) -> Result<Vec<bool>, KernelError<F128>> {
    // Each row's flag, or `None` for a row no cycle may fetch.
    let rows: Vec<Option<bool>> = witness
        .bytecode
        .rows()
        .iter()
        .map(|row| row.variant.is_some().then_some(row.exit))
        .collect();
    check_cycle_index(session, witness)?;
    let reader = session.cycle_reader(witness)?;
    let cycles = witness.cycle_count();
    let fetch = |cycle| {
        let (index, _) = reader.branch_fetch(cycle)?;
        rows.get(usize::try_from(index).ok()?).copied().flatten()
    };
    let mut flags = vec![false; cycles];
    let invalid = flags
        .par_chunks_mut(FETCH_CHUNK)
        .enumerate()
        .map(|(chunk, flags)| {
            let cycles = chunk * FETCH_CHUNK..;
            flags
                .iter_mut()
                .zip(cycles)
                .fold(false, |invalid, (flag, cycle)| {
                    let fetched = fetch(cycle);
                    *flag = fetched.unwrap_or(false);
                    invalid | fetched.is_none()
                })
        })
        .reduce(|| false, |left, right| left | right);
    if !invalid {
        return Ok(flags);
    }
    let cycle = (0..cycles)
        .into_par_iter()
        .find_first(|&cycle| fetch(cycle).is_none())
        .unwrap_or(0);
    Err(invalid_bytecode(
        cycle,
        reader.branch_fetch(cycle).map_or(0, |(index, _)| index),
    ))
}

/// Adds the `Exit` share of the Branch selector with expansion rows to the Branch fold.
/// The fold pass reads the factor digits, whose one routed selector is
/// `Branch·ShouldBranch`. `Exit` and both Branch bank words are static row values, so
/// the share is `Σ_k ra_fold[k]·Exit(k)·Source[s, k]` over fetched rows `k`, with
/// `ra_fold[k] = Σ_j eq(r_1, j)·[row(j) = k]`. It is added at that selector, so the
/// fold's selector is `Branch·ShouldBranch + Exit`.
pub(crate) fn add_exit_fold(
    rows: &[BytecodeRow],
    ra_fold: &[F128],
    shape: &RouterShape,
    fold: &mut [F128],
) -> Result<(), KernelError<F128>> {
    let invariant = |reason| KernelError::InvariantViolation { reason };
    if ra_fold.len() != rows.len() {
        return Err(invariant(
            "the address fold does not match the fetched table",
        ));
    }
    let selector = match shape.route() {
        [first, rest @ ..] if rest.iter().all(|entry| entry.selector == first.selector) => {
            first.selector
        }
        _ => return Err(invariant("the Branch route does not have one selector")),
    };
    let mut offsets = Vec::with_capacity(shape.factors().len());
    let mut offset = 0;
    for factor in shape.factors() {
        offsets.push(offset);
        offset += factor.slots.len();
    }
    let source_bits = u64::BITS.ilog2() as usize;
    let index = |source: usize| -> Result<usize, KernelError<F128>> {
        let mut index = 0;
        for (position, &(_, variable)) in shape.slot_map().iter().enumerate() {
            let value = match variable {
                SlotVariable::Bit(bit) => (source >> bit) & 1,
                SlotVariable::Word(bit) => (source >> (source_bits + bit)) & 1,
                SlotVariable::Selector { factor, bit } => {
                    let offset = offsets
                        .get(factor)
                        .ok_or(invariant("a selector slot names an absent factor"))?;
                    (selector >> (offset + bit)) & 1
                }
            };
            index |= value << position;
        }
        Ok(index)
    };
    for (row, &weight) in rows.iter().zip(ra_fold) {
        if !row.exit || weight == F128::zero() {
            continue;
        }
        for (word, slot) in shape.sources().iter().enumerate() {
            let value = match slot {
                WordSource::Bytecode(read) if *read == TraceLayout::fall_through_pc() => {
                    row.fall_through_pc
                }
                WordSource::Bytecode(read) if *read == TraceLayout::pc_plus_imm() => {
                    row.pc_plus_imm
                }
                WordSource::Trace(_)
                | WordSource::Bytecode(_)
                | WordSource::Bits(_)
                | WordSource::Zero => {
                    return Err(invariant(
                        "the Branch bank reads a word other than its two PCs",
                    ))
                }
            };
            for bit in 0..u64::BITS as usize {
                if (value >> bit) & 1 != 0 {
                    *fold
                        .get_mut(index((word << source_bits) | bit)?)
                        .ok_or(invariant("an Exit fold index exceeds the Branch fold"))? += weight;
                }
            }
        }
    }
    Ok(())
}
