//! The port and straddle link sums of `router.cycles` as typed products of a
//! sparse record weight and a named per-cycle source. The router core's attachment groups
//! and the reference link core both evaluate these groups.

use super::straddle::StraddleCodes;
use crate::error::BinaryJoltProverError;
use crate::plane::{BinaryWitnessView, DigitWord};
use crate::stages::link::ports::PortRecord;
use crate::stages::link::words::{LinkNativeSource, LinkNativeTrace};
use crate::state::BinaryProofState;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{BitLinearMap, BitsRow};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::router::cycle::{CycleSupport, Pushes};
use binary_jolt_kernels::source::layout::TraceLayout;
pub use binary_jolt_verifier::claims::router_cycle::ports::{LinkOutput, LinkSource, LinkTerm};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::stages::router::cycles::ports::{
    ClassLink, ClassLinkDraw, FlagLink, FlagLinkDraw, PortRegister,
};
use binary_jolt_verifier::stages::router::cycles::straddle::LinkDraws;
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{One, F128};
use jolt_kernels::KernelError;
use jolt_sumcheck::SumcheckError;
use std::sync::Arc;

/// Record `g`: the flavour whose flag it sets, `None` for a dead record, and
/// the cycle pointer `σ(g)`. A class record's flavour is its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortLinkRecord {
    pub flavour: Option<usize>,
    pub cycle: usize,
}

/// One link member's sum and the endpoints it reports, the slots of the
/// verifier's member.
pub struct LinkGroup {
    pub weights: Vec<CycleSupport>,
    pub terms: Vec<LinkTerm>,
    pub outputs: Vec<LinkOutput>,
    /// The straddle family for device scheduling.
    pub straddle: Option<Family>,
}

pub(crate) fn backend(error: PointsError) -> SumcheckError<F128> {
    SumcheckError::backend(error)
}

pub(crate) fn missing(reason: &'static str) -> SumcheckError<F128> {
    SumcheckError::backend(KernelError::<F128>::InvariantViolation { reason })
}

struct HostLinkCells {
    trace: Arc<dyn LinkNativeTrace>,
    bits: Arc<[BitsRow]>,
    layout: Arc<TraceLayout>,
    weights: Arc<[F128; 64]>,
    codes: StraddleCodes,
}

/// The trace cells a key's links read: each dense source's native words and
/// the map that lifts them at `r_bit`, or a metadata-only handle on a
/// device-resident witness without host `BitsRow`s.
pub(crate) struct LinkCells {
    host: Option<HostLinkCells>,
    pub(crate) r_bit: Vec<F128>,
    pub(crate) rounds: usize,
}

impl LinkCells {
    /// Builds host-backed link cells when `witness.bits` and `host_replay_trace`
    /// reside on the host, or a device-resident link handle retaining `(r_bit, rounds)`
    /// so attached link groups still register for GPU execution.
    pub(crate) fn new_or_device<S: BitsCommitmentScheme, D: DigitWord>(
        checked: &CheckedInputs<'_, S>,
        (state, witness): (&BinaryProofState<D>, BinaryWitnessView<'_>),
        r_bit: &[F128],
    ) -> Result<Self, BinaryJoltProverError> {
        let prover = |error: SumcheckError<F128>| BinaryJoltProverError::Prover(error.into());
        let cycles = witness.cycle_count();
        let dimension =
            |expected, actual| prover(backend(PointsError::Dimension { expected, actual }));
        if !cycles.is_power_of_two() {
            return Err(dimension(cycles.next_power_of_two(), cycles));
        }
        if r_bit.len() != 6 {
            return Err(dimension(6, r_bit.len()));
        }
        let host = if let (Ok(bits), Ok(trace)) = (witness.bits.host(), state.host_replay_trace()) {
            let bits = Arc::clone(bits);
            if bits.len() < cycles {
                return Err(dimension(cycles, bits.len()));
            }
            let weights: [F128; 64] = eq_table(r_bit, None)
                .try_into()
                .map_err(|_| dimension(6, r_bit.len()))?;
            Some(HostLinkCells {
                layout: Arc::clone(trace.layout()),
                trace,
                bits,
                weights: Arc::new(weights),
                codes: StraddleCodes::new(checked.layout().configuration()),
            })
        } else {
            None
        };
        Ok(Self {
            host,
            r_bit: r_bit.to_vec(),
            rounds: cycles.trailing_zeros() as usize,
        })
    }

    pub(crate) fn is_host(&self) -> bool {
        self.host.is_some()
    }

    /// The trace word a dense source reads where the router lifts it too.
    pub(crate) fn word(source: LinkSource) -> Option<usize> {
        Some(match source {
            LinkSource::Inc => TraceLayout::inc_word(),
            LinkSource::Register(PortRegister::Rs1) => TraceLayout::rs1_value(),
            LinkSource::Register(PortRegister::Rs2) => TraceLayout::rs2_value(),
            LinkSource::Register(PortRegister::RdPre) => TraceLayout::rd_pre_value(),
            LinkSource::Advice | LinkSource::Imm | LinkSource::Code | LinkSource::Address => {
                return None
            }
        })
    }

    /// A dense source's native words and lift weights: words lift at `r_bit`,
    /// and the code is the field element whose bits are the code. `None` for
    /// the sparse `Advice`.
    pub(crate) fn native(&self, source: LinkSource) -> Option<(LinkNativeSource, Arc<[F128; 64]>)> {
        let host = self.host.as_ref()?;
        let trace = Arc::clone(&host.trace);
        let native = match source {
            LinkSource::Advice => return None,
            LinkSource::Inc => LinkNativeSource::Increment {
                bits: Arc::clone(&host.bits),
                layout: Arc::clone(&host.layout),
            },
            LinkSource::Imm => LinkNativeSource::Bytecode {
                trace,
                column: TraceLayout::imm(),
            },
            LinkSource::Address => LinkNativeSource::Address { trace },
            LinkSource::Code => {
                let bits = Arc::new(std::array::from_fn(|bit| F128::from_raw(1 << bit)));
                let codes = host.codes;
                return Some((LinkNativeSource::Code { trace, codes }, bits));
            }
            LinkSource::Register(_) => LinkNativeSource::Trace {
                trace,
                column: Self::word(source)?,
            },
        };
        Some((native, Arc::clone(&host.weights)))
    }

    /// Reads a dense source's lifted value at any cycle.
    pub(crate) fn cell(&self, source: LinkSource) -> Option<LinkCell> {
        let (native, weights) = self.native(source)?;
        let lift = if source == LinkSource::Code {
            LinkLift::Raw
        } else {
            let map = BitLinearMap::new(&weights);
            let tables = Box::new(*map.tables());
            let hi32_ones = tables[4][255] + tables[5][255] + tables[6][255] + tables[7][255];
            LinkLift::Word { tables, hi32_ones }
        };
        Some(LinkCell { native, lift })
    }
}

enum LinkLift {
    Raw,
    Word {
        tables: Box<[[F128; 256]; 8]>,
        hi32_ones: F128,
    },
}

/// One dense source's native words and the map that lifts them.
pub(crate) struct LinkCell {
    native: LinkNativeSource,
    lift: LinkLift,
}

impl LinkCell {
    #[inline(always)]
    pub(crate) fn at(&self, cycle: usize) -> F128 {
        let word = self.native.at(cycle);
        if word == 0 {
            return F128::from_raw(0);
        }
        match &self.lift {
            LinkLift::Raw => F128::from_raw(u128::from(word)),
            LinkLift::Word { tables, hi32_ones } => {
                let b = word.to_le_bytes();
                let lo = (tables[0][usize::from(b[0])] + tables[1][usize::from(b[1])])
                    + (tables[2][usize::from(b[2])] + tables[3][usize::from(b[3])]);
                let hi = (word >> 32) as u32;
                if hi == 0 {
                    lo
                } else if hi == u32::MAX {
                    lo + *hi32_ones
                } else {
                    lo + (tables[4][usize::from(b[4])] + tables[5][usize::from(b[5])])
                        + (tables[6][usize::from(b[6])] + tables[7][usize::from(b[7])])
                }
            }
        }
    }
}

/// `eq(point, ·)` as the product of the equality tables of the point's low and
/// high halves: one multiplication per lookup from `2^{n/2+1}` stored values.
pub(crate) struct EqHalves {
    low: Vec<F128>,
    high: Vec<F128>,
    bits: usize,
}

impl EqHalves {
    pub(crate) fn new(point: &[F128]) -> Self {
        let bits = point.len() / 2;
        Self {
            low: eq_table(&point[..bits], None),
            high: eq_table(&point[bits..], None),
            bits,
        }
    }

    /// `eq(point, index)`; rejects an index off the point's cube.
    pub(crate) fn at(&self, index: usize) -> Result<F128, PointsError> {
        let low = self.low.get(index & ((1 << self.bits) - 1));
        let high = self.high.get(index >> self.bits);
        low.zip(high)
            .map(|(low, high)| *low * *high)
            .ok_or(PointsError::Index {
                index,
                variables: self.bits + self.high.len().ilog2() as usize,
            })
    }
}

/// A record's cycle pointer, checked against the `rounds`-variable trace.
fn checked_cycle(rounds: usize, cycle: usize) -> Result<u32, SumcheckError<F128>> {
    u32::try_from(cycle)
        .ok()
        .filter(|_| cycle >> rounds == 0)
        .ok_or_else(|| {
            backend(PointsError::Index {
                index: cycle,
                variables: rounds,
            })
        })
}

/// `Σ_g eq(u, g)` per live cycle, with `cycle(record)` the pointer `σ(g)` of a
/// live record `g` and `None` for a dead one.
fn record_weight<R: Sync>(
    (rounds, u): (usize, &[F128]),
    records: &[R],
    cycle: impl Fn(&R) -> Option<usize> + Sync,
) -> Result<CycleSupport, SumcheckError<F128>> {
    let eq = EqHalves::new(u);
    let mut weight = CycleSupport::gather(records.len(), 1, |g, pushes: &mut Pushes| {
        if let Some(cycle) = cycle(&records[g]) {
            pushes.push(0, checked_cycle(rounds, cycle)?, eq.at(g).map_err(backend)?);
        }
        Ok::<_, SumcheckError<F128>>(())
    })?;
    Ok(weight.swap_remove(0).into_support())
}

impl LinkGroup {
    /// `LinkCycle_P` with outputs `W_f…, Inc, registers, Advice, Imm, count_P`.
    /// The public code `α_code ĉ_f` of flavour `f` is a constant term on
    /// `W_f`. Returns an error unless live record cycles strictly increase.
    pub(crate) fn flag(
        link: &FlagLink,
        draw: &FlagLinkDraw,
        (r_bit, rounds): (&[F128], usize),
        records: &[PortLinkRecord],
    ) -> Result<Self, SumcheckError<F128>> {
        let r_call = draw.r_link.as_slice();
        let flavours = link.flavours.len();
        let call_weights = eq_table(r_call, None);
        // Columns `0..flavours` are the weights and column `flavours` is `count_P`.
        let weights = CycleSupport::gather(records.len(), flavours + 1, |g, pushes| {
            let record = &records[g];
            let cycle = checked_cycle(rounds, record.cycle)?;
            let Some(flavour) = record.flavour else {
                return Ok(());
            };
            if flavour >= flavours {
                return Err(backend(PointsError::Index {
                    index: flavour,
                    variables: flavours,
                }));
            }
            let weight = call_weights.get(g).copied().ok_or_else(|| {
                backend(PointsError::Index {
                    index: g,
                    variables: r_call.len(),
                })
            })?;
            pushes.push(flavour, cycle, weight);
            pushes.push(flavours, cycle, F128::one());
            Ok(())
        })?;
        drop(call_weights);
        if !weights.last().is_some_and(|count| count.increasing()) {
            return Err(missing("flag link cycles must strictly increase"));
        }
        let codes = link.codes(r_bit).map_err(backend)?;
        let terms = link.terms(draw, &codes).map_err(SumcheckError::backend)?;
        Ok(Self {
            weights: weights
                .into_iter()
                .map(|weight| weight.into_support())
                .collect(),
            terms,
            outputs: link.output_slots(),
            straddle: None,
        })
    }

    /// `LinkCycle_{B,c}` with outputs `W_c, Inc, registers`.
    pub(crate) fn class(
        link: &ClassLink,
        draw: &ClassLinkDraw,
        rounds: usize,
        records: &[PortLinkRecord],
    ) -> Result<Self, SumcheckError<F128>> {
        Ok(Self {
            weights: vec![record_weight((rounds, &draw.r_link), records, |record| {
                record.flavour.map(|_| record.cycle)
            })?],
            terms: link.terms(draw).map_err(SumcheckError::backend)?,
            outputs: link.output_slots(),
            straddle: None,
        })
    }

    /// `LinkCycle_P` of a straddle family, `z_P = Σ_j W_P(j)·(α_K Code(j) +
    /// α_A Address(j))`.
    /// Its outputs are `Code, Address, W_P` for the first occupied family and
    /// `W_P` after it.
    pub(crate) fn straddle(
        family: Family,
        draw: &LinkDraws,
        rounds: usize,
        records: &[PortRecord],
        ranks: &[usize],
        first: bool,
    ) -> Result<Self, SumcheckError<F128>> {
        let eq = EqHalves::new(&draw.u);
        if ranks.len() != records.len() {
            return Err(missing("straddle rank count disagrees with replay"));
        }
        let mut weights = CycleSupport::gather(ranks.len(), 1, |ordinal, pushes| {
            let g = ranks[ordinal];
            let record = records
                .get(g)
                .ok_or_else(|| missing("invalid straddle rank"))?;
            pushes.push(
                0,
                checked_cycle(rounds, record.cycle)?,
                eq.at(g).map_err(backend)?,
            );
            Ok::<_, SumcheckError<F128>>(())
        })?;
        Ok(Self {
            weights: vec![weights.swap_remove(0).into_support()],
            terms: draw.terms(),
            outputs: LinkDraws::output_slots(first),
            straddle: Some(family),
        })
    }
}
