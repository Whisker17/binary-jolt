//! Capture-time lowering for the shared BitZ and Keccak driver. K owns its
//! native proof and internal challenges. X owns normalization and registration.
//! Only BitZ and common round outputs have writer addresses in this plan.

#[cfg(test)]
use binary_jolt_transcript::schedule::Channel;
use binary_jolt_transcript::schedule::ValueRange;
use binary_jolt_verifier::{
    bitz::{
        exponent::batch::{Batch, ARITY, ARITY_LOG},
        plan::Levels,
    },
    chains::{Chains, Tick},
    grinding::GrindBits,
    transcript::BinaryJoltTranscript,
};
#[cfg(test)]
use jolt_field::F128;
#[cfg(test)]
use jolt_poly::{eval_round_wire, WireFormat};
use std::{num::TryFromIntError, ops::Range};

pub(crate) const CAPACITY: usize = 1024;
const _: () = assert!(size_of::<Command>() <= 64);

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PlanError {
    Geometry,
    Difficulty,
    Overflow,
    Capacity,
    #[cfg(test)]
    Exhausted,
    #[cfg(test)]
    Polynomial,
    #[cfg(test)]
    Claim,
}

impl From<TryFromIntError> for PlanError {
    fn from(_: TryFromIntError) -> Self {
        Self::Overflow
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Front {
    /// Low and top Keccak partitions are both present.
    pub mixed: bool,
    pub registration: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Active,
    /// Save this challenge for finish_rounds, even if the peer continues.
    Last,
    Pad,
    Absent,
}

impl Step {
    fn at(index: usize, length: usize) -> Self {
        if index >= length {
            Self::Pad
        } else if index + 1 == length {
            Self::Last
        } else {
            Self::Active
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Round {
    pub index: u32,
    pub degree: u32,
    pub bits: u32,
    pub bitz: Step,
    pub keccak: Step,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Op {
    BitzHead,
    Columns {
        bits: u32,
    },
    Roots,
    Slots {
        bits: u32,
    },
    KeccakHead,
    KeccakLayer {
        rounds: u32,
    },
    /// Absolute command range, excluding the entry, prologue and exit.
    BeginLayer(ValueRange),
    BindInput,
    Prologue,
    Round(Round),
    /// Finish each nonempty prefix once before publishing the four children.
    Children,
    Terminals,
    Check,
    Selector {
        bits: u32,
    },
    Beta,
    Leaves,
    /// X combines the bit claims, binds the splits and normalizes arithmetic.
    Normalize,
    KeccakTail,
    Split,
    BigintRegistration,
    RegisterRam,
    Outer,
}

#[cfg(test)]
impl Op {
    /// Field framing at the cursor boundary. BindInput is silent in clear mode.
    pub fn channel(self) -> Option<Channel> {
        match self {
            Self::Round(_) => Some(Channel::Private),
            Self::BitzHead | Self::Roots | Self::Children | Self::Leaves | Self::Terminals => {
                Some(Channel::Public)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Writer {
    Bitz,
    Shared,
}

/// Ranges are half-open in elements, relative to the writer and to the
/// challenge and vector cursors at entry. K operations borrow their own slots.
#[derive(Debug)]
pub(crate) struct Command {
    pub op: Op,
    pub bitz: Option<u8>,
    pub keccak: Option<u8>,
    pub writer: Writer,
    pub fields: Range<u32>,
    pub nonces: Range<u32>,
    pub challenges: Range<u32>,
    pub vectors: Range<u32>,
}

#[derive(Debug, Default)]
struct Output {
    fields: u32,
    nonces: u32,
}

impl Output {
    fn bytes(&self) -> u64 {
        u64::from(self.fields) * 16 + u64::from(self.nonces) * 8
    }
}

#[derive(Debug, Default)]
pub(crate) struct Plan {
    commands: Vec<Command>,
    bitz: Output,
    shared: Output,
    challenges: u32,
    vectors: u32,
}

pub(crate) fn reserve(cursor: &mut u32, count: u32) -> Result<Range<u32>, PlanError> {
    let start = *cursor;
    *cursor = start.checked_add(count).ok_or(PlanError::Overflow)?;
    Ok(start..*cursor)
}

impl Plan {
    pub fn commands(&self) -> &[Command] {
        &self.commands
    }

    pub fn bytes(&self, writer: Writer) -> u64 {
        match writer {
            Writer::Bitz => self.bitz.bytes(),
            Writer::Shared => self.shared.bytes(),
        }
    }

    pub fn lower(chains: Chains<'_>, levels: &Levels, front: Front) -> Result<Self, PlanError> {
        Self::with_capacity(chains, levels, front, CAPACITY)
    }

    pub fn with_capacity(
        chains: Chains<'_>,
        levels: &Levels,
        front: Front,
        capacity: usize,
    ) -> Result<Self, PlanError> {
        if capacity > CAPACITY {
            return Err(PlanError::Capacity);
        }
        let batch = Batch::new(levels);
        let has_k = chains.keccak_shape().is_some();
        if front.mixed && !has_k {
            return Err(PlanError::Geometry);
        }
        let mut plan = Self {
            commands: Vec::with_capacity(capacity),
            ..Self::default()
        };
        let boundary = |plan: &mut Self, op| plan.emit(None, op, batch, front);
        if !levels.is_empty() {
            boundary(&mut plan, Op::BitzHead)?;
            if batch.column_log() != 0 {
                let bits = batch
                    .root_grind_bits::<BinaryJoltTranscript>()
                    .map_err(|_| PlanError::Difficulty)?;
                boundary(&mut plan, Op::Columns { bits })?;
            }
            boundary(&mut plan, Op::Roots)?;
            if batch.slot_log() != 0 {
                let bits = batch
                    .slot_grind_bits::<BinaryJoltTranscript>()
                    .map_err(|_| PlanError::Difficulty)?;
                boundary(&mut plan, Op::Slots { bits })?;
            }
        }
        let register_first = front.registration && has_k && !chains.has_shared_ticks();
        if register_first {
            boundary(&mut plan, Op::BigintRegistration)?;
        }
        if has_k {
            boundary(&mut plan, Op::KeccakHead)?;
        }
        let mut layers = batch.layers();
        for tick in chains.ticks() {
            let entry = u32::try_from(plan.commands.len())?;
            let mut issue = |op| plan.emit(Some(tick), op, batch, front);
            let k = tick.keccak_rounds();
            let Some(layer) = tick.bitz else {
                issue(Op::KeccakLayer {
                    rounds: k.try_into()?,
                })?;
                continue;
            };
            let expected = layers.next().ok_or(PlanError::Geometry)?;
            let b = layer.parent_vars();
            if expected.index() != layer.index() || expected.parent_vars() != b {
                return Err(PlanError::Geometry);
            }
            let shared = tick.keccak.is_some();
            let bind = shared || b != 0;
            let start = entry
                .checked_add(1 + u32::from(bind) + u32::from(shared))
                .ok_or(PlanError::Overflow)?;
            let len = u32::try_from(b.max(k))?;
            if start.checked_add(len).ok_or(PlanError::Overflow)? as usize > capacity {
                return Err(PlanError::Capacity);
            }
            issue(Op::BeginLayer(ValueRange { start, len }))?;
            if bind {
                issue(Op::BindInput)?;
            }
            if shared {
                issue(Op::Prologue)?;
                for (i, scheduled) in tick.shared_rounds::<BinaryJoltTranscript>().enumerate() {
                    let (degree, bits) = scheduled.map_err(|_| PlanError::Difficulty)?;
                    issue(Op::Round(Round {
                        index: i.try_into()?,
                        degree: degree.try_into()?,
                        bits,
                        bitz: Step::at(i, b),
                        keccak: Step::at(i, k),
                    }))?;
                }
            } else {
                for i in 0..b {
                    let bits = layer
                        .round_grind_bits::<BinaryJoltTranscript>(i)
                        .map_err(|_| PlanError::Difficulty)?;
                    issue(Op::Round(Round {
                        index: i.try_into()?,
                        degree: ARITY.try_into()?,
                        bits,
                        bitz: Step::at(i, b),
                        keccak: Step::Absent,
                    }))?;
                }
            }
            issue(Op::Children)?;
            if shared {
                issue(Op::Terminals)?;
            }
            issue(Op::Check)?;
            let bits = layer
                .child_grind_bits::<BinaryJoltTranscript>()
                .map_err(|_| PlanError::Difficulty)?;
            issue(Op::Selector { bits })?;
            if shared {
                issue(Op::Beta)?;
            }
        }
        if layers.next().is_some() {
            return Err(PlanError::Geometry);
        }
        if !levels.is_empty() {
            boundary(&mut plan, Op::Leaves)?;
            boundary(&mut plan, Op::Normalize)?;
        }
        if has_k {
            boundary(&mut plan, Op::KeccakTail)?;
            boundary(&mut plan, Op::Split)?;
        }
        if front.registration && !register_first {
            boundary(&mut plan, Op::BigintRegistration)?;
        }
        if has_k {
            boundary(&mut plan, Op::RegisterRam)?;
        }
        boundary(&mut plan, Op::Outer)?;
        if u64::from(plan.bitz.fields) != batch.sent_values_with_ticks(chains) {
            return Err(PlanError::Geometry);
        }
        // The resident proof writers take byte offsets as well as field indices.
        for writer in [Writer::Bitz, Writer::Shared] {
            let _ = u32::try_from(plan.bytes(writer))?;
        }
        Ok(plan)
    }

    fn emit(
        &mut self,
        tick: Option<Tick>,
        op: Op,
        batch: Batch<'_>,
        front: Front,
    ) -> Result<(), PlanError> {
        if self.commands.len() >= self.commands.capacity() {
            return Err(PlanError::Capacity);
        }
        let bitz = tick
            .and_then(|t| t.bitz)
            .map(|layer| u8::try_from(layer.index()))
            .transpose()?;
        let keccak = tick.and_then(|t| t.keccak).map(u8::try_from).transpose()?;
        let (width, draws, bits) = match op {
            Op::Columns { bits } => (0, batch.column_log().try_into()?, bits),
            Op::Roots => (batch.asserted_root_count().try_into()?, 0, 0),
            Op::Slots { bits } => (0, batch.slot_log().try_into()?, bits),
            Op::Round(r) => (r.degree, 1, r.bits),
            Op::Children => (ARITY.try_into()?, 0, 0),
            Op::Selector { bits } => (0, ARITY_LOG.try_into()?, bits),
            Op::Leaves => (batch.forest_count().try_into()?, 0, 0),
            _ => (0, 0, 0),
        };
        if bits != 0 && GrindBits::new(bits).is_none() {
            return Err(PlanError::Difficulty);
        }
        let vectors = match op {
            Op::KeccakHead => 1 + u32::from(front.mixed),
            Op::BigintRegistration => 1,
            _ => 0,
        };
        let (writer, output) = if matches!(op, Op::Round(_)) && keccak.is_some() {
            (Writer::Shared, &mut self.shared)
        } else {
            (Writer::Bitz, &mut self.bitz)
        };
        self.commands.push(Command {
            op,
            bitz,
            keccak,
            writer,
            fields: reserve(&mut output.fields, width)?,
            nonces: reserve(&mut output.nonces, u32::from(bits != 0))?,
            challenges: reserve(&mut self.challenges, draws)?,
            vectors: reserve(&mut self.vectors, vectors)?,
        });
        Ok(())
    }
}

/// Model parallel minimum reduction. Visit a whole batch in reverse lane
/// order so the first lane to report a hit cannot determine the nonce.
#[cfg(test)]
pub(crate) fn bounded_grind(
    bits: u32,
    mut hit: impl FnMut(u64) -> bool,
) -> Result<Option<u64>, PlanError> {
    if bits == 0 {
        return Ok(None);
    }
    let end = GrindBits::new(bits)
        .ok_or(PlanError::Difficulty)?
        .nonce_bound();
    const LANES: usize = 32;
    for start in (0..end).step_by(LANES) {
        let batch = start..end.min(start + LANES as u64);
        if let Some(winner) = batch.rev().filter(|&nonce| hit(nonce)).min() {
            return Ok(Some(winner));
        }
    }
    Err(PlanError::Exhausted)
}

#[cfg(test)]
const ONE: F128 = F128::from_raw(1);

/// Apply the equality factor without dividing by either endpoint. A zero
/// coordinate still leaves a degree-five polynomial for a raw quartic.
#[cfg(test)]
pub(crate) fn weight_equality(poly: &mut Vec<F128>, prefix: F128, tau: F128) {
    poly.push(F128::default());
    let mut previous = F128::default();
    for coefficient in poly {
        let raw = *coefficient;
        *coefficient = prefix * (raw * (ONE + tau) + previous);
        previous = raw;
    }
}

/// CPU interpretation of the shared scalar slots. An active cursor supplies
/// full, equality-weighted coefficients before multiplication by alpha.
#[cfg(test)]
pub(crate) struct Mix {
    claims: [F128; 2],
    weights: [F128; 2],
    suffix: [F128; 2],
}

#[cfg(test)]
impl Mix {
    pub fn new(claims: [F128; 2], weights: [F128; 2]) -> Self {
        Self {
            claims,
            weights,
            suffix: [ONE; 2],
        }
    }

    fn scaled(&self, values: [F128; 2]) -> F128 {
        self.weights[0] * self.suffix[0] * values[0] + self.weights[1] * self.suffix[1] * values[1]
    }

    pub fn sum(&self) -> F128 {
        self.scaled(self.claims)
    }

    pub fn terminal(&self, values: [F128; 2]) -> bool {
        self.scaled(values) == self.sum()
    }

    pub fn prepare<'a>(
        &'a mut self,
        round: Round,
        polys: [&'a [F128]; 2],
    ) -> Result<Pending<'a>, PlanError> {
        let degree = round.degree as usize;
        let expected = if round.bitz == Step::Pad {
            3
        } else {
            ARITY + 1
        };
        if degree != expected || (round.bitz == Step::Pad && round.keccak == Step::Pad) {
            return Err(PlanError::Polynomial);
        }
        let mut coeffs = [F128::default(); ARITY + 2];
        for (i, step) in [round.bitz, round.keccak].into_iter().enumerate() {
            let scale = self.weights[i] * self.suffix[i];
            let poly = polys[i];
            match step {
                Step::Pad if poly.is_empty() => {
                    let value = scale * self.claims[i];
                    coeffs[0] += value;
                    coeffs[1] += value;
                }
                Step::Active | Step::Last if poly.len() == [ARITY + 2, 4][i] => {
                    if poly[1..].iter().copied().sum::<F128>() != self.claims[i] {
                        return Err(PlanError::Claim);
                    }
                    for (target, &value) in coeffs.iter_mut().zip(poly) {
                        *target += scale * value;
                    }
                }
                _ => return Err(PlanError::Polynomial),
            }
        }
        // The private compressed wire omits just the linear coefficient.
        coeffs[1] = coeffs[0];
        Ok(Pending {
            mix: self,
            polys,
            coeffs,
            degree,
        })
    }
}

/// One prepared message borrows the member replies through its single bind.
#[cfg(test)]
pub(crate) struct Pending<'a> {
    mix: &'a mut Mix,
    polys: [&'a [F128]; 2],
    coeffs: [F128; ARITY + 2],
    degree: usize,
}

#[cfg(test)]
impl Pending<'_> {
    pub fn wire(&self) -> &[F128] {
        &self.coeffs[1..=self.degree]
    }

    pub fn bind(self, rho: F128) -> Result<(), PlanError> {
        let expected = eval_round_wire(WireFormat::Compressed, self.wire(), self.mix.sum(), rho);
        for (i, poly) in self.polys.iter().enumerate() {
            if poly.is_empty() {
                self.mix.suffix[i] *= ONE + rho;
            } else {
                self.mix.claims[i] = poly.iter().rev().fold(F128::default(), |a, &c| a * rho + c);
            }
        }
        if self.mix.sum() != expected {
            return Err(PlanError::Claim);
        }
        Ok(())
    }
}
