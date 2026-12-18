#[cfg(all(test, not(feature = "cuda")))]
use std::error::Error;
use std::ops::RangeInclusive;

use binary_jolt_arith::FamilyKind;
use binary_jolt_prover::plane::BinaryWitnessView;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;

use super::composite::{bank_ids, reserve_banks, shape_error, upload};
use crate::device::schedule::ram::batch::{BoundMember, LocalStep};
use crate::device::schedule::registers::{
    directory_from, increments_from, MemberStep, PairedRegistersRead, PairedRegistersValue,
    RegistersRead, RegistersValue,
};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

pub(super) fn gf_capacity(families: &FamilyDescriptor) -> Option<usize> {
    families
        .binary()
        .iter()
        .find(|family| family.kind == FamilyKind::GfMultiply.code())
        .map(|family| 1usize << family.n.min(families.log_T() as u32))
}

#[derive(Debug)]
pub(super) struct PairLayout {
    capacity: usize,
    directory: TableId<F128>,
    inc_hi: TableId<F128>,
}

pub(super) struct PairSource {
    pub directory: DeviceTable<F128>,
    pub packed: Vec<F128>,
    pub inc_hi: DeviceTable<F128>,
    pub inc_map: DeviceTable<F128>,
    pub live: usize,
}

impl PairLayout {
    pub fn declare(
        shape: &mut Shape,
        capacity: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let cycles = 1usize << shape.log_t();
        Ok(Self {
            capacity,
            directory: shape.table(cycles.div_ceil(32), live.clone())?,
            inc_hi: shape.table(capacity.div_ceil(2), live)?,
        })
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn prepare(
        &self,
        ctx: &ProofContext,
        witness: BinaryWitnessView<'_>,
        inc_map: DeviceTable<F128>,
    ) -> Result<PairSource, ScheduleError> {
        let calls = witness.gf_calls().ok_or_else(shape_error)?;
        let pairs = witness.gf_pairs().ok_or_else(shape_error)?;
        if calls.len() > self.capacity
            || pairs.len() != calls.len()
            || pairs
                .iter()
                .zip(calls)
                .any(|(pair, &(cycle, _))| pair.cycle != cycle as u64)
        {
            return Err(shape_error());
        }
        let carryless = witness.carryless_calls().ok_or_else(shape_error)?;
        let packed = directory_from(
            witness.cycle_count(),
            [calls, carryless].map(|xs| xs.iter().map(|&(cycle, _)| cycle)),
        )?;
        let increments = increments_from(pairs.iter().map(|pair| pair.rd_hi_pre ^ pair.rd_hi_post));
        Ok(PairSource {
            directory: upload(ctx, self.directory, &packed)?,
            packed,
            inc_hi: upload(ctx, self.inc_hi, &increments)?,
            inc_map,
            live: calls.len(),
        })
    }
}

#[derive(Debug)]
pub(super) enum Banks<T, const N: usize, const P: usize> {
    Single([T; N], [T; N]),
    Paired([T; P], [T; P]),
}

#[derive(Debug)]
pub(super) struct BankLayout<const N: usize, const P: usize> {
    ids: Banks<TableId<F128>, N, P>,
    a: usize,
    b: usize,
}

impl<const N: usize, const P: usize> BankLayout<N, P> {
    pub fn declare(
        shape: &mut Shape,
        paired: bool,
        a: usize,
        b: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let ids = if paired {
            Banks::Paired(bank_ids(shape, a, live.clone())?, bank_ids(shape, b, live)?)
        } else {
            Banks::Single(bank_ids(shape, a, live.clone())?, bank_ids(shape, b, live)?)
        };
        Ok(Self { ids, a, b })
    }

    pub fn reserve(
        &self,
        ctx: &ProofContext,
    ) -> Result<Banks<DeviceTable<F128>, N, P>, ScheduleError> {
        Ok(match self.ids {
            Banks::Single(a, b) => Banks::Single(
                reserve_banks(ctx, a, self.a)?,
                reserve_banks(ctx, b, self.b)?,
            ),
            Banks::Paired(a, b) => Banks::Paired(
                reserve_banks(ctx, a, self.a)?,
                reserve_banks(ctx, b, self.b)?,
            ),
        })
    }
}

macro_rules! bind_registers {
    ($producer:ident) => {
        impl<'a> From<$producer<'a>> for BoundMember<'a> {
            fn from(producer: $producer<'a>) -> Self {
                Self {
                    inputs: producer.batch_inputs().to_vec(),
                    emit: Box::new(move |projection, step| {
                        producer.emit_batch(
                            projection,
                            match step {
                                LocalStep::Round(round) => MemberStep::Round { round },
                                LocalStep::Outputs { first, len } => MemberStep::Terminal {
                                    first,
                                    len,
                                    slot: 0,
                                },
                            },
                        )
                    }),
                }
            }
        }
    };
}
bind_registers!(RegistersRead);
bind_registers!(PairedRegistersRead);
bind_registers!(RegistersValue);
bind_registers!(PairedRegistersValue);

// keep: (b) a pinned GF family can have no calls in one cut of a stream
#[cfg(all(test, not(feature = "cuda")))]
#[test]
fn reserved_gf_with_no_calls() -> Result<(), Box<dyn Error>> {
    use crate::device::schedule::registers::{validate_directory_live_gf, INC_MAP_FIELDS};
    use crate::CudaBackend;
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::whir::WhirBits;

    let program = Program::CountingLoop;
    let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        program,
        6,
        program.words(),
        3,
        ProgramMode::Committed,
        Configuration::RV64I.with(Addon::Xgf128),
    );
    let WitnessTraceRef::Narrow(trace) = witness.trace() else {
        return Err("fixture digits must fit a narrow trace".into());
    };
    let mut shape = Shape::new(6, 1, vec![]);
    let layout = PairLayout::declare(&mut shape, 8, 0..=0)?;
    let map = shape.table(INC_MAP_FIELDS, 0..=0)?;
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let ctx = session.context();
    let source = layout.prepare(ctx, trace.plane_view(), ctx.reserve(map, INC_MAP_FIELDS)?)?;
    assert_eq!(source.live, 0);
    assert_eq!(source.inc_hi.len(), 1);
    validate_directory_live_gf(&source.packed, 64, 0)?;
    Ok(())
}
