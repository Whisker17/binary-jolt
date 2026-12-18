//! The two static Bytecode jobs for a configured Pair lane. Both program
//! modes use the encoded face, including the odd aperture and invalid tail.

use std::ops::Range;

use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::straddle::kind_code;
use binary_jolt_arith::{Bytecode, Codec, FamilyKind, KindSelector, Variant, SHEET_COLUMNS};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::claims::bytecode_read::{BytecodeConsumer, FamilyOccupancy};
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::public::bytecode::HaltSuccessor;
use binary_jolt_verifier::public::routes::{factor_slots, Factor, SHORT_VARIABLES};
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_field::F128;

use super::{ScheduleError, PUBLIC_COLUMNS};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};
use crate::device::{DeviceTable, ProofContext};

const VARIANTS: usize = 64;
const REGISTERS: usize = 32;
const NATIVE: usize = 17;
const WORDS: usize = 4 * 8 * 256;

/// Disjoint field ranges in the resident interpreter's draw bank. The last
/// range starts at Imm and ends after the last consumer or straddle draw.
#[derive(Clone, Debug)]
pub struct PairSlots {
    pub router: Range<usize>,
    pub registers: Range<usize>,
    pub coefficients: Range<usize>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct VariantMap {
    digits: [u8; 3],
    present: u8,
    branch: u8,
    store: u8,
    access: u8,
    straddle: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Recipe {
    pc_base: u64,
    halt: [u64; 3],
    rows: u32,
    extent: u32,
    upper: [u32; 2],
    high: [u32; 4],
    variants: u32,
    lanes: [u32; 8],
    bit: u32,
    register: u32,
    coeff: u32,
    selectors: [[u32; 2]; 4],
    exit: u32,
    pair: u32,
    reflected: [u32; 4],
    advice: u32,
    advice_variant: u32,
    straddle: u32,
    aperture: u32,
    occupied: u32,
    crossing: u32,
    check_halt: u32,
    map: [VariantMap; VARIANTS],
}

#[repr(C)]
struct Args {
    recipe: Recipe,
    face: *const F128,
    draws: *const F128,
    lookup: *mut F128,
    output: *mut F128,
}

const _: () = assert!(size_of::<Recipe>() == 712 && size_of::<Args>() == 744);

#[derive(Clone, Debug)]
pub struct PairPlan {
    recipe: Recipe,
    fields: usize,
}

fn malformed() -> ScheduleError {
    ScheduleError::at(0, Failure::TableShape)
}

impl PairPlan {
    /// Derive occupancy from the declared domains. A configured, unexecuted
    /// GF instruction still has a Pair bit, but there is no Pair challenge.
    pub fn new(
        code: &Bytecode,
        families: &FamilyDescriptor,
        halt: Option<bool>,
        slots: PairSlots,
    ) -> Result<Self, ScheduleError> {
        let config = code.configuration();
        let layout = families.layout();
        let lanes = LaneLayout::new(config);
        if !config.xgf128()
            || config != layout.configuration()
            || layout.log_K_bytecode() != code.log_K()
            || layout.lowest_address() != code.lowest_address()
            || code.log_K() > config.max_log_bytecode()
            || code.rows().len() != 1 << code.log_K()
            || config.register_count() != REGISTERS
            || config.variant_count() > VARIANTS
            || lanes.used() > SHEET_COLUMNS
        {
            return Err(malformed());
        }
        Bytecode::check_aperture(code.pc_base(), code.extent(), code.log_K(), config)
            .map_err(|_| malformed())?;
        let pair = families
            .binary()
            .iter()
            .any(|family| family.kind == FamilyKind::GfMultiply.code());
        let crossing = families.straddle_records().iter().any(Option::is_some);
        let consumers = BytecodeConsumer::present(
            config,
            FamilyOccupancy {
                pair,
                advice: !families.binary().is_empty() || families.integer_placement().is_some(),
                bigint: families.has_bigint_records(),
            },
        );
        let ranges = [&slots.router, &slots.registers, &slots.coefficients];
        let fields = ranges
            .iter()
            .map(|range| range.end)
            .max()
            .ok_or_else(malformed)?;
        let count = NATIVE + consumers.len() + usize::from(crossing);
        if fields > u32::MAX as usize
            || slots.router.len() != SHORT_VARIABLES
            || slots.registers.len() != config.log_register_count()
            || slots.coefficients.len() != count
            || ranges.iter().enumerate().any(|(i, a)| {
                ranges[..i]
                    .iter()
                    .any(|b| a.start < b.end && b.start < a.end)
            })
        {
            return Err(malformed());
        }
        let consumer = |name| {
            consumers
                .iter()
                .position(|&(_, c)| c == name)
                .map(|i| (NATIVE + i) as u32)
                .ok_or_else(malformed)
        };
        let mut map = [VariantMap::default(); VARIANTS];
        for (row, v) in map.iter_mut().zip(config.variants()) {
            let access = v.line_for(config).access;
            row.branch = u8::from(config.kind_digit(v, KindSelector::Branch).is_some());
            row.store = u8::from(config.kind_digit(v, KindSelector::Store).is_some());
            row.access = u8::from(access.is_some());
            row.straddle = access
                .and_then(|a| a.kind)
                .and_then(kind_code)
                .unwrap_or_default();
            for (index, kind) in [KindSelector::Shift, KindSelector::Access, KindSelector::Key]
                .into_iter()
                .enumerate()
            {
                if let Some(digit) = config.kind_digit(v, kind) {
                    row.present |= 1 << index;
                    row.digits[index] = digit as u8;
                }
            }
        }
        let select = |r, f| {
            let range = factor_slots(r, f).map_err(|_| malformed())?;
            Ok::<_, ScheduleError>([
                (slots.router.start + range.start) as u32,
                range.len() as u32,
            ])
        };
        let codec = Codec::for_configuration(config, code.lowest_address(), code.pc_base());
        let (upper, wrapped) = codec.upper_words();
        let recipe = Recipe {
            pc_base: code.pc_base(),
            halt: if let Some(panic) = halt {
                let [_, imm, regs] = HaltSuccessor::recipe(panic);
                let opcode = config
                    .selector(HaltSuccessor::variant(panic))
                    .ok_or_else(malformed)?;
                [1 << opcode, imm, regs]
            } else {
                [0; 3]
            },
            rows: code.rows().len() as u32,
            extent: code.extent() as u32,
            upper: [upper, upper ^ wrapped],
            high: codec.pc_plus_imm_high_words(),
            variants: config.variant_count() as u32,
            lanes: [
                lanes.rs1.start,
                lanes.rs2.start,
                lanes.rd.start,
                lanes.imm_low.start,
                lanes.sign_nonmem,
                lanes.pc_plus_imm_low.start,
                lanes.exit.start,
                lanes.pair.start,
            ]
            .map(|n| n as u32),
            bit: slots.router.start as u32,
            register: slots.registers.start as u32,
            coeff: slots.coefficients.start as u32,
            selectors: [
                select(Router::Variant, Factor::Variant)?,
                select(Router::Shift, Factor::ShiftKind)?,
                select(Router::Memory, Factor::AccessKind)?,
                select(Router::Compare, Factor::KeyKind)?,
            ],
            exit: if config.ap() {
                consumer(BytecodeConsumer::Exit)?
            } else {
                0
            },
            pair: if pair {
                consumer(BytecodeConsumer::Pair)?
            } else {
                0
            },
            reflected: if pair {
                [
                    consumer(BytecodeConsumer::Rs1Reflected)?,
                    consumer(BytecodeConsumer::Rs2Reflected)?,
                    consumer(BytecodeConsumer::RdReadReflected)?,
                    consumer(BytecodeConsumer::RdWriteReflected)?,
                ]
            } else {
                [0; 4]
            },
            advice: consumer(BytecodeConsumer::Advice)?,
            advice_variant: config.selector(Variant::ADVICE).ok_or_else(malformed)? as u32,
            straddle: (NATIVE + consumers.len()) as u32,
            aperture: u32::from(config.ap()),
            occupied: u32::from(pair),
            crossing: u32::from(crossing),
            check_halt: u32::from(halt.is_some()),
            map,
        };
        Ok(Self { recipe, fields })
    }

    pub const fn lookup_fields(&self) -> usize {
        WORDS + 2 * VARIANTS + 4 * REGISTERS
    }

    pub fn output_fields(&self) -> usize {
        self.recipe.rows as usize * PUBLIC_COLUMNS
    }

    /// The face is the same four packed words per row used for static
    /// openings. The five SoA outputs are Router, Read, Value, PC and membership.
    pub fn launch(
        &self,
        context: &ProofContext,
        face: &DeviceTable<F128>,
        draws: &DeviceTable<F128>,
        lookup: &DeviceTable<F128>,
        output: &DeviceTable<F128>,
    ) -> Result<(), ScheduleError> {
        let tables = [face, draws, lookup, output];
        if face.len() != 2 * self.recipe.rows as usize
            || draws.len() < self.fields
            || lookup.len() != self.lookup_fields()
            || output.len() != self.output_fields()
            || lookup.is_read_only()
            || output.is_read_only()
            || tables
                .iter()
                .enumerate()
                .any(|(i, t)| tables[..i].iter().any(|s| s.device() == t.device()))
        {
            return Err(malformed());
        }
        let args = Args {
            recipe: self.recipe,
            face: face.device().cast(),
            draws: draws.device().cast(),
            lookup: lookup.device_mut().cast(),
            output: output.device_mut().cast(),
        };
        for (phase, name) in [(0, "cuda.g.B.lookup"), (1, "cuda.g.B.rows")] {
            context.launch(name, tables.into_iter(), |stream| {
                launch(&args, stream, phase)
            })?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn launch(args: &Args, stream: Handle, phase: u32) -> Status {
    unsafe extern "C" {
        fn binary_jolt_launch_pair_rows(args: *const Args, stream: Handle, phase: u32) -> Status;
    }
    crate::device::telemetry::called("binary_jolt_launch_pair_rows");
    // SAFETY: launch validates the disjoint leases, lengths and draw offsets.
    // Both kernels copy the recipe and share this context's compute stream.
    unsafe { binary_jolt_launch_pair_rows(args, stream, phase) }
}

#[cfg(not(feature = "cuda"))]
fn launch(_: &Args, _: Handle, _: u32) -> Status {
    ERROR_NO_DEVICE
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
