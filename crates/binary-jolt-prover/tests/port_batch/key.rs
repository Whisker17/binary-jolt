//! A checked statement with a port plan, and the occupied families' geometry.

use crate::fixture::{family_configuration, prepare, prepare_elf, single_record_words, Prepared};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{Addon, Configuration, Layout, PortBytecode, PortFixture};
use binary_jolt_isa::PortCall;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::prove;

use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::inspect;
use binary_jolt_verifier::stages::link::pointer::PointerLayout;
use binary_jolt_verifier::stages::memory::read::Output as MemoryReadOutput;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::memory::value::Output as MemoryValueOutput;
use binary_jolt_verifier::stages::memory::{bytecode, image, read, value};
use binary_jolt_verifier::stages::reduce::ports::{
    segment_variables, FamilyLowering, PointerSegment, PointerSegments, PortFamily, PortSegments,
    Selector, TileTable, WordSegment, WordSource,
};
use binary_jolt_verifier::verifier::read_router;

use binary_jolt_verifier::statement::CheckedInputs;

use binary_jolt_verifier::transcript::RecordedTranscript;
use common::constants::RAM_START_ADDRESS;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// `KECCAK_F`, `KECCAK_F_XOR`, `SHA3_256_64` and `KECCAK256_64`.
pub const KECCAK: [u32; 4] = [0xc200_000b, 0xc200_100b, 0xc200_200b, 0xc200_300b];
/// The reference `MULMOD` class.
pub const MULMOD: u32 = 0xc400_000b;

/// A prepared program and its checked inputs, before any port plan.
pub struct Key {
    pub prepared: Prepared,
    /// The binary family size exponents the statement is checked under.
    exponents: Vec<u8>,
}

impl Key {
    pub fn new(configuration: Configuration, mode: ProgramMode) -> Self {
        Self {
            prepared: prepare(configuration, mode),
            exponents: Vec::new(),
        }
    }

    /// A program with one live `Zbc` binary record.
    pub fn binary(mode: ProgramMode) -> Self {
        let elf = build_elf64(&single_record_words(4), &[], StrtabOrder::GnuLd);
        let configuration = family_configuration(4);
        Self {
            prepared: prepare_elf(&elf, configuration, mode, &[]),
            exponents: vec![1],
        }
    }

    pub fn checked(&self) -> CheckedInputs<'_, TransparentBits> {
        let Prepared {
            preprocessing,
            statement,
            witness,
        } = &self.prepared;
        CheckedInputs::of_header(
            preprocessing,
            statement,
            witness.trace_exponent().unwrap(),
            witness.layout().log_K_ram() as u8,
            &self.exponents,
            witness.final_pc(),
        )
        .unwrap()
    }
}

/// The port bytecode of `words` under the private port fixture.
pub fn port_code(words: &[u32]) -> PortBytecode {
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let source: Vec<_> = (0_u64..)
        .zip(words)
        .map(|(i, &word)| {
            let pc = RAM_START_ADDRESS + 4 * i;
            fixture
                .decoder()
                .decode_instruction(word, pc, false)
                .unwrap()
        })
        .collect();
    PortBytecode::preprocess(&source, &layout, fixture).unwrap()
}

/// The calls of `words`, grouped by family index in key order.
pub fn calls(words: &[u32]) -> Vec<(usize, Vec<PortCall>)> {
    let code = port_code(words);
    let mut families: Vec<(usize, Vec<PortCall>)> = Vec::new();
    for row in code.rows().iter().filter(|row| row.call.is_some()) {
        let call = PortCall::from_advice_code(u32::try_from(row.imm).unwrap()).unwrap();
        let id = RamPortPlan::family(call);
        match families.iter_mut().find(|(other, _)| *other == id) {
            Some((_, calls)) => calls.push(call),
            None => families.push((id, vec![call])),
        }
    }
    families.sort_by_key(|(id, _)| *id);
    families
}

/// The base layout of a `log_K_ram`-bit RAM: radix-16 affine digits.
fn base(log_K_ram: usize) -> PointerLayout {
    PointerLayout::affine(log_K_ram, log_K_ram.div_ceil(4)).unwrap()
}

/// One segment per word source, then flags, the cycle and one per base.
fn segments(
    words: &[(WordSource, usize)],
    flags: bool,
    cycle: &PointerLayout,
    base: &PointerLayout,
    ports: usize,
) -> PortSegments {
    // Each pointer is committed at its layout's own columns, in one block.
    let pointer = |segment, layout: &PointerLayout| PointerSegments {
        chunks: (layout.chunks().iter())
            .map(|chunk| chunk.columns.clone())
            .collect(),
        blocks: vec![PointerSegment {
            segment,
            columns: 0..layout.aux_columns(),
        }],
    };
    let next = words.len() + usize::from(flags);
    PortSegments {
        words: (words.iter().enumerate())
            .map(|(segment, &(source, lane_bits))| {
                (
                    source,
                    WordSegment {
                        segment,
                        first_lane: 0,
                        lane_bits,
                    },
                )
            })
            .collect(),
        flags: flags.then_some(words.len()),
        cycle: pointer(next, cycle),
        bases: (0..ports)
            .map(|port| pointer(next + 1 + port, base))
            .collect(),
    }
}

/// The family of `calls` with `records` record bits over the statement's
/// cycle and RAM exponents: Keccak commits its increment and flags,
/// `MULMOD` its output increment and `live` live records.
pub fn family(
    calls: &[PortCall],
    records: usize,
    live: usize,
    (log_T, log_K_ram): (usize, usize),
) -> PortFamily {
    let lowering = FamilyLowering::new(calls).unwrap();
    let cycle = PointerLayout::new(log_T).unwrap();
    let base = base(log_K_ram);
    let (words, selector) = match calls[0] {
        PortCall::Keccak(call) => {
            let (port, _) = KeccakPartition::of(call).writer().unwrap();
            (
                vec![(WordSource::Increment(port), lowering.lane_bits())],
                Selector::Flags,
            )
        }
        PortCall::Bigint(_) => {
            let tiles = TileTable::one_class(0, live as u32, records).unwrap();
            (vec![(WordSource::Increment(2), 2)], Selector::Tiles(tiles))
        }
    };
    let ports = lowering.ports();
    let segments = segments(
        &words,
        matches!(selector, Selector::Flags),
        &cycle,
        &base,
        ports,
    );
    let ram = Layout::new(1, log_K_ram, 0x7fff_8000).unwrap();
    PortFamily::new(
        lowering,
        records,
        selector,
        cycle,
        vec![base; ports],
        ram,
        segments,
    )
    .unwrap()
}

/// Each segment's local variables before the record bits, by segment number.
pub fn segment_widths(family: &PortFamily) -> Vec<u32> {
    let mut widths = Vec::new();
    for (segment, variables) in segment_variables(family) {
        if widths.len() <= segment {
            widths.resize(segment + 1, 0);
        }
        widths[segment] = u32::try_from(variables.unwrap()).unwrap();
    }
    widths
}

/// Disjoint aligned rectangles of `width + records` variables each, stacked
/// by row in one sheet of `2^log_columns` columns.
pub fn stacked(family: &PortFamily, log_columns: u32) -> Vec<Rect> {
    let mut row = 0_u64;
    (segment_widths(family).into_iter())
        .map(|width| {
            let size = width + family.records as u32;
            let log_columns = log_columns.min(size);
            let log_rows = size - log_columns;
            let rect = Rect {
                column: 0,
                row: row.next_multiple_of(1 << log_rows),
                log_columns,
                log_rows,
            };
            row = rect.row + (1 << log_rows);
            rect
        })
        .collect()
}

/// RAM batch outputs after the verifier replays a proof through Bytecode.
pub struct Replayed {
    pub memory_read: MemoryReadOutput,
    pub memory_value: MemoryValueOutput,
}

impl Key {
    /// An honest proof of the key's program.
    pub fn prove(&self) -> Vec<u8> {
        let Prepared {
            preprocessing,
            statement,
            witness,
        } = &self.prepared;
        prove(
            preprocessing,
            statement,
            witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    }

    /// Replays the verifier on `proof` through batch `memory.bytecode`, that
    /// batch under `checked`, which may add a port plan to the key's statement.
    pub fn replay(&self, proof: &[u8], checked: &CheckedInputs<'_, TransparentBits>) -> Replayed {
        let plain = self.checked();
        let header = inspect(
            proof,
            self.prepared.preprocessing.verifier(),
            &self.prepared.statement,
        )
        .unwrap();
        let mut router = read_router::<_, RecordedTranscript>(&plain, &header, None, &[]).unwrap();
        let router_cycles_output = router.read_cycles(&plain).unwrap().output;
        let router_slots_output = router.slots;
        let channel = &mut router.channel;
        let memory_read = read::verify::verify_stream(
            &plain,
            channel,
            &mut router.phases,
            &router_slots_output,
            &router_cycles_output,
        )
        .unwrap()
        .output;
        let memory_image_output = plain.static_geometry().is_some().then(|| {
            image::verify::verify_stream(&plain, channel, &router_slots_output, &memory_read)
                .unwrap()
        });
        let memory_value = value::verify::verify_stream(
            &plain,
            channel,
            &router_slots_output,
            &memory_read,
            memory_image_output.as_ref(),
            &Default::default(),
            Default::default(),
            |_, _| None,
        )
        .unwrap();
        let inputs = bytecode::verify::from_upstream(
            checked,
            &router_slots_output,
            &router_cycles_output,
            &memory_read,
            &memory_value,
            None,
        )
        .unwrap();
        let _ = inputs.verify_native_stream(checked, channel).unwrap();
        Replayed {
            memory_read,
            memory_value,
        }
    }
}
