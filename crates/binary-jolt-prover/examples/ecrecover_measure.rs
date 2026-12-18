//! Count, trace and prove source-built secp256k1 recovery and verification guests.
//!
//! `cargo run --release -p binary-jolt-prover --example ecrecover_measure -- count`
//! `cargo run --release -p binary-jolt-prover --example ecrecover_measure -- trace ELF`
//! `batch COUNT DIR` writes the input and expected output of the first `COUNT`
//! recoveries to `DIR/input.bin` and `DIR/expected.bin`.
//! Build `trace-precompile`, `trace-verify`, `prove`, `prove-chunks` and `scale` with
//! `--features test-utils`.
//! `trace-verify [software|precompile] ELF` traces the verification guest
//! (`ecverify`); the arm defaults to `precompile`. Run one process per proof sample.
//! `prove-chunks <software|precompile> ELF LOG_T` measures the recovery guest.
//! The software control proves its First chunk. The precompile arm proves every chunk.
//! `scale <software|precompile> ELF MAX_LOG_T` traces recoveries one at a time and
//! prints the empty batch's cycles and the minimum, maximum and mean cycles, bigint
//! calls and M records per recovery. It then prints, for each `log_T` from 16, the
//! largest batch that fits.

#[cfg(feature = "test-utils")]
#[path = "../benches/support/peak_rss.rs"]
mod process;
#[cfg(feature = "test-utils")]
#[path = "ecrecover_measure/proof.rs"]
mod proof;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
use common::jolt_device::MemoryConfig;
use ecrecover_guest::{
    batch, recover, Backend, Event, Modulus, Phase, Sign, Signature, Software,
    RECOVERY_INPUT_BYTES, U256,
};
use object::{File, Object, ObjectSymbol};
use std::{error::Error, fmt::Write, path::Path, result::Result as StdResult};

#[cfg(feature = "test-utils")]
use proof::Arm;

type Result<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

const CLASSES: [&str; 3] = ["mul", "div", "fma"];

const PHASES: [Phase; 8] = [
    Phase::Lift,
    Phase::Sqrt,
    Phase::ScalarInverse,
    Phase::Split,
    Phase::Tables,
    Phase::Ladder,
    Phase::FieldInverse,
    Phase::Normalize,
];

/// Per phase, the counts of the columns named by `COLUMNS`.
#[derive(Default)]
struct Counts {
    phase: usize,
    counts: [[u64; 9]; 8],
}

/// Products and quotients modulo P and N, fused steps modulo P and N, then
/// software additions, subtractions and scalings.
const COLUMNS: &str = "mul_p mul_n div_p div_n fma_p fma_n add sub scale";

impl Counts {
    fn record(&mut self, column: usize, modulus: Modulus) {
        self.counts[self.phase][column + usize::from(modulus == Modulus::Order)] += 1;
    }

    fn observe(&mut self, event: Event) {
        let column = match event {
            Event::Phase(phase) => {
                self.phase = PHASES.iter().position(|&p| p == phase).unwrap_or(0);
                return;
            }
            Event::Add(_) => 6,
            Event::Sub(_) => 7,
            Event::Scale(_) => 8,
        };
        self.counts[self.phase][column] += 1;
    }

    #[expect(clippy::print_stdout, reason = "measurement output")]
    fn print(&self, title: &str) {
        println!("{title}\nphase {COLUMNS}");
        let mut total = [0; 9];
        for (phase, row) in PHASES.iter().zip(self.counts) {
            println!("{phase:?} {}", row.map(|c| c.to_string()).join(" "));
            for (sum, count) in total.iter_mut().zip(row) {
                *sum += count;
            }
        }
        println!("total {}", total.map(|c| c.to_string()).join(" "));
    }
}

/// Counts modular calls and computes them with the software implementations.
#[derive(Default)]
struct Classes(Counts);

impl Backend for Classes {
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        self.0.record(0, modulus);
        Software.mul(modulus, a, b)
    }

    fn div(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        self.0.record(2, modulus);
        Software.div(modulus, a, b)
    }

    fn fma(&mut self, modulus: Modulus, signs: [Sign; 2], operands: [&U256; 5]) -> U256 {
        self.0.record(4, modulus);
        Software.fma(modulus, signs, operands)
    }

    fn observe(&mut self, event: Event) {
        self.0.observe(event);
    }
}

/// Counts the software products under the provided `div` and `fma`.
#[derive(Default)]
struct Products(Counts);

impl Backend for Products {
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        self.0.record(0, modulus);
        Software.mul(modulus, a, b)
    }

    fn observe(&mut self, event: Event) {
        self.0.observe(event);
    }
}

fn signature() -> Signature {
    Signature {
        z: U256([
            0x4c86_0fc0_b0c6_4ef3,
            0x4049_a3ba_34c2_289b,
            0x1af7_a3e8_5a32_12fa,
            0x456e_9aea_5e19_7a1f,
        ]),
        r: U256([
            0x2664_ac80_3882_5608,
            0x8eb6_30ea_16aa_137d,
            0xc256_03c2_31bc_2f56,
            0x9242_685b_f161_793c,
        ]),
        s: U256([
            0x0c36_8ae9_5085_2ada,
            0x1e56_992d_0774_dc34,
            0x0bd4_4829_8cc2_e207,
            0x4f8a_e3bd_7535_248d,
        ]),
        v: 1,
    }
}

/// The input of a batch that recovers only `signature`.
fn input(signature: &Signature) -> Vec<u8> {
    batch::input(std::slice::from_ref(signature))
}

fn write_batch(count: usize, dir: &Path) -> Result<()> {
    let recoveries = batch::recoveries(count).ok_or("the count exceeds the guest's capacity")?;
    let signatures: Vec<_> = recoveries
        .iter()
        .map(|recovery| recovery.signature)
        .collect();
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("input.bin"), batch::input(&signatures))?;
    std::fs::write(
        dir.join("expected.bin"),
        batch::digest(recoveries.iter().map(|recovery| recovery.key)),
    )?;
    Ok(())
}

fn memory_config() -> MemoryConfig {
    MemoryConfig {
        max_input_size: RECOVERY_INPUT_BYTES,
        max_output_size: 96,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 0,
        program_size: None,
    }
}

fn key_bytes(key: &[U256; 2]) -> [u8; 64] {
    let mut bytes = [0; 64];
    for (half, coordinate) in bytes.as_chunks_mut::<32>().0.iter_mut().zip(key) {
        half.copy_from_slice(&coordinate.to_be_bytes());
    }
    bytes
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
    })
}

fn count() -> Result<()> {
    let signature = signature();
    let mut classes = Classes::default();
    let key = recover(&mut classes, &signature).ok_or("no key")?;
    let mut products = Products::default();
    if recover(&mut products, &signature) != Some(key) {
        return Err("the two runs disagree".into());
    }
    classes
        .0
        .print("modular class calls and surrounding software operations");
    products.0.print("RV64IM software products and operations");
    Ok(())
}

/// The address ranges of the RV64IM class implementations in `elf`: the
/// `Software` monomorphizations of `mul`, `div` and `fma`.
fn class_symbols(elf: &[u8]) -> Result<Vec<(&'static str, u64, u64)>> {
    let file = File::parse(elf)?;
    let mut symbols = Vec::new();
    for symbol in file.symbols() {
        let name = symbol.name()?;
        if !name.contains("8Software") || !name.contains("7Backend") {
            continue;
        }
        for class in CLASSES {
            let suffix = format!("7Backend3{class}");
            if name.ends_with(&suffix) || name.contains(&format!("{suffix}Cs")) {
                if let Some(end) = symbol.address().checked_add(symbol.size()) {
                    if symbol.address() != 0 && end > symbol.address() {
                        symbols.push((class, symbol.address(), end));
                    }
                }
            }
        }
    }
    for class in CLASSES {
        if !symbols.iter().any(|&(found, _, _)| found == class) {
            return Err(format!("missing modular-operation symbol for {class}").into());
        }
    }
    Ok(symbols)
}

#[expect(clippy::print_stdout, reason = "measurement output")]
fn trace(elf: &[u8]) -> Result<()> {
    let signature = signature();
    let symbols = class_symbols(elf)?;
    let mut classes = Classes::default();
    let expected = recover(&mut classes, &signature).ok_or("no host key")?;
    let expected_calls = classes.0.counts.iter().fold([0_u64; 3], |mut totals, row| {
        for (index, total) in totals.iter_mut().enumerate() {
            *total += row[2 * index] + row[2 * index + 1];
        }
        totals
    });
    let configuration = Configuration::RV64I.with(Addon::M);
    let program =
        preprocess_with_configuration(elf, memory_config(), DecodeMode::Strict, configuration)?;
    let traced = trace_adapt(
        elf,
        &input(&signature),
        &program.memory_config,
        DecodeMode::Strict,
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )?;
    if traced.device.panic {
        return Err("guest panicked".into());
    }
    let digest = batch::digest([key_bytes(&expected)]);
    if traced.device.outputs != digest {
        return Err("guest output differs from host recovery".into());
    }
    let rows = program.bytecode.rows();
    let mut calls = [0_u64; 3];
    let mut cycles = [0_u64; 3];
    let mut ra = 0;
    let mut open: Option<(usize, u64, u64, u64)> = None;
    for fact in &traced.trace.facts {
        let row = &rows[fact.bytecode_index as usize];
        if open.is_none() {
            if let Some(&(class, start, end)) =
                symbols.iter().find(|&&(_, start, _)| start == row.pc)
            {
                let index = CLASSES.iter().position(|&c| c == class).unwrap_or(0);
                calls[index] += 1;
                open = Some((index, start, end, ra));
            }
        }
        if let Some((index, start, end, target)) = open {
            cycles[index] += 1;
            if (start..end).contains(&row.pc) && fact.next_pc == target {
                open = None;
            }
        }
        if row.rd == 1 {
            ra = fact.rd_post_value;
        }
    }
    if calls != expected_calls || open.is_some() {
        return Err(format!(
            "modular-operation attribution does not match host census: observed {calls:?}, expected {expected_calls:?}"
        ).into());
    }
    let inside: u64 = cycles.iter().sum();
    let output = to_hex(&digest);
    println!(
        "cycles={} outside_classes={} mul_calls={} mul_cycles={} div_calls={} div_cycles={} fma_calls={} fma_cycles={} output={}",
        traced.dimensions.trace_length,
        traced.dimensions.trace_length as u64 - inside,
        calls[0], cycles[0], calls[1], cycles[1], calls[2], cycles[2], output
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .as_slice()
    {
        ["count"] => count(),
        ["trace", elf] => trace(&std::fs::read(elf)?),
        ["batch", count, dir] => write_batch(count.parse()?, Path::new(dir)),
        #[cfg(feature = "test-utils")]
        ["trace-precompile", elf] => proof::trace_precompile(&std::fs::read(elf)?),
        #[cfg(feature = "test-utils")]
        ["trace-verify", elf] => proof::trace_verify(Arm::Precompile, &std::fs::read(elf)?),
        #[cfg(feature = "test-utils")]
        ["trace-verify", arm, elf] => proof::trace_verify(arm.parse()?, &std::fs::read(elf)?),
        #[cfg(feature = "test-utils")]
        ["prove", arm, elf] => proof::sample(arm.parse()?, &std::fs::read(elf)?),
        #[cfg(feature = "test-utils")]
        ["prove-chunks", arm, elf, log_t] => {
            proof::sample_chunks(arm.parse()?, &std::fs::read(elf)?, log_t.parse()?)
        }
        #[cfg(feature = "test-utils")]
        ["scale", arm, elf, max_log_t] => {
            proof::scale(arm.parse()?, &std::fs::read(elf)?, max_log_t.parse()?)
        }
        _ => Err("usage: ecrecover_measure count | trace ELF | batch COUNT DIR | trace-precompile ELF | trace-verify [software|precompile] ELF | prove <software|precompile> ELF | prove-chunks <software|precompile> ELF LOG_T | scale <software|precompile> ELF MAX_LOG_T".into()),
    }
}
