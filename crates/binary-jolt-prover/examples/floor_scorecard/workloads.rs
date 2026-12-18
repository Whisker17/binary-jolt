use crate::{
    driver::Cli,
    standard_programs::STANDARD_GUESTS,
    synthetic::{
        synthetic_binary_search, synthetic_erc20_transfer, synthetic_fibonacci, synthetic_hot_cell,
        synthetic_lz4_decode, synthetic_pointer_chase, synthetic_radix_sort, synthetic_stream_copy,
        synthetic_trace_threshold_mul, synthetic_varint_decode,
    },
    DynResult,
};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_recursion::{ethblock_memory::expected_output_bytes, ETHEREUM_BLOCK_MEMORY};
use binary_jolt_verifier::{
    admission::descriptor::rows::{RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK},
    program::ProgramMode,
};
use common::jolt_device::MemoryConfig;
use ecrecover_guest::{batch, CAPACITY, RECOVERY_INPUT_BYTES};
use serde_json::Value;
use std::{fs, path::Path};

const INPUT_LOOP_ELF: &[u8] = include_bytes!("../../tests/fixtures/real/input-loop.elf");
const BYTE_CHECKSUM_ELF: &[u8] = include_bytes!("../../tests/fixtures/real/byte-checksum.elf");
const RECURSION_ELF: &[u8] = include_bytes!("../../tests/fixtures/real/recursion.elf");
const BINARY_MULTIPLY_ELF: &[u8] = include_bytes!("../../tests/fixtures/real/binary-multiply.elf");
const BINARY_MULTIPLY_M_ELF: &[u8] =
    include_bytes!("../../tests/fixtures/real/binary-multiply-m.elf");
const ECRECOVER_XBIGINT_ELF: &[u8] =
    include_bytes!("../../tests/fixtures/real/ecrecover-xbigint.elf");

pub(crate) struct WorkloadSpec {
    pub(crate) name: String,
    pub(crate) elf: Vec<u8>,
    pub(crate) input: Vec<u8>,
    pub(crate) advice: Option<Vec<u8>>,
    pub(crate) expected: Option<Vec<u8>>,
    pub(crate) memory: MemoryConfig,
    pub(crate) configuration: Configuration,
    pub(crate) decode: DecodeMode,
    pub(crate) mode: ProgramMode,
    pub(crate) mapping: &'static str,
}

// (name, suite, mapping, default_quick_iters, default_full_iters, configuration)
pub(crate) const BUILTINS: [(&str, &str, &str, u32, u32, &str); 24] = [
    (
        "fibonacci",
        "magnetar,nullstar,quick",
        "direct",
        200,
        380_000,
        "rv64i",
    ),
    (
        "hot-cell-increment",
        "magnetar,quick",
        "direct",
        2_000,
        750_000,
        "rv64i",
    ),
    (
        "stream-copy",
        "magnetar,quick",
        "direct",
        1_500,
        360_000,
        "rv64i",
    ),
    (
        "pointer-chase",
        "magnetar",
        "direct",
        2_000,
        650_000,
        "rv64i",
    ),
    ("binary-search", "magnetar", "direct", 200, 26_000, "rv64i"),
    (
        "radix-sort-u64",
        "magnetar",
        "direct",
        256,
        240_000,
        "rv64i",
    ),
    ("lz4-decode", "magnetar", "direct", 1_500, 340_000, "rv64i"),
    ("varint-decode", "magnetar", "direct", 800, 250_000, "rv64i"),
    (
        "erc20-transfer",
        "magnetar",
        "direct",
        600,
        200_000,
        "rv64i",
    ),
    (
        "software-sha2-chain",
        "magnetar,nullstar,quick",
        "direct",
        4,
        1_200,
        "rv64i",
    ),
    (
        "software-sha3-chain",
        "magnetar,nullstar,quick",
        "direct",
        2,
        600,
        "rv64i",
    ),
    ("sha2-chain", "nullstar", "direct", 4, 1_000, "rv64i"),
    ("sha3-chain", "nullstar", "direct", 2, 500, "rv64i"),
    (
        "btreemap",
        "magnetar,nullstar",
        "direct",
        16,
        1_800,
        "rv64i",
    ),
    ("collatz", "nullstar", "direct", 64, 4_096, "rv64i"),
    ("alloc", "nullstar", "direct", 32, 2_048, "rv64i"),
    ("memory-ops", "nullstar", "direct", 1, 1, "rv64i"),
    ("input-loop", "nullstar", "direct", 200, 100_000, "rv64i"),
    ("byte-checksum", "nullstar", "direct", 1, 1, "rv64i"),
    ("recursion", "nullstar", "direct", 6, 12, "rv64i"),
    (
        "trace-threshold-mul",
        "nullstar,quick",
        "direct",
        1_024,
        12_288,
        "rv64im",
    ),
    (
        "binary-multiply",
        "nullstar",
        "direct",
        1,
        1,
        "rv64i-zbc-xgf128",
    ),
    (
        "binary-multiply-m",
        "nullstar",
        "direct",
        1,
        1,
        "rv64im-zbc-xgf128",
    ),
    (
        "ecrecover-xbigint",
        "scaling",
        "direct",
        1,
        346,
        "rv64im-xbigint",
    ),
];

pub(crate) fn parse_configuration(name: &str) -> DynResult<Configuration> {
    match name {
        "rv64i" => Ok(Configuration::RV64I),
        "rv64im" => Ok(Configuration::RV64I.with(Addon::M)),
        "rv64im-xbigint" => Ok(Configuration::RV64I.with(Addon::M).with(Addon::Xbigint)),
        "rv64i-zbc-xgf128" => Ok(Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128)),
        "rv64im-zbc-xgf128" => Ok(Configuration::RV64I
            .with(Addon::M)
            .with(Addon::Zbc)
            .with(Addon::Xgf128)),
        "rv64im-zicclsm" => Ok(Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm)),
        "rv64im-zicclsm-xkeccak" | "pq" => Ok(RV64IM_ZICCLSM_XKECCAK),
        "rv64im-zicclsm-xkeccak-xbigint" => Ok(RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint)),
        "rv64im-all-xbigint" => Ok(RV64IM_ALL_XBIGINT),
        other => Err(format!("unknown configuration {other}").into()),
    }
}

pub(crate) fn build_spec(cli: &Cli) -> DynResult<WorkloadSpec> {
    if let Some(elf_path) = &cli.elf {
        let elf = fs::read(elf_path)?;
        let input = match &cli.input {
            Some(path) => fs::read(path)?,
            None => Vec::new(),
        };
        let advice = match &cli.advice {
            Some(path) if cli.eth_memory => Some(postcard::to_stdvec(&fs::read(path)?)?),
            Some(path) => Some(fs::read(path)?),
            None => None,
        };
        let expected = match &cli.expected {
            Some(path) if cli.eth_memory => {
                Some(expected_output_bytes(&fs::read(path)?, size_of::<u64>())?)
            }
            Some(path) => Some(fs::read(path)?),
            None => None,
        };
        let memory = if cli.eth_memory {
            ETHEREUM_BLOCK_MEMORY
        } else if let Some(json_path) = &cli.mem_json {
            parse_mem_json(json_path)?
        } else if cli.pq_io {
            MemoryConfig {
                max_input_size: 512 << 10,
                max_output_size: 32,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 4 << 20,
                stack_size: 65_536,
                heap_size: 0,
                program_size: None,
            }
        } else {
            MemoryConfig {
                max_input_size: u64::try_from(input.len().max(4096))?,
                max_output_size: 4096,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 65_536,
                heap_size: 65_536,
                program_size: None,
            }
        };
        let configuration = match &cli.config {
            Some(name) => parse_configuration(name)?,
            None if cli.eth_memory => RV64IM_ALL_XBIGINT,
            None if cli.pq_io => parse_configuration("pq")?,
            None => Configuration::RV64I,
        };
        let name = cli.workload.clone().unwrap_or_else(|| {
            elf_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("external")
                .to_owned()
        });
        return Ok(WorkloadSpec {
            name,
            elf,
            input,
            advice,
            expected,
            memory,
            configuration,
            decode: cli.decode.unwrap_or(if cli.eth_memory {
                DecodeMode::DataHoles
            } else {
                DecodeMode::Strict
            }),
            mode: cli.mode,
            mapping: "direct",
        });
    }

    let name = cli
        .workload
        .as_deref()
        .ok_or("pass --workload <name> or --elf <path>")?;
    let meta = BUILTINS.iter().find(|m| m.0 == name);
    let iters = cli.iterations.unwrap_or_else(|| meta.map_or(200, |m| m.3));
    let default_cfg = meta.map_or("rv64i", |m| m.5);
    let configuration = match &cli.config {
        Some(c) => parse_configuration(c)?,
        None => parse_configuration(default_cfg)?,
    };

    if name == "fibonacci" {
        return synthetic_fibonacci(iters, configuration, cli.mode);
    }

    if let Some(guest) = STANDARD_GUESTS.iter().find(|g| g.name == name) {
        return Ok(WorkloadSpec {
            name: name.to_owned(),
            elf: guest.elf.to_vec(),
            input: guest.input(iters)?,
            advice: None,
            expected: guest.expected_output(iters)?,
            memory: guest.config(),
            configuration,
            decode: cli.decode.unwrap_or(DecodeMode::DataHoles),
            mode: cli.mode,
            mapping: "direct",
        });
    }

    match name {
        "hot-cell-increment" => synthetic_hot_cell(iters, configuration, cli.mode),
        "stream-copy" => synthetic_stream_copy(iters, configuration, cli.mode),
        "pointer-chase" => synthetic_pointer_chase(iters, configuration, cli.mode),
        "binary-search" => synthetic_binary_search(iters, configuration, cli.mode),
        "radix-sort-u64" => synthetic_radix_sort(iters, configuration, cli.mode),
        "lz4-decode" => synthetic_lz4_decode(iters, configuration, cli.mode),
        "varint-decode" => synthetic_varint_decode(iters, configuration, cli.mode),
        "erc20-transfer" => synthetic_erc20_transfer(iters, configuration, cli.mode),
        "trace-threshold-mul" => synthetic_trace_threshold_mul(iters, configuration, cli.mode),
        "input-loop" => Ok(real_u64_guest(
            name,
            INPUT_LOOP_ELF,
            u64::from(iters),
            None,
            configuration,
            cli.mode,
        )),
        "byte-checksum" => Ok(real_u64_guest(
            name,
            BYTE_CHECKSUM_ELF,
            0,
            Some(2016),
            configuration,
            cli.mode,
        )),
        "recursion" => Ok(real_u64_guest(
            name,
            RECURSION_ELF,
            u64::from(iters),
            None,
            configuration,
            cli.mode,
        )),
        "binary-multiply" => Ok(real_u64_guest(
            name,
            BINARY_MULTIPLY_ELF,
            0,
            None,
            configuration,
            cli.mode,
        )),
        "binary-multiply-m" => Ok(real_u64_guest(
            name,
            BINARY_MULTIPLY_M_ELF,
            0,
            None,
            configuration,
            cli.mode,
        )),
        "ecrecover-xbigint" => {
            let recoveries = batch::recoveries(iters as usize)
                .ok_or(format!("{name} recovers at most {CAPACITY} signatures"))?;
            let signatures: Vec<_> = recoveries.iter().map(|r| r.signature).collect();
            Ok(WorkloadSpec {
                name: name.to_owned(),
                elf: ECRECOVER_XBIGINT_ELF.to_vec(),
                input: batch::input(&signatures),
                advice: None,
                expected: Some(batch::digest(recoveries.iter().map(|r| r.key)).to_vec()),
                memory: MemoryConfig {
                    max_input_size: RECOVERY_INPUT_BYTES,
                    max_output_size: 96,
                    max_trusted_advice_size: 0,
                    max_untrusted_advice_size: 0,
                    stack_size: 65_536,
                    heap_size: 4096,
                    program_size: None,
                },
                configuration,
                decode: cli.decode.unwrap_or(DecodeMode::Strict),
                mode: cli.mode,
                mapping: "direct",
            })
        }
        other => Err(format!("unknown workload {other}; use --list").into()),
    }
}

fn parse_mem_json(path: &Path) -> DynResult<MemoryConfig> {
    let raw: Value = serde_json::from_str(&fs::read_to_string(path)?)?;
    let conf = raw.get("mem_conf").unwrap_or(&raw);
    let u64_field =
        |key: &str, default: u64| conf.get(key).and_then(Value::as_u64).unwrap_or(default);
    Ok(MemoryConfig {
        max_input_size: u64_field("max_input_size", 4096),
        max_output_size: u64_field("max_output_size", 4096),
        max_trusted_advice_size: u64_field("max_trusted_advice_size", 0),
        max_untrusted_advice_size: u64_field("max_untrusted_advice_size", 0),
        stack_size: u64_field("stack_size", 65_536),
        heap_size: u64_field("heap_size", 32_768),
        program_size: None,
    })
}

fn real_u64_guest(
    name: &str,
    elf: &[u8],
    input: u64,
    expected: Option<u64>,
    configuration: Configuration,
    mode: ProgramMode,
) -> WorkloadSpec {
    WorkloadSpec {
        name: name.to_owned(),
        elf: elf.to_vec(),
        input: input.to_le_bytes().to_vec(),
        advice: None,
        expected: expected.map(|v| v.to_le_bytes().to_vec()),
        memory: MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 4096,
            heap_size: 4096,
            program_size: None,
        },
        configuration,
        decode: DecodeMode::Strict,
        mode,
        mapping: "direct",
    }
}
