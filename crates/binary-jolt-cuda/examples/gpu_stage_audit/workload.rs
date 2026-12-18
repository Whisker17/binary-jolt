use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_cuda::CapabilityMiss;
use binary_jolt_isa::{BigintFlavour, KeccakCall};
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::whir::WhirBits;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::fixture::{prepare_elf, Fixture};
use super::workloads::Workload;
use super::Failure;

pub(super) const BITZ_AUDIT_ITERS: i32 = 1 << 12;
pub(super) const BITZ_AUDIT_T26_ITERS: i32 = 5 << 12;

const SINGLE_M_RECORD: &str = "single_m_record";
pub(super) const BITZ_AUX_WORKLOAD: &str = "bitz_aux";

/// A workload at `log_t` under `configuration`.
#[derive(Clone, Copy)]
pub(super) struct Case {
    pub(super) workload: &'static str,
    pub(super) config: &'static str,
    pub(super) configuration: Configuration,
    pub(super) log_t: u8,
    pub(super) device_records: bool,
    pub(super) real: Option<Workload>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Target {
    CpuOnly,
    Refused(CapabilityMiss),
    Cuda,
}

impl Case {
    pub(super) fn target(
        &self,
        cpu_only: bool,
        capability: Result<(), CapabilityMiss>,
    ) -> Result<Target, Failure> {
        let configuration = self.configuration;
        let expected = match configuration.mask() {
            63 => Err(CapabilityMiss::Configuration { configuration }),
            19 => Err(CapabilityMiss::ZicclsmControl { configuration }),
            _ => Ok(()),
        };
        if capability != expected {
            return Err(format!(
                "{}: expected {expected:?}, got {capability:?}",
                self.label()
            )
            .into());
        }
        Ok(match capability {
            Err(miss) => Target::Refused(miss),
            Ok(()) if cpu_only => Target::CpuOnly,
            Ok(()) => Target::Cuda,
        })
    }

    pub(super) fn iterations(log_t: u8) -> i32 {
        match log_t {
            0..=18 => 4,
            19..=20 => 16,
            _ => 64,
        }
    }

    pub(super) fn label(&self) -> String {
        format!("{}/{}/T{}", self.workload, self.config, self.log_t)
    }

    pub(super) fn single_record(&self) -> bool {
        self.workload == SINGLE_M_RECORD
    }
}

pub(super) fn cases(max_log_t: u8) -> Vec<Case> {
    let m = Configuration::RV64I.with(Addon::M);
    let eth = Configuration::ALL_ON.with(Addon::Xbigint);
    let sets = [
        (
            "counting_loop",
            "rv64i",
            Configuration::RV64I,
            &[18, 20, 22, 24, 25, 26][..],
            false,
        ),
        ("mixed_rv64im", "rv64im", m, &[18, 20, 26], true),
        (SINGLE_M_RECORD, "rv64im", m, &[18], true),
        ("mixed_eth", "mask63", eth, &[18, 20, 22], false),
        (BITZ_AUX_WORKLOAD, "rv64im", m, &[16], true),
    ];
    let mut cases: Vec<Case> = sets
        .iter()
        .flat_map(
            |&(workload, config, configuration, log_ts, device_records)| {
                log_ts.iter().map(move |&log_t| Case {
                    workload,
                    config,
                    configuration,
                    log_t,
                    device_records,
                    real: None,
                })
            },
        )
        .filter(|case| case.log_t <= max_log_t)
        .collect();
    cases.sort_by_key(|case| case.log_t);
    cases
}

pub(super) fn workload_cases(max_log_t: u8) -> impl Iterator<Item = Case> {
    [18, 20, 26]
        .into_iter()
        .filter(move |&log_t| log_t <= max_log_t)
        .flat_map(|log_t| {
            Workload::ALL.map(|workload| Case {
                workload: workload.name(),
                config: "rv64im",
                configuration: Configuration::RV64I.with(Addon::M),
                log_t,
                device_records: matches!(workload, Workload::DenseM | Workload::Ethereum),
                real: Some(workload),
            })
        })
}

pub(super) fn mixed_elf(case: &Case, iters: i32) -> Result<(Vec<u8>, usize), Failure> {
    let requires_auxiliary = case.workload == BITZ_AUX_WORKLOAD;
    let loop_count = match (requires_auxiliary, iters) {
        (true, _) => asm::lui(3, 2),
        (false, _) if iters.trailing_zeros() >= 12 => asm::lui(3, iters >> 12),
        (false, _) => asm::addi(3, 0, iters),
    };
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(1, 0, 0),
        loop_count,
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        asm::addi(2, 0, 3),
        asm::addi(4, 0, 5),
        asm::addi(5, 0, 2),
        asm::addi(6, 0, 7),
        asm::addi(7, 0, 4),
        asm::sd(10, 2, 0),
        asm::sd(11, 6, 0),
    ];
    let loop_start = words.len();
    words.push((1 << 25) | (4 << 20) | (2 << 15) | (8 << 7) | 0x33); // mul x8, x2, x4
    if case.single_record() {
        words.push(asm::jolt_success());
        let patches = (words.len() * 32).next_power_of_two();
        return Ok((build_elf64(&words, &[], StrtabOrder::GnuLd), patches));
    }
    words.push((1 << 25) | (4 << 20) | (2 << 15) | (1 << 12) | (9 << 7) | 0x33); // mulh x9, x2, x4
    if case.configuration == Configuration::RV64I.with(Addon::M) {
        words.extend([
            0x0241_46b3, // div x13, x2, x4
            0x0241_6733, // rem x14, x2, x4
        ]);
    }
    if case.configuration.mask() == 63 {
        words.push((1 << 25) | (5 << 20) | (4 << 15) | (1 << 12) | (6 << 7) | 0x33 | (1 << 27)); // clmul x6, x4, x5
        words.push(0xc062_010b); // Xgf128
        words.push(KeccakCall::KeccakF.word());
        if let Some(bigint) = BigintFlavour::from_slot(0, false) {
            words.push(bigint.word());
        }
        words.push(asm::sd(12, 2, 65));
        words.push(asm::ld(6, 12, 65));
    }
    words.push(asm::addi(1, 1, 1));
    let back = -((words.len() - loop_start) as i32 * 4);
    words.push(asm::blt(1, 3, back));
    words.push(asm::jolt_success());
    let patches = if requires_auxiliary {
        1 << case.log_t
    } else {
        ((words.len() * iters as usize) * 32).next_power_of_two()
    };
    Ok((build_elf64(&words, &[], StrtabOrder::GnuLd), patches))
}

pub(super) fn prepare_case(case: &Case, iters: i32) -> Result<(Fixture, usize), Failure> {
    if case.configuration == Configuration::RV64I {
        let program = Program::CountingLoop;
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            program,
            case.log_t,
            program.words(),
            3,
            ProgramMode::Committed,
            case.configuration,
        );
        let patches = 1_usize << u32::from(case.log_t).saturating_sub(12).max(6);
        return Ok((
            Fixture {
                statement,
                preprocessing,
                witness,
            },
            patches,
        ));
    }
    let (elf, case_patches) = mixed_elf(case, iters)?;
    let (fixture, unpadded) = prepare_elf(&elf, case.configuration, case.log_t)?;
    if case.configuration == Configuration::RV64I.with(Addon::M)
        && !fixture
            .witness
            .integer_records()
            .is_some_and(|records| records.counts().into_iter().any(|count| count != 0))
    {
        return Err("mixed RV64IM workload has no live M records".into());
    }
    let unpadded_patches = if case.configuration == Configuration::RV64I.with(Addon::M) {
        1_usize << unpadded
    } else {
        case_patches
    };
    let patches = unpadded_patches.max(1_usize << u32::from(case.log_t).saturating_sub(12).max(6));
    Ok((fixture, patches))
}
