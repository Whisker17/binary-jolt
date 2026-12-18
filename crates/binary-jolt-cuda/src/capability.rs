//! Capability checks before the session starts device work.

use binary_jolt_arith::bytecode::MemoryCall;
use binary_jolt_arith::{keccak::KeccakPartition, Addon, Bytecode, Configuration};
use binary_jolt_kernels::router::inner_recipe::InnerFoldRecipe;

use crate::error::CapabilityMiss;
use binary_jolt_verifier::admission::{descriptor::rows, DescriptorPolicy};
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};

const RV64IM: Configuration = Configuration::RV64I.with(Addon::M);
/// Production mask-63 configuration (`Configuration::ALL_ON.with(Addon::Xbigint)`).
pub const RELEASE_CONFIGURATION: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);
/// Strict release ladder masks `17 -> 19 -> 51 -> 63`.
pub const STRICT_RELEASE_LADDER: [u16; 4] = [17, 19, 51, 63];

const MAX_STRICT_LOG_T: usize = 26;
const MIN_STRICT_LOG_BYTECODE: usize = 1;
const MAX_STRICT_LOG_BYTECODE: usize = 22;
const MIN_STRICT_LOG_RAM: usize = 5;
const MAX_STRICT_LOG_RAM: usize = 26;

fn is_strict_release_mask(mask: u16) -> bool {
    matches!(mask, 0 | 1 | 4 | 5 | 17 | 19 | 51 | 63)
}

/// Configuration capability for a complete strict release plan (masks `0, 1, 4, 5`
/// and the strict ladder `17 -> 19 -> 51 -> 63` including `RELEASE_CONFIGURATION`).
pub fn strict_release_configuration_capability(
    configuration: Configuration,
) -> Result<(), CapabilityMiss> {
    if !is_strict_release_mask(configuration.mask())
        || !InnerFoldRecipe::supports_configuration(configuration)
    {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    Ok(())
}

/// Statement capability for a complete strict release plan. Validates the strict
/// ladder configuration, device dimension ceilings (including rejecting RAM 27–28),
/// optional `DescriptorPolicy::release()` + committed `scoped_eth_block_for` row,
/// and shared-tick / bigint / port consistency.
pub fn strict_release_proof_capability<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    chains: Chains<'_>,
    require_release_policy: bool,
) -> Result<(), CapabilityMiss> {
    let layout = checked.layout();
    let configuration = layout.configuration();
    strict_release_configuration_capability(configuration)?;
    if checked.log_T() > MAX_STRICT_LOG_T
        || !(MIN_STRICT_LOG_BYTECODE..=MAX_STRICT_LOG_BYTECODE).contains(&layout.log_K_bytecode())
        || !(MIN_STRICT_LOG_RAM..=MAX_STRICT_LOG_RAM).contains(&layout.log_K_ram())
        || !layout.lowest_address().is_multiple_of(8)
    {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    let preprocessing = checked.preprocessing();
    if require_release_policy {
        if *preprocessing.admission().policy() != DescriptorPolicy::release()
            || preprocessing.key().is_none()
        {
            return Err(CapabilityMiss::Configuration { configuration });
        }
        if configuration == RELEASE_CONFIGURATION {
            let expected =
                rows::scoped_eth_block_for(RELEASE_CONFIGURATION, preprocessing.hash_suite())
                    .map_err(|_| CapabilityMiss::Configuration { configuration })?;
            let registered = preprocessing
                .registration()
                .map_err(|_| CapabilityMiss::Configuration { configuration })?;
            if registered != Some(&expected) {
                return Err(CapabilityMiss::Configuration { configuration });
            }
        }
    }
    let families = checked.families();
    if chains.has_shared_ticks()
        && !(configuration.xkeccak() && (configuration.m() || configuration.xbigint()))
    {
        return Err(CapabilityMiss::SharedChainTicks { configuration });
    }
    if families.has_bigint_records()
        && (!configuration.xbigint() || checked.bigint_plan().is_none())
    {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    if checked.ports_present() && !(configuration.port_calls() || configuration.zicclsm()) {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    Ok(())
}

/// Compute capabilities with qualified Blackwell support: B200 (`sm_100`),
/// RTX 5090 / PRO 6000 (`sm_120`), and GB10 (`sm_121`).
pub const fn is_qualified_blackwell(major: u32, minor: u32) -> bool {
    matches!((major, minor), (10, 0) | (12, 0 | 1))
}

/// Compute capabilities with a compiled kernel image or forward-compatible PTX
/// emitted by `build.rs`: Ada (`8.9`) and Blackwell (`10.x`, `12.x`).
pub(crate) const fn supports_compiled_target(major: u32, minor: u32) -> bool {
    matches!((major, minor), (8, 9) | (10 | 12, _))
}
pub(crate) fn chain_capability(
    configuration: Configuration,
    chains: Chains<'_>,
) -> Result<(), CapabilityMiss> {
    if chains.has_shared_ticks() {
        Err(CapabilityMiss::SharedChainTicks { configuration })
    } else {
        Ok(())
    }
}

fn extension_capability(configuration: Configuration) -> Result<(), CapabilityMiss> {
    xgf128_capability(configuration)?;
    zicclsm_capability(configuration)?;
    if configuration.xbigint() {
        Err(CapabilityMiss::Configuration { configuration })
    } else {
        Ok(())
    }
}

/// Checks the static proof configuration before a caller opens a device.
pub fn device_configuration_capability(configuration: Configuration) -> Result<(), CapabilityMiss> {
    extension_capability(configuration)?;
    router_configuration_capability(configuration)
}

/// Applies the session's configuration and port checks before opening a device.
pub fn device_program_capability(program: &Bytecode) -> Result<(), CapabilityMiss> {
    device_configuration_capability(program.configuration())?;
    program_port_capability(program)
}

pub(crate) fn session_configuration_capability(
    configuration: Configuration,
    hosted_ports: bool,
) -> Result<(), CapabilityMiss> {
    if !hosted_ports {
        return device_configuration_capability(configuration);
    }
    xgf128_capability(configuration)?;
    if configuration.xbigint() {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    router_configuration_capability(configuration)
}

pub(crate) fn session_program_capability(
    program: &Bytecode,
    hosted_ports: bool,
) -> Result<(), CapabilityMiss> {
    if !hosted_ports {
        return device_program_capability(program);
    }
    session_configuration_capability(program.configuration(), true)
}

fn program_calls(bytecode: &Bytecode) -> impl Iterator<Item = MemoryCall> + '_ {
    let rows = if bytecode.configuration().port_calls() {
        bytecode.decoded_rows()
    } else {
        &[]
    };
    rows.iter().filter_map(|row| row.call)
}

pub(crate) fn program_port_capability(bytecode: &Bytecode) -> Result<(), CapabilityMiss> {
    port_capability(bytecode.configuration(), program_calls(bytecode))
}

pub(crate) fn port_capability(
    configuration: Configuration,
    calls: impl IntoIterator<Item = MemoryCall>,
) -> Result<(), CapabilityMiss> {
    if configuration.xbigint() {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    keccak_partitions_capability(calls.into_iter().filter_map(|call| match call {
        MemoryCall::Keccak(call) => Some(KeccakPartition::of(call)),
        MemoryCall::Bigint(_) => None,
    }))
}

/// Refuses, in order, Xgf128, Zicclsm control, shared chain ticks, occupied
/// Keccak partitions, Xbigint configurations, and unsupported memory members.
/// Empty Keccak tables need no link. The session checks its own chunk policy.
/// A cold caller runs it before [`crate::CudaBackend::new`] selects a device.
/// Session ingress repeats it.
pub fn proof_capability<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    chains: Chains<'_>,
) -> Result<(), CapabilityMiss> {
    let configuration = checked.layout().configuration();
    let families = checked.families();
    xgf128_capability(configuration)?;
    zicclsm_capability(configuration)?;
    chain_capability(configuration, chains)?;
    keccak_link_capability(families)?;
    router_configuration_capability(configuration)?;
    memory_host_capability(
        configuration,
        !families.binary().is_empty(),
        configuration.xbigint() || families.bigint_placement().is_some(),
        checked.ports_present(),
    )?;
    Ok(())
}

/// Session ingress capability check. When the session's `Shape` explicitly declared
/// `hosted_bytecode_ports` covering this statement's occupied port families, admits
/// hosted port configurations (`Zicclsm` / occupied `Keccak` ports) while still enforcing
/// `Xgf128`, shared chain ticks, router configuration, and memory host checks.
pub(crate) fn session_ingress_capability<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    chains: Chains<'_>,
    hosted_ports_covered: bool,
) -> Result<(), CapabilityMiss> {
    if !hosted_ports_covered {
        return proof_capability(checked, chains);
    }
    let configuration = checked.layout().configuration();
    let families = checked.families();
    xgf128_capability(configuration)?;
    chain_capability(configuration, chains)?;
    router_configuration_capability(configuration)?;
    memory_host_capability(
        configuration,
        !families.binary().is_empty(),
        configuration.xbigint() || families.bigint_placement().is_some(),
        checked.ports_present(),
    )?;
    Ok(())
}

pub(crate) fn native_configuration(configuration: Configuration) -> Result<(), CapabilityMiss> {
    xgf128_capability(configuration)?;
    if configuration.xkeccak() {
        zicclsm_capability(configuration)?;
    }
    require_native(configuration)
}

pub(crate) fn continuation_capability(families: &FamilyDescriptor) -> Result<(), CapabilityMiss> {
    let configuration = families.layout().configuration();
    xgf128_capability(configuration)?;
    if configuration.xkeccak() {
        zicclsm_capability(configuration)?;
    }
    keccak_link_capability(families)?;
    require_native(configuration)
}

fn require_native(configuration: Configuration) -> Result<(), CapabilityMiss> {
    if ![
        Configuration::RV64I,
        RV64IM,
        Configuration::RV64I.with(Addon::Zicclsm),
        RV64IM.with(Addon::Zicclsm),
    ]
    .contains(&configuration)
    {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    Ok(())
}

pub(crate) fn keccak_link_capability(descriptor: &FamilyDescriptor) -> Result<(), CapabilityMiss> {
    keccak_partitions_capability(
        descriptor
            .keccak_ports()
            .iter()
            .map(|table| table.shape.partition()),
    )
}

pub(crate) fn keccak_partitions_capability(
    partitions: impl IntoIterator<Item = KeccakPartition>,
) -> Result<(), CapabilityMiss> {
    let mut short = false;
    let mut sponge = false;
    for partition in partitions {
        match partition {
            KeccakPartition::Short => short = true,
            KeccakPartition::Sponge => sponge = true,
        }
    }
    if short || sponge {
        return Err(CapabilityMiss::KeccakLink { short, sponge });
    }
    Ok(())
}

/// Checks replay and plans without host-prepared product rows. Even a
/// reserved binary family needs a product provider before device setup.
pub fn virtual_operand_capability(families: &FamilyDescriptor) -> Result<(), CapabilityMiss> {
    let configuration = families.layout().configuration();
    if !families.binary().is_empty() {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    Ok(())
}

/// The device proof path does not implement the Zicclsm straddle control.
pub(crate) fn zicclsm_capability(configuration: Configuration) -> Result<(), CapabilityMiss> {
    if configuration.zicclsm() {
        Err(CapabilityMiss::ZicclsmControl { configuration })
    } else {
        Ok(())
    }
}

pub(crate) fn xgf128_capability(configuration: Configuration) -> Result<(), CapabilityMiss> {
    if configuration.xgf128() {
        Err(CapabilityMiss::Configuration { configuration })
    } else {
        Ok(())
    }
}

fn router_configuration_capability(configuration: Configuration) -> Result<(), CapabilityMiss> {
    if !InnerFoldRecipe::supports_configuration(configuration) {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    Ok(())
}

pub(crate) fn memory_host_capability(
    configuration: Configuration,
    binary: bool,
    bigint: bool,
    ports: bool,
) -> Result<(), CapabilityMiss> {
    let ports_unsupported =
        ports && (configuration.xgf128() || !(configuration.zicclsm() || configuration.xkeccak()));
    if (binary && (!configuration.zbc() || configuration.xgf128())) || bigint || ports_unsupported {
        return Err(CapabilityMiss::Configuration { configuration });
    }
    Ok(())
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "a failed fixture fails the test")]
pub(crate) mod tests {
    use super::{chain_capability, keccak_partitions_capability, CapabilityMiss, RV64IM};
    use crate::{CudaError, CudaSession, DeviceWork, StageTelemetry};
    use binary_jolt_arith::{keccak::KeccakPartition, Addon, Configuration};
    use binary_jolt_prover::plane::BinaryJoltWitness;
    use binary_jolt_prover::prover::ProverPreprocessing;
    use binary_jolt_verifier::statement::Statement;
    use binary_jolt_verifier::whir::WhirBits;

    pub(crate) fn assert_ingress_refused(
        session: &CudaSession<'_>,
        preprocessing: &ProverPreprocessing<WhirBits>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
        expected: CapabilityMiss,
    ) {
        use binary_jolt_prover::backend::BinaryJoltBackend;
        use binary_jolt_prover::optimized::source::SourcePreparation;
        use binary_jolt_prover::prover::prove_admitted_in;
        use binary_jolt_verifier::whir::params::ParameterSet;
        use std::error::Error as StdError;
        use std::iter;

        let refused = prove_admitted_in(
            preprocessing,
            statement,
            witness,
            None,
            &BinaryJoltBackend::optimized(),
            session,
            &ParameterSet::default(),
            SourcePreparation::Cpu,
            |_| {},
        );
        let error = refused.err();
        let cause = error.as_ref().and_then(|err| {
            iter::successors(Some(err as &dyn StdError), |&e| e.source()).find_map(|e| {
                e.downcast_ref::<CapabilityMiss>()
                    .or_else(|| match e.downcast_ref::<CudaError>() {
                        Some(CudaError::Capability(miss)) => Some(miss),
                        _ => None,
                    })
            })
        });
        assert_eq!(cause, Some(&expected), "{error:?}");
        assert_eq!(session.device_work(), DeviceWork::default());
        assert_eq!(session.stage_telemetry(), StageTelemetry::default());
        assert_eq!(session.expansions(), 0);
        assert_eq!(session.resident_outer_runs(), 0);
    }

    // keep: (e) live Xbigint calls must fail before a strict session does device work.
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn xbigint_live_strict_refusal() {
        use crate::{CudaBackend, Shape};
        use binary_jolt_arith::{CycleFacts, TraceExponent};
        use binary_jolt_isa::{BigintFlavour, DecodeMode};
        use binary_jolt_prover::test_programs::asm;
        use binary_jolt_trace::{preprocess_with_configuration, trace_adapt};
        use binary_jolt_verifier::{
            admission::{descriptor::rows, Admission as Registration, DescriptorPolicy},
            program::{MachineConfig, ProgramMode},
            statement::CheckedInputs,
        };
        use common::jolt_device::MemoryConfig;
        use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
        let configuration = RV64IM.with(Addon::Xbigint);
        let mut words = vec![asm::auipc(10, 2), asm::addi(5, 0, -1)];
        for lane in 0..4 {
            words.push(asm::sd(10, 5, lane * 8));
        }
        words.push(0x0252_c333);
        for (i, flavour) in BigintFlavour::all().enumerate() {
            let offset = if i == 9 { 0 } else { 32 };
            words.push(asm::addi(
                11,
                10,
                if flavour.is_inverse() { offset } else { 0 },
            ));
            words.push(asm::addi(12, 10, offset));
            words.push(flavour.word());
        }
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 4096,
            heap_size: 0x4000,
            program_size: Some(4096),
        };
        let p =
            preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
        let row = rows::fixture(configuration, 1).unwrap();
        let admission =
            Registration::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let pre = ProverPreprocessing::<WhirBits>::new_descriptor(
            p.bytecode,
            p.image,
            MachineConfig {
                program: ProgramMode::Public,
                ..Default::default()
            },
            (),
            row.digest(),
            &admission,
            p.entry_pc,
        )
        .unwrap();
        let out = trace_adapt(
            &elf,
            &[],
            &p.memory_config,
            DecodeMode::Strict,
            pre.bytecode(),
            &pre.image(),
            p.entry_pc,
        )
        .unwrap();
        let mut trace = out.trace;
        let stall = CycleFacts::stall(pre.bytecode(), trace.final_pc()).unwrap();
        trace.facts.resize(trace.facts.len().max(256), stall);
        let statement = Statement {
            continuation: None,
            device: out.device,
        };
        let checked = CheckedInputs::of_statement(
            &pre,
            &statement,
            TraceExponent::try_from(u64::from(trace.log_T())).unwrap(),
            trace.log_K_ram,
            trace.final_pc(),
        )
        .unwrap();
        let witness = BinaryJoltWitness::from_captured_facts(
            checked.layout().clone(),
            pre.statics().bytecode.clone(),
            &trace.facts,
            pre.initial_ram(&checked),
            &statement.device.memory_layout,
            &trace.ports,
            &trace.straddles,
            trace.precompile_records,
            Some(&trace.gf_pairs),
        )
        .unwrap();
        assert_eq!(witness.port_calls().len(), 10);
        let shape = Shape::new(8, 1, Vec::new());
        let backend = CudaBackend::emulated(&shape).unwrap();
        let session = backend.session(&shape).unwrap();
        assert_ingress_refused(
            &session,
            &pre,
            &statement,
            &witness,
            CapabilityMiss::Configuration { configuration },
        );
    }

    // keep: (b) Xbigint must fail at ingress even when the proof has no bigint records.
    #[test]
    fn proof_refuses_xbigint_without_bigint_placement() {
        use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
        use binary_jolt_verifier::program::ProgramMode;
        use binary_jolt_verifier::statement::CheckedInputs;

        let configuration = RV64IM.with(Addon::Xbigint);
        let program = Program::CountingLoop;
        let (statement, preprocessing, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            program,
            7,
            program.words(),
            3,
            ProgramMode::Committed,
            configuration,
        );
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            witness.trace_exponent().unwrap(),
            witness.layout().log_K_ram() as u8,
            witness.final_pc(),
        )
        .unwrap();
        assert!(checked.families().bigint_placement().is_none());
        let expected = CapabilityMiss::Configuration { configuration };
        assert_eq!(
            super::proof_capability(&checked, checked.chains().unwrap()),
            Err(expected)
        );

        #[cfg(not(feature = "cuda"))]
        {
            use crate::{CudaBackend, Shape as SessionShape};

            let shape = SessionShape::new(7, 1, Vec::new());
            let backend = CudaBackend::emulated(&shape).unwrap();
            let session = backend.session(&shape).unwrap();
            assert_ingress_refused(&session, &preprocessing, &statement, &witness, expected);
        }
    }

    // keep: (e) refuse each unsupported memory member before staging proof rows
    #[test]
    fn memory_hosts_refuse_binary_bigint_and_ports() {
        let block = RV64IM_ZICCLSM.with(Addon::Xkeccak).with(Addon::Xbigint);
        for (configuration, binary, bigint, ports) in [
            (XGF128, true, false, false),
            (block, false, true, false),
            (XGF128, false, false, true),
            (Configuration::RV64I, false, false, true),
        ] {
            assert_eq!(
                super::memory_host_capability(configuration, binary, bigint, ports),
                Err(CapabilityMiss::Configuration { configuration })
            );
            assert_eq!(
                super::memory_host_capability(configuration, false, false, false),
                Ok(())
            );
        }
        assert_eq!(
            super::memory_host_capability(ZICCLSM, false, false, true),
            Ok(())
        );
        assert_eq!(
            super::memory_host_capability(RV64IM_KECCAK, false, false, true),
            Ok(())
        );
    }

    const ZICCLSM: Configuration = Configuration::RV64I.with(Addon::Zicclsm);
    const RV64IM_ZICCLSM: Configuration = RV64IM.with(Addon::Zicclsm);
    const XGF128: Configuration = Configuration::RV64I.with(Addon::Xgf128);
    const RV64IM_KECCAK: Configuration = RV64IM.with(Addon::Xkeccak);

    // keep: (a) Only occupied virtual operands block strict device setup.
    #[test]
    fn virtual_operand_gate_follows_occupied_families() {
        use binary_jolt_arith::{FamilyKind, Layout};
        use binary_jolt_verifier::{key::FamilyEntry, statement::FamilyDescriptor};

        let configuration = XGF128.with(Addon::Zbc).with(Addon::Zicclsm);
        let layout = Layout::new_with_configuration(8, 12, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let check = |occupied: &[FamilyKind]| {
            let exponents: Vec<_> = FamilyEntry::exponent_entries(&entries)
                .map(|entry| u8::from(occupied.iter().any(|kind| kind.code() == entry.kind)))
                .collect();
            let families = FamilyDescriptor::new(&layout, 12, &entries, &exponents).unwrap();
            super::virtual_operand_capability(&families)
        };
        assert_eq!(check(&[]), Ok(()));
        for kind in [FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply] {
            assert_eq!(
                check(&[kind]),
                Err(CapabilityMiss::Configuration { configuration })
            );
        }
        for kind in [FamilyKind::StraddleLoad, FamilyKind::StraddleStore] {
            assert_eq!(check(&[kind]), Ok(()));
            assert_eq!(
                check(&[kind, FamilyKind::GfMultiply]),
                Err(CapabilityMiss::Configuration { configuration })
            );
        }
    }

    // keep: (a) Occupied Keccak partitions get a typed refusal before device work.
    #[test]
    fn keccak_capability_reports_each_occupied_partition() {
        assert_eq!(keccak_partitions_capability([]), Ok(()));
        assert_eq!(
            keccak_partitions_capability(KeccakPartition::ALL),
            Err(CapabilityMiss::KeccakLink {
                short: true,
                sponge: true
            }),
        );
    }

    // keep: (a) Device proof ingress rejects exactly the shared-tick plan.
    #[test]
    fn shared_chain_ticks_are_refused_before_device_work() {
        use binary_jolt_keccak_gkr::Shape as KeccakShape;
        use binary_jolt_verifier::{bitz::plan::Levels, chains::Chains};

        let levels = Levels::try_from((9, vec![8, 8])).unwrap();
        let keccak = KeccakShape::new(9, 12).unwrap();
        for (bitz, keccak, expected) in [
            (
                Some(&levels),
                Some(keccak),
                Err(CapabilityMiss::SharedChainTicks {
                    configuration: RV64IM_KECCAK,
                }),
            ),
            (Some(&levels), None, Ok(())),
            (None, Some(keccak), Ok(())),
        ] {
            assert_eq!(
                chain_capability(RV64IM_KECCAK, Chains::new(bitz, keccak)),
                expected
            );
        }
    }

    // keep: (a) qualified Blackwell allowlist accepts B200, RTX 5090/PRO 6000, and GB10 only.
    #[test]
    fn blackwell_allowlist_and_compiled_targets() {
        for (major, minor) in [(10, 0), (12, 0), (12, 1)] {
            assert!(super::is_qualified_blackwell(major, minor));
            assert!(super::supports_compiled_target(major, minor));
        }
        for (major, minor) in [(8, 9), (9, 0), (10, 1), (12, 2)] {
            assert!(!super::is_qualified_blackwell(major, minor));
        }
        assert!(super::supports_compiled_target(8, 9));
        assert!(!super::supports_compiled_target(9, 0));
    }
}
