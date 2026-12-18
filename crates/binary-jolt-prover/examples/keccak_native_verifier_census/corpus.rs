//! Generate the pinned input and compare the ordinary verifier with traced execution.

#[path = "corpus_cases.rs"]
pub(super) mod cases;

use crate::outer::{has_exact_length, verify_pinned, OUTER_SUCCESS};
use binary_jolt_arith::BitsRow;
use binary_jolt_isa::Stride;
use binary_jolt_isa::{SourceExecutionError, SourceTraceError};
use binary_jolt_verifier::program::describe;
use cases::Expected;
use jolt_program::execution::{JoltProgram, TraceInputs};
use jolt_riscv::RamAccess;
use serde_json::{json, Value};
use std::{collections::BTreeMap, error::Error, fs, path::Path};

type CorpusResult<T> = Result<T, Box<dyn Error>>;

pub(super) use crate::{
    memory::CONFIGURATION,
    node_guest::{Guest, InputBinding, PROFILE},
};

pub(super) fn generate(directory: &Path) -> CorpusResult<()> {
    let corpus = cases::generate()?;
    fs::create_dir_all(directory)?;
    fs::write(directory.join("context.bin"), corpus.context)?;
    let mut expected = BTreeMap::new();
    for case in corpus.cases {
        fs::write(directory.join(format!("{}.bin", case.name)), &case.bytes)?;
        if expected
            .insert(case.name, case.expected.into_json())
            .is_some()
        {
            return Err("corpus case names must be unique".into());
        }
    }
    fs::write(
        directory.join("cases.json"),
        serde_json::to_vec_pretty(&expected)?,
    )?;
    Ok(())
}

pub(super) fn bytecode_size(guest: &Guest) -> CorpusResult<Value> {
    let bytecode = &guest.preprocessed.bytecode;
    let geometry = describe(
        bytecode,
        &guest.preprocessed.image,
        guest.preprocessed.entry_pc,
    )?
    .metadata
    .geometry;
    let static_rows = 1 << geometry.log_rows();
    let bytecode_rows = bytecode.rows().len();
    Ok(json!({
        "text_extent_slots": bytecode.extent(),
        "log_K": bytecode.log_K(),
        "K": bytecode_rows,
        "image_log_words": geometry.log_image_words(),
        "committed_static_rows": static_rows,
        "committed_static_bytes": static_rows * size_of::<BitsRow>(),
        "encoded_bytecode_bytes": bytecode_rows * size_of::<BitsRow>(),
        "decoded_bytecode_bytes": std::mem::size_of_val(bytecode.rows()),
    }))
}

pub(super) fn check(
    elf: &Path,
    trap_manifest: &Path,
    directory: &Path,
    oom: bool,
) -> CorpusResult<()> {
    let elf = fs::read(elf)?;
    let Guest {
        preprocessed,
        layout,
        backend,
        holes,
        input_binding,
        ..
    } = Guest::load(&elf, &fs::read_to_string(trap_manifest)?)?;
    let accepted = fs::read(directory.join("accepted.bin"))?;
    if !oom {
        // The audited ELF header is ELF64 little-endian. Change only e_entry in
        // a diagnostic copy and enter a reviewed compiler trap before any output.
        let trap = *holes.first().ok_or("guest has no reviewed compiler trap")?;
        let mut fault = elf.clone();
        fault[24..32].copy_from_slice(&trap.to_le_bytes());
        let program = JoltProgram::from_elf_bytes_with_profile(fault, PROFILE.base_isa());
        let mut cycles = 0;
        let result = backend.execute_keccak_observed(
            &program,
            TraceInputs::new(
                input_binding.encode(&accepted),
                Vec::new(),
                Vec::new(),
                preprocessed.memory_config,
            ),
            |_, _, _| cycles += 1,
        );
        if !matches!(result, Err(SourceExecutionError::Source(SourceTraceError::PcOutsideProgram { pc })) if pc == trap)
            || cycles != 0
        {
            return Err("entering a reviewed trap must fail before any guest rows".into());
        }
        println!(
            "{}",
            json!({"case": "trap", "accepts": false, "cycles": cycles})
        );
    }
    let program = JoltProgram::from_elf_bytes_with_profile(elf, PROFILE.base_isa());
    let context = fs::read(directory.join("context.bin"))?;
    if oom {
        if verify_pinned(&accepted, &context) != Ok(OUTER_SUCCESS) {
            return Err("allocation refusal test requires an authentic accepting input".into());
        }
        let mut cycles = 0;
        let mut wrote_receipt = false;
        let result = backend.execute_keccak_observed(
            &program,
            TraceInputs::new(
                input_binding.encode(&accepted),
                Vec::new(),
                Vec::new(),
                preprocessed.memory_config,
            ),
            |_, row, _| {
                cycles += 1;
                if let RamAccess::Write(write) = row.ram_access() {
                    wrote_receipt |=
                        write.address == layout.output_start && write.post_value == OUTER_SUCCESS;
                }
            },
        );
        let rejected = match result {
            Ok(result) => result.device.panic,
            Err(SourceExecutionError::Source(SourceTraceError::PcOutsideProgram { pc })) => {
                holes.contains(&pc)
            }
            Err(error) => return Err(error.into()),
        };
        if !rejected || wrote_receipt {
            return Err("64 KiB allocation refusal must abort without a success receipt".into());
        }
        println!(
            "{}",
            json!({"case": "oom", "accepts": false, "cycles": cycles})
        );
        return Ok(());
    }
    let expected: BTreeMap<String, Value> =
        serde_json::from_slice(&fs::read(directory.join("cases.json"))?)?;
    let expected = expected
        .into_iter()
        .map(|(name, value)| Ok((name, Expected::from_json(value)?)))
        .collect::<CorpusResult<BTreeMap<_, _>>>()?;
    let accepted = expected
        .get("accepted")
        .ok_or("corpus has no accepting proof")?;
    if !accepted.native_accepts
        || !accepted.outer_accepts
        || accepted.guest_receipt != OUTER_SUCCESS.to_le_bytes()
        || expected.values().filter(|case| case.native_accepts).count() != 1
        || expected.values().filter(|case| case.outer_accepts).count() != 1
    {
        return Err("corpus must include the accepting proof".into());
    }
    for (case, expected) in expected {
        let bytes = fs::read(directory.join(format!("{case}.bin")))?;
        let exact_length = has_exact_length(&bytes);
        let native = verify_pinned(&bytes, &context);
        if (native == Ok(OUTER_SUCCESS)) != expected.native_accepts {
            return Err(format!("wrong native result for {case}: {native:?}").into());
        }
        let mut instructions = 0;
        let result = backend
            .execute_keccak_observed(
                &program,
                TraceInputs::new(
                    input_binding.encode(&bytes),
                    Vec::new(),
                    Vec::new(),
                    preprocessed.memory_config,
                ),
                |_, row, _| {
                    instructions += usize::from(Stride::FULL.is_text_pc(row.pc()));
                },
            )
            .map_err(|error| format!("{case}: {error}"))?;
        let success_receipt = result.device.outputs == OUTER_SUCCESS.to_le_bytes();
        if result.device.panic || result.device.outputs != expected.guest_receipt {
            return Err(format!(
                "{case}: panic={}, receipt={:02x?}, expected={:02x?}",
                result.device.panic, result.device.outputs, expected.guest_receipt,
            )
            .into());
        }
        let outer_accepts = exact_length && success_receipt;
        if outer_accepts != expected.outer_accepts {
            return Err(format!(
                "{case}: outer acceptance={outer_accepts}, expected={}, exact_length={exact_length}",
                expected.outer_accepts,
            )
            .into());
        }
        println!(
            "{}",
            json!({
                "case": case,
                "accepts": outer_accepts,
                "success_receipt": success_receipt,
                "source_instructions": instructions,
                "cycles": result.dimensions.trace_length,
                "native_result": format!("{native:?}"),
            })
        );
    }
    Ok(())
}
