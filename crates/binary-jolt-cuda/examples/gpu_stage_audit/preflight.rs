use std::{collections::BTreeMap, error::Error, fs, path::Path};

use binary_jolt_arith::{bytecode::MemoryCall, Addon, Bytecode, Configuration, Mode};
use binary_jolt_cuda::{
    device_configuration_capability, device_program_capability, CapabilityMiss,
};
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode};
use binary_jolt_verifier::admission::descriptor::rows;
use jolt_riscv::SourceInstruction;
use serde_json::Value;

#[path = "../../../binary-jolt-prover/examples/binary_multiply_profile/arms.rs"]
mod arms;

#[macro_use]
#[path = "../../../binary-jolt-prover/tests/proof_golden/cases.rs"]
mod cases;

type Failure = Box<dyn Error>;

fn load(root: &Path, path: &str) -> Result<Value, Failure> {
    Ok(serde_json::from_slice(&fs::read(root.join(path))?)?)
}

fn array<'a>(value: &'a Value, key: &str) -> Result<&'a [Value], Failure> {
    value[key]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("missing {key}").into())
}

fn proof_routes(report: &Value) -> Result<BTreeMap<&str, Configuration>, Failure> {
    macro_rules! profiles {
        ($($name:ident,)*) => {
            BTreeMap::from([$((stringify!($name), Configuration::RV64I)),*])
        }
    }
    let mut routes = native_goldens!(profiles);
    let native = routes.len();
    for cell in array(report, "routes")? {
        for replay in array(cell, "replay_realizations")? {
            let name = replay["route"].as_str().ok_or("missing replay name")?;
            let mask = replay["cell_key"]["configuration"]
                .as_u64()
                .ok_or("missing configuration")?;
            let configuration =
                Configuration::from_mask(u16::try_from(mask)?).ok_or("invalid configuration")?;
            if routes.insert(name, configuration).is_some() {
                return Err(format!("duplicate proof route {name}").into());
            }
        }
    }
    if native == 0 || routes.len() == native {
        return Err("empty golden or replay inventory".into());
    }
    Ok(routes)
}

// The ELF inventory carries no proof masks. Use the source extensions required
// by the decoded instructions, including operations whose destination is x0.
fn minimum_configuration(instructions: &[SourceInstruction]) -> Configuration {
    let mut configuration = Configuration::RV64I;
    for op in instructions {
        configuration = configuration.with(match Mode::for_instruction(op) {
            Some(Mode::Mul(_)) => Addon::M,
            Some(Mode::Gf(_)) => Addon::Xgf128,
            Some(Mode::Cl(_)) => Addon::Zbc,
            None => match op.row().inline.and_then(MemoryCall::from_key) {
                Some(MemoryCall::Keccak(_)) => Addon::Xkeccak,
                Some(MemoryCall::Bigint(_)) => Addon::Xbigint,
                None => continue,
            },
        });
    }
    configuration
}

pub fn visit(
    gate: Option<&str>,
    mut record: impl FnMut(&str, &str, Configuration, Result<(), CapabilityMiss>) -> Result<(), Failure>,
) -> Result<(), Failure> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let report = load(
        &root,
        "crates/binary-jolt-planner/data/family-level-inputs.json",
    )?;
    let routes = proof_routes(&report)?;
    let mut proof = |name: &str, configuration| {
        record(
            name,
            "proof",
            configuration,
            device_configuration_capability(configuration),
        )
    };
    if let Some(gate) = gate {
        if gate.trim().is_empty() {
            return Err("empty byte gate".into());
        }
        for line in gate.lines() {
            let key = line.split_whitespace().next().ok_or("missing gate key")?;
            let route = key.split_once('#').map_or(key, |(route, _)| route);
            let configuration = routes
                .get(route)
                .ok_or_else(|| format!("unknown byte gate route {key}"))?;
            proof(key, *configuration)?;
        }
    } else {
        for (route, configuration) in routes {
            proof(route, configuration)?;
        }
    }

    let manifest = load(&root, "scripts/binary-jolt-epoch-artifacts.json")?;
    let mut guests = array(&manifest, "artifacts")?
        .iter()
        .filter(|g| g["stage"] == "guests")
        .peekable();
    if guests.peek().is_none() {
        return Err("empty guest inventory".into());
    }
    let mut benchmark = BTreeMap::<String, Vec<Configuration>>::new();
    for (_, _, name, config) in arms::all() {
        benchmark
            .entry(format!("{name}.elf"))
            .or_default()
            .push(config);
    }
    let profile = Configuration::ALL_ON.with(Addon::Xbigint).source_profile();
    for guest in guests {
        let path = guest["path"].as_str().ok_or("missing guest path")?;
        if path.ends_with("-traps.json") {
            let config = rows::node()?.fields().configuration;
            record(
                path,
                "proof",
                config,
                device_configuration_capability(config),
            )?;
        } else if path.ends_with("/mixed_layout.elf") {
            // The build script fills this blank template for both benchmark profiles.
            for config in [
                Configuration::ALL_ON,
                Configuration::ALL_ON.with(Addon::Xbigint),
            ] {
                record(
                    path,
                    "proof",
                    config,
                    device_configuration_capability(config),
                )?;
            }
        } else {
            let name = Path::new(path)
                .file_name()
                .and_then(|name| name.to_str())
                .ok_or("missing guest filename")?;
            let image =
                decode_elf_with_mode(&fs::read(root.join(path))?, &profile, DecodeMode::DataHoles)
                    .map_err(|err| format!("{path}: {err}"))?;
            let mut configs = benchmark.remove(name).unwrap_or_default();
            configs.push(minimum_configuration(&image.instructions));
            configs.sort_unstable_by_key(|config| config.mask());
            configs.dedup();
            for config in configs {
                let code = Bytecode::preprocess_image(&image.instructions, 0, config)
                    .map_err(|err| format!("{path} {config}: {err}"))?;
                record(path, "whole", config, device_program_capability(&code))?;
            }
        }
    }
    if let Some(name) = benchmark.keys().next() {
        return Err(format!("missing benchmark guest {name}").into());
    }
    Ok(())
}
