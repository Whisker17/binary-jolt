use super::{
    shape_inputs::ShapeInputs, BinaryJoltVerifierError, ChunkCensus, ChunkingError,
    ProverPreprocessing, Role, WhirBits, BLOCK_KEY,
};
use crate::continuation::{
    advice::ChunkAdvice,
    budget::ram_minimum,
    capacity::CapacityProfile,
    cut::CutRam,
    first_passing,
    profile::generate::{render, Capture, Cut, Files, Target, TABLE},
    ChunkAssembler, ChunkBuilder, EdgeQuery, EdgeRefusal,
};
use crate::error::BinaryJoltProverError;
use binary_jolt_arith::{CycleFacts, TraceExponent};
use binary_jolt_planner::catalogue::write_changed;
use binary_jolt_verifier::{
    admission::{
        descriptor::{
            rows::{self, RV64IM_ALL_XBIGINT},
            RegistrationDescriptor,
        },
        Admission, DescriptorPolicy,
    },
    advice::{check_context, AdviceIdentity, AdviceRegion, CheckedAdvisedExecution},
    hash_suite::HashSuite,
    snapshot::{SnapshotError, SnapshotIdentity},
    statement::{CheckedInputs, Statement},
    whir::{
        params::{ParameterSet, Schedule},
        wire::WhirCommitment,
    },
};
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_field::{Zero, F128};
use serde_json::Value;
use std::{collections::BTreeMap, env, error::Error, fs, path::PathBuf};

const CORPUS: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../binary-jolt-verifier/src/admission/descriptor/continuation_corpus.jsonl"
);
const TABLE_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/continuation/run_profiles_generated.rs"
);

fn public_limits(
    row: &RegistrationDescriptor,
    x: u8,
    edge: Option<(&Capture, &Cut)>,
) -> Result<(), EdgeRefusal> {
    let Some((run, cut)) = edge else {
        return Ok(());
    };
    let caps = row.fields().statement_caps;
    let words = 1_u64 << x;
    if run
        .advice_bytes
        .is_none_or(|n| n == 0 || n > caps.advice_bytes_max)
        || run.horizon > caps.chunk_count_max
        || run.public_words.max(cut.image_extent) > words
        || cut
            .highest_port_access
            .max(cut.highest_scalar_access)
            .is_some_and(|last| last >= words)
        || cut
            .incoming_snapshot_bits
            .into_iter()
            .chain(cut.outgoing_snapshot_bits)
            .any(|n| n > x || n > caps.snapshot_bits_max)
    {
        return Err(EdgeRefusal::NoExponent);
    }
    Ok(())
}

pub(super) fn checked_in() -> Result<String, Box<dyn Error>> {
    if env::var_os("BINARY_JOLT_SHAPES_PLAN").is_some()
        || env::var_os("BINARY_JOLT_SHAPES_ELF").is_some()
    {
        return preflight_checked_in();
    }
    let corpus = fs::read_to_string(CORPUS)?;
    let mut table = render(
        &corpus,
        Target::Production,
        |row, _bits, _profile, _role, x, edge| public_limits(row, x, edge),
    )?;
    table
        .remove(TABLE)
        .ok_or_else(|| "missing generated table".into())
}

pub(super) fn preflight_checked_in() -> Result<String, Box<dyn Error>> {
    let corpus = fs::read_to_string(CORPUS)?;
    let setups = Setups::prepare(Target::Production)?;
    let mut table = setups.validated(&corpus)?;
    reject_changed_entry(&corpus, |changed| setups.validated(changed))?;
    table
        .remove(TABLE)
        .ok_or_else(|| "missing generated table".into())
}

pub(super) fn reject_changed_entry(
    corpus: &str,
    generate: impl FnOnce(&str) -> Result<Files, Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let mut changed = String::with_capacity(corpus.len());
    let mut mutated = None;
    for line in corpus.lines() {
        if mutated.is_none() {
            let run: Capture = serde_json::from_str(line)?;
            if Target::Production.sizes().contains(&run.trace_bits) {
                let mut record: Value = serde_json::from_str(line)?;
                record["cuts"][0]["entry_pc"] = (run.cuts[0].entry_pc ^ 4).into();
                mutated = Some(run.block);
                changed.push_str(&record.to_string());
                changed.push('\n');
                continue;
            }
        }
        changed.push_str(line);
        changed.push('\n');
    }
    let block = mutated.ok_or("missing production capture")?;
    let error = generate(&changed)
        .err()
        .ok_or("accepted a changed entry PC")?;
    assert!(
        error.to_string().contains(&format!("block {block} cut 0")),
        "{error}"
    );
    Ok(())
}

pub(super) fn check_entry(role: Role, cut: &Cut, entry_pc: u64) -> Result<(), ChunkingError> {
    if !role.has_input() && cut.entry_pc != entry_pc {
        return Err(ChunkingError::Dimension);
    }
    Ok(())
}

fn snapshot(n: u8) -> Result<SnapshotIdentity, SnapshotError> {
    let level = SnapshotIdentity::geometry_of(n)?.log_rows;
    let samples = (Schedule::snapshot(level)?.commit_samples() == 2).then_some([F128::zero(); 2]);
    SnapshotIdentity::new(n, [0; 32], samples)
}

fn advice(
    assembly: &ChunkAssembler<'_, WhirBits>,
    row: &RegistrationDescriptor,
    horizon: u32,
    bytes: u64,
) -> Result<ChunkAdvice, ChunkingError> {
    // Geometry depends on metadata and sample arity. The corpus contains no private payload.
    let region = AdviceRegion::new(&assembly.statement.device.memory_layout, bytes)
        .map_err(BinaryJoltProverError::from)?;
    let commitment = WhirCommitment {
        parameters: region.parameters().map_err(BinaryJoltProverError::from)?,
        root: [0; 32],
        samples: vec![
            F128::zero();
            region
                .schedule()
                .map_err(BinaryJoltProverError::from)?
                .commit_samples()
        ],
    };
    let identity = AdviceIdentity::new(region, commitment).map_err(BinaryJoltProverError::from)?;
    let set = u8::try_from(row.fields().parameter_set).map_err(|_| ChunkingError::Dimension)?;
    let floor = ram_minimum(row.fields().configuration, [assembly.public_words], [])?;
    first_passing(Some(row), floor, |x| {
        let genesis = CheckedInputs::of_advised_genesis(
            assembly.preprocessing.verifier(),
            assembly.statement,
            assembly.log_T,
            x,
        )?;
        let single = CheckedAdvisedExecution::single(&genesis, horizon, set, identity.clone())
            .map_err(BinaryJoltVerifierError::from)?;
        Ok(ChunkAdvice::for_generation(single, x))
    })
}

fn validate(
    assembly: &mut ChunkAssembler<'_, WhirBits>,
    row: &RegistrationDescriptor,
    profile: &CapacityProfile,
    role: Role,
    x: u8,
    edge: Option<(&Capture, &Cut)>,
) -> Result<(), ChunkingError> {
    let census = ChunkCensus::from_profile(profile);
    let sizing = CutRam {
        declared: Some(profile.clone()),
        exponent: Some(x),
        snapshot_out: edge.and_then(|(_, cut)| cut.outgoing_snapshot_bits),
        ram_cap: None,
        family_rows: None,
    };
    let metadata = assembly.preprocessing.program().metadata();
    let (horizon, bytes) = match edge {
        None => (row.fields().statement_caps.chunk_count_max, 1),
        Some((run, _)) => (
            run.horizon,
            run.advice_bytes.ok_or(ChunkingError::Dimension)?,
        ),
    };
    if assembly.advice.as_ref().is_none_or(|advice| {
        let context = advice.execution.context();
        context.n_max() != horizon
            || context.identity().region().byte_length() != bytes
            || (role == Role::First && edge.is_some())
    }) {
        assembly.advice = Some(advice(assembly, row, horizon, bytes)?);
    }
    let Some((run, cut)) = edge else {
        assembly.index = usize::from(role.has_input());
        assembly.entry_pc = metadata.entry_pc;
        assembly.snapshot_in = None;
        return assembly.check_role(role, x, &census, &sizing);
    };
    check_entry(role, cut, metadata.entry_pc)?;
    let grid = metadata.grid();
    if assembly.public_words != run.public_words
        || (role.has_input() && !grid.is_text_pc(cut.entry_pc))
        || (role.has_output() && !grid.is_text_pc(cut.exit_pc))
    {
        return Err(ChunkingError::Dimension);
    }
    if !role.has_output()
        && CycleFacts::stall(assembly.preprocessing.bytecode(), cut.exit_pc).is_none()
    {
        return Err(ChunkingError::Stall);
    }
    assembly.entry_pc = cut.entry_pc;
    assembly.index = cut.index;
    assembly.snapshot_in = cut.incoming_snapshot_bits.map(snapshot).transpose()?;
    // The preflight consumes only the exclusive extent of the incoming sparse image.
    assembly.initial_ram.clear();
    if let Some(last) = cut.image_extent.checked_sub(1) {
        assembly.initial_ram.push((last, 1));
    }
    let access = cut
        .highest_scalar_access
        .max(cut.highest_port_access)
        .map_or(0, |word| word + 1);
    assembly
        .preflight(EdgeQuery {
            index: cut.index,
            terminal: !role.has_output(),
            rows: usize::try_from(cut.rows).map_err(|_| ChunkingError::Dimension)?,
            held: 0,
            pc_out: cut.exit_pc,
            access,
            sizing: Some(&sizing),
            snapshot_out: cut.outgoing_snapshot_bits,
            census: Some(&census),
        })
        .map(drop)
}

struct Setups {
    target: Target,
    programs: Vec<(HashSuite, ProverPreprocessing<WhirBits>, Statement)>,
}

impl Setups {
    fn prepare(target: Target) -> Result<Self, Box<dyn Error>> {
        let inputs = ShapeInputs::read()?;
        let mut programs = Vec::new();
        for suite in HashSuite::ALL {
            let row = rows::scoped_eth_block_for(RV64IM_ALL_XBIGINT, suite)?;
            let policy = match target {
                Target::Production => DescriptorPolicy::release(),
                Target::Measurement => DescriptorPolicy::with_continuations(
                    row.fields().statement_caps.chunk_count_max,
                ),
            };
            let admission = Admission::admit(policy, &row.encode())?;
            let (preprocessing, config) = inputs.prepare(&admission)?;
            if suite == HashSuite::Sha3_256
                && preprocessing
                    .key()
                    .ok_or("missing production key")?
                    .to_bytes()
                    != BLOCK_KEY
            {
                return Err(
                    "rebuild block-key.bin and recompile before generating run profiles".into(),
                );
            }
            let statement = Statement {
                continuation: None,
                device: JoltDevice {
                    memory_layout: MemoryLayout::try_new(&config)?,
                    outputs: vec![0; usize::try_from(config.max_output_size)?],
                    ..Default::default()
                },
            };
            programs.push((suite, preprocessing, statement));
        }
        Ok(Self { target, programs })
    }

    fn validated(&self, corpus: &str) -> Result<Files, Box<dyn Error>> {
        let parameters = ParameterSet::default();
        let mut views = BTreeMap::new();
        for (suite, preprocessing, statement) in &self.programs {
            for bits in self.target.sizes() {
                let log = TraceExponent::try_from(u64::from(bits))?;
                check_context(preprocessing.verifier(), statement, log)?;
                let mut assembly = ChunkBuilder::new_with_host_memory(
                    preprocessing,
                    statement,
                    log,
                    None,
                    &parameters,
                    || Some(u64::MAX),
                )?
                .assembly;
                assembly.initial_ram = Vec::new();
                let _ = views.insert((suite.id(), bits), assembly);
            }
        }
        render(corpus, self.target, |row, bits, profile, role, x, edge| {
            public_limits(row, x, edge)?;
            let view = views
                .get_mut(&(row.hash_suite().id(), bits))
                .ok_or(EdgeRefusal::NoExponent)?;
            validate(view, row, profile, role, x, edge)
                .map_err(|error| EdgeRefusal::Verifier(Box::new(error)))
        })
    }
}

pub(super) fn export(target: Target) -> Result<(), Box<dyn Error>> {
    let input = env::var_os("BINARY_JOLT_CAPACITY_CORPUS")
        .map_or_else(|| PathBuf::from(CORPUS), PathBuf::from);
    let files = Setups::prepare(target)?.validated(&fs::read_to_string(input)?)?;
    match target {
        Target::Production => {
            let path = env::var_os("BINARY_JOLT_RUN_PROFILES_OUT")
                .map_or_else(|| PathBuf::from(TABLE_PATH), PathBuf::from);
            let _ = write_changed(path, &files[TABLE])?;
        }
        Target::Measurement => {
            let root = PathBuf::from(env::var("BINARY_JOLT_M1_PROFILES_OUT")?);
            for (name, contents) in files {
                let path = root.join(name);
                fs::create_dir_all(path.parent().ok_or("missing profile directory")?)?;
                let _ = write_changed(path, contents)?;
            }
        }
    }
    Ok(())
}
