//! Real guest streaming runs. See ../README.md for sizing and measured-run commands.
mod continuation_census;
#[cfg(feature = "trace-timing")]
#[path = "keccak/mod.rs"]
mod continuation_keccak;
#[cfg(feature = "nvtx")]
#[path = "../nvtx.rs"]
mod nvtx;
#[path = "../continuation_recursion.rs"]
mod recursion;
#[cfg(feature = "trace-timing")]
use continuation_keccak::KeccakRun;
#[cfg(feature = "nvtx")]
use nvtx::Nvtx;
#[cfg(feature = "trace-timing")]
#[path = "keccak/timing.rs"]
mod continuation_keccak_timing;
#[cfg(feature = "trace-timing")]
use continuation_keccak_timing::WallTiming;

use super::continuation_cpu::{
    allocator::{AllocationMeasurement, CountingAllocator},
    emit, peak_rss, Device, Options, ScopedRowRequired, Spans,
};
use crate::ethblock_config::block_memory;
#[cfg(feature = "continuation-heap")]
use crate::heap::HeapSpans;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{handoff, ChunkBuilder, ChunkProver, CutterCounters},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::statement::TraceExponent;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, ContinuationScope, DomainError, RegistrationDescriptor},
        Admission,
    },
    advice::AdvicePolicy,
    continuation::Continuation,
    join::ChunkProof,
    program::{MachineConfig, ProgramMode},
    proof::inspect,
    snapshot::SnapshotCertificate,
    statement::Statement,
    verifier::VerifiedChunk,
    whir::{params::ParameterSet, WhirBits},
};
use common::protected_words::ProtectedWords;
use common::{
    constants::{RAM_START_ADDRESS, STACK_CANARY_SIZE},
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_field::F128;
use rayon::ThreadPoolBuilder;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    env::{self, VarError},
    error::Error,
    fmt::Write as _,
    fs,
    time::Instant,
};
use tracing::{span::Id, Subscriber};
use tracing_chrome::ChromeLayerBuilder;
use tracing_subscriber::{
    layer::{Context, SubscriberExt},
    registry::{LookupSpan, Registry},
    Layer,
};

mod output;
use output::ChunkDigest;
mod routing;
use routing::{scoped_policy, Routing};
mod parity;
pub(crate) mod producer;
pub(crate) use producer::{PreparedChunk, PreparedCut, Producer, TraceSummary};
pub(crate) mod resources;
use resources::Resources;

pub(crate) type BenchResult<T> = Result<T, Box<dyn Error + Send + Sync>>;
const ADVISED_CHUNK_CAP: u32 = 256;
const SCOPED_CONFIGURATION: Configuration = Configuration::ALL_ON.with(Addon::Xbigint);

// keep: (b) the streaming benchmark carries a registered Keccak write through a cut
#[cfg(all(test, feature = "trace-timing"))]
#[test]
fn streaming_benchmark_delivers_keccak_ports_before_cut() -> BenchResult<()> {
    use crate::continuation_cpu::asm;
    use binary_jolt_arith::KeccakCall;
    use binary_jolt_prover::{family, plane::WitnessTraceRef};
    use common::constants::RAM_START_ADDRESS;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    let options = Options::parse(
        [
            "--stream",
            "--guest",
            "jeth",
            "--elf",
            "unused",
            "--keccak",
            "--complete",
            "--log-t",
            "6",
            "--threads",
            "1",
        ]
        .map(str::to_owned)
        .into(),
    )?;
    let mut words = vec![asm::auipc(10, 1), KeccakCall::KeccakF.word()];
    words.resize(70, asm::addi(0, 0, 0));
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 4096,
        program_size: None,
    };
    let configuration = options.configuration;
    let program =
        preprocess_with_configuration(&elf, memory, DecodeMode::DataHoles, configuration)?;
    let row = rows::fixture(configuration, 1)?;
    let preprocessing = ProverPreprocessing::new_descriptor(
        program.bytecode.with_continuations()?,
        program.image,
        MachineConfig::default(),
        (),
        row.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode())?,
        program.entry_pc,
    )?;
    let config = program.memory_config;
    let statement = Statement {
        device: JoltDevice::try_with_io(&config, &[], &[], &[])?,
        continuation: None,
    };
    let state_word = statement
        .device
        .memory_layout
        .remapped_word_address(RAM_START_ADDRESS + 4096)?;
    let state_word = usize::try_from(state_word)?;
    let parameters = ParameterSet::default();
    let builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<6>(),
        None,
        &parameters,
    )?;
    let mut chunks = 0;
    let summary = Producer {
        options: &options,
        preprocessing: &preprocessing,
        statement: &statement,
        builder,
        spans: Spans::default(),
        config,
        decode: DecodeMode::DataHoles,
        elf,
        input: Vec::new(),
        advice: None,
        selected_cuts: None,
    }
    .run(|prepared| {
        let PreparedCut::Assembled(prepared) = prepared else {
            return Err("the fixture must build every cut".into());
        };
        if chunks == 0 {
            let witness = prepared.chunk.witness();
            assert_eq!(
                witness.final_ram().get(state_word),
                Some(&0xf125_8f79_40e1_dde7),
            );
            let scanned = match witness.trace() {
                WitnessTraceRef::Narrow(trace) => family::scan(&trace.reader())?,
                WitnessTraceRef::Wide(trace) => family::scan(&trace.reader())?,
            };
            assert_eq!(scanned.into_counts(witness)?.keccak, [0, 1]);
        }
        chunks += 1;
        Ok(())
    })
    .map_err(|error| format!("Keccak streaming benchmark delivery failed: {error}"))?;
    assert_eq!(chunks, 2);
    assert_eq!(summary.cycles, words.len() - 1);
    Ok(())
}

pub(crate) struct AdviceTrace {
    bytes: Vec<u8>,
    protected: ProtectedWords,
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

struct MemorySpans;
struct EntryPeak(usize);
impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for MemorySpans {
    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if span.name().starts_with("continuation.")
                || span.name().starts_with("rv64i.")
                || span.name().starts_with("mext.")
            {
                let _ = span
                    .extensions_mut()
                    .replace(EntryPeak(CountingAllocator::peak_bytes()));
            }
        }
    }
    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(span) = ctx.span(id) {
            if let Some(entry) = span.extensions().get::<EntryPeak>() {
                let peak = CountingAllocator::peak_bytes();
                if peak > entry.0 {
                    let _ = emit(json!({"kind":"allocation_peak", "span":span.name(),
                        "peak_requested_bytes":peak, "live_requested_bytes":CountingAllocator::live_bytes()}));
                }
            }
        }
    }
}

pub(crate) struct Output<'a> {
    options: &'a Options,
    pub(crate) cap: usize,
    chain: Sha256,
    certificate_bytes: usize,
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    pub(crate) spans: Spans,
    start: Instant,
    chunks: Vec<ChunkProof>,
    /// The receipt of each proved chunk's one verification, aligned with `chunks`.
    receipts: Vec<VerifiedChunk>,
    certificates: Vec<SnapshotCertificate>,
    digests: Vec<ChunkDigest>,
    cycles: usize,
    trace_s: f64,
    prove_s: f64,
    core_prove_s: f64,
    verify_s: f64,
    glue_s: f64,
    bytes: usize,
}

pub(crate) struct CudaStreamRequest<'a, 'b, 'o> {
    pub(crate) options: &'a Options,
    pub(crate) preprocessing: &'a ProverPreprocessing<WhirBits>,
    pub(crate) statement: &'a Statement,
    pub(crate) setup: &'a ChunkSetup<'a, 'b>,
    pub(crate) config: MemoryConfig,
    pub(crate) decode: DecodeMode,
    pub(crate) elf: Vec<u8>,
    pub(crate) input: Vec<u8>,
    pub(crate) process_start: Instant,
    pub(crate) output: &'a mut Output<'o>,
}

pub(crate) struct CudaStreamOutcome {
    pub(crate) summary: TraceSummary,
    pub(crate) counters: CutterCounters,
    pub(crate) telemetry: Value,
}

pub(crate) trait StreamDevice {
    fn check_options(&self, options: &Options) -> BenchResult<()>;
    fn prove_cuda(&self, request: CudaStreamRequest<'_, '_, '_>) -> BenchResult<CudaStreamOutcome>;
}

pub(super) fn run_with_device(device: &dyn StreamDevice) -> BenchResult<()> {
    let process_start = Instant::now();
    let options = Options::read()?;
    device.check_options(&options)?;
    if options.scoped_row {
        let row = scoped_block_row(&options)?;
        let policy = scoped_policy(&options);
        return run_options(options, process_start, &row, policy, device);
    }
    let row = if options.configuration.m() {
        let staged = options.family_protocol == "staged";
        if !staged && (options.family_protocol != "bitz" || options.log_T > 20) {
            return Err(DomainError::NotAdmitted.into());
        }
        let mode = if options.elf.is_empty() { 1 } else { 2 };
        if options.untrusted_advice {
            rows::continuation_advice_benchmark(options.configuration)?
        } else if staged && !options.configuration.xkeccak() {
            rows::fixture(options.configuration, 2)?
        } else {
            rows::fixture(options.configuration, mode)?
        }
    } else {
        let mode = if options.elf.is_empty() {
            ProgramMode::Public
        } else {
            ProgramMode::Committed
        };
        rows::fixture_for_scope(options.configuration, mode, ContinuationScope::TestChunks)?
    };
    run_options(
        options,
        process_start,
        &row,
        DescriptorPolicy::experimental(),
        device,
    )
}

fn scoped_block_row(options: &Options) -> BenchResult<RegistrationDescriptor> {
    if !options.untrusted_advice
        || !options.complete_staged()
        || options.guest != "jeth"
        || options.configuration != SCOPED_CONFIGURATION
        || !matches!(options.command.as_str(), "census" | "sample")
    {
        return Err(ScopedRowRequired.into());
    }
    Ok(rows::scoped_eth_block_for(
        options.configuration,
        options.suite,
    )?)
}

// keep: (a) the scoped stream selects and admits the pinned block row.
#[cfg(test)]
#[test]
fn scoped_row_selects_the_scoped_eth_block_descriptor() -> BenchResult<()> {
    let options = Options::parse(
        "--stream --complete --family-protocol staged --guest jeth --elf guest.elf --keccak --scoped-row --untrusted-advice --xbigint --xgf128 --zbc"
            .split_whitespace().map(str::to_owned).collect(),
    )?;
    let row = scoped_block_row(&options)?;
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
    let admitted = admission
        .continuation_advice_row(options.configuration)
        .ok_or("block row not admitted")?;
    assert_eq!(admitted.fields().configuration.mask(), 63);
    assert_eq!(admitted.digest(), row.digest());
    Ok(())
}

// keep: (a) opting into the scoped row requires protected advice and the full profile.
#[cfg(test)]
#[test]
fn scoped_row_rejects_a_stream_without_profile_63() -> BenchResult<()> {
    let common = "--stream --complete --family-protocol staged --guest jeth --elf guest.elf --keccak --scoped-row";
    let mask_51 = Options::parse(
        common
            .split_whitespace()
            .chain(["--untrusted-advice", "--xbigint"])
            .map(str::to_owned)
            .collect(),
    )?;
    assert_eq!(mask_51.configuration.mask(), 51);
    assert!(matches!(scoped_block_row(&mask_51), Err(error) if error.is::<ScopedRowRequired>()));
    assert!(
        matches!(Options::parse(common.split_whitespace().map(str::to_owned).collect()),
        Err(error) if error.is::<ScopedRowRequired>())
    );
    Ok(())
}

fn emit_scoped_pins(
    options: &Options,
    preprocessing: &ProverPreprocessing<WhirBits>,
    layout: &MemoryLayout,
    routing: &Routing,
) -> BenchResult<()> {
    let verifier = preprocessing.verifier();
    let base = verifier
        .registration()?
        .ok_or("missing scoped ETH block row")?;
    let node = rows::node()?;
    let key = verifier.key().ok_or("missing scoped ETH block key")?;
    let key_bytes = key.to_bytes();
    let role = |row: &RegistrationDescriptor| -> BenchResult<Value> {
        let fields = row.fields();
        Ok(json!({
            "mask": fields.configuration.mask(),
            "profile_word": fields.configuration.profile_word(),
            "continuation_scope": format!("{:?}", fields.continuation_scope),
            "scoped_digest": hex(&row.digest().0),
            "key_digest": null,
            "key_file_sha256": null,
        }))
    };
    let mut base = role(base)?;
    base["key_digest"] = json!(hex(key.digest()));
    base["key_file_sha256"] = json!(hex(&Sha256::digest(&key_bytes)));
    if options.command == "census" {
        if let Some(directory) = &options.directory {
            fs::create_dir_all(directory)?;
            fs::write(directory.join("program.key"), key_bytes)?;
        }
    }
    let effective_layout = json!({
        "advice_length": layout.max_untrusted_advice_size,
        "advice_start": layout.untrusted_advice_start,
        "heap_capacity": layout.heap_size,
        "output_size": layout.max_output_size,
        "output_start": layout.output_start,
        "ram_start": RAM_START_ADDRESS,
        "stack_canary_size": STACK_CANARY_SIZE,
        "stack_size": layout.stack_size,
    });
    emit(json!({
        "kind": "scoped_pins", "continuation_cap": routing.cap, "certificate_coverage": true,
        "capacity_policy": routing.policy_json(),
        "roles": {"base": base, "node": role(&node)?},
        "effective_layout_sha256": hex(&Sha256::digest(serde_json::to_vec(&effective_layout)?)),
        "effective_layout": effective_layout,
    }))
}

/// The inputs every chunk builder of one run shares, so that the measured
/// prover proves the same chunks.
pub(crate) struct ChunkSetup<'a, 'b> {
    pub(crate) log_t: TraceExponent,
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    statement: &'a Statement,
    ram_exponents: Option<&'a [u8]>,
    parameters: &'a ParameterSet,
    pub(crate) backend: &'a BinaryJoltBackend<F128>,
    advice: Option<&'b [u8]>,
    routing: &'b Routing,
}

impl<'a> ChunkSetup<'a, '_> {
    pub(crate) fn builder(&self) -> BenchResult<ChunkBuilder<'a, WhirBits>> {
        let builder = ChunkBuilder::new(
            self.preprocessing,
            self.statement,
            self.log_t,
            self.ram_exponents,
            self.parameters,
        )?;
        self.routing.builder(builder, self.advice)
    }

    fn prover(&self) -> BenchResult<ChunkProver<'a, WhirBits>> {
        Ok(self.builder()?.into_prover(self.backend))
    }
}

fn run_options(
    options: Options,
    process_start: Instant,
    row: &RegistrationDescriptor,
    policy: DescriptorPolicy,
    device: &dyn StreamDevice,
) -> BenchResult<()> {
    let admission = Admission::admit(policy, &row.encode())?;
    let routing = Routing::new(&options, row, admission.policy())?;
    let legacy = options.elf.is_empty();
    let jeth = options.guest == "jeth";
    if jeth
        && (legacy
            || options.scaled
            || (options.chunks.is_none() && !options.complete_staged())
            || options.input_bin.is_none()
            || options.expected_output.is_none()
            || !options.configuration.zicclsm())
    {
        return Err("jeth requires ELF, input-bin, expected-output, Zicclsm and either --chunks or staged --complete".into());
    }
    let decode = if jeth {
        DecodeMode::DataHoles
    } else {
        DecodeMode::Strict
    };
    let cap = if legacy {
        8
    } else if options.prefix && options.sample_chunks.is_some() && !options.window {
        4096
    } else {
        256
    };
    let range = if legacy { 1..=12 } else { 3..=26 };
    if !range.contains(&options.log_T)
        || options.threads == 0
        || options.scale == 0
        || options.chunks.is_some_and(|n| n == 0 || n > cap)
        || (legacy && (options.scaled || options.baseline.is_some()))
        || (options.baseline.is_some() && !options.complete && options.chunks.is_some())
    {
        return Err("invalid trace size, threads, scale, chunks or baseline mode".into());
    }
    let mut pool = ThreadPoolBuilder::new().num_threads(options.threads);
    if options.device == Device::Cuda {
        pool = pool.stack_size(16 << 20);
    }
    pool.build_global()?;
    let spans = Spans::default();
    let selected_cuts = match env::var("JOLT_CONTINUATION_PROVE_CUTS") {
        Ok(cuts) => {
            let cuts = cuts
                .split(',')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()?;
            if !options.complete_staged()
                || options.untrusted_advice
                || !cuts.is_sorted_by(|a, b| a < b)
                || options
                    .chunks
                    .zip(cuts.last())
                    .is_some_and(|(count, &last)| last >= count)
            {
                return Err("selected proofs require public-input --complete staged with increasing cut indices".into());
            }
            Some(cuts)
        }
        Err(VarError::NotPresent) => None,
        Err(error) => return Err(error.into()),
    };
    let resources = options.memory_spans.then(|| Resources::new(process_start));
    let resource_sampler = resources
        .as_ref()
        .map(Resources::start_sampling)
        .transpose()?;
    #[cfg(feature = "trace-timing")]
    let wall_timing = options
        .sample_chunks
        .as_ref()
        .map(|_| WallTiming::default());
    let subscriber = Registry::default()
        .with(spans.clone())
        .with(resources)
        .with(options.memory_spans.then_some(MemorySpans));
    #[cfg(feature = "nvtx")]
    let subscriber = subscriber.with(Nvtx);
    #[cfg(feature = "trace-timing")]
    let subscriber = subscriber.with(wall_timing.clone());
    let (chrome, _chrome_guard) = options
        .chrome_trace
        .as_ref()
        .map(|path| {
            ChromeLayerBuilder::new()
                .file(path)
                .include_args(true)
                .include_locations(false)
                .build()
        })
        .unzip();
    let subscriber = subscriber.with(chrome);
    #[cfg(feature = "continuation-heap")]
    let subscriber = subscriber.with(
        env::var_os("JOLT_CONTINUATION_HEAP")
            .map(|path| HeapSpans::new(path.as_ref(), selected_cuts.as_deref()))
            .transpose()?,
    );
    tracing::subscriber::set_global_default(subscriber)?;
    let measurement = AllocationMeasurement::begin();
    let mut expected = if jeth {
        let bytes = fs::read(
            options
                .expected_output
                .as_ref()
                .ok_or("missing expected output")?,
        )?;
        if bytes.len() != 72 {
            return Err("expected root/hash/gas must be 72 bytes".into());
        }
        bytes
    } else if legacy {
        (options
            .count
            .checked_mul(options.count.saturating_sub(1))
            .ok_or("input sum overflows")?
            / 2)
        .to_le_bytes()
        .to_vec()
    } else {
        options.expected()?
    };
    let elf = if legacy {
        include_bytes!("../../../tests/fixtures/real/input-loop.elf").to_vec()
    } else {
        fs::read(&options.elf)?
    };
    let memory = if jeth {
        let (mut memory, _) = block_memory(&elf)?;
        if options.untrusted_advice && memory.max_input_size != 0 {
            memory.max_untrusted_advice_size = std::mem::take(&mut memory.max_input_size);
        } else if !options.untrusted_advice && memory.max_untrusted_advice_size != 0 {
            memory.max_input_size = std::mem::take(&mut memory.max_untrusted_advice_size);
        }
        memory
    } else {
        MemoryConfig {
            max_input_size: if legacy {
                8
            } else if options.scaled {
                32
            } else {
                16
            },
            max_output_size: if legacy { 8 } else { 32 },
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: if legacy { 4096 } else { 65_536 },
            heap_size: if legacy { 4096 } else { 8_388_608 },
            program_size: None,
        }
    };
    if jeth {
        expected.resize(usize::try_from(memory.max_output_size)?, 0);
    }
    #[cfg(feature = "continuation-heap")]
    let static_setup = tracing::info_span!("continuation.static_setup").entered();
    let (preprocessing, config, protected) = if options.untrusted_advice {
        let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &elf,
            memory,
            decode,
            (),
            true,
            options.configuration,
            &admission,
        )?;
        (
            preprocessing,
            admitted.memory_config(),
            Some(admitted.protected_words().clone()),
        )
    } else {
        let mut program =
            preprocess_with_configuration(&elf, memory, decode, options.configuration)?;
        if options.configuration.ap() {
            program.bytecode = program.bytecode.with_continuations()?;
        }
        let machine = MachineConfig {
            program: if legacy {
                ProgramMode::Public
            } else {
                ProgramMode::Committed
            },
            ..MachineConfig::default()
        };
        let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
            program.bytecode,
            program.image,
            machine,
            (),
            &admission,
            program.entry_pc,
        )?;
        (preprocessing, program.memory_config, None)
    };
    #[cfg(feature = "continuation-heap")]
    drop(static_setup);
    let words = if legacy {
        vec![options.count]
    } else if options.scaled {
        vec![options.count, options.seed, options.scale]
    } else {
        vec![options.count, options.seed]
    };
    let input = if jeth {
        postcard::to_stdvec(&fs::read(
            options.input_bin.as_ref().ok_or("missing input")?,
        )?)?
    } else {
        words.into_iter().flat_map(u64::to_le_bytes).collect()
    };
    let (input, advice) = match protected {
        Some(protected) => (
            Vec::new(),
            Some(AdviceTrace {
                bytes: input,
                protected,
            }),
        ),
        None => (input, None),
    };
    let statement = Statement {
        continuation: None,
        device: JoltDevice {
            memory_layout: MemoryLayout::try_new(&config)?,
            inputs: input.clone(),
            outputs: expected,
            ..JoltDevice::default()
        },
    };
    let parameters = Default::default();
    let backend = BinaryJoltBackend::optimized();
    let setup = ChunkSetup {
        routing: &routing,
        log_t: TraceExponent::try_from(u64::from(options.log_T))?,
        preprocessing: &preprocessing,
        statement: &statement,
        ram_exponents: None,
        parameters: &parameters,
        backend: &backend,
        advice: advice.as_ref().map(|advice| advice.bytes.as_slice()),
    };
    if env::var_os("JOLT_SCOUT_PARITY").is_some() {
        return parity::compare(&setup, elf, decode, config, advice.as_ref());
    }
    if env::var_os("JOLT_WARM_SCOUT").is_some() {
        let (cutter, _) = setup.builder()?.into_scout_stages()?;
        producer::warm_scout(
            &elf,
            preprocessing.bytecode(),
            decode,
            advice.as_ref().map(|a| &a.protected),
            &cutter.record_domains()?,
        )?;
    }
    if options.scoped_row {
        emit_scoped_pins(
            &options,
            &preprocessing,
            &statement.device.memory_layout,
            &routing,
        )?;
    }
    if options.configuration.xkeccak() {
        #[cfg(not(feature = "trace-timing"))]
        return Err("Keccak streaming requires trace-timing".into());
        #[cfg(feature = "trace-timing")]
        if options.command == "census" || options.sample_chunks.is_some() {
            return KeccakRun {
                routing: &routing,
                options: &options,
                preprocessing: &preprocessing,
                statement,
                config,
                elf,
                spans,
                wall_timing,
                measurement,
            }
            .run(advice);
        }
    }
    let advice_bytes = setup.advice.map_or(0, <[u8]>::len);
    if let Some(path) = &options.directory {
        fs::create_dir(path)?;
    }
    let start = Instant::now();
    let mut host_chunks = 0;
    let mut host_trace_s = 0.0;
    let mut host_build_s = 0.0;
    let mut output = Output {
        options: &options,
        cap: match &selected_cuts {
            Some(_) => options.chunks.unwrap_or(u32::MAX as usize),
            None => options.chunks.filter(|_| options.complete).unwrap_or(cap),
        },
        chain: Sha256::new(),
        certificate_bytes: 0,
        preprocessing: &preprocessing,
        spans,
        start,
        chunks: Vec::new(),
        receipts: Vec::new(),
        certificates: Vec::new(),
        digests: Vec::new(),
        cycles: 0,
        trace_s: 0.0,
        prove_s: 0.0,
        core_prove_s: 0.0,
        verify_s: 0.0,
        glue_s: 0.0,
        bytes: 0,
    };
    let (summary, counters, advised_execution, cuda) = if options.device == Device::Cuda {
        if selected_cuts.is_some() {
            return Err(
                "CUDA continuation runs do not support JOLT_CONTINUATION_PROVE_CUTS".into(),
            );
        }
        let CudaStreamOutcome {
            summary,
            counters,
            telemetry,
        } = device.prove_cuda(CudaStreamRequest {
            options: &options,
            preprocessing: &preprocessing,
            statement: &statement,
            setup: &setup,
            config,
            decode,
            elf,
            input,
            process_start,
            output: &mut output,
        })?;
        (summary, counters, None, Some(telemetry))
    } else {
        let prover = setup.prover()?;
        let (builder, mut sealer) = prover.into_parts();
        let counters = builder.counters();
        let builder = match &selected_cuts {
            Some(cuts) => builder.admitting_cuts(cuts),
            None => builder,
        };
        // CPU pipeline clock starts after prover setup; CUDA keeps the pre-request start.
        output.start = Instant::now();
        emit(json!({"kind":"host_setup","setup_s":process_start.elapsed().as_secs_f64()}))?;
        let producer = Producer {
            options: &options,
            preprocessing: &preprocessing,
            statement: &statement,
            builder,
            spans: output.spans.clone(),
            config,
            decode,
            elf,
            input,
            advice,
            selected_cuts: selected_cuts.as_deref(),
        };
        let summary = handoff::run(
            move |send| producer.run(send),
            |prepared| -> BenchResult<()> {
                let PreparedChunk {
                    chunk,
                    spans,
                    trace_s,
                    cycles,
                } = match prepared {
                    PreparedCut::Assembled(chunk) => *chunk,
                    PreparedCut::Skipped { index, cycles, cut } => {
                        tracing::info_span!("continuation.skip")
                            .in_scope(|| sealer.skip_planned(*cut))?;
                        return emit(json!({"kind":"unproved_cut","index":index,"cycles":cycles}));
                    }
                };
                let index = chunk
                    .statement()
                    .continuation
                    .as_ref()
                    .map_or(0, Continuation::index) as usize;
                let _consume = tracing::info_span!("continuation.consume", chunk = index).entered();
                if options.command == "witness" {
                    let build_s = spans
                        .iter()
                        .filter(|(k, _)| k.ends_with(":continuation.chunk"))
                        .map(|(_, v)| v)
                        .sum::<f64>();
                    emit(
                        json!({"kind":"host_chunk","index":host_chunks,"cycles":cycles,
                                "trace_s":trace_s,"host_build_s":build_s,"spans":spans,
                                "peak_rss_bytes":peak_rss()?,"peak_requested_bytes":CountingAllocator::peak_bytes()}),
                    )?;
                    host_chunks += 1;
                    host_trace_s += trace_s;
                    host_build_s += build_s;
                    return Ok(());
                }
                if index >= output.cap {
                    return Err(
                        "execution exceeds requested chunk count; reduce input scale".into(),
                    );
                }
                if options.memory_spans {
                    resources::record_cycles(index, cycles, chunk.witness())?;
                }
                let started = Instant::now();
                let proof = sealer.prove_cpu_stream(chunk)?;
                let prepared = output.prepared_metrics(spans, trace_s, started, None)?;
                output.record(proof, cycles, prepared, sealer.advised_execution())
            },
        )?;
        let advised_execution = sealer.advised_execution().cloned();
        (summary, counters, advised_execution, None)
    };
    drop(resource_sampler);
    let cutter = routing.report(&counters, advice_bytes)?;
    let real_cycles = summary.cycles;
    let stopped = summary.stopped;
    if options.command == "census" {
        let (stats, peak) = measurement.finish_with_peak();
        let mut row = json!({"kind":"census","parallel_trace":options.trace_parallel,
            "peak_requested_bytes":peak,"final_requested_bytes":stats.final_bytes,
            "guest":options.guest,"count":options.count,"input_scale":options.scale,
            "cycles":real_cycles,"trace_s":output.start.elapsed().as_secs_f64(),
            "peak_rss_bytes":peak_rss()?,"output_checked":true});
        if options.symbol_census {
            if let Some(fields) = row.as_object_mut() {
                let _ = fields.insert("symbol_census".to_owned(), summary.symbol_census);
            }
        }
        row["cutter"] = cutter;
        row["capacity_policy"] = routing.policy_json();
        return emit(row);
    }
    if options.command == "witness" {
        if options.chunks.is_some_and(|n| n != host_chunks) {
            return Err("execution does not fill requested host chunks".into());
        }
        return emit(
            json!({"kind":"host_total","chunks":host_chunks,"cycles":real_cycles,
            "trace_s":host_trace_s,"host_build_s":host_build_s,"producer_wait_s":summary.wait_s,
            "output_checked":!stopped,"wall_s":process_start.elapsed().as_secs_f64(),
            "peak_rss_bytes":peak_rss()?}),
        );
    }
    let chunks = output.chunks.len();
    let expected_chunks = selected_cuts.as_ref().map(Vec::len).or(options.chunks);
    if expected_chunks.is_some_and(|n| n != chunks) {
        return Err("execution does not fill requested chunks; increase input scale".into());
    }
    if jeth && !stopped {
        if let Some(path) = &options.directory {
            // The trace has checked these public outputs including the terminal phase word.
            fs::write(path.join("output.bin"), &statement.device.outputs[..72])?;
        }
    }
    let (chunk_cap, policy) = if options.untrusted_advice {
        (routing.cap, AdvicePolicy::Require)
    } else {
        (chunks as u32, AdvicePolicy::Forbid)
    };
    let join_time = (!stopped && selected_cuts.is_none())
        .then(|| output.finish_execution(statement, chunk_cap, policy, advised_execution.as_ref()))
        .transpose()?;
    let join_s = join_time.unwrap_or(0.0);
    let baseline: Option<f64> = options
        .baseline
        .as_deref()
        .map(|path| -> BenchResult<f64> {
            let text = fs::read_to_string(path)?;
            let row: Value = text
                .lines()
                .filter_map(|line| serde_json::from_str::<Value>(line).ok())
                .find(|r| r["kind"] == "single")
                .ok_or("missing single proof baseline")?;
            if row["guest"] != options.guest
                || row["log_T"] != options.log_T
                || row["configuration"] != options.configuration.to_string()
            {
                return Err("baseline guest/configuration/log_T differs".into());
            }
            let seconds = row["proof_s"]
                .as_f64()
                .filter(|s| s.is_finite() && *s > 0.0)
                .ok_or("invalid baseline duration")?;
            Ok(output.prove_s / chunks as f64 / seconds)
        })
        .transpose()?;
    let chain = std::mem::replace(&mut output.chain, Sha256::new());
    let sha256 = hex(&chain.finalize());
    if let Some(path) = &options.proof_digests {
        output.write_proof_digests(path, &sha256)?;
    }
    let (stats, peak) = measurement.finish_with_peak();
    let mut receipt = json!({"producer_wait_s":summary.wait_s,"parallel_trace":options.trace_parallel,"kind":"total","output_checked":!stopped,"certificate_links_verified":output.certificates.len(),"complete":join_time.is_some(),"sha256":sha256,"peak_requested_bytes":peak,"final_requested_bytes":stats.final_bytes,"certificate_bytes":output.certificate_bytes,"guest":options.guest,"configuration":options.configuration.to_string(),"count":options.count,"input_scale":options.scale,"log_T":options.log_T,"chunks":output.chunks.len(),"cycles":output.cycles,"traced_cycles":real_cycles,"padded_cycles":chunks * (1_usize << options.log_T),"trace_s":output.trace_s,"prove_s":output.prove_s,"per_chunk_prove_s":output.prove_s/chunks as f64,"core_prove_s":output.core_prove_s,"per_chunk_core_prove_s":output.core_prove_s/chunks as f64,"verify_s":output.verify_s+join_s,"join_verify_s":join_s,"peak_rss_bytes":peak_rss()?,"proof_bytes":output.bytes,"glue_s":output.glue_s,"glue_share":output.glue_s/output.prove_s,"single_proof_ratio":baseline,"process_s":process_start.elapsed().as_secs_f64(),"wall_s":output.start.elapsed().as_secs_f64(),"verified":join_time.is_some(),"join_verified":join_time.is_some()});
    if let Some(telemetry) = cuda {
        receipt["device"] = json!("cuda");
        receipt["cuda"] = telemetry;
    }
    if let Some(common) = advised_execution.filter(|_| join_time.is_some()) {
        let final_chunk = output.chunks.last().ok_or("missing advised chunk")?;
        let device = &final_chunk.statement.device;
        let block_hash = device.outputs.get(32..64).ok_or("missing block hash")?;
        receipt["block_hash"] = json!(hex(block_hash));
        receipt["output_sha256"] = json!(hex(&Sha256::digest(&device.outputs)));
        receipt["public_input_bytes"] = json!(device.inputs.len());
        receipt["advice_bytes"] = json!(common.identity().region().byte_length());
        receipt["advice_root"] = json!(hex(&common.identity().commitment().root));
        receipt["advised_execution_digest"] = json!(hex(common.digest()));
        receipt["advised_chunk_cap"] = json!(common.n_max());
        receipt["panic"] = json!(0);
        if options.scoped_row {
            receipt["output_hex"] = json!(hex(&device.outputs));
            receipt["terminal_next_pc"] = json!(inspect(
                &final_chunk.proof,
                preprocessing.verifier(),
                &final_chunk.statement
            )?
            .final_pc());
        }
        receipt["termination"] = json!(1);
    }
    receipt["capacity_policy"] = routing.policy_json();
    receipt["cutter"] = cutter;
    receipt["certificate_coverage"] = json!(options.scoped_row);
    receipt["continuation_cap"] = json!(options.untrusted_advice.then_some(routing.cap));
    emit(receipt)
}
