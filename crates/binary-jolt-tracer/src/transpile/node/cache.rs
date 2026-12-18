use binary_jolt_isa::Stride;
use std::{
    collections::HashMap,
    hash::Hash as HashKey,
    sync::{Arc, LazyLock, RwLock},
    time::{Duration, Instant},
};

use binary_jolt_arith::{integer::MOpcode, Bytecode, Mode};
use binary_jolt_isa::DecodeMode;
use blake3::{Hash, Hasher, OUT_LEN};
use common::{jolt_device::MemoryConfig, protected_words::ProtectedWords};

use crate::BinaryJoltProgram;

use super::super::{
    release::{compiler_identity, open_binary, package, release_key},
    CaptureAbi, CaptureBuild, CompileTimings, Optimization, PrebuiltBinary, TranspileError,
    TranspiledProgram,
};
use super::{
    sharded::compile_sharded_cached, NativeNodeProgram, NativeNodeRequest, NodeKernel,
    NO_TRANSLATION,
};
use crate::source_trace::SourceTracerBackend;

/// A compiled node image for packaging in an authenticated release. Store
/// `bytes` under `key` and preload it once per process before proving blocks.
pub struct NativeNodeBinary {
    pub key: [u8; OUT_LEN],
    pub bytes: Vec<u8>,
    pub timings: CompileTimings,
}

/// Compiles the requested image once for the release builder's native target.
pub fn compile_node_binary(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
) -> Result<NativeNodeBinary, TranspileError> {
    let key = NodeKey::checked(program, bytecode, decode)?;
    let compiler = compiler_identity(Optimization::O3)?;
    let key = *key.release_key(compiler.as_bytes()).as_bytes();
    let native = prepare_binary(program, bytecode, decode, None, true, Optimization::O3)?;
    let bytes = package(&native, &key, compiler)?;
    Ok(NativeNodeBinary {
        key,
        bytes,
        timings: native.timings(),
    })
}

/// Installs the authenticated release artifact in the same process cache used
/// by `execute_node` and `execute_fresh_node`. This does not invoke the compiler.
/// If the matching translation is already in memory, its timings are zero.
///
/// # Safety
///
/// The caller must authenticate these exact bytes as the output of a trusted
/// compiler for this image, bytecode, decode mode, generated code and host ABI,
/// including compatibility with this CPU. The release key checks request identity.
/// A native shared object can execute arbitrary host code at load time.
pub unsafe fn preload_node_binary(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
    bytes: &[u8],
) -> Result<CompileTimings, TranspileError> {
    // SAFETY: the caller authenticates the supplied native artifact.
    unsafe { preload_node(program, bytecode, decode, bytes) }.map(|(_, timings)| timings)
}

pub struct NativeNodePreload {
    pub translation: CompileTimings,
    pub memory: Duration,
}

/// Loads an authenticated node artifact and prepares the RAM template for the
/// requested memory configuration before the first proof arrives.
///
/// # Safety
///
/// The bytes must meet the authenticated artifact and CPU compatibility
/// requirements of [`preload_node_binary`].
pub unsafe fn preload_node_binary_with_memory(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
    memory_config: MemoryConfig,
    bytes: &[u8],
) -> Result<NativeNodePreload, TranspileError> {
    // SAFETY: the caller authenticates the supplied native artifact.
    let (native, translation) = unsafe { preload_node(program, bytecode, decode, bytes) }?;
    let started = Instant::now();
    native
        .loaded
        .preload(program, memory_config, &native.memory_init)?;
    Ok(NativeNodePreload {
        translation,
        memory: started.elapsed(),
    })
}

impl NativeNodeProgram {
    /// Compiles or reuses the process-cached sharded native translation for this node image.
    /// Set `BINARY_JOLT_NODE_CACHE_DIR` to an existing absolute, private directory
    /// to reuse compiled code across processes. Trust its contents as executable
    /// code. A missing or unusable cache falls back to local compilation.
    pub fn compile_cached(
        program: Arc<BinaryJoltProgram>,
        bytecode: &Bytecode,
        decode: DecodeMode,
        protected_words: Option<ProtectedWords>,
    ) -> Result<Self, TranspileError> {
        let kernel = compile_sharded_cached(&program, bytecode, decode, protected_words)?;
        Ok(Self {
            program,
            kernel: NodeKernel::Sharded(kernel),
        })
    }

    /// Loads an authenticated node artifact and warms its RAM template.
    ///
    /// # Safety
    /// The bytes must meet the authentication and CPU compatibility
    /// requirements of [`preload_node_binary`].
    pub unsafe fn preload(
        program: Arc<BinaryJoltProgram>,
        bytecode: &Bytecode,
        decode: DecodeMode,
        memory_config: MemoryConfig,
        bytes: &[u8],
    ) -> Result<Self, TranspileError> {
        let (_, binary) = open_node_release(&program, bytecode, decode, bytes)?;
        let native = prepare_binary(
            &program,
            bytecode,
            decode,
            Some(binary),
            false,
            Optimization::O3,
        )?;
        native
            .loaded
            .preload(&program, memory_config, &native.memory_init)?;
        Ok(Self {
            program,
            kernel: NodeKernel::Preloaded {
                native: Arc::new(native),
                allow_misaligned: bytecode.configuration().zicclsm(),
            },
        })
    }
}

fn open_node_release<'a>(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
    bytes: &'a [u8],
) -> Result<(NodeKey, &'a [u8]), TranspileError> {
    let key = NodeKey::checked(program, bytecode, decode)?;
    let binary = open_binary(bytes, |compiler| key.release_key(compiler))?;
    Ok((key, binary))
}

unsafe fn preload_node(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
    bytes: &[u8],
) -> Result<(Arc<TranspiledProgram>, CompileTimings), TranspileError> {
    let started = Instant::now();
    let (key, binary) = open_node_release(program, bytecode, decode, bytes)?;
    let (native, timings, _) = NODES.get_or_load(key, started, || {
        prepare_binary(
            program,
            bytecode,
            decode,
            Some(binary),
            false,
            Optimization::O3,
        )
    })?;
    Ok((native, timings))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct NodeKey {
    image: Hash,
    plan: Hash,
}

static NODES: LazyLock<TranslationCache<NodeKey>> = LazyLock::new(TranslationCache::new);

impl NodeKey {
    // Hasher::update mutates the hasher and returns it for chaining.
    #[expect(unused_results)]
    fn checked(
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        decode: DecodeMode,
    ) -> Result<Self, TranspileError> {
        let configuration = bytecode.configuration();
        if program.profile() != configuration.source_profile() {
            return Err(TranspileError::Identity);
        }
        let mut plan = Hasher::new();
        let mode = match decode {
            DecodeMode::Strict => 0,
            DecodeMode::DataHoles => 1,
        };
        plan.update(&[mode, configuration.mask() as u8]);
        for row in bytecode.decoded_rows() {
            let tag = match row.mode {
                Some(Mode::Gf(_)) if Stride::FULL.is_text_pc(row.pc) => 0,
                Some(mode) => match MOpcode::from_mode(mode) {
                    Some(opcode) => 1 + opcode as u8,
                    None => continue,
                },
                None if row.call.is_some() => 0xfe,
                None => continue,
            };
            plan.update(&[tag]);
            plan.update(&row.pc.to_le_bytes());
            plan.update(&row.pc_plus_imm.to_le_bytes());
        }
        Ok(Self {
            image: blake3::hash(program.elf_bytes()),
            plan: plan.finalize(),
        })
    }

    fn release_key(self, compiler: &[u8]) -> Hash {
        release_key(
            b"jolt-native-node-release-v1\0",
            self.image,
            self.plan,
            compiler,
            Optimization::O3,
        )
    }
}

pub(in crate::transpile) struct TranslationCache<K>(RwLock<HashMap<K, Arc<TranspiledProgram>>>);

impl<K: Eq + HashKey> TranslationCache<K> {
    pub(in crate::transpile) fn new() -> Self {
        Self(RwLock::new(HashMap::new()))
    }

    pub(in crate::transpile) fn has_entries(&self) -> bool {
        self.0.try_read().is_ok_and(|cache| !cache.is_empty())
    }

    pub(in crate::transpile) fn lookup(&self, key: &K) -> Option<Arc<TranspiledProgram>> {
        self.0.try_read().ok()?.get(key).cloned()
    }

    pub(in crate::transpile) fn get_or_load(
        &self,
        key: K,
        started: Instant,
        load: impl FnOnce() -> Result<TranspiledProgram, TranspileError>,
    ) -> Result<(Arc<TranspiledProgram>, CompileTimings, Duration), TranspileError> {
        if let Some(native) = self.lookup(&key) {
            return Ok((native, NO_TRANSLATION, started.elapsed()));
        }
        // A Rayon worker needed by load() may itself be warming this key.
        let lookup = started.elapsed();
        let loaded = load();
        let mut cache = self.0.write().map_err(|_| TranspileError::Producer)?;
        if let Some(native) = cache.get(&key) {
            return Ok((Arc::clone(native), NO_TRANSLATION, lookup));
        }
        let native = Arc::new(loaded?);
        let timings = native.timings();
        let _ = cache.insert(key, Arc::clone(&native));
        Ok((native, timings, lookup))
    }
}

pub(super) fn prepare_node_cached(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
) -> Result<(Arc<TranspiledProgram>, CompileTimings, Duration), TranspileError> {
    let started = Instant::now();
    let key = NodeKey::checked(program, bytecode, decode)?;
    let (native, translation, lookup) = NODES.get_or_load(key, started, || {
        prepare_binary(program, bytecode, decode, None, false, Optimization::O3)
    })?;
    native.check_program_identity(program)?;
    Ok((native, translation, lookup))
}

pub(super) fn prepare_node(
    program: &BinaryJoltProgram,
    request: &NativeNodeRequest<'_>,
) -> Result<(Arc<TranspiledProgram>, CompileTimings, Duration), TranspileError> {
    prepare_node_cached(program, request.bytecode, request.decode)
}

fn prepare_binary(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
    binary: Option<&[u8]>,
    retain_binary: bool,
    optimization: Optimization,
) -> Result<TranspiledProgram, TranspileError> {
    let backend = SourceTracerBackend::for_bytecode(bytecode, decode);
    TranspiledProgram::compile_inner(
        program,
        decode,
        None,
        Some(&backend),
        None,
        binary.map(PrebuiltBinary::Bytes),
        Some(CaptureBuild {
            abi: CaptureAbi::Node(bytecode),
            optimization,
            native_tuning: true,
            retain_binary,
            hot_regions: &[],
            persist_to: None,
        }),
    )
}

// keep: (b) a loader must release the cache before scheduling work on a contending worker.
#[test]
fn segment_cache_warmup_on_single_rayon_worker() {
    use rayon::ThreadPoolBuilder;
    use std::{sync::mpsc, thread};

    let (done, completion) = mpsc::channel();
    let loader = thread::spawn(move || {
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let cache = TranslationCache::new();
        let result = cache.get_or_load((), Instant::now(), || {
            pool.install(|| {
                let (nested, ()) = rayon::join(
                    || cache.get_or_load((), Instant::now(), || Err(TranspileError::Identity)),
                    || (),
                );
                assert!(matches!(nested, Err(TranspileError::Identity)));
            });
            Err(TranspileError::Producer)
        });
        assert!(matches!(result, Err(TranspileError::Producer)));
        done.send(()).unwrap();
    });
    completion.recv_timeout(Duration::from_secs(10)).unwrap();
    loader.join().unwrap();
}
