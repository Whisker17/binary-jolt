use std::{
    fs::{self, File},
    io::Write,
    num::NonZeroUsize,
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Component, Path, PathBuf},
    thread::{self, available_parallelism, Builder},
    time::{Duration, Instant},
};

use binary_jolt_arith::{bytecode::Mode, integer::MOpcode, Bytecode, BytecodeRow, MemoryCall};
use binary_jolt_isa::{DecodeMode, PortAccess, PortCall};
use blake3::{Hash, Hasher, OUT_LEN};
use common::{jolt_device::MemoryConfig, protected_words::ProtectedWords};
use jolt_program::execution::JoltProgram;

use crate::BinaryJoltProgram;

use super::{
    super::{
        create_temp_dir,
        generate::BASE_REGION_SHIFT,
        release::{compiler_identity, open_binary, package, release_key},
        CompileTimings, Optimization, TranspileError, TranspiledProgram,
    },
    segment_cache::{current_euid, is_safe_cached_library, GENERATOR_FINGERPRINT},
    NativeBasePlan, NativeBaseProgram,
};

/// A compact-capture artifact. Store the authenticated bytes under the key.
pub struct NativeBaseBinary {
    pub key: [u8; OUT_LEN],
    pub bytes: Vec<u8>,
    pub timings: CompileTimings,
}

pub struct NativeBasePreload {
    pub translation: CompileTimings,
    pub memory: Duration,
}

impl<'a> NativeBaseProgram<'a> {
    pub(in crate::transpile) fn compile_node(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: &'a Bytecode,
        protected_words: Option<ProtectedWords>,
        artifact: Option<&NodeArtifact>,
    ) -> Result<Self, TranspileError> {
        let Some(artifact) = artifact else {
            return Self::compile(program, mode, bytecode, protected_words);
        };
        let plan = NativeBasePlan::Registered(bytecode);
        if let Some(bytes) = artifact.read() {
            if let Ok(native) = TranspiledProgram::prepare_base_packet_kernel(
                program,
                mode,
                plan,
                protected_words.clone(),
                Some(&bytes),
                false,
                &[],
            ) {
                return Ok(Self::new(native, plan));
            }
        }
        let mut native = TranspiledProgram::prepare_base_packet_kernel(
            program,
            mode,
            plan,
            protected_words,
            None,
            true,
            &[],
        )?;
        let _ = artifact.store(&native);
        native.library.directory = None;
        Ok(Self::new(native, plan))
    }

    pub(in crate::transpile) fn timings(&self) -> CompileTimings {
        self.native.timings()
    }

    /// Identifies the unprofiled artifact that this compiler would build.
    pub fn binary_key(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
    ) -> Result<[u8; OUT_LEN], TranspileError> {
        Ok(BaseKey::new(program, mode, bytecode).for_build(&[])?.0)
    }

    /// Builds a compact-capture artifact for the release builder's CPU.
    pub fn compile_binary(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
    ) -> Result<NativeBaseBinary, TranspileError> {
        Self::compile_profiled_binary(program, mode, bytecode, &[])
    }

    /// Builds a release artifact optimized at the guest PCs supplied by an
    /// offline execution profile. The profile selects code generation only.
    /// Use the same bytecode and authenticated artifacts as for `preload`.
    pub fn compile_profiled_binary(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
        hot_pcs: &[u64],
    ) -> Result<NativeBaseBinary, TranspileError> {
        let mut hot_regions: Vec<_> = hot_pcs.iter().map(|pc| pc >> BASE_REGION_SHIFT).collect();
        hot_regions.sort_unstable();
        hot_regions.dedup();
        let plan = bytecode.into();
        let (key, compiler) = BaseKey::new(program, mode, plan).for_build(&hot_regions)?;
        let native = TranspiledProgram::prepare_base_packet_kernel(
            program,
            mode,
            plan,
            None,
            None,
            true,
            &hot_regions,
        )?;
        Ok(NativeBaseBinary {
            key,
            bytes: package(&native, &key, compiler)?,
            timings: native.timings(),
        })
    }

    /// Loads a compact-capture artifact and prepares its RAM template without
    /// invoking a compiler. Keep the returned producer for subsequent blocks.
    ///
    /// # Safety
    /// The caller must authenticate these exact bytes as the output of a trusted
    /// compiler for this ELF, decode mode, bytecode, generator and host ABI,
    /// including compatibility with the current CPU. A native shared object can
    /// run arbitrary host code during loading.
    pub unsafe fn preload(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
        memory_config: MemoryConfig,
        protected_words: Option<ProtectedWords>,
        bytes: &[u8],
    ) -> Result<(Self, NativeBasePreload), TranspileError> {
        let plan = bytecode.into();
        let key = BaseKey::new(program, mode, plan);
        let binary = open_binary(bytes, |compiler| key.with_compiler(compiler))?;
        let native = TranspiledProgram::prepare_base_packet_kernel(
            program,
            mode,
            plan,
            protected_words,
            Some(binary),
            false,
            &[],
        )?;
        let started = Instant::now();
        native
            .loaded
            .preload(program, memory_config, &native.memory_init)?;
        let timings = NativeBasePreload {
            translation: native.timings(),
            memory: started.elapsed(),
        };
        Ok((Self::new(native, plan), timings))
    }
}

pub(in crate::transpile) struct NodeArtifact {
    key: Hash,
    path: PathBuf,
}

impl NodeArtifact {
    pub(in crate::transpile) fn in_dir(
        root: &Path,
        base: BaseKey,
        protected: Hash,
    ) -> Option<Self> {
        if !trusted_node_dir(root) {
            return None;
        }
        let compiler = base_compiler_identity(&[]).ok()?;
        let key = base.for_domain(
            b"jolt-sharded-node-disk-v1\0",
            Hasher::new()
                .update(compiler.as_bytes())
                .update(protected.as_bytes())
                .update(GENERATOR_FINGERPRINT.as_bytes())
                .update(include_bytes!("../../transpile.rs"))
                .update(include_bytes!("native.rs"))
                .update(include_bytes!("execution.rs"))
                .finalize()
                .as_bytes(),
            Optimization::O0,
        );
        Some(Self {
            key,
            path: root.join(format!("node-{}.bin", key.to_hex())),
        })
    }

    // Trust comes from the directory. The checksum detects corruption and
    // misplaced files. Only the checked bytes go into the private loader copy.
    fn read(&self) -> Option<Vec<u8>> {
        if !is_safe_cached_library(&self.path) {
            return None;
        }
        let mut bytes = fs::read(&self.path).ok()?;
        let len = bytes.len().checked_sub(OUT_LEN)?;
        let (binary, checksum) = bytes.split_at(len);
        let expected = blake3::keyed_hash(self.key.as_bytes(), binary);
        if binary.is_empty() || expected.as_bytes() != checksum {
            return None;
        }
        bytes.truncate(len);
        Some(bytes)
    }

    fn store(&self, native: &TranspiledProgram) -> Result<(), TranspileError> {
        let root = self.path.parent().ok_or(TranspileError::Identity)?;
        let dir = create_temp_dir(root, ".jolt-node")?;
        let path = dir.0.join("artifact");
        let binary = native.execution_binary()?;
        let mut file = File::options()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        file.write_all(&binary)?;
        file.write_all(blake3::keyed_hash(self.key.as_bytes(), &binary).as_bytes())?;
        fs::rename(path, &self.path)?;
        Ok(())
    }
}

fn trusted_node_dir(root: &Path) -> bool {
    if !root.is_absolute() || root.components().any(|part| part == Component::ParentDir) {
        return false;
    }
    let uid = current_euid();
    let mut path = PathBuf::new();
    root.components().all(|part| {
        path.push(part);
        let Ok(meta) = fs::symlink_metadata(&path) else {
            return false;
        };
        if !meta.is_dir() {
            return false;
        }
        if path == root {
            return meta.uid() == uid && meta.mode().trailing_zeros() >= 6;
        }
        (meta.uid() == uid || meta.uid() == 0)
            && (meta.mode() & 0o022 == 0 || meta.mode() & 0o1000 != 0)
    })
}

// Hasher::update mutates the hasher and returns it for chaining.
#[expect(unused_results)]
fn base_compiler_identity(hot_regions: &[u64]) -> Result<Hash, TranspileError> {
    let mut identity = Hasher::new();
    for level in [Optimization::O0, Optimization::O1] {
        identity.update(compiler_identity(level)?.as_bytes());
    }
    for region in hot_regions {
        identity.update(&region.to_le_bytes());
    }
    Ok(identity.finalize())
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::transpile) struct BaseKey {
    pub(super) image: Hash,
    pub(super) plan: Hash,
}

impl BaseKey {
    pub(in crate::transpile) fn new<'a>(
        program: &JoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
    ) -> Self {
        Self {
            image: blake3::hash(program.elf_bytes()),
            plan: Self::plan_hash(mode, bytecode),
        }
    }

    pub(in crate::transpile) fn for_binary_program<'a>(
        program: &BinaryJoltProgram,
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
    ) -> Self {
        // Hash the plan first so any background ELF hash finishes before we read it.
        let plan = Self::plan_hash(mode, bytecode);
        Self {
            image: program.elf_hash(),
            plan,
        }
    }

    fn plan_hash<'a>(mode: DecodeMode, bytecode: impl Into<NativeBasePlan<'a>>) -> Hash {
        const PAR_MIN_ROWS: usize = 65_536;
        let bytecode = bytecode.into();
        let workers = if bytecode.decoded_rows().len() >= PAR_MIN_ROWS {
            available_parallelism().map_or(1, NonZeroUsize::get).min(8)
        } else {
            1
        };
        Self::plan_hash_with_workers(mode, bytecode, workers)
    }

    // Hasher::update mutates the hasher and returns it for chaining.
    #[expect(unused_results)]
    pub(in crate::transpile) fn plan_hash_with_workers<'a>(
        mode: DecodeMode,
        bytecode: impl Into<NativeBasePlan<'a>>,
        workers: usize,
    ) -> Hash {
        let bytecode = bytecode.into();
        let mut plan = Hasher::new();
        let decode = match mode {
            DecodeMode::Strict => 0,
            DecodeMode::DataHoles => 1,
        };
        plan.update(&[decode, bytecode.configuration().mask() as u8]);
        plan.update(&bytecode.pc_base().to_le_bytes());
        plan.update(&bytecode.lowest_address().to_le_bytes());
        const ROW_BYTES: usize = 20;
        let rows = bytecode.decoded_rows();
        let pack_row = |dst: &mut [u8], row: &BytecodeRow| {
            let mode = match row.mode {
                Some(Mode::Gf(flavour)) => [1, flavour],
                Some(Mode::Cl(flavour)) => [2, flavour],
                Some(mode) => [3, MOpcode::from_mode(mode).map_or(u8::MAX, |op| op as u8)],
                None => [0, 0],
            };
            let call = match row.call {
                Some(MemoryCall::Keccak(flavour)) => [1, flavour as u8],
                Some(MemoryCall::Bigint(flavour)) => [2, flavour.index()],
                None => [0, 0],
            };
            dst[..2].copy_from_slice(&mode);
            dst[2..4].copy_from_slice(&call);
            dst[4..12].copy_from_slice(&row.pc_plus_imm.to_le_bytes());
            dst[12..20].copy_from_slice(&row.pc.to_le_bytes());
        };
        let mut packed_parallel = false;
        if workers > 1 && !rows.is_empty() {
            let mut packed = vec![0_u8; rows.len() * ROW_BYTES];
            let chunk_rows = rows.len().div_ceil(workers);
            // Pack with scoped OS threads rather than the global Rayon pool so a
            // synchronously joined native-loader thread cannot deadlock Rayon workers.
            let completed = thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                let mut spawn_failed = false;
                for (out_chunk, row_chunk) in packed
                    .chunks_mut(chunk_rows * ROW_BYTES)
                    .zip(rows.chunks(chunk_rows))
                {
                    if let Ok(handle) = Builder::new().spawn_scoped(s, move || {
                        let (out_rows, _) = out_chunk.as_chunks_mut::<ROW_BYTES>();
                        for (row, dst) in row_chunk.iter().zip(out_rows) {
                            pack_row(dst, row);
                        }
                    }) {
                        handles.push(handle);
                    } else {
                        spawn_failed = true;
                        break;
                    }
                }
                let mut ok = !spawn_failed;
                for handle in handles {
                    if let Err(payload) = handle.join() {
                        crate::dispose_panic_payload(payload);
                        crate::record_worker_panic(
                            "native key preparation packing worker panicked",
                        );
                        ok = false;
                    }
                }
                ok
            });
            if completed {
                plan.update(&packed);
                packed_parallel = true;
            }
        }
        if !packed_parallel {
            const BATCH_BYTES: usize = ROW_BYTES * 819;
            let mut buf = [0_u8; BATCH_BYTES];
            let mut len = 0_usize;
            for row in rows {
                pack_row(&mut buf[len..len + ROW_BYTES], row);
                len += ROW_BYTES;
                if len == BATCH_BYTES {
                    plan.update(&buf);
                    len = 0;
                }
            }
            if len != 0 {
                plan.update(&buf[..len]);
            }
        }
        if bytecode.is_fixture() {
            plan.update(b"jolt-native-port-calls-v1\0");
            let (rs1, rs2, rd) = PortCall::ROW_OPERANDS;
            plan.update(&[rs1, rs2, rd]);
            for row in bytecode
                .decoded_rows()
                .iter()
                .filter(|row| row.call.is_some())
            {
                plan.update(&row.imm.to_le_bytes());
                if let Some(call) = PortCall::from_advice_code(row.imm as u32) {
                    for port in call.ports() {
                        let access = match port.access {
                            PortAccess::Read(words) => [0, words as u8, 0],
                            PortAccess::Write(words) => [1, words as u8, 0],
                            PortAccess::ReadWrite(read, write) => [2, read as u8, write as u8],
                        };
                        plan.update(&[port.base_register]);
                        plan.update(&access);
                        for value in [port.ram_first_word, port.record_first_word, port.words] {
                            plan.update(&(value as u64).to_le_bytes());
                        }
                    }
                }
            }
        }
        plan.finalize()
    }

    fn for_build(&self, hot_regions: &[u64]) -> Result<([u8; OUT_LEN], Hash), TranspileError> {
        let compiler = base_compiler_identity(hot_regions)?;
        Ok((
            *self.with_compiler(compiler.as_bytes()).as_bytes(),
            compiler,
        ))
    }

    pub(in crate::transpile) fn with_compiler(&self, compiler: &[u8]) -> Hash {
        self.for_domain(b"jolt-native-base-release-v1\0", compiler, Optimization::O0)
    }

    pub(in crate::transpile) fn for_domain(
        &self,
        domain: &[u8],
        compiler: &[u8],
        optimization: Optimization,
    ) -> Hash {
        release_key(domain, self.image, self.plan, compiler, optimization)
    }
}
