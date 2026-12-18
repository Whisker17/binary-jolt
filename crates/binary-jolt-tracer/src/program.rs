use std::{
    fmt::{Debug, Formatter, Result as FmtResult},
    mem,
    ops::Deref,
    sync::{Arc, OnceLock},
};
#[cfg(feature = "transpile-experimental")]
use std::{
    sync::{Mutex, PoisonError},
    thread::{self, Builder, JoinHandle},
};

use binary_jolt_isa::{
    decode_elf_instructions_with_mode, DecodeMode, LegacyBinaryJoltProfile, Profile,
};
#[cfg(feature = "transpile-experimental")]
use blake3::Hash;
use jolt_program::{execution::JoltProgram, image::Rv64ProgramImage};
use jolt_riscv::{JoltInstructionRow, SourceInstruction};
use thiserror::Error;

#[cfg(feature = "transpile-experimental")]
use crate::{
    source_trace::{prebuild_panic_message, PrebuiltSource, SourceProgram},
    WorkerPanicContext,
};

#[derive(Debug, Error)]
#[error("Jolt program profile does not match the selected Binary Jolt production profile")]
pub struct ProgramProfileError;

type SourceImage = (Vec<SourceInstruction>, u64, u64);

#[cfg(feature = "transpile-experimental")]
const SCOUT_PREBUILD_PANIC: &str = "scout prebuild thread panicked";
#[cfg(feature = "transpile-experimental")]
const ELF_HASH_PANIC: &str = "ELF hash worker panicked";

#[cfg(feature = "transpile-experimental")]
enum PrebuiltResult {
    Ready(Option<PrebuiltSource>),
    Panicked(&'static str),
}

#[cfg(feature = "transpile-experimental")]
enum PrebuiltOutcome {
    Ready(Mutex<Option<PrebuiltSource>>),
    Panicked(&'static str),
}

#[cfg(feature = "transpile-experimental")]
struct PrebuiltSlot {
    handle: Mutex<Option<JoinHandle<PrebuiltResult>>>,
    outcome: OnceLock<PrebuiltOutcome>,
}

#[cfg(feature = "transpile-experimental")]
impl PrebuiltSlot {
    fn new(handle: JoinHandle<PrebuiltResult>) -> Self {
        Self {
            handle: Mutex::new(Some(handle)),
            outcome: OnceLock::new(),
        }
    }

    fn join_handle(handle: JoinHandle<PrebuiltResult>) -> PrebuiltOutcome {
        match handle.join() {
            Ok(PrebuiltResult::Ready(source)) => PrebuiltOutcome::Ready(Mutex::new(source)),
            Ok(PrebuiltResult::Panicked(msg)) => PrebuiltOutcome::Panicked(msg),
            Err(payload) => {
                crate::dispose_panic_payload(payload);
                PrebuiltOutcome::Panicked(SCOUT_PREBUILD_PANIC)
            }
        }
    }

    fn wait(&self) -> &PrebuiltOutcome {
        let mut joined = false;
        let outcome = self.outcome.get_or_init(|| {
            joined = true;
            // Release the handle lock before blocking on `join` so no mutex is
            // held across the OS thread wait.
            let handle = self
                .handle
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(handle) = handle {
                Self::join_handle(handle)
            } else {
                PrebuiltOutcome::Panicked(SCOUT_PREBUILD_PANIC)
            }
        });
        if joined {
            if let PrebuiltOutcome::Panicked(msg) = outcome {
                crate::record_worker_panic(msg);
            }
        }
        outcome
    }

    fn join_only(&self) -> Result<(), &'static str> {
        match self.wait() {
            PrebuiltOutcome::Ready(_) => Ok(()),
            PrebuiltOutcome::Panicked(msg) => Err(*msg),
        }
    }

    fn take(&self) -> Result<Option<PrebuiltSource>, &'static str> {
        match self.wait() {
            PrebuiltOutcome::Ready(slot) => {
                let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
                Ok(guard.take())
            }
            PrebuiltOutcome::Panicked(msg) => Err(*msg),
        }
    }
}

#[cfg(feature = "transpile-experimental")]
impl Drop for PrebuiltSlot {
    fn drop(&mut self) {
        let handle = self
            .handle
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            if let PrebuiltOutcome::Panicked(msg) = Self::join_handle(handle) {
                crate::record_worker_panic(msg);
            }
        }
    }
}

struct CachedDecode {
    mode: DecodeMode,
    source: Arc<OnceLock<Option<SourceImage>>>,
    #[cfg(feature = "transpile-experimental")]
    prebuilt: Option<PrebuiltSlot>,
}

impl Debug for CachedDecode {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("CachedDecode")
            .field("mode", &self.mode)
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

/// A Binary Jolt program with the full profile used for decoding and identity checks.
#[derive(Debug, Clone)]
pub struct BinaryJoltProgram {
    program: Arc<JoltProgram>,
    profile: Profile,
    decoded: Option<Arc<CachedDecode>>,
    #[cfg(feature = "transpile-experimental")]
    elf_hash: Arc<OnceLock<Hash>>,
}

/// A shared or borrowed Jolt program and the profile declared by its producer.
#[derive(Clone, Copy, Debug)]
pub struct DeclaredProgram<P> {
    program: P,
    declaration: LegacyBinaryJoltProfile,
}

impl<P> DeclaredProgram<P> {
    pub(crate) fn check_profile(self, selected: Profile) -> Result<P, ProgramProfileError> {
        if self.declaration.accepts(selected) {
            Ok(self.program)
        } else {
            Err(ProgramProfileError)
        }
    }
}

impl<P: Deref<Target = JoltProgram>> Deref for DeclaredProgram<P> {
    type Target = JoltProgram;

    fn deref(&self) -> &Self::Target {
        &self.program
    }
}

impl From<Arc<JoltProgram>> for DeclaredProgram<Arc<JoltProgram>> {
    fn from(program: Arc<JoltProgram>) -> Self {
        Self {
            declaration: LegacyBinaryJoltProfile::Upstream(program.profile),
            program,
        }
    }
}

impl<'a> From<&'a JoltProgram> for DeclaredProgram<&'a JoltProgram> {
    fn from(program: &'a JoltProgram) -> Self {
        Self {
            declaration: LegacyBinaryJoltProfile::Upstream(program.profile),
            program,
        }
    }
}

/// Borrows a program for a trace-log identity check, including its declared profile.
pub trait AsDeclaredProgram: Sync {
    fn as_declared_program(&self) -> DeclaredProgram<&JoltProgram>;
}

impl AsDeclaredProgram for JoltProgram {
    fn as_declared_program(&self) -> DeclaredProgram<&JoltProgram> {
        self.into()
    }
}

impl<T: AsDeclaredProgram + Send + ?Sized> AsDeclaredProgram for Arc<T> {
    fn as_declared_program(&self) -> DeclaredProgram<&JoltProgram> {
        self.as_ref().as_declared_program()
    }
}

impl<P: Deref<Target = JoltProgram> + Sync> AsDeclaredProgram for DeclaredProgram<P> {
    fn as_declared_program(&self) -> DeclaredProgram<&JoltProgram> {
        DeclaredProgram {
            program: &self.program,
            declaration: self.declaration,
        }
    }
}

impl AsDeclaredProgram for BinaryJoltProgram {
    fn as_declared_program(&self) -> DeclaredProgram<&JoltProgram> {
        DeclaredProgram {
            program: &self.program,
            declaration: LegacyBinaryJoltProfile::Binary(self.profile),
        }
    }
}

impl BinaryJoltProgram {
    /// Binds an existing Jolt program to the profile selected by preprocessing.
    /// A bare `Arc<JoltProgram>` binds only its matching plain RV64I or RV64IM profile.
    /// For a vendor profile, pass [`binary_program.jolt_program()`](Self::jolt_program)
    /// to preserve the exact declaration.
    pub fn bind(
        program: impl Into<DeclaredProgram<Arc<JoltProgram>>>,
        profile: Profile,
    ) -> Result<Self, ProgramProfileError> {
        let program = program.into().check_profile(profile)?;
        Ok(Self {
            program,
            profile,
            decoded: None,
            #[cfg(feature = "transpile-experimental")]
            elf_hash: Arc::new(OnceLock::new()),
        })
    }

    pub fn from_elf_bytes_with_profile(elf_bytes: Vec<u8>, profile: Profile) -> Self {
        Self {
            program: Arc::new(JoltProgram::from_elf_bytes_with_profile(
                elf_bytes,
                profile.program_isa(),
            )),
            profile,
            decoded: None,
            #[cfg(feature = "transpile-experimental")]
            elf_hash: Arc::new(OnceLock::new()),
        }
    }

    pub fn from_rv64_image_with_profile(
        elf_bytes: Vec<u8>,
        expanded_bytecode: Vec<JoltInstructionRow>,
        image: Rv64ProgramImage,
        profile: Profile,
    ) -> Self {
        Self {
            program: Arc::new(JoltProgram::from_rv64_image_with_profile(
                elf_bytes,
                expanded_bytecode,
                image,
                profile.program_isa(),
            )),
            profile,
            decoded: None,
            #[cfg(feature = "transpile-experimental")]
            elf_hash: Arc::new(OnceLock::new()),
        }
    }

    /// Caches the ELF's source decode on first use in `mode`. The supplied
    /// image has no binding to the ELF, so it cannot supply scout instructions,
    /// the entry address or the program end.
    pub fn from_rv64_image_with_mode(
        elf_bytes: Vec<u8>,
        expanded_bytecode: Vec<JoltInstructionRow>,
        mut image: Rv64ProgramImage,
        profile: Profile,
        mode: DecodeMode,
    ) -> Self {
        image.instructions = Vec::new();
        let mut program =
            Self::from_rv64_image_with_profile(elf_bytes, expanded_bytecode, image, profile);
        program.decoded = Some(Arc::new(CachedDecode {
            mode,
            source: Arc::new(OnceLock::new()),
            #[cfg(feature = "transpile-experimental")]
            prebuilt: None,
        }));
        program
    }

    /// Creates a program with pre-decoded source instructions cached for `mode`.
    /// Callers must guarantee `image` was decoded from `elf_bytes` under `(profile, mode)`.
    pub fn from_predecoded_with_mode(
        elf_bytes: Vec<u8>,
        mut image: Rv64ProgramImage,
        profile: Profile,
        mode: DecodeMode,
    ) -> Self {
        let instructions = mem::take(&mut image.instructions);
        let program_end = image.program_end;
        let entry_address = image.entry_address;
        #[cfg(feature = "transpile-experimental")]
        let should_prebuild = instructions.len() >= 16_384;
        let mut program = Self::from_rv64_image_with_profile(elf_bytes, Vec::new(), image, profile);
        let source = Arc::new(OnceLock::new());
        let _ = source.set(Some((instructions, program_end, entry_address)));
        #[cfg(feature = "transpile-experimental")]
        let prebuilt = should_prebuild
            .then(|| {
                let jolt_program = Arc::clone(&program.program);
                let elf_hash = Arc::clone(&program.elf_hash);
                let source_ref = Arc::clone(&source);
                let panic_context = WorkerPanicContext::current();
                Builder::new()
                    .name("jolt-scout-prebuild".into())
                    .spawn(move || {
                        panic_context.in_scope(|| {
                            thread::scope(|scope| {
                                let bytes = jolt_program.elf_bytes();
                                let hash_ref = &elf_hash;
                                let hash_handle = Builder::new()
                                    .name("jolt-elf-hash".into())
                                    .spawn_scoped(scope, move || {
                                        let _ = hash_ref.get_or_init(|| blake3::hash(bytes));
                                    })
                                    .ok();
                                let mut panic_message = None;
                                let mut built = None;
                                let source_image = source_ref.get().and_then(Option::as_ref);
                                if let Some((insts, end, _)) = source_image {
                                    match SourceProgram::prebuild_from_source(bytes, insts, *end) {
                                        Ok(prebuilt) => built = Some(prebuilt),
                                        Err(err) => {
                                            if let Some(msg) = prebuild_panic_message(&err) {
                                                panic_message = Some(msg);
                                            }
                                        }
                                    }
                                }
                                if let Some(handle) = hash_handle {
                                    if let Err(payload) = handle.join() {
                                        crate::dispose_panic_payload(payload);
                                        crate::record_worker_panic(ELF_HASH_PANIC);
                                        let _ = panic_message.get_or_insert(ELF_HASH_PANIC);
                                    }
                                } else {
                                    let _ = hash_ref.get_or_init(|| blake3::hash(bytes));
                                }
                                panic_message.map_or_else(
                                    || PrebuiltResult::Ready(built),
                                    PrebuiltResult::Panicked,
                                )
                            })
                        })
                    })
                    .ok()
                    .map(PrebuiltSlot::new)
            })
            .flatten();
        program.decoded = Some(Arc::new(CachedDecode {
            mode,
            source,
            #[cfg(feature = "transpile-experimental")]
            prebuilt,
        }));
        program
    }

    /// Joins any background scout prebuild worker and reports if it or a child panicked.
    pub fn join_prebuilt_segment_source(&self) -> Result<(), &'static str> {
        #[cfg(feature = "transpile-experimental")]
        if let Some(prebuilt) = self
            .decoded
            .as_deref()
            .and_then(|cached| cached.prebuilt.as_ref())
        {
            return prebuilt.join_only();
        }
        Ok(())
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn take_prebuilt_segment_source(
        &self,
        mode: DecodeMode,
    ) -> Result<Option<PrebuiltSource>, &'static str> {
        let Some(cached) = self.decoded.as_deref() else {
            return Ok(None);
        };
        if cached.mode != mode {
            return Ok(None);
        }
        let Some(prebuilt) = cached.prebuilt.as_ref() else {
            return Ok(None);
        };
        prebuilt.take()
    }

    pub(crate) fn cached_instructions(
        &self,
        mode: DecodeMode,
    ) -> Option<(&[SourceInstruction], u64, u64)> {
        let cached = self.decoded.as_deref()?;
        if cached.mode != mode {
            return None;
        }
        let (instructions, end, entry) = cached
            .source
            .get_or_init(|| {
                decode_elf_instructions_with_mode(self.elf_bytes(), &self.profile, mode).ok()
            })
            .as_ref()?;
        Some((instructions, *end, *entry))
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn elf_hash(&self) -> Hash {
        *self
            .elf_hash
            .get_or_init(|| blake3::hash(self.program.elf_bytes()))
    }

    pub const fn profile(&self) -> Profile {
        self.profile
    }

    /// Shares the Jolt program with its exact profile declaration.
    pub fn jolt_program(&self) -> DeclaredProgram<Arc<JoltProgram>> {
        DeclaredProgram {
            program: Arc::clone(&self.program),
            declaration: LegacyBinaryJoltProfile::Binary(self.profile),
        }
    }

    #[cfg(all(test, feature = "transpile-experimental"))]
    pub(crate) fn set_profile(&mut self, profile: Profile) {
        Arc::make_mut(&mut self.program).profile = profile.program_isa();
        self.profile = profile;
        self.decoded = None;
    }
}

impl Deref for BinaryJoltProgram {
    type Target = JoltProgram;

    fn deref(&self) -> &Self::Target {
        &self.program
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use binary_jolt_isa::BinaryJoltExtension;

    // keep: (a) shared and borrowed program declarations preserve vendor extensions.
    #[test]
    fn binary_program_conversion_keeps_profile() {
        // If the owned conversion exists, both marker types match and Rust cannot infer `_`.
        trait AmbiguousIfFromOwned<Marker> {
            fn check() {}
        }
        impl<T> AmbiguousIfFromOwned<()> for T {}
        impl<T: From<BinaryJoltProgram>> AmbiguousIfFromOwned<u8> for T {}
        <DeclaredProgram<BinaryJoltProgram> as AmbiguousIfFromOwned<_>>::check();

        let profile = Profile::RV64I.with(BinaryJoltExtension::Zbc);
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(Vec::new(), profile);
        let expected = LegacyBinaryJoltProfile::Binary(profile);
        assert_eq!(program.as_declared_program().declaration, expected);
        let shared = program.jolt_program();
        assert_eq!(shared.declaration, expected);
        assert_eq!(shared.as_declared_program().declaration, expected);
        assert_eq!(
            Arc::new(program).as_declared_program().declaration,
            expected
        );
    }

    // keep: (a) a panicking prebuild worker returns an error on take and join
    #[cfg(feature = "transpile-experimental")]
    #[test]
    #[expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "the test intentionally panics inside the worker to verify error propagation"
    )]
    fn panicking_prebuild_worker_returns_error() {
        let handle = Builder::new()
            .spawn(|| -> PrebuiltResult {
                panic!("simulated prebuild panic");
            })
            .unwrap();
        let mut program =
            BinaryJoltProgram::from_elf_bytes_with_profile(Vec::new(), Profile::RV64I);
        program.decoded = Some(Arc::new(CachedDecode {
            mode: DecodeMode::DataHoles,
            source: Arc::new(OnceLock::new()),
            prebuilt: Some(PrebuiltSlot::new(handle)),
        }));
        assert_eq!(
            program
                .take_prebuilt_segment_source(DecodeMode::DataHoles)
                .err(),
            Some(SCOUT_PREBUILD_PANIC)
        );
        assert_eq!(
            program.join_prebuilt_segment_source(),
            Err(SCOUT_PREBUILD_PANIC)
        );
    }

    // keep: (b) joining an unconsumed panicking prebuild handle reports the worker panic
    #[cfg(feature = "transpile-experimental")]
    #[test]
    #[expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "the test intentionally panics inside the worker to verify join reporting"
    )]
    fn join_prebuilt_segment_source_reports_unconsumed_panic() {
        let handle = Builder::new()
            .spawn(|| -> PrebuiltResult {
                panic!("simulated unconsumed prebuild panic");
            })
            .unwrap();
        let mut program =
            BinaryJoltProgram::from_elf_bytes_with_profile(Vec::new(), Profile::RV64I);
        program.decoded = Some(Arc::new(CachedDecode {
            mode: DecodeMode::DataHoles,
            source: Arc::new(OnceLock::new()),
            prebuilt: Some(PrebuiltSlot::new(handle)),
        }));
        assert_eq!(
            program.join_prebuilt_segment_source(),
            Err(SCOUT_PREBUILD_PANIC)
        );
    }

    // keep: (a) join_prebuilt_segment_source releases the handle lock before joining the worker
    #[cfg(feature = "transpile-experimental")]
    #[test]
    fn join_prebuilt_releases_handle_lock_during_join() {
        use std::sync::Barrier;

        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let entered_worker = Arc::clone(&entered);
        let release_worker = Arc::clone(&release);
        let handle = Builder::new()
            .spawn(move || -> PrebuiltResult {
                let _ = entered_worker.wait();
                let _ = release_worker.wait();
                PrebuiltResult::Ready(None)
            })
            .unwrap();
        let slot = Arc::new(PrebuiltSlot::new(handle));
        let slot_joiner = Arc::clone(&slot);
        let joiner = Builder::new()
            .spawn(move || slot_joiner.join_only())
            .unwrap();
        let _ = entered.wait();
        while !slot.handle.try_lock().is_ok_and(|guard| guard.is_none()) {
            thread::yield_now();
        }
        assert!(slot.handle.try_lock().is_ok());
        let _ = release.wait();
        assert_eq!(joiner.join().unwrap(), Ok(()));
    }

    // keep: (b) an unwinding panic sink still leaves the prebuild panic visible to clones
    #[cfg(feature = "transpile-experimental")]
    #[test]
    #[expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "the test panics in the worker and sink to verify outcome retention"
    )]
    fn panicking_sink_preserves_prebuilt_panic_outcome() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        use crate::WorkerPanicScope;

        let handle = Builder::new()
            .spawn(|| -> PrebuiltResult {
                panic!("simulated prebuild panic with unwinding sink");
            })
            .unwrap();
        let mut program =
            BinaryJoltProgram::from_elf_bytes_with_profile(Vec::new(), Profile::RV64I);
        program.decoded = Some(Arc::new(CachedDecode {
            mode: DecodeMode::DataHoles,
            source: Arc::new(OnceLock::new()),
            prebuilt: Some(PrebuiltSlot::new(handle)),
        }));
        let clone = program.clone();

        let first = catch_unwind(AssertUnwindSafe(|| {
            let _scope = WorkerPanicScope::enter(|_| {
                panic!("simulated unwinding panic sink");
            });
            program.join_prebuilt_segment_source()
        }));
        assert!(first.is_err());
        assert_eq!(
            clone.join_prebuilt_segment_source(),
            Err(SCOUT_PREBUILD_PANIC)
        );
        assert_eq!(
            clone
                .take_prebuilt_segment_source(DecodeMode::DataHoles)
                .err(),
            Some(SCOUT_PREBUILD_PANIC)
        );
    }
}
