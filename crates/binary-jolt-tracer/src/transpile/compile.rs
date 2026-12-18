#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use std::{ffi::c_long, ptr::without_provenance_mut};
use std::{
    ffi::{c_char, c_int, c_void, CStr, CString},
    fs::{self, DirBuilder, Permissions},
    io::ErrorKind,
    os::unix::fs::{DirBuilderExt, PermissionsExt},
    path::{self, Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

use rayon::prelude::*;

use binary_jolt_arith::Bytecode;

use crate::segment::RecordDomains;

use super::{
    generate::Source, streaming::TraceLogFn, MemoryFn, NativeBasePlan, Optimization, RunFn,
    TranspileError, NATIVE_CC,
};

const REGIONS_PER_UNIT: usize = 64;
pub(super) const COMPILER_WORKING_DIR: &str = "/";
pub(super) const SEGMENT_COMPILER: &str = "clang";
const RTLD_NOW: c_int = 2;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const MADV_WILLNEED: c_int = 3;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const MADV_POPULATE_READ: c_int = 22;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const SC_PAGESIZE: c_int = 30;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const PT_LOAD: u32 = 1;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const PF_R: u32 = 4;

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[repr(C)]
struct Elf64Phdr {
    p_type: u32,
    p_flags: u32,
    _p_offset: u64,
    p_vaddr: u64,
    _p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    _p_align: u64,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[repr(C)]
struct DlPhdrInfo {
    dlpi_addr: usize,
    _dlpi_name: *const c_char,
    dlpi_phdr: *const Elf64Phdr,
    dlpi_phnum: u16,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
unsafe extern "C" {
    fn dl_iterate_phdr(
        callback: unsafe extern "C" fn(*mut DlPhdrInfo, usize, *mut c_void) -> c_int,
        data: *mut c_void,
    ) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    fn sysconf(name: c_int) -> c_long;
}

pub(super) struct TemporaryDirectory(pub(super) PathBuf);

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) struct Library {
    handle: *mut c_void,
    pub(super) directory: Option<TemporaryDirectory>,
    pub(super) execute: RunFn,
    pub(super) emit: Option<RunFn>,
    pub(super) trace_log: Option<TraceLogFn>,
    pub(super) memory: MemoryFn,
}

// SAFETY: loaded code is immutable; every call owns its state, memory context,
// and disjoint output. The library remains loaded until all scoped calls finish.
unsafe impl Send for Library {}
// SAFETY: as above; shared access cannot mutate the code or library handle.
unsafe impl Sync for Library {}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: no function pointer escapes the owning TranspiledProgram.
        unsafe {
            let _ = dlclose(self.handle);
        }
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
struct PhdrMatch {
    target: usize,
    ranges: [(usize, usize); 16],
    len: usize,
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
unsafe extern "C" fn collect_object_ranges(
    info: *mut DlPhdrInfo,
    size: usize,
    data: *mut c_void,
) -> c_int {
    if info.is_null() || data.is_null() || size < size_of::<DlPhdrInfo>() {
        return 0;
    }
    // SAFETY: dl_iterate_phdr supplies a readable DlPhdrInfo of at least `size` bytes
    // and our exclusive `&mut PhdrMatch` pointer for the duration of this callback.
    let (info, state) = unsafe { (&*info, &mut *data.cast::<PhdrMatch>()) };
    if info.dlpi_phdr.is_null() || info.dlpi_phnum == 0 {
        return 0;
    }
    let count = usize::from(info.dlpi_phnum);
    // SAFETY: dlpi_phdr points to dlpi_phnum valid Elf64Phdr headers for this object.
    let phdrs = unsafe { std::slice::from_raw_parts(info.dlpi_phdr, count) };
    let contains_target = phdrs.iter().any(|phdr| {
        if phdr.p_type != PT_LOAD || phdr.p_memsz == 0 {
            return false;
        }
        let (Ok(vaddr), Ok(memsz)) = (usize::try_from(phdr.p_vaddr), usize::try_from(phdr.p_memsz))
        else {
            return false;
        };
        let Some(start) = info.dlpi_addr.checked_add(vaddr) else {
            return false;
        };
        let Some(end) = start.checked_add(memsz) else {
            return false;
        };
        (start..end).contains(&state.target)
    });
    if !contains_target {
        return 0;
    }
    for phdr in phdrs {
        if phdr.p_type != PT_LOAD || (phdr.p_flags & PF_R) == 0 || phdr.p_filesz == 0 {
            continue;
        }
        let (Ok(vaddr), Ok(filesz)) = (
            usize::try_from(phdr.p_vaddr),
            usize::try_from(phdr.p_filesz),
        ) else {
            continue;
        };
        let Some(start) = info.dlpi_addr.checked_add(vaddr) else {
            continue;
        };
        if start.checked_add(filesz).is_some() {
            if let Some(slot) = state.ranges.get_mut(state.len) {
                *slot = (start, filesz);
                state.len += 1;
            }
        }
    }
    1
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn prefault_loaded_object(symbol: *mut c_void) {
    let mut state = PhdrMatch {
        target: symbol.addr(),
        ranges: [(0, 0); 16],
        len: 0,
    };
    let data = std::ptr::from_mut(&mut state).cast();
    // SAFETY: collect_object_ranges only reads linker-owned headers and writes to `state`.
    let _ = unsafe { dl_iterate_phdr(collect_object_ranges, data) };
    if state.len == 0 {
        return;
    }
    // SAFETY: POSIX sysconf(_SC_PAGESIZE) has no preconditions.
    let page = unsafe { sysconf(SC_PAGESIZE) };
    let Ok(page) = usize::try_from(page) else {
        return;
    };
    if page == 0 || !page.is_power_of_two() {
        return;
    }
    let mask = page - 1;
    for &(start, len) in state.ranges.iter().take(state.len) {
        let aligned_start = start & !mask;
        let Some(end) = start.checked_add(len) else {
            continue;
        };
        let aligned_len = end - aligned_start;
        let ptr = without_provenance_mut::<c_void>(aligned_start);
        // SAFETY: the caller holds the owning Library open across this call, and
        // `[aligned_start, aligned_start + aligned_len)` lies inside a readable
        // file-backed PT_LOAD segment of that exact loaded shared object.
        unsafe {
            if madvise(ptr, aligned_len, MADV_POPULATE_READ) != 0 {
                let _ = madvise(ptr, aligned_len, MADV_WILLNEED);
            }
        }
    }
}

impl Library {
    pub(super) fn load(
        path: &Path,
        execution_only: bool,
        directory: Option<TemporaryDirectory>,
        memory: MemoryFn,
    ) -> Result<Self, TranspileError> {
        let filename = CString::new(path.as_os_str().as_encoded_bytes())
            .map_err(|error| TranspileError::Load(error.to_string()))?;
        // SAFETY: compiled locally or supplied under the authenticated
        // release contract. generate.rs defines the symbol signatures and ABI.
        let (handle, execute_ptr, execute, emit, trace_log) = unsafe {
            let handle = dlopen(filename.as_ptr(), RTLD_NOW);
            if handle.is_null() {
                return Err(TranspileError::Load(loader_error()));
            }
            let execute_ptr = dlsym(handle, c"jolt_execute".as_ptr());
            if execute_ptr.is_null() {
                let _ = dlclose(handle);
                return Err(TranspileError::Load(loader_error()));
            }
            let (emit, trace_log) = if execution_only {
                (None, None)
            } else {
                let emit = dlsym(handle, c"jolt_emit".as_ptr());
                let trace_log = dlsym(handle, c"jolt_trace_log".as_ptr());
                if emit.is_null() || trace_log.is_null() {
                    let _ = dlclose(handle);
                    return Err(TranspileError::Load(loader_error()));
                }
                (
                    Some(std::mem::transmute::<*mut c_void, RunFn>(emit)),
                    Some(std::mem::transmute::<*mut c_void, TraceLogFn>(trace_log)),
                )
            };
            (
                handle,
                execute_ptr,
                std::mem::transmute::<*mut c_void, RunFn>(execute_ptr),
                emit,
                trace_log,
            )
        };
        let library = Self {
            handle,
            directory,
            execute,
            emit,
            trace_log,
            memory,
        };
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if execution_only && library.directory.is_none() {
            prefault_loaded_object(execute_ptr);
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = execute_ptr;
        Ok(library)
    }
}

fn loader_error() -> String {
    // SAFETY: dlerror returns a thread-local NUL-terminated diagnostic or null.
    unsafe {
        let error = dlerror();
        if error.is_null() {
            "unknown loader failure".into()
        } else {
            CStr::from_ptr(error).to_string_lossy().into_owned()
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum PrebuiltBinary<'a> {
    Bytes(&'a [u8]),
    Path(&'a Path),
}

#[derive(Clone, Copy)]
pub(super) enum CaptureAbi<'a> {
    Node(&'a Bytecode),
    Base(NativeBasePlan<'a>),
    Segment(NativeBasePlan<'a>, &'a RecordDomains),
}

impl<'a> CaptureAbi<'a> {
    pub(super) const fn base(self) -> Option<NativeBasePlan<'a>> {
        match self {
            Self::Base(plan) | Self::Segment(plan, _) => Some(plan),
            Self::Node(_) => None,
        }
    }
}

pub(super) struct CaptureBuild<'a> {
    pub(super) abi: CaptureAbi<'a>,
    pub(super) optimization: Optimization,
    pub(super) retain_binary: bool,
    pub(super) hot_regions: &'a [u64],
    pub(super) native_tuning: bool,
    pub(super) persist_to: Option<&'a Path>,
}

pub(super) fn create_temp_dir(
    parent: &Path,
    prefix: &str,
) -> Result<TemporaryDirectory, TranspileError> {
    let parent = path::absolute(parent)?;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let path = parent.join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match DirBuilder::new().mode(0o700).create(&path) {
            Ok(()) => return Ok(TemporaryDirectory(path)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
}

pub(super) fn persist_library(built: &Path, destination: &Path) -> Result<PathBuf, TranspileError> {
    fs::set_permissions(built, Permissions::from_mode(0o700))?;
    fs::rename(built, destination)?;
    Ok(destination.to_path_buf())
}

impl Source {
    pub(super) fn for_each_unit(
        self,
        optimization: Optimization,
        hot_regions: &[u64],
        segment: bool,
        mut emit: impl FnMut(Option<&str>, Optimization, String) -> Result<(), TranspileError>,
    ) -> Result<(), TranspileError> {
        let Some(shards) = &self.shards else {
            return emit(None, optimization, self.text);
        };

        let preamble = &self.text[..shards.preamble];
        let mut dispatch_code = String::with_capacity(
            preamble.len() + shards.declarations.len() + self.text.len() - shards.dispatcher,
        );
        dispatch_code.push_str(preamble);
        dispatch_code.push_str(&shards.declarations);
        dispatch_code.push_str(&self.text[shards.dispatcher..]);
        let dispatch_level = if segment {
            optimization
        } else {
            Optimization::O1
        };
        emit(Some("dispatch.c"), dispatch_level, dispatch_code)?;
        let ends = shards
            .regions
            .iter()
            .skip(1)
            .map(|&(_, start)| start)
            .chain(std::iter::once(shards.dispatcher));
        let (hot, cold): (Vec<_>, Vec<_>) = shards
            .regions
            .iter()
            .copied()
            .zip(ends)
            .partition(|&((id, _), _)| hot_regions.binary_search(&id).is_ok());
        let groups = if segment {
            let cold_level = if hot.is_empty() {
                optimization
            } else {
                Optimization::O1
            };
            [(hot, optimization, true), (cold, cold_level, false)]
        } else {
            [
                (hot, Optimization::O1, true),
                (cold, optimization, matches!(optimization, Optimization::O1)),
            ]
        };
        for (regions, level, inline_access) in groups {
            for unit in regions.chunks(REGIONS_PER_UNIT) {
                let ((id, _), _) = unit[0];
                let mut code = String::with_capacity(
                    preamble.len()
                        + unit
                            .iter()
                            .map(|&((_, start), end)| end - start)
                            .sum::<usize>(),
                );
                if inline_access {
                    code.push_str("#define JOLT_BASE_INLINE\n");
                }
                code.push_str(preamble);
                for &((_, start), end) in unit {
                    code.push_str(&self.text[start..end]);
                }
                emit(Some(&format!("regions-{id}.c")), level, code)?;
            }
        }
        Ok(())
    }

    pub(super) fn compile(
        self,
        library: &Path,
        optimization: Optimization,
        hot_regions: &[u64],
        native_tuning: bool,
        segment: bool,
    ) -> Result<(), TranspileError> {
        let library = path::absolute(library)?;
        let compiler = if segment { SEGMENT_COMPILER } else { NATIVE_CC };
        let mut sources = Vec::new();
        self.for_each_unit(optimization, hot_regions, segment, |name, level, code| {
            let Some(name) = name else {
                let source = library.with_extension("c");
                fs::write(&source, code)?;
                return invoke(&mut single_unit_command(
                    compiler,
                    level,
                    native_tuning,
                    &source,
                    &library,
                ));
            };
            let path = library.with_file_name(name);
            fs::write(&path, code)?;
            sources.push((path, level));
            Ok(())
        })?;
        if sources.is_empty() {
            return Ok(());
        }
        let objects: Vec<_> = sources
            .into_par_iter()
            .map(|(source, level)| {
                let object = source.with_extension("o");
                let mut cmd = object_command(compiler, level, native_tuning, &source, &object);
                if segment {
                    let _ = cmd.args(["-fno-asynchronous-unwind-tables", "-fno-unwind-tables"]);
                }
                invoke(&mut cmd)?;
                Ok(object)
            })
            .collect::<Result<_, TranspileError>>()?;
        let mut link = link_command(compiler, &objects, &library);
        #[cfg(target_os = "linux")]
        if segment {
            let _ = link.arg("-Wl,-s");
        }
        invoke(&mut link)
    }
}

pub(super) fn compiler_command(compiler: &str) -> Command {
    let mut command = Command::new(compiler);
    let _ = command.current_dir(COMPILER_WORKING_DIR);
    command
}

pub(super) fn compile_flags(
    level: Optimization,
    native_tuning: bool,
) -> impl Iterator<Item = &'static str> {
    level
        .flags()
        .filter(move |flag| native_tuning || !matches!(*flag, "-mcpu=native" | "-march=native"))
}

pub(super) fn single_unit_command(
    compiler: &str,
    level: Optimization,
    native_tuning: bool,
    source: &Path,
    library: &Path,
) -> Command {
    let mut command = native_compiler(compiler);
    let _ = command
        .args(compile_flags(level, native_tuning))
        .arg(source)
        .arg("-o")
        .arg(library);
    command
}

pub(super) fn object_command(
    compiler: &str,
    level: Optimization,
    native_tuning: bool,
    source: &Path,
    object: &Path,
) -> Command {
    let mut command = native_compiler(compiler);
    let _ = command
        .args(compile_flags(level, native_tuning).filter(|flag| *flag != "-shared"))
        .arg("-c")
        .arg(source)
        .arg("-o")
        .arg(object);
    command
}

pub(super) fn link_command(compiler: &str, objects: &[PathBuf], library: &Path) -> Command {
    let mut command = compiler_command(compiler);
    let _ = command.arg("-shared").args(objects).arg("-o").arg(library);
    command
}

#[cfg(target_os = "macos")]
fn native_compiler(compiler: &str) -> Command {
    // Clang's scalar-evolution pass can exhaust the default macOS stack on long guest blocks.
    let mut command = compiler_command("/bin/sh");
    let _ = command.args([
        "-c",
        r#"ulimit -Ss "$(ulimit -Hs)" && exec "$0" "$@""#,
        compiler,
    ]);
    command
}

#[cfg(not(target_os = "macos"))]
fn native_compiler(compiler: &str) -> Command {
    compiler_command(compiler)
}

fn invoke(command: &mut Command) -> Result<(), TranspileError> {
    let output = command.output()?;
    if output.status.success() {
        Ok(())
    } else {
        Err(TranspileError::Compile(
            String::from_utf8_lossy(&output.stderr).into_owned(),
        ))
    }
}
