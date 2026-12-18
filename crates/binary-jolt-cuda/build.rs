//! With the `cuda` feature: finds the CUDA toolkit, requires release 13.3 or newer,
//! compiles `clmad` probes for sm_100 and sm_120, compiles CUDA sources for sm_89,
//! sm_100, and sm_120 (plus compute_100 and compute_120 PTX) into a static library,
//! and links it and the static CUDA runtime.
//! Default builds generate round and record headers without a CUDA toolkit.
//! `test-utils` also compiles host C++ implementations of the numerical kernels.

#[path = "../binary-jolt-integer/src/field/recipe.rs"]
mod affine_recipe;
#[path = "build/archs.rs"]
mod archs;
#[path = "build/nvcc_cache.rs"]
mod nvcc_cache;
#[path = "src/device/replay/codegen.rs"]
mod replay_codegen;
#[path = "build/round_codegen.rs"]
mod round_codegen;
#[path = "../binary-jolt-kernels/src/round/recipe.rs"]
mod round_recipe;
#[path = "build/sources.rs"]
mod sources;

use std::collections::BTreeSet;
use std::env;
use std::env::consts::{ARCH, OS};
use std::env::VarError;
use std::error::Error;
use std::ffi::OsString;
use std::fmt::{Display, Write};
use std::fs;
use std::io::{Error as IoError, ErrorKind};
use std::path::{Path, PathBuf};
use std::process::Command;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use archs::DEFAULT_TARGETS;
use nvcc_cache::{DryRun, KeyInputs, ObjectCache, SharedInputs, Snapshot, Stamp, ToolIdentity};
use sources::{DEVICE_SOURCES, HOST_KERNEL_FILES, SOURCES};

/// `clmad` (carry-less multiply-add) first appears in CUDA 13.3.
const MINIMUM: (u32, u32) = (13, 3);
/// Environment that changes compiler behaviour without appearing in argv. GCC
/// reads `COMPILER_PATH` and `GCC_EXEC_PREFIX` to find its subprograms; the
/// `*_FLAGS` variables reach nvcc's subprograms. Any of them bypasses the cache.
const CACHE_OVERRIDES: [&str; 9] = [
    "NVCC_PREPEND_FLAGS",
    "NVCC_APPEND_FLAGS",
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "CUDAFE_FLAGS",
    "PTXAS_FLAGS",
    "NVLINK_FLAGS",
];

/// Default nvcc targets when `BINARY_JOLT_CUDA_ARCHS` is unset or empty.
const TARGETS: [&str; 3] = DEFAULT_TARGETS;

const PROBE: &str = r#"#include <cstdint>
extern "C" __global__ void clmad_probe(uint64_t* out, uint64_t a, uint64_t b) {
  uint64_t lo, hi;
  asm("clmad.lo.u64 %0, %1, %2, %3;" : "=l"(lo) : "l"(a), "l"(b), "l"(0ull));
  asm("clmad.hi.u64 %0, %1, %2, %3;" : "=l"(hi) : "l"(a), "l"(b), "l"(0ull));
  out[0] = lo;
  out[1] = hi;
}
"#;

fn fail(message: String) -> Box<dyn Error> {
    format!("binary-jolt-cuda: {message}").into()
}

fn require_runtime(lib: &Path) -> Result<(), Box<dyn Error>> {
    if !lib.join("libcudart_static.a").is_file() {
        return Err(fail(format!("no libcudart_static.a in {}", lib.display())));
    }
    Ok(())
}

struct ToolkitVersion {
    version: (u32, u32),
    full: String,
}

/// `release X.Y, VX.Y.Z` from `nvcc --version`: the version pair and the full string.
fn toolkit_version(nvcc: &PathBuf) -> Result<ToolkitVersion, Box<dyn Error>> {
    let output = Command::new(nvcc)
        .arg("--version")
        .output()
        .map_err(|error| fail(format!("cannot run {}: {error}", nvcc.display())))?;
    if !output.status.success() {
        return Err(fail(format!(
            "`{} --version` failed ({}):\n{}",
            nvcc.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let full = text
        .split(", V")
        .nth(1)
        .map(|rest| {
            rest.split_whitespace()
                .next()
                .unwrap_or_default()
                .to_owned()
        })
        .filter(|full| !full.is_empty())
        .ok_or_else(|| fail(format!("unrecognised `nvcc --version` output: {text}")))?;
    let mut parts = full.split('.').map(str::parse::<u32>);
    match (parts.next(), parts.next()) {
        (Some(Ok(major)), Some(Ok(minor))) => Ok(ToolkitVersion {
            version: (major, minor),
            full,
        }),
        _ => Err(fail(format!("unrecognised CUDA release {full}"))),
    }
}

enum CompilationPaths<'a> {
    Original,
    Cached { manifest: &'a Path, out: &'a Path },
}

impl CompilationPaths<'_> {
    fn source(&self, source: &Path) -> OsString {
        match self {
            Self::Original => source.as_os_str().to_owned(),
            Self::Cached { manifest, out } => source.strip_prefix(out).map_or_else(
                |_| manifest.join(source).into_os_string(),
                |relative| relative.as_os_str().to_owned(),
            ),
        }
    }

    fn output(&self, output: &Path) -> Result<OsString, Box<dyn Error>> {
        match self {
            Self::Original => Ok(output.as_os_str().to_owned()),
            Self::Cached { out, .. } => Ok(output.strip_prefix(out)?.as_os_str().to_owned()),
        }
    }

    fn directory(&self) -> Option<PathBuf> {
        match self {
            Self::Original => None,
            Self::Cached { out, .. } => Some(out.to_path_buf()),
        }
    }
}

struct Compilation {
    source: PathBuf,
    output: PathBuf,
    arguments: Vec<OsString>,
    directory: Option<PathBuf>,
}

impl Compilation {
    fn object(
        key: &str,
        source: PathBuf,
        output: PathBuf,
        targets: &[&str],
        paths: &CompilationPaths<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut arguments: Vec<OsString> = ["-c", "-O3", "-std=c++17", "-Xcompiler", "-fPIC"]
            .into_iter()
            .map(OsString::from)
            .collect();
        if env::var_os("CARGO_FEATURE_TEST_UTILS").is_some() {
            match key {
                "bitz_tree" => arguments.push("-DBJC_BITZ_TREE_TEST".into()),
                "whir_grind" => arguments.push("-DBINARY_JOLT_WHIR_GRIND_TRACE".into()),
                "keccak_gkr" | "device_ram" | "device_trace_expand" => {
                    arguments.push("-DBJK_TEST_UTILS".into());
                }
                _ => {}
            }
        }
        // The sparse comparison and decoder chain products of unit factors.
        // ptxas 13.4 truncates those products on sm_120 (NVIDIA bug 7129386).
        if key == "bitz_sparse" {
            arguments.push("-DBJC_CLMAD_UNIT_GUARD".into());
            arguments.push("-DBJC_CLMAD_OPERAND_BARRIER".into());
        }
        arguments.extend(targets.iter().copied().map(OsString::from));
        arguments.push("-I".into());
        arguments.push(match paths {
            CompilationPaths::Original => env::var("OUT_DIR")?.into(),
            CompilationPaths::Cached { .. } => ".".into(),
        });
        arguments.push("-I".into());
        arguments.push(paths.source(Path::new("cuda")));
        arguments.push("-o".into());
        arguments.push(paths.output(&output)?);
        arguments.push(paths.source(&source));
        Ok(Self {
            source,
            output,
            arguments,
            directory: paths.directory(),
        })
    }

    fn probe(
        arch: &str,
        source: PathBuf,
        output: PathBuf,
        paths: &CompilationPaths<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut arguments = vec![
            OsString::from(format!("-arch={arch}")),
            OsString::from("-cubin"),
            OsString::from("-o"),
        ];
        arguments.push(paths.output(&output)?);
        arguments.push(paths.source(&source));
        Ok(Self {
            source,
            output,
            arguments,
            directory: paths.directory(),
        })
    }

    fn command_with(&self, nvcc: &Path, arguments: &[OsString]) -> Command {
        let mut command = Command::new(nvcc);
        let _ = command.args(arguments);
        if let Some(directory) = &self.directory {
            let _ = command.current_dir(directory);
        }
        command
    }

    fn command(&self, nvcc: &Path) -> Command {
        self.command_with(nvcc, &self.arguments)
    }

    fn pin_host_compiler(&mut self, compiler: &Path) {
        let _ = self.arguments.splice(
            0..0,
            [OsString::from("-ccbin"), compiler.as_os_str().to_owned()],
        );
    }

    fn dependencies(&self, nvcc: &Path) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
        let mut arguments = Vec::new();
        let mut original = self.arguments.iter();
        while let Some(argument) = original.next() {
            if argument == "-o" {
                let _ = original.next();
            } else if argument != "-c" && argument != "-cubin" {
                arguments.push(argument.clone());
            }
        }
        arguments.extend(["-M", "-MT", "nvcc-cache"].into_iter().map(OsString::from));
        let output = self.command_with(nvcc, &arguments).output()?;
        if !output.status.success() {
            return Err(format!(
                "binary-jolt-cuda: nvcc failed on {}:\n{}",
                self.source.display(),
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        let cwd = self.directory.clone().map_or_else(env::current_dir, Ok)?;
        Ok(nvcc_cache::dependency_paths(&output.stdout, &cwd)?)
    }

    /// Lists the unit's dependencies with `nvcc -M`, then stamps and hashes them.
    fn snapshot(
        &self,
        nvcc: &Path,
        shared: &SharedInputs<'_>,
    ) -> Result<(Vec<PathBuf>, Snapshot), Box<dyn Error + Send + Sync>> {
        let dependencies = self.dependencies(nvcc)?;
        let snapshot = nvcc_cache::snapshot(&KeyInputs {
            shared,
            source: &self.source,
            command: &self.arguments,
            dependencies: &dependencies,
        })?;
        Ok((dependencies, snapshot))
    }

    /// The programs nvcc would run for this unit, from `nvcc --dryrun`.
    fn dry_run(&self, nvcc: &Path) -> Result<DryRun, Box<dyn Error + Send + Sync>> {
        let output = self.command(nvcc).arg("--dryrun").output()?;
        if !output.status.success() {
            return Err(format!(
                "`nvcc --dryrun` failed on {}:\n{}",
                self.source.display(),
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
        let cwd = self.directory.clone().map_or_else(env::current_dir, Ok)?;
        Ok(nvcc_cache::dry_run(
            &output.stderr,
            &cwd,
            &env::var_os("PATH").unwrap_or_default(),
        )?)
    }

    fn compile(&self, nvcc: &Path) -> Result<(), Box<dyn Error + Send + Sync>> {
        let compiled = self.command(nvcc).output()?;
        if !compiled.status.success() {
            return Err(format!(
                "binary-jolt-cuda: nvcc failed on {}:\n{}",
                self.source.display(),
                String::from_utf8_lossy(&compiled.stderr)
            )
            .into());
        }
        Ok(())
    }

    fn check_probe(&self, nvcc: &Path, full: &str, arch: &str) -> Result<(), Box<dyn Error>> {
        let compiled = self.command(nvcc).output()?;
        if !compiled.status.success() {
            return Err(fail(format!(
                "CUDA {full} cannot compile clmad for {arch}:\n{}",
                String::from_utf8_lossy(&compiled.stderr)
            )));
        }
        Ok(())
    }
}

fn run_compilations<C: Sync, T: Send>(
    compilations: &[C],
    num_jobs: Option<&str>,
    fallback: usize,
    run: impl Fn(&C) -> Result<T, Box<dyn Error + Send + Sync>> + Sync,
) -> Result<Vec<T>, Box<dyn Error>> {
    let workers = nvcc_cache::worker_count(num_jobs, fallback, compilations.len());
    let next = AtomicUsize::new(0);
    let mut results = thread::scope(|scope| {
        let workers: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut results = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(compilation) = compilations.get(index) else {
                            break;
                        };
                        results.push((index, run(compilation)));
                    }
                    results
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| match worker.join() {
                Ok(results) => results,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect::<Vec<_>>()
    });
    // Preserve the serial build's first failing source, regardless of completion order.
    results.sort_by_key(|(index, _)| *index);
    results
        .into_iter()
        .map(|(_, result)| result.map_err(|error| -> Box<dyn Error> { error }))
        .collect()
}

fn bypass(reason: impl Display) {
    println!("cargo:warning=binary-jolt-cuda: native CUDA cache bypassed: {reason}");
}

/// Watches an executable under the path it is run by and its canonical path.
fn watch(executable: &Path) {
    println!("cargo:rerun-if-changed={}", executable.display());
    if let Ok(canonical) = fs::canonicalize(executable) {
        println!("cargo:rerun-if-changed={}", canonical.display());
    }
}

/// Every cache-key input outside a unit's own argv and files.
struct Toolchain {
    nvcc: ToolIdentity,
    host_compiler: ToolIdentity,
    tools: Vec<ToolIdentity>,
    driver_variables: Vec<(String, String)>,
    environment: Vec<(&'static str, Option<OsString>)>,
    profile: Option<Vec<u8>>,
    profile_stamp: Stamp,
}

impl Toolchain {
    /// Identifies nvcc, the host compiler, every program the units' `nvcc
    /// --dryrun` traces name, the host compiler's `cc1plus` and `as`, nvcc's
    /// variables except `PATH` (the programs it selects are identified instead)
    /// and `LD_LIBRARY_PATH`, the listed environment, and `nvcc.profile`.
    fn identify(
        plans: &[&Compilation],
        nvcc: &Path,
        host_compiler: ToolIdentity,
        num_jobs: Option<&str>,
        fallback: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let profile_path = nvcc
            .parent()
            .ok_or_else(|| IoError::other("nvcc has no parent directory"))?
            .join("nvcc.profile");
        println!("cargo:rerun-if-changed={}", profile_path.display());
        // Stamp the profile and nvcc before reading them or running a dry run.
        let profile_stamp = Stamp::read(&profile_path)?;
        let nvcc_identity = ToolIdentity::identify(nvcc.to_path_buf())?;
        let profile = match fs::read(&profile_path) {
            Ok(bytes) => Some(bytes),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let environment = ["NVCC_CCBIN"]
            .into_iter()
            .map(|name| {
                println!("cargo:rerun-if-env-changed={name}");
                (name, env::var_os(name))
            })
            .collect();
        let runs = run_compilations(plans, num_jobs, fallback, |plan| plan.dry_run(nvcc))?;
        let mut programs = BTreeSet::new();
        let mut driver_variables = BTreeSet::new();
        for run in &runs {
            programs.extend(run.commands.iter().map(|(path, _)| path.clone()));
            driver_variables.extend(
                run.variables
                    .iter()
                    .filter(|(name, _)| name != "PATH" && name != "LD_LIBRARY_PATH")
                    .cloned(),
            );
        }
        for name in driver_variables
            .iter()
            .map(|(name, _)| name)
            .collect::<BTreeSet<_>>()
        {
            println!("cargo:rerun-if-env-changed={name}");
        }
        // GCC prints a bare name for a program it leaves to PATH, and clang one
        // that does not resolve for `cc1plus`, which it never runs.
        let search_path = runs
            .first()
            .map_or_else(OsString::new, |run| run.search_path.clone());
        for program in ["cc1plus", "as"] {
            let output = Command::new(&host_compiler.executable)
                .arg(format!("-print-prog-name={program}"))
                .output()?;
            if !output.status.success() {
                return Err(fail(format!(
                    "{} -print-prog-name={program} failed",
                    host_compiler.executable.display()
                )));
            }
            let printed = String::from_utf8(output.stdout)?;
            programs.extend(nvcc_cache::resolve(
                Path::new(printed.trim()),
                &env::current_dir()?,
                &search_path,
            ));
        }
        let tools = programs
            .into_iter()
            .map(ToolIdentity::file)
            .collect::<Result<Vec<_>, _>>()?;
        for tool in &tools {
            watch(&tool.executable);
        }
        Ok(Self {
            nvcc: nvcc_identity,
            host_compiler,
            tools,
            driver_variables: driver_variables.into_iter().collect(),
            environment,
            profile,
            profile_stamp,
        })
    }

    fn shared<'a>(&'a self, cuda: &'a Path, generated: &'a Path) -> SharedInputs<'a> {
        SharedInputs {
            cuda,
            generated,
            host_os: OS,
            host_arch: ARCH,
            nvcc: &self.nvcc,
            environment: &self.environment,
            driver_variables: &self.driver_variables,
            host_compiler: &self.host_compiler,
            tools: &self.tools,
            profile: self.profile.as_deref(),
            profile_stamp: &self.profile_stamp,
        }
    }
}

/// Compiles a miss, the probe's or an object's. With a cache entry, publishes
/// the output only if the unit's snapshot after compilation equals the one its
/// key came from and the toolchain is unchanged, and returns whether those
/// checks withheld the output.
fn compile_miss<E: From<IoError>>(
    plan: &Compilation,
    nvcc: &Path,
    out: &Path,
    entry: Option<&(ObjectCache, Snapshot)>,
    shared: Option<&SharedInputs<'_>>,
    compile: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    let (Some((cache, before)), Some(shared)) = (entry, shared) else {
        return compile().map(|()| false);
    };
    let rescan = || plan.snapshot(nvcc, shared).ok().map(|(_, after)| after);
    Ok(!nvcc_cache::compile_and_publish(
        cache, out, shared, before, compile, rescan,
    )?)
}

fn port_limits(out: &Path) -> Result<(), Box<dyn Error>> {
    const WORD_NIBBLES: usize = 16;
    const NIBBLE_PATTERNS: usize = 16;
    let mut rust = String::new();
    let mut header =
        String::from("#pragma once\n#include <cstdint>\nnamespace bjc::compact_ports {\n");
    for (name, cpp, value, doc) in [
        (
            "PORT_STRIDE",
            "PortStride",
            32,
            "Sample and block-partial stride shared with port replies.",
        ),
        (
            "MAX_SLOTS",
            "MaxSlots",
            24,
            "Logical evaluator slots per thread, independent of tile storage.",
        ),
        (
            "HOT_SLOTS",
            "HotSlots",
            8,
            "Logical slot limit for hot tiles.",
        ),
        (
            "LANE_MEMBERS",
            "LaneMembers",
            4,
            "Maximum members sharing a lane tile.",
        ),
        (
            "LANE_SAMPLES",
            "LaneSamples",
            4,
            "Maximum output samples per lane pair across all passes.",
        ),
        (
            "REMAP_COLS",
            "RemapCols",
            256,
            "Column indices tracked by the lowering bitset and the device cache map.",
        ),
        (
            "STAGE_PAIRS",
            "StagePairs",
            4096,
            "Minimum pairs for regular staging and maximum pairs for the short record tile.",
        ),
        (
            "STAGE_OPS",
            "StageOps",
            512,
            "Base instructions staged per block across all members.",
        ),
        (
            "MAX_BLOCKS",
            "MaxBlocks",
            1024,
            "Maximum grid blocks per family round.",
        ),
        (
            "MAX_FUSED_MEMBERS",
            "MaxFusedMembers",
            16,
            "Members in a single family launch.",
        ),
        (
            "MAX_GROUP_FLAGS",
            "MaxGroupFlags",
            64,
            "Flags in one GroupFlagsPrefix payload.",
        ),
        (
            "WORD_NIBBLES",
            "WordNibbles",
            WORD_NIBBLES,
            "Four-bit nibbles in one 64-bit word.",
        ),
        (
            "NIBBLE_PATTERNS",
            "NibblePatterns",
            NIBBLE_PATTERNS,
            "Bit patterns per 4-bit nibble.",
        ),
        (
            "WORD_LUT_FIELDS",
            "WordLutFields",
            WORD_NIBBLES * NIBBLE_PATTERNS,
            "Word lookup entries across all nibble positions and patterns.",
        ),
        (
            "MAX_CHUNK_RADIX",
            "MaxChunkRadix",
            256,
            "Maximum dictionary radix per lane fold job.",
        ),
    ] {
        writeln!(
            rust,
            "/// {doc}\npub const COMPACT_{name}: usize = {value};"
        )?;
        writeln!(header, "constexpr uint32_t kCompact{cpp} = {value};")?;
    }
    header.push_str("}\n");
    fs::write(out.join("port_limits.rs"), rust)?;
    fs::write(out.join("port_limits.cuh"), header)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/archs.rs");
    println!("cargo:rerun-if-changed=build/nvcc_cache.rs");
    println!("cargo:rerun-if-changed=src/device/replay/codegen.rs");
    println!("cargo:rerun-if-changed=src/device/replay/record_codegen.rs");
    println!("cargo:rerun-if-changed=build/round_codegen.rs");
    println!("cargo:rerun-if-changed=build/sources.rs");
    println!(
        "cargo:rerun-if-changed=../binary-jolt-prover/src/bitz/bridge/certificate/numerics.rs"
    );
    println!("cargo:rerun-if-changed=../binary-jolt-kernels/src/round/recipe.rs");
    println!("cargo:rerun-if-changed=../binary-jolt-kernels/src/product_tree/layout.rs");
    println!("cargo:rerun-if-changed=../binary-jolt-integer/src/field/recipe.rs");
    println!("cargo:rerun-if-changed=../binary-jolt-verifier/src/bitz/piop/claim_recipe.rs");
    println!("cargo:rerun-if-changed=../binary-jolt-verifier/src/bitz/bridge/weight_recipe.rs");
    println!("cargo:rerun-if-env-changed=BINARY_JOLT_NVCC_CACHE");
    println!("cargo:rerun-if-changed=../binary-jolt-verifier/src/bitz/sparse.rs");
    println!("cargo:rerun-if-changed=../binary-jolt-verifier/src/bitz/sparse/decoder.rs");
    println!("cargo:rerun-if-changed=cuda");
    println!("cargo:rerun-if-changed=tests/probes/cuda/probes.cu");
    println!("cargo:rerun-if-env-changed=BINARY_JOLT_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    let out = PathBuf::from(env::var("OUT_DIR")?);
    // Generate the device reservation from the verifier's private meter.
    let meter = "../binary-jolt-verifier/src/bitz/prime/meter.rs";
    println!("cargo:rerun-if-changed={meter}");
    let src = fs::read_to_string(meter)?;
    let item = |start, end| -> Result<&str, Box<dyn Error>> {
        let tail = &src[src.find(start).ok_or("missing prime meter item")?..];
        Ok(&tail[..tail.find(end).ok_or("missing prime meter boundary")?])
    };
    let fields = item("pub(super) struct Meter", "/// Upper bound")?;
    let constructor = item("impl Meter {", "    pub(super) fn sieve(")?;
    let spent = item("    pub(super) fn spent(", "    fn debit_units(")?;
    // The device reads both rate cursors directly from the tape checkpoint.
    let reservation = format!("{fields}{constructor}{spent}}}\n")
        .lines()
        .filter(|line| !matches!(line.trim(), "cursor: LaneCursor," | "cursor,"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(out.join("prime_meter.rs"), reservation)?;
    port_limits(&out)?;
    round_codegen::generate(&out)?;
    replay_codegen::generate(&out)?;
    if env::var_os("CARGO_FEATURE_TEST_UTILS").is_some() {
        println!("cargo:rustc-link-search=native={}", out.display());
        let mut bitz_objects = Vec::new();
        for &(source, path) in HOST_KERNEL_FILES {
            let object = out.join(format!("{source}_host.o"));
            let mut compiler = Command::new("c++");
            if source == "device_trace_expand" {
                let _ = compiler.args(["-x", "c++", "-DDEVICE_TRACE_HOST_ONLY"]);
            }
            let result = compiler
                .args(["-c", "-O2", "-std=c++17"])
                .arg("-I")
                .arg(&out)
                .args(["-I", "cuda", path])
                .arg("-o")
                .arg(&object)
                .output()?;
            if !result.status.success() {
                return Err(fail(String::from_utf8_lossy(&result.stderr).into_owned()));
            }
            bitz_objects.push(object);
        }
        let result = Command::new("ar")
            .arg("crs")
            .arg(out.join("libbinary_jolt_cuda_host.a"))
            .args(bitz_objects)
            .output()?;
        if !result.status.success() {
            return Err(fail("CUDA host archive failed".into()));
        }
        println!("cargo:rustc-link-lib=static=binary_jolt_cuda_host");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return Ok(());
    }
    let os = env::var("CARGO_CFG_TARGET_OS")?;
    if os != "linux" {
        return Err(fail(format!(
            "the `cuda` feature supports Linux targets only, not {os}"
        )));
    }
    let archs_env = match env::var("BINARY_JOLT_CUDA_ARCHS") {
        Ok(value) => Some(value),
        Err(VarError::NotPresent) => None,
        Err(VarError::NotUnicode(_)) => {
            return Err(fail("BINARY_JOLT_CUDA_ARCHS must be valid UTF-8".into()));
        }
    };
    let archs = archs::select(archs_env.as_deref()).map_err(fail)?;
    let root = PathBuf::from(
        env::var_os("CUDA_HOME")
            .or_else(|| env::var_os("CUDA_PATH"))
            .unwrap_or_else(|| "/usr/local/cuda".into()),
    );
    let nvcc = root.join("bin/nvcc");
    if !nvcc.is_file() {
        return Err(fail(format!(
            "no nvcc at {}; install CUDA {}.{} or newer and set CUDA_HOME",
            nvcc.display(),
            MINIMUM.0,
            MINIMUM.1
        )));
    }
    // The path as selected, before canonicalization: a toolkit switch behind it.
    println!("cargo:rerun-if-changed={}", nvcc.display());
    let toolkit = toolkit_version(&nvcc)?;
    let full = &toolkit.full;
    if toolkit.version < MINIMUM {
        return Err(fail(format!(
            "CUDA {full} at {} is older than {}.{}, the first release with clmad",
            root.display(),
            MINIMUM.0,
            MINIMUM.1
        )));
    }

    let out = PathBuf::from(env::var("OUT_DIR")?);
    let probe = out.join("clmad_probe.cu");
    fs::write(&probe, PROBE)?;
    let mut cache_root = env::var_os("BINARY_JOLT_NVCC_CACHE").map(PathBuf::from);
    if cache_root.is_some() {
        let mut overridden = false;
        for name in CACHE_OVERRIDES {
            println!("cargo:rerun-if-env-changed={name}");
            overridden |= env::var_os(name).is_some();
        }
        if overridden {
            bypass("compiler environment overrides are present");
            cache_root = None;
        }
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let nvcc = if cache_root.is_some() {
        let executable = fs::canonicalize(nvcc)?;
        println!("cargo:rerun-if-changed={}", executable.display());
        executable
    } else {
        nvcc
    };
    let host_compiler = if cache_root.is_some() {
        println!("cargo:rerun-if-env-changed=PATH");
        println!("cargo:rerun-if-env-changed=NVCC_CCBIN");
        let original_probe = Compilation::probe(
            archs.dry_run_arch,
            probe.clone(),
            out.join(format!("clmad_probe_{}.cubin", archs.dry_run_arch)),
            &CompilationPaths::Original,
        )?;
        let discovered = original_probe
            .dry_run(&nvcc)
            .and_then(|run| Ok(ToolIdentity::identify(nvcc_cache::host_compiler(&run)?)?));
        match discovered {
            Ok(compiler) => {
                watch(&compiler.executable);
                Some(compiler)
            }
            Err(error) => {
                bypass(format!("host compiler discovery failed: {error}"));
                cache_root = None;
                None
            }
        }
    } else {
        None
    };
    let paths = if cache_root.is_some() {
        CompilationPaths::Cached {
            manifest: &manifest,
            out: &out,
        }
    } else {
        CompilationPaths::Original
    };
    let mut probes = archs
        .probe_arches
        .iter()
        .copied()
        .map(|arch| {
            Compilation::probe(
                arch,
                probe.clone(),
                out.join(format!("clmad_probe_{arch}.cubin")),
                &paths,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(compiler) = &host_compiler {
        for plan in &mut probes {
            plan.pin_host_compiler(&compiler.executable);
        }
    }
    let lib = root.join("lib64");
    let mut objects = Vec::new();
    let mut compilations = Vec::new();
    let mut preload = String::new();
    for &(source, path) in SOURCES {
        let object = out.join(format!("{source}.o"));
        compilations.push((source, PathBuf::from(path), object.clone()));
        objects.push(object);
        writeln!(preload, "extern \"C\" int binary_jolt_preload_{source}();")?;
    }
    for &(source, path) in DEVICE_SOURCES {
        if source == "prime_test" && env::var_os("CARGO_FEATURE_TEST_UTILS").is_none() {
            continue;
        }
        let object = out.join(format!("{source}.o"));
        compilations.push((source, PathBuf::from(path), object.clone()));
        objects.push(object);
    }
    preload.push_str("extern \"C\" int binary_jolt_preload_kernels() {\n  int status;\n");
    for &(source, _) in SOURCES {
        writeln!(
            preload,
            "  if ((status = binary_jolt_preload_{source}()) != 0) return status;"
        )?;
    }
    preload.push_str("  return 0;\n}\n");
    let path = out.join("preload.cu");
    fs::write(&path, preload)?;
    let object = out.join("preload.o");
    compilations.push(("preload", path, object.clone()));
    objects.push(object);
    let num_jobs = env::var("NUM_JOBS").ok();
    let fallback = thread::available_parallelism().map_or(1, usize::from);
    let targets = archs.targets(&TARGETS);
    let mut compilations = compilations
        .into_iter()
        .map(|(key, source, object)| Compilation::object(key, source, object, targets, &paths))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(compiler) = &host_compiler {
        for plan in &mut compilations {
            plan.pin_host_compiler(&compiler.executable);
        }
    }
    // One cache entry per translation unit: the probe cubins first, then each object.
    let plans: Vec<_> = probes.iter().chain(&compilations).collect();
    let toolchain = match (&cache_root, host_compiler) {
        (Some(_), Some(host_compiler)) => {
            match Toolchain::identify(&plans, &nvcc, host_compiler, num_jobs.as_deref(), fallback) {
                Ok(toolchain) => Some(toolchain),
                Err(error) => {
                    bypass(format!("toolchain identification failed: {error}"));
                    None
                }
            }
        }
        _ => None,
    };
    let cuda = manifest.join("cuda");
    let shared = toolchain
        .as_ref()
        .map(|toolchain| toolchain.shared(&cuda, &out));
    let mut caches: Vec<Option<(ObjectCache, Snapshot)>> = plans.iter().map(|_| None).collect();
    if let (Some(root), Some(shared)) = (&cache_root, &shared) {
        let entries = run_compilations(&plans, num_jobs.as_deref(), fallback, |plan| {
            let (dependencies, snapshot) = plan.snapshot(&nvcc, shared)?;
            let output = plan.output.file_name().ok_or_else(|| {
                IoError::new(ErrorKind::InvalidInput, "nvcc output has no filename")
            })?;
            let cache = ObjectCache::new(
                root.clone(),
                snapshot.key.clone(),
                vec![PathBuf::from(output)],
            )?;
            Ok((dependencies, cache, snapshot))
        })?;
        // Units share most headers; emit each dependency once. Generated files
        // in OUT_DIR stay in the keys, but Cargo watches their generators: this
        // script rewrites them, so watching them would dirty the next build.
        let mut emitted = BTreeSet::new();
        for dependency in entries.iter().flat_map(|(dependencies, ..)| dependencies) {
            if !dependency.starts_with(&out) && emitted.insert(dependency) {
                println!("cargo:rerun-if-changed={}", dependency.display());
            }
        }
        caches = entries
            .into_iter()
            .map(|(_, cache, snapshot)| Some((cache, snapshot)))
            .collect();
    }
    let mut restored = Vec::with_capacity(caches.len());
    for entry in &caches {
        restored.push(
            entry
                .as_ref()
                .map_or(Ok(false), |(cache, _)| cache.restore(&out))?,
        );
    }
    let mut withheld = Vec::new();
    // A restored cubin is the verdict of an identical earlier probe.
    for (((&arch, plan), entry), &hit) in archs
        .probe_arches
        .iter()
        .zip(&probes)
        .zip(&caches)
        .zip(&restored)
    {
        if !hit
            && compile_miss(plan, &nvcc, &out, entry.as_ref(), shared.as_ref(), || {
                plan.check_probe(&nvcc, full, arch)
            })?
        {
            withheld.push(plan);
        }
    }
    require_runtime(&lib)?;
    println!(
        "cargo:rerun-if-changed={}",
        lib.join("libcudart_static.a").display()
    );
    let mut misses = Vec::new();
    for ((plan, entry), &hit) in plans.iter().zip(&caches).zip(&restored).skip(probes.len()) {
        if !hit {
            misses.push((*plan, entry.as_ref()));
        }
    }
    let results = run_compilations(&misses, num_jobs.as_deref(), fallback, |(plan, entry)| {
        compile_miss(plan, &nvcc, &out, *entry, shared.as_ref(), || {
            plan.compile(&nvcc)
        })
    })?;
    for ((plan, _), skipped) in misses.iter().zip(results) {
        if skipped {
            withheld.push(plan);
        }
    }
    for plan in withheld {
        println!(
            "cargo:warning=binary-jolt-cuda: did not cache {}: its inputs or the toolchain changed during the build",
            plan.output.display()
        );
    }
    if cache_root.is_some() {
        let missed: Vec<_> = plans
            .iter()
            .zip(&restored)
            .filter_map(|(plan, &hit)| (!hit).then(|| plan.output.file_name()).flatten())
            .collect();
        let hits = plans.len() - missed.len();
        // Not a cargo directive: recorded in the build script's `output` file only.
        println!(
            "binary-jolt-cuda: nvcc cache: {hits} hits, {} misses {missed:?}",
            missed.len()
        );
    }
    // The archive is never cached: `ar` over every object (restored or compiled) is
    // cheap, and rebuilding it from scratch keeps no stale member.
    // The archiver is not part of any object key, but Cargo reruns this script
    // when it changes: `AR` or `PATH` selects another, or the selected one is
    // replaced in place.
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=PATH");
    let archiver = env::var_os("AR").unwrap_or_else(|| "ar".into());
    if let Some(executable) = nvcc_cache::resolve(
        Path::new(&archiver),
        &env::current_dir()?,
        &env::var_os("PATH").unwrap_or_default(),
    ) {
        watch(&executable);
    }
    let archive = out.join("libbinary_jolt_cuda_kernels.a");
    match fs::remove_file(&archive) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let archived = Command::new(&archiver)
        .arg("crs")
        .arg(&archive)
        .args(&objects)
        .output()?;
    if !archived.status.success() {
        return Err(fail(format!(
            "ar failed:\n{}",
            String::from_utf8_lossy(&archived.stderr)
        )));
    }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=binary_jolt_cuda_kernels");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    // nvcc's host stubs use C++ runtime support (guarded statics, unwinding).
    for system in ["stdc++", "dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={system}");
    }
    println!("cargo:rustc-env=BINARY_JOLT_CUDA_TOOLKIT={full}");
    Ok(())
}
