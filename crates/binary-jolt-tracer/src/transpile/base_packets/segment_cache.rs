use std::{
    collections::HashMap,
    env,
    env::consts::{ARCH, OS},
    fs::{self, DirBuilder, File, OpenOptions, Permissions},
    io::{ErrorKind, Read},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::{self, Path, PathBuf},
    process::{self, Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, LazyLock, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use binary_jolt_arith::{KeccakCallExt, Variant};
use binary_jolt_isa::{BigintFlavour, DecodeMode, KeccakCall, PortCall, INSTRUCTION_BYTES};
use blake3::{Hash, Hasher};
use common::{constants::RAM_START_ADDRESS, protected_words::ProtectedWords};

use super::{
    release::BaseKey, NativeBasePlan, NativeSegmentOptimization, NativeSegmentOptions,
    NativeSegmentProgram, WRITE,
};
use crate::{
    segment::{RecordDomains, PAGE_WORDS, SEGMENT_ROWS},
    transpile::{
        compile::{compile_flags, compiler_command, SEGMENT_COMPILER},
        generate::BASE_REGION_SHIFT,
        node::cache::TranslationCache,
        CompileTimings, Optimization, TranspileError, TranspiledProgram,
    },
    BinaryJoltProgram,
};

const DISK_CACHE_DOMAIN: &[u8] = b"jolt-native-segment-disk-cache-v1\0";
const CACHE_DIR_ENV: &str = "BINARY_JOLT_SCOUT_CACHE_DIR";
const CLANG_IDENTITY_TIMEOUT: Duration = Duration::from_secs(5);

static SEGMENTS: LazyLock<TranslationCache<SegmentKey>> = LazyLock::new(TranslationCache::new);
static CLANG_IDENTITIES: LazyLock<Mutex<HashMap<(u8, bool), Hash>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

#[expect(
    unused_results,
    reason = "Hasher::update returns the hasher for chaining"
)]
pub(super) static GENERATOR_FINGERPRINT: LazyLock<Hash> = LazyLock::new(|| {
    let sources: &[&[u8]] = &[
        include_bytes!("../compile.rs"),
        include_bytes!("../generate.rs"),
        include_bytes!("../generate/access.rs"),
        include_bytes!("../generate/base.rs"),
        include_bytes!("../generate/base_access.h"),
        include_bytes!("../generate/base_memory.c"),
        include_bytes!("../generate/dispatch.rs"),
        include_bytes!("../generate/segment.rs"),
        include_bytes!("../generate/segment/access.h"),
        include_bytes!("../generate/segment/bigint.h"),
        include_bytes!("../generate/segment/bigint.rs"),
        include_bytes!("../generate/segment/gf.h"),
        include_bytes!("../generate/segment/keccak.h"),
        include_bytes!("../generate/segment/port.c"),
        include_bytes!("../generate/segment/reachability.rs"),
        include_bytes!("execution/segment.rs"),
    ];
    let mut hasher = Hasher::new();
    for source in sources {
        hasher.update(&(source.len() as u64).to_le_bytes());
        hasher.update(source);
    }
    // Values emitted into C whose definitions live outside the generator.
    for value in [
        RAM_START_ADDRESS,
        WRITE,
        PAGE_WORDS,
        u64::from(u64::BITS),
        INSTRUCTION_BYTES,
    ] {
        hasher.update(&value.to_le_bytes());
    }
    let calls = KeccakCall::ALL
        .into_iter()
        .map(PortCall::Keccak)
        .chain(BigintFlavour::all().map(PortCall::Bigint));
    for call in calls {
        hasher.update(&call.advice_code().to_le_bytes());
        for port in call.ports() {
            hasher.update(&[port.base_register, u8::from(port.access.writes())]);
            hasher.update(&port.ram_first_word.to_le_bytes());
            hasher.update(&port.words.to_le_bytes());
        }
        match call {
            PortCall::Bigint(flavour) => {
                hasher.update(&flavour.prime_slot().to_le_bytes());
                hasher.update(&[u8::from(flavour.is_inverse())]);
                for limb in flavour.modulus() {
                    hasher.update(&limb.to_le_bytes());
                }
            }
            PortCall::Keccak(flavour) => {
                for slot in [8, 16] {
                    hasher.update(&flavour.initialization_constant(slot).to_le_bytes());
                }
            }
        }
    }
    hasher.finalize()
});

unsafe extern "C" {
    fn geteuid() -> u32;
}

pub(super) fn current_euid() -> u32 {
    // SAFETY: POSIX geteuid has no preconditions and never fails.
    unsafe { geteuid() }
}

/// The loaded libraries never leave this process. The target, generator and ABI
/// are fixed, and a lookup never invokes Clang or loads bytes from disk.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct SegmentKey {
    base: BaseKey,
    capture: Hash,
}

pub(crate) fn has_segments() -> bool {
    SEGMENTS.has_entries()
}

impl NativeSegmentOptions<'_> {
    pub(super) fn hot_regions(self) -> Vec<u64> {
        let mut regions: Vec<_> = self
            .hot_pcs
            .iter()
            .map(|pc| pc >> BASE_REGION_SHIFT)
            .collect();
        regions.sort_unstable();
        regions.dedup();
        regions
    }
}

#[expect(
    unused_results,
    reason = "Hasher::update returns the hasher for chaining"
)]
pub(crate) fn segment_key(
    program: &BinaryJoltProgram,
    mode: DecodeMode,
    plan: NativeBasePlan<'_>,
    protected: Option<&ProtectedWords>,
    domains: &RecordDomains,
    options: NativeSegmentOptions<'_>,
) -> SegmentKey {
    let mut capture = Hasher::new();
    capture.update(&[
        u8::from(matches!(plan, NativeBasePlan::Fixture(_))),
        options.optimization as u8,
        u8::from(options.native_tuning),
        u8::from(protected.is_some()),
    ]);
    if let Some(words) = protected {
        capture.update(&words.ranges().len().to_le_bytes());
        for range in words.ranges() {
            capture.update(&range.start.to_le_bytes());
            capture.update(&range.end.to_le_bytes());
        }
    }
    capture.update(&domains.count().to_le_bytes());
    capture.update(&domains.straddles());
    capture.update(&domains.starts().len().to_le_bytes());
    for &(pc, domain) in domains.starts() {
        capture.update(&pc.to_le_bytes());
        capture.update(&[u8::from(domain.is_some()), domain.unwrap_or_default()]);
    }
    let regions = options.hot_regions();
    capture.update(&regions.len().to_le_bytes());
    for region in regions {
        capture.update(&region.to_le_bytes());
    }
    for row in plan.decoded_rows().iter().filter(|row| row.call.is_some()) {
        capture.update(&[u8::from(row.variant == Some(Variant::ADVICE))]);
    }
    SegmentKey {
        base: BaseKey::for_binary_program(program, mode, plan),
        capture: capture.finalize(),
    }
}

impl SegmentKey {
    pub(super) const fn image_hash(self) -> Hash {
        self.base.image
    }

    pub(crate) fn lookup(self) -> Option<Arc<TranspiledProgram>> {
        SEGMENTS.lookup(&self)
    }

    pub(crate) fn get_or_load(
        self,
        load: impl FnOnce() -> Result<TranspiledProgram, TranspileError>,
    ) -> Result<(Arc<TranspiledProgram>, CompileTimings), TranspileError> {
        let (native, timings, _) = SEGMENTS.get_or_load(self, Instant::now(), load)?;
        Ok((native, timings))
    }

    pub(super) fn disk_cache_path(
        self,
        optimization: Optimization,
        native_tuning: bool,
        populate: bool,
    ) -> Result<Option<PathBuf>, TranspileError> {
        let Some(cache_dir) = resolve_cache_dir(populate)? else {
            return Ok(None);
        };
        let compiler = clang_identity(optimization, native_tuning)?;
        let digest = self.disk_digest(compiler);
        Ok(Some(
            cache_dir.join(format!("segment-{}.so", digest.to_hex())),
        ))
    }

    #[expect(
        unused_results,
        reason = "Hasher::update returns the hasher for chaining"
    )]
    fn disk_digest(self, compiler: Hash) -> Hash {
        let mut digest = Hasher::new();
        digest.update(DISK_CACHE_DOMAIN);
        digest.update(self.base.image.as_bytes());
        digest.update(self.base.plan.as_bytes());
        digest.update(self.capture.as_bytes());
        digest.update(compiler.as_bytes());
        digest.update(GENERATOR_FINGERPRINT.as_bytes());
        digest.update(ARCH.as_bytes());
        digest.update(b"\0");
        digest.update(OS.as_bytes());
        digest.update(b"\0");
        digest.update(&(SEGMENT_ROWS as u64).to_le_bytes());
        digest.finalize()
    }
}

pub(super) fn is_safe_cached_library(path: &Path) -> bool {
    let euid = current_euid();
    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(parent_meta) = fs::symlink_metadata(parent) else {
        return false;
    };
    if !parent_meta.is_dir() || parent_meta.uid() != euid || parent_meta.mode() & 0o022 != 0 {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    meta.is_file() && meta.uid() == euid && meta.mode() & 0o022 == 0
}

fn resolve_cache_dir(populate: bool) -> Result<Option<PathBuf>, TranspileError> {
    let root = if let Some(explicit) = env::var_os(CACHE_DIR_ENV) {
        if explicit.is_empty() {
            return Ok(None);
        }
        PathBuf::from(explicit)
    } else if let Some(xdg) = env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        PathBuf::from(xdg).join("binary-jolt").join("native-scout")
    } else if let Some(home) = env::var_os("HOME").filter(|v| !v.is_empty()) {
        PathBuf::from(home)
            .join(".cache")
            .join("binary-jolt")
            .join("native-scout")
    } else {
        env::temp_dir().join(format!("binary-jolt-native-scout-{}", current_euid()))
    };
    let root = path::absolute(root)?;
    if populate {
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(&root)?;
    }
    let meta = fs::symlink_metadata(&root)?;
    if !meta.is_dir() || meta.uid() != current_euid() {
        return Ok(None);
    }
    if meta.mode() & 0o077 != 0
        && (!populate || fs::set_permissions(&root, Permissions::from_mode(0o700)).is_err())
    {
        return Ok(None);
    }
    if !populate && fs::read_dir(&root)?.next().is_none() {
        return Ok(None);
    }
    Ok(Some(root))
}

fn clang_identity_command(optimization: Optimization, native_tuning: bool) -> Command {
    // Clang's dry run reports the version, triple and resolved cc1 CPU/features.
    // Compiler file metadata alone can stay unchanged across a VM migration.
    // Run in the same fixed directory as real compilation so wrapper/cwd lookup matches.
    let mut command = compiler_command(SEGMENT_COMPILER);
    let _ = command
        .args(compile_flags(optimization, native_tuning).filter(|flag| *flag != "-shared"))
        .args(["-###", "-c", "-x", "c", "/dev/null", "-o", "/dev/null"]);
    command
}

pub(super) const fn segment_optimization(optimization: NativeSegmentOptimization) -> Optimization {
    match optimization {
        NativeSegmentOptimization::O1 => Optimization::O1,
        NativeSegmentOptimization::O2 => Optimization::O2,
        NativeSegmentOptimization::O3 => Optimization::O3,
    }
}

fn clang_identity(optimization: Optimization, native_tuning: bool) -> Result<Hash, TranspileError> {
    clang_identity_with_cancel(optimization, native_tuning, None)
}

fn open_stderr_capture_files() -> Result<(File, File), TranspileError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = env::temp_dir();
    loop {
        let path = dir.join(format!(
            "binary-jolt-clang-probe-{}-{}",
            process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Ok(writer) => {
                let reader = File::open(&path);
                let _ = fs::remove_file(&path);
                return Ok((reader?, writer));
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
    }
}

fn capture_command_stderr(
    mut command: Command,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> Result<(ExitStatus, Vec<u8>), TranspileError> {
    // Capture stderr in an unlinked file instead of a pipe so large output
    // cannot stall the child and a descendant keeping stderr open cannot block
    // reading past the child's exit or deadline.
    let (reader, writer) = open_stderr_capture_files()?;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(writer))
        .spawn()?;
    let deadline = Instant::now() + timeout;
    let mut wait_step = Duration::from_millis(1);
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(TranspileError::Compile(
                "compiler identity check cancelled".into(),
            ));
        }
        let now = Instant::now();
        if now >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err(TranspileError::Compile(
                "compiler identity check timed out".into(),
            ));
        }
        thread::sleep(wait_step.min(deadline.saturating_duration_since(now)));
        wait_step = (wait_step * 2).min(Duration::from_millis(10));
    };
    let mut stderr = Vec::new();
    let _ = reader.take(256 * 1024).read_to_end(&mut stderr)?;
    Ok((status, stderr))
}

fn clang_identity_with_cancel(
    optimization: Optimization,
    native_tuning: bool,
    cancel: Option<&AtomicBool>,
) -> Result<Hash, TranspileError> {
    let cache_key = (optimization as u8, native_tuning);
    if let Ok(guard) = CLANG_IDENTITIES.lock() {
        if let Some(&hash) = guard.get(&cache_key) {
            return Ok(hash);
        }
    }
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(TranspileError::Compile(
            "compiler identity check cancelled".into(),
        ));
    }
    let (status, stderr) = capture_command_stderr(
        clang_identity_command(optimization, native_tuning),
        CLANG_IDENTITY_TIMEOUT,
        cancel,
    )?;
    if !status.success()
        || !stderr
            .windows(b"-target-cpu".len())
            .any(|window| window == b"-target-cpu")
    {
        return Err(TranspileError::Compile(
            String::from_utf8_lossy(&stderr).into_owned(),
        ));
    }
    let computed = compiler_digest(optimization, native_tuning, &stderr);
    if let Ok(mut guard) = CLANG_IDENTITIES.lock() {
        let _ = guard.insert(cache_key, computed);
    }
    Ok(computed)
}

impl NativeSegmentProgram {
    /// Pre-populates the in-process compiler identity and generator fingerprint
    /// caches so a later `load_disk_cached` avoids spawning `clang -###` on the
    /// scout thread.
    pub fn warm_compiler_identity(options: NativeSegmentOptions<'_>) {
        let _ = *GENERATOR_FINGERPRINT;
        let _ = clang_identity(
            segment_optimization(options.optimization),
            options.native_tuning,
        );
    }

    /// Pre-populates the compiler identity and generator fingerprint caches
    /// until `cancel` is set, bounding optional startup warmup.
    pub fn warm_compiler_identity_until(options: NativeSegmentOptions<'_>, cancel: &AtomicBool) {
        let _ = *GENERATOR_FINGERPRINT;
        let _ = clang_identity_with_cancel(
            segment_optimization(options.optimization),
            options.native_tuning,
            Some(cancel),
        );
    }

    /// Reports whether the compiler identity for `options` is already cached in process.
    pub fn has_warm_compiler_identity(options: NativeSegmentOptions<'_>) -> bool {
        let optimization = segment_optimization(options.optimization);
        CLANG_IDENTITIES
            .lock()
            .is_ok_and(|guard| guard.contains_key(&(optimization as u8, options.native_tuning)))
    }
}

enum CompilationDirArg {
    None,
    Joined,
    Separate,
}

fn is_horizontal_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t')
}

fn scan_token(line: &[u8], start: usize) -> usize {
    let mut index = start;
    let mut in_quotes = false;
    while index < line.len() {
        match line[index] {
            b' ' | b'\t' if !in_quotes => break,
            b'\\' if in_quotes && index + 1 < line.len() => index += 2,
            b'"' => {
                in_quotes = !in_quotes;
                index += 1;
            }
            _ => index += 1,
        }
    }
    index
}

fn classify_compilation_dir_arg(token: &[u8]) -> CompilationDirArg {
    let arg = token
        .strip_prefix(b"\"")
        .and_then(|rest| rest.strip_suffix(b"\""))
        .unwrap_or(token);
    if arg.starts_with(b"-fdebug-compilation-dir=")
        || arg.starts_with(b"-fcoverage-compilation-dir=")
    {
        CompilationDirArg::Joined
    } else if arg == b"-fdebug-compilation-dir" || arg == b"-fcoverage-compilation-dir" {
        CompilationDirArg::Separate
    } else {
        CompilationDirArg::None
    }
}

#[expect(
    unused_results,
    reason = "Hasher::update returns the hasher for chaining"
)]
fn hash_compiler_report(identity: &mut Hasher, report: &[u8]) {
    for line in report.split_inclusive(|&byte| byte == b'\n') {
        let (body, ending) = if let Some(rest) = line.strip_suffix(b"\r\n") {
            (rest, &b"\r\n"[..])
        } else if let Some(rest) = line.strip_suffix(b"\n") {
            (rest, &b"\n"[..])
        } else {
            (line, &b""[..])
        };
        let mut pos = 0;
        let mut emitted_any = false;
        while pos < body.len() {
            let ws_start = pos;
            while pos < body.len() && is_horizontal_space(body[pos]) {
                pos += 1;
            }
            let tok_start = pos;
            if tok_start == body.len() {
                identity.update(&body[ws_start..]);
                break;
            }
            let tok_end = scan_token(body, tok_start);
            let drop_end = match classify_compilation_dir_arg(&body[tok_start..tok_end]) {
                CompilationDirArg::None => {
                    identity.update(&body[ws_start..tok_end]);
                    emitted_any = true;
                    pos = tok_end;
                    continue;
                }
                CompilationDirArg::Joined => tok_end,
                CompilationDirArg::Separate => {
                    let mut next = tok_end;
                    while next < body.len() && is_horizontal_space(body[next]) {
                        next += 1;
                    }
                    if next < body.len() {
                        scan_token(body, next)
                    } else {
                        tok_end
                    }
                }
            };
            pos = drop_end;
            if !emitted_any {
                identity.update(&body[ws_start..tok_start]);
                while pos < body.len() && is_horizontal_space(body[pos]) {
                    pos += 1;
                }
            }
        }
        identity.update(ending);
    }
}

#[expect(
    unused_results,
    reason = "Hasher::update returns the hasher for chaining"
)]
fn compiler_digest(optimization: Optimization, native_tuning: bool, target: &[u8]) -> Hash {
    let mut identity = Hasher::new();
    // Profiled segments can also contain cold shards compiled at O1.
    for level in [optimization, Optimization::O1] {
        for flag in compile_flags(level, native_tuning) {
            identity.update(flag.as_bytes());
            identity.update(b"\0");
        }
    }
    hash_compiler_report(&mut identity, target);
    identity.finalize()
}

// keep: (b) a VM can lose native CPU features without changing its compiler.
#[test]
fn native_target_features_change_the_disk_key() {
    let hash = blake3::hash(b"fixture");
    let key = SegmentKey {
        base: BaseKey {
            image: hash,
            plan: hash,
        },
        capture: hash,
    };
    let digest = |feature| {
        let report = format!("clang version 18\n-target-cpu generic -target-feature {feature}");
        key.disk_digest(compiler_digest(Optimization::O1, true, report.as_bytes()))
    };
    assert_ne!(digest("+aes"), digest("-aes"));
}

// keep: (b) the process working directory must not invalidate the native scout cache key.
#[test]
fn compilation_dir_does_not_change_the_disk_key() {
    use std::thread;

    use crate::transpile::compile::{
        create_temp_dir, link_command, object_command, single_unit_command, COMPILER_WORKING_DIR,
    };

    const IDENTITY_OUT_ENV: &str = "BINARY_JOLT_TEST_CLANG_IDENTITY_OUT";
    if let Some(out) = env::var_os(IDENTITY_OUT_ENV) {
        let hash = clang_identity(Optimization::O1, false).unwrap();
        fs::write(out, hash.as_bytes()).unwrap();
        return;
    }

    let hash = blake3::hash(b"fixture");
    let key = SegmentKey {
        base: BaseKey {
            image: hash,
            plan: hash,
        },
        capture: hash,
    };
    let digest = |report: &[u8]| key.disk_digest(compiler_digest(Optimization::O1, false, report));
    let joined = |cwd: &str| {
        format!(
            "clang version 18\n\"-target-cpu\" \"x86-64\" \"-fdebug-compilation-dir={cwd}\" \
             \"-fcoverage-compilation-dir={cwd}\""
        )
    };
    let separate = |cwd: &str| {
        format!(
            "clang version 18\n\"-target-cpu\" \"x86-64\" \"-fdebug-compilation-dir\" \"{cwd}\" \
             \"-fcoverage-compilation-dir\" \"{cwd}\""
        )
    };
    assert_eq!(
        digest(joined("/workspace/bj").as_bytes()),
        digest(joined("/tmp/with spaces").as_bytes())
    );
    assert_eq!(
        digest(joined("/workspace/bj").as_bytes()),
        digest(separate("/tmp/with spaces").as_bytes())
    );
    assert_ne!(
        digest(b"clang version 18\n\"-target-cpu\" \"-DNOTE=-fdebug-compilation-dir=/a\""),
        digest(b"clang version 18\n\"-target-cpu\" \"-DNOTE=-fdebug-compilation-dir=/b\"")
    );
    assert_ne!(
        digest(b"clang version 18\n\"-target-cpu\" \"/opt/a b\""),
        digest(b"clang version 18\n\"-target-cpu\" \"/opt/a  b\"")
    );
    assert_ne!(
        digest(b"clang version 18\n\"-target-cpu\" \"\xff\""),
        digest(b"clang version 18\n\"-target-cpu\" \"\xfe\"")
    );

    let fixed = Some(Path::new(COMPILER_WORKING_DIR));
    assert_eq!(
        clang_identity_command(Optimization::O1, false).get_current_dir(),
        fixed
    );
    assert_eq!(
        single_unit_command(
            SEGMENT_COMPILER,
            Optimization::O1,
            false,
            Path::new("/tmp/a.c"),
            Path::new("/tmp/a.so"),
        )
        .get_current_dir(),
        fixed
    );
    assert_eq!(
        object_command(
            SEGMENT_COMPILER,
            Optimization::O1,
            false,
            Path::new("/tmp/a.c"),
            Path::new("/tmp/a.o"),
        )
        .get_current_dir(),
        fixed
    );
    assert_eq!(
        link_command(
            SEGMENT_COMPILER,
            &[PathBuf::from("/tmp/a.o")],
            Path::new("/tmp/a.so"),
        )
        .get_current_dir(),
        fixed
    );

    let dir = create_temp_dir(&env::temp_dir(), "compilation-dir").unwrap();
    let dir_a = dir.0.join("a");
    let dir_b = dir.0.join("dir with spaces");
    fs::create_dir(&dir_a).unwrap();
    fs::create_dir(&dir_b).unwrap();
    let test = thread::current();
    let probe = |cwd: &Path, name: &str| {
        let out = dir.0.join(name);
        let status = Command::new(env::current_exe().unwrap())
            .args(["--exact", test.name().unwrap()])
            .current_dir(cwd)
            .env(IDENTITY_OUT_ENV, &out)
            .status()
            .unwrap();
        assert!(status.success());
        fs::read(&out).unwrap()
    };
    assert_eq!(probe(&dir_a, "hash-a"), probe(&dir_b, "hash-b"));
}

// keep: (b) stderr capture does not stall on large stderr output or a descendant holding stderr open
#[test]
fn compiler_stderr_capture_handles_large_output_and_open_descendant() {
    let has_target_cpu = |bytes: &[u8]| {
        bytes
            .windows(b"-target-cpu".len())
            .any(|window| window == b"-target-cpu")
    };

    let mut large = Command::new("sh");
    let _ = large.args([
        "-c",
        "dd if=/dev/zero bs=1024 count=200 status=none 1>&2; printf 'x -target-cpu\\n' >&2",
    ]);
    let (status, stderr) = capture_command_stderr(large, Duration::from_secs(2), None).unwrap();
    assert!(status.success());
    assert!(stderr.len() >= 200 * 1024);
    assert!(has_target_cpu(&stderr));

    let mut descendant = Command::new("sh");
    let _ = descendant.args(["-c", "(sleep 3) & printf 'x -target-cpu\\n' >&2"]);
    let started = Instant::now();
    let (status, stderr) =
        capture_command_stderr(descendant, Duration::from_secs(2), None).unwrap();
    assert!(status.success());
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(has_target_cpu(&stderr));
}
