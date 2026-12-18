use std::collections::BTreeSet;
use std::ffi::{OsStr, OsString};
use std::fmt::Write;
use std::fs;
use std::fs::Metadata;
use std::io::{Error as IoError, ErrorKind, Result as IoResult};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use sha2::{Digest, Sha256};

const SCHEMA: &[u8] = b"binary-jolt-nvcc-cache-v4";
const MANIFEST: &str = "manifest";
static TEMPORARY_ID: AtomicU64 = AtomicU64::new(0);

/// Inputs that every translation unit shares: the toolchain, the environment,
/// and the two trees that name dependency paths relative to their roots.
pub struct SharedInputs<'a> {
    pub cuda: &'a Path,
    pub generated: &'a Path,
    pub host_os: &'a str,
    pub host_arch: &'a str,
    pub nvcc: &'a ToolIdentity,
    pub environment: &'a [(&'a str, Option<OsString>)],
    /// nvcc's own variable assignments from its `--dryrun` traces, such as
    /// `PTXAS_FLAGS`, which `nvcc.profile` may extend from the environment.
    pub driver_variables: &'a [(String, String)],
    pub host_compiler: &'a ToolIdentity,
    /// Every other program that code generation runs: what nvcc's `--dryrun`
    /// traces name (`cicc`, `ptxas`, `cudafe++`, `fatbinary`, ...) and the host
    /// compiler's `cc1plus` and `as`.
    pub tools: &'a [ToolIdentity],
    pub profile: Option<&'a [u8]>,
    /// `nvcc.profile`'s path, stamped before `profile` was read.
    pub profile_stamp: &'a Stamp,
}

impl SharedInputs<'_> {
    /// Whether nvcc, the host compiler, every tool and `nvcc.profile` are still
    /// the files, behind the same symlinks, that were stamped before the
    /// toolchain was identified.
    fn toolchain_unchanged(&self) -> bool {
        [self.nvcc, self.host_compiler]
            .into_iter()
            .chain(self.tools)
            .map(|tool| &tool.stamp)
            .chain([self.profile_stamp])
            .all(Stamp::holds)
    }
}

/// One translation unit: its source, exact argv, and `nvcc -M` dependency list.
pub struct KeyInputs<'a> {
    pub shared: &'a SharedInputs<'a>,
    pub source: &'a Path,
    pub command: &'a [OsString],
    pub dependencies: &'a [PathBuf],
}

/// An executable by invocation path, canonical path, SHA-256 of its bytes,
/// and `--version` output (empty for tools identified by their bytes alone).
#[derive(Clone)]
pub struct ToolIdentity {
    pub executable: PathBuf,
    pub canonical_path: PathBuf,
    pub digest: [u8; 32],
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// `executable`, stamped before its bytes and version were read. Not part
    /// of any key.
    pub stamp: Stamp,
}

/// What an `nvcc --dryrun` trace reports: nvcc's variable assignments in
/// order, the PATH it runs programs with, and each program it would run,
/// resolved to an executable, with its argument words.
pub struct DryRun {
    pub variables: Vec<(String, String)>,
    pub search_path: OsString,
    pub commands: Vec<(PathBuf, Vec<String>)>,
}

pub fn worker_count(num_jobs: Option<&str>, fallback: usize, tasks: usize) -> usize {
    num_jobs
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&jobs| jobs != 0)
        .unwrap_or(fallback.max(1))
        .min(tasks)
}

/// Parses `nvcc -M -MT nvcc-cache` output. CUDA 13.4 escapes whitespace but
/// emits `#` and `$` literally, unlike GNU Make's usual dependency escaping.
pub fn dependency_paths(output: &[u8], cwd: &Path) -> IoResult<Vec<PathBuf>> {
    let text = std::str::from_utf8(output).map_err(IoError::other)?;
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut paths = BTreeSet::new();
    for line in joined.lines().filter(|line| !line.trim().is_empty()) {
        let (target, inputs) = line.split_once(':').ok_or_else(|| {
            IoError::new(ErrorKind::InvalidData, "nvcc dependency rule has no target")
        })?;
        if target.trim() != "nvcc-cache" {
            return Err(IoError::new(
                ErrorKind::InvalidData,
                "unexpected nvcc dependency target",
            ));
        }
        let mut current = String::new();
        let mut chars = inputs.chars().peekable();
        while let Some(character) = chars.next() {
            if character == '\\' && chars.peek().is_some_and(|next| next.is_whitespace()) {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            } else if character.is_whitespace() {
                if !current.is_empty() {
                    let _ = paths.insert(cwd.join(&current));
                    current.clear();
                }
            } else {
                current.push(character);
            }
        }
        if !current.is_empty() {
            let _ = paths.insert(cwd.join(current));
        }
    }
    if paths.is_empty() {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            "nvcc returned no header dependencies",
        ));
    }
    Ok(paths.into_iter().collect())
}

fn shell_words(text: &str) -> IoResult<Vec<String>> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut quote = None;
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        match (quote, character) {
            (None, '\'' | '"') => quote = Some(character),
            (Some(delimiter), character) if character == delimiter => quote = None,
            (Some('\''), character) => current.push(character),
            (_, '\\') => {
                let next = chars.next().ok_or_else(|| {
                    IoError::new(ErrorKind::InvalidData, "truncated nvcc dry-run escape")
                })?;
                if quote == Some('"') && !matches!(next, '$' | '`' | '"' | '\\' | '\n') {
                    current.push('\\');
                }
                current.push(next);
            }
            (None, character) if character.is_whitespace() => {
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            }
            (_, character) => current.push(character),
        }
    }
    if quote.is_some() {
        return Err(IoError::new(
            ErrorKind::InvalidData,
            "unterminated nvcc dry-run quote",
        ));
    }
    if !current.is_empty() {
        words.push(current);
    }
    Ok(words)
}

pub fn is_executable(path: &Path) -> bool {
    let Ok(metadata) = fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn invalid(message: String) -> IoError {
    IoError::new(ErrorKind::InvalidData, message)
}

/// Finds `command` the way a shell would: a path with a directory part is
/// taken relative to `cwd`, a bare name is looked up in `search_path`.
pub fn resolve(command: &Path, cwd: &Path, search_path: &OsStr) -> Option<PathBuf> {
    if command.components().count() > 1 {
        return Some(cwd.join(command)).filter(|path| is_executable(path));
    }
    std::env::split_paths(search_path)
        .map(|directory| cwd.join(directory).join(command))
        .find(|path| is_executable(path))
}

/// `NAME=value` with a shell variable name, as nvcc prints its assignments.
fn assignment(line: &str) -> Option<(&str, &str)> {
    let (name, value) = line.split_once('=')?;
    let mut characters = name.chars();
    let valid = characters
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && characters.all(|character| character.is_ascii_alphanumeric() || character == '_');
    valid.then_some((name, value))
}

/// The value of an assignment such as `PATH="/a b:/c"`, unquoted.
fn unquote(value: &str) -> IoResult<String> {
    if !value.starts_with(['\'', '"']) {
        return Ok(value.to_owned());
    }
    let mut words = shell_words(value)?;
    if words.len() != 1 {
        return Err(invalid(format!(
            "ambiguous quoting in nvcc dry-run value {value}"
        )));
    }
    Ok(words.pop().unwrap_or_default())
}

/// Expands `$NAME` and `${NAME}` from earlier assignments; an unknown name or
/// a command substitution is an error.
fn expand(word: &str, variables: &[(String, String)]) -> IoResult<String> {
    let mut expanded = String::new();
    let mut rest = word;
    while let Some((before, after)) = rest.split_once('$') {
        expanded.push_str(before);
        let (name, tail) = match after.strip_prefix('{') {
            Some(braced) => braced
                .split_once('}')
                .ok_or_else(|| invalid(format!("unterminated variable in {word}")))?,
            None => after.split_at(
                after
                    .find(|character: char| {
                        !(character.is_ascii_alphanumeric() || character == '_')
                    })
                    .unwrap_or(after.len()),
            ),
        };
        let (_, value) = variables
            .iter()
            .rev()
            .find(|(known, _)| known == name)
            .ok_or_else(|| {
                invalid(format!(
                    "unexpanded variable in nvcc dry-run output: {word}"
                ))
            })?;
        expanded.push_str(&unquote(value)?);
        rest = tail;
    }
    expanded.push_str(rest);
    if expanded.contains('`') {
        return Err(invalid(format!(
            "command substitution in nvcc dry-run output: {word}"
        )));
    }
    Ok(expanded)
}

/// Parses `nvcc --dryrun` stderr. Programs are resolved with the PATH that nvcc
/// prints (including `nvcc.profile` changes) after expanding nvcc's variables,
/// as in `"$CICC_PATH/cicc"`. `rm` only deletes temporaries and is skipped; any
/// other program that cannot be resolved is an error.
pub fn dry_run(trace: &[u8], cwd: &Path, search_path: &OsStr) -> IoResult<DryRun> {
    let text = std::str::from_utf8(trace).map_err(IoError::other)?;
    let mut run = DryRun {
        variables: Vec::new(),
        search_path: search_path.to_owned(),
        commands: Vec::new(),
    };
    for line in text.lines().filter_map(|line| line.strip_prefix("#$ ")) {
        if let Some((name, value)) = assignment(line) {
            if name == "PATH" {
                run.search_path = expand(&unquote(value)?, &run.variables)?.into();
            }
            run.variables.push((name.to_owned(), value.to_owned()));
            continue;
        }
        let mut words = shell_words(line)?;
        let Some(first) = words.first_mut() else {
            continue;
        };
        let command = expand(first, &run.variables)?;
        if command == "rm" {
            continue;
        }
        let path = resolve(Path::new(&command), cwd, &run.search_path).ok_or_else(|| {
            IoError::new(
                ErrorKind::NotFound,
                format!("nvcc dry-run program {command} is not an executable on its PATH"),
            )
        })?;
        *first = command;
        run.commands.push((path, words));
    }
    Ok(run)
}

/// The host compiler of a dry run's preprocessing passes (`-E -x c++`). Keep
/// the invocation path's basename when pinning `-ccbin`; compiler drivers and
/// masquerading wrappers can depend on argv[0].
pub fn host_compiler(run: &DryRun) -> IoResult<PathBuf> {
    let mut selected = None;
    for (path, words) in &run.commands {
        if !words.iter().any(|word| word == "-E")
            || !words.windows(2).any(|pair| pair == ["-x", "c++"])
        {
            continue;
        }
        if selected.is_some_and(|selected| selected != path) {
            return Err(invalid(
                "nvcc selected different host compilers for preprocessing passes".into(),
            ));
        }
        selected = Some(path);
    }
    selected
        .cloned()
        .ok_or_else(|| invalid("nvcc dry-run output has no host preprocessing command".into()))
}

impl ToolIdentity {
    /// Identifies a tool by its paths, bytes, and `--version` output.
    pub fn identify(executable: PathBuf) -> IoResult<Self> {
        let tool = Self::file(executable)?;
        let version = Command::new(&tool.executable).arg("--version").output()?;
        if !version.status.success() {
            return Err(IoError::other(format!(
                "native tool {} --version failed: {}",
                tool.executable.display(),
                String::from_utf8_lossy(&version.stderr)
            )));
        }
        Ok(Self {
            stdout: version.stdout,
            stderr: version.stderr,
            ..tool
        })
    }

    /// Identifies a tool by its paths and bytes, without running it.
    pub fn file(executable: PathBuf) -> IoResult<Self> {
        Ok(Self {
            stamp: Stamp::read(&executable)?,
            canonical_path: fs::canonicalize(&executable)?,
            digest: Sha256::digest(fs::read(&executable)?).into(),
            executable,
            stdout: Vec::new(),
            stderr: Vec::new(),
        })
    }
}

fn frame(hasher: &mut Sha256, value: &[u8]) {
    hasher.update((value.len() as u64).to_le_bytes());
    hasher.update(value);
}

fn frame_tool(hasher: &mut Sha256, tool: &ToolIdentity) {
    for path in [&tool.executable, &tool.canonical_path] {
        frame(hasher, path.as_os_str().as_encoded_bytes());
    }
    frame(hasher, &tool.digest);
    frame(hasher, &tool.stdout);
    frame(hasher, &tool.stderr);
}

fn hex(digest: &[u8]) -> IoResult<String> {
    let mut key = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(&mut key, "{byte:02x}").map_err(IoError::other)?;
    }
    Ok(key)
}

/// Keys one translation unit. Every field, list count, and list item has an
/// unsigned 64-bit little-endian byte-length prefix. The unit's source and each
/// `nvcc -M` dependency are hashed by content, named relative to the CUDA or
/// generated tree when inside one; argv bytes are the exact arguments executed by
/// the build script, including argument boundaries. Files no dependency list
/// names do not enter the key, so editing one unit's source or exclusive header
/// leaves every other unit's key unchanged.
pub fn key(inputs: &KeyInputs<'_>) -> IoResult<String> {
    let shared = inputs.shared;
    let mut hasher = Sha256::new();
    frame(&mut hasher, SCHEMA);
    frame(&mut hasher, b"host-os");
    frame(&mut hasher, shared.host_os.as_bytes());
    frame(&mut hasher, b"host-arch");
    frame(&mut hasher, shared.host_arch.as_bytes());
    frame(&mut hasher, b"nvcc");
    frame_tool(&mut hasher, shared.nvcc);
    frame(&mut hasher, b"command");
    frame(&mut hasher, &(inputs.command.len() as u64).to_le_bytes());
    for argument in inputs.command {
        frame(&mut hasher, argument.as_encoded_bytes());
    }
    frame(&mut hasher, b"environment");
    frame(
        &mut hasher,
        &(shared.environment.len() as u64).to_le_bytes(),
    );
    for (name, value) in shared.environment {
        frame(&mut hasher, name.as_bytes());
        frame(&mut hasher, &[u8::from(value.is_some())]);
        if let Some(value) = value {
            frame(&mut hasher, value.as_encoded_bytes());
        }
    }
    frame(&mut hasher, b"driver-variables");
    frame(
        &mut hasher,
        &(shared.driver_variables.len() as u64).to_le_bytes(),
    );
    for (name, value) in shared.driver_variables {
        frame(&mut hasher, name.as_bytes());
        frame(&mut hasher, value.as_bytes());
    }
    frame(&mut hasher, b"source-and-dependencies");
    let cuda = fs::canonicalize(shared.cuda)?;
    let generated = fs::canonicalize(shared.generated)?;
    let mut dependencies = BTreeSet::new();
    for path in
        std::iter::once(inputs.source).chain(inputs.dependencies.iter().map(PathBuf::as_path))
    {
        let canonical = fs::canonicalize(path)?;
        let (category, name) = if let Ok(relative) = canonical.strip_prefix(&generated) {
            (b"generated".as_slice(), relative.to_path_buf())
        } else if let Ok(relative) = canonical.strip_prefix(&cuda) {
            (b"cuda".as_slice(), relative.to_path_buf())
        } else {
            (b"external".as_slice(), canonical.clone())
        };
        let _ = dependencies.insert((category, name, canonical));
    }
    frame(&mut hasher, &(dependencies.len() as u64).to_le_bytes());
    for (category, name, path) in dependencies {
        frame(&mut hasher, category);
        frame(&mut hasher, name.as_os_str().as_encoded_bytes());
        frame(&mut hasher, &fs::read(path)?);
    }
    frame(&mut hasher, b"host-compiler");
    frame_tool(&mut hasher, shared.host_compiler);
    frame(&mut hasher, b"tools");
    frame(&mut hasher, &(shared.tools.len() as u64).to_le_bytes());
    for tool in shared.tools {
        frame_tool(&mut hasher, tool);
    }
    frame(&mut hasher, b"nvcc-profile");
    frame(&mut hasher, &[u8::from(shared.profile.is_some())]);
    if let Some(bytes) = shared.profile {
        frame(&mut hasher, bytes);
    }
    hex(&hasher.finalize())
}

/// One directory entry passed while resolving a path.
#[derive(Clone, PartialEq, Eq)]
struct Entry {
    path: PathBuf,
    /// Device and inode, on Unix.
    identity: (u64, u64),
    /// Size, modification time and, on Unix, status-change time, which tools
    /// cannot set back. `None` for a directory, whose times move whenever the
    /// build writes a file into it.
    written: Option<(u64, SystemTime, (i64, i64))>,
    /// The target, for a symlink.
    target: Option<PathBuf>,
}

impl Entry {
    fn new(path: PathBuf, metadata: &Metadata, target: Option<PathBuf>) -> IoResult<Self> {
        #[cfg(unix)]
        let (identity, changed) = {
            use std::os::unix::fs::MetadataExt;
            (
                (metadata.dev(), metadata.ino()),
                (metadata.ctime(), metadata.ctime_nsec()),
            )
        };
        #[cfg(not(unix))]
        let (identity, changed) = ((0, 0), (0, 0));
        let written = if metadata.is_dir() {
            None
        } else {
            Some((metadata.len(), metadata.modified()?, changed))
        };
        Ok(Self {
            path,
            identity,
            written,
            target,
        })
    }
}

/// Which file a path opens and how it gets there: every directory, symlink
/// (with its target) and file passed while resolving it, read without following
/// links. Writing the file, or replacing or retargeting any link on the way,
/// changes the stamp even if a later change restores the old bytes and target.
/// A path that does not exist is stamped with its last directory's times, so
/// creating and then removing it also shows.
#[derive(Clone, PartialEq, Eq)]
pub struct Stamp {
    path: PathBuf,
    entries: Vec<Entry>,
}

impl Stamp {
    pub fn read(path: &Path) -> IoResult<Self> {
        let mut rest = std::path::absolute(path)?;
        let mut walked = PathBuf::new();
        let mut entries = Vec::new();
        let mut links = 0;
        loop {
            let mut components = rest.components();
            let Some(component) = components.next() else {
                break;
            };
            let mut tail = components.as_path().to_owned();
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    let _ = walked.pop();
                }
                Component::Normal(name) => {
                    let next = walked.join(name);
                    let metadata = match fs::symlink_metadata(&next) {
                        Ok(metadata) => metadata,
                        Err(error) if error.kind() == ErrorKind::NotFound => {
                            let modified = fs::metadata(&walked)?.modified()?;
                            entries.push(Entry {
                                path: next,
                                identity: (0, 0),
                                written: Some((0, modified, (0, 0))),
                                target: None,
                            });
                            break;
                        }
                        Err(error) => return Err(error),
                    };
                    if metadata.is_symlink() {
                        links += 1;
                        if links > 40 {
                            return Err(invalid(format!(
                                "too many symlinks in {}",
                                path.display()
                            )));
                        }
                        let target = fs::read_link(&next)?;
                        tail = target.join(tail);
                        entries.push(Entry::new(next, &metadata, Some(target))?);
                    } else {
                        entries.push(Entry::new(next.clone(), &metadata, None)?);
                        walked = next;
                    }
                }
                root => walked.push(root),
            }
            rest = tail;
        }
        Ok(Self {
            path: path.to_owned(),
            entries,
        })
    }

    /// Whether the path still resolves as it did when stamped.
    pub fn holds(&self) -> bool {
        Self::read(&self.path).is_ok_and(|now| now == *self)
    }
}

/// A unit's key, with a [`Stamp`] of each file it hashes taken before hashing.
/// Two snapshots of a unit are equal only if no input was written, and no link
/// to it replaced, between the first one's stamps and the second one's hashing.
#[derive(PartialEq, Eq)]
pub struct Snapshot {
    pub key: String,
    stamps: Vec<Stamp>,
}

pub fn snapshot(inputs: &KeyInputs<'_>) -> IoResult<Snapshot> {
    let stamps = std::iter::once(inputs.source)
        .chain(inputs.dependencies.iter().map(PathBuf::as_path))
        .map(Stamp::read)
        .collect::<IoResult<_>>()?;
    Ok(Snapshot {
        key: key(inputs)?,
        stamps,
    })
}

/// Compiles a cache miss and publishes its output under `before.key` only if,
/// after compilation, `rescan` returns an equal snapshot and `shared`'s
/// toolchain files are unchanged since they were identified. Otherwise the
/// output may not match the key, and it stays out of the cache. Returns whether
/// the output was published.
pub fn compile_and_publish<E: From<IoError>>(
    cache: &ObjectCache,
    out: &Path,
    shared: &SharedInputs<'_>,
    before: &Snapshot,
    compile: impl FnOnce() -> Result<(), E>,
    rescan: impl FnOnce() -> Option<Snapshot>,
) -> Result<bool, E> {
    compile()?;
    if rescan().as_ref() != Some(before) || !shared.toolchain_unchanged() {
        return Ok(false);
    }
    cache.store(out)?;
    Ok(true)
}

pub struct ObjectCache {
    root: PathBuf,
    key: String,
    outputs: Vec<PathBuf>,
}

struct PrivateDirectory(PathBuf);

impl PrivateDirectory {
    fn new(root: &Path) -> IoResult<Self> {
        loop {
            let id = TEMPORARY_ID.fetch_add(1, Ordering::Relaxed);
            let path = root.join(format!(".tmp-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }
}

impl Drop for PrivateDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn read_file(path: &Path) -> IoResult<Option<Vec<u8>>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && metadata.len() != 0 => {}
        Ok(_) => return Ok(None),
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    }
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

impl ObjectCache {
    pub fn new(root: PathBuf, key: String, outputs: Vec<PathBuf>) -> IoResult<Self> {
        if root.as_os_str().is_empty()
            || key.is_empty()
            || !key.bytes().all(|byte| byte.is_ascii_hexdigit())
            || outputs.is_empty()
            || outputs.iter().any(|path| {
                let mut components = path.components();
                !matches!(components.next(), Some(Component::Normal(_)))
                    || components.next().is_some()
                    || path == Path::new(MANIFEST)
            })
        {
            return Err(IoError::new(
                ErrorKind::InvalidInput,
                "invalid nvcc cache root, key, or output filenames",
            ));
        }
        Ok(Self { root, key, outputs })
    }

    fn read_outputs(&self, directory: &Path) -> IoResult<Option<Vec<Vec<u8>>>> {
        let mut contents = Vec::with_capacity(self.outputs.len());
        for output in &self.outputs {
            let Some(bytes) = read_file(&directory.join(output))? else {
                return Ok(None);
            };
            contents.push(bytes);
        }
        Ok(Some(contents))
    }

    fn manifest(&self, contents: &[Vec<u8>]) -> Vec<u8> {
        let mut hasher = Sha256::new();
        frame(&mut hasher, SCHEMA);
        frame(&mut hasher, self.key.as_bytes());
        frame(&mut hasher, &(self.outputs.len() as u64).to_le_bytes());
        for (output, bytes) in self.outputs.iter().zip(contents) {
            frame(&mut hasher, output.as_os_str().as_encoded_bytes());
            frame(&mut hasher, &(bytes.len() as u64).to_le_bytes());
            frame(&mut hasher, &Sha256::digest(bytes));
        }
        hasher.finalize().to_vec()
    }

    fn read_entry(&self) -> IoResult<Option<Vec<Vec<u8>>>> {
        let directory = self.root.join(&self.key);
        let Some(manifest) = read_file(&directory.join(MANIFEST))? else {
            return Ok(None);
        };
        let Some(contents) = self.read_outputs(&directory)? else {
            return Ok(None);
        };
        if manifest != self.manifest(&contents) {
            return Ok(None);
        }
        Ok(Some(contents))
    }

    /// Validates the complete object set before copying any output. Missing,
    /// incomplete, or corrupt entries are misses; other I/O errors are returned.
    pub fn restore(&self, out: &Path) -> IoResult<bool> {
        let Some(contents) = self.read_entry()? else {
            return Ok(false);
        };
        for (output, bytes) in self.outputs.iter().zip(contents) {
            fs::write(out.join(output), bytes)?;
        }
        Ok(true)
    }

    /// Publishes only complete object sets by directory rename. A concurrent
    /// complete entry wins; invalid old entries are quarantined before replacement.
    pub fn store(&self, out: &Path) -> IoResult<()> {
        let Some(contents) = self.read_outputs(out)? else {
            return Err(IoError::new(
                ErrorKind::InvalidData,
                "cannot cache an incomplete nvcc output set",
            ));
        };
        fs::create_dir_all(&self.root)?;
        let temporary = PrivateDirectory::new(&self.root)?;
        for (output, bytes) in self.outputs.iter().zip(&contents) {
            fs::write(temporary.0.join(output), bytes)?;
        }
        fs::write(temporary.0.join(MANIFEST), self.manifest(&contents))?;
        let entry = self.root.join(&self.key);
        loop {
            match fs::rename(&temporary.0, &entry) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    if self.read_entry()?.is_some() {
                        return Ok(());
                    }
                    let quarantine = PrivateDirectory::new(&self.root)?;
                    match fs::rename(&entry, quarantine.0.join("invalid")) {
                        Ok(()) => {}
                        Err(race) if race.kind() == ErrorKind::NotFound => {
                            if !matches!(
                                error.kind(),
                                ErrorKind::AlreadyExists | ErrorKind::DirectoryNotEmpty
                            ) {
                                return Err(error);
                            }
                        }
                        Err(_) => return Err(error),
                    }
                }
            }
        }
    }
}
