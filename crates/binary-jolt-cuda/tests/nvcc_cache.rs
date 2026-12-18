#![expect(clippy::unwrap_used, clippy::indexing_slicing)]

#[path = "../build/nvcc_cache.rs"]
mod nvcc_cache;

use std::ffi::{OsStr, OsString};
use std::fs;
use std::fs::Permissions;
use std::io::Result;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Barrier;
use std::thread;
use std::time::Duration;

use nvcc_cache::{KeyInputs, ObjectCache, SharedInputs, Snapshot, Stamp, ToolIdentity};

static FIXTURE_ID: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let id = FIXTURE_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "binary-jolt-nvcc-cache-test-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn directory(&self, name: &str) -> PathBuf {
        let directory = self.0.join(name);
        fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn write(&self, path: &str, bytes: &[u8]) {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn cache(&self, key: &str) -> ObjectCache {
        ObjectCache::new(
            self.0.join("cache"),
            key.to_owned(),
            [
                "first.o",
                "second.o",
                "probe.cubin",
                "libbinary_jolt_cuda_kernels.a",
            ]
            .into_iter()
            .map(PathBuf::from)
            .collect(),
        )
        .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct KeyFixture {
    fixture: Fixture,
    cuda: PathBuf,
    generated: PathBuf,
    host_os: &'static str,
    host_arch: &'static str,
    nvcc: ToolIdentity,
    environment: Vec<(&'static str, Option<OsString>)>,
    driver_variables: Vec<(String, String)>,
    host_compiler: ToolIdentity,
    tools: Vec<ToolIdentity>,
    profile: Option<Vec<u8>>,
    profile_stamp: Stamp,
    /// Per unit: source, argv, and `nvcc -M` dependencies, relative to the fixture.
    units: [(&'static str, Vec<OsString>, Vec<String>); 2],
}

fn words(words: &[&str]) -> Vec<OsString> {
    words.iter().map(OsString::from).collect()
}

fn tool(path: &str, version: &[u8]) -> ToolIdentity {
    ToolIdentity {
        executable: path.into(),
        canonical_path: format!("{path}-real").into(),
        digest: [7; 32],
        stdout: version.to_vec(),
        stderr: Vec::new(),
        stamp: Stamp::read(Path::new(path)).unwrap(),
    }
}

impl KeyFixture {
    fn new(reverse: bool) -> Self {
        let fixture = Fixture::new();
        let mut files = vec![
            ("cuda/a.cu", b"kernel a".as_slice()),
            ("cuda/a.cuh", b"header a".as_slice()),
            ("cuda/nested/common.cuh", b"common".as_slice()),
            ("cuda/unused.cuh", b"unused".as_slice()),
            ("generated/table.cuh", b"table".as_slice()),
            ("generated/preload.cu", b"preload".as_slice()),
            ("generated/b.hpp", b"header b".as_slice()),
        ];
        let mut a = vec![
            "cuda/a.cu",
            "cuda/a.cuh",
            "cuda/nested/common.cuh",
            "generated/table.cuh",
        ];
        let mut b = vec![
            "generated/preload.cu",
            "generated/b.hpp",
            "cuda/nested/common.cuh",
        ];
        if reverse {
            files.reverse();
            a.reverse();
            b.reverse();
        }
        for (path, bytes) in files {
            fixture.write(path, bytes);
        }
        let owned = |paths: Vec<&str>| paths.into_iter().map(String::from).collect();
        Self {
            cuda: fixture.0.join("cuda"),
            generated: fixture.0.join("generated"),
            fixture,
            host_os: "linux",
            host_arch: "x86_64",
            nvcc: tool("/cuda/bin/nvcc", b"nvcc release 13.4, V13.4.0\n"),
            environment: vec![
                ("CARGO_FEATURE_ROUTER_DIAGNOSTICS", Some("1".into())),
                ("NVCC_CCBIN", None),
            ],
            driver_variables: vec![("PTXAS_FLAGS".into(), String::new())],
            host_compiler: tool("/host/gcc", b"gcc 13.3.0\n"),
            tools: vec![
                tool("/cuda/bin/ptxas", b""),
                tool("/cuda/nvvm/bin/cicc", b""),
            ],
            profile: Some(b"INCLUDES=toolkit".to_vec()),
            profile_stamp: Stamp::read(Path::new("/cuda/bin/nvcc.profile")).unwrap(),
            units: [
                ("cuda/a.cu", words(&["-c", "ab", "c"]), owned(a)),
                (
                    "generated/preload.cu",
                    words(&["-o", "preload.o", "--threads", "2"]),
                    owned(b),
                ),
            ],
        }
    }

    fn shared(&self) -> SharedInputs<'_> {
        SharedInputs {
            cuda: &self.cuda,
            generated: &self.generated,
            host_os: self.host_os,
            host_arch: self.host_arch,
            nvcc: &self.nvcc,
            environment: &self.environment,
            driver_variables: &self.driver_variables,
            host_compiler: &self.host_compiler,
            tools: &self.tools,
            profile: self.profile.as_deref(),
            profile_stamp: &self.profile_stamp,
        }
    }

    fn try_key(&self, unit: usize) -> Result<String> {
        let (source, command, dependencies) = &self.units[unit];
        let dependencies: Vec<_> = dependencies
            .iter()
            .map(|path| self.fixture.0.join(path))
            .collect();
        nvcc_cache::key(&KeyInputs {
            shared: &self.shared(),
            source: &self.fixture.0.join(source),
            command,
            dependencies: &dependencies,
        })
    }

    fn keys(&self) -> [String; 2] {
        [self.try_key(0).unwrap(), self.try_key(1).unwrap()]
    }

    /// Which unit keys differ from `before`.
    fn changed(&self, before: &[String; 2]) -> [bool; 2] {
        let after = self.keys();
        [after[0] != before[0], after[1] != before[1]]
    }
}

#[test]
fn unit_keys_frame_only_their_own_sources_headers_and_commands() {
    let mut fixture = KeyFixture::new(false);
    let keys = fixture.keys();
    assert_eq!(
        keys[0],
        "4b4e3df3c85be64138690097535edb8672e1c88c67d7d3dc30c8b9ff02f5cb06"
    );
    assert_eq!(keys, KeyFixture::new(true).keys());
    for (path, affected) in [
        ("cuda/a.cu", [true, false]),
        ("cuda/a.cuh", [true, false]),
        ("generated/table.cuh", [true, false]),
        ("generated/preload.cu", [false, true]),
        ("generated/b.hpp", [false, true]),
        ("cuda/nested/common.cuh", [true, true]),
        ("cuda/unused.cuh", [false, false]),
    ] {
        let original = fs::read(fixture.fixture.0.join(path)).unwrap();
        fixture.fixture.write(path, b"changed");
        assert_eq!(fixture.changed(&keys), affected, "input bytes: {path}");
        fixture.fixture.write(path, &original);
    }
    // A dependency's name enters the key, as does the source even when -M omits it.
    fixture.fixture.write("cuda/renamed.cuh", b"header a");
    fixture.units[0].2[1] = "cuda/renamed.cuh".into();
    assert_eq!(fixture.changed(&keys), [true, false]);
    fixture.units[0].2[1] = "cuda/a.cuh".into();
    let _ = fixture.units[1].2.remove(0);
    assert_eq!(fixture.changed(&keys), [false, false]);
    fixture
        .fixture
        .write("cuda/new.cuh", b"new file nobody includes");
    assert_eq!(fixture.changed(&keys), [false, false]);
    fixture.units[0].1 = words(&["-c", "a", "bc"]);
    assert_eq!(fixture.changed(&keys), [true, false]);
    fixture.units[0].1 = words(&["-c", "ab", "c"]);
    fixture.units[1].1[3] = "1".into();
    assert_eq!(fixture.changed(&keys), [false, true]);
    fixture.units[1].1[3] = "2".into();
    for index in 0..fixture.environment.len() {
        let original = fixture.environment[index].1.clone();
        fixture.environment[index].1 = Some(OsString::new());
        assert_eq!(fixture.changed(&keys), [true, true]);
        fixture.environment[index].1 = Some("changed".into());
        assert_eq!(fixture.changed(&keys), [true, true]);
        fixture.environment[index].1 = original;
    }
    fixture.driver_variables[0].1 = "-O0".into();
    assert_eq!(fixture.changed(&keys), [true, true]);
    fixture.driver_variables[0].1 = String::new();
    fixture.host_os = "other";
    assert_eq!(fixture.changed(&keys), [true, true]);
    fixture.host_os = "linux";
    fixture.host_arch = "aarch64";
    assert_eq!(fixture.changed(&keys), [true, true]);
    fixture.host_arch = "x86_64";
    fs::remove_file(fixture.cuda.join("a.cuh")).unwrap();
    assert!(fixture.try_key(0).is_err());
    assert!(fixture.try_key(1).is_ok());
}

#[test]
fn cache_validates_the_entire_set_before_copying_and_repairs_incomplete_entries() {
    let fixture = Fixture::new();
    let outputs = fixture.directory("outputs");
    let restored = fixture.directory("restored");
    for name in [
        "first.o",
        "second.o",
        "probe.cubin",
        "libbinary_jolt_cuda_kernels.a",
    ] {
        fs::write(outputs.join(name), name.as_bytes()).unwrap();
    }
    let cache = fixture.cache("abcd");
    let entry = fixture.directory("cache/abcd");
    fs::write(entry.join("first.o"), b"partial").unwrap();
    assert!(!cache.restore(&restored).unwrap());
    assert_eq!(fs::read_dir(&restored).unwrap().count(), 0);
    cache.store(&outputs).unwrap();
    assert!(cache.restore(&restored).unwrap());
    for name in [
        "first.o",
        "second.o",
        "probe.cubin",
        "libbinary_jolt_cuda_kernels.a",
    ] {
        assert_eq!(fs::read(restored.join(name)).unwrap(), name.as_bytes());
        fs::remove_file(restored.join(name)).unwrap();
    }
    fs::write(entry.join("second.o"), b"corrupt!").unwrap();
    assert!(!cache.restore(&restored).unwrap());
    assert_eq!(fs::read_dir(&restored).unwrap().count(), 0);
    cache.store(&outputs).unwrap();
    assert!(cache.restore(&restored).unwrap());
    fs::remove_file(outputs.join("probe.cubin")).unwrap();
    assert!(fixture.cache("dcba").store(&outputs).is_err());
    assert!(!fixture.0.join("cache/dcba").exists());
    let names: Vec<_> = fs::read_dir(fixture.0.join("cache"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(names, [OsString::from("abcd")]);
}

#[test]
fn concurrent_writers_publish_one_complete_set_and_clean_their_temporaries() {
    let fixture = Fixture::new();
    let _ = fixture.directory("cache/abcd");
    fixture.write("cache/abcd/first.o", b"incomplete old entry");
    let outputs: Vec<_> = (0..4)
        .map(|writer| {
            let directory = fixture.directory(&format!("writer-{writer}"));
            for name in [
                "first.o",
                "second.o",
                "probe.cubin",
                "libbinary_jolt_cuda_kernels.a",
            ] {
                fs::write(directory.join(name), vec![writer; 16384]).unwrap();
            }
            directory
        })
        .collect();
    let cache = fixture.cache("abcd");
    let barrier = Barrier::new(outputs.len());
    thread::scope(|scope| {
        let workers: Vec<_> = outputs
            .iter()
            .map(|out| {
                let barrier = &barrier;
                let cache = &cache;
                scope.spawn(move || {
                    let _ = barrier.wait();
                    cache.store(out)
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap().unwrap();
        }
    });
    let restored = fixture.directory("restored");
    assert!(cache.restore(&restored).unwrap());
    let first = fs::read(restored.join("first.o")).unwrap();
    assert!(outputs
        .iter()
        .any(|out| fs::read(out.join("first.o")).unwrap() == first));
    assert_eq!(first, fs::read(restored.join("second.o")).unwrap());
    assert_eq!(first, fs::read(restored.join("probe.cubin")).unwrap());
    assert_eq!(fs::read_dir(fixture.0.join("cache")).unwrap().count(), 1);
}

#[test]
fn toolchain_and_external_headers_invalidate_units_and_caches_hold_one_object_each() {
    let mut fixture = KeyFixture::new(false);
    fixture
        .fixture
        .write("external/toolkit.hpp", b"external header 1");
    let external = fixture.fixture.0.join("external/toolkit.hpp");
    fixture.units[0].2.push(external.display().to_string());
    let keys = fixture.keys();
    let outputs = fixture.fixture.directory("outputs");
    let restored = fixture.fixture.directory("restored");
    let cache = |key: &str, name: &str| {
        ObjectCache::new(
            fixture.fixture.0.join("cache"),
            key.to_owned(),
            vec![name.into()],
        )
        .unwrap()
    };
    for (key, name) in keys.iter().zip(["a.o", "preload.o"]) {
        fs::write(outputs.join(name), format!("compiled {name}")).unwrap();
        assert!(!cache(key, name).restore(&restored).unwrap());
        cache(key, name).store(&outputs).unwrap();
    }
    fixture
        .fixture
        .write("external/toolkit.hpp", b"external header 2");
    assert_eq!(fixture.changed(&keys), [true, false]);
    let edited = fixture.keys();
    assert!(!cache(&edited[0], "a.o").restore(&restored).unwrap());
    assert!(cache(&edited[1], "preload.o").restore(&restored).unwrap());
    assert_eq!(
        fs::read(restored.join("preload.o")).unwrap(),
        b"compiled preload.o"
    );
    assert!(!restored.join("a.o").exists());
    fs::write(outputs.join("a.o"), b"recompiled a.o").unwrap();
    cache(&edited[0], "a.o").store(&outputs).unwrap();
    assert!(cache(&edited[0], "a.o").restore(&restored).unwrap());
    assert_eq!(fs::read(restored.join("a.o")).unwrap(), b"recompiled a.o");
    fixture
        .fixture
        .write("external/toolkit.hpp", b"external header 1");
    assert_eq!(fixture.keys(), keys);
    // Each field of nvcc, the host compiler, and a code-generation tool such as
    // ptxas invalidates every unit, as does adding a tool.
    let tools: [fn(&mut KeyFixture) -> &mut ToolIdentity; 3] = [
        |f| &mut f.nvcc,
        |f| &mut f.host_compiler,
        |f| &mut f.tools[0],
    ];
    for select in tools {
        for field in 0..5 {
            let original = select(&mut fixture).clone();
            let tool = select(&mut fixture);
            match field {
                0 => tool.executable.push("other"),
                1 => tool.canonical_path.push("other"),
                2 => tool.digest[0] ^= 1,
                3 => tool.stdout.push(b'x'),
                _ => tool.stderr.push(b'x'),
            }
            assert_eq!(fixture.changed(&keys), [true, true]);
            *select(&mut fixture) = original;
        }
    }
    fixture.tools.push(tool("/cuda/bin/fatbinary", b""));
    assert_eq!(fixture.changed(&keys), [true, true]);
    let _ = fixture.tools.pop();
    fixture.profile = None;
    assert_eq!(fixture.changed(&keys), [true, true]);
    fixture.profile = Some(b"INCLUDES=other-toolkit".to_vec());
    assert_eq!(fixture.changed(&keys), [true, true]);
}

#[test]
fn compiler_workers_share_one_positive_cargo_budget() {
    for budget in 1..=16 {
        for tasks in 0..=32 {
            for allocated in [
                nvcc_cache::worker_count(Some(&budget.to_string()), 99, tasks),
                nvcc_cache::worker_count(None, budget, tasks),
            ] {
                assert!(allocated <= budget);
                assert!(allocated <= tasks);
                assert!(allocated == budget || allocated == tasks);
            }
        }
    }
    for invalid in ["", "0", "-1", "four", "99999999999999999999999999999999"] {
        assert_eq!(nvcc_cache::worker_count(Some(invalid), 3, 10), 3);
    }
    assert_eq!(nvcc_cache::worker_count(None, 0, 10), 1);
}

#[cfg(unix)]
#[test]
fn nvcc_reports_preserve_literal_filename_characters_and_select_the_effective_host_driver() {
    use std::os::unix::fs::PermissionsExt;

    let fixture = Fixture::new();
    let cwd = fixture.directory("out");
    // Captured from CUDA 13.4: -M includes host and both architecture passes,
    // escaping spaces while leaving #, $, $$ and colons literal.
    let dependencies = br"nvcc-cache : identity.cu \
    /toolkit/cuda_runtime.h \
    /headers\ with\ space\ #$/extra\ $#.hpp \
    /headers\ with\ space\ #$/sm89.hpp \
    /headers\ with\ space\ #$/sm120.hpp \
    /headers\ with\ space\ #$/host.hpp \
    /literal$$:name.hpp
";
    let actual = nvcc_cache::dependency_paths(dependencies, &cwd).unwrap();
    let mut expected = vec![
        cwd.join("identity.cu"),
        PathBuf::from("/toolkit/cuda_runtime.h"),
        PathBuf::from("/headers with space #$/extra $#.hpp"),
        PathBuf::from("/headers with space #$/sm89.hpp"),
        PathBuf::from("/headers with space #$/sm120.hpp"),
        PathBuf::from("/headers with space #$/host.hpp"),
        PathBuf::from("/literal$$:name.hpp"),
    ];
    expected.sort();
    assert_eq!(actual, expected);
    assert!(nvcc_cache::dependency_paths(b"unexpected: header", &cwd).is_err());
    fixture.write("profile  bin/gcc", b"#!/bin/sh\nprintf 'fake gcc 1\\n'\n");
    fixture.write("profile  bin/ptxas", b"ptxas 1");
    fixture.write("nvvm/bin/cicc", b"cicc");
    for tool in ["profile  bin/gcc", "profile  bin/ptxas", "nvvm/bin/cicc"] {
        fs::set_permissions(fixture.0.join(tool), Permissions::from_mode(0o755)).unwrap();
    }
    let executable = fixture.0.join("profile  bin/gcc");
    fixture.write("non-executable/gcc", b"not an executable");
    // Shaped like CUDA 13.4 traces: nvcc's variables name cicc, PATH finds
    // ptxas, and the host compiler may be a quoted directory and a basename.
    let path = format!(
        "{}:{}",
        fixture.0.join("non-executable").display(),
        fixture.0.join("profile  bin").display()
    );
    let trace = format!(
        "#$ _HERE_={root}\n#$ CICC_PATH={root}/nvvm/bin\n#$ PATH={path}\n\
         #$ gcc -E -x c++ identity.cu -o host.ii\n#$ \"$CICC_PATH/cicc\" -arch compute_89\n\
         #$ \"${{_HERE_}}/profile  bin\"/gcc -D__CUDA_ARCH__=890 -E -x c++ identity.cu\n\
         #$ ptxas -arch=sm_89 -o x.cubin\n#$ rm /tmp/x.fatbin\n",
        root = fixture.0.display()
    );
    let run = nvcc_cache::dry_run(trace.as_bytes(), &cwd, OsStr::new("/wrong/path")).unwrap();
    assert_eq!(run.search_path, OsString::from(&path));
    let names: Vec<_> = run
        .variables
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    assert_eq!(names, ["_HERE_", "CICC_PATH", "PATH"]);
    let programs: Vec<_> = run.commands.iter().map(|(path, _)| path).collect();
    let cicc = fixture.0.join("nvvm/bin/cicc");
    let ptxas = fixture.0.join("profile  bin/ptxas");
    assert_eq!(programs, [&executable, &cicc, &executable, &ptxas]);
    let selected = nvcc_cache::host_compiler(&run).unwrap();
    assert_eq!(selected, executable);
    let compiler = ToolIdentity::identify(selected).unwrap();
    assert_eq!(compiler.stdout, b"fake gcc 1\n");
    assert_eq!(
        compiler.canonical_path,
        fs::canonicalize(executable).unwrap()
    );
    let digest = ToolIdentity::file(ptxas.clone()).unwrap().digest;
    fixture.write("profile  bin/ptxas", b"ptxas 2");
    assert_ne!(ToolIdentity::file(ptxas).unwrap().digest, digest);
    for invalid in [
        "#$ PATH=$UNEXPANDED\n",
        "#$ \"$MISSING/cicc\" -arch compute_89\n",
        "#$ nosuchtool -c x.cu\n",
    ] {
        assert!(nvcc_cache::dry_run(invalid.as_bytes(), &cwd, OsStr::new("/wrong/path")).is_err());
    }
}

/// A fake nvcc, run in the output directory: `-M` lists `include/unit.cuh`;
/// otherwise it runs the `during` script, copies the header and `ptxas` it then
/// sees into `unit.o`, and runs the `undo` script.
#[cfg(unix)]
const FAKE_NVCC: &[u8] = b"#!/bin/sh
if [ \"$1\" = -M ]; then echo 'nvcc-cache: unit.cu include/unit.cuh'; exit; fi
if [ -f during ]; then . ./during; fi
cat include/unit.cuh ../toolkit/ptxas > unit.o
if [ -f undo ]; then . ./undo; fi
";

#[cfg(unix)]
#[test]
fn an_object_whose_inputs_or_tools_change_during_compilation_is_not_published() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::process::Command;

    // What the compiler's surroundings do before and after it reads its inputs,
    // and the object it produces. Only the first case may be published.
    let cases = [
        ("", "", "A1"),
        ("printf B > headers/unit.cuh", "", "B1"),
        (
            "printf B > headers/unit.cuh",
            "printf A > headers/unit.cuh",
            "B1",
        ),
        // A header symlink, then a directory symlink on the include path,
        // retargeted and restored: neither original header is ever written.
        (
            "ln -sfn ../other/unit.cuh headers/unit.cuh",
            "ln -sfn real.cuh headers/unit.cuh",
            "C1",
        ),
        (
            "ln -sfn ../other/linked.cuh headers/link.cuh",
            "ln -sfn ../headers/real.cuh headers/link.cuh",
            "C1",
        ),
        ("ln -sfn other include", "ln -sfn headers include", "C1"),
        // A code-generation tool replaced, or retargeted and restored.
        (
            "printf 2 > toolkit/new && mv toolkit/new toolkit/ptxas-1",
            "",
            "A2",
        ),
        (
            "ln -sfn ptxas-2 toolkit/ptxas",
            "ln -sfn ptxas-1 toolkit/ptxas",
            "A2",
        ),
        (
            "printf changed > toolkit/nvcc.profile",
            "printf profile > toolkit/nvcc.profile",
            "A1",
        ),
    ];
    for (index, (during, undo, object)) in cases.into_iter().enumerate() {
        let mut fixture = KeyFixture::new(false);
        let root = fixture.fixture.0.clone();
        let out = fixture.generated.clone();
        for (path, bytes) in [
            ("generated/unit.cu", "unit"),
            ("headers/real.cuh", "A"),
            ("other/unit.cuh", "C"),
            ("other/linked.cuh", "C"),
            ("toolkit/ptxas-1", "1"),
            ("toolkit/ptxas-2", "2"),
            ("toolkit/nvcc.profile", "profile"),
        ] {
            fixture.fixture.write(path, bytes.as_bytes());
        }
        // `generated/include` -> `include` -> `headers`. `unit.cuh` there is a
        // plain file when edited, a chain of two links in case 4, and one link
        // to `real.cuh` otherwise.
        symlink("headers", root.join("include")).unwrap();
        symlink("../include", out.join("include")).unwrap();
        if index == 1 || index == 2 {
            fixture.fixture.write("headers/unit.cuh", b"A");
        } else if index == 4 {
            symlink("../headers/real.cuh", root.join("headers/link.cuh")).unwrap();
            symlink("link.cuh", root.join("headers/unit.cuh")).unwrap();
        } else {
            symlink("real.cuh", root.join("headers/unit.cuh")).unwrap();
        }
        symlink("ptxas-1", root.join("toolkit/ptxas")).unwrap();
        fixture.fixture.write("toolkit/nvcc", FAKE_NVCC);
        let fake = root.join("toolkit/nvcc");
        fs::set_permissions(&fake, Permissions::from_mode(0o755)).unwrap();
        // Linux stamps files with a coarse clock; separate setup from changes.
        thread::sleep(Duration::from_millis(50));

        let identify = |fixture: &mut KeyFixture| {
            fixture.nvcc = ToolIdentity::file(fake.clone()).unwrap();
            fixture.host_compiler = fixture.nvcc.clone();
            fixture.tools = vec![ToolIdentity::file(root.join("toolkit/ptxas")).unwrap()];
            let profile = root.join("toolkit/nvcc.profile");
            fixture.profile_stamp = Stamp::read(&profile).unwrap();
            fixture.profile = Some(fs::read(profile).unwrap());
        };
        let nvcc = |argument: &str| -> Result<Vec<u8>> {
            // Through sh: executing a just-written file can fail with ETXTBSY.
            let output = Command::new("/bin/sh")
                .arg(&fake)
                .arg(argument)
                .current_dir(&out)
                .output()?;
            assert!(output.status.success());
            Ok(output.stdout)
        };
        let scan = |fixture: &KeyFixture| -> Result<Snapshot> {
            let dependencies = nvcc_cache::dependency_paths(&nvcc("-M")?, &out)?;
            nvcc_cache::snapshot(&KeyInputs {
                shared: &fixture.shared(),
                source: &out.join("unit.cu"),
                command: &words(&["-c"]),
                dependencies: &dependencies,
            })
        };
        let cache = |key: &str| {
            ObjectCache::new(root.join("cache"), key.to_owned(), vec!["unit.o".into()]).unwrap()
        };
        // The scripts name paths relative to the fixture root.
        let script = |name: &str, body: &str| {
            fixture.fixture.write(
                &format!("generated/{name}"),
                format!("(cd .. && {body})\n").as_bytes(),
            );
        };
        if !during.is_empty() {
            script("during", during);
        }
        if !undo.is_empty() {
            script("undo", undo);
        }

        identify(&mut fixture);
        let before = scan(&fixture).unwrap();
        let published = nvcc_cache::compile_and_publish(
            &cache(&before.key),
            &out,
            &fixture.shared(),
            &before,
            || nvcc("-c").map(drop),
            || scan(&fixture).ok(),
        )
        .unwrap();
        assert_eq!(published, index == 0, "case {index}: {during}");
        assert_eq!(fs::read(out.join("unit.o")).unwrap(), object.as_bytes());

        // Put the original inputs back. Their key matches, and restores an
        // object only if that object was built from them.
        fs::remove_file(out.join("unit.o")).unwrap();
        match index {
            1 => fixture.fixture.write("headers/unit.cuh", b"A"),
            6 => fixture.fixture.write("toolkit/ptxas-1", b"1"),
            _ => {}
        }
        identify(&mut fixture);
        let original = scan(&fixture).unwrap();
        assert_eq!(original.key, before.key, "case {index}");
        assert_eq!(cache(&original.key).restore(&out).unwrap(), index == 0);
    }
}

/// A missing `nvcc.profile` that appears and disappears again is not unchanged.
#[cfg(unix)]
#[test]
fn a_stamp_of_a_missing_file_notices_that_it_briefly_existed() {
    let fixture = Fixture::new();
    let profile = fixture.directory("bin").join("nvcc.profile");
    thread::sleep(Duration::from_millis(50));
    let stamp = Stamp::read(&profile).unwrap();
    assert!(stamp.holds());
    fs::write(&profile, b"INCLUDES=other").unwrap();
    assert!(!stamp.holds());
    fs::remove_file(&profile).unwrap();
    assert!(!stamp.holds());
}
