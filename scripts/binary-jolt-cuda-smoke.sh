#!/usr/bin/env bash
set -euo pipefail
exec python3 - "${1:-$(dirname "${BASH_SOURCE[0]}")}" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

TOOL_TIMEOUT = 120
TOOLS = ("memcheck", "initcheck", "racecheck", "synccheck")
IDENTITY = ["binary-jolt-cuda", "bitz::tree::folded::tests::folded_leaf_stripes_match_cpu_with_separate_second_bank"]
FILTER = f"kind(lib) & test(={IDENTITY[1]})"
kit = Path(sys.argv[1]).resolve()
checkout = Path.cwd().resolve()
inventory = checkout / "scripts/binary-jolt-cuda-inventory.py"
active_session = None


def run(command, label, directory, environment=None):
    (directory / (label + ".command.json")).write_text(json.dumps(command) + "\n")
    with (directory / (label + ".log")).open("w") as log:
        status = subprocess.call(command, cwd=checkout, env=environment,
                                 stdout=log, stderr=subprocess.STDOUT)
    (directory / (label + ".exit")).write_text(str(status) + "\n")
    if status:
        raise RuntimeError(f"{label} exited {status}")


def kill_session(session):
    # Nextest starts new process groups for test binaries, within this session.
    for item in Path("/proc").glob("[0-9]*"):
        try:
            fields = (item / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[3]) == session:
                os.kill(int(item.name), signal.SIGKILL)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    try:
        os.killpg(session, signal.SIGKILL)
    except ProcessLookupError:
        pass


def interrupted(signum, _frame):
    if active_session is not None:
        kill_session(active_session)
    raise SystemExit(128 + signum)


signal.signal(signal.SIGINT, interrupted)
signal.signal(signal.SIGTERM, interrupted)
if subprocess.check_output(["uname", "-s"], text=True).strip() != "Linux":
    sys.exit("native smoke check requires Linux")
manifest = json.loads((kit / "manifest.json").read_text())
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
if commit != manifest["commit"] or subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=normal"], text=True):
    sys.exit("native smoke check requires the clean manifest checkout")
for name in ("cuda.tar.zst", "binary-jolt-cuda-smoke.sh"):
    digest = hashlib.sha256()
    with (kit / name).open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    if manifest["artifacts"].get(name) != digest.hexdigest():
        sys.exit(f"native smoke artifact digest mismatch: {name}")
contract = json.loads(subprocess.check_output(
    [sys.executable, str(inventory), "digest-contract", manifest["digest"]], text=True))
if type(manifest.get("format_epoch")) is not int or any(manifest.get(key) != contract[key] for key in
       ("digest", "format_epoch", "transcript_version", "commitment_digest", "protocol_identity")):
    sys.exit("native smoke manifest digest contract mismatch")
os.environ["CUDA_HOME"] = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4")
os.environ["PATH"] = os.environ["CUDA_HOME"] + "/bin:" + os.environ["PATH"]
QUALIFIED_CAPS = {"10.0": "sm_100", "12.0": "sm_120", "12.1": "sm_120"}
capability = subprocess.check_output(
    ["nvidia-smi", "-i", os.environ.get("NATIVE_GPU", "0"),
     "--query-gpu=compute_cap", "--format=csv,noheader,nounits"], text=True).strip()
sass_arch = QUALIFIED_CAPS.get(capability)
if sass_arch is None:
    sys.exit(f"native smoke check requires sm_100, sm_120, or sm_121 (got compute_cap {capability or 'unknown'})")
uuid = subprocess.check_output(
    ["nvidia-smi", "-i", os.environ.get("NATIVE_GPU", "0"),
     "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
if not uuid.startswith("GPU-") or "\n" in uuid:
    sys.exit("native smoke check requires exactly one GPU")
os.environ["CUDA_VISIBLE_DEVICES"] = uuid
results = kit / ("smoke-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + str(os.getpid()))
results.mkdir()
(results / "manifest.json").write_text(json.dumps({
    "commit": commit,
    "compute_cap": capability,
    "sass_arch": sass_arch,
    "gpu_uuid": uuid,
}, indent=2) + "\n")
extracted = results / "extracted"
extracted.mkdir()
listing = ["cargo", "nextest", "list", "--archive-file", str(kit / "cuda.tar.zst"),
           "--extract-to", str(extracted), "--workspace-remap", str(checkout),
           "--profile", "default", "--run-ignored", "only", "--message-format", "json", "-E", FILTER]
with (results / "list.json").open("w") as output, (results / "extract.log").open("w") as errors:
    subprocess.run(listing, cwd=checkout, stdout=output, stderr=errors, check=True)
listing = json.loads((results / "list.json").read_text())
selected = [[binary, name] for binary, suite in listing["rust-suites"].items()
            for name, test in suite["testcases"].items()
            if test["filter-match"]["status"] == "matches" and test["ignored"]]
if selected != [IDENTITY]:
    sys.exit(f"native smoke archive selection differs: {selected}")
binaries = [path.resolve() for path in extracted.rglob("binary_jolt_cuda-*")
            if path.is_file() and os.access(path, os.X_OK)]
if len(binaries) != 1:
    sys.exit("native smoke archive must contain one CUDA library test binary")
binary = binaries[0]
discovery = results / "discovery.json"
discovery.write_text(json.dumps({"discovered": 1, "identities": [IDENTITY]}) + "\n")
metadata = extracted / "target/nextest"
reuse = ["--cargo-metadata", str(metadata / "cargo-metadata.json"),
         "--binaries-metadata", str(metadata / "binaries-metadata.json"),
         "--target-dir-remap", str(extracted / "target"), "--workspace-remap", str(checkout)]
parent_code = ('import ctypes,subprocess,sys; '
               'status=ctypes.CDLL("libcuda.so.1").cuInit(0); '
               'print("parent cuInit status:",status,flush=True); '
               'sys.exit(1 if status else subprocess.call(sys.argv[1:]))')


def tool_check(tool, directory):
    environment = dict(os.environ, NATIVE_SANITIZER=tool, NEXTEST_BINARY_ID=IDENTITY[0],
                       NEXTEST_TEST_NAME=IDENTITY[1], NEXTEST_ATTEMPT="1",
                       NATIVE_INVENTORY=str(inventory), NATIVE_SANITIZER_LOCK=str(results / "device.lock"),
                       NATIVE_SANITIZER_LOG=str(directory / "parent-wrapper.log"))
    run([sys.executable, str(inventory), "sanitized-test", sys.executable, "-c", parent_code,
         str(binary), IDENTITY[1], "--exact", "--ignored", "--nocapture", "--test-threads=1"],
        "parent", directory, environment)
    run([sys.executable, str(inventory), "wrapped", str(discovery), environment["NATIVE_SANITIZER_LOG"]],
        "parent-validation", directory, environment)
    paths = Path(environment["NATIVE_SANITIZER_LOG"]).read_text().splitlines()
    if len(paths) != 1:
        raise RuntimeError("parent capture must retain one invocation manifest")
    record = json.loads(Path(paths[0]).read_text())
    if len(record["processes"]) < 2 or not any(
            Path(process["executable"]).resolve() == binary for process in record["processes"]):
        raise RuntimeError("parent capture must include the parent and native tree child")
    if "parent cuInit status: 0" not in (directory / "parent.log").read_text():
        raise RuntimeError("parent capture did not initialize CUDA successfully")
    runner = directory / "runner"
    runner.write_text('#!/usr/bin/env bash\nset -euo pipefail\n'
                      'exec python3 "$NATIVE_INVENTORY" sanitized-test "$@"\n')
    runner.chmod(0o755)
    config = directory / "nextest.toml"
    config.write_text('experimental = ["wrapper-scripts"]\n'
                      '[scripts.wrapper.sanitizer]\ncommand = ' + json.dumps([str(runner)]) + '\n'
                      'target-runner = "ignore"\n[[profile.default.scripts]]\n'
                      'filter = "all()"\nrun-wrapper = "sanitizer"\n'
                      '[profile.default.junit]\npath = ' + json.dumps(str(directory / "nextest.xml")) + '\n')
    environment["NATIVE_SANITIZER_LOG"] = str(directory / "nextest-wrapper.log")
    run(["cargo", "nextest", "run", *reuse, "--config-file", str(config), "--profile", "default",
         "--run-ignored", "only", "--no-tests=fail", "--retries", "0", "--test-threads", "1", "-E", FILTER],
        "nextest", directory, environment)
    run([sys.executable, str(inventory), "executed", str(discovery), str(directory / "nextest.xml")],
        "nextest-executed", directory, environment)
    run([sys.executable, str(inventory), "wrapped", str(discovery), environment["NATIVE_SANITIZER_LOG"]],
        "nextest-validation", directory, environment)


failed = False
for tool in TOOLS:
    directory = results / tool
    directory.mkdir()
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os.setsid()
        try:
            tool_check(tool, directory)
        except BaseException as error:
            (directory / "failure.txt").write_text(str(error) + "\n")
            os._exit(1)
        os._exit(0)
    active_session = pid
    timed_out = False
    while True:
        finished, status = os.waitpid(pid, os.WNOHANG)
        if finished:
            break
        if time.monotonic() - started >= TOOL_TIMEOUT:
            timed_out = True
            kill_session(pid)
            _, status = os.waitpid(pid, 0)
            break
        time.sleep(0.05)
    kill_session(pid)
    active_session = None
    code = os.waitstatus_to_exitcode(status)
    passed = code == 0 and not timed_out
    failed |= not passed
    (directory / "status.json").write_text(json.dumps({"tool": tool, "passed": passed,
        "exit": code, "timed_out": timed_out, "wall_seconds": time.monotonic() - started}) + "\n")
    print(f"{'PASS' if passed else 'FAIL'} {tool} evidence={directory}", flush=True)
sys.exit(1 if failed else 0)
PY
