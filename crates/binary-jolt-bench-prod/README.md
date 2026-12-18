# Binary Jolt CPU benchmark

Run the checked CPU benchmark from the workspace root on Linux or macOS.

```sh
cargo bench --locked -p binary-jolt-bench-prod --bench real_programs
```

The default CI smoke runs the public RV64I input-loop once on one Rayon thread.
Each sample starts in a fresh process, checks the guest output and exact padded
trace length, then verifies the proof after decoding its wire bytes. The command
prints the median and min–max for each timing interval in milliseconds and for
peak RSS and proof size in bytes.

## Profiles

| `--profile NAME` | Guest | Program mode and configuration | Default build | `test-utils` build | Default log T |
| --- | --- | --- | --- | --- | ---: |
| `input-loop` | input-loop | Public RV64I | Fixture row, release policy | Unregistered | 6 |
| `rv64i-public` | sha256-chain | Public RV64I | Fixture row, release policy | Unregistered | 20 |
| `rv64im` | modmul256 | Committed RV64IM | Not available | Provisional benchmark row | 20 |
| `all-features-production` | m-keccak-mix-extended | Committed mask 63 | Fixture row, release policy | Unregistered | 20 |
| `all-features-fixture` | m-keccak-mix-extended | Committed mask 63 | Not available | Fixture row | 20 |
| `all-on-benchmark` | m-keccak-mix-extended | Committed mask 31 | Not available | Provisional benchmark row | 20 |

The default build registers the canonical SHA3-256 fixture row for the
profile's configuration and program mode, and admits it under the release
policy. Build with Cargo's `--features test-utils` to select `rv64im`,
`all-features-fixture` or `all-on-benchmark`. That build admits their rows
under the experimental policy and runs the other three profiles without a
descriptor.

## Options

Place benchmark options after Cargo's `--`. A prebuilt benchmark executable
accepts the same options directly.

| Option | Effect |
| --- | --- |
| `--profile NAME` | Select the workload and admission from the table. Defaults to `input-loop`. |
| `--log-t N` | Select an iteration count for exactly 2^N padded cycles. The command reports a log T error if the exponent falls outside the profile or descriptor limits, or if the adapted trace has a different length. |
| `--threads N` | Use N Rayon threads in every sample. Defaults to 1. |
| `--samples N` | Run N fresh samples per arm. Defaults to 1. |
| `--json PATH` | Write results v1 JSON with timings, proof bytes and digest, process peak RSS in bytes, load and top CPU processes before and after, and comparison identity. Failed samples include an exit code and diagnostic. The parent writes the results before returning a failure status. |
| `--phases PATH` | Write prover spans as a Chrome trace. Build with Cargo's `--features trace-timing`. For multiple timed processes, the command appends `.<order>.json` to the path for each trace. |
| `--commit SHA` | Record the full 40-character Git SHA. Defaults to `git rev-parse HEAD`. Pass it when running outside a Git checkout or when timing an executable from another revision. |
| `--against EXE` | Pair EXE (base) with the current executable (head). Start with base, then alternate which arm goes first in each pair. Use an executable built from this benchmark command. |
| `--base-commit SHA` | Record the full SHA for EXE. Defaults to the head commit. Requires `--against`. |

The timers cover ELF and prover preprocessing, guest tracing and adaptation,
checked inputs and witness replay, the optimized CPU prove call, verification
of the complete proof bytes through acceptance, and statement-bound header
admission. The process wall timer also includes startup, descriptor admission,
guest output generation for comparison and process exit.

## Paired runs

Build both revisions with the same Cargo profile, features, compiler and target
flags. Save the base executable path from Cargo's `bench --no-run` output. Run
the head against it with the workload flags you want to compare.

```sh
cargo bench --locked -p binary-jolt-bench-prod --features test-utils \
  --bench real_programs -- --profile all-features-fixture --log-t 22 \
  --threads 8 --samples 8 --against "$base_exe" --base-commit "$base_sha" \
  --json aa-or-ab.json
```

The ratio check compares the benchmark package's own Cargo features. Build both
arms with the same dependency features, such as
`binary-jolt-prover/binary-mul-count`. The command reports head/base prove-time
ratios for verified pairs with matching build settings, guest and inputs,
admission, and trace and RAM geometry. It prints the geometric mean and
min–max of those ratios alongside the per-arm medians. A ratio below 1 means
the head proved faster on that pair.

Use an even pair count for gain decisions. With equal numbers of comparable
pairs in each order, the geometric mean cancels a constant multiplicative
effect of launch position. The command warns about odd counts or unequal
numbers of comparable pairs in the two orders.

In paired JSON, `sample_index` identifies the pair, `pair_position` is 1 or 2
within the pair, and `order` is the launch sequence across the run. JSON also
records each sample's arm, commit, proof size and digest, plus the two commits
and host at the top level.

## Focused checks

Build the default smoke executable with
`cargo bench --locked -p binary-jolt-bench-prod --bench real_programs --no-run --message-format=json`.
Save stdout to `build.jsonl` and check the resolved features with
`python3 -B crates/binary-jolt-bench-prod/tests/check_smoke_features.py build.jsonl`.
Run `python3 -B crates/binary-jolt-bench-prod/tests/paired_order.py "$exe"`
against that executable to check the paired schedule and output.

Build again with `--features test-utils,trace-timing` and take the executable
path from the `real_programs` compiler-artifact message. On macOS with a
case-insensitive filesystem, run these checks against that executable.

```sh
python3 -B crates/binary-jolt-bench-prod/tests/output_collisions.py "$exe"
python3 -B crates/binary-jolt-bench-prod/tests/workload.py "$exe"
```
