# CUDA test registration

Add `<lane>.json` here to register a lane’s ignored tests with the native CUDA
runner. The inventory reads the JSON files in filename order. See
[trace-expansion.json](trace-expansion.json) for a working example.

Each file contains a JSON object that maps buckets to arrays of
`["binary ID", "test name"]` pairs. Copy the binary ID and full test name from
nextest’s JSON listing. Use `binary-jolt-cuda` for library tests and
`binary-jolt-cuda::<target>` for integration tests. Test names use ASCII Rust
identifiers separated by `::`.

| Bucket | Suites that require the test |
| --- | --- |
| `cuda` | Plain CUDA |
| `bounded-cuda` | Plain CUDA and all four Compute Sanitizer tools |
| `bounded-cuda-memcheck-racecheck-initcheck` | Plain CUDA, memcheck, racecheck and initcheck |
| `bounded-cuda-memcheck`, `bounded-cuda-racecheck`, `bounded-cuda-initcheck`, `bounded-cuda-synccheck` | Plain CUDA and the named tool |

Put cases for all tools in `bounded-cuda` and use `cuda` for larger cases such
as the trace expansion session proof. To select several specific tools, list
the same identity in each tool's bucket in a single file. The inventory rejects
duplicate identities within a bucket, across files, or against the hardcoded
inventory. A tool-specific registration cannot also use `cuda` or
`bounded-cuda`.

Run `python3 -B scripts/binary-jolt-cuda-inventory.py selection bounded-cuda-memcheck`
from the repository root to validate the files and print the required memcheck
filter.

## Native sanitizer runner

`scripts/binary-jolt-cuda-native.sh run <out-dir>` uses the full sanitizer
inventory by default. `NATIVE_SANITIZER_MAX_PARALLEL_TOOLS` defaults to `1`.
`NATIVE_SANITIZER_THREADS` overrides nextest's test thread count for every
tool. By default, each tool runs with `4` test threads when the tool limit is
`1` and `2` test threads when the tool limit is higher.

The package also archives `binary-jolt-recursion`. The runner executes the
recursion node prover's device test in the plain suite and under every selected
tool, always in full.

After the tools pass, `sanitizer_timings.py` writes `sanitizer-timings.json` to
the results directory. It records the effective scope, scheduling mode, each
tool's nextest wall time and slowest cases, and the sum of the tool wall times.
For a full serialized four-tool run, it warns when racecheck exceeds 120 s or
the wall times sum to more than 300 s. The runner rejects missing, non-finite,
or negative JUnit durations.

The runner sets `NATIVE_SANITIZER` to the tool name for sanitized runs and
unsets it for the plain suite. Crate tests use
`crate::native_suite::extent(plain, sanitized)` to choose the fixture size.
For example, `native_prime_carry_limits` checks the boundary moduli in every
run. The plain suite also checks twelve probable primes from a fixed seed
(`extent(12, 0)`). See [the direct parity cases](direct-parity.json).

For a scoped local run, use
`scripts/binary-jolt-cuda-native.sh run <out-dir> --sanitizer-scope changed --scope-base <ref>`.
Each flag overrides its corresponding `NATIVE_SANITIZER_SCOPE` or
`NATIVE_SANITIZER_SCOPE_BASE` environment variable. The runner maps committed
paths between the merge base and `HEAD` to known CUDA test families. Shared
device headers, unknown changes, an empty diff, or a tool with no required
matches use that tool's full selection. The plain suite always runs in full.
The results directory contains `sanitizer-scope.json` with the scope and changed
paths.
