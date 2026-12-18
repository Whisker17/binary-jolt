# binary-jolt-planner

The offline planner for Binary Jolt's WHIR schedules and soundness levels. It searches each
parameter row once, certifies the result with exact arithmetic, and writes generated files that
the verifier only looks up. The book's Planners chapter explains the searches, and its appendices
A and B describe the generated tables.

## Generated files

| File | Contents |
| --- | --- |
| `scripts/binary_jolt_johnson_schedules.json` | The manifest: for each parameter set, table role and size, the selected Johnson-regime schedule and the decisions that rebuild it |
| `crates/binary-jolt-verifier/src/whir/{trace,static,snapshot}_johnson.rs` | The verifier's schedules for the trace, the static program table and RAM snapshots |
| `crates/binary-jolt-verifier/src/whir/committed_johnson.rs` | For a committed program, whether the trace and static tables open separately or as one slice join |
| `crates/binary-jolt-planner/data/family-level-inputs.json` | The precompile families' grinding inputs, rendered from proof replays |
| `crates/binary-jolt-verifier/src/admission/descriptor/soundness_generated.rs` | The release certificate: the descriptor domains that `DescriptorPolicy::release()` admits |
| `crates/binary-jolt-verifier/src/admission/descriptor/continuation/profiles_generated.rs` | The certified continuation profiles, also written as `scripts/binary_jolt_continuations.json` |
| `crates/binary-jolt-verifier/src/bitz/plan/tables.rs` | The BitZ planner's fixed primes, prime-sampler bounds and costs, and Johnson opening sizes |
| `crates/binary-jolt-verifier/tests/vectors/binary_jolt_bitz_planner_vectors.json` | The BitZ reference planner's decisions on a set of workloads, replayed by the Rust tests |
| `scripts/binary_jolt_bitz_aux_schedules.json` | The auxiliary schedules at rates 2^-5 to 2^-10, copied from the manifest |
| `scripts/binary_jolt_bitz_table_pins.json` | Pinned summary values of the BitZ cost model |

## Regenerating and checking

Run these commands from the repository root. They build Rust and run prover tests, so use a
machine with enough memory. Here `gws` stands for
`cargo run --locked --release -p binary-jolt-planner --bin gen_whir_schedules --`.

The WHIR schedules and certificates, in order, because each step reads the output of earlier
steps:

| Command | Effect |
| --- | --- |
| `gws --generate` | Searches every row and writes the manifest |
| `gws --write-johnson` | Writes the four schedule files |
| `gws --check --join --compose --families` | Re-searches every row, checks every bound exactly, compares the generated files, and checks the composed security level and family envelope |
| `bash scripts/binary_jolt_family_level_inputs.sh --write` | Records proof replays, renders the family inputs, rejects any phase above 2^-128 after grinding, and writes the certificate. `--check` compares instead |
| `cargo run --locked --release -p binary-jolt-planner --features test-utils --bin grinding_policy -- --continuation-write` | Writes the profiles. `--continuation-check` compares instead |

The BitZ tables, from the Python reference planner `scripts/binary_jolt_bitz_planner.py`:

| Command | Effect |
| --- | --- |
| `python3 scripts/binary_jolt_bitz_planner_vectors.py --write` | Rewrites the tables and the vectors. `--check` fails if either differs |
| `python3 scripts/binary_jolt_bitz_aux_schedules.py --write` | Copies the auxiliary schedules. `--check` verifies them |
| `python3 scripts/binary_jolt_bitz_tables.py` | Checks the pins. `--write` rewrites them, and `--print` prints the tables |
| `python3 -I scripts/binary_jolt_bitz_check.py` | Checks the BitZ algebra, the reference planner and the pins |

After a change to the planner's cost model or search, regenerate the manifest and the schedule
files together, then the BitZ tables, which read the manifest. Regenerate the BitZ tables after
any change to the reference planner or the BitZ cost model. CI runs the schedule check daily and
on pull requests that touch the planner or schedules, and it runs the BitZ vectors check and the
check script.
