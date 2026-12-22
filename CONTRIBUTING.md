# Contributing to Binary Jolt

Binary Jolt welcomes bug reports, fixes, tests, documentation and protocol proposals. Report
security issues privately as [SECURITY.md](SECURITY.md) describes, not in a public issue.

- **Bug fixes, small improvements and documentation:** open a pull request directly.
- **Major features and architectural changes:** start with a spec. Changes to the proof format,
  the transcript or the parameter rows that the verifier admits are examples. As a rule of thumb,
  write a spec first if the implementation will be hard to review, such as more than 500 lines of
  non-trivial changes. The spec is small and reviewable, and the implementation follows from it.

## Spec workflow

A spec proposes a change before it is implemented. One pull request carries a feature from spec
to implementation.

1. **Write the spec.** Copy [`specs/TEMPLATE.md`](specs/TEMPLATE.md) to
   `specs/<feature-name>.md`, fill in each section, and add a row for it to
   [`specs/INDEX.md`](specs/INDEX.md) with status `proposed`. The `/new-spec <feature-name>`
   agent skill in `.claude/skills/` interviews you section by section and writes the file.
2. **Open a pull request** with the spec and its index row. Maintainers review the spec first.
3. **Implement the approved spec** in the same pull request. The `/implement-spec` agent skill
   plans and implements an approved spec, then runs its tests.
4. **Fold the spec into the book.** Once the feature lands, add the design and its rationale to
   the chapter of the [Binary Jolt book](docs/book/src/SUMMARY.md) that covers that part of the
   system, and delete the spec and its `specs/INDEX.md` row. The book stays at the design level:
   what the system does and why, with the math, but no file paths, internal constants or byte
   layouts. The code and its documentation define the implementation.

A spec has a metadata table and the sections of the template: Summary, Intent (goal, invariants
and non-goals), Evaluation (acceptance criteria, testing strategy and performance), Design
(architecture and alternatives considered), Documentation, Execution and References. Focus on
intent and evaluation: an implementer should be able to derive most of the execution from what
the feature must do and how it will be checked.

`specs/INDEX.md` defines the status values (`proposed`, `current`, `superseded-by: <path>` and
`retired`) and the grammar of the `Supersedes` and `Superseded by` rows.
`python3 -B scripts/check_specs_index.py` checks both.

## Repository layout

| Path | Contents |
| --- | --- |
| `crates/` | The `binary-jolt-*` Rust crates. The book's [Crate map and data flow](docs/book/src/implementation/crates.md) says what each crate does and how they fit together. |
| `crates/binary-jolt-verifier` | The verifier, its trust boundary, the proof format and parameter admission |
| `crates/binary-jolt-prover` | The staged prover, its CPU kernels and continuations |
| `crates/binary-jolt-cuda` | The CUDA prover |
| `crates/binary-jolt-bench-prod` | The end-to-end benchmark harness |
| `BinaryJoltQed/` | The Lean 4 development |
| `third-party/sail-riscv-lean/` | The Lean translation of the Sail RISC-V model |
| `docs/book/` | The Binary Jolt book |
| `scripts/` | CI, consistency checks, and parameter and soundness calculations |

Example guests are under `crates/binary-jolt-prover/benches/guests/` (including ECDSA recovery,
post-quantum signature aggregation and continuation workloads) and
`crates/binary-jolt-trace/tests/fixtures/`.
[`prove_block.rs`](crates/binary-jolt-recursion/examples/prove_block.rs) proves an Ethereum block
with the [jeth](https://github.com/a16z/jeth) guest, which `scripts/build-jeth-guest.sh` builds.
[`prove_program.rs`](crates/binary-jolt-recursion/examples/prove_program.rs) proves any guest ELF
in continuation chunks and aggregates the chunk proofs by recursion into one root proof. The
execution must take 2 to 256 chunks, and the memory layout must include an untrusted advice region.

## Development setup

- **Rust.** Install [rustup](https://rustup.rs/). The first Cargo command installs the toolchain
  pinned in [`rust-toolchain.toml`](rust-toolchain.toml). On x86-64, set
  `RUSTFLAGS="-D warnings -C target-feature=+avx2,+pclmulqdq"`, as CI does. For faster
  incremental builds, use the `build-fast` profile: `cargo build --locked --profile build-fast`.
- **Python 3.11 or newer** for the checks under `scripts/`.
- **Tools:** [cargo-nextest](https://nexte.st/), [just](https://github.com/casey/just),
  [taplo](https://taplo.tamasfe.dev/), [typos](https://github.com/crate-ci/typos),
  [cargo-machete](https://github.com/bnjbvr/cargo-machete),
  [cargo-audit](https://github.com/rustsec/rustsec/tree/main/cargo-audit) and, for the book,
  [mdBook](https://rust-lang.github.io/mdBook/) 0.4.
- **Lean 4**, through [elan](https://github.com/leanprover/elan), if you change
  `BinaryJoltQed/`. Build it with `cd BinaryJoltQed && lake exe cache get && lake build`.
- **Pre-push hook.** `git config core.hooksPath scripts/hooks` installs a hook that runs
  `cargo fmt --all --check`, `taplo fmt --check`, `typos` and the style invariants before each
  push.

## Reproduce the CPU fixtures

From the repository root, use Python 3.11 or newer with `lzma`, `rsync`, Cargo and
`cargo-nextest`. Start with the [development setup](#development-setup) above.

```sh
python3 -B scripts/binary_jolt_regen.py --check cpu
```

The check regenerates all 20 CPU artifacts in scratch space and compares their SHA-256
digests with the [epoch manifest](scripts/binary-jolt-epoch-artifacts.json). A successful
run prints `cpu: reproduced 20 artifacts`. To update fixtures intentionally, run
`python3 -B scripts/binary_jolt_regen.py --write cpu`, inspect `git diff` for output and
manifest changes, then rerun the check.

The [bundled inputs](scripts/fixtures/shape-inputs/) contain the plan for Ethereum block
26437503 and the compressed RISC-V guest from
[Jeth](https://github.com/a16z/jeth/tree/a316c311e13080f49a4a379cd9cd19e69d19b93f).
The generator verifies both inputs against the manifest and uses them to derive
`block-key.bin`. The [Jeth build](scripts/build-jeth-guest.sh) depends on the absolute
checkout path, so the fixture preserves the exact ELF pinned in the
[block lock](scripts/jeth-guest/block.lock.json).

To use your own copy, pass `--inputs-dir DIR` or set `REGEN_INPUTS=DIR`. The directory
must contain `shape-inputs/block-26437503-plan.json` and the uncompressed
`shape-inputs/jeth-guest-c040eb49.elf`. A local `shape-inputs/` at the repository root
also takes precedence over the bundled files. If validation fails, check your overrides
before changing any pins.

## Checks before a pull request

`just` lists the recipes for the commands below.

```sh
# Formatting, spelling and unused dependencies
cargo fmt --all --check
taplo fmt --check
typos .
cargo machete && cargo machete --with-metadata

# Clippy on the feature sets that CI checks, with warnings denied
just clippy

# Tests: always use nextest, and select the crates your change touches
cargo nextest run --locked -p binary-jolt-verifier --features test-utils --cargo-quiet
cargo nextest run --locked -p binary-jolt-prover --features test-utils --cargo-quiet
cargo nextest run --locked -p binary-jolt-transcript --cargo-quiet

# Dependency advisories
cargo audit --deny unsound --deny yanked
```

`scripts/ci/quick-lints.sh` runs the fast checks of CI in one command, including the style
invariants, the file layout, formatting, unused dependencies, the spec index, the grinding
ledger, the freshness of the generated Lean tables, the documentation citations and the book. Point it at the commit
your branch starts from:

```sh
QUICK_LINTS_BASE=$(git merge-base HEAD origin/HEAD) bash scripts/ci/quick-lints.sh
```

If you change the book, also build it: `mdbook build docs/book`. If you change a Lean file or a
table that the Lean development reads, build `BinaryJoltQed/`. CI also runs the proof-test
suites (verifier, wire format, tamper and mock CUDA) and the CUDA builds.

## Code style

- Format with `cargo fmt` and keep Clippy free of warnings.
- Name math dimensions as in the paper, such as `log_T` and `ram_K`. Crates allow
  `non_snake_case` for them.
- Import types, traits, enums and constants, and refer to them by their short names.
  `scripts/check_style_invariants.py` enforces this rule on new lines, together with the other
  machine-checked style rules that its docstring lists.
- Give each protocol formula, sizing law, schedule and state transition one owner. Encode
  correlated state with typed structs, enums and `Option`, never with sentinel values.
- Enforce invariants at public boundaries in release builds with typed errors, not with
  `debug_assert!`.
- Keep comments for invariants, `SAFETY:` notes, constraints imposed from outside, and the reasons
  for not taking an obvious alternative. Delete comments that narrate the code or record its
  history.
- Benchmark changes to hot paths before and after. [Benchmarks](docs/book/src/guide/benchmarks.md)
  describes paired runs.

### Lints

The workspace (`Cargo.toml`, `[workspace.lints]`) enables `clippy::pedantic` as warnings, warns
on `unused_results`, and denies `dbg_macro`, `todo`, `unimplemented`, `print_stdout`,
`print_stderr`, `undocumented_unsafe_blocks`, `allow_attributes`, `panic`, `unwrap_used` and
`expect_used`. Every `binary-jolt-*` crate inherits these lints except `binary-jolt-keccak-gkr`,
which keeps its own table. Because `allow_attributes` is denied, suppress a lint with
`#[expect(clippy::<lint>, reason = "...")]` at the narrowest scope.

The verifier crate and four crates that it depends on (`binary-jolt-verifier`,
`binary-jolt-arith`, `binary-jolt-integer`, `binary-jolt-transcript` and `binary-jolt-xbigint`)
add a stricter set at the crate root:

- `unsafe_code` is forbidden. The verifier forbids it outside tests and denies it in tests, and
  `binary-jolt-transcript` denies it.
- These Clippy lints are denied: `indexing_slicing`, `get_unwrap`, `string_slice`,
  `fallible_impl_from`, `mem_forget`, `exit`, `panic_in_result_fn`, `let_underscore_must_use`,
  `host_endian_bytes` and `wildcard_enum_match_arm`.
- These Clippy lints warn: `match_same_arms`, `fn_params_excessive_bools`,
  `struct_excessive_bools` and `unnecessary_wraps`.

In these crates, an `#[expect(...)]` needs a reason that a reviewer can check at that site, such
as a lossless cast, an index that the surrounding code bounds, or a wildcard match that fails
closed.

### Tests

Add a test only if it guards a property that a maintainer wants checked regardless of how the
code is written. Start each new test with a `// keep: (<tag>) <reason>` comment, where the tag
names the reason for the test:

| Tag | Reason |
| --- | --- |
| `(a)` | A public contract: prover and verifier entry points and their documented behaviour |
| `(b)` | A regression test for a fixed bug |
| `(c)` | An invariant or algebraic property checked against independent ground truth |
| `(d)` | Wire, format or transcript compatibility: fixtures, frozen digests and golden files |
| `(e)` | A soundness check: a tampered proof, malformed input or mode mismatch that the verifier must reject |

Keep added test lines below added production lines, unless the pull request only adds soundness
tests.

## Pull requests

Pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/), and CI
checks them (`.github/workflows/pr-title.yml`):

```text
<type>[optional scope][optional !]: <description>
```

The allowed types are `feat`, `fix`, `chore`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`,
`style`, `revert` and `spec`. Pull requests are squash-merged, so CI checks only the title, not
the individual commit messages.

Describe what the change does and why, list the checks you ran, and call out any change to proof
or key bytes.

## Licence

Unless you explicitly state otherwise, any contribution that you intentionally submit for
inclusion in Binary Jolt, as defined in the Apache License, Version 2.0, is dual licensed under
the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE), without any
additional terms or conditions.
