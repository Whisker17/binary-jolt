# Agent instructions

Binary Jolt is an RV64I hash-based zkVM over binary fields (`F_2^128`), using the WHIR polynomial commitment scheme, Twist/Shout lookups, and GKR Keccak. This file guides coding agents and contributors; `AGENTS.md` links to it.

The proof format is epoch 1 (`FORMAT_EPOCH = 1`, `PLACEMENT_RULE_VERSION = 1`). The verifier crate defines the proof and key bytes, and the book's [Formats and epochs](docs/book/src/08-formats.md) chapter describes their structure. A change to those bytes, to the transcript, or to the parameter rows that the verifier admits starts as a spec (see [Docs and specs](#docs-and-specs)), and its pull request says so.

## Agent workflow

- Read relevant code before asking about repository facts; search with `rg`.
- Lead with results, report only checks you actually ran, and keep explanations concise.
- Run Cargo builds and tests on a machine with enough memory. Whole-program proof tests peak at about 7 GB each, and `.config/nextest.toml` runs them one at a time.
- On x86_64, CI and release builds require `-C target-feature=+avx2,+pclmulqdq`. CI sets `RUSTFLAGS="-D warnings -C target-feature=+avx2,+pclmulqdq"`; set the same flags locally.

## Crate codemap (`crates/binary-jolt-*`)

The `jolt-*` dependency crates (such as `jolt-field` and `jolt-sumcheck`), `common`, and `tracer` come from the `a16z/jolt` `extension-points` revision pinned in `Cargo.lock`, not from this workspace. To run an upstream target, prepare a checkout with `scripts/ci/checkout-jolt.sh <empty-dir>`.

- `binary-jolt-arith`: field, word, and trace-row encodings; `Configuration`, `FamilyKind`, `Bytecode`, `Layout`, `Words`, `LaneWitness`, `LaneValues` (the Spartan outer lane relation), `LaneLayout` (`configuration.rs`, `family/`, `bytecode.rs`, `layout.rs`, `words.rs`, `rows.rs`, `lanes.rs`).
- `binary-jolt-integer`: runtime prime fields for BitZ integer proofs, with Montgomery arithmetic under a modulus chosen at proof time (`field.rs`, `field/`, `montgomery.rs`), primality tests (`primality.rs`), and unbiased rejection sampling (`sample.rs`).
- `binary-jolt-xbigint`: the `no_std` catalogue of Xbigint flavours (`lib.rs`: `BigintFlavour`), with their prime slots, operations, memory ports, and instruction words, shared by guest code and the decoder.
- `binary-jolt-isa`: RV64I decode, ELF loading, instruction profiles, and precompile port fixtures (`decode/`, `elf.rs`, `port_fixture.rs`, `profile.rs`).
- `binary-jolt-tracer`: guest ELF execution and transpilation (`source_trace/`, `transpile/`).
- `binary-jolt-trace`: trace preprocessing and adaptation into cycle facts (`preprocess.rs`, `adapt/`).
- `binary-jolt-kernels`: CPU sumcheck, register/RAM, product-tree, and outer kernels (`round/`, `ram/`, `outer/`, `oracle.rs`, `synth.rs`).
- `binary-jolt-pcs`: WHIR binary-field commitment, NTT, Merkle tree, and opening (`commit.rs`, `open/`, `ntt/`, `merkle.rs`, `query.rs`).
- `binary-jolt-prover`: staged prover, packed plane, optimized CPU kernels, continuations (`prover.rs`: `prove`, `ProverPreprocessing`; `backend.rs`: `BinaryJoltBackend::optimized`; `plane/`, `stages/`, `continuation/`, `recorder.rs`).
- `binary-jolt-verifier`: trust boundary, execution stream, admission, staged verifier (`verifier.rs`, `verifier/entry.rs`: `verify(VerifyRequest)`; `preprocessing.rs`: `VerifierPreprocessing`; `statement.rs`: `Statement`; `format.rs`: `FORMAT_EPOCH`; `admission/`, `whir/`, `claims/`).
- `binary-jolt-planner`: offline WHIR Johnson-regime schedule law (`row.rs`: `Row`, `RowId`; `certificate.rs`, `search.rs`, `rust_table/`).
- `binary-jolt-transcript`: Fiat-Shamir lanes, PoW grinding, and schedule (`lane/`, `schedule/`, `pow/`).
- `binary-jolt-keccak`, `binary-jolt-keccak-f`, `binary-jolt-keccak-gkr`: Keccak census and wrapper (`census/`, `wrapper/`), Keccak-f permutations per architecture (`scalar.rs`, `x86.rs`, `arm.rs`), and the GKR prover and verifier (`prover.rs`, `verify/`, `claims.rs`).
- `binary-jolt-secp256k1`: secp256k1 arithmetic and ECDSA verification (`curve.rs`, `verify.rs`, `xbigint.rs`), and P-256 ECDSA verification (`p256.rs`, `p256/curve.rs`).
- `binary-jolt-recursion`: recursive tree and block-stream proving (`tree/`, `node/`, `guest.rs`).
- `binary-jolt-lean-gen`: generator of the protocol tables in the Lean development `BinaryJoltQed/` (`main.rs`, `protocol/mod.rs`).
- `binary-jolt-cuda`: CUDA prover backend and device runtime (`backend/`, `device/`; kernels in `cuda/`).
- `binary-jolt-bench-prod`: production benchmark harness (`cargo bench --locked -p binary-jolt-bench-prod --bench real_programs`; its `README.md` describes paired runs).

## Protocol pipeline and trust boundary

1. **Trace**: `binary-jolt-tracer` executes the RV64I guest ELF, and `binary-jolt-trace` adapts the execution rows into cycle facts and related records (`adapt.rs`: `Execution`).
2. **Preprocess**: `binary-jolt-prover` (`ProverPreprocessing`) and `binary-jolt-verifier` (`VerifierPreprocessing`) bind the program, WHIR setup, and `Admission`. `VerifierPreprocessing::public` takes a `PublicProgram` (`program.rs`), and `VerifierPreprocessing::committed` takes a `ProgramKey` (`key.rs`).
3. **Commit and prove**: `binary-jolt-prover` builds the packed `BinaryJoltWitness` from the cycle facts (`plane.rs`), then orchestrates WHIR commitments (`binary-jolt-pcs`), sumcheck stages (`binary-jolt-kernels`), and GKR Keccak (`binary-jolt-keccak-gkr`), with optional CUDA acceleration (`binary-jolt-cuda`).
4. **Verify**: `binary-jolt-verifier` validates `FORMAT_EPOCH = 1` (`format.rs`), checks the `Statement` (`statement.rs`) against `VerifierPreprocessing`, and verifies every proof byte as untrusted.

- Points and indices are least-significant-bit first; sumcheck binds low to high, with columns before cycles in the Bits table.
- The prover declares exact capacities in `RecordEntries`. The verifier checks integer live counts against those capacities and derives placement from the capacities. The execution body starts at an 8-byte boundary. Each positive grinding site carries one little-endian `u64` nonce.
- `Admission::admit(policy, bytes)` is the only way to admit a row: it admits descriptor bytes, and every proof and key is registered. `DescriptorPolicy::release()` requires WHIR trace `parameter_set = 5` (`r1-s2`) and a row inside the soundness certificate (`admission/descriptor/soundness.rs::Certificate::covers`), and it requires a certified continuation profile for an advised multi-chunk row. `CERTIFIED_PROFILES` (`admission/descriptor/continuation/profiles_generated.rs`, written by `grinding_policy --continuation-write`) certifies committed programs of every configuration with Zicclsm under both hash suites (SHA3-256 and Keccak-256), for `log_T` 1 through 28. Every row except the node's follows one size law (`admission/descriptor/rows.rs::general_sizes`): traces up to 2^28 cycles, RAM up to 2^31 words. `DescriptorPolicy::with_continuations(chunk_cap)` is the capped opt-in for uncertified continuations and recursive chunk children, with `chunk_cap` at most `CONTINUATION_ADVICE_CHUNK_CAP`. `DescriptorPolicy::experimental()` (`cfg(test)` or `--features test-utils`) also admits parameter-valid rows outside the certificate. A `ProofKind::RegisteredNative` proof (kind 2) carries the registration digest; kind 1 is unassigned.

## Docs and specs

- The Binary Jolt book (`docs/book/src/`, structure in `SUMMARY.md`) describes the protocol, the security argument and the verifier contract at the design level, as the paper and the Jolt book do: what each component does, why, and the math. It is not a code companion. Keep file paths, `path.rs::Symbol` citations, internal constants, counts and byte layouts out of its prose; each chapter may end with one "In the code" paragraph that names crates and a few entry points. `scripts/ci/check_docs_book.py` rejects file paths outside that paragraph. The code and its rustdoc define exact behaviour and bytes. Update the book when the design, the structure of the format, the security level or a public API changes, not when code moves. The code wins where the two disagree; fix the book when you find a disagreement. Appendix C (`decisions.md`) records the design rationale.
- Propose a major change as a spec before implementing it. Copy `specs/TEMPLATE.md` to `specs/<feature-name>.md` and add a row for it to `specs/INDEX.md`, which defines the status values (`proposed`, `current`, `superseded-by: <path>`, `retired`) and the supersession grammar. When the change lands, fold the spec's design and rationale into the book chapter that covers that part of the system, at the book's level of detail, then delete the spec and its index row. The `new-spec`, `analyze-spec`, and `implement-spec` skills in `.claude/skills/` drive this workflow, and `update-docs` updates the book after code changes.
- Specs cite local Rust as `path.rs::Symbol`, never by line number; the book does so only in its "In the code" paragraphs. Cite upstream `a16z/jolt` code with commit-pinned blob links with line anchors; `scripts/check_doc_citations.py` documents the allowed form.

## CI and verification

Set `BASE` to the commit your branch starts from:

```bash
BASE=$(git merge-base HEAD origin/HEAD)

# Style, layout, spec index, and docs checks (no Cargo)
python3 -B scripts/check_style_invariants.py --base "$BASE"
python3 -B scripts/check_file_sizes.py --layout --all
python3 -B scripts/check_specs_index.py
python3 -B scripts/check_doc_citations.py
python3 -B scripts/ci/check_docs_book.py --no-fragment-checks
typos .

# The fast lints of CI in one command (runs Cargo and taplo)
QUICK_LINTS_BASE="$BASE" \
  QUICK_LINTS_HEAD=$(git rev-parse HEAD) \
  bash scripts/ci/quick-lints.sh
```

- `just` lists the format, lint, and test recipes; `just clippy` runs Clippy on the feature sets that CI checks.
- Run tests with `cargo nextest run --cargo-quiet`, never `cargo test` (except `cargo test --doc`). Select the crates your change touches, for example `cargo nextest run --locked -p binary-jolt-verifier --features test-utils --cargo-quiet`.
- `git config core.hooksPath scripts/hooks` installs a pre-push hook that runs the formatting, TOML, spelling, and style checks.
- When `scripts/ci/binary_jolt_changes.py` detects code changes, pull requests run Clippy, the fast proof suites `verifier`, `wire`, and `tamper` (`.github/workflows/rust-binary-jolt-pr.yml`), `mock-cuda` when CUDA paths change, the fast host tests, and the CPU and port-call fixture checks. `scripts/ci/run_binary_proof_tests.py <suite>` runs one suite; it expects the GitHub Actions variables `RUNNER_TEMP`, `GITHUB_STEP_SUMMARY`, and `BASE_REF`.
- Pull requests also run the Lean drift checks in `.github/workflows/binary-jolt-qed.yml` (generated tables, Rust citations, layout, fixture values), without building the proofs.
- Extended CI (`.github/workflows/rust.yml`) runs `LANE=<lane> bash scripts/ci/test_binary_jolt.sh`, and its `others-arith` lane also needs `CENSUS_CHANGED`.

## Code style and lint policy

- Machine-checked invariants (`scripts/check_style_invariants.py`): fold `#[cfg_attr(P, A)]` per predicate; never place `#[allocative(visit = ...)]` on primitive or field containers; never use `Residue<'static>` outside `crates/binary-jolt-integer/`; import types, traits, enums, and constants and reference them by short name (`Kind::ADD`, never `use x::Kind::{self}`).
- Give each protocol formula, sizing law, schedule, and state transition one owner. Encode correlated state with typed structs/enums/Option, never sentinel values.
- Enforce public-boundary invariants in release builds with typed errors; use `non_snake_case` for math dimensions (`log_T`, `ram_K`).
- The workspace denies `allow_attributes`: use `#[expect(clippy::..., reason = "...")]` at the narrowest scope. `binary-jolt-verifier` and the crates it depends on that share its lint set (`binary-jolt-arith`, `binary-jolt-integer`, `binary-jolt-transcript`, `binary-jolt-xbigint`) deny `unsafe_code`, `indexing_slicing`, `panic_in_result_fn`, and `wildcard_enum_match_arm`, among others.
- Tests may expect the panic-family lints (`unwrap_used`, `expect_used`, `panic`, `indexing_slicing`) with a reason, because a panic is how a test fails. Outside tests, a function-level `#[expect(clippy::unwrap_used)]` or `expect_used` is acceptable only where the call cannot fail and avoiding it would hurt readability; the reason states why it cannot fail.

## Comments and tests

- Keep comment density low (`.claude/skills/comment-policy/SKILL.md`): explain invariants, `SAFETY:`, and why-not constraints; delete code narration, banners, and history notes.
- Prefix every new test with `// keep: (x) <reason>` from `.claude/skills/test-policy/SKILL.md`: `(a)` public contract, `(b)` bug regression, `(c)` ground-truth invariant, `(d)` wire/format compatibility, `(e)` soundness rejection.
- Keep added test lines below added production lines unless the pull request's sole purpose is to add soundness tests; remove temporary probes before handoff.
- CI reports line growth but enforces no Rust line or file-size cap. `check_file_sizes.py --layout --all` fails when more than two files in one `crates/binary-jolt-*` folder share a `<prefix>_` name; move such a group into a `<prefix>/` folder. The `BinaryJoltQed` workflow enforces 1,000 nonblank lines on Lean modules and 2,000 on Lean tests (`scripts/check_lean_layout.py`).

## Pull requests

- Pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/); `.github/workflows/pr-title.yml` checks them.
- A pull request needs green CI and an independent review of its final head commit. Check the diff for comment bloat and test bloat before asking for review.
