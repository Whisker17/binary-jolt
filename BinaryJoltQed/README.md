# The interactive proof in Lean 4

**Lean proves perfect completeness and round-by-round knowledge soundness
for an interactive protocol with ideal oracles.** Only knowledge soundness
requires `PublishedPrimeCountBound`, an explicit assumption about 60 prime
intervals. No theorem starts from acceptance of proof bytes by Rust. The
proofs have no unfinished steps (`sorry`).

## Interactive guarantees

The proofs cover the protocol and proof format of epoch 5 for **RV64IM_Zicclsm**.
The Rust verifier implements format epoch 1, which Lean does not yet model. The
[format caveat](docs/trust.md#the-main-caveats) lists the differences. The base
instruction set is RV64I. In configuration mask 3, bit 0 enables multiplication,
division and remainder (M). Bit 1 permits misaligned loads and stores (Zicclsm).
Sail is a language for specifying processors. The proofs use a particular
[RISC-V model translated from Sail](docs/trust.md#sail-and-the-start-of-execution).

In a polynomial interactive oracle proof (PIOP), the prover fixes tables of bits
and answers challenges. An ideal oracle gives the verifier exact evaluations of
the polynomials extending those tables. A **shape** fixes their sizes, how much
space each kind of extra record gets (capacity), where records go (placement)
and the order of messages. [Header admission](docs/trust.md#public-inputs-and-explicit-assumptions)
checks the declared sizes, capacities and placement against the allowed choices.
The public input also requires a program table consistent with the instructions,
initial memory and program digest.

Perfect completeness means acceptance with probability one on honest inputs.
Round-by-round knowledge soundness concerns an extractor that works backwards
through the messages to recover evidence of a run. At each challenge the extractor
maps each candidate witness back to a candidate for the preceding messages.
A **bad draw** lets a valid candidate map to an invalid one. The **path bound**
limits the sum of the error allowances along one interaction.

| Theorem | Premises and conclusion |
| --- | --- |
| `binaryJolt_complete` | Given a bounded Sail run, its honest header under the default capacity rule and correctly padded tables encoding that run, the verifier accepts and agrees with the honest prover’s output with probability one for every challenge oracle. |
| `binaryJolt_pathError_le` | On every path, even if the prover adapts its messages to earlier challenges, the sum of the challenge errors is at most `binaryJoltError` for that shape. |
| `binaryJolt_rbrKnowledgeSound` | Assume `PublishedPrimeCountBound` and [uniform raw draws](docs/trust.md#challenge-distributions). After any history, the chance of a bad draw is at most that challenge’s error allowance. If the verifier accepts and no draw was bad, the extractor recovers the first halt step of a Sail run with the declared final program counter (PC), public outputs and record bounds. |

The [three guarantees](docs/trust.md#three-guarantees) spell out the quantifiers
in the [theorems](BinaryJoltQed/Piop/Composition/Proofs/Statements.lean).
Only knowledge soundness needs the [prime-count hypothesis](docs/trust.md#checking-the-prime-counts).
The [configured theorems](BinaryJoltQed/Piop/Composition/Configured/Proofs/Statements.lean)
allow either mask bit to be on or off (masks 0–3). A
[completeness theorem for capacity policies](BinaryJoltQed/Piop/Composition/Proofs/PolicyComplete.lean)
allows a fixed profile, a choice of capacities in advance even for unused record types.

The [RV64I results](BinaryJoltQed/Run/Statements/RV64I.lean) separate the constraints from the
protocol. Over a field of characteristic two,
[`honestComplete`](BinaryJoltQed/Run/Complete/Transfer.lean) proves the equations for
a full padded run from the public start with aligned accesses. Its columns must
[fit in one sheet](BinaryJoltQed/Protocol/Tables/Layout.lean) of 256 columns.
The [PC range](BinaryJoltQed/Protocol/Tables/Defs/Public.lean) must start on a
four-byte boundary and fit in 64 bits without wrapping. Each instruction needs
a row. The run must reach the specified halt, PC and outputs. Conversely,
[`extract_sound_final_pc`](BinaryJoltQed/Run/Sound/Sound.lean) recovers a machine run from the
[equations](BinaryJoltQed/Protocol/Constraints/Entries.lean) with a terminal evaluation.
This means a point in the cycle variables and a row of claimed column values that
agree with the table polynomials there. Extraction requires valid dimensions, encoded rows,
an aligned program covering every valid row and an aligned RAM window that does not wrap.
Both results exclude M instructions. Extraction requires decidable equality in the field.

Both [standalone Sail lifts](docs/trust.md#standalone-rv64i-premises) require a
supplied initial Sail state with matching registers, PC, RAM, code and platform.
[`sailExtractSound`](BinaryJoltQed/Run/Sail/Lift.lean) assumes that every reachable
store step takes every corresponding Sail state to one representing the new machine state.
[`sailExtractSoundProtected`](BinaryJoltQed/Run/Sail/ProtectedLift.lean) derives
that property from the protection equation, coverage of code words and a row for
each instruction. Both lifts establish agreement through the first halt.
The configured PIOP constructs its own initial state.

For the configured constraints, [`honestPremises_of_sailRun`](BinaryJoltQed/Machine/Run/Proofs/Statements.lean)
derives `Constraints.Run.HonestPremises` from an admissible Sail run within the trace
bound, a valid instance and a protection mask covering all code bytes. For mask 3,
[`honestTable_of_run`](BinaryJoltQed/Piop/Composition/Proofs/Machine.lean) constructs
the honest tables given the run and matching default header. The standalone RV64I
result still assumes `Run.HonestPremises`. No whole-run theorem derives those separate
premises from a Sail run.

Four intermediate results explain the connection.

1. [Sail refinement](BinaryJoltQed/Refinement.lean) relates machine steps to Sail steps from
   matching states. Accesses must stay in bounds and stores must preserve whole words
   containing instruction bytes.
2. [The lane lemma](BinaryJoltQed/Lane/Relation.lean) shows that the 64 equations
   `A · B + C = 0` on routed witness bits hold exactly when the word operations,
   writes, next PC, controls and comparison bit satisfy `CycleRelation`.
3. [One cycle](BinaryJoltQed/Cycle/AllInstructions.lean) gives a machine step for a fetched
   RV64I instruction of an aligned program given the lane relation, correct reads,
   consistent destination writes, bounds and a listed successor. The converse requires
   a nonempty RAM window that enforces alignment.
4. [The mirror lemma](BinaryJoltQed/Protocol/Tables/OneHotMirror.lean) characterizes tables
   with exactly one entry equal to one and all others zero by a polynomial identity in
   characteristic two.

## Trust and limits

The verifier checks admission and computes record placement. Trusted
preprocessing supplies the configured program, agreement between the
source instructions, rows and initial RAM, and the SHA3-256 digest.
Only completeness requires an honest trace. The [assumption tables](docs/trust.md#public-inputs-and-explicit-assumptions)
separate these responsibilities from the [Sail model](docs/trust.md#sail-and-the-start-of-execution)
and the [kernel, axioms and libraries](docs/trust.md#kernel-and-axiom-audit).

The theorems give no security guarantee for WHIR commitments, Fiat–Shamir
challenges or proof-of-work grinding. They exclude precompiles, committed
programs and continuations. The [decoded proof format](docs/trust.md#placeholders-in-the-decoded-proof)
still uses placeholders for extended batches, arithmetic, openings and
other messages. Lean has no proof that Rust parses the same inputs and
performs the same checks.

## Check it yourself

Start at the repository root with Bash, Git, Python 3.11 or later, elan, rustup,
cargo-nextest and network access. The trust and Sail checks also use ripgrep,
`patch`, `find -print0`, `sort -z` and either `sha256sum` or `shasum`. Build the
library and audit its axioms first. The remaining commands compare generated
sources and run tests on fixtures (examples generated by Rust).

```bash
set -e
(
  cd BinaryJoltQed
  lake exe cache get
  lake build @ArkLib/ArkLibLintPlugin:shared
  lake build
  lake lean CheckAxioms.lean
)
python3 -B BinaryJoltQed/scripts/gen_index.py --check
if [ "$(uname -m)" = x86_64 ]; then
  export RUSTFLAGS="-D warnings -C target-feature=+avx2,+pclmulqdq"
fi
cargo fetch --locked
cargo fetch --locked --manifest-path BinaryJoltQed/scripts/citations/items/Cargo.toml
python3 -B BinaryJoltQed/scripts/citations/check_citations.py --require-lines
cargo nextest run --locked -p binary-jolt-lean-gen --cargo-quiet
BinaryJoltQed/scripts/fixtures/fixtures.sh --check
(
  cd BinaryJoltQed
  tests=(test-fixtures test-route-fixtures verify-fixtures whir-schedule-cases
         whir-arith-cases whir-bridge-cases whir-tree-cases whir-wire-cases)
  lake build "${tests[@]}"
  for target in "${tests[@]}"; do ".lake/build/bin/$target"; done
)
cargo run --locked -q -p binary-jolt-lean-gen -- check-routes
third-party/sail-riscv-lean/scripts/check-sail-model.sh --inputs-only
```

Every command should succeed once Lean models format epoch 1. Until then, the
citation check reports the Rust items that epoch 1 removed, and the Lean fixture
checks, which expect epoch 5, reject the epoch-1 fixtures that the generator writes.
`CheckAxioms.lean` allows [listed exceptions](owed-proofs.txt).
For release, require **zero owed proofs** (declarations with a direct proof gap)
and **zero dependent declarations** (other declarations relying on a gap). The [fixture guide](docs/executable-layer/validation.md)
explains what a mismatch means.

## Where things are

Start with the [worked reading of the theorems](docs/reader-path.md). Compare the
[interactive messages with Rust](docs/executable-layer/mask3-events.md) and inspect the
[separate executable RV64I verifier](docs/executable-layer.md).
The [file map and module index](MODULES.md) link to the sources.
The [catalogue](CATALOGUE.md) lists the polynomials and their uses on the RV64I base path.
