import BinaryJoltQed.Verifier.ProofHeader

/-!
# Messages of the integer-arithmetic argument and the Keccak reduction

Two instruction extensions compute over integers rather than bits: M (multiplication and
division) and Xbigint (wide-integer operations). The prover supplies their results as advice,
and *BitZ*, the integer-arithmetic argument, proves them correct over a prime field.
For M, BitZ establishes the premise `Configured.IntegerRecord` of the M cycle theorems
(`Cycle/Statements/M.lean`). BitZ then *covers* the records: it proves that the records it
checked are the ones the trace uses. The Xkeccak extension adds a Keccak-f permutation family,
which a GKR argument reduces before the first constraint check.

The prover can send an initial arithmetic proof (the *front*), which checks integer
computations over a prime field before the constraint point is drawn. Without Xbigint,
the prover sends this proof exactly when the placement reserves M ranks. With Xbigint, the
arithmetic plan determines its presence. The Keccak reduction runs when either partition
has reserved slots. Lean uses placeholders for these arguments between the core Sum-check batches.
Each core batch includes the messages that these arguments contribute during its rounds.

## Main definitions

* `ArithmeticFrontPlaceholder`, `ArithmeticFrontAt`: BitZ's arithmetic front, indexed by the
  M pointer flag.
* `KeccakReductionPlaceholder`: the Keccak GKR reduction.
* `FrontExtensions`: the segment after the trace commitment and before the constraint check,
  with `FrontExtensions.commitsAuxiliaryTable`.
* `closesRecords`: whether the proof closes integer records after the router cycle reduction.
* `CoverageRegistrationPlaceholder`, `RecordClosingPlaceholder`,
  `AuxiliaryOpeningPlaceholder`: the later segments.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages.Arithmetic

open Bytecode

/-- Placeholder for the initial arithmetic proof, including the prime-selection nonce,
polynomial proof, optional auxiliary commitment, arithmetic partial sums, exponentiation proof,
claims obtained by splitting evaluations and any nonce for the sparse checks. A value currently
records only whether the prover commits to an auxiliary table, which determines whether the
proof includes an opening of that table.
`crates/binary-jolt-verifier/src/bitz/proof.rs::ArithmeticProof` -/
structure ArithmeticFrontPlaceholder where
  /-- Whether the front commits to an auxiliary table, which BitZ's plan decides from the
  records. The proof then sends the table's 128 partial sums with the constraint check and opens
  the table after the trace opening. Rust field `auxiliary` of
  `crates/binary-jolt-verifier/src/bitz/proof.rs::ArithmeticProof`. -/
  commitsAuxiliaryTable : Bool

/-- Without Xbigint, the verifier prepares a front exactly when the placement has an M
pointer. A reservation with zero live records still has a pointer. The Xbigint planner
remains separate and its front is optional here.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
`crates/binary-jolt-verifier/src/statement/bigint.rs::CheckedInputs::of_typed_bigint_header` -/
def ArithmeticFrontAt (configuration : Configuration) (integerPointer : Bool) : Type :=
  if configuration.xbigint then Option ArithmeticFrontPlaceholder
  else When integerPointer ArithmeticFrontPlaceholder

namespace ArithmeticFrontAt

variable {configuration : Configuration} {integerPointer : Bool}

/-- Supply the M front according to the reservation when Xbigint is disabled. -/
def ofIntegerFront (noBigint : configuration.xbigint = false)
    (front : When integerPointer ArithmeticFrontPlaceholder) :
    ArithmeticFrontAt configuration integerPointer :=
  cast (ite_eq_right (by simp [noBigint])).symm front

/-- The front as an option, with `some` exactly when the proof sends one. -/
def toOption (front : ArithmeticFrontAt configuration integerPointer) :
    Option ArithmeticFrontPlaceholder :=
  if holds : configuration.xbigint = true then cast (ite_eq_left holds) front
  else (cast (ite_eq_right holds) front : When integerPointer _).toOption

end ArithmeticFrontAt

/-- Placeholder for the proof that reduces Keccak permutation claims to evaluations of the
circuit's inputs. The verifier draws the low coordinates, absorbs the partition outputs and
flags, then draws a selector only if both partitions are occupied. Include the nonces for those
positive-difficulty draws, the rounds shared with integer arithmetic and the registration of
the RAM claims. A value currently records only presence.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs::KeccakPortProof` -/
structure KeccakReductionPlaceholder where

/-- The messages after the trace commitment and before the nonce of the constraint point: BitZ's
arithmetic front and the Keccak reduction. They form one segment of the protocol because Rust
interleaves them: the Keccak reduction runs inside the arithmetic front when they share rounds,
and otherwise between the front and its sparse prologue. The record fixes the segment, not the
order inside it. Each part is present as the header decides: the front as `ArithmeticFrontAt`
says, and in the epoch-4 model the Keccak reduction exactly when the Keccak family has records.
When neither argument runs the segment carries no prover data. Epoch 5 changes this. See docs/trust.md.
In epoch 5, `read_body` runs the Keccak reduction whenever a Keccak partition has a positive
capacity (`crates/binary-jolt-verifier/src/statement/keccak.rs::FamilyDescriptor::keccak_ports`),
even when no Keccak call runs. For example, a pinned capacity profile can reserve 18 short
Keccak records for a chunk with no Keccak call
(`crates/binary-jolt-prover/src/family/capacity.rs::CapacityProfile`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs::verify_reduction_stream` -/
structure FrontExtensions (configuration : Configuration)
    (exponents : FamilyExponents configuration) (integerPointer : Bool) where
  /-- BitZ's arithmetic front. -/
  arithmetic : ArithmeticFrontAt configuration integerPointer
  /-- The Keccak GKR reduction, present exactly when the Keccak family has records in the
  epoch-4 model. In epoch 5 it is present whenever a Keccak partition has a positive capacity. -/
  keccakReduction : When exponents.keccakOccupied KeccakReductionPlaceholder

/-- Whether BitZ's front commits to an auxiliary table: the front is present and plans one. A
proof without a BitZ front has no auxiliary table. -/
def FrontExtensions.commitsAuxiliaryTable {configuration : Configuration}
    {exponents : FamilyExponents configuration} {integerPointer : Bool}
    (front : FrontExtensions configuration exponents integerPointer) : Bool :=
  match front.arithmetic.toOption with
  | some arithmetic => arithmetic.commitsAuxiliaryTable
  | none => false

/-- Placeholder for the membership phase of M coverage after the constraint check.
In the epoch-4 model the verifier draws a membership point only for a nonempty M table.
Epoch 5 changes this. See docs/trust.md. In epoch 5 it draws one whenever M ranks are reserved, even with
no live record (`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`). The prover supplies a
nonce only at positive difficulty. In the epoch-4 model, a proof without M records has no
prover contribution. A registered empty placement then absorbs an empty coverage vector, and a
missing integer argument absorbs nothing (`replayEmptyPreparation`). Epoch 5 decides by
reservation instead. When no M rank is reserved,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` discards the
registration, and `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`
checks advice coverage with a zero M contribution and absorbs nothing. When M ranks are
reserved, `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`
reads one contribution even when every live count is zero, and
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` absorbs it. A value currently records only the presence of the membership
phase.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/committed.rs::CoverageProof` -/
structure CoverageRegistrationPlaceholder where

/-- Reserved M ranks require closing even when they contain only padding. The deferred
Xbigint model still uses its own live counts.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def closesRecords (integerPointer bigintLive : Bool) : Bool :=
  integerPointer || bigintLive

/-- Placeholder for closing the integer records before the memory read check. The verifier
checks the M coverage contribution, draws pointer challenges and computes the column claim
from the earlier reads. Rust also closes reserved Xbigint classes with no live calls.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::BigintBridgeProof` -/
structure RecordClosingPlaceholder where

/-- Placeholder for the opening of BitZ's auxiliary table, sent after the trace opening. Lean
does not model it yet; a value records only that it is present. Rust field `opening` of
`crates/binary-jolt-verifier/src/bitz/proof.rs::AuxiliaryProof`. -/
structure AuxiliaryOpeningPlaceholder where

end BinaryJoltQed.Verifier.Stages.Arithmetic
