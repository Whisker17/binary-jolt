import BinaryJoltQed.Spec.Defs.HonestHeader
import BinaryJoltQed.Spec.Defs.Relation.Epoch1

/-!
# The epoch-1 header for completeness

The prover counts the steps of every public class of the run and declares one entry per class
that the capacity policy keeps. Every entry of an M, Xbigint, binary or crossing class carries its
exact live count, possibly zero, and only the Keccak partitions carry none. The policy acts on
each class separately: the ladder rounds each class count, and a pinned profile fixes each class
capacity. The epoch-5 header in `Spec/Defs/HonestHeader.lean` stays in place until its consumers
switch.

## Main definitions

* `runClassCount` counts the steps of one record type in the first `n` steps.
* `CapacityPolicy` rounds a class count to a capacity by the ladder rule or a pinned profile.
* `honestRecords` declares the epoch-1 record entries of the run.
* `honestHeader` combines the record entries with the RAM exponent and final PC.

## Main results

`Spec/Proofs/Counts/Epoch1.lean` proves that the honest entries are valid and carry the exact
census, and `Spec/Proofs/RunHeader/Epoch1.lean` reads it back per class and per family.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier Rv64i

/-- The number of steps of record type `type` in the first `n` steps. Step `k` uses the state
after `k` calls to `try_step` from `sailInit inst`. An M class counts its active M instructions, a
crossing class its crossing accesses, discarded loads included, and every other type is zero.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts` -/
def runClassCount {shape : Shape} (inst : Instance shape) (n : ℕ) :
    Full.Epoch1.RecordType → ℕ
  | .m mClass => runIntegerCount inst n mClass
  | .straddleLoad pair =>
    ((Finset.range n).filter fun step =>
      (runState inst step).bind (straddleClassOf inst.source) = some (.straddleLoad pair)).card
  | .straddleStore pair =>
    ((Finset.range n).filter fun step =>
      (runState inst step).bind (straddleClassOf inst.source) = some (.straddleStore pair)).card
  | _ => 0

/-- The prover's rule for turning a class count into a declared capacity. The default rule
`ladder` rounds each count with `ladder_k(2, ·)`. A pinned profile fixes the capacity of each
record type, with zero for a type the profile omits.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy`,
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityProfile` -/
inductive CapacityPolicy
  /-- The default rule `CapacityRule::Ladder`. -/
  | ladder
  /-- A pinned profile: the capacity of each epoch-1 record type, zero when the profile omits it.
  `crates/binary-jolt-prover/src/family/capacity.rs::CapacityProfile` -/
  | profile (capacity : Full.Epoch1.RecordType → ℕ)

/-- The declared capacity of a type with `count` records, zero to omit the type, and `none` when
the policy rejects the count. The rule reads only this type and its count. The ladder rounds the
count, so zero records omit the type. A profile keeps its pinned capacity when the count fits it,
so a profiled class with no record stays present with a zero live count. A type outside the
profile must have no record. Both the count and the capacity must fit in 32 bits.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityPolicy::capacity`,
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round`,
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity` -/
def CapacityPolicy.capacity : CapacityPolicy → Full.Epoch1.RecordType → ℕ → Option ℕ
  | .ladder, _, count => Full.ladderK 2 count
  | .profile pinned, type, count =>
    if 2 ^ 32 ≤ count ∨ 2 ^ 32 ≤ pinned type then none
    else if pinned type = 0 then (if count = 0 then some 0 else none)
    else if count ≤ pinned type then some (pinned type) else none

/-- The epoch-1 record entries the prover declares for the first `n` steps: for each record type
in wire order, the policy's capacity of its class count, with the count whenever the type has
one. A zero capacity omits the type. The result is `none` when the policy rejects a count.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
def honestRecords {shape : Shape} (inst : Instance shape) (n : ℕ) (policy : CapacityPolicy) :
    Option Full.Epoch1.RecordEntries :=
  Full.Epoch1.RecordType.all.filterMapM fun type => do
    let count := runClassCount inst n type
    let capacity ← policy.capacity type count
    pure (if capacity = 0 then none
      else some ⟨type, capacity, if type.hasCount then some count else none⟩)

/-- The honest epoch-1 header describes the run of `n` steps at the RAM exponent of the shape.
The prover combines the PC after `n` steps with the record entries that `policy` declares, by
default the ladder rule. The result is `none` when the policy rejects a class count. Admission
checks the capacities against the registration and the cycles.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records`,
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declare` -/
def honestHeader {shape : Shape} (inst : Instance shape) (n : ℕ)
    (policy : CapacityPolicy := .ladder) : Option (Header shape.configuration shape.logT) :=
  (honestRecords inst n policy).map fun records =>
    { logKRam := shape.logKRam
      finalPc := haltPc inst n
      records := records }

end BinaryJoltQed.Spec.Epoch1
