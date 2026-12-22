import BinaryJoltQed.Spec.Defs.Relation
import BinaryJoltQed.Constraints.Run.Defs.Honest.Epoch1

/-!
# The epoch-1 class census of a Sail run

Epoch 1 bounds every public class by its own live count. The census of a run counts the steps of
each record type: an M class counts its active M instructions, and a crossing class counts the
crossing accesses of one access kind and byte offset, discarded loads included. Every other type
has no step in this model.

The verifier checks coverage by parity, so an extracted run can have fewer steps of a class than
the header's live count, never more. The live count is at most the class capacity, and the family
totals are the sums over classes. The epoch-5 relation in `Spec/Defs/Relation.lean` stays in
place until its consumers switch.

## Main definitions

* `StraddleFamily.kind`, `straddleType`: the catalogue row of a family and the record type of a
  straddling pair.
* `straddlePairOf`, `straddleClassOf`: the class of the access in a Sail state.
* `classCount`: the steps of each record type in a run.
* `FitsCapacity`: each class fits its live count, and M fits the BitZ plan.

## Main results

`Spec/Proofs/Counts/Epoch1.lean` relates the census to the run-derived counts and the family
totals, and `Spec/Proofs/RunHeader/Epoch1.lean` derives the family bounds of `FitsCapacity`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier Rv64i
open Piop.Reduce.Ports (StraddlePair)

/-- The catalogue row of a Zicclsm family, whose classes are the crossing record types.
`crates/binary-jolt-arith/src/straddle.rs::Family::kind` -/
def _root_.BinaryJoltQed.Spec.StraddleFamily.kind : StraddleFamily → Full.FamilyKind
  | .load => .straddleLoad
  | .store => .straddleStore

/-- The record type of a straddling pair: the load class at its position in
`Family::StraddleLoad.pairs`, else the store class at its position in
`Family::StraddleStore.pairs`, else `none`.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::straddle` -/
def straddleType (pair : StraddlePair) : Option Full.Epoch1.RecordType :=
  (Full.Epoch1.familyTypes .straddleLoad ++ Full.Epoch1.familyTypes .straddleStore).find?
    (·.straddlePair? == some pair)

/-- The class of the access in the current state when it crosses a word: the row's access kind
and the byte offset of the address. A load to `x0` has a discard kind. The RAM window starts on a
word boundary, so the offset is the address modulo eight.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
def straddlePairOf (source : Program) (state : SailState) : Option StraddlePair := do
  let instruction ← fetchedInstruction source state
  let access ← accessOf state instruction
  let kind ← instruction.accessKind
  if 8 < access.address.toNat % 8 + access.width then
    some ⟨kind, access.address.toNat % 8⟩
  else none

/-- The crossing record type of the access in the current state, `none` when it does not cross.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
def straddleClassOf (source : Program) (state : SailState) : Option Full.Epoch1.RecordType :=
  (straddlePairOf source state).bind straddleType

/-- The number of steps of a run with record type `type`, from the state before each step.
An M class counts its active M instructions, a crossing class its crossing accesses, and every
other type is zero because the model executes only RV64IM.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_counts` -/
def classCount {n : ℕ} (source : Program) (states : Fin (n + 1) → SailState) :
    Full.Epoch1.RecordType → ℕ
  | .m mClass => integerCount source states mClass
  | .straddleLoad pair =>
    (Finset.univ.filter fun step : Fin n =>
      straddleClassOf source (states step.castSucc) = some (.straddleLoad pair)).card
  | .straddleStore pair =>
    (Finset.univ.filter fun step : Fin n =>
      straddleClassOf source (states step.castSucc) = some (.straddleStore pair)).card
  | _ => 0

/-- The run must fit the record tables that the verifier accepts for this epoch-1 header and BitZ
plan. Each class must have at least as many live records as the run has steps of that class.
Parity coverage requires an odd number of records per covered cycle and permits duplicate pairs,
so an extracted run can need fewer records than the header declares, never more.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
structure FitsCapacity {n : ℕ} {configuration : Configuration} {logT : ℕ}
    (header : Header configuration logT) (bitzPlan : Option BitzPlan) (source : Program)
    (states : Fin (n + 1) → SailState) : Prop where
  /-- Each record type has at least one live record per step of its class. The class tiles of a
  family hold exactly the live counts, so a covered step of class `h` needs a record of class `h`.
  `crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
  census : ∀ type, classCount source states type ≤ header.records.liveCount type
  /-- All M classes share the capacity of the selected BitZ plan.
  When a plan is present, the combined count must fit its `2^logSlots` slots.
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
  slots : ∀ plan ∈ bitzPlan, ∑ mClass, integerCount source states mClass ≤ 2 ^ plan.logSlots

end BinaryJoltQed.Spec.Epoch1
