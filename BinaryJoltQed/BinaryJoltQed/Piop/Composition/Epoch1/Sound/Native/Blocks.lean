import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Obligations

/-!
# The batch obligations for shapes with no crossing capacity

Some shapes reserve no M table and no physical rank for either crossing family. For such a
shape, the decoded load and store tables of every instance hold no record. This module
states the six blocks of `Obligations` for these shapes.

The outer, reduction and bytecode blocks keep their form. The other three blocks have a simpler
conclusion at zero capacity.

* The slot and cycle group reduces to one fact: no cycle makes a crossing access. The key links
  and the value identities of empty tables hold for any challenges.
* The memory group reduces to the outputs and the protected words, with no crossing rows. The
  base-word bound has no record to constrain.
* The integer clause reduces to its unreserved branch. An enabled M then needs zero Advice
  fetches.

## Main definitions

* `NoCrossingCapacity`: every instance of the shape reserves zero ranks for loads and stores.
* `NoCrossingAccess`, `NativeMemoryHolds`, `UnreservedAdviceHolds`: the simpler conclusions.
* `NativeSlotCycleBlock`, `NativeMemoryBlock`, `NativeIntegerBlock`: the blocks with those
  conclusions, under the premises of the full blocks.

`Proofs/Blocks.lean` states the six blocks for these shapes. It proves that each simpler block
gives the full one. It then assembles `ExtractionRate.LocalIdentities` and knowledge soundness.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations

open Constraints.Run.Epoch1 (OutputsAgree ProtectionHolds)
open Protocol.Tables (ofBool)
open Spec.Epoch1 (Instance Shape)
open Commitment (Bundle)
open CrossingRegistration.AdmittedShape (Auxiliary)
open Obligations (LocalChecked LaneResidualZero ChunksHold BytecodeHolds SlotCycleHolds LanesHold
  MemoryHolds)
open SheetExtraction (selectedRows rowAt)
open Verifier.Transcript (F128)

variable {s : Shape}

/-! ### Zero crossing capacity -/

/-- **The shape reserves no crossing rank.** Every instance of the shape reserves zero physical
ranks for the load family and for the store family.

The reservation is a field of the header records, and the shape fixes those records. The
quantifier over instances matches the premise of the honest proof `EmptyComplete.localComplete`.
A shape with no instance satisfies the premise trivially.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_table` -/
def NoCrossingCapacity (s : Shape) : Prop :=
  ∀ i : Instance s, i.frame.ranks .load = 0 ∧ i.frame.ranks .store = 0

/-! ### The simpler conclusions -/

/-- **No cycle makes a crossing access.** At every cycle, the crossing bit of the native row is
clear.

`SheetExtraction.rowAt` reads the crossing bit of cycle `j` from the trace sheet and the public
rows. The bit is set when Zicclsm is enabled and the access at `j` extends past its first word.
With empty crossing tables, the coverage identity of `Obligations.SlotCycleHolds` reduces to
this statement.
`crates/binary-jolt-arith/src/decode.rs::CrossingControl`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def NoCrossingAccess (i : Instance s) (sheets : s.Sheets) : Prop :=
  ∀ j, (rowAt i sheets j).2 = false

/-- **The memory conclusions with no crossing rows.** The final RAM matches the public outputs,
and no store changes a protected word.

These are the first two conjuncts of `Obligations.MemoryHolds`, with an empty list of crossing
rows. At zero capacity the decoded tables hold no record. The third conjunct of
`MemoryHolds`, the base-word bound, then constrains nothing.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def NativeMemoryHolds (i : Instance s) (sheets : s.Sheets) : Prop :=
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let bits := fun j c => (ofBool (B j c) : F128)
  OutputsAgree i.frame.widths bits [] (selectedRows i) ∧
    ProtectionHolds i.frame.widths bits [] (selectedRows i) i.base.protectedWords

/-- **The integer clause with no M reservation.** If M is enabled, no cycle of the native trace
fetches an Advice row.

This is the second branch of `Obligations.IntegerClauseHolds`, as a separate statement. A
shape with no M reservation selects that branch. Read `trace` as the trace sheet, reindexed to
the admitted dimensions. `adviceRowTable` is one at the bytecode rows of the Advice variant and
zero elsewhere. `fetch` reads it at the row that cycle `j` executes.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def UnreservedAdviceHolds (i : Instance s) (sheets : s.Sheets) : Prop :=
  let f := i.frame
  let P := selectedRows i
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  f.registration.configuration.m = true →
    ∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
        (dim : a.logT = f.logT),
      a.widths = f.widths ∧ native.configuration = f.registration.configuration ∧
      HEq native.pub P ∧
      let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
      ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
        (Piop.Memory.Bytecode.adviceRowTable native) j = 0

/-! ### The blocks with the simpler conclusions -/

variable (off : s.placement.integer = none) (aux : Auxiliary)

/-- **The slot and cycle block at zero capacity.** Sheets in which some cycle makes a crossing
access are rejected.

The premises are those of `Obligations.SlotCycleBlock`. Only the conclusion is simpler. At zero
capacity, `NoCrossingAccess` implies `Obligations.SlotCycleHolds`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def NativeSlotCycleBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → BytecodeHolds i d.2 →
    LocalChecked off aux i d (NoCrossingAccess i d.2)

/-- **The memory block at zero capacity.** Sheets with wrong outputs or a changed protected word
are rejected.

The premises are those of `Obligations.MemoryBlock`. Only the conclusion is simpler. At zero
capacity, `NativeMemoryHolds` implies `Obligations.MemoryHolds`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def NativeMemoryBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → BytecodeHolds i d.2 → SlotCycleHolds i d.2 →
    LanesHold i d.2 → LocalChecked off aux i d (NativeMemoryHolds i d.2)

/-- **The integer block with no M reservation.** If M is enabled, sheets in which some cycle
fetches an Advice row are rejected.

The premises are those of `Obligations.IntegerBlock`. The conclusion is the branch of the
integer clause that `off` selects.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def NativeIntegerBlock (i : Instance s) (d : (Bundle s).Data) : Prop :=
  LaneResidualZero i d → ChunksHold i d.2 → BytecodeHolds i d.2 → SlotCycleHolds i d.2 →
    LanesHold i d.2 → MemoryHolds i d.2 → LocalChecked off aux i d (UnreservedAdviceHolds i d.2)

end BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations
