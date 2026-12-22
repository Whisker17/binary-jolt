import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Proofs.Batches
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Blocks
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Proofs.Tables
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Proofs.Obligations
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

/-!
# Knowledge soundness for shapes with no crossing capacity

This module states the six batch blocks for shapes with no M reservation and no crossing
capacity. It then assembles them into knowledge soundness of the verifier for those shapes.

At zero capacity, the decoded load and store tables hold no record. Three groups of
conjuncts then simplify. The simpler slot and cycle, memory and integer conclusions imply the
full ones, and this module proves those implications.

## Main results

* `outerBlock`, `reductionBlock`, `bytecodeBlock`: the first three blocks, unchanged.
* `nativeSlotCycleBlock`, `nativeMemoryBlock`, `nativeIntegerBlock`: the other three blocks,
  with the simpler conclusions.
* `slotCycleHolds_of_noCrossingAccess`, `memoryHolds_of_native`,
  `integerClauseHolds_of_unreserved`: the simpler conclusions give the full ones.
* `localIdentities`: the six blocks give `ExtractionRate.LocalIdentities`.
* `knowledge_sound`: round-by-round knowledge soundness at `sheetRate`, with no certificate
  premise.

The six block theorems are open. `knowledge_sound` therefore still depends on them and on
`Obligations.lanesHold_of_residual`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations

open Interactive Interaction
open Constraints.Run.Epoch1 (OutputsAgree ProtectionHolds)
open Spec.Epoch1 (Instance Shape HaltingSailRun)
open Commitment (Bundle)
open CrossingRegistration.AdmittedShape (Auxiliary)
open CompressedBudget (sheetRate)
open UnreservedVerifier (Route)
open Obligations
open private checked_batches from
  BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Proofs.Batches
open Straddle (Table)
open Verifier.Transcript (F128)

open private clear_at_sheets checked_io checked_advice from
  BinaryJoltQed.Piop.Composition.Epoch1.Sound.Native.Proofs.Tables

variable {s : Shape}

/-! ### Empty crossing tables -/

section EmptyTable

variable {family : Straddle.Family} (table : Table family)

/-- **An empty table lists no row.** If the census has no record in use, `Table.live` is the
empty list. -/
theorem live_eq_nil (live : table.census.live = 0) : table.live = [] := by
  simp [Table.live, live]

/-- **An empty table passes the key link.** If the census has no record in use, both sides of
the key link are empty sums. This holds at every coefficient and every point. -/
theorem keyLink_of_empty (live : table.census.live = 0) (logT : ℕ)
    (cycles : ℕ → Straddle.KeyCycle) (α : Straddle.KeyCoefficients F128) (b : Fin 6 → F128)
    (u : Fin table.logRecords → F128) :
    Straddle.TableKeyLinkAt logT table cycles α b u := by
  simp [Straddle.TableKeyLinkAt, Straddle.KeyLinkAt, Straddle.keyCycleSum,
    Straddle.keyRecordSum, Straddle.pushWeight, VirtualOperands.RecordTable.push,
    Straddle.Table.records, live]

/-- **An empty table has a value witness.** Let the table have no record in use and no
physical rank. Then some witness reads the table and satisfies the value identity.

The witness points each rank at its row's cycle and is zero elsewhere. Every read condition
then concerns a rank in use or a physical rank, and there is none. Every residual is zero,
because no rank has a class or a committed increment. -/
theorem value_of_empty (live : table.census.live = 0) (ranks : table.ranks = 0) (view : ℕ)
    (cycles : ℕ → Straddle.LinkCycle) (old : ℕ → BitVec 128) :
    ∃ w, Straddle.ValueReads table view cycles old w ∧ Straddle.ValueHolds table view w := by
  refine ⟨⟨fun g => (table.row g).cycle, fun _ _ _ => 0, fun _ _ _ => 0, fun _ _ _ => 0⟩,
    ⟨fun _ => rfl, fun g hg => absurd hg (by omega), fun g hg => absurd hg (by omega),
      fun _ g hg => absurd hg (by omega)⟩, ?_⟩
  intro g _ k _
  have absent : table.census.unrank g = none := by
    rw [← Option.not_isSome_iff_eq_none, table.census.unrank_isSome_iff]
    omega
  simp [Straddle.ValueWitness.residual, Straddle.Table.valueShape, ranks, absent]

end EmptyTable

/-! ### Zero capacity empties the decoded tables -/

/-- **No physical rank in either family.** At zero capacity, each family reserves zero ranks. -/
theorem ranks_eq_zero (empty : NoCrossingCapacity s) (i : Instance s)
    (family : Straddle.Family) : i.frame.ranks family = 0 := by
  cases family
  exacts [(empty i).1, (empty i).2]

/-- **No record in either decoded table.** At zero capacity, the census of each decoded family
table has no record in use. The count in use never exceeds the reservation. -/
theorem census_live_eq_zero (empty : NoCrossingCapacity s) (i : Instance s) (sheets : s.Sheets)
    (family : Straddle.Family) : (i.frame.decodeTable sheets family).census.live = 0 :=
  Nat.le_zero.mp ((i.frame.census_live_le_ranks family).trans_eq (ranks_eq_zero empty i family))

/-! ### The simpler conclusions give the full ones -/

/-- **No crossing access gives the slot and cycle group.** At zero capacity, if no cycle makes a
crossing access, then `SlotCycleHolds` holds.

Both decoded tables are empty. Their key links and value identities hold by `keyLink_of_empty`
and `value_of_empty`. In the coverage identity both record counts are zero, and the crossing
selector is zero by `NoCrossingAccess`. -/
theorem slotCycleHolds_of_noCrossingAccess (empty : NoCrossingCapacity s) (i : Instance s)
    (sheets : s.Sheets) (clear : NoCrossingAccess i sheets) : SlotCycleHolds i sheets := by
  have live := census_live_eq_zero empty i sheets
  refine ⟨fun family α x u => keyLink_of_empty _ (live family) _ _ α x u, fun family => ?_,
    ?_⟩
  · exact ⟨0, value_of_empty _ (live family) (ranks_eq_zero empty i family) 0 _ _⟩
  · intro j _
    have clear' : ∀ j, (SheetExtraction.rowAt i sheets j).2 = false := clear
    have zero : ∀ family,
        Straddle.countTable (F := F128) (i.frame.decodeTable sheets family).records j = 0 := by
      intro family
      simp only [Straddle.countTable, Straddle.pushWeight, VirtualOperands.RecordTable.push,
        Straddle.Table.records, live, Finset.range_zero, Finset.sum_empty]
    simp [zero, clear', Straddle.boolF]

/-- **The native memory conclusions give the memory group.** At zero capacity, the outputs and
protected words with no crossing rows give `MemoryHolds`.

Both decoded tables hold no record. The list of crossing rows is therefore empty. The base-word
bound quantifies over the ranks in use only, and there is none. -/
theorem memoryHolds_of_native (empty : NoCrossingCapacity s) (i : Instance s)
    (sheets : s.Sheets) (native : NativeMemoryHolds i sheets) : MemoryHolds i sheets := by
  have live := census_live_eq_zero empty i sheets
  have rows : (i.frame.decodeTable sheets .load).live ++
      (i.frame.decodeTable sheets .store).live = [] := by
    rw [live_eq_nil _ (live .load), live_eq_nil _ (live .store), List.append_nil]
  obtain ⟨outputs, protect⟩ := native
  refine ⟨?_, ?_, fun family g hg => absurd hg (by have := live family; omega)⟩
  · rw [rows]
    exact outputs
  · rw [rows]
    exact protect

/-- **The unreserved Advice clause gives the integer clause.** With no M reservation, the
integer clause is its unreserved branch. -/
theorem integerClauseHolds_of_unreserved (off : s.placement.integer = none) (i : Instance s)
    (sheets : s.Sheets) (advice : UnreservedAdviceHolds i sheets) :
    IntegerClauseHolds i sheets := by
  have unreserved : i.frame.placement.integer = none := off
  unfold IntegerClauseHolds
  intro f P B
  split
  · next m reserved => cases unreserved.symm.trans reserved
  · exact advice

variable (off : s.placement.integer = none) (aux : Auxiliary)

/-! ### The six blocks at zero capacity -/

/-- **The outer block at zero capacity.** Sheets with a nonzero lane residual are rejected.

The statement is `Obligations.OuterBlock` at every instance and sheet datum. A proof may use
`outerBlock_of_continuation`. Its continuation is the native exchange tree
`CrossingRegistration.NativeSlotReturn.checked_exchange`, which needs zero capacity.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
theorem outerBlock (empty : NoCrossingCapacity s) : ∀ i d, OuterBlock off aux i d :=
  fun i d => outerBlock_of_continuation off aux i d fun tr _ =>
    CrossingRegistration.NativeSlotReturn.checked_exchange off i
      (CrossingRegistration.RunSlots.routeAt i d.2) (empty i).1 (empty i).2 aux
      (OuterBind.forward i ((IndexedOuter.run off i).eval d tr).2.1) d.2

/-- **The reduction and opening block at zero capacity.** Sheets whose chunk columns are not
one-hot are rejected.

The statement is `Obligations.ReductionBlock` at every instance and sheet datum.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem reductionBlock (empty : NoCrossingCapacity s) : ∀ i d, ReductionBlock off aux i d :=
  fun i d _ => LocalChecked.mono off aux i d And.left (checked_batches off aux empty i d)

/-- **The bytecode block at zero capacity.** Sheets with a wrong entry PC or a final row that
does not halt are rejected.

The statement is `Obligations.BytecodeBlock` at every instance and sheet datum.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem bytecodeBlock (empty : NoCrossingCapacity s) : ∀ i d, BytecodeBlock off aux i d :=
  fun i d _ _ => LocalChecked.mono off aux i d And.right (checked_batches off aux empty i d)

/-- **The slot and cycle block at zero capacity.** Sheets in which some cycle makes a crossing
access are rejected.

The statement is `NativeSlotCycleBlock` at every instance and sheet datum. `slotCycleBlock`
turns it into `Obligations.SlotCycleBlock`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem nativeSlotCycleBlock (empty : NoCrossingCapacity s) :
    ∀ i d, NativeSlotCycleBlock off aux i d := by
  intro i d residual chunks _
  have live := census_live_eq_zero empty i d.2
  refine clear_at_sheets off aux i d ?_ residual chunks
  rw [live_eq_nil _ (live .load), live_eq_nil _ (live .store), List.append_nil]

/-- **The memory block at zero capacity.** Sheets with wrong outputs or a changed protected word
are rejected.

The statement is `NativeMemoryBlock` at every instance and sheet datum. `memoryBlock` turns it
into `Obligations.MemoryBlock`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem nativeMemoryBlock (empty : NoCrossingCapacity s) :
    ∀ i d, NativeMemoryBlock off aux i d := by
  intro i d _ _ _ _ _
  exact checked_io off aux empty i d

/-- **The integer block at zero capacity.** If M is enabled, sheets in which some cycle fetches
an Advice row are rejected.

The statement is `NativeIntegerBlock` at every instance and sheet datum. `integerBlock` turns it
into `Obligations.IntegerBlock`.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem nativeIntegerBlock (empty : NoCrossingCapacity s) :
    ∀ i d, NativeIntegerBlock off aux i d := by
  intro i d _ _ _ _ _ _
  exact checked_advice off aux empty i d

/-! ### From the simpler blocks to the full blocks -/

/-- **The full slot and cycle block.** At zero capacity, `nativeSlotCycleBlock` gives
`Obligations.SlotCycleBlock`. The tree for the simpler state rejects the full state too. -/
theorem slotCycleBlock (empty : NoCrossingCapacity s) : ∀ i d, SlotCycleBlock off aux i d :=
  fun i d r c b => LocalChecked.mono off aux i d
    (slotCycleHolds_of_noCrossingAccess empty i d.2) (nativeSlotCycleBlock off aux empty i d r c b)

/-- **The full memory block.** At zero capacity, `nativeMemoryBlock` gives
`Obligations.MemoryBlock`. The tree for the simpler state rejects the full state too. -/
theorem memoryBlock (empty : NoCrossingCapacity s) : ∀ i d, MemoryBlock off aux i d :=
  fun i d r c b sl l => LocalChecked.mono off aux i d (memoryHolds_of_native empty i d.2)
    (nativeMemoryBlock off aux empty i d r c b sl l)

/-- **The full integer block.** With no M reservation, `nativeIntegerBlock` gives
`Obligations.IntegerBlock`. The two conclusions are the same clause. -/
theorem integerBlock (empty : NoCrossingCapacity s) : ∀ i d, IntegerBlock off aux i d :=
  fun i d r c b sl l m => LocalChecked.mono off aux i d
    (integerClauseHolds_of_unreserved off i d.2) (nativeIntegerBlock off aux empty i d r c b sl l m)

/-! ### Knowledge soundness at zero capacity -/

/-- **The local identities at zero capacity.** For a shape with no M reservation and no crossing
capacity, `ExtractionRate.LocalIdentities` holds.

The six blocks hold at every instance and sheet datum. `localIdentities_of_blocks` combines
them.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem localIdentities (empty : NoCrossingCapacity s) : ExtractionRate.LocalIdentities off aux :=
  localIdentities_of_blocks off aux (outerBlock off aux empty) (reductionBlock off aux empty)
    (bytecodeBlock off aux empty) (slotCycleBlock off aux empty) (memoryBlock off aux empty)
    (integerBlock off aux empty)

/-- **Knowledge soundness at zero capacity.** Take a shape with no M reservation and no crossing
capacity. Its verifier is round-by-round knowledge sound for halting Sail runs, at `sheetRate`.

Read the Lean as follows. The verifier is `UnreservedVerifier.run` with public route `route`.
The relation asks that the instance has a halting Sail run of the extracted length. The error at
each challenge is `sheetRate s`. The statement has no certificate premise. The premise `empty`
replaces it: `localIdentities` supplies the certificate. The auxiliary data do not change the
price. Any value therefore serves.
`crates/binary-jolt-verifier/src/verifier/entry.rs::verify` -/
theorem knowledge_sound (empty : NoCrossingCapacity s) (route : Route) :
    (Choreo.oracleVerifier (UnreservedVerifier.run off route)).rbrKnowledgeSoundness
      (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True) (sheetRate s) :=
  ExtractionRate.knowledge_sound off route ⟨⟨0, 0⟩, 0, []⟩
    (localIdentities off ⟨⟨0, 0⟩, 0, []⟩ empty)

end BinaryJoltQed.Piop.Composition.Epoch1.NativeObligations
