import BinaryJoltQed.Spec.Defs.Instance.Epoch1
import BinaryJoltQed.Spec.Full.Proofs.Header
import BinaryJoltQed.Spec.Proofs.Selection.Epoch1
import BinaryJoltQed.Spec.Proofs.SharedPlan

/-!
# Projecting an epoch-1 placed header to its public shape

The projection works for every placed header. Changing the PC preserves the placement
checks and all committed cells. It makes no claim about the final-PC check of a statement.

## Main results

* `PlacedHeader.shape_placed`, `PlacedHeader.frame_shape` and `Shape.frame_geometry` give
  the round trip and the common geometry.
* `Shape.Placed.plan_admitted` and `Shape.Placed.plan_none_iff` distinguish a missing
  reservation from a positive reservation with no live records.
* `Shape.ofProof_placed_iff` isolates the checks beyond the typed record block.
  `PlacedHeader.shape_eq_ofProof` identifies an existing frame with that projection.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Verifier
open private firstChoice candidateLayout from BinaryJoltQed.Spec.Proofs.Selection.Epoch1

namespace Shape

variable (s : Shape)

/-- The search sees the same load/store prefix and M capacities at every PC. -/
theorem selectedPlacement_eq (pc pc' : UInt64) :
    selectedPlacement (s.header pc) s.logKBytecode =
      selectedPlacement (s.header pc') s.logKBytecode := rfl

/-- Checking one PC suffices for all the placement facts, including the segment order,
rectangle bounds and disjointness. -/
theorem placed_iff (pc : UInt64) :
    s.Placed ↔ recordsAdmitted s.registration s.logT s.records = true ∧
      PlacementAdmitted s.registration (s.header pc) s.logKBytecode s.placement :=
  ⟨fun h => ⟨h.1, h.2 pc⟩, fun h => ⟨h.1, fun _ => h.2⟩⟩

/-- Every reconstructed frame has the original shape and the supplied PC. -/
theorem shape_frame (h : s.Placed) (pc : UInt64) :
    (s.frame h pc).shape = s ∧ (s.frame h pc).header.finalPc = pc :=
  ⟨rfl, rfl⟩

/-- The shape fixes the dimensions and the selected widths of the machine table. -/
theorem frame_indices (h : s.Placed) (pc : UInt64) :
    (s.frame h pc).registration = s.registration ∧
    (s.frame h pc).logT = s.logT ∧ (s.frame h pc).logKRam = s.logKRam.toNat ∧
    (s.frame h pc).logKBytecode = s.logKBytecode ∧
    (s.frame h pc).placement = s.placement ∧ (s.frame h pc).widths = s.widths ∧
    (s.frame h pc).Sheets = s.Sheets :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Even the address assignment, encoder and decoders in the witness geometry are
independent of the PC. -/
theorem frame_geometry (h : s.Placed) (pc pc' : UInt64) :
    (s.frame h pc).recordCells = (s.frame h pc').recordCells ∧
    (s.frame h pc).witnessGeometry = (s.frame h pc').witnessGeometry :=
  ⟨rfl, rfl⟩

/-- The same ordered block determines every class count, reservation and plan. -/
theorem header_indices (pc : UInt64) :
    (s.header pc).records = s.records ∧
    (s.header pc).integerCapacity = s.integerCapacity ∧
    selectedPlan (s.header pc).integerCapacity = s.bitzPlan :=
  ⟨rfl, rfl, rfl⟩

end Shape

namespace PlacedHeader

variable (f : PlacedHeader)

/-- Projection requires only the existing record and placement evidence. -/
theorem shape_placed : f.shape.Placed :=
  (f.shape.placed_iff f.header.finalPc).mpr ⟨f.records, f.admitted⟩

/-- Restoring the final PC recovers the complete ordered header. -/
theorem shape_header : f.shape.header f.header.finalPc = f.header := rfl

/-- The round trip recovers the very same frame, including the selected placement. -/
theorem frame_shape : f.shape.frame f.shape_placed f.header.finalPc = f := rfl

end PlacedHeader

namespace Shape.Placed

variable {s : Shape}

/-- The selected integer rectangles reserve exactly the declared class capacities. -/
theorem capacities (h : s.Placed) : s.placement.integerCapacity = s.integerCapacity :=
  selectedCapacity (h.2 0).1

/-- The wire reservation sums all thirteen M capacities, including the idle ones. -/
theorem reservation (h : s.Placed) :
    Full.Epoch1.familyCapacity s.records .integerM = ∑ i, s.integerCapacity i := by
  have valid := (Bool.and_eq_true_iff.mp h.1).1
  have classes : Full.Epoch1.familyTypes .integerM =
      (List.finRange 13).map Full.Epoch1.RecordType.m :=
    Full.Epoch1.familyTypes_eq .integerM
  rw [Full.Epoch1.familyCapacity_eq_sum valid, classes, List.map_map]
  change ((List.finRange mClassCount).map s.integerCapacity).sum = _
  rw [← List.sum_toFinset _ (List.nodup_finRange _), List.toFinset_finRange]

/-- The registration's bound suffices for the primary or shared plan search.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem plan_admitted (h : s.Placed) :
    bitzPlanAdmitted s.integerCapacity s.bitzPlan = true := by
  have budget := Full.Epoch1.mCapacity_le_of_admitted (Bool.and_eq_true_iff.mp h.1).2
  rw [h.reservation] at budget
  exact planAccepted _ budget

/-- With no M reservation, each capacity and each live count vanishes. -/
theorem unreserved (h : s.Placed) (zero : Full.Epoch1.familyCapacity s.records .integerM = 0)
    (i : Fin mClassCount) : s.integerCapacity i = 0 ∧ s.records.liveCount (.m i) = 0 := by
  rw [h.reservation] at zero
  have cap := (Finset.sum_eq_zero_iff.mp zero) i (Finset.mem_univ _)
  have live := Full.Epoch1.RecordEntries.liveCount_le_capacityOf
    (Bool.and_eq_true_iff.mp h.1).1 (.m i)
  exact ⟨cap, Nat.eq_zero_of_le_zero (live.trans_eq cap)⟩

/-- A positive reservation always selects a plan, even at zero live. -/
theorem plan_none_iff (h : s.Placed) :
    s.bitzPlan = none ↔ Full.Epoch1.familyCapacity s.records .integerM = 0 := by
  constructor
  · intro missing
    have valid := h.plan_admitted
    rw [missing] at valid
    change (presentClasses s.integerCapacity).isEmpty = true at valid
    rw [h.reservation]
    apply Finset.sum_eq_zero
    intro i _
    by_contra nonzero
    have member : i ∈ presentClasses s.integerCapacity :=
      List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true nonzero⟩
    rw [List.isEmpty_iff.mp valid] at member
    exact List.not_mem_nil member
  · intro zero
    have empty : s.integerCapacity = fun _ => 0 := funext fun i => (h.unreserved zero i).1
    exact (congrArg selectedPlan empty).trans (show selectedPlan (fun _ => 0) = none from rfl)

/-- The retained candidate has no pointer. Every positive reservation takes the
integer-placement branch, independently of the live population.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_native_entries` -/
theorem integer_none_iff (h : s.Placed) :
    s.placement.integer = none ↔ Full.Epoch1.familyCapacity s.records .integerM = 0 := by
  rw [h.reservation]
  have chosen := (h.2 0).1
  constructor
  · intro absent
    have layout := selectedIntegerLayout chosen
    rw [absent] at layout
    exact layout
  · intro zero
    change (∑ i, (s.header 0).integerCapacity i) = 0 at zero
    simp only [selectedPlacement, selectPlacement, Option.bind_eq_bind, Option.bind_eq_some_iff,
      pure] at chosen
    obtain ⟨retained, head, choice⟩ := chosen
    split at choice
    · obtain ⟨_, _, placed⟩ := List.mem_filterMap.mp (firstChoice head)
      rw [← Option.some.inj choice, candidateLayout placed]
    · contradiction

end Shape.Placed

section Decoded

variable {dimensions : Dims} {scheme : CommitmentScheme}
  (registration : Full.Epoch1.Registration)
  (proof : DecodedExecution registration.configuration dimensions scheme)
  (placement : Placement)

/-- The typed projection restores the decoded header and its record-derived stage indices.
The explicit sheet index must agree with the placement. The selected address widths
need not be the base widths in `dimensions`. -/
theorem Shape.ofProof_indices (sheets : placement.logSheets = dimensions.logCommittedSheets) :
    let s := Shape.ofProof registration proof placement
    s.header proof.finalPc = Header.ofProof proof ∧
    s.registration = registration ∧ s.logT = dimensions.logT ∧
    s.logKRam.toNat = dimensions.logKRam ∧ s.logKBytecode = dimensions.logKBytecode ∧
    s.placement.logSheets = dimensions.logCommittedSheets ∧
    s.logT + s.placement.logSheets = dimensions.logCommittedRows ∧
    s.widths = placement.widths dimensions.logKBytecode dimensions.logKRam ∧
    s.records = proof.records ∧
    proof.classCounts.integer = integerWords s.configuration s.records ∧
    proof.classCounts.bigint = bigintWords s.configuration s.records ∧
    proof.familyExponents = recordExponents s.configuration s.records ∧
    proof.integerPointer = decide (0 < Full.Epoch1.familyCapacity s.records .integerM) := by
  have ram : dimensions.logKRam.toUInt8.toNat = dimensions.logKRam := by
    have upper : dimensions.logKRam ≤ 32 := dimensions.hRam.2
    rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]
  exact ⟨rfl, rfl, rfl, ram, rfl, sheets, congrArg (dimensions.logT + ·) sheets,
    congrArg (placement.widths dimensions.logKBytecode) ram, rfl,
    proof.integer, proof.bigint, proof.flags, proof.pointer⟩

/-- Wire validity supplies record order and local count checks. Registration and the
selected geometry must still be checked independently of decoding. -/
theorem Shape.ofProof_placed_iff :
    (Shape.ofProof registration proof placement).Placed ↔
      registration.capacitiesAdmitted dimensions.logT proof.records = true ∧
      PlacementAdmitted registration (Header.ofProof proof) dimensions.logKBytecode placement := by
  rw [Shape.placed_iff _ proof.finalPc]
  have wire := proof.checked
  simp only [Full.Epoch1.Header.wellFormed, Bool.and_eq_true] at wire
  exact ⟨fun h => ⟨(Bool.and_eq_true_iff.mp h.1).2, h.2⟩,
    fun h => ⟨Bool.and_eq_true_iff.mpr ⟨wire.1.1, h.1⟩, h.2⟩⟩

private theorem present_of_reservation {α : Type} {layout : Option α} {capacity : ℕ}
    (absent : layout = none ↔ capacity = 0) :
    decide (0 < capacity) = layout.isSome := by
  cases layout with
  | none => simp [absent.mp rfl]
  | some value =>
    have positive : 0 < capacity := Nat.pos_of_ne_zero fun zero => by
      have impossible := absent.mpr zero
      contradiction
    exact decide_eq_true positive

/-- The decoded pointer, the selected placement and the selected plan all take the
same branch, including when every M live count is zero. -/
theorem Shape.ofProof_pointer (h : (Shape.ofProof registration proof placement).Placed) :
    proof.integerPointer = placement.integer.isSome ∧
    proof.integerPointer = (Shape.ofProof registration proof placement).bitzPlan.isSome := by
  rw [proof.pointer]
  exact ⟨present_of_reservation h.integer_none_iff, present_of_reservation h.plan_none_iff⟩

/-- The registration, trace, cast header and bytecode agreements of a checked frame
identify its shape directly. No additional frame or execution witness is needed. -/
theorem PlacedHeader.shape_eq_ofProof (f : PlacedHeader)
    (reg : f.registration = registration)
    (cfg : f.registration.configuration = registration.configuration)
    (time : f.logT = dimensions.logT)
    (header : cast (congrArg₂ Header cfg time) f.header = Header.ofProof proof)
    (code : f.logKBytecode = dimensions.logKBytecode) :
    f.shape = Shape.ofProof registration proof f.placement ∧ f.header.finalPc = proof.finalPc := by
  rcases f with ⟨r, t, b, hd, p, records, placed⟩
  change r = registration at reg
  change t = dimensions.logT at time
  change b = dimensions.logKBytecode at code
  subst r t b
  change hd = Header.ofProof proof at header
  subst hd
  exact ⟨rfl, rfl⟩

end Decoded

end BinaryJoltQed.Spec.Epoch1
