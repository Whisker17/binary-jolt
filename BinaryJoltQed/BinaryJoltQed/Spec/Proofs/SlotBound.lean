import BinaryJoltQed.Spec.Proofs.Rectangles
import Batteries.Tactic.OpenPrivate

/-!
# Counting the slots of a selected BitZ plan

The selected plan covers all reserved records whether it gives each rank span its own slots or
rounds up the summed capacities. Admitted record entries keep the capacities within the trace
and each live count within its capacity.
-/

namespace BinaryJoltQed.Spec

open Verifier
open Piop.Integer.Records (MOpcode MLayout Block liveBlocks slotSpansWith dyadicRanges
  dyadicExponents)
open private Candidate Candidate.plan priceSchedule bestSchedule from BinaryJoltQed.Spec.Defs.Plan

/-- Strict increase of adjacent IDs is equivalent to increasing order on all pairs. -/
theorem increasingIds (xs : List ℕ) :
    Full.strictlyIncreasing xs = true ↔ xs.Pairwise (· < ·) := by
  induction xs with
  | nil => simp [Full.strictlyIncreasing]
  | cons x xs ih =>
    cases xs with
    | nil => simp [Full.strictlyIncreasing]
    | cons y ys =>
      rw [Full.strictlyIncreasing, Bool.and_eq_true, decide_eq_true_eq, ih]
      conv => rhs; rw [List.pairwise_cons]
      constructor
      · rintro ⟨lt, tail⟩
        exact ⟨by
          intro z hz
          rcases List.mem_cons.mp hz with rfl | hz
          · exact lt
          · exact lt.trans ((List.pairwise_cons.mp tail).1 z hz), tail⟩
      · exact fun h => ⟨h.1 y List.mem_cons_self, h.2⟩

/-- Valid entries list each type at most once. -/
theorem uniqueTypes {rs : Full.RecordEntries} (valid : rs.valid = true) :
    (rs.map Full.RecordEntry.type).Nodup := by
  have h := (increasingIds _).mp (Bool.and_eq_true_iff.mp valid).2
  rw [List.pairwise_map] at h
  rw [List.Nodup, List.pairwise_map]
  exact h.imp fun {a b} lt eq => (Nat.ne_of_lt lt) (congrArg Full.RecordType.id eq)

/-- Lookup recovers the unique entry with the given type. -/
theorem lookupEntry {rs : Full.RecordEntries} (unique : (rs.map Full.RecordEntry.type).Nodup)
    {e : Full.RecordEntry} (mem : e ∈ rs) : rs.get e.type = some e := by
  induction rs with
  | nil => contradiction
  | cons a rs ih =>
    rw [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp mem with rfl | tail
    · simp [Full.RecordEntries.get]
    · have ne : a.type ≠ e.type := fun eq => unique.1 (List.mem_map.mpr ⟨_, tail, eq.symm⟩)
      simpa [Full.RecordEntries.get, ne] using ih unique.2 tail

/-- Summing capacities over the wire types counts every entry once. -/
theorem chargeTypes {rs : Full.RecordEntries} (valid : rs.valid = true) :
    (∑ ty ∈ (rs.map Full.RecordEntry.type).toFinset, rs.capacityOf ty) =
      Full.capacityCharge rs := by
  rw [List.sum_toFinset _ (uniqueTypes valid), List.map_map]
  unfold Full.capacityCharge
  congr 1
  exact List.map_congr_left fun e he => by
    simp [Full.RecordEntries.capacityOf, lookupEntry (uniqueTypes valid) he]

/-- An absent type contributes zero capacity. -/
theorem capacityAbsent {rs : Full.RecordEntries} {ty : Full.RecordType}
    (missing : ty ∉ rs.map Full.RecordEntry.type) : rs.capacityOf ty = 0 := by
  unfold Full.RecordEntries.capacityOf
  cases eq : rs.get ty with
  | none => rfl
  | some e =>
    have hit : (e.type == ty) = true :=
      List.find?_some (p := fun a : Full.RecordEntry => a.type == ty) eq
    exact absurd (List.mem_map.mpr ⟨e, List.mem_of_find?_eq_some eq, eq_of_beq hit⟩) missing

/-- Valid entries bound each stored count by its capacity and the wire width. -/
theorem entryBounds {rs : Full.RecordEntries} (valid : rs.valid = true) (ty : Full.RecordType) :
    rs.liveCount ty ≤ rs.capacityOf ty ∧ rs.capacityOf ty < 2 ^ 32 := by
  unfold Full.RecordEntries.liveCount Full.RecordEntries.capacityOf
  cases eq : rs.get ty with
  | none => exact ⟨le_rfl, by decide⟩
  | some e =>
    have ok := List.all_eq_true.mp (Bool.and_eq_true_iff.mp valid).1 e
      (List.mem_of_find?_eq_some eq)
    simp only [Full.RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at ok
    exact ⟨ok.2, ok.1.2⟩

/-- Summing the vector by index gives the same total as reading its wire order. -/
theorem vectorTotal (v : Vector UInt32 mClassCount) :
    (v.toList.map UInt32.toNat).sum = ∑ i, (v.get i).toNat := by
  have order : v.toList = (List.finRange mClassCount).map v.get := by
    apply List.ext_getElem <;> simp [Vector.get_eq_getElem]
  rw [order, List.map_map, ← List.sum_toFinset _ (List.nodup_finRange _)]
  simp

/-- The M capacities of admitted record entries fit the trace: together with every other
capacity they charge at most the $2^t$ cycles.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` -/
theorem headerTotal {registration : Registration} {t : ℕ} (header : Header registration.configuration t)
    (admitted : recordsAdmitted registration t header.records = true) :
    ∑ i, header.integerCapacity i ≤ 2 ^ t := by
  simp only [recordsAdmitted, Bool.and_eq_true, decide_eq_true_eq] at admitted
  have hit : (∑ i, header.integerCapacity i) =
      ∑ ty ∈ Finset.univ.image Full.RecordType.m, header.records.capacityOf ty := by
    rw [Finset.sum_image (fun _ _ _ _ eq => Full.RecordType.m.inj eq)]
    rfl
  rw [hit]
  apply le_trans _ admitted.2.1
  rw [← chargeTypes admitted.1.1.1]
  exact Finset.sum_le_sum_of_ne_zero (fun ty _ hn => by
    rw [List.mem_toFinset]
    exact of_not_not fun h => hn (capacityAbsent h))

/-- Each live M count of valid record entries is at most its capacity.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntry::new` -/
theorem headerLive {cfg t} (header : Header cfg t) (valid : header.records.valid = true)
    (i : Fin mClassCount) : header.integerCount i ≤ header.integerCapacity i := by
  exact (entryBounds valid (.m i)).1

/-- Filtering out absent opcodes preserves the total number of records. -/
theorem liveTotal (counts : Fin mClassCount → ℕ) :
    ((liveBlocks fun op => counts op.index).map Block.records).sum = ∑ i, counts i := by
  let index : MOpcode → Fin mClassCount := MOpcode.index
  have indices : MOpcode.all.map index = List.finRange mClassCount := by decide
  have total : ((List.finRange mClassCount).map counts).sum = ∑ i, counts i := by
    rw [← List.sum_toFinset _ (List.nodup_finRange _)]
    simp
  rw [← total, ← indices, List.map_map, liveBlocks, List.map_map]
  change ((MOpcode.all.filter fun op => decide (counts (index op) ≠ 0)).map
    (fun op => counts (index op))).sum = (MOpcode.all.map (fun op => counts (index op))).sum
  generalize MOpcode.all = ops
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    by_cases h : counts (index op) = 0 <;> simp [h] at ih ⊢ <;> exact ih

/-- An admitted header with M enabled stores each live M count exactly in its 32-bit word.
`crates/binary-jolt-verifier/src/statement/records.rs::CheckedInputs::records` -/
theorem classCountsInteger {registration : Registration} {logT : ℕ}
    (admitted : Admitted registration logT) (enabled : registration.configuration.m = true)
    (i : Fin mClassCount) :
    (admitted.classCounts.integer.toOption.map fun counts => (counts.get i).toNat).getD 0 =
      admitted.header.integerCount i := by
  have valid := admitted.recordsValid
  simp only [recordsAdmitted, Bool.and_eq_true] at valid
  obtain ⟨le, lt⟩ := entryBounds valid.1.1.1 (.m i)
  have read {b : Bool} (h : b = true) {α : Type} (x : α) :
      (When.some h x).toOption = some x := by subst b; rfl
  simp [Admitted.classCounts, Header.integerWords, enabled, read,
    Vector.get_eq_getElem, UInt32.toNat_ofNat', Header.integerCount]
  exact le.trans_lt lt

/-- The lengths of the rank ranges sum to the requested capacity.
`crates/binary-jolt-arith/src/family/capacity.rs::ranges` -/
theorem rangeTotal (n : ℕ) : ((dyadicRanges n).map fun p => 2 ^ p.2).sum = n := by
  have exps : dyadicExponents n = dyadicSpans n := by
    by_cases zero : n = 0
    · subst n; decide
    have length : n.size = n.log2 + 1 := by
      apply Nat.le_antisymm (Nat.size_le.mpr Nat.lt_log2_self)
      exact Nat.lt_of_not_ge fun h =>
        (Nat.not_lt_of_ge (Nat.log2_self_le zero)) (Nat.size_le.mp h)
    rw [dyadicExponents, dyadicSpans, length]
  simp only [dyadicRanges, exps, List.map_map, Function.comp_def, Packing.dyadicSum]

/-- Sorting and assigning slot offsets preserve the number of reserved ranks. -/
theorem primaryTotal (counts : Fin mClassCount → ℕ) (mask : ℕ) :
    (slotSpansWith (fun op => counts op.index) mask).equations = ∑ i, counts i := by
  let ranks := fun op : MOpcode =>
    (dyadicRanges (counts op.index)).map fun p => (op, p.1, p.2)
  let weight := fun r : MOpcode × ℕ × ℕ => 2 ^ r.2.2
  have total (ops : List MOpcode) :
      ((ops.flatMap ranks).map weight).sum = (ops.map fun op => counts op.index).sum := by
    induction ops with
    | nil => rfl
    | cons op ops ih =>
      rw [List.flatMap_cons, List.map_append, List.sum_append, ih, List.map_cons, List.sum_cons]
      congr 1
      unfold ranks
      rw [List.map_map]
      exact rangeTotal _
  have sorted (cmp : MOpcode × ℕ × ℕ → MOpcode × ℕ × ℕ → Bool) :
      (((MOpcode.all.flatMap ranks).mergeSort cmp).zipIdx.map
        (weight ∘ Prod.fst)).sum = ∑ i, counts i := by
    rw [← List.map_map (f := Prod.fst) (g := weight), List.zipIdx_map_fst,
      ((List.mergeSort_perm _ _).map weight).sum_eq, total]
    let index : MOpcode → Fin mClassCount := MOpcode.index
    have indices : MOpcode.all.map index = List.finRange mClassCount := by decide
    change (MOpcode.all.map (counts ∘ index)).sum = _
    rw [← List.map_map (f := index) (g := counts), indices,
      ← List.sum_toFinset _ (List.nodup_finRange _)]
    simp
  simp only [slotSpansWith, List.map_map, Function.comp_def]
  apply sorted

/-- Pricing and sorting keep the slot exponent supplied by the layout. -/
private theorem bestSlots {kind : BitzLayout} {layout : MLayout} {plan : BitzPlan}
    (best : bestSchedule kind layout = some plan) : plan.logSlots = layout.logSlots := by
  obtain ⟨candidate, head, rfl⟩ := Option.map_eq_some_iff.mp best
  obtain ⟨schedule, _, price⟩ :=
    List.mem_filterMap.mp (List.mem_mergeSort.mp (List.mem_of_head? head))
  unfold priceSchedule at price
  obtain ⟨_, _, inTable⟩ := Option.bind_eq_some_iff.mp price
  split at inTable <;> try contradiction
  simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def, Option.some.injEq]
    at inTable
  obtain ⟨_, _, _, _, _, _, rfl⟩ := inTable
  rfl

/-- Both routes cover the capacities: P1 reserves every rank span, and the shared route rounds
up the summed capacities.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem selectedSlots {counts : Fin mClassCount → ℕ} {plan : BitzPlan}
    (selected : selectedPlan counts = some plan) : ∑ i, counts i ≤ 2 ^ plan.logSlots := by
  unfold selectedPlan at selected
  obtain ⟨_, _, bounded⟩ := Option.bind_eq_some_iff.mp selected
  obtain ⟨_, _, choice⟩ := Option.bind_eq_some_iff.mp bounded
  dsimp only at choice
  split at choice
  · rename_i primary hPrimary
    cases Option.some.inj choice
    rw [bestSlots hPrimary]
    change _ ≤ 2 ^ Nat.clog 2 (slotSpansWith (fun op => counts op.index) _).equations
    rw [primaryTotal]
    exact Nat.le_pow_clog (by decide) _
  · obtain ⟨_, _, shared⟩ := Option.bind_eq_some_iff.mp choice
    rw [bestSlots shared, ← liveTotal counts]
    exact Nat.le_pow_clog (by decide) _

end BinaryJoltQed.Spec
