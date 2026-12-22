import BinaryJoltQed.Spec.Defs.Instance.Declaration
import BinaryJoltQed.Spec.Proofs.Instance.Admission
import BinaryJoltQed.Spec.Proofs.Counts.Epoch1

/-!
# Reading back an indexed honest declaration

Successful prefixes identify the pre-states used by the census and the final state
used by the PC field. The wire checks and per-class lookups hold for any successful
declaration, before comparison with the admitted block.

## Main results

* `computed_header` reads the PC from the last successful prefix.
* `readback` identifies every live count and policy capacity in a matching header.
* `ladder_total` and `trace` use the admitted trace dimension.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1.IndexedHonest

open Rv64i
open Full.Epoch1 (RecordType RecordEntry RecordEntries)
open private rangeCount from BinaryJoltQed.Spec.Proofs.Counts
open private filterMapM_success from BinaryJoltQed.Spec.Proofs.Counts.Epoch1

variable {s : Shape}

/-- The prefix at any index, including the last one, determines the state read there. -/
theorem stateAt_eq (i : Instance s) {n : ℕ} (st : Fin (n + 1) → SailState)
    («prefix» : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    (j : Fin (n + 1)) : stateAt i j.val = some (st j) := by
  simp only [stateAt, «prefix» j]

/-- Only the indices strictly before the endpoint contribute to the census. -/
theorem count_eq (i : Instance s) {n : ℕ} (st : Fin (n + 1) → SailState)
    («prefix» : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    (t : RecordType) : count i n t = classCount i.source st t := by
  have before (j : Fin n) : stateAt i j.val = some (st j.castSucc) :=
    stateAt_eq i st «prefix» j.castSucc
  cases t <;> try rfl
  all_goals
    apply rangeCount
    intro j
    simp only [before j, Option.bind_some]

/-- The computed PC comes from the final prefix even before header comparison. -/
theorem computed_header (i : Instance s) {n : ℕ} (st : Fin (n + 1) → SailState)
    («prefix» : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    (p : CapacityPolicy) :
    header i n p = (records i n p).map fun es =>
      ⟨s.logKRam, UInt64.ofBitVec ((sailPc (st (Fin.last n))).getD 0), es⟩ := by
  have last : stateAt i n = some (st (Fin.last n)) := stateAt_eq i st «prefix» (Fin.last n)
  simp only [header, last, Option.bind_some]

/-- The loop succeeds exactly when the policy accepts every class independently. -/
theorem records_success (i : Instance s) (n : ℕ) (p : CapacityPolicy) :
    (records i n p).isSome ↔ ∀ t, (p.capacity t (count i n t)).isSome := by
  rw [records, filterMapM_success]
  simp [RecordType.mem_all, Option.isSome_bind, Option.any_true]

/-- Every successful block is valid and has exactly the declared entries. Zero capacity
omits a type. Positive capacity retains its count word whenever the type has one. -/
theorem records_lookup {i : Instance s} {n : ℕ} {p : CapacityPolicy} {es : RecordEntries}
    (built : records i n p = some es) :
    es.valid = true ∧ ∀ t, ∃ cap, p.capacity t (count i n t) = some cap ∧
      es.get t = if cap = 0 then none else
        some ⟨t, cap, if t.hasCount then some (count i n t) else none⟩ := by
  have success := (records_success i n p).mp (Option.isSome_of_eq_some built)
  choose cap rounded using fun t => Option.isSome_iff_exists.mp (success t)
  let present := fun t => decide (cap t ≠ 0)
  let entry := fun t : RecordType =>
    (⟨t, cap t, if t.hasCount then some (count i n t) else none⟩ : RecordEntry)
  let types := RecordType.all.filter present
  have build : records i n p = some (types.map entry) := by
    unfold records
    simp only [types, rounded, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    generalize RecordType.all = xs
    induction xs with
    | nil => rfl
    | cons t xs ih =>
      rw [List.filterMapM_cons]
      by_cases zero : cap t = 0 <;> simp [zero, present, entry] at ih ⊢ <;> simp [ih]
  obtain rfl := Option.some.inj (built.symm.trans build)
  have valid : RecordEntries.valid (types.map entry) = true := by
    rw [Full.Epoch1.RecordEntries.valid, Bool.and_eq_true, List.all_eq_true, increasingIds,
      List.pairwise_map, List.pairwise_map]
    constructor
    · intro e he
      obtain ⟨t, mem, rfl⟩ := List.mem_map.mp he
      have nz : cap t ≠ 0 := of_decide_eq_true (List.mem_filter.mp mem).2
      obtain ⟨lo, hi⟩ := CapacityPolicy.capacity_spec (rounded t)
      cases eq : t.hasCount <;>
        simp [entry, RecordEntry.valid, eq, Nat.pos_of_ne_zero nz, lo] <;> exact hi
    · exact RecordType.all_sorted.filter present
  refine ⟨valid, fun t => ⟨cap t, rounded t, ?_⟩⟩
  by_cases zero : cap t = 0
  · rw [ite_eq_left zero, RecordEntries.get, List.find?_eq_none]
    intro e he
    obtain ⟨u, mem, rfl⟩ := List.mem_map.mp he
    have nz : cap u ≠ 0 := of_decide_eq_true (List.mem_filter.mp mem).2
    have ne : u ≠ t := fun eq => nz ((congrArg cap eq).trans zero)
    simp [entry, ne]
  · rw [ite_eq_right zero]
    have mem : entry t ∈ types.map entry :=
      List.mem_map.mpr ⟨t, List.mem_filter.mpr ⟨t.mem_all, decide_eq_true zero⟩, rfl⟩
    exact RecordEntries.get_of_mem valid mem

/-- An omitted class has no steps. The only types without a count word are Keccak
partitions, whose modeled census is zero. -/
theorem records_spec {i : Instance s} {n : ℕ} {p : CapacityPolicy} {es : RecordEntries}
    (built : records i n p = some es) :
    es.valid = true ∧ ∀ t, es.liveCount t = count i n t ∧
      p.capacity t (count i n t) = some (es.capacityOf t) := by
  obtain ⟨valid, lookup⟩ := records_lookup built
  refine ⟨valid, fun t => ?_⟩
  obtain ⟨cap, rounded, hit⟩ := lookup t
  rw [RecordEntries.liveCount, RecordEntries.capacityOf, hit]
  by_cases zero : cap = 0
  · rw [ite_eq_left zero]
    have empty := Nat.eq_zero_of_le_zero ((CapacityPolicy.capacity_spec rounded).1.trans_eq zero)
    exact ⟨empty.symm, rounded.trans (congrArg some zero)⟩
  · rw [ite_eq_right zero]
    refine ⟨?_, rounded⟩
    cases t <;> rfl

/-- Matching the admitted header fixes the entire ordered block. -/
theorem records_of_match {i : Instance s} {n : ℕ} {p : CapacityPolicy}
    (matchH : header i n p = some i.header) : records i n p = some s.records := by
  obtain ⟨es, built, same⟩ := Option.map_eq_some_iff.mp matchH
  have eq : es = s.records := congrArg Header.records same
  exact built.trans (congrArg some eq)

/-- The admitted entries read back the exact step census and its policy capacities,
on the very states returned by the successful prefixes. -/
theorem readback (i : Instance s) {n : ℕ} (st : Fin (n + 1) → SailState)
    («prefix» : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    {p : CapacityPolicy} (matchH : header i n p = some i.header) :
    records i n p = some s.records ∧ s.records.valid = true ∧
    ∀ t, count i n t = classCount i.source st t ∧
      s.records.liveCount t = classCount i.source st t ∧
      p.capacity t (classCount i.source st t) = some (s.records.capacityOf t) := by
  have built := records_of_match matchH
  obtain ⟨valid, spec⟩ := records_spec built
  refine ⟨built, valid, fun t => ⟨count_eq i st «prefix» t, ?_⟩⟩
  rw [← count_eq i st «prefix» t]
  exact spec t

/-- A match with the admitted block supplies both the class bounds and the shared
slot bound for this prefix. The slot budget comes from the selected plan. -/
theorem fits_of_match (i : Instance s) {n : ℕ} (st : Fin (n + 1) → SailState)
    (prefixes : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    {p : CapacityPolicy} (matchH : header i n p = some i.header) :
    FitsCapacity i.header s.bitzPlan i.source st := by
  obtain ⟨_, _, exactCounts⟩ := readback i st prefixes matchH
  refine ⟨fun t => (exactCounts t).2.1.symm.le, ?_⟩
  intro plan chosen
  obtain ⟨_, _, _, _, _, _, slots⟩ := i.frameChecks
  apply le_trans _ (slots plan chosen)
  exact Finset.sum_le_sum fun j _ =>
    (CapacityPolicy.capacity_spec (exactCounts (.m j)).2.2).1

/-- A halting execution supplies the PC itself. For this execution the only remaining
comparison is the entire record block, including idle entries. -/
theorem header_eq_iff (i : Instance s) {n : ℕ} (st : Fin (n + 1) → SailState)
    (sail : Machine.Run.AdmissibleSailRun i.source (ramImage i.base)
      (ramWindow s.configuration i.base) i.base.pub i.statement.panic
      (Protocol.ProtectedWord i.base.protectedWords) n st)
    («prefix» : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    (p : CapacityPolicy) :
    header i n p = some i.header ↔ records i n p = some s.records := by
  refine ⟨records_of_match, fun built => ?_⟩
  have last : sailPc (st (Fin.last n)) = some i.base.finalPc.toBitVec := sail.halts.1
  rw [i.baseChecks.2.1] at last
  rw [computed_header i st «prefix» p, last]
  exact Option.map_eq_some_iff.mpr ⟨s.records, built, rfl⟩

/-- Missing pins are zero. The profile rejects every short pin and every capacity
outside the wire range, even on an idle class. -/
theorem profile_success (i : Instance s) (n : ℕ) (pin : RecordType → ℕ) :
    (header i n (.profile pin)).isSome ↔
      ∀ t, count i n t ≤ pin t ∧ pin t < 2 ^ 32 := by
  rw [header, Option.isSome_map, records_success]
  apply forall_congr'
  intro t
  simp only [CapacityPolicy.capacity]
  split_ifs <;> simp <;> omega

/-- An idle pinned class retains its full reservation and its zero count word
when the type carries a count. The zero pin instead leaves the type absent. -/
theorem profile_lookup {i : Instance s} {n : ℕ} {pin : RecordType → ℕ} {es : RecordEntries}
    (built : records i n (.profile pin) = some es) (t : RecordType) :
    es.get t = if pin t = 0 then none else
      some ⟨t, pin t, if t.hasCount then some (count i n t) else none⟩ := by
  obtain ⟨cap, rounded, hit⟩ := (records_lookup built).2 t
  have eq : cap = pin t := by
    simp only [CapacityPolicy.capacity] at rounded
    split_ifs at rounded <;> cases rounded <;> omega
  rw [eq] at hit
  exact hit

/-- A positive reservation for a disabled family cannot match an admitted header.
This restriction comes from the registration, independently of the policy loop. -/
theorem disabled_pin {i : Instance s} {n : ℕ} {pin : RecordType → ℕ}
    (matchH : header i n (.profile pin) = some i.header) (t : RecordType)
    (disabled : t.family.enabled s.configuration = false) : pin t = 0 := by
  have absent : s.records.get t = none := by
    rw [RecordEntries.get, List.find?_eq_none]
    intro e he hit
    have enabled := Full.Epoch1.enabled_of_admitted i.domain.capacities
    have ok : e.type.family.enabled s.configuration = true := List.all_eq_true.mp enabled e he
    have same : e.type = t := eq_of_beq hit
    rw [same] at ok
    exact Bool.noConfusion (disabled.symm.trans ok)
  have hit := profile_lookup (records_of_match matchH) t
  by_contra nz
  rw [absent, ite_eq_right nz] at hit
  contradiction

/-- Each class counts at most one record per step, including for the empty prefix. -/
theorem count_le (i : Instance s) (n : ℕ) (t : RecordType) : count i n t ≤ n := by
  cases t <;> simp only [count] <;>
    first | exact Nat.zero_le _ | exact (Finset.card_filter_le _ _).trans_eq (Finset.card_range _)

/-- Every prefix through the trace endpoint admits per-class ladder rounding.
The aggregate charge, domains and placement still require their own checks. -/
theorem ladder_total (i : Instance s) {n : ℕ} (hn : n ≤ 2 ^ s.logT) :
    (header i n .ladder).isSome := by
  rw [header, Option.isSome_map, records_success]
  intro t
  obtain ⟨_, rounded, _⟩ := CapacityPolicy.ladder_capacity t
    ((count_le i n t).trans hn) i.dimensions.hTrace.2
  exact Option.isSome_of_eq_some rounded

/-- The exponent comes from the cycle dimension of one sheet, independently of
the run length and the number of additional sheets.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent` -/
theorem trace (i : Instance s) (sheets : s.Sheets) :
    Spec.honestTraceExponent (Spec.cycleCount sheets) = some s.logT := by
  have bounds : 1 ≤ s.logT ∧ s.logT ≤ Verifier.Decode.logTMax := i.dimensions.hTrace
  simp [Spec.cycleCount, Spec.honestTraceExponent, Nat.log_pow (by decide : 1 < 2),
    bounds.1, bounds.2]

end BinaryJoltQed.Spec.Epoch1.IndexedHonest
