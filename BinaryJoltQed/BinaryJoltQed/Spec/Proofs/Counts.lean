import BinaryJoltQed.Spec.Proofs.SailRun
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# Counting live cycles and padding at the halt

Padding at the halt preserves the integer counts and leaves enough slots for every
straddling access.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i Run Verifier
open Constraints.Run (activeMOp crossingFamily MOp)
open Piop.Integer.Records (MOpcode)

variable {shape : Shape} {inst : Instance shape} {n : ℕ} {states : Fin (n + 1) → SailState}

/-- Reindex a filtered range by the corresponding finite type. -/
private theorem rangeCount {n : ℕ} (p : ℕ → Prop) (q : Fin n → Prop)
    [DecidablePred p] [DecidablePred q] (same : ∀ j : Fin n, p j.val ↔ q j) :
    ((Finset.range n).filter p).card = (Finset.univ.filter q).card := by
  symm
  apply Finset.card_bij (fun j _ => j.val)
  · exact fun j hj => Finset.mem_filter.mpr
      ⟨Finset.mem_range.mpr j.isLt, (same j).mpr (Finset.mem_filter.mp hj).2⟩
  · exact fun _ _ _ _ h => Fin.ext h
  · intro j hj
    obtain ⟨lt, hit⟩ := Finset.mem_filter.mp hj
    let i : Fin n := ⟨j, Finset.mem_range.mp lt⟩
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _, (same i).mp hit⟩, rfl⟩

/-- Extending a range by positions failing the predicate preserves its filtered length. -/
private theorem paddedCount {n T : ℕ} (p : ℕ → Prop) (q : Fin n → Prop)
    [DecidablePred p] [DecidablePred q] (bound : n ≤ T)
    (same : ∀ j : Fin n, p j.val ↔ q j) (tail : ∀ j, n ≤ j → ¬ p j) :
    ((List.range T).filter fun j => decide (p j)).length = (Finset.univ.filter q).card := by
  rw [← rangeCount p q same, ← List.toFinset_card_of_nodup (List.nodup_range.filter _)]
  congr 1
  ext j
  simp only [List.mem_toFinset, List.mem_filter, List.mem_range, decide_eq_true_eq,
    Finset.mem_filter, Finset.mem_range]
  exact ⟨fun h => ⟨lt_of_not_ge (fun ge => tail j ge h.2), h.2⟩,
    fun h => ⟨h.1.trans_le bound, h.2⟩⟩

/-- The final machine state repeats the selected halt for every padding cycle. -/
theorem paddedHalt (h : AdmissibleRun inst n states) (j : ℕ) (hj : n ≤ j) :
    let w := ramWindow shape.configuration inst.base
    ∃ σ, run inst.source w j (initialState inst.base.pub) = some σ ∧
      inst.source σ.pc = some (haltInstr inst.statement.panic) := by
  obtain ⟨σ, hn, rep⟩ := machinePrefix h (Fin.last n)
  obtain ⟨pc, hp, aligned, halt⟩ := h.halts
  have eq : σ.pc = pc := Option.some.inj (rep.pc.symm.trans hp)
  subst pc
  rw [Fin.val_last] at hn
  let w := ramWindow shape.configuration inst.base
  have he : exec w (haltInstr inst.statement.panic) σ = some σ := by
    cases inst.statement.panic <;> rfl
  have hs := (step_eq_some_iff inst.source w σ σ).mpr
    ⟨aligned, _, halt, he, aligned, Option.isSome_iff_exists.mpr ⟨_, halt⟩⟩
  refine ⟨σ, ?_, halt⟩
  induction j, hj using Nat.le_induction with
  | base => exact hn
  | succ j _ ih =>
    rw [run_add_cycles, ih, Option.bind_eq_bind, Option.bind_some, run, hs,
      Option.bind_eq_bind, Option.bind_some, run]

/-- Distinct M opcodes have distinct header indices. -/
theorem opcodeIndexInjective : Function.Injective MOpcode.index := by
  rintro (a | a) (b | b) <;> cases a <;> cases b <;> decide

/-- Active M operations have exactly the public class numbers, including the x0 exception. -/
private theorem classOf (i : Instr) : Instr.mClass i = (activeMOp i).map MOpcode.index := by
  cases i <;> try rfl
  all_goals
    simp only [Instr.mClass, activeMOp]
    split
    · rfl
    · first | cases ‹MulDivOp› <;> rfl | cases ‹MulDivWOp› <;> rfl

/-- A checked access has the absolute address's byte offset and crosses only with Zicclsm. -/
private theorem locatedOffset {K : ℕ} {w : Window K} {address : Word} {width : ℕ}
    (size : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8)
    (ok : (w.locate address width).isSome) :
    ∃ k, w.locate address width = some (k, address.toNat % 8) ∧
      (8 < address.toNat % 8 + width → w.zicclsm = true) := by
  obtain ⟨⟨k, off⟩, hl⟩ := Option.isSome_iff_exists.mp ok
  obtain ⟨addr, ho, _, align⟩ := (locate_spec _ _ _ _ _ size).mp hl
  have := w.aligned
  refine ⟨k, by rw [show address.toNat % 8 = off by omega]; exact hl, ?_⟩
  intro crosses
  exact align.resolve_right (by rcases size with rfl | rfl | rfl | rfl <;> omega)

/-- Machine and public crossing tests agree on each represented, checked fetch. -/
private theorem crossingOf {s : SailState} {σ : State (2 ^ inst.base.logKRam)}
    (rep : Represents inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base) σ s)
    (hw : WithinWindow inst s) (i : Instr) (hf : inst.source σ.pc = some i) :
    straddleFamilyOf inst.source s =
      (crossingFamily (ramWindow shape.configuration inst.base) σ i).map headerFamily ∧
    ((straddleFamilyOf inst.source s).isSome → shape.configuration.zicclsm = true) := by
  have fetch : fetchedInstruction inst.source s = some i := by
    simp only [fetchedInstruction, sailPc, rep.pc, Option.bind_some, hf]
  simp only [straddleFamilyOf, fetch, Option.bind_eq_bind, Option.bind_some]
  cases i <;> try exact ⟨rfl, by simp [accessOf]⟩
  all_goals
    have ok := hw _ _ fetch rfl
    simp only [registerValue rep] at ok
    obtain ⟨k, loc, enabled⟩ := locatedOffset (by
      first | cases ‹LoadOp› <;> simp [LoadOp.width] | cases ‹StoreOp› <;> simp [StoreOp.width]) ok
    simp only [accessOf, registerValue rep, Option.bind_some, crossingFamily, loc]
    split
    · exact ⟨rfl, fun _ => enabled (by assumption)⟩
    · exact ⟨rfl, by simp⟩

/-- Read a finite run's record predicates from the successful Sail loop. -/
private theorem loopState (h : AdmissibleRun inst n states) (j : Fin n) :
    runState inst j.val = some (states j.castSucc) := by
  have hs := sailPrefix h.initial (fun k => (h.retires k).2.2) j.castSucc
  rw [Fin.val_castSucc] at hs
  simp only [runState, hs]

/-- Each M count agrees before padding, after padding, and in the loop used by the header. -/
theorem integerCensus (h : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT) (op : MOp) :
    let c := integerCount inst.source states (MOpcode.index op)
    Constraints.Run.mCount inst.source (ramWindow shape.configuration inst.base)
      (initialState inst.base.pub) (2 ^ shape.logT) op = c ∧
    runIntegerCount inst n (MOpcode.index op) = c ∧ (shape.configuration.m ≠ true → c = 0) := by
  refine ⟨paddedCount _ _ bound ?_ ?_, rangeCount _ _ ?_, ?_⟩
  · intro j
    obtain ⟨σ, hj, rep⟩ := machinePrefix h j.castSucc
    rw [Fin.val_castSucc] at hj
    simp only [hj, Option.bind_some, fetchedInstruction, sailPc, rep.pc]
    cases inst.source σ.pc with
    | none => simp
    | some i =>
      simp only [Option.bind_some, classOf]
      cases activeMOp i with
      | none => simp
      | some a =>
        exact ⟨fun e => congrArg (fun v => some (MOpcode.index v)) (Option.some.inj e),
          fun e => congrArg some (opcodeIndexInjective (Option.some.inj e))⟩
  · intro j hj
    obtain ⟨σ, hr, halt⟩ := paddedHalt h j hj
    rw [hr, Option.bind_some, halt, Option.bind_some]
    cases inst.statement.panic <;> simp [haltInstr, activeMOp]
  · intro j
    simp only [loopState h j, Option.bind_some]
  · intro disabled
    apply Finset.card_eq_zero.mpr
    apply Finset.filter_eq_empty_iff.mpr
    intro j _
    obtain ⟨pc, i, hp, _, hi, _, _, enabled⟩ := (h.fetches j)
    have noM : i.inM = false := Bool.eq_false_iff.mpr (fun hm => disabled (enabled hm))
    simp only [fetchedInstruction, hp, hi, Option.bind_some]
    cases i <;> simp [Instr.inM, Instr.mClass] at noM ⊢

/-- Each crossing count agrees before and after padding and vanishes without Zicclsm. -/
theorem crossingCensus (h : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT)
    (fam : Constraints.Run.StraddleFamily) :
    let c := straddleCount inst.source states (headerFamily fam)
    Constraints.Run.crossingCount inst.source (ramWindow shape.configuration inst.base)
      (initialState inst.base.pub) (2 ^ shape.logT) fam = c ∧
    runStraddleCount inst n (headerFamily fam) = c ∧ (shape.configuration.zicclsm ≠ true → c = 0) := by
  let w := ramWindow shape.configuration inst.base
  have cross (j : Fin n) : ∃ σ i, run inst.source w j.val (initialState inst.base.pub) = some σ ∧
      inst.source σ.pc = some i ∧ straddleFamilyOf inst.source (states j.castSucc) =
        (crossingFamily w σ i).map headerFamily ∧
      ((straddleFamilyOf inst.source (states j.castSucc)).isSome → shape.configuration.zicclsm = true) := by
    obtain ⟨σ, hj, rep⟩ := machinePrefix h j.castSucc
    obtain ⟨pc, i, hp, _, hi, _⟩ := (h.fetches j)
    have eq : σ.pc = pc := Option.some.inj (rep.pc.symm.trans hp)
    subst pc
    rw [Fin.val_castSucc] at hj
    exact ⟨σ, i, hj, hi, crossingOf rep (h.withinWindow j) i hi⟩
  refine ⟨paddedCount _ _ bound ?_ ?_, rangeCount _ _ ?_, ?_⟩
  · intro j
    obtain ⟨σ, i, hj, hi, hc, _⟩ := cross j
    dsimp only
    rw [hj, Option.bind_some, hi, Option.bind_some, hc]
    cases crossingFamily _ σ i with
    | none => simp
    | some f => cases f <;> cases fam <;> simp [headerFamily]
  · intro j hj
    obtain ⟨σ, hr, halt⟩ := paddedHalt h j hj
    rw [hr, Option.bind_some, halt, Option.bind_some]
    cases inst.statement.panic <;> simp [haltInstr, crossingFamily]
  · intro j
    simp only [loopState h j, Option.bind_some]
  · intro disabled
    apply Finset.card_eq_zero.mpr
    apply Finset.filter_eq_empty_iff.mpr
    intro j _ hit
    obtain ⟨_, _, _, _, _, enabled⟩ := cross j
    exact disabled (enabled (Option.isSome_iff_exists.mpr ⟨_, hit⟩))

/-- Rounding up to a multiple stays below any multiple that already covers the count. -/
private theorem roundMultiple {c d limit : ℕ} (pos : 0 < c) (step : 0 < d)
    (fits : c ≤ limit) (multiple : d ∣ limit) :
    c ≤ (c + d - 1) / d * d ∧ (c + d - 1) / d * d ≤ limit := by
  constructor
  · have := Nat.lt_div_mul_self step (show d ≤ c + d - 1 by omega)
    omega
  · obtain ⟨k, rfl⟩ := multiple
    rw [Nat.mul_comm d k] at fits ⊢
    exact Nat.mul_le_mul_right d ((Nat.div_le_iff_le_mul step).mpr (by omega))

/-- The default ladder preserves any power-of-two upper bound below the wire limit.
`crates/binary-jolt-arith/src/family/capacity.rs::ladder_k` -/
theorem ladderBounds {c k : ℕ} (bound : c ≤ 2 ^ k) (small : k ≤ 31) :
    ∃ r, Full.ladderK 2 c = some r ∧ c ≤ r ∧ r ≤ 2 ^ k := by
  have limit : 2 ^ k < (2 : ℕ) ^ 32 := Nat.pow_lt_pow_right (by decide) (by omega)
  by_cases zero : c = 0
  · subst c; exact ⟨0, rfl, le_rfl, Nat.zero_le _⟩
  have log : c.log2 ≤ k := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    ((Nat.log2_self_le zero).trans bound)
  unfold Full.ladderK
  rw [ite_eq_right (not_le.mpr (bound.trans_lt limit)), ite_eq_right zero]
  dsimp only
  split
  · have low : c ≤ 2 ^ Full.clog2 c := by
      unfold Full.clog2 Full.bitWidth
      split
      · omega
      · have := Nat.lt_log2_self (n := c - 1)
        omega
    have high : Full.clog2 c ≤ k := by
      unfold Full.clog2 Full.bitWidth
      split
      · exact Nat.zero_le _
      · exact Nat.succ_le_of_lt ((Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp
          ((Nat.log2_self_le (by assumption : c - 1 ≠ 0)).trans_lt (by omega : c - 1 < 2 ^ k)))
    have le := Nat.pow_le_pow_right (by decide : 0 < 2) high
    exact ⟨_, ite_eq_left (le.trans_lt limit), low, le⟩
  · obtain ⟨lo, hi⟩ := roundMultiple (Nat.pos_of_ne_zero zero)
      (Nat.two_pow_pos (c.log2 - 2)) bound (pow_dvd_pow 2 (by omega))
    exact ⟨_, ite_eq_left (hi.trans_lt limit), lo, hi⟩

/-- The wire entries are the positive counts in catalogue order with their rounded capacities. -/
theorem honestRecordFacts (inst : Instance shape) (bound : n ≤ 2 ^ shape.logT) :
    ∃ h, honestHeader inst n = some h ∧ h.records.valid = true ∧
      ∀ ty, Full.ladderK 2 (runRecordCount inst n ty) = some (h.records.capacityOf ty) ∧
        runRecordCount inst n ty ≤ h.records.capacityOf ty ∧
        (ty.isInteger = true → h.records.liveCount ty = runRecordCount inst n ty) := by
  let count := runRecordCount inst n
  have bounded (ty) : count ty ≤ n := by
    cases ty <;> simp only [count, runRecordCount, runStraddleCount, runIntegerCount] <;>
      first | exact Nat.zero_le _ | exact (Finset.card_filter_le _ _).trans_eq (Finset.card_range _)
  choose cap rounded lo hi using fun ty =>
    ladderBounds ((bounded ty).trans bound) (baseFields inst).2.2.2.1
  let present := fun ty => decide (cap ty ≠ 0)
  let entry := fun ty : Full.RecordType =>
    (⟨ty, cap ty, if ty.isInteger then some (count ty) else none⟩ : Full.RecordEntry)
  let types := Full.RecordType.all.filter present
  let rs := types.map entry
  have build : honestRecords inst n .ladder = some rs := by
    unfold honestRecords
    simp only [rs, types, CapacityPolicy.capacity, show runRecordCount inst n = count from rfl,
      rounded, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    generalize Full.RecordType.all = xs
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      rw [List.filterMapM_cons]
      by_cases empty : cap x = 0 <;> simp [empty, present, entry] at ih ⊢ <;> simp [ih]
  have order : rs.map Full.RecordEntry.type = types := by
    simp [rs, entry, Function.comp_def]
  have valid : Full.RecordEntries.valid rs = true := by
    rw [Full.RecordEntries.valid, Bool.and_eq_true, List.all_eq_true, increasingIds,
      List.pairwise_map]
    constructor
    · intro e he
      obtain ⟨ty, mem, rfl⟩ := List.mem_map.mp he
      have nz : cap ty ≠ 0 := of_decide_eq_true (List.mem_filter.mp mem).2
      have lt := (hi ty).trans_lt (Nat.pow_lt_pow_right (by decide : 1 < 2)
        (show shape.logT < 32 by have := (baseFields inst).2.2.2.1; omega))
      cases eq : ty.isInteger <;>
        simp [entry, Full.RecordEntry.valid, eq, Nat.pos_of_ne_zero nz, lt, lo ty]
    · have sorted : Full.RecordType.all.Pairwise (fun x y => x.id < y.id) := by decide
      unfold rs
      rw [List.pairwise_map]
      exact sorted.filter _
  refine ⟨_, Option.map_eq_some_iff.mpr ⟨rs, build, rfl⟩, valid, ?_⟩
  intro ty
  have member : ty ∈ Full.RecordType.all := by
    cases ty <;> simp [Full.RecordType.all]
  change Full.ladderK 2 (count ty) = some (Full.RecordEntries.capacityOf rs ty) ∧
    count ty ≤ Full.RecordEntries.capacityOf rs ty ∧
    (ty.isInteger = true → Full.RecordEntries.liveCount rs ty = count ty)
  by_cases nz : cap ty ≠ 0
  · have mem : entry ty ∈ rs :=
      List.mem_map.mpr ⟨ty, List.mem_filter.mpr ⟨member, decide_eq_true nz⟩, rfl⟩
    have hit : Full.RecordEntries.get rs ty = some (entry ty) := lookupEntry (uniqueTypes valid) mem
    simp only [Full.RecordEntries.capacityOf, Full.RecordEntries.liveCount, hit, Option.map_some,
      Option.bind_some, Option.getD_some, rounded]
    exact ⟨rfl, lo ty, fun h => by simp [entry, h]⟩
  · have missing : ty ∉ rs.map Full.RecordEntry.type := by simp [order, types, present, nz]
    have hit : Full.RecordEntries.get rs ty = none := by
      simp only [Full.RecordEntries.get, List.find?_eq_none]
      intro e he eq
      exact missing (List.mem_map.mpr ⟨e, he, eq_of_beq eq⟩)
    have zero := not_ne_iff.mp nz
    have empty := Nat.eq_zero_of_le_zero ((lo ty).trans_eq zero)
    simp [Full.RecordEntries.capacityOf, Full.RecordEntries.liveCount, hit, empty, Full.ladderK]

/-- The honest header records the exact M counts and covers all crossing accesses. -/
theorem honestCountsRead (bound : n ≤ 2 ^ shape.logT)
    {header : Header shape.configuration shape.logT} (honest : honestHeader inst n = some header) :
    (∀ i, header.integerCount i = runIntegerCount inst n i) ∧
      ∀ f, runStraddleCount inst n f ≤ header.familySlots f := by
  obtain ⟨_, eq, _, facts⟩ := honestRecordFacts inst bound
  cases Option.some.inj (honest.symm.trans eq)
  refine ⟨fun i => (facts (.m i)).2.2 rfl, ?_⟩
  intro f
  cases f
  · exact (facts .straddleLoad).2.1
  · exact (facts .straddleStore).2.1

/-- The honest count vector is read exactly, even for an absent M extension. -/
theorem honestIntegerLive (h : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT)
    (header : honestHeader inst n = some inst.header) (op : MOp) :
    integerCount inst.source states (MOpcode.index op) = inst.witnessGeometry.integerLive op := by
  exact (integerCensus h bound op).2.1.symm.trans
    ((honestCountsRead bound header).1 (MOpcode.index op)).symm

/-- The honest capacity covers every crossing of the corresponding family. -/
theorem honestStraddleSlots (h : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT)
    (header : honestHeader inst n = some inst.header) (fam : Constraints.Run.StraddleFamily) :
    straddleCount inst.source states (headerFamily fam) ≤ inst.witnessGeometry.straddleCapacity fam := by
  exact (crossingCensus h bound fam).2.1.symm.trans_le
    ((honestCountsRead bound header).2 (headerFamily fam))

end BinaryJoltQed.Spec
