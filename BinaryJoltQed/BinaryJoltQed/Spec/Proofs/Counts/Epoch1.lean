import BinaryJoltQed.Spec.Proofs.Counts
import BinaryJoltQed.Spec.Proofs.Counts.Classes
import BinaryJoltQed.Spec.Defs.HonestHeader.Epoch1
import BinaryJoltQed.Spec.Full.Proofs.Header

/-!
# The epoch-1 class census of an admissible run

The census of each crossing class agrees before padding, after padding at the halt and in the
loop that the honest header reads, and it vanishes without Zicclsm. The crossing count of each
family is the sum of its class counts. The capacity policy acts on each class alone, and the
honest entries are valid and carry the exact census of every class.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec.Epoch1

open Rv64i Run Verifier
open Piop.Reduce.Ports (StraddlePair)
open Full.Epoch1 (RecordType RecordEntry RecordEntries familyTypes)
open private rangeCount paddedCount loopState locatedOffset crossingOf from
  BinaryJoltQed.Spec.Proofs.Counts

variable {shape : Shape} {inst : Instance shape} {n : ℕ} {states : Fin (n + 1) → SailState}

/-! ### Classes of the catalogue -/

/-- A pair has a record type exactly when that type's catalogue entry is the pair. Only crossing
types have a catalogue entry, and no two of them share one. -/
theorem straddleType_eq_some_iff (pair : StraddlePair) (type : Full.Epoch1.RecordType) :
    straddleType pair = some type ↔ type.straddlePair? = some pair := by
  unfold straddleType
  constructor
  · intro h
    simpa using List.find?_some h
  intro hp
  have mem : type ∈ familyTypes .straddleLoad ++ familyTypes .straddleStore := by
    simp only [List.mem_append, Full.Epoch1.familyTypes, List.mem_filter, type.mem_all,
      true_and, beq_iff_eq]
    cases type <;> simp [RecordType.straddlePair?, RecordType.family] at hp ⊢
  have unique : ((familyTypes .straddleLoad ++ familyTypes .straddleStore).map
      RecordType.straddlePair?).Nodup := by
    rw [Full.Epoch1.straddlePairs_eq.1]
    exact Full.Epoch1.straddlePairs_eq.2.map (Option.some_injective _)
  cases h : List.find? _ _ with
  | none => exact False.elim (List.find?_eq_none.mp h type mem (by simp [hp]))
  | some t =>
    have found : t.straddlePair? = some pair := by simpa using List.find?_some h
    exact congrArg some (List.inj_on_of_nodup_map unique (List.mem_of_find?_eq_some h) mem
      (found.trans hp.symm))

/-- Concrete classes: a halfword load to `x0` at offset 7 is load class 15, a doubleword store at
offset 1 is store class 4, and an aligned doubleword load has no class. -/
theorem straddleType_examples :
    straddleType ⟨.LOAD2_X0, 7⟩ = some (.straddleLoad 15) ∧
      straddleType ⟨.SD, 1⟩ = some (.straddleStore 4) ∧ straddleType ⟨.LD, 0⟩ = none := by
  decide

/-- An M class counts the active M instructions of its class. -/
theorem classCount_m (source : Program) (mClass : Fin mClassCount) :
    classCount source states (.m mClass) = integerCount source states mClass :=
  rfl

private theorem loadFamily (op : LoadOp) (discard : Bool) (off : Fin 8) :
    (if 8 < off.val + op.width then some StraddleFamily.load else none).map StraddleFamily.kind =
      (((if discard then op.discardKind else some op.accessKind).bind fun k =>
        if 8 < off.val + op.width then some (⟨k, off.val⟩ : StraddlePair) else none).bind
          straddleType).map RecordType.family := by
  cases op <;> cases discard <;> revert off <;> decide

/-- A Sail access has a crossing class exactly when it has a crossing family, and the class
belongs to that family. A byte load to `x0` cannot cross. -/
theorem straddleFamilyOf_eq (source : Program) (state : SailState) :
    (straddleFamilyOf source state).map StraddleFamily.kind =
      (straddleClassOf source state).map Full.Epoch1.RecordType.family := by
  unfold straddleFamilyOf straddleClassOf straddlePairOf
  cases fetchedInstruction source state with
  | none => rfl
  | some i =>
    cases i <;> try rfl
    all_goals
      simp only [Option.bind_eq_bind, Option.bind_some, accessOf, Rv64i.Instr.accessKind]
      generalize h : (_ : ℕ) % 8 = offset
      have lt : offset < 8 := by rw [← h]; exact Nat.mod_lt _ (by decide)
      clear h
      obtain ⟨off, rfl⟩ : ∃ off : Fin 8, off.val = offset := ⟨⟨offset, lt⟩, rfl⟩
      clear lt
    case load op rd rs1 imm =>
      simpa only [decide_eq_true_eq, Bool.false_eq_true, ↓reduceIte] using
        loadFamily op (decide (rd = 0)) off
    case store op rs2 rs1 imm =>
      cases op <;> revert off <;> decide

/-- The crossing count of a family is the sum of the census over its classes. -/
theorem straddleCount_eq_sum (source : Program) (family : StraddleFamily) :
    straddleCount source states family =
      ((Full.Epoch1.familyTypes family.kind).map (classCount source states)).sum := by
  let types := familyTypes family.kind
  let atStep := fun j : Fin n => straddleClassOf source (states j.castSucc)
  have distinct : types.Nodup :=
    (RecordType.all_sorted.imp fun {_ _} lt eq => (Nat.ne_of_lt lt) (congrArg RecordType.id eq)).filter _
  have counts : types.map (classCount source states) =
      (types.map some).map (fun t => (Finset.univ.filter fun j => atStep j = t).card) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro t ht
    have eq := eq_of_beq (List.mem_filter.mp ht).2
    cases t <;> try rfl
    all_goals cases family <;> contradiction
  rw [counts, ← List.sum_toFinset _ (distinct.map (Option.some_injective _)),
    Finset.sum_card_fiberwise_eq_card_filter]
  apply congrArg Finset.card
  apply Finset.filter_congr
  intro j _
  have inj : Function.Injective StraddleFamily.kind := by
    rintro (_ | _) (_ | _) <;> simp [StraddleFamily.kind]
  change straddleFamilyOf source (states j.castSucc) = some family ↔ _
  rw [← (Option.map_injective inj).eq_iff, straddleFamilyOf_eq]
  change (atStep j).map RecordType.family = some family.kind ↔ _
  cases atStep j <;> simp [types, Full.Epoch1.familyTypes, RecordType.mem_all]

/-! ### The census of an admissible run -/

/-- The loop that the honest header reads has the census of the run, type by type. -/
theorem runClassCount_eq (h : AdmissibleRun inst n states) (type : Full.Epoch1.RecordType) :
    runClassCount inst n type = classCount inst.source states type := by
  cases type <;> try rfl
  all_goals
    apply rangeCount
    intro j
    simp only [loopState h j, Option.bind_some]

private theorem crossingCountOf {type : RecordType} (crossing : type.straddlePair?.isSome)
    (source : Program) (states : Fin (n + 1) → SailState) :
    classCount source states type =
      (Finset.univ.filter fun j : Fin n => straddleClassOf source (states j.castSucc) =
        some type).card := by
  cases type <;> first | rfl | contradiction

private theorem pairOf_fetch {s : SailState} {σ : State (2 ^ inst.base.logKRam)}
    (rep : Represents inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base) σ s)
    (hw : WithinWindow inst s) (i : Instr) (hf : inst.source σ.pc = some i) :
    straddlePairOf inst.source s =
      Constraints.Run.crossingPair (ramWindow shape.configuration inst.base) σ i := by
  have fetch : fetchedInstruction inst.source s = some i := by
    simp only [fetchedInstruction, sailPc, rep.pc, Option.bind_some, hf]
  simp only [straddlePairOf, fetch, Option.bind_eq_bind, Option.bind_some]
  cases i <;> try rfl
  all_goals
    have ok := hw _ _ fetch rfl
    simp only [registerValue rep] at ok
    obtain ⟨_, loc, _⟩ := locatedOffset (by
      first | cases ‹LoadOp› <;> simp [LoadOp.width] | cases ‹StoreOp› <;> simp [StoreOp.width]) ok
    simp only [accessOf, registerValue rep, Option.bind_some, Constraints.Run.crossingPair, loc]
    cases Rv64i.Instr.accessKind _ <;> simp

/-- The machine run padded at the halt has the census of each crossing class. Padding repeats
the halt, which has no access. -/
theorem crossingClassCount_eq (h : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT)
    {pair : StraddlePair} {type : Full.Epoch1.RecordType} (hp : straddleType pair = some type) :
    Constraints.Run.crossingClassCount inst.source (ramWindow shape.configuration inst.base)
      (initialState inst.base.pub) (2 ^ shape.logT) pair = classCount inst.source states type := by
  have entry := (straddleType_eq_some_iff pair type).mp hp
  rw [crossingCountOf (type := type) (Option.isSome_of_eq_some entry)]
  refine paddedCount _ _ bound ?_ ?_
  · intro j
    obtain ⟨σ, hj, rep⟩ := machinePrefix h j.castSucc
    rw [Fin.val_castSucc] at hj
    obtain ⟨pc, i, hpc, _, hi, _⟩ := h.fetches j
    have eq : σ.pc = pc := Option.some.inj (rep.pc.symm.trans hpc)
    subst pc
    rw [hj, Option.bind_some, hi, Option.bind_some, straddleClassOf,
      pairOf_fetch rep (h.withinWindow j) i hi, Option.bind_eq_some_iff]
    simp only [straddleType_eq_some_iff, entry, Option.some.injEq, exists_eq_right']
  · intro j hj
    obtain ⟨σ, hr, halt⟩ := paddedHalt h j hj
    rw [hr, Option.bind_some, halt, Option.bind_some]
    cases inst.statement.panic <;> simp [haltInstr, Constraints.Run.crossingPair]

/-- Without Zicclsm, every crossing class has no step. Accesses must then be aligned. -/
theorem classCount_crossing_eq_zero (h : AdmissibleRun inst n states)
    (disabled : shape.configuration.zicclsm ≠ true) {type : Full.Epoch1.RecordType}
    (crossing : type.straddlePair?.isSome) : classCount inst.source states type = 0 := by
  rw [crossingCountOf crossing, Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  intro j _ hit
  obtain ⟨σ, _, rep⟩ := machinePrefix h j.castSucc
  obtain ⟨pc, i, hp, _, hi, _⟩ := h.fetches j
  have eq : σ.pc = pc := Option.some.inj (rep.pc.symm.trans hp)
  subst pc
  apply disabled
  apply (crossingOf rep (h.withinWindow j) i hi).2
  have same := straddleFamilyOf_eq inst.source (states j.castSucc)
  rw [hit, Option.map_some] at same
  simpa only [Option.isSome_map] using Option.isSome_of_eq_some same

/-! ### The capacity policy, class by class -/

/-- A capacity that the policy accepts covers the count and fits in 32 bits, so a zero capacity
omits only a class with no step. The policy reads only one class and its count. -/
theorem CapacityPolicy.capacity_spec {policy : CapacityPolicy} {type : Full.Epoch1.RecordType}
    {count capacity : ℕ} (h : policy.capacity type count = some capacity) :
    count ≤ capacity ∧ capacity < 2 ^ 32 := by
  cases policy with
  | ladder => exact Full.le_ladderK h
  | profile pinned =>
    simp only [CapacityPolicy.capacity] at h
    split_ifs at h <;> cases h <;> omega

/-- The ladder accepts any class count up to a power of two below the wire limit, and its
capacity stays within that power. -/
theorem CapacityPolicy.ladder_capacity (type : Full.Epoch1.RecordType) {count k : ℕ}
    (bound : count ≤ 2 ^ k) (small : k ≤ 31) :
    ∃ capacity, CapacityPolicy.ladder.capacity type count = some capacity ∧
      count ≤ capacity ∧ capacity ≤ 2 ^ k :=
  ladderBounds bound small

/-- A pinned profile keeps a class with no step present at its pinned capacity, rejects a count
above it, and omits an unpinned class only when it has no step. -/
theorem CapacityPolicy.profile_examples :
    (CapacityPolicy.profile fun _ => 4).capacity (.straddleLoad 0) 0 = some 4 ∧
      (CapacityPolicy.profile fun _ => 4).capacity (.straddleLoad 0) 5 = none ∧
      (CapacityPolicy.profile fun _ => 0).capacity (.m 0) 0 = some 0 ∧
      (CapacityPolicy.profile fun _ => 0).capacity (.m 0) 1 = none := by
  decide

/-! ### The honest record entries -/

private theorem filterMapM_success {α β : Type} (xs : List α) (f : α → Option (Option β)) :
    (xs.filterMapM f).isSome ↔ ∀ x ∈ xs, (f x).isSome := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    rw [List.filterMapM_cons, List.forall_mem_cons, ← ih]
    cases f x with
    | none => simp
    | some y => cases y <;> cases xs.filterMapM f <;> simp

private theorem honestRecords_success (policy : CapacityPolicy) :
    (honestRecords inst n policy).isSome ↔
      ∀ t, (policy.capacity t (runClassCount inst n t)).isSome := by
  rw [honestRecords, filterMapM_success]
  simp [RecordType.mem_all, Option.isSome_bind, Option.any_true]

private theorem honestRecords_spec {policy : CapacityPolicy} {records : RecordEntries}
    (h : honestRecords inst n policy = some records) :
    records.valid = true ∧ ∀ t, records.liveCount t = runClassCount inst n t ∧
      policy.capacity t (runClassCount inst n t) = some (records.capacityOf t) := by
  let count := runClassCount inst n
  have success := (honestRecords_success policy).mp (Option.isSome_of_eq_some h)
  choose cap rounded using fun t => Option.isSome_iff_exists.mp (success t)
  have bounds (t) := CapacityPolicy.capacity_spec (rounded t)
  let present := fun t => decide (cap t ≠ 0)
  let entry := fun t : RecordType =>
    (⟨t, cap t, if t.hasCount then some (count t) else none⟩ : RecordEntry)
  let types := RecordType.all.filter present
  have build : honestRecords inst n policy = some (types.map entry) := by
    unfold honestRecords
    simp only [types, rounded, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    generalize RecordType.all = xs
    induction xs with
    | nil => rfl
    | cons t xs ih =>
      rw [List.filterMapM_cons]
      by_cases zero : cap t = 0 <;> simp [zero, present, entry, count] at ih ⊢ <;> simp [ih]
  obtain rfl := Option.some.inj (h.symm.trans build)
  constructor
  · rw [Full.Epoch1.RecordEntries.valid, Bool.and_eq_true, List.all_eq_true, increasingIds,
      List.pairwise_map, List.pairwise_map]
    constructor
    · intro e he
      obtain ⟨t, mem, rfl⟩ := List.mem_map.mp he
      have nz : cap t ≠ 0 := of_decide_eq_true (List.mem_filter.mp mem).2
      obtain ⟨lo, hi⟩ := bounds t
      cases eq : t.hasCount <;>
        simp [entry, RecordEntry.valid, eq, Nat.pos_of_ne_zero nz, count, lo] <;> exact hi
    · exact RecordType.all_sorted.filter present
  intro t
  cases hit : Full.Epoch1.RecordEntries.get (types.map entry) t with
  | some e =>
    obtain ⟨u, _, rfl⟩ := List.mem_map.mp (List.mem_of_find?_eq_some hit)
    have eq : u = t := by
      simpa [entry] using List.find?_some (p := fun e : RecordEntry => e.type == t) hit
    subst u
    rw [Full.Epoch1.RecordEntries.liveCount, Full.Epoch1.RecordEntries.capacityOf, hit]
    refine ⟨?_, rounded t⟩
    cases t <;> rfl
  | none =>
    have zero : cap t = 0 := by
      by_contra nz
      have mem : entry t ∈ types.map entry :=
        List.mem_map.mpr ⟨t, List.mem_filter.mpr ⟨t.mem_all, decide_eq_true nz⟩, rfl⟩
      exact List.find?_eq_none.mp hit _ mem (by simp [entry])
    have empty := Nat.eq_zero_of_le_zero ((bounds t).1.trans_eq zero)
    rw [Full.Epoch1.RecordEntries.liveCount, Full.Epoch1.RecordEntries.capacityOf, hit, rounded]
    exact ⟨empty.symm, congrArg some zero⟩

/-- The honest entries pass the wire checks under every policy: each count is present exactly for
the types that carry one, each capacity is positive, below $2^{32}$ and covers its count, and the
IDs strictly increase. -/
theorem honestRecords_valid {policy : CapacityPolicy} {records : Full.Epoch1.RecordEntries}
    (h : honestRecords inst n policy = some records) : records.valid = true := by
  exact (honestRecords_spec h).1

/-- The honest entries carry the exact census of every type: a present type with a count carries
its class count, and an absent type or a Keccak partition has a zero count in the model. -/
theorem honestRecords_liveCount {policy : CapacityPolicy} {records : Full.Epoch1.RecordEntries}
    (h : honestRecords inst n policy = some records) (type : Full.Epoch1.RecordType) :
    records.liveCount type = runClassCount inst n type := by
  exact ((honestRecords_spec h).2 type).1

/-- Each honest capacity is the policy's capacity of that class's count alone, with zero for an
absent type. -/
theorem honestRecords_capacityOf {policy : CapacityPolicy} {records : Full.Epoch1.RecordEntries}
    (h : honestRecords inst n policy = some records) (type : Full.Epoch1.RecordType) :
    policy.capacity type (runClassCount inst n type) = some (records.capacityOf type) := by
  exact ((honestRecords_spec h).2 type).2

/-- The ladder declares entries for every run within the trace. Each class count is at most the
step count, and the trace exponent is at most 31. -/
theorem honestRecords_isSome (bound : n ≤ 2 ^ shape.logT) :
    (honestRecords inst n .ladder).isSome := by
  rw [honestRecords_success]
  intro t
  have bounded : runClassCount inst n t ≤ n := by
    cases t <;> simp only [runClassCount, runIntegerCount] <;>
      first | exact Nat.zero_le _ | exact (Finset.card_filter_le _ _).trans_eq (Finset.card_range _)
  obtain ⟨_, rounded, _⟩ := CapacityPolicy.ladder_capacity t (bounded.trans bound)
    (baseFields inst).2.2.2.1
  exact Option.isSome_of_eq_some rounded

/-- The honest live population of a family is the sum of its class counts. -/
theorem honestRecords_familyLive {policy : CapacityPolicy} {records : Full.Epoch1.RecordEntries}
    (h : honestRecords inst n policy = some records) (kind : Full.FamilyKind) :
    Full.Epoch1.familyLive records kind =
      ((Full.Epoch1.familyTypes kind).map (runClassCount inst n)).sum := by
  rw [Full.Epoch1.familyLive_eq_sum (honestRecords_valid h)]
  exact congrArg List.sum (List.map_congr_left fun type _ => honestRecords_liveCount h type)

end BinaryJoltQed.Spec.Epoch1
