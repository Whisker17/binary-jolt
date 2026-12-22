import BinaryJoltQed.Spec.Full.Proofs.Registration
import BinaryJoltQed.Spec.Full.Proofs.Registration.Epoch1
import BinaryJoltQed.Spec.Full.Defs.Header

/-!
# Facts about the record header

An admitted header reserves at most one trace's worth of record slots, and every present type
fits its domain. The record block has a fixed length per entry. Over valid entries, the Keccak
geometry exists exactly when a partition is present, and its joint exponent is at least 9. When the
prover's ladder succeeds, it never rounds a count down.

## Main results

* `capacityCharge_le_of_admitted`, `capacity_le_of_admitted`: the admission bounds.
* `RecordEntries.encode_length`: the length of the record block.
* `keccakNative_isSome_iff`, `KeccakNative.nine_le_n`: the Keccak geometry.
* `le_ladderK`: the prover's rounding.
* `Epoch1.familyCapacity_eq_sum`, `Epoch1.familyLive_le_familyCapacity`,
  `Epoch1.familyCapacity_le_of_admitted`: the epoch-1 family totals and their bounds.
* `Epoch1.xbigintRecordBudget_of_admitted`: the shared integer budget for an epoch-1 header.
-/

namespace BinaryJoltQed.Full

open Bytecode

/-- The capacities of an admitted header fit the trace. -/
theorem capacityCharge_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) : capacityCharge entries ≤ 2 ^ logT := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2.1

/-- In an admitted header, each present type of a registered key has at most the domain's real
records. -/
theorem capacity_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) {key : DomainKey}
    (hkey : key ∈ domainKeys r.configuration) {entry : RecordEntry}
    (hentry : entries.get entry.type = some entry) (htype : entry.type ∈ key.recordTypes) :
    entry.capacity ≤ (r.domain key).maxRealRecords := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, List.all_eq_true] at h
  have bound := h.1.1.2 key hkey entry.type htype
  simpa [RecordDomain.admitsType, hentry] using bound

/-- Selecting families only removes keys from the full catalogue, whose types are distinct. -/
private theorem domainTypes_nodup (cfg : Configuration) :
    ((domainKeys cfg).flatMap DomainKey.recordTypes).Nodup := by
  have selected (b : Bool) (keys : List DomainKey) :
      List.Sublist (if b then keys else []) keys := by
    split
    · exact List.Sublist.refl _
    · exact List.nil_sublist _
  have sub : List.Sublist (domainKeys cfg) (domainKeys nodeConfiguration) := by
    unfold domainKeys
    repeat' first | apply List.Sublist.append | exact selected _ _
  exact List.Nodup.sublist (sub.flatMap _) (by decide)

/-- In an admitted header, every entry belongs to a registered key. -/
theorem mem_domainKeys_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true)
    {entry : RecordEntry} (hentry : entry ∈ entries) :
    ∃ key ∈ domainKeys r.configuration, entry.type ∈ key.recordTypes := by
  let types := (domainKeys r.configuration).flatMap DomainKey.recordTypes
  let present := types.filter fun type => (entries.get type).isSome
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, beq_iff_eq] at h
  have length : present.length = entries.length := h.1.2
  have subset : present ⊆ entries.map RecordEntry.type := by
    intro type ht
    have found := (List.mem_filter.mp ht).2
    simpa [RecordEntries.get, List.isSome_find?, List.mem_map] using found
  by_contra missing
  have absent : entry.type ∉ present :=
    fun ht => missing (List.mem_flatMap.mp (List.mem_filter.mp ht).1)
  have distinct : (entry.type :: present).Nodup :=
    List.nodup_cons.mpr ⟨absent, (domainTypes_nodup r.configuration).filter _⟩
  have extra := distinct.length_le_of_subset
    (List.cons_subset.mpr ⟨List.mem_map_of_mem hentry, subset⟩)
  simp [length] at extra

/-- The record block has one count byte, five bytes per entry and four more per record count. -/
theorem RecordEntries.encode_length (entries : RecordEntries) :
    entries.encode.length =
      1 + (entries.map fun entry => 5 + 4 * (entry.count.map fun _ => 1).getD 0).sum := by
  rw [RecordEntries.encode, List.length_cons, List.length_flatMap, Nat.add_comm]
  congr 2
  apply List.map_congr_left
  intro entry _
  cases entry.count <;> simp [le32]

/-- The size-byte helper of a non-integer type is zero for a zero capacity. Otherwise it is one
more than the ceiling logarithm of the capacity. `RecordEntries.sizeByte` gives 0 for an M or
Xbigint type instead. -/
theorem sizeByte_eq_clog (capacity : ℕ) :
    sizeByte capacity = if capacity = 0 then 0 else Nat.clog 2 capacity + 1 := by
  simp [sizeByte, clog2_eq_clog]

/-- Every successful lookup in a valid header returns a valid entry. -/
theorem RecordEntries.valid_of_get {entries : RecordEntries} (h : entries.valid = true)
    {type : RecordType} {entry : RecordEntry} (he : entries.get type = some entry) :
    entry.valid = true :=
  List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).1 entry (List.mem_of_find?_eq_some he)

/-- Over valid entries, the Keccak geometry exists exactly when some partition is present. A
valid capacity is positive and below $2^{32}$. Its exponent is therefore at most 32. -/
theorem keccakNative_isSome_iff {entries : RecordEntries} (hvalid : entries.valid = true) :
    (keccakNative entries).isSome = true ↔ ∃ sponge, (entries.get (.keccak sponge)).isSome := by
  have bound (partition : Bool) (entry : RecordEntry)
      (he : entries.get (.keccak partition) = some entry) : clog2 entry.capacity ≤ 32 := by
    have valid := RecordEntries.valid_of_get hvalid he
    simp only [RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at valid
    rw [clog2_eq_clog, Nat.clog_le_iff_le_pow (by decide : 1 < 2)]
    exact valid.1.2.le
  rw [Bool.exists_bool]
  unfold keccakNative
  cases hs : entries.get (.keccak false) <;> cases hp : entries.get (.keccak true) <;>
    simp [KeccakNative.ofLocal, hs, hp] <;>
    grind

/-- The joint Keccak exponent is at least 9. -/
theorem KeccakNative.nine_le_n {short sponge : Option ℕ} {native : KeccakNative}
    (h : KeccakNative.ofLocal short sponge = some native) : 9 ≤ native.n := by
  unfold KeccakNative.ofLocal at h
  split at h
  · contradiction
  · split at h
    · contradiction
    · cases h
      exact le_max_left _ _

/-- When the prover's rounding succeeds, the capacity holds the count and fits in 32 bits. -/
theorem le_ladderK {k count capacity : ℕ} (h : ladderK k count = some capacity) :
    count ≤ capacity ∧ capacity < 2 ^ 32 := by
  unfold ladderK at h
  split at h
  · contradiction
  split at h
  · cases h; omega
  dsimp only at h
  have round (step : ℕ) (pos : 0 < step) :
      count ≤ (count + step - 1) / step * step := by
    have := Nat.lt_div_mul_add (a := count + step - 1) pos
    omega
  split at h <;> split at h <;> cases h
  · exact ⟨le_two_pow_clog2 count, by assumption⟩
  · exact ⟨round _ (Nat.two_pow_pos _), by assumption⟩

end BinaryJoltQed.Full

/-! ### The epoch-1 header -/

namespace BinaryJoltQed.Full.Epoch1

open Bytecode

/-- A valid entry carries a live count exactly when its type has one. -/
theorem RecordEntry.count_isSome {entry : RecordEntry} (h : entry.valid = true) :
    entry.count.isSome = entry.type.hasCount := by
  simp only [RecordEntry.valid, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
  exact h.1.1.1.symm

/-- Every successful lookup in a valid header returns a valid entry. -/
theorem RecordEntries.valid_of_get {entries : RecordEntries} (h : entries.valid = true)
    {type : RecordType} {entry : RecordEntry} (he : entries.get type = some entry) :
    entry.valid = true :=
  List.all_eq_true.mp (Bool.and_eq_true_iff.mp h).1 entry (List.mem_of_find?_eq_some he)

private theorem RecordEntries.types_nodup {entries : RecordEntries} (h : entries.valid = true) :
    (entries.map RecordEntry.type).Nodup := by
  have ordered (ids : List ℕ) (inc : strictlyIncreasing ids = true) : ids.Pairwise (· < ·) := by
    induction ids with
    | nil => simp
    | cons a ids ih =>
      cases ids with
      | nil => simp
      | cons b rest =>
        rw [strictlyIncreasing, Bool.and_eq_true, decide_eq_true_eq] at inc
        exact List.Pairwise.cons_cons_of_trans inc.1 (ih inc.2)
  have pairs := ordered _ (Bool.and_eq_true_iff.mp h).2
  rw [List.pairwise_map] at pairs
  rw [List.Nodup, List.pairwise_map]
  exact pairs.imp fun {_ _} lt eq => lt.ne (congrArg RecordType.id eq)

/-- In a valid header, the lookup of a present entry's type returns that entry. -/
theorem RecordEntries.get_of_mem {entries : RecordEntries} (h : entries.valid = true)
    {entry : RecordEntry} (hentry : entry ∈ entries) : entries.get entry.type = some entry := by
  unfold RecordEntries.get
  cases found : entries.find? (·.type == entry.type) with
  | none => exact False.elim (List.find?_eq_none.mp found entry hentry (by simp))
  | some e =>
    exact congrArg some (List.inj_on_of_nodup_map (RecordEntries.types_nodup h)
      (List.mem_of_find?_eq_some found) hentry
      (eq_of_beq (List.find?_some (p := fun a : RecordEntry => a.type == entry.type) found)))

/-- A present entry belongs to the staged native block exactly when its type is not integer. -/
theorem RecordEntries.mem_native {entries : RecordEntries} {entry : RecordEntry} :
    entry ∈ entries.native ↔ entry ∈ entries ∧ entry.type.isInteger = false := by
  simp [RecordEntries.native]

/-- The record block has one count byte, five bytes per entry and four more per live count. -/
theorem RecordEntries.encode_length (entries : RecordEntries) :
    entries.encode.length =
      1 + (entries.map fun entry => 5 + 4 * (entry.count.map fun _ => 1).getD 0).sum := by
  rw [RecordEntries.encode, List.length_cons, List.length_flatMap, Nat.add_comm]
  congr 2
  apply List.map_congr_left
  intro entry _
  cases entry.count <;> simp [le32]

/-- Over valid entries, the record block has five bytes per Keccak entry and nine per entry of
any other family. -/
theorem RecordEntries.encode_length_of_valid {entries : RecordEntries}
    (h : entries.valid = true) :
    entries.encode.length =
      1 + 5 * (entries.filter (·.type.family == .keccak)).length +
        9 * (entries.filter (·.type.family != .keccak)).length := by
  rw [RecordEntries.encode_length]
  replace h := (Bool.and_eq_true_iff.mp h).1
  induction entries with
  | nil => rfl
  | cons entry entries ih =>
    rw [List.all_cons, Bool.and_eq_true] at h
    have tail := ih h.2
    simp at tail
    have keccak := entry.type.hasCount_eq_false_iff
    rw [← RecordEntry.count_isSome h.1] at keccak
    cases hc : entry.count <;> simp [hc] at keccak <;>
      simp [hc, keccak] <;> omega

/-- The statement has one word for the entry count, one per entry and one more per live count,
so a present class with zero live records still adds its count word. -/
theorem RecordEntries.statementWords_length (entries : RecordEntries) :
    entries.statementWords.length =
      1 + (entries.map fun entry => 1 + (entry.count.map fun _ => 1).getD 0).sum := by
  rw [RecordEntries.statementWords, List.length_cons, List.length_flatMap, Nat.add_comm]
  congr 2
  apply List.map_congr_left
  intro entry _
  cases entry.count <;> simp

/-- The live count of a valid header is at most the capacity, type by type. -/
theorem RecordEntries.liveCount_le_capacityOf {entries : RecordEntries}
    (h : entries.valid = true) (type : RecordType) :
    entries.liveCount type ≤ entries.capacityOf type := by
  unfold RecordEntries.liveCount RecordEntries.capacityOf
  cases found : entries.get type with
  | none => exact le_rfl
  | some entry =>
    have valid := RecordEntries.valid_of_get h found
    simp only [RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at valid
    exact valid.2

/-- Summing over all class keys adds only zero terms for the missing entries. -/
private theorem family_sum {entries : RecordEntries} (h : entries.valid = true)
    (kind : FamilyKind) (value : Option RecordEntry → ℕ) (absent : value none = 0) :
    ((entries.filter (·.type.family == kind)).map fun e => value (some e)).sum =
      ((familyTypes kind).map fun ty => value (entries.get ty)).sum := by
  let selected := entries.filter (·.type.family == kind)
  have unique : (selected.map RecordEntry.type).Nodup :=
    (RecordEntries.types_nodup h).sublist (List.filter_sublist.map _)
  have catalogue : (familyTypes kind).Nodup :=
    (RecordType.all_sorted.imp fun {_ _} lt eq => lt.ne (congrArg RecordType.id eq)).filter _
  rw [← List.sum_toFinset _ catalogue]
  calc
    _ = ∑ ty ∈ (selected.map RecordEntry.type).toFinset, value (entries.get ty) := by
      rw [List.sum_toFinset _ unique, List.map_map]
      congr 1
      apply List.map_congr_left
      intro e he
      rw [Function.comp_apply, RecordEntries.get_of_mem h (List.mem_filter.mp he).1]
    _ = _ := by
      apply Finset.sum_subset
      · intro ty hty
        obtain ⟨e, he, rfl⟩ := List.mem_map.mp (List.mem_toFinset.mp hty)
        exact List.mem_toFinset.mpr (List.mem_filter.mpr ⟨e.type.mem_all, (List.mem_filter.mp he).2⟩)
      · intro ty hty missing
        have family := (List.mem_filter.mp (List.mem_toFinset.mp hty)).2
        cases found : entries.get ty with
        | none => exact absent
        | some e =>
          have eq : e.type = ty := eq_of_beq (List.find?_some
            (p := fun a : RecordEntry => a.type == ty) found)
          exact False.elim (missing (List.mem_toFinset.mpr (List.mem_map.mpr
            ⟨e, List.mem_filter.mpr ⟨List.mem_of_find?_eq_some found, eq.symm ▸ family⟩, eq⟩)))

/-- The capacity of a family is the sum of its class capacities, an absent class counting zero. -/
theorem familyCapacity_eq_sum {entries : RecordEntries} (h : entries.valid = true)
    (kind : FamilyKind) :
    familyCapacity entries kind = ((familyTypes kind).map entries.capacityOf).sum := by
  exact family_sum h kind (fun e => (e.map RecordEntry.capacity).getD 0) rfl

/-- The live population of a family is the sum of its class live counts. -/
theorem familyLive_eq_sum {entries : RecordEntries} (h : entries.valid = true)
    (kind : FamilyKind) :
    familyLive entries kind = ((familyTypes kind).map entries.liveCount).sum := by
  exact family_sum h kind (fun e => (e.bind RecordEntry.count).getD 0) rfl

/-- In a valid header, the live population of a family is at most its reservation. -/
theorem familyLive_le_familyCapacity {entries : RecordEntries} (h : entries.valid = true)
    (kind : FamilyKind) : familyLive entries kind ≤ familyCapacity entries kind := by
  rw [familyLive_eq_sum h, familyCapacity_eq_sum h]
  exact List.sum_le_sum fun ty _ => RecordEntries.liveCount_le_capacityOf h ty

/-- The reservation of one family is part of the capacity charge. -/
theorem familyCapacity_le_capacityCharge (entries : RecordEntries) (kind : FamilyKind) :
    familyCapacity entries kind ≤ capacityCharge entries := by
  exact (List.filter_sublist.map RecordEntry.capacity).sum_le_sum (fun _ _ => Nat.zero_le _)

/-- The capacities of an admitted header fit the trace. -/
theorem capacityCharge_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) : capacityCharge entries ≤ 2 ^ logT := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2.1

/-- Admission bounds the total reservation of all M classes, including inactive slots. -/
theorem mCapacity_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) : familyCapacity entries .integerM ≤ 2 ^ 27 := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2.2.1

/-- The integer entries of every admitted epoch-1 header pass the shared Xbigint check. -/
theorem xbigintRecordBudget_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) :
    xbigintRecordBudget r.configuration entries.integerEntries = true := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2.2.2

/-- In an admitted header, each present type of a registered key has at most the domain's real
records. -/
theorem capacity_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) {key : DomainKey}
    (hkey : key ∈ domainKeys r.configuration) {entry : RecordEntry}
    (hentry : entries.get entry.type = some entry) (htype : entry.type ∈ key.recordTypes) :
    entry.capacity ≤ (r.domain key).maxRealRecords := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, List.all_eq_true] at h
  have bound := h.1.1.2 key hkey entry.type htype
  simpa [admitsType, hentry] using bound

/-- In an admitted header, a registered class may be absent only when its domain allows absence. -/
theorem allowAbsent_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) {key : DomainKey}
    (hkey : key ∈ domainKeys r.configuration) {type : RecordType}
    (htype : type ∈ key.recordTypes) (hget : entries.get type = none) :
    (r.domain key).allowAbsent = true := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, List.all_eq_true] at h
  have bound := h.1.1.2 key hkey type htype
  simpa [admitsType, hget] using bound

/-- In an admitted header, every entry belongs to a registered key. -/
theorem mem_domainKeys_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true)
    {entry : RecordEntry} (hentry : entry ∈ entries) :
    ∃ key ∈ domainKeys r.configuration, entry.type ∈ key.recordTypes := by
  let types := (domainKeys r.configuration).flatMap DomainKey.recordTypes
  let present := types.filter fun type => (entries.get type).isSome
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, beq_iff_eq] at h
  have length : present.length = entries.length := h.1.2
  have subset : present ⊆ entries.map RecordEntry.type := by
    intro type ht
    have found := (List.mem_filter.mp ht).2
    simpa [RecordEntries.get, List.isSome_find?, List.mem_map] using found
  by_contra missing
  have absent : entry.type ∉ present :=
    fun ht => missing (List.mem_flatMap.mp (List.mem_filter.mp ht).1)
  have distinct : (entry.type :: present).Nodup :=
    List.nodup_cons.mpr ⟨absent, (Epoch1.domainTypes_nodup r.configuration).filter _⟩
  have extra := distinct.length_le_of_subset
    (List.cons_subset.mpr ⟨List.mem_map_of_mem hentry, subset⟩)
  simp [length] at extra

/-- Every entry of an admitted header has a family that the registration selects. -/
theorem enabled_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) : entries.enabled r.configuration = true :=
  List.all_eq_true.mpr fun _ hentry =>
    mem_domainTypes.mp (List.mem_flatMap.mpr (Epoch1.mem_domainKeys_of_admitted h hentry))

/-- In an admitted valid header, every family has live population at most its reservation, and
the reservation fits the trace. -/
theorem familyCapacity_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (hvalid : entries.valid = true) (h : r.capacitiesAdmitted logT entries = true)
    (kind : FamilyKind) :
    familyLive entries kind ≤ familyCapacity entries kind ∧
      familyCapacity entries kind ≤ 2 ^ logT :=
  ⟨Epoch1.familyLive_le_familyCapacity hvalid kind,
    (Epoch1.familyCapacity_le_capacityCharge entries kind).trans
      (Epoch1.capacityCharge_le_of_admitted h)⟩

/-- A public class may declare zero live records. The entry is valid, the block spends nine bytes
on it, and the statement still carries its zero count. A Keccak entry has no count. -/
theorem zeroCount_example :
    RecordEntries.valid [⟨.gfMultiply 0, 4, some 0⟩, ⟨.keccak false, 8, none⟩] = true ∧
      (RecordEntries.encode [⟨.gfMultiply 0, 4, some 0⟩, ⟨.keccak false, 8, none⟩]).length =
        15 ∧
      RecordEntries.statementWords [⟨.gfMultiply 0, 4, some 0⟩, ⟨.keccak false, 8, none⟩] =
        [2, 1024, 0, 2049] ∧
      RecordEntry.valid ⟨.keccak false, 8, some 0⟩ = false := by
  decide

/-- Count presence and integer filtering differ: an M entry carries a count but leaves the native
block, and a Keccak entry has no count but stays. -/
theorem integerCount_example :
    RecordEntry.valid ⟨.m 0, 4, some 2⟩ = true ∧
      RecordEntries.native [⟨.m 0, 4, some 2⟩, ⟨.keccak true, 2, none⟩] =
        [⟨.keccak true, 2, none⟩] := by
  decide

-- keep: (b) Inversion at the inclusive limit must pass in both headers.
/-- Each inversion reserves 1024 widened bits, so $2^{25}$ slots fill the $2^{35}$ budget. -/
theorem inversionCapacity_example :
    Full.nodeFields.capacitiesAdmitted 26 [⟨.bigint 1, 2 ^ 25, some 0⟩] = true ∧
      nodeFields.capacitiesAdmitted 26 [⟨.bigint 1, 2 ^ 25, some 0⟩] = true := by
  decide

-- keep: (e) Zero live records cannot bypass the integer budget.
/-- One more reserved inversion still fits the trace but exceeds all seven branches. -/
theorem inversionOverflow_example :
    Full.nodeFields.capacitiesAdmitted 26 [⟨.bigint 1, 2 ^ 25 + 1, some 0⟩] = false ∧
      nodeFields.capacitiesAdmitted 26 [⟨.bigint 1, 2 ^ 25 + 1, some 0⟩] = false := by
  decide

/-- A flag family reads the size byte of its class capacities summed. -/
theorem familyExponent_example :
    familyExponent [⟨.gfMultiply 0, 3, some 1⟩, ⟨.gfMultiply 1, 2, some 0⟩] .gfMultiply false =
      sizeByte 5 :=
  rfl

end BinaryJoltQed.Full.Epoch1
