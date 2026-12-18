import BinaryJoltQed.Spec.Full.Proofs.Registration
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
-/

namespace BinaryJoltQed.Full

open Bytecode

/-- The capacities of an admitted header fit the trace. -/
theorem capacityCharge_le_of_admitted {r : Registration} {logT : ℕ} {entries : RecordEntries}
    (h : r.capacitiesAdmitted logT entries = true) : capacityCharge entries ≤ 2 ^ logT := by
  simp only [Registration.capacitiesAdmitted, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.2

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
