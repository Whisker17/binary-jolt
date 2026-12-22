import BinaryJoltQed.Spec.Defs.Header.Decoded
import BinaryJoltQed.Spec.Full.Proofs.Header
import BinaryJoltQed.Spec.Proofs.SlotBound
import BinaryJoltQed.Verifier.Transcript.Session

/-!
# Transcript words of the checked epoch-1 record block

The transcript widens the wire fields before packing each ID and capacity. The full
declaration list contributes its length, even when empty, and each present count contributes
a word, even when zero.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::StatementWords::next`,
`crates/binary-jolt-verifier/src/transcript.rs::PayloadBuffer::push_records`
-/

namespace BinaryJoltQed.Full.Epoch1

open Verifier

private theorem length_le_68 {entries : RecordEntries} (valid : entries.valid = true) :
    entries.length ≤ 68 := by
  have ordered := (Spec.increasingIds _).mp (Bool.and_eq_true_iff.mp valid).2
  have unique : (entries.map (·.type.id)).Nodup :=
    ordered.imp fun {_ _} lt => Nat.ne_of_lt lt
  have subset : entries.map (·.type.id) ⊆ List.range 68 := by
    intro id mem
    obtain ⟨entry, _, rfl⟩ := List.mem_map.mp mem
    exact List.mem_range.mpr entry.type.id_lt
  simpa only [List.length_map, List.length_range] using unique.length_le_of_subset subset

private theorem packed_word (entry : RecordEntry) (cap : entry.capacity < 2 ^ 32) :
    (entry.type.id.toUInt8.toUInt64 ||| (entry.capacity.toUInt32.toUInt64 <<< (8 : UInt64))).toNat =
      entry.type.id + 2 ^ 8 * entry.capacity := by
  have low : entry.type.id < 2 ^ 8 := Nat.lt_trans entry.type.id_lt (by decide : 68 < 2 ^ 8)
  have byte : entry.type.id.toUInt8.toNat = entry.type.id := UInt8.toNat_ofNat_of_lt' low
  have word : entry.capacity.toUInt32.toNat = entry.capacity := UInt32.toNat_ofNat_of_lt' cap
  have shifted : entry.capacity <<< 8 < 2 ^ 64 := by
    rw [Nat.shiftLeft_eq]
    omega
  rw [UInt64.toNat_or, UInt8.toNat_toUInt64, byte, UInt64.toNat_shiftLeft,
    UInt32.toNat_toUInt64, word]
  change entry.type.id ||| ((entry.capacity <<< 8) % 2 ^ 64) = _
  rw [Nat.mod_eq_of_lt shifted, Nat.or_comm, ← Nat.shiftLeft_add_eq_or_of_lt low,
    Nat.shiftLeft_eq, Nat.mul_comm, Nat.add_comm]

private theorem count_words (count : Option ℕ) (bound : count.getD 0 < 2 ^ 32) :
    ((count.map Nat.toUInt32).toList.map UInt32.toUInt64).map UInt64.toNat =
      (count.map ([·])).getD [] := by
  cases count with
  | none => rfl
  | some n =>
    change n < 2 ^ 32 at bound
    change [n.toUInt32.toUInt64.toNat] = [n]
    rw [UInt32.toNat_toUInt64, show n.toUInt32.toNat = n from UInt32.toNat_ofNat_of_lt' bound]

/-- Converting the valid declarations in wire order preserves the exact statement words. -/
theorem RecordEntries.recordWords_eq_statementWords {entries : RecordEntries}
    (valid : entries.valid = true) :
    (Transcript.recordWords (entries.map fun entry =>
      Transcript.RecordEntry.mk entry.type.id.toUInt8 entry.capacity.toUInt32
        (entry.count.map Nat.toUInt32))).map UInt64.toNat = entries.statementWords := by
  rw [Transcript.recordWords, RecordEntries.statementWords, List.map_cons, List.length_map,
    List.map_flatMap, List.flatMap_map]
  refine congrArg₂ List.cons ?_ ?_
  · exact UInt64.toNat_ofNat_of_lt' (Nat.lt_of_le_of_lt (length_le_68 valid)
      (by decide : 68 < 2 ^ 64))
  · apply List.flatMap_congr
    intro entry mem
    have ok := List.all_eq_true.mp (Bool.and_eq_true_iff.mp valid).1 entry mem
    simp only [RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at ok
    exact congrArg₂ List.cons (packed_word entry ok.1.2)
      (count_words entry.count (Nat.lt_of_le_of_lt ok.2 ok.1.2))

end BinaryJoltQed.Full.Epoch1

namespace BinaryJoltQed.Spec.Epoch1

open Bytecode Verifier

/-- The decoded execution's checked block supplies every record word in the transcript. -/
theorem DecodedExecution.recordWords_eq_statementWords {configuration : Configuration}
    {dimensions : Dims} {scheme : CommitmentScheme}
    (proof : DecodedExecution configuration dimensions scheme) :
    (Transcript.recordWords (proof.records.map fun entry =>
      Transcript.RecordEntry.mk entry.type.id.toUInt8 entry.capacity.toUInt32
        (entry.count.map Nat.toUInt32))).map UInt64.toNat = proof.records.statementWords := by
  have checked := proof.checked
  simp only [Full.Epoch1.Header.wellFormed, Bool.and_eq_true] at checked
  exact Full.Epoch1.RecordEntries.recordWords_eq_statementWords checked.1.1

end BinaryJoltQed.Spec.Epoch1
