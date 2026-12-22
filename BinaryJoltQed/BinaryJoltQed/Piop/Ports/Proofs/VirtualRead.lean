import BinaryJoltQed.Piop.Ports.VirtualRead
import BinaryJoltQed.Protocol.Tables.Public

/-!
# Virtual port reads: one read and one increment sum

The bridge registers endpoints by source, each with its own coefficient. For a Keccak or Xbigint
family, one `RamPre` endpoint and one `RamPost` endpoint under the coefficients
$a_{\mathrm{pre}}$ and $a_{\mathrm{post}}$ combine into one read of the words before the
records' cycles, under the input-view weight, plus one sum of the committed increments, under
the output-view weight. Further endpoints of one source add by linearity of the sums. A crossing
family registers only `RamPre` endpoints, one per lane, so it needs only the read sum. The read
then regroups by cycle and word into the read-address table that the RAM read check reduces, and
the increment sum regroups into the port write table that the RAM value check adds. Neither step
uses a committed old word.

## Main results

* `virtualRead_split`: the two endpoints are one read sum and one increment sum.
* `readSum_eq_table`: the read sum regrouped by cycle and word.
* `incrementSum_eq_table`: the increment sum under a factored weight regrouped by cycle and word.
-/

namespace BinaryJoltQed.Piop.Ports.Epoch1

open scoped BigOperators
open Rv64i (Word)
open Straddle (wordBits)

variable {F : Type} [CommRing F] [CharP F 2]

private theorem wordBits_xor (x y : Word) (z : ℕ) :
    (wordBits (x ^^^ y) z : F) = wordBits x z + wordBits y z := by
  simp only [wordBits, BitVec.getLsbD_xor]
  exact Protocol.Tables.ofBool_xor _ _

/-- **The virtual read splits** (`VirtualReadSum`): in characteristic two, a `RamPre` endpoint and
a `RamPost` endpoint, each under its own coefficient, combine into the read sum under the
input-view weight plus the increment sum under the output-view weight. A port's output word is
its read word plus its own increment, so the `RamPost` weight reaches both. The output word is
port-local, not RAM after the cycle (`PortAccess.readAfter`).
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with`,
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes`,
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortWeights::evaluate_pushed` -/
theorem virtualRead_split (ram : ℕ → Ram) (records : List CommittedRecord) (aPre aPost : F)
    (pre post : LaneWeights F) :
    aPre * readSum ram records pre + aPost * afterSum ram records post =
      readSum ram records (inWeight aPre aPost pre post) +
        incrementSum records (outWeight aPost post) := by
  simp only [readSum, afterSum, incrementSum, laneSum, inWeight, outWeight,
    PortAccess.readAfter, wordBits_xor, Finset.mul_sum, mul_add, add_mul, mul_assoc,
    Finset.sum_add_distrib, add_assoc]

omit [CharP F 2] in
/-- Pairing a table with all lanes at each address counts each lane once, even on aliases. -/
private theorem sum_by_address (records : List CommittedRecord)
    (w : (r : Fin records.length) → Fin records[r].accesses.length → ℕ → ℕ → F)
    (v : ℕ → ℕ → ℕ → F) (T K : ℕ) (cycles : ∀ record ∈ records, record.cycle < T)
    (inRam : ∀ record ∈ records, record.InRam K) :
    (∑ j ∈ Finset.range T, ∑ k ∈ Finset.range K, ∑ z ∈ Finset.range 64,
      (∑ r : Fin records.length, if records[r].cycle = j then
        ∑ p : Fin records[r].accesses.length,
          ∑ lane ∈ Finset.range records[r].accesses[p].words,
            if records[r].accesses[p].base + lane = k then w r p lane z else 0
      else 0) * v j k z) =
    ∑ r : Fin records.length, ∑ p : Fin records[r].accesses.length,
      ∑ lane ∈ Finset.range records[r].accesses[p].words, ∑ z ∈ Finset.range 64,
        w r p lane z * v records[r].cycle (records[r].accesses[p].base + lane) z := by
  simp only [Finset.sum_mul, ite_mul, zero_mul]
  conv_lhs =>
    arg 2
    ext j
    rw [Finset.sum_comm_cycle]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hj : records[r].cycle < T := cycles _ (records.get_mem r)
  simp only [← Finset.ite_sum_zero, Finset.sum_ite_eq, Finset.mem_range, hj, ite_true]
  rw [Finset.sum_comm_cycle]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.sum_comm_cycle]
  refine Finset.sum_congr rfl fun lane hl => ?_
  have bound := inRam _ (records.get_mem r) _ (records[r].accesses.get_mem p)
  change records[r].accesses[p].InRam K at bound
  unfold PortAccess.InRam at bound
  have hk : records[r].accesses[p].base + lane < K := by
    rw [Finset.mem_range] at hl
    omega
  simp only [← Finset.ite_sum_zero, Finset.sum_ite_eq, Finset.mem_range, hk, ite_true]

/-- **The read sum by cycle and word**: when every record names a cycle below `T` and every port
lies in a RAM of `K` words, the read sum is the read-address table against the bits of RAM
before each cycle.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem readSum_eq_table (ram : ℕ → Ram) (records : List CommittedRecord) (w : LaneWeights F)
    (T K : ℕ) (cycles : ∀ record ∈ records, record.cycle < T)
    (inRam : ∀ record ∈ records, record.InRam K) :
    readSum ram records w =
      ∑ j ∈ Finset.range T, ∑ k ∈ Finset.range K, ∑ z ∈ Finset.range 64,
        readAddress records w j k z * wordBits (ram j k) z := by
  exact (sum_by_address records (fun r p => w r p) (fun j k => wordBits (ram j k))
    T K cycles inRam).symm

/-- Each selected word contributes its bit to the XOR, including repeated words. -/
private theorem bits_fold {α : Type} (xs : List α) (keep : α → Bool) (f : α → Word) (z : ℕ) :
    (wordBits ((xs.filter keep).foldl (fun acc x => acc ^^^ f x) 0) z : F) =
      ∑ i : Fin xs.length, if keep xs[i] then wordBits (f xs[i]) z else 0 := by
  have fold (ys : List α) (acc : Word) :
      (wordBits ((ys.filter keep).foldl (fun a x => a ^^^ f x) acc) z : F) =
        wordBits acc z + (ys.map fun x => if keep x then (wordBits (f x) z : F) else 0).sum := by
    induction ys generalizing acc with
    | nil => simp
    | cons x ys ih =>
      cases hx : keep x <;> simp [hx, ih, wordBits_xor, add_assoc]
  rw [fold, show (wordBits 0 z : F) = 0 by simp [wordBits, Straddle.boolF], zero_add]
  conv_lhs => rw [← List.ofFn_get xs, List.map_ofFn, List.sum_ofFn]
  rfl

omit [CharP F 2] in
/-- An addressed write selects the unique matching lane, or zero outside the port. -/
private theorem bits_writeAt (a : PortAccess)
    (written : a.direction.writes = false → ∀ lane, a.increment lane = 0) (k z : ℕ) :
    (wordBits (a.writeAt k) z : F) =
      ∑ lane ∈ Finset.range a.words,
        if a.base + lane = k then wordBits (a.increment lane) z else 0 := by
  by_cases inside : a.base ≤ k ∧ k < a.base + a.words
  · rw [Finset.sum_eq_single_of_mem (k - a.base) (Finset.mem_range.mpr (by omega))]
    · cases hw : a.direction.writes
      · simp [PortAccess.writeAt, hw, written hw, wordBits, Straddle.boolF]
      · simp [PortAccess.writeAt, hw, inside, Nat.add_sub_of_le inside.1]
    · intro lane _ hne
      exact ite_eq_right (by omega)
  · rw [Finset.sum_eq_zero]
    · simp [PortAccess.writeAt, inside, wordBits, Straddle.boolF]
    · intro lane hl
      rw [Finset.mem_range] at hl
      exact ite_eq_right (by omega)

private theorem bits_portWrite (records : List CommittedRecord)
    (written : IncrementsWritten records) (j k z : ℕ) :
    (wordBits (portWrite records j k) z : F) =
      ∑ r : Fin records.length, if records[r].cycle = j then
        ∑ p : Fin records[r].accesses.length,
          ∑ lane ∈ Finset.range records[r].accesses[p].words,
            if records[r].accesses[p].base + lane = k then
              wordBits (records[r].accesses[p].increment lane) z else 0
      else 0 := by
  unfold portWrite
  rw [bits_fold records (fun record => record.cycle = j) (fun record => record.writeAt k)]
  refine Finset.sum_congr rfl fun r _ => ?_
  simp only [decide_eq_true_eq]
  refine ite_congr rfl (fun _ => ?_) (fun _ => rfl)
  have bits := bits_fold (F := F) records[r].accesses (fun _ => true) (fun a => a.writeAt k) z
  simp only [List.filter_true, ite_true] at bits
  refine bits.trans (Finset.sum_congr rfl fun p _ => ?_)
  exact bits_writeAt _ (written _ (records.get_mem r) _ (records[r].accesses.get_mem p)) k z

/-- **The increment sum by cycle and word**: when the weight of a record lane factors into a cycle
weight `φ`, a word weight `ψ` and a bit weight `χ`, only written ports carry increments, every
record names a cycle below `T` and every port lies in a RAM of `K` words, the increment sum is
the port write table against those weights. Aliased lanes add, as the port writes do.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem incrementSum_eq_table (records : List CommittedRecord) (w : LaneWeights F)
    (φ ψ χ : ℕ → F) (T K : ℕ)
    (factors : ∀ (r : Fin records.length) (p : Fin records[r].accesses.length) (lane z : ℕ),
      w r p lane z = φ records[r].cycle * ψ (records[r].accesses[p].base + lane) * χ z)
    (written : IncrementsWritten records) (cycles : ∀ record ∈ records, record.cycle < T)
    (inRam : ∀ record ∈ records, record.InRam K) :
    incrementSum records w =
      ∑ j ∈ Finset.range T, ∑ k ∈ Finset.range K,
        φ j * ψ k * ∑ z ∈ Finset.range 64, χ z * wordBits (portWrite records j k) z := by
  have table := sum_by_address records
    (fun r p lane z => wordBits (records[r].accesses[p].increment lane) z)
    (fun j k z => φ j * ψ k * χ z) T K cycles inRam
  simp_rw [← bits_portWrite records written] at table
  symm
  refine Eq.trans ?_ (table.trans ?_)
  · simp only [Finset.mul_sum]
    refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
      Finset.sum_congr rfl fun _ _ => ?_
    rw [← mul_assoc, mul_comm]
  · unfold incrementSum laneSum
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun p _ =>
      Finset.sum_congr rfl fun lane _ => Finset.sum_congr rfl fun z _ => ?_
    rw [factors r p lane z, mul_comm]

end BinaryJoltQed.Piop.Ports.Epoch1
