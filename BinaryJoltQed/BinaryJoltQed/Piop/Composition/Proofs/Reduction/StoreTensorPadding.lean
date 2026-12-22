import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistrationPlaced

/-!
# The store increment on the live prefix

The cycle reduction opens every allocated rank. On an honest placement the unused
ranks decode to zero increments, so the prover can fold just the live records.
Bit `64 * lane + b` has the same seven-coordinate weight in both evaluations.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed

open Interactive Interaction Verifier Verifier.Transcript
open Reduce.Cycles (TableView)
open BinaryJoltQed.Constraints.Run (MRecord RecordsRepresentable)
open BinaryJoltQed.Rv64i (StraddleRecord)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable {admitted : Admitted} {bundle : OracleBundle} {view : TableView admitted bundle}
    (placed : Placement view) (s : Sources bundle) (data : bundle.Data)
    (point : Point placed.frame .store)

private theorem store_allocated :
    honest placed s .store point data ⟨3, by decide⟩ =
      ∑ g ∈ Finset.range (placed.frame.ranks .store), cubeWeight (records point) g *
        ∑ bit ∈ Finset.range 128,
          if ((placed.frame.decodeRow (placed.witness data) .store g).delta.getD 0).getLsbD bit
          then cubeWeight (theta point) bit else 0 := by
  change [(VirtualOperands.deltaRead 0 (placed.frame.ranks .store)
    (cubeWeight (records point)) (theta point)).eval
      (placedSources placed s data .store).committed].sum = _
  simp only [List.sum_singleton, VirtualOperands.TensorRead.eval, VirtualOperands.deltaRead]
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun bit hb => ?_
  have low : bit < 128 := Finset.mem_range.mp hb
  have cell : (placedSources placed s data .store).committed 0 g bit =
      if ((placed.frame.decodeRow (placed.witness data) .store g).delta.getD 0).getLsbD bit
      then 1 else 0 := by
    change _ = if (BitVec.ofFnLE fun i : Fin 128 =>
      placed.frame.readRecord (placed.witness data) (.crossing (.delta g i.val))).getLsbD bit
      then (1 : F128) else 0
    simp only [BitVec.getLsbD_ofFnLE, dite_eq_left low]
    rfl
  rw [cell]
  cases ((placed.frame.decodeRow (placed.witness data) .store g).delta.getD 0).getLsbD bit with
  | false => exact (mul_zero _).trans (mul_zero _).symm
  | true => exact mul_one _

/-- The fourth field and its full tensor evaluation equal the live sum of the weights
of the set increment bits. Both vanish even when the store reservation is nonempty
and the census has no live stores.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::fold_tiles` -/
theorem store_tensor_live (target : F128)
    (native : Fin (2 ^ placed.frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1)
    (packed : placed.witness data = placed.frame.placeRecords native straddle integer)
    (rep : RecordsRepresentable (2 ^ placed.frame.logT) (2 ^ placed.frame.logKRam)
      straddle integer)
    (counts : Straddle.CountsMatch .store (placed.frame.census .store)
      (Straddle.familyRecords .store straddle)) :
    let inc : Increment := ⟨cubeWeight (records point), theta point, target⟩
    let fourth := honest placed s .store point data ⟨3, by decide⟩
    let evaluated := ∑ i, ∑ j,
      (tensor placed (Packet.deltaClaim (.ofPlaced placed.frame) inc)).weight i j *
        view.cells data i j
    let liveSum := ∑ g ∈ Finset.range (placed.frame.census .store).live,
      cubeWeight (records point) g * ∑ bit ∈ Finset.range 128,
        if ((placed.frame.honestRow .store straddle g).delta.getD 0).getLsbD bit
        then cubeWeight (theta point) bit else 0
    fourth = evaluated ∧ evaluated = liveSum ∧
      ((placed.frame.census .store).live = 0 → fourth = 0 ∧ evaluated = 0) := by
  intro inc fourth evaluated liveSum
  have opened : fourth = evaluated := store_tensor placed s data point target binary
  have live : fourth = liveSum := by
    refine (store_allocated placed s data point).trans ?_
    unfold liveSum
    rw [packed,
      ← Finset.sum_subset (Finset.range_mono (placed.frame.census_live_le_ranks .store))]
    · refine Finset.sum_congr rfl fun g hg => ?_
      rw [placed.frame.decodeRow_live native straddle integer rep .store (Finset.mem_range.mp hg)]
    · intro g _ outside
      have inactive : (placed.frame.census .store).live ≤ g :=
        Nat.le_of_not_lt fun h => outside (Finset.mem_range.mpr h)
      rw [placed.frame.decodeRow_inactive native straddle integer rep .store counts inactive]
      have blank (bit : ℕ) :
          ((Straddle.Projected.blank .store).delta.getD 0).getLsbD bit = false :=
        BitVec.getLsbD_zero (w := 128) (i := bit)
      simp only [blank, Bool.false_eq_true, ite_false, Finset.sum_const_zero, mul_zero]
  refine ⟨opened, opened.symm.trans live, fun empty => ?_⟩
  have zero : liveSum = 0 := by simp [liveSum, empty]
  exact ⟨live.trans zero, opened.symm.trans (live.trans zero)⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed
