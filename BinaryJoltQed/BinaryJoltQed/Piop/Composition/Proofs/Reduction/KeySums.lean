import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Push
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Tiles

/-!
# Crossing key sums from live records

Push the weight of each live rank to its decoded cycle. Matching the two trace columns
at that cycle suffices even if several ranks point to the same cycle.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleSource

open Interactive Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

private theorem key_sum {family : StraddleFamily} (table : Straddle.Table family)
    (valid : table.Valid) (logT : ℕ) (code address : Fin (2 ^ logT) → F128)
    (b : Fin 6 → F128) (α : Straddle.KeyCoefficients F128) (u : Fin table.logRecords → F128)
    (inside : ∀ i < table.census.live, (table.row i).cycle < 2 ^ logT)
    (agrees : ∀ i (hi : i < table.census.live),
      code ⟨(table.row i).cycle, inside i hi⟩ = table.recordCode i ∧
      address ⟨(table.row i).cycle, inside i hi⟩ = table.recordAddress b i) :
    Straddle.linkTableTarget table α b u =
      ∑ j : Fin (2 ^ logT), Straddle.pushWeight table.records (cubeWeight u) j.val *
        α.combine (code j) (address j) := by
  let f := fun j : ℕ => if hj : j < 2 ^ logT then
    α.combine (code ⟨j, hj⟩) (address ⟨j, hj⟩) else 0
  rw [← Straddle.keyRecordSum_eq_linkTableTarget table (valid.1.trans valid.2)]
  refine Eq.trans ?_ (Eq.trans
    (Straddle.sum_pushWeight_mul logT table.records (cubeWeight u) f inside).symm ?_)
  · unfold Straddle.keyRecordSum
    refine Finset.sum_congr rfl fun i hi => ?_
    have live : i < table.census.live := Finset.mem_range.mp hi
    change cubeWeight u i * α.combine (table.recordCode i) (table.recordAddress b i) =
      cubeWeight u i * f (table.row i).cycle
    unfold f
    rewrite [dite_eq_left (inside i live), (agrees i live).1, (agrees i live).2]
    rfl
  · rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [f, dite_eq_left j.isLt]

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (source : CycleSource host placement)

/-- The placed records and the native trace use the same commitment. Only occupied
families and live ranks require a key match. -/
theorem keySums_of_records (statement : host.Statement) (data : oracles.bundle.Data)
    (valid : ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
      (source.tables data family).table.Valid)
    (inside : ∀ family ∈ occupiedFamilies (portGeometry placement.frame),
      let table := (source.tables data family).table
      ∀ i < table.census.live, (table.row i).cycle < 2 ^ admitted.logT)
    (agrees : ∀ family (hf : family ∈ occupiedFamilies (portGeometry placement.frame)),
      let table := (source.tables data family).table
      let b := EvalContext.slice (host.native.view statement).slotPoint 0 6
      ∀ i (hi : i < table.census.live),
        let j : Fin (2 ^ admitted.logT) := ⟨(table.row i).cycle, inside family hf i hi⟩
        Tables.fetch admitted.widths (fieldTable (source.trace data))
          (Memory.Bytecode.straddleRowTable source.native) j = table.recordCode i ∧
        addressValue admitted.widths b (source.trace data j) = table.recordAddress b i) :
    source.keySums statement data := by
  unfold keySums
  dsimp only
  intro family hf linked same
  subst statement
  exact key_sum (source.tables data family).table (valid family hf) admitted.logT
    (fun j => source.links.shared linked data .code j)
    (fun j => source.links.shared linked data .address j)
    (EvalContext.slice (host.native.view linked.statement).slotPoint 0 6)
    (keyCoefficients (portGeometry placement.frame) (List.ofFn linked.links.draws) family)
    ((source.tables data family).point (List.ofFn linked.links.draws))
    (inside family hf) (agrees family hf)

end BinaryJoltQed.Piop.Composition.Epoch1.CycleSource
