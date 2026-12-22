import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Tables
import BinaryJoltQed.Piop.Straddle.ValueCheck

/-!
# The store increment claim on committed crossing rows

The value check reads all 128 increment bits of every allocated rank. Its tensor read agrees
with the crossing claim on the same committed cells, even if a padding rank has a nonzero bit.
Only the implicit suffix beyond the physical capacity drops out of the sum.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open BinaryJoltQed.Piop.VirtualOperands (Committed deltaRead)

variable {geometry : Geometry}
  (table : Vertex (geometry.recordBits .store) → Row geometry .store)

/-- The committed view and the crossing table store the same increment bits on every physical
rank, including those between the live count and the capacity. -/
def DeltaMaterialized (committed : Committed F128) (view : ℕ) : Prop :=
  ∀ g, vertexIndex g < geometry.ports.recordCapacity .store → ∀ bit : Fin 128,
    committed view (vertexIndex g) bit.val = bitValue ((table g).delta.getLsbD bit.val)

/-- The value witness already supplies this agreement for the table built from the same
projected rows. No claim about the live prefix or the contents of a padding row is needed. -/
theorem DeltaMaterialized.of_valueReads {rows : ℕ → Straddle.Projected} {view : ℕ}
    {cycles : ℕ → Straddle.LinkCycle} {old : ℕ → BitVec 128} {w : Straddle.ValueWitness F128}
    (reads : Straddle.ValueReads (toTable geometry .store rows) view cycles old w) :
    DeltaMaterialized (honestTable geometry .store rows) w.committed view := by
  intro g allocated bit
  rw [reads.committed rfl (vertexIndex g) allocated bit.val bit.isLt]
  cases h : (rows (vertexIndex g)).delta <;>
    simp [Straddle.Table.deltaColumn, toTable, honestTable, Row.ofProjected, h,
      Straddle.boolF, bitValue]

private theorem bit_weight (theta : Fin 7 → F128) (bit : Fin 128) :
    equalityWeight theta (indexPoint 7 bit.val) = cubeWeight theta bit.val := by
  rw [indexPoint, weight_bits]
  exact congrArg (cubeWeight theta) (Nat.mod_eq_of_lt (show bit.val < 2 ^ 7 from bit.isLt))

/-- **The crossing claim equals the committed increment read.** The cycle and base cells
contribute zero. The remaining columns have exactly the weights of the two 64-bit lanes.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
theorem deltaWeight_eq_deltaRead (committed : Committed F128) (view : ℕ)
    (record : ℕ → F128) (theta : Fin 7 → F128)
    (materialized : DeltaMaterialized table committed view) :
    (∑ g, ∑ cell, deltaWeight (geometry := geometry) (fun v => record (vertexIndex v)) theta g cell *
      bitValue ((table g).cell cell)) =
    (deltaRead view (geometry.ports.recordCapacity .store) record theta).eval committed := by
  let rowSum := fun i => ∑ k ∈ Finset.range 128,
    record i * cubeWeight theta k * committed view i k
  have bound : geometry.ports.recordCapacity .store ≤ 2 ^ geometry.recordBits .store :=
    Nat.le_pow_clog (by norm_num) _
  calc
    _ = ∑ i : Fin (2 ^ geometry.recordBits .store),
        if i.val < geometry.ports.recordCapacity .store then rowSum i.val else 0 := by
      refine Fintype.sum_equiv finFunctionFinEquiv _ _ fun g => ?_
      change _ = if vertexIndex g < geometry.ports.recordCapacity .store then
        rowSum (vertexIndex g) else 0
      by_cases h : vertexIndex g < geometry.ports.recordCapacity .store
      · simp only [deltaWeight, h, ite_true, Fintype.sum_sum_type, Sum.elim_inl, Sum.elim_inr,
          zero_mul, Finset.sum_const_zero, zero_add, Row.cell, bit_weight]
        unfold rowSum
        rw [Finset.sum_range]
        exact Finset.sum_congr rfl fun bit _ => by rw [materialized g h bit]
      · simp [deltaWeight, h]
    _ = ∑ i ∈ Finset.range (geometry.ports.recordCapacity .store), rowSum i := by
      rw [Fin.sum_univ_eq_sum_range (fun i =>
        if i < geometry.ports.recordCapacity .store then rowSum i else 0), ← Finset.sum_filter]
      apply congrArg (fun s : Finset ℕ => ∑ i ∈ s, rowSum i)
      ext i
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    _ = _ := rfl

/-- **The store's registered reads have this same value** when the value check uses the
physical capacity of the crossing table. -/
theorem deltaWeight_eq_deltaReads (shape : Straddle.ValueShape .store)
    (capacity : shape.ranks = geometry.ports.recordCapacity .store)
    (committed : Committed F128) (record : ℕ → F128) (theta : Fin 7 → F128)
    (materialized : DeltaMaterialized table committed shape.deltaView) :
    (∑ g, ∑ cell, deltaWeight (geometry := geometry) (fun v => record (vertexIndex v)) theta g cell *
      bitValue ((table g).cell cell)) =
    ((Straddle.deltaReads .store shape record theta).map (·.eval committed)).sum := by
  rw [deltaWeight_eq_deltaRead table committed shape.deltaView record theta materialized]
  simp only [Straddle.deltaReads, capacity, List.map_singleton, List.sum_singleton]

/-- At the record point of the value check, the increment component of the true fields
is exactly the weighted sum of the crossing cells. -/
theorem trueFields_delta_eq_cells (w : Straddle.ValueWitness F128) (view : ℕ)
    (point : Fin (geometry.recordBits .store) → F128) (theta : Fin 7 → F128)
    (materialized : DeltaMaterialized table w.committed view) :
    (Straddle.trueFields geometry.ports.logCycles
      (⟨geometry.census .store, geometry.recordBits .store, geometry.ports.recordCapacity .store,
        view⟩ : Straddle.ValueShape .store) w point theta).delta =
    some (∑ g, ∑ cell, deltaWeight (geometry := geometry)
      (fun v => equalityWeight point (vertexPoint v)) theta g cell * bitValue ((table g).cell cell)) := by
  simp only [Straddle.trueFields, ite_true, weight_vertex]
  exact congrArg some (deltaWeight_eq_deltaReads table
    ⟨geometry.census .store, geometry.recordBits .store, geometry.ports.recordCapacity .store,
      view⟩ rfl w.committed (cubeWeight point) theta materialized).symm

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
