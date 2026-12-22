import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Certificates
import BinaryJoltQed.Piop.Straddle.Proofs.Equations

/-!
# Decoding certified rows from the committed sheets

The mirror certificates and the overflow check provide bounded pointers. Reading their
indicators from the admitted placement reconstructs those same pointers. For a store, the
value identity also forces every allocated inactive increment to zero. The implicit suffix
already reads as zero because it has no cells.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Spec (PointerIndicator pointerIndicators straddleWidths readPointer
  readDigits straddleSum)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)
open private indicator_length from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization

private theorem read_placed_pointer (n x : ℕ) (read : PointerIndicator → Bool)
    (bound : x < 2 ^ n) (encoded : (fun i => read (placedIndicator n i)) = encodedPointer n x) :
    readPointer (straddleWidths n) read = x := by
  apply readDigits
  · rwa [straddleSum]
  · intro d hd
    obtain ⟨j, hj⟩ := List.mem_iff_get.mp hd
    let i : Fin (pointerWidth n) := ⟨j.val, by rw [← indicator_length]; exact j.isLt⟩
    have name : placedIndicator n i = d := hj
    rw [← name, placedIndicator_bit]
    exact congrFun encoded i

variable (frame : PlacedHeader) (bits : PlacedBits frame) (family : StraddleFamily)

/-- The placed decoder reads the unique projection certified by the indicators of this row. -/
theorem RowDecodes.placed_eq {g : Vertex ((Geometry.ofPlaced frame).recordBits family)}
    {p : Straddle.Projected} (decodes : RowDecodes (placedRows frame bits family g) p) :
    (frame.decodeTable (placedSheets frame bits) family).row (vertexIndex g) = p := by
  let read := frame.readRecord (placedSheets frame bits)
  have cycle := read_placed_pointer frame.logT p.cycle
    (fun d => read (.crossing (.cycle family (vertexIndex g) d))) decodes.cycleBound decodes.cycle
  have base := read_placed_pointer frame.logKRam p.baseWord
    (fun d => read (.crossing (.base family (vertexIndex g) d)))
    (Nat.lt_of_succ_lt decodes.baseBound) decodes.base
  have delta : (frame.decodeRow (placedSheets frame bits) family (vertexIndex g)).delta =
      p.delta := by
    rw [decodes.delta]
    by_cases store : family = .store
    · simp only [Spec.Epoch1.PlacedHeader.decodeRow, placedRows, ite_eq_left store]
    · simp only [Spec.Epoch1.PlacedHeader.decodeRow, ite_eq_right store]
  exact congr (congr (congrArg Straddle.Projected.mk cycle) base) delta

/-- The table decoded by the placement is itself a witness of every successful row check. -/
theorem RanksDecode.placed {decoded : ℕ → Straddle.Projected}
    (decodes : RanksDecode (.ofPlaced frame) family (placedRows frame bits family) decoded) :
    RanksDecode (.ofPlaced frame) family (placedRows frame bits family)
      (frame.decodeTable (placedSheets frame bits) family).row := by
  intro g
  have h := decodes g
  by_cases live : vertexIndex g < (Geometry.ofPlaced frame).live family
  · rw [ite_eq_left live] at h ⊢
    rw [RowDecodes.placed_eq frame bits family h]
    exact h
  · rw [ite_eq_right live] at h ⊢
    exact h

/-- Universal certificate identities for the two pointers and the two-word address bound. -/
def PlacedCertificates : Prop :=
  ∀ (input : Input (.ofPlaced frame)) (params : Parameters (.ofPlaced frame) family),
    (oneHotMember (.ofPlaced frame) family input params).sum (placedRows frame bits) = 0 ∧
    (portOneHotMember (.ofPlaced frame) family input params).sum (placedRows frame bits) = 0 ∧
    (portBoundsMember (.ofPlaced frame) family input params).sum (placedRows frame bits) = 0

/-- The certificate identities characterize decoding to the concrete placed table once
the inactive increment equation holds. -/
theorem placedRows_decode_iff
    (increments : family = .store → ∀ g, selector (.ofPlaced frame) family g = 0 →
      (placedRows frame bits family g).delta = 0) :
    PlacedCertificates frame bits family ↔
    RanksDecode (.ofPlaced frame) family (placedRows frame bits family)
      (frame.decodeTable (placedSheets frame bits) family).row := by
  unfold PlacedCertificates
  rw [crossing_records_decode_iff _ _ _ increments]
  exact ⟨fun ⟨_, h⟩ => RanksDecode.placed frame bits family h, fun h => ⟨_, h⟩⟩

/-- For a non-store family the two pointer checks and overflow check suffice. -/
theorem placedLoad_decode (notStore : family ≠ .store)
    (checks : PlacedCertificates frame bits family) :
    RanksDecode (.ofPlaced frame) family (placedRows frame bits family)
      (frame.decodeTable (placedSheets frame bits) family).row :=
  (placedRows_decode_iff frame bits family (fun h => (notStore h).elim)).mp checks

variable {view : ℕ} {cycles : ℕ → Straddle.LinkCycle} {old : ℕ → BitVec 128}
    {w : Straddle.ValueWitness F128}

/-- On allocated inactive ranks the unmasked value check forces each committed bit to zero.
For ranks outside the reservation there is no cell to read. -/
theorem placedStore_delta_zero
    (reads : Straddle.ValueReads (frame.decodeTable (placedSheets frame bits) .store)
      view cycles old w)
    (value : Straddle.ValueHolds (frame.decodeTable (placedSheets frame bits) .store) view w)
    (g : Vertex ((Geometry.ofPlaced frame).recordBits .store))
    (inactive : selector (.ofPlaced frame) .store g = 0) :
    (placedRows frame bits .store g).delta = 0 := by
  by_cases stored : vertexIndex g < frame.ranks .store
  · let table := frame.decodeTable (placedSheets frame bits) .store
    have absent : table.census.unrank (vertexIndex g) = none := by
      rw [← Option.not_isSome_iff_eq_none, table.census.unrank_isSome_iff]
      intro live
      change vertexIndex g < (Geometry.ofPlaced frame).live .store at live
      simp [selector, bitValue, live] at inactive
    have bound : vertexIndex g < 2 ^ table.logRecords := (finFunctionFinEquiv g).isLt
    have zeros := (Straddle.residual_store_inactive_iff (table.valueShape view) w
      absent stored).mp (value (vertexIndex g) bound)
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have zero : bitValue ((placedRows frame bits .store g).delta.getLsbD i) = 0 :=
      (DeltaMaterialized.of_placed frame bits reads g stored ⟨i, hi⟩).symm.trans (zeros i hi)
    cases h : (placedRows frame bits .store g).delta.getLsbD i <;>
      simp [h, bitValue] at zero ⊢
  · exact (placedRows_unused frame bits .store g (Nat.le_of_not_lt stored)).2.2 rfl

/-- The store's certificate and value identities recover the precise rows used by memory. -/
theorem placedStore_decode (checks : PlacedCertificates frame bits .store)
    (reads : Straddle.ValueReads (frame.decodeTable (placedSheets frame bits) .store)
      view cycles old w)
    (value : Straddle.ValueHolds (frame.decodeTable (placedSheets frame bits) .store) view w) :
    RanksDecode (.ofPlaced frame) .store (placedRows frame bits .store)
      (frame.decodeTable (placedSheets frame bits) .store).row :=
  (placedRows_decode_iff frame bits .store (fun _ =>
    placedStore_delta_zero frame bits reads value)).mp checks

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
