import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate
import BinaryJoltQed.Piop.Integer.Records.Defs.Bridge
import BinaryJoltQed.Piop.Router.Cycles.Proofs.Entries
import BinaryJoltQed.Protocol.Constraints.Bitness

/-!
# Reading checked digits from the original commitment

The certificate selects a single cycle at each rank. The sparse decoder uses the same
products of digit indicators. Varying one digit at a time recovers each stored bit,
including on ranks reserved for padding.

## Main definitions

`RecordPlacement.PointsTo` specifies the nonzero digit entries on the original sheets.
`RecordPlacement.SameCommitment` identifies the two tables of cycle indicators.

## Main results

* `Bridge.selected_chunks` derives the position and bytecode selections from the mirror checks.
* `RecordPlacement.checked_pointer` recovers the cycle selected by the certificate.
* `RecordPlacement.checked_position` transfers both native position chunks to the bit field.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Protocol Verifier.Transcript
open private witness_oneHot from BinaryJoltQed.Piop.Router.Cycles.Proofs.Entries

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared
-- checks the position and bytecode chunks of the same trace. `chunksOneHot_of_mirrorResiduals`
-- gives the one-hot indicators on that trace.
/-- The checked chunks select a position and one bytecode row at each cycle.
The address chunks determine the row index independently of the program's encoding. -/
theorem selected_chunks {bundle : OracleBundle} (view : BridgeView bundle) (data : bundle.Data)
    (hot : ChunksOneHot view.admitted.widths (fieldTable (view.trace data))) :
    PositionSelected (fieldTable (view.trace data)) ∧ BytecodeSelected view data := by
  have chunks := witness_oneHot hot
  refine ⟨positionSelected_of_oneHot (view.trace data) ?_, ?_⟩
  · intro cycle digit
    exact chunks cycle (Layout.posChunkStart digit, 3)
      (by fin_cases digit <;> simp [Layout.constraintChunks])
  · intro cycle
    obtain ⟨_, fetch⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) view.admitted.widths
      (view.trace data) cycle (fun chunk member =>
        chunks cycle chunk (by simp [Layout.constraintChunks, member]))
    exact ⟨_, fetch⟩

end BinaryJoltQed.Piop.Integer.Bridge

namespace BinaryJoltQed.Piop.Integer.Records.RecordPlacement

open Interactive Protocol
open Bridge.CertificateProofs (cycleEquiv cycle_digit)

variable {bundle : OracleBundle}

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- includes the padding reads. `pointer_identities_iff` supplies the one-hot entries.
/-- The digit chosen by each certificate read determines one cycle. An unused rank
has zero in every digit, so the selected cycle there is zero. -/
private theorem selected_cycle (view : Bridge.BridgeView bundle) (data : bundle.Data)
    (hot : view.pointer.OneHot view.live data) (rank : Fin (2 ^ view.logRecords)) :
    ∃ cycle, (view.live ≤ rank.val → cycle.val = 0) ∧ Bridge.PointsTo view data rank cycle := by
  choose selected padding entry using hot rank
  let encode := cycleEquiv view
  refine ⟨encode selected, ?_, ?_⟩
  · intro unused
    let zero : Fin (2 ^ view.logT) := ⟨0, Nat.two_pow_pos _⟩
    have digits : encode.symm zero = selected := by
      funext digit
      apply Fin.ext
      rw [padding digit unused]
      change ((cycleEquiv view).symm zero digit).val = 0
      rw [cycle_digit]
      simp [zero]
    exact congrArg Fin.val (encode.symm_apply_eq.mp digits).symm
  · intro cycle
    unfold Bridge.BridgeView.pointerIndicator Bridge.PointerLayout.indicator
    simp only [← cycle_digit (v := view) cycle, entry]
    change (∏ digit, if encode.symm cycle digit = selected digit then (1 : SparseField) else 0) = _
    by_cases equal : cycle = encode selected
    · simp [equal]
    · have different : encode.symm cycle ≠ selected :=
        fun same => equal (encode.symm_apply_eq.mp same)
      obtain ⟨digit, mismatch⟩ := Function.ne_iff.mp different
      rw [ite_eq_right equal]
      exact Finset.prod_eq_zero (Finset.mem_univ digit) (ite_eq_right mismatch)

/-- If the product has singleton support, every factor has singleton support.
To test a single digit, hold all other digits at the unique nonzero input. -/
private theorem factor_support {count : ℕ} {sizes : Fin count → ℕ}
    (entry : ∀ digit, Fin (sizes digit) → SparseField)
    (selected : ∀ digit, Fin (sizes digit))
    (support : ∀ digits : ∀ digit, Fin (sizes digit),
      (∏ digit, entry digit (digits digit)) ≠ 0 ↔ digits = selected)
    (digit : Fin count) (value : Fin (sizes digit)) :
    entry digit value ≠ 0 ↔ selected digit = value := by
  have nonzero := Finset.prod_ne_zero_iff.mp ((support selected).mpr rfl)
  constructor
  · intro active
    have same : Function.update selected digit value = selected := by
      apply (support _).mp
      apply Finset.prod_ne_zero_iff.mpr
      intro other member
      by_cases equal : other = digit
      · subst other
        rwa [Function.update_self]
      · rw [Function.update_of_ne equal]
        exact nonzero other member
    exact (congrFun same.symm digit).trans (Function.update_self ..)
  · rintro rfl
    exact nonzero digit (Finset.mem_univ _)

/-- The first cycle bit in a digit follows all the preceding widths. -/
private theorem preceding_widths (widths : List ℕ) (digit : Fin widths.length) :
    (widths.take digit.val).sum =
      ∑ earlier : Fin digit.val, widths.get (Fin.castLE digit.isLt.le earlier) := by
  have prefix_eq : widths.take digit.val = List.ofFn fun earlier : Fin digit.val =>
      widths.get (Fin.castLE digit.isLt.le earlier) := by
    apply List.ext_getElem
    · simp
    · intros
      simp
  rw [prefix_eq, List.sum_ofFn]

variable (placement : RecordPlacement)

/-- The restored entries of the sparse decoder are indexed in mixed radix.
The balanced widths partition the cycle bits from low to high. -/
private def encode_cycle (covers : placement.pointerWidths.sum = placement.logT) :
    (∀ digit : Fin placement.pointerWidths.length, Fin (2 ^ placement.pointerWidths[digit])) ≃
      Fin (2 ^ placement.logT) :=
  finPiFinEquiv.trans (finCongr (by
    rw [Finset.prod_pow_eq_pow_sum]
    have total : (∑ digit, placement.pointerWidths.get digit) = placement.logT := by
      rw [← List.sum_ofFn, List.ofFn_get, covers]
    exact congrArg (2 ^ ·) total))

/-- The inverse of the cycle encoding takes exactly the bits used by `PointsTo`. -/
private theorem decoded_digit (covers : placement.pointerWidths.sum = placement.logT)
    (cycle : Fin (2 ^ placement.logT)) (digit : Fin placement.pointerWidths.length) :
    ((placement.encode_cycle covers).symm cycle digit).val =
      cycle.val / 2 ^ (placement.pointerWidths.take digit.val).sum %
        2 ^ placement.pointerWidths[digit] := by
  rw [preceding_widths, ← Finset.prod_pow_eq_pow_sum]
  rfl

-- CHECK: crates/binary-jolt-arith/src/family/pointer.rs::Pointer::indicators omits digit zero.
-- `factor_support` recovers every other entry from the full product.
/-- A single nonzero cycle indicator determines every stored digit of the pointer. -/
private theorem points_of_support (covers : placement.pointerWidths.sum = placement.logT)
    (witness : placement.Witness) (rank : ℕ) (cycle : Fin (2 ^ placement.logT))
    (support : ∀ index, placement.pointerIndicator witness rank index ≠ 0 ↔ index = cycle) :
    placement.PointsTo witness rank cycle := by
  let encode := placement.encode_cycle covers
  let entry := fun (digit : Fin placement.pointerWidths.length)
      (value : Fin (2 ^ placement.pointerWidths[digit])) =>
    if value.val = 0 then
      1 + ∑ i ∈ Finset.range (2 ^ placement.pointerWidths[digit] - 1),
        boolField (placement.pointerBit witness rank digit (i + 1))
    else boolField (placement.pointerBit witness rank digit value)
  have product (digits : ∀ digit : Fin placement.pointerWidths.length,
      Fin (2 ^ placement.pointerWidths[digit])) :
      (∏ digit, entry digit (digits digit)) ≠ 0 ↔ digits = encode.symm cycle := by
    have formula (index : Fin (2 ^ placement.logT)) :
        placement.pointerIndicator witness rank index =
          ∏ digit, entry digit (encode.symm index digit) := by
      unfold pointerIndicator
      apply Finset.prod_congr rfl
      intro digit _
      simp only [entry, encode, decoded_digit]
    have normalized := formula (encode digits)
    rw [encode.symm_apply_apply] at normalized
    rw [← normalized, support]
    exact encode.eq_symm_apply.symm
  intro digit value positive bound
  have active := factor_support entry (encode.symm cycle) product digit ⟨value, bound⟩
  simp only [entry, encode, decoded_digit, Fin.ext_iff, ite_eq_right (Nat.ne_of_gt positive)]
    at active
  apply Bool.eq_iff_iff.mpr
  rw [decide_eq_true_eq, ← active]
  cases placement.pointerBit witness rank digit value <;> simp [boolField]

variable (read : bundle.Data → placement.Witness) (view : Bridge.BridgeView bundle)
  (same : placement.SameCommitment read view) (data : bundle.Data)

include same

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- uses the original placement. `committed_bridge` supplies the shared indicators and
-- `pointer_identities_iff` gives one-hot digits on live and reserved ranks.
/-- The sparse pointer at each rank selects a cycle, and at unused ranks it selects zero.
The argument applies to arbitrary committed bits. -/
theorem checked_pointer (covers : placement.pointerWidths.sum = placement.logT)
    (hot : view.pointer.OneHot view.live data) (rank : Fin (2 ^ view.logRecords)) :
    ∃ cycle, (view.live ≤ rank.val → cycle.val = 0) ∧
      placement.PointsTo (read data) rank.val cycle := by
  obtain ⟨selected, padding, points⟩ := selected_cycle view data hot rank
  let length := congrArg (fun n => (2 : ℕ) ^ n) same.traceLength
  let cycle := Fin.cast length selected
  refine ⟨cycle, padding, placement.points_of_support covers _ _ cycle ?_⟩
  intro index
  let query := Fin.cast length.symm index
  have indicator := same.indicators data rank query
  rw [points query, show Fin.ofNat (2 ^ placement.logT) query.val = index from
    Fin.ext (Nat.mod_eq_of_lt index.isLt)] at indicator
  have equal : query = selected ↔ index = cycle := by
    simp [query, cycle, Fin.ext_iff]
  rw [← indicator]
  simp [equal]

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared
-- checks both position chunks. `Bridge.selected_chunks` supplies the selected position.
/-- The two native position chunks select the same values over the opening and bit fields. -/
theorem checked_position (positions : PositionSelected (fieldTable (view.trace data))) :
    PositionSelected (boolTable (placement.native (read data))) := by
  have selected : PositionSelected (boolTable (view.trace data)) := by
    intro cycle
    obtain ⟨position, chunks⟩ := positions cycle
    refine ⟨position, fun value => ?_⟩
    constructor
    · apply (Tables.bitHom : ZMod 2 →+* SparseField).injective
      rw [← Tables.posTable_map, ← Tables.embed_eq_mapTable, Tables.map_indicator]
      exact (chunks value).1
    · apply (Tables.bitHom : ZMod 2 →+* SparseField).injective
      rw [← Tables.posTable_map, ← Tables.embed_eq_mapTable, Tables.map_indicator]
      exact (chunks value).2
  have transport (logT : ℕ) (trace : Fin (2 ^ logT) → Fin 256 → Bool)
      (length : logT = placement.logT) (equal : HEq trace (placement.native (read data)))
      (valid : PositionSelected (boolTable trace)) :
      PositionSelected (boolTable (placement.native (read data))) := by
    subst logT
    rwa [eq_of_heq equal] at valid
  exact transport _ _ same.traceLength (same.trace data) selected

end BinaryJoltQed.Piop.Integer.Records.RecordPlacement
