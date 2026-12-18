import BinaryJoltQed.Piop.Integer.Records.Proofs.Fetch
import BinaryJoltQed.Piop.Integer.Records.Statements

/-!
# Native claims on the decoded sparse oracle

A valid pointer selects one trace cycle for each live record. On that cycle the
bridge and the sparse oracle use the same register bits, scalar flags and position
indicators. The public correction for digit zero is part of both reads.

## Main definitions

`SparsePending.native?` and `RecordPlacement.sourceBit` are in `Records/Defs/Bridge.lean`.

## Main results

* `native_claim_iff` identifies each pending native claim with its sum over live records.
* `pending_claims_iff` partitions all the claims into native, advice and auxiliary claims.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open BinaryJoltQed.Protocol
open Interactive

/-- Reading one bit of a word assembled over the bit field gives its image in the
opening field. The bit index is within the word. -/
private theorem word_bit (bits : Fin 64 → ZMod 2) (bit : Fin 64) :
    boolField ((wordOf bits).getLsbD bit.val) = Tables.bitHom (bits bit) := by
  rw [wordOf, getLsbD_boolWord]
  generalize bits bit = value
  fin_cases value
  · exact (map_zero (Tables.bitHom : ZMod 2 →+* SparseField)).symm
  · exact (map_one (Tables.bitHom : ZMod 2 →+* SparseField)).symm

/-- The field table and the Boolean decoder both read zero outside the row. -/
private theorem column_bit {length : ℕ} (trace : Fin length → Fin 256 → Bool)
    (time : Fin length) (column : ℕ) :
    Tables.column (fun row index => (Tables.ofBool (trace row index) : SparseField)) time column =
      boolField (Layout.readColumn (trace time) column) := by
  unfold Tables.column Layout.readColumn Layout.width
  split <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::indicator_one_hot
-- restores zero with the sum of all seven stored indicators.
/-- A normalized digit uses the eight indicators in the low eight coordinates.
The remaining word coordinates have zero weight in the expansion. -/
private theorem position_bit {length : ℕ} (trace : Fin length → Fin 256 → Bool)
    (time : Fin length) (digit : Fin 2) (bit : Fin 64) :
    (if inside : bit.val < 8 then
      Tables.posTable (fun row index => (Tables.ofBool (trace row index) : SparseField))
        digit ⟨bit.val, inside⟩ time else 0) =
      let stored := fun column : Fin 7 =>
        boolField (Layout.readColumn (trace time) (Layout.posColumn digit column))
      if bit.val = 0 then 1 + ∑ column, stored column
      else if inside : bit.val - 1 < 7 then stored ⟨bit.val - 1, inside⟩ else 0 := by
  dsimp only
  by_cases zero : bit.val = 0
  · rw [dite_eq_left (by omega), Tables.posTable, Tables.restoredEntry,
      ite_eq_left zero, ite_eq_left zero,
      Finset.sum_Ico_eq_sum_range, show (2 : ℕ) ^ 3 - 1 = 7 from rfl,
      ← Fin.sum_univ_eq_sum_range]
    congr 1
    apply Finset.sum_congr rfl
    intro column _
    rw [column_bit]
    unfold Layout.posChunkStart Layout.posColumn
    congr 2
    omega
  · rw [ite_eq_right zero]
    by_cases inside : bit.val < 8
    · rw [dite_eq_left inside, Tables.posTable, Tables.restoredEntry, ite_eq_right zero,
        dite_eq_left (by omega), column_bit]
      unfold Layout.posChunkStart Layout.posColumn
      congr 2
      change 66 + 7 * digit.val + bit.val - 1 = 66 + 7 * digit.val + (bit.val - 1)
      omega
    · rw [dite_eq_right inside, dite_eq_right (by omega)]

variable (placement : RecordPlacement) {bundle : OracleBundle}
  (read : bundle.Data → placement.Witness) (context : Bridge.BridgeView bundle)
  (same : placement.SameCommitment read context) (data : bundle.Data)

include same in
-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim
-- reads the register operands and the sum of the old destination and the increment.
/-- Every native endpoint reads the same Boolean trace as the sparse decoder.
The two excluded sources serve membership and have no sparse endpoint. -/
private theorem source_at (source : BridgeSource) (notAdvice : source ≠ .advice)
    (notImmediate : source ≠ .imm) (bit : Fin 64) (cycle : Fin (2 ^ context.logT)) :
    context.nativeSource source.sourceId data bit cycle =
      placement.sourceBit (read data) source bit (Fin.ofNat _ cycle.val) := by
  have decode (logT : ℕ) (widths : Layout.ChunkWidths)
      (trace : Fin (2 ^ logT) → Fin 256 → Bool)
      (rows : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
      (lengthEq : logT = placement.logT) (widthsEq : widths = placement.widths)
      (traceEq : HEq trace (placement.native (read data))) (rowsEq : HEq rows placement.publicRows)
      (time : Fin (2 ^ logT)) :
      let bits := fun row index => (Tables.ofBool (trace row index) : SparseField)
      (match source with
        | .rs1 => Tables.rs1 widths bits rows bit time
        | .rs2 => Tables.rs2 widths bits rows bit time
        | .rdOut => Tables.rdPre widths bits rows bit time + Tables.incTable bits bit time
        | .flag .zeroDivisor => Tables.sbTable bits time
        | .flag .overflow => Tables.column bits time Layout.jalrLowBitColumn
        | .flag .keysDiffer => Tables.column bits time Layout.keysDifferColumn
        | .positionOneHot digit =>
          if inside : bit.val < 8 then Tables.posTable bits digit ⟨bit.val, inside⟩ time else 0
        | .advice | .imm => 0) =
        placement.sourceBit (read data) source bit (Fin.ofNat _ time.val) := by
    subst logT widths
    rw [eq_of_heq traceEq, eq_of_heq rowsEq,
      show Fin.ofNat (2 ^ placement.logT) time.val = time from Fin.ext (Nat.mod_eq_of_lt time.isLt)]
    rcases source with _ | _ | _ | (_ | _ | _) | digit | _ | _
    · simp only [RecordPlacement.sourceBit, laneBase, word_bit, Tables.embed_eq_mapTable,
        Tables.rs1_map]
    · simp only [RecordPlacement.sourceBit, laneBase, word_bit, Tables.embed_eq_mapTable,
        Tables.rs2_map]
    · simp only [RecordPlacement.sourceBit, RecordPlacement.rdOut, word_bit,
        Tables.embed_eq_mapTable, Tables.rdPre_map, Tables.incTable_map, map_add]
    · exact column_bit _ _ Layout.shouldBranchColumn
    · exact column_bit _ _ Layout.jalrLowBitColumn
    · exact column_bit _ _ Layout.keysDifferColumn
    · exact position_bit _ _ digit bit
    · exact (notAdvice rfl).elim
    · exact (notImmediate rfl).elim
  have equality := decode _ _ _ _ same.traceLength same.widths (same.trace data) same.publicRows cycle
  rcases source with _ | _ | _ | (_ | _ | _) | digit | _ | _ <;> first | contradiction | exact equality

include same in
-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses each live pointer in the gathers. `reads_bridge` supplies its indicator equality.
/-- A product of pointer indicators supported on one cycle selects the bit at that cycle.
Only live records have such a pointer. -/
private theorem selected_source (source : BridgeSource) (notAdvice : source ≠ .advice)
    (notImmediate : source ≠ .imm) (opcode : MOpcode) (index : ℕ) (bit : Fin 64)
    (indicator : ∀ cycle,
      context.pointerIndicator data (Fin.ofNat _ (placement.recordRanks opcode index).1) cycle =
        boolField (decide ((placement.pointer (read data) opcode index).val = cycle.val))) :
    context.recordBit source.sourceId data (Fin.ofNat _ (placement.recordRanks opcode index).1) bit =
      placement.sourceBit (read data) source bit (placement.pointer (read data) opcode index) := by
  let pointer := placement.pointer (read data) opcode index
  have size : 2 ^ placement.logT = 2 ^ context.logT := by rw [same.traceLength]
  let cycle := Fin.cast size pointer
  rw [Bridge.BridgeView.recordBit, Finset.sum_eq_single_of_mem cycle (Finset.mem_univ _)]
  · rw [indicator, show cycle.val = (placement.pointer (read data) opcode index).val from rfl,
      source_at placement read context same data source notAdvice notImmediate bit cycle,
      show Fin.ofNat (2 ^ placement.logT) cycle.val = pointer from
        Fin.ext (Nat.mod_eq_of_lt pointer.isLt)]
    simp [boolField, pointer]
  · intro other _ different
    have mismatch : (placement.pointer (read data) opcode index).val ≠ other.val :=
      fun equal => different (Fin.ext equal.symm)
    rw [indicator]
    simp [mismatch, boolField]

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse
-- checks that scalar weights vanish away from bit zero. `bridge_registration_iff`
-- obtains this support from the exponent leaves and hosted reports.
/-- The sparse oracle reads the selected native source. A flag is stored at bit
zero in the sparse oracle and repeated across the word in a gather. Scalar support
makes these two conventions agree after weighting. -/
private theorem decoded_claim_iff (witness : placement.Witness) (payload : ℕ → Bool)
    (claim : SparsePending) (endpoint : NativeEndpoint) (native : claim.native? = some endpoint)
    (fits : endpoint.Fits placement) :
    endpoint.source ≠ .advice ∧ endpoint.source ≠ .imm ∧
    (claim.Holds (placement.sparseOracle witness payload) ↔
      endpoint.value = ∑ index ∈ Finset.range endpoint.records, ∑ bit,
        endpoint.weight index bit * placement.sourceBit witness endpoint.source bit
          (placement.pointer witness endpoint.opcode index)) := by
  cases claim with
  | auxiliary => contradiction
  | linear opcode column records weight value =>
    rcases column with (_ | _ | _ | _) | flag | digit <;>
      simp [SparsePending.native?] at native <;> subst endpoint <;>
      refine ⟨by simp, by simp, ?_⟩
    · rfl
    · rfl
    · rfl
    · rw [SparsePending.Holds]
      apply iff_of_eq
      apply congrArg (value = ·)
      refine Finset.sum_congr rfl fun index live => Finset.sum_congr rfl fun bit _ => ?_
      by_cases zero : bit.val = 0
      · rw [SparseOracle.bit, ite_eq_left zero]
        cases flag <;> rfl
      · have vanishes : weight index bit = 0 :=
          fits.2.2 flag rfl index (Finset.mem_range.mp live) bit zero
        simp only [vanishes, zero_mul]
    · rfl

include same in
-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- preserves the claim value when it changes coordinates. `reads_bridge` supplies the
-- pointer indicators and `bridge_registration_iff` establishes the endpoint support.
/-- A native claim holds on the sparse oracle exactly when the weighted reads at its
live ranks give the claimed value. The trace comparison identifies the native columns,
and the pointer products select the same cycle as the decoder. -/
theorem native_claim_iff (payload : ℕ → Bool) (claim : SparsePending) (endpoint : NativeEndpoint)
    (native : claim.native? = some endpoint) (fits : endpoint.Fits placement)
    (indicators : ∀ opcode index, index < placement.counts opcode → ∀ cycle,
      context.pointerIndicator data (Fin.ofNat _ (placement.recordRanks opcode index).1) cycle =
        boolField (decide ((placement.pointer (read data) opcode index).val = cycle.val))) :
    claim.Holds (placement.sparseOracle (read data) payload) ↔
      endpoint.value = ∑ index ∈ Finset.range endpoint.records, ∑ bit,
        endpoint.weight index bit * context.recordBit endpoint.source.sourceId data
          (Fin.ofNat _ (placement.recordRanks endpoint.opcode index).1) bit := by
  obtain ⟨notAdvice, notImmediate, decoded⟩ :=
    decoded_claim_iff placement (read data) payload claim endpoint native fits
  rw [decoded]
  apply iff_of_eq
  apply congrArg (endpoint.value = ·)
  refine Finset.sum_congr rfl fun index live => Finset.sum_congr rfl fun bit _ => ?_
  have bound := (Finset.mem_range.mp live).trans_eq fits.2.1
  rw [selected_source placement read context same data endpoint.source notAdvice notImmediate
    endpoint.opcode index bit (indicators _ _ bound)]

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse
-- retains the advice claims separately from the native gathers. `native_claim_iff`
-- and the live tile reindexing in `bridge_registration_iff` supply the transfer.
/-- The native claims and the two kinds of direct openings account for all pending
claims. Each occurrence of a native endpoint has its own index in the list. -/
theorem pending_claims_iff (oracle : SparseOracle) (pending : List SparsePending)
    (holds : NativeEndpoint → Prop)
    (transfer : ∀ claim ∈ pending, ∀ endpoint, claim.native? = some endpoint →
      (claim.Holds oracle ↔ holds endpoint)) :
    (∀ claim ∈ pending, claim.Holds oracle) ↔
      (∀ index, holds ((SparsePending.nativeEndpoints pending).get index)) ∧
      (∀ claim ∈ SparsePending.adviceClaims pending, claim.Holds oracle) ∧
      (∀ claim ∈ SparsePending.auxiliaryClaims pending, claim.Holds oracle) := by
  constructor
  · intro all
    refine ⟨?_, fun claim mem => all claim (List.mem_filter.mp mem).1,
      fun claim mem => all claim (List.mem_filter.mp mem).1⟩
    intro index
    obtain ⟨claim, mem, native⟩ :=
      List.mem_filterMap.mp ((SparsePending.nativeEndpoints pending).get_mem index)
    exact (transfer claim mem _ native).mp (all claim mem)
  · rintro ⟨native, advice, auxiliary⟩ claim mem
    cases found : claim.native? with
    | some endpoint =>
      have member : endpoint ∈ SparsePending.nativeEndpoints pending :=
        List.mem_filterMap.mpr ⟨claim, mem, found⟩
      obtain ⟨index, rfl⟩ := List.mem_iff_get.mp member
      exact (transfer claim mem _ found).mpr (native index)
    | none =>
      cases claim with
      | auxiliary => exact auxiliary _ (List.mem_filter.mpr ⟨mem, rfl⟩)
      | linear opcode column records weight value =>
        rcases column with (_ | _ | _ | _) | flag | digit <;>
          simp [SparsePending.native?] at found
        exact advice _ (List.mem_filter.mpr ⟨mem, rfl⟩)

end BinaryJoltQed.Piop.Integer.Records
