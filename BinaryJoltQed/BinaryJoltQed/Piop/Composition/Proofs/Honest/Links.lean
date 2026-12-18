import BinaryJoltQed.Constraints.Run.Proofs.Router
import BinaryJoltQed.Piop.Composition.Defs.Links
import BinaryJoltQed.Piop.Integer.Records.Proofs.Fetch
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements
import BinaryJoltQed.Protocol.Routes.Correct.Sources

/-!
# The straddle links on honest records

Each decoded row selects one Boolean cycle. At that cycle the machine equations give its
kind, relative address and value. Inactive rows have no selector and contribute zero.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Protocol Rv64i Verifier.Transcript Reduce.Ports
open private Integer.Records.rowVariant_eq from BinaryJoltQed.Piop.Integer.Records.Proofs.Fetch
open private live_kind from BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs

variable {admitted : Verifier.Admitted} {geometry : PortGeometry}
  {bundle : OracleBundle} (native : Memory.Bytecode.NativeConfiguration admitted)
  (trace : BitTable admitted) (records : List StraddleRecord)

/-- A single selected bytecode address gives the same variant in the field and the decoder. -/
theorem variant_fetch (selected : BytecodeRowSelected admitted.widths (fieldTable trace))
    (j : Fin (2 ^ admitted.logT)) (tag : Option Bytecode.Variant → F128) :
    Tables.fetch admitted.widths (fieldTable trace)
      (fun k => tag (Memory.Bytecode.rowVariant native k)) j =
      tag (Constraints.Run.laneRow native.configuration trace admitted.widths native.pub j).variant := by
  obtain ⟨row, fetch⟩ := selected j
  have fetchBit (column : Fin (2 ^ admitted.logKBytecode) → ZMod 2) :
      Tables.fetch admitted.widths (boolTable trace) column j = column row := by
    apply (Tables.bitHom : ZMod 2 →+* F128).injective
    rw [← Tables.fetch_map, ← Tables.embed_eq_mapTable]
    exact fetch _
  have flags : (fun q => decide (Tables.variant admitted.widths (boolTable trace)
      native.pub q j = 1)) = native.pub.variant row := by
    funext q
    rw [Tables.variant, fetchBit]
    cases native.pub.variant row q <;> decide
  rw [fetch, Integer.Records.rowVariant_eq]
  simp only [Constraints.Run.laneRow, Protocol.selected, flags, Protocol.Configured.variantAt]

/-- The opening of the destination before the cycle lifts the same register word. -/
private theorem destination_lift (j : Fin (2 ^ admitted.logT)) (point : Fin 6 → F128) :
    EvalContext.mleAt point (fun i => Tables.rdPre admitted.widths (fieldTable trace)
      native.pub i j) = wordLift point
        (Constraints.Run.laneBase records trace admitted.widths native.pub j).rdPreValue := by
  have embed : fieldTable trace = Tables.mapTable Tables.bitHom (boolTable trace) :=
    Tables.embed_eq_mapTable _
  unfold EvalContext.mleAt wordLift Protocol.lift
  refine Finset.sum_congr rfl fun i _ => congrArg (_ * ·) ?_
  simp only [embed, Tables.rdPre_map]
  let f := fun i => Tables.rdPre admitted.widths (boolTable trace) native.pub i j
  change Tables.bitHom (f i) = (Tables.ofBool ((wordOf f).getLsbD i.val) : F128)
  rw [← Tables.map_ofBool (Tables.bitHom : ZMod 2 →+* F128), Routes.ofBool_getLsbD_wordOf]

/-- The native increment is the lift of columns zero through sixty-three. -/
private theorem increment_lift (j : Fin (2 ^ admitted.logT)) (point : Fin 6 → F128) :
    EvalContext.mleAt point (fun i => Tables.incTable (fieldTable trace) i j) =
      wordLift point (laneParts trace admitted.widths j).inc := by
  unfold EvalContext.mleAt wordLift Protocol.lift
  refine Finset.sum_congr rfl fun i _ => congrArg (_ * ·) ?_
  have inside : Layout.incColumn i < 256 := by
    change i.val < 256
    omega
  simp only [laneParts, getLsbD_boolWord, Tables.incTable, Tables.column, Layout.readColumn,
    Layout.width, dite_eq_left inside]
  erw [dite_eq_left inside]
  rfl

/-- A crossing address combines the RAM word index and the low position digit. -/
private theorem relative_address (j : Fin (2 ^ admitted.logT)) (point : Fin 6 → F128) :
    addressValue admitted.widths point (trace j) =
      wordLift point (BitVec.ofNat 64 (8 * (laneParts trace admitted.widths j).ramIndex.toNat +
        (laneParts trace admitted.widths j).pos.toNat % 8)) := by
  rw [Constraints.Run.Routing.offset_eq]
  unfold addressValue
  congr 1
  apply BitVec.eq_of_toNat_eq
  simp only [laneParts, BitVec.toNat_ofNat, posDigit]
  rw [Nat.add_mod, Nat.mul_mod, Nat.add_mod (8 * (_ % _)), Nat.mul_mod 8 (_ % _),
    Nat.mod_mod]

/-- A committed load omits its unused source, leaving every machine agreement intact. -/
private theorem original_agreement {K : ℕ} {cfg : Bytecode.Configuration} {state : State K}
    {row : Bytecode.BytecodeRow} {base : Bytecode.BaseWords} {parts : Bytecode.SourceParts}
    {record : StraddleRecord} (good : record.committed.Agrees cfg state row base parts) :
    record.Agrees cfg state row base parts := by
  unfold StraddleRecord.committed at good
  split at good
  · exact good
  · rename_i load
    exact ⟨good.kind, good.baseWord, good.offset, good.inside, good.oldLow, good.oldHigh,
      fun store => (load store).elim, good.result⟩

/-- Each record in the original list agrees with its row after the family permutation. -/
theorem record_agrees (valid : Constraints.Run.StraddleRecordsHold native.configuration
    admitted.widths (fieldTable trace) records native.pub)
    (r : StraddleRecord) (present : r.committed ∈ records) :
    ∃ hj : r.cycle < 2 ^ admitted.logT,
      let j : Fin (2 ^ admitted.logT) := ⟨r.cycle, hj⟩
      r.Agrees native.configuration
        (Constraints.Run.tableState records trace admitted.widths native.pub j)
        (Constraints.Run.laneRow native.configuration trace admitted.widths native.pub j)
        (Constraints.Run.laneBase records trace admitted.widths native.pub j)
        (laneParts trace admitted.widths j) := by
  obtain ⟨bound, bits, embed, cycle⟩ := valid
  have same : bits = trace := Constraints.Run.embedded_unique embed (fun _ _ => rfl)
  subst bits
  have time : r.committed.cycle = r.cycle := by
    unfold StraddleRecord.committed
    split <;> rfl
  have within := bound _ present
  rw [time] at within
  exact ⟨within, original_agreement ((cycle ⟨r.cycle, within⟩).agrees _
    (List.mem_filter.mpr ⟨present, beq_iff_eq.mpr time⟩))⟩

/-- At the selected cycle all three entries of a decoded link key equal the native entries. -/
private theorem key_at_cycle (selected : BytecodeRowSelected admitted.widths (fieldTable trace))
    (valid : Constraints.Run.StraddleRecordsHold native.configuration admitted.widths
      (fieldTable trace) records native.pub)
    {family : StraddleFamily} {row : RecordRow family (geometry.shape family)}
    {r : StraddleRecord} (decoded : Decodes (pointerReads geometry family) row r)
    (member : r.committed ∈ records) (j : Fin (2 ^ admitted.logT)) (time : j.val = r.cycle)
    (point : Fin 6 → F128) (alpha : Straddle.LinkCoefficients) :
    let key := recordKey (pointerReads geometry family) point row
    alpha.kind * key.1 + alpha.address * key.2.1 + alpha.value * key.2.2 =
      Straddle.linkValue family alpha
        (Tables.fetch admitted.widths (fieldTable trace) (Memory.Bytecode.straddleRowTable native) j)
        (addressValue admitted.widths point (trace j))
        (EvalContext.mleAt point fun i => Tables.rdPre admitted.widths (fieldTable trace)
          native.pub i j)
        (EvalContext.mleAt point fun i => Tables.incTable (fieldTable trace) i j) := by
  obtain ⟨bound, agree⟩ := record_agrees native trace records valid r member
  have same : (⟨r.cycle, bound⟩ : Fin (2 ^ admitted.logT)) = j := Fin.ext time.symm
  dsimp only at agree
  rw [same] at agree
  have tag := variant_fetch native trace selected j
    (Memory.Bytecode.straddleTag native.configuration)
  have code : Tables.fetch admitted.widths (fieldTable trace)
      (Memory.Bytecode.straddleRowTable native) j = kindCode r.kind := by
    refine tag.trans ?_
    unfold Memory.Bytecode.straddleTag
    have kind := agree.kind
    unfold Bytecode.BytecodeRow.accessKind at kind
    rw [kind]
  dsimp only
  rw [record_key_of_decodes _ _ _ _ _ _ decoded, Straddle.linkValue, code,
    destination_lift native trace records, increment_lift, relative_address, ← agree.baseWord,
    ← agree.offset]
  have which := live_kind decoded
  cases family with
  | load =>
    have result := agree.result which
    simp only [StraddleFamily.store, reduceCtorEq, ↓reduceIte, result, wordLift_xor,
      Straddle.loadIncrement]
  | store =>
    have source := agree.source which
    simp only [↓reduceIte, source, Straddle.loadIncrement, add_zero]

/-- At a Boolean cycle the pointer product is exactly the indicator of the named cycle. -/
theorem cycle_product_at {family : StraddleFamily} {row : RecordRow family (geometry.shape family)}
    {r : StraddleRecord} (decoded : Decodes (pointerReads geometry family) row r)
    {n : ℕ} (time : geometry.logCycles = n) (j : Fin (2 ^ n)) :
    cycleProduct (pointerReads geometry family) (indexPoint geometry.logCycles j.val) row =
      if j.val = r.cycle then 1 else 0 := by
  subst n
  rw [(pointer_reads_of_decodes _ _ _ _ _ decoded).1]
  simp only [equalityWeight, indexPoint, Protocol.eq_bits, Fin.ext_iff,
    Nat.mod_eq_of_lt j.isLt, Nat.mod_eq_of_lt decoded.cycleBound]

/-- All active slots decode to records of this execution, with exactly its committed fields. -/
def PortRecords (tables : PortTables geometry) (records : List StraddleRecord) : Prop :=
  ∀ family ∈ occupiedFamilies geometry,
    ∃ decoded, TableDecodes (pointerReads geometry family) (tables family) decoded ∧
      ∀ slot r, decoded slot = some r → r.committed ∈ records

/-- Reordering the link sum by record leaves just one nonzero cycle for each live slot. -/
theorem honest_links (geometry : PortGeometry) (time : geometry.logCycles = admitted.logT)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List StraddleRecord)
    (tables : bundle.Data → PortTables geometry) (input : Router.Cycles.Input admitted)
    (advice : Bool) (data : bundle.Data)
    (selected : BytecodeRowSelected admitted.widths (fieldTable (trace data)))
    (valid : Constraints.Run.StraddleRecordsHold native.configuration admitted.widths
      (fieldTable (trace data)) (records data) native.pub)
    (ports : PortRecords (tables data) (records data)) :
    (nativeRouter (bundle := bundle) geometry native trace records tables input advice).familyHolds
      () data := by
  intro family occupied linked
  obtain ⟨decoded, table, present⟩ := ports family occupied
  have kind : (if family = .load then Straddle.Family.load else .store) = family := by
    cases family <;> rfl
  simp only [linkTarget, kind, Finset.sum_mul]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun slot _ => ?_
  specialize table slot
  cases atSlot : decoded slot with
  | none =>
    rw [atSlot] at table
    simp [recordKey, RecordRow.selectorSum, RecordRow.flagValue, table.1, bitValue]
  | some r =>
    rw [atSlot] at table
    have bound : r.cycle < 2 ^ admitted.logT := time ▸ table.cycleBound
    let cycle : Fin (2 ^ admitted.logT) := ⟨r.cycle, bound⟩
    rw [Finset.sum_eq_single cycle]
    · rw [selector_live table, cycle_product_at table time, ite_eq_left (show cycle.val = r.cycle from rfl),
        mul_one, mul_one]
      exact congrArg (_ * ·) (key_at_cycle native (trace data) (records data) selected valid
        table (present slot r atSlot) cycle rfl _ _)
    · intro j _ other
      have different : j.val ≠ r.cycle := fun h => other (Fin.ext h)
      rw [cycle_product_at table time, ite_eq_right different, mul_zero, zero_mul]
    · simp

end BinaryJoltQed.Piop.Composition
