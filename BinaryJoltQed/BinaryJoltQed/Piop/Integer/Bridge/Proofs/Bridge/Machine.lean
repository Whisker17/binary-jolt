import BinaryJoltQed.Piop.Integer.Bridge.EndpointStatements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate
import BinaryJoltQed.Piop.Integer.Records.Proofs.Records
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Geometry
import BinaryJoltQed.Protocol.Constraints.Bitness
import BinaryJoltQed.Protocol.Constraints.RowEncoding

/-!
# From the integer placement to the configured machine

One-hot pointers and parity coverage give a live record for every active row. The class
equations then force the destination word of that row.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.MachineProofs

open Interactive Verifier.Transcript Records Protocol Protocol.Tables

variable {O : OracleBundle} {view : BridgeView O} {data : O.Data}

/-- The selected digits encode a unique cycle in mixed radix. -/
private lemma selectedCycle (hot : view.pointer.OneHot view.live data)
    (slot : Fin (2 ^ view.logRecords)) : ∃ cycle, PointsTo view data slot cycle := by
  choose digit _ hdigit using hot slot
  let e := CertificateProofs.cycleEquiv view
  refine ⟨e digit, fun index => ?_⟩
  have chunk := CertificateProofs.cycle_digit (v := view) index
  unfold BridgeView.pointerIndicator PointerLayout.indicator
  simp only [← chunk, hdigit]
  change (∏ d, if e.symm index d = digit d then (1 : F128) else 0) = _
  by_cases h : index = e digit
  · simp [h]
  · have hne : ¬ ∀ d, e.symm index d = digit d :=
      fun hall => h (e.symm_apply_eq.mp (funext hall))
    obtain ⟨d, hd⟩ := not_forall.mp hne
    rw [ite_eq_right h]
    exact Finset.prod_eq_zero (Finset.mem_univ d) (ite_eq_right hd)

/-- Pullback along a one-hot pointer evaluates the source at the selected cycle. -/
private lemma recordBit_eq {slot : Fin (2 ^ view.logRecords)} {cycle : Fin (2 ^ view.logT)}
    (h : PointsTo view data slot cycle) (source : SourceId) (bit : Fin 64) :
    view.recordBit source data slot bit = view.nativeSource source data bit cycle := by
  unfold PointsTo at h
  simp [BridgeView.recordBit, h]

/-- The parity sum at an active cycle has a nonzero summand. -/
private lemma covered (hot : view.pointer.OneHot view.live data)
    (coverage : ParityCoverage view data) : ActiveRowsCovered view data := by
  intro cycle active
  have h : liveCountTable view data cycle ≠ 0 := by
    simpa [BridgeView.otherCountTable, active] using
      (show liveCountTable view data cycle + view.otherCountTable data cycle ≠ 0 from
        (coverage cycle).trans_ne (active.trans_ne one_ne_zero))
  obtain ⟨slot, _, hs⟩ := Finset.exists_ne_zero_of_sum_ne_zero h
  split at hs
  · rename_i live
    obtain ⟨chosen, pointed⟩ := selectedCycle hot slot
    rw [pointed cycle] at hs
    split at hs
    · subst chosen
      exact ⟨slot, live, pointed⟩
    · contradiction
  · contradiction

/-- Each live slot lies in one of the tiles of the common placement. -/
private lemma placed {slot : Fin (2 ^ view.logRecords)} (live : slot.val < view.live) :
    ∃ op i, view.registration.placement.recordAt slot = some (op, i) := by
  rw [view.live_eq] at live
  obtain ⟨tile, ht, h⟩ := (view.registration.placement.packed slot).mp live
  obtain ⟨t, he⟩ := Option.isSome_iff_exists.mp ((List.find?_isSome
    (p := fun t : SharedTile => decide (t.offset ≤ slot.val ∧ slot.val < t.offset + 2 ^ t.logSize))).mpr
    ⟨tile, ht, decide_eq_true h⟩)
  rw [RecordPlacement.recordAt, he]
  exact ⟨_, _, rfl⟩

/-- A singleton test recovers the selected address from the fetch functional. -/
private lemma selectedAddress {cycle : Fin (2 ^ view.logT)}
    {index : Fin (2 ^ view.admitted.logKBytecode)}
    (hf : ∀ f, fetch view.admitted.widths (fieldTable (view.trace data)) f cycle = f index) :
    bcRa view.admitted.widths (fieldTable (view.trace data)) index cycle = 1 := by
  simpa [fetch] using hf (fun i => if i = index then 1 else 0)

/-- The same row is selected when the fetch is evaluated in the prime field. -/
private lemma fetch_prime {cycle : Fin (2 ^ view.logT)}
    {index : Fin (2 ^ view.admitted.logKBytecode)}
    (hf : ∀ f, fetch view.admitted.widths (fieldTable (view.trace data)) f cycle = f index)
    (f : Fin (2 ^ view.admitted.logKBytecode) → ZMod 2) :
    fetch view.admitted.widths (boolTable (view.trace data)) f cycle = f index := by
  apply (bitHom : ZMod 2 →+* F128).injective
  rw [← fetch_map, ← embed_eq_mapTable]
  exact hf _

/-- The first nonempty value of a singleton-supported list map is its value there. -/
private lemma singleton_find {α β : Type} [DecidableEq α] {a : α} (b : β)
    (l : List α) (h : a ∈ l) :
    l.findSome? (fun x => if x = a then some b else none) = some b := by
  induction l with
  | nil => contradiction
  | cons x xs ih =>
    by_cases hx : x = a
    · simp [hx]
    · simp [hx, ih ((List.mem_cons.mp h).resolve_left (Ne.symm hx))]

/-- The fetched advice indicator and the decoded selector agree, and advice never stores. -/
private lemma advice_iff (selected : BytecodeSelected view data) (cycle : Fin (2 ^ view.logT)) :
    (view.adviceTable data cycle = 1 ↔ (view.fetchedRow data cycle).variant = some .ADVICE) ∧
    ((view.fetchedRow data cycle).variant = some .ADVICE →
      store view.admitted.widths (boolTable (view.trace data)) view.bytecode.pub cycle = 0) := by
  obtain ⟨k, hf⟩ := selected cycle
  have hprime := fetch_prime (view := view) (data := data) hf
  simp only [BridgeView.adviceTable, hf, Memory.Bytecode.adviceRowTable,
    Memory.Bytecode.rowVariant, BridgeView.fetchedRow, Constraints.Run.laneRow, variant, store,
    hprime]
  cases valid : view.bytecode.pub.valid k with
  | false =>
    have h := (view.bytecode.encoded.invalid k valid).1
    change ∀ q, view.bytecode.pub.variant k q = false at h
    have none' : (List.finRange 64).findSome? (fun _ => (none : Option Bytecode.Variant)) = none := by
      generalize List.finRange 64 = l
      induction l <;> simp_all only [List.findSome?_nil, List.findSome?_cons]
    have noSel : (List.finRange 64).find? (fun _ => false) = none := by
      simp [List.find?_eq_none]
    simp [h, ofBool, Protocol.selected, none', noSel]
  | true =>
    obtain ⟨q, v, hv, hq, _, _, _, _, hs, _⟩ := view.bytecode.encoded.kinds k valid
    change ∀ i, view.bytecode.pub.variant k i = decide (i = q) at hq
    change view.bytecode.pub.store k = Configured.isStore view.bytecode.configuration v at hs
    have hfind (i : Fin (2 ^ 6)) :
        (if view.bytecode.pub.variant k i then Configured.variantAt view.bytecode.configuration i.val
          else none) = if i = q then some v else none := by
      by_cases he : i = q <;> simp [he, hq, hv]
    have hsel (i : Fin (2 ^ 6)) :
        (ofBool (view.bytecode.pub.variant k i) : ZMod 2) = if i = q then 1 else 0 := by
      simp [hq, ofBool]
    unfold Configured.variantAt at hv
    simp only [hfind, singleton_find v _ (List.mem_finRange q), hsel,
      selected_indicator, Option.bind_some, hv, hs, Option.some.injEq]
    simp [ofBool]
    intro he
    subst v
    rw [Configured.isStore, Bytecode.Variant.lineFor_eq_withFlags]
    cases view.bytecode.configuration.zicclsm <;> cases view.bytecode.configuration.ap <;> decide

/-- Packing a word into the field preserves every coefficient below 64. -/
private lemma packed_bit (w : BitVec 64) (i : Fin 64) :
    (∑ b : Fin 64, bitPacking b * (wordBit w b : F128)).toBitVec.getLsbD i = w.getLsbD i := by
  suffices h : ∀ s : Finset (Fin 64),
      (∑ b ∈ s, bitPacking b * (wordBit w b : F128)).toBitVec.getLsbD i =
        if i ∈ s then w.getLsbD i else false by simpa using h Finset.univ
  intro s
  induction s using Finset.induction_on with
  | empty => simp
  | @insert b s hb ih =>
    have hi : i.val < 128 := by omega
    rw [Finset.sum_insert hb, BF128Ghash.toBitVec_add, BitVec.getLsbD_xor, ih]
    have hbit : (bitPacking b).toBitVec.getLsbD i = decide (i = b) := by
      rw [bitPacking, rawField, BF128Ghash.toBitVec_ofBitVec, BitVec.getLsbD_ofNat, Nat.testBit_two_pow]
      simp [hi, Fin.val_inj, eq_comm]
    simp only [wordBit, ofBool]
    by_cases e : i = b
    · subst b
      cases w.getLsbD i <;> simp only [Bool.false_eq_true, ↓reduceIte,
        mul_one, mul_zero, BF128Ghash.toBitVec_zero, hbit] <;> simp [hb]
    · cases w.getLsbD b <;> simp only [Bool.false_eq_true, ↓reduceIte,
        mul_one, mul_zero, BF128Ghash.toBitVec_zero, hbit] <;> simp [e]

/-- The mode decoder inverts the class code packed by membership. -/
private lemma mode_packed (op : MOpcode) (w : BitVec 64)
    (h : ∑ b : Fin 64, bitPacking b * (wordBit w b : F128) = rawField op.index.val) :
    Constraints.Run.modeOfCode w = some (.mul op) := by
  have hw : w = BitVec.ofNat 64 op.index.val := by
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have hbit := packed_bit w ⟨i, hi⟩
    rw [h, rawField, BF128Ghash.toBitVec_ofBitVec] at hbit
    simpa only [BitVec.getLsbD_ofNat, hi, show i < 128 by omega, decide_true, Bool.true_and] using hbit.symm
  rw [hw]
  rcases op with op | op <;> cases op <;> rfl

/-- Every live pointer decodes to a row of the registered opcode. -/
theorem active_rows_of_bridge : ActiveRowsOfBridge := by
  intro O view data selected hot parity membership
  refine ⟨covered hot parity, ?_⟩
  intro slot live
  obtain ⟨cycle, points⟩ := selectedCycle hot slot
  obtain ⟨index, hf⟩ := selected cycle
  obtain ⟨op, localIndex, placement⟩ := placed (view := view) live
  have native (source : Fin view.sourceCount) (bit : Fin 64) :
      view.virtualSource source data slot bit =
        view.nativeSource (view.registration.source source) data bit cycle :=
    recordBit_eq points _ _
  obtain ⟨hadvice, himm⟩ := membership slot live
  rw [native, view.registration.advice_eq] at hadvice
  have hvar := (advice_iff selected cycle).1.mp hadvice
  refine ⟨cycle, index, op, localIndex, points, placement,
    selectedAddress (view := view) (data := data) hf, hvar, ?_, native⟩
  simp only [native, view.registration.imm_eq, BridgeView.nativeSource, imm, hf,
    Registration.recordCode, placement] at himm
  simp only [BridgeView.fetchedRow, Constraints.Run.laneRow] at hvar ⊢
  rw [ite_eq_left hvar]
  simp only [imm, fetch_prime (view := view) (data := data) hf, wordOf_wordBit]
  exact mode_packed op _ himm

/-- Testing an embedded prime-field value against one commutes with the embedding. -/
private lemma decide_bit (x : ZMod 2) :
    decide ((bitHom x : F128) = 1) = decide (x = 1) := by
  have h : (bitHom x : F128) = 1 ↔ x = 1 :=
    ⟨fun e => (bitHom : ZMod 2 →+* F128).injective (e.trans (map_one _).symm),
      fun e => e ▸ map_one _⟩
  exact decide_eq_decide.mpr h

/-- The machine reads the same two operands and post-increment destination on an advice row. -/
private lemma words {slot : Fin (2 ^ view.logRecords)} {cycle : Fin (2 ^ view.logT)}
    (points : PointsTo view data slot cycle)
    (hs : store view.admitted.widths (boolTable (view.trace data)) view.bytecode.pub cycle = 0) :
    let base := Constraints.Run.laneBase (view.straddles data) (view.trace data)
      view.admitted.widths view.bytecode.pub cycle
    view.recordWord .rs1 data slot = base.rs1Value ∧
    view.recordWord .rs2 data slot = base.rs2Value ∧
    view.recordWord .rdOut data slot = base.rdWriteValue := by
  have embed : fieldTable (view.trace data) = mapTable bitHom (boolTable (view.trace data)) :=
    embed_eq_mapTable _
  simp only [BridgeView.recordWord, recordBit_eq points, BridgeView.nativeSource,
    Constraints.Run.laneBase, laneBase, wordOf, hs, add_zero, one_mul, embed,
    rs1_map, rs2_map, rdPre_map, incTable_map, ← map_add, decide_bit,
    and_self]

/-- The covered advice rows have the machine result certified by their class equations. -/
theorem integer_records_of_bridge : IntegerRecordsOfBridge := by
  intro O view data selected hot parity membership checks
  obtain ⟨active, agree⟩ := active_rows_of_bridge view data selected hot parity membership
  refine ⟨view.trace data, fun _ _ => rfl, ?_⟩
  intro cycle
  by_cases hv : (view.fetchedRow data cycle).variant = some .ADVICE
  · obtain ⟨slot, live, points⟩ := active cycle ((advice_iff selected cycle).1.mpr hv)
    obtain ⟨other, _, op, i, points', placement, _, _, mode, _⟩ := agree slot live
    have heq : cycle = other := by
      by_contra h
      have h1 := points cycle
      rw [points' cycle, ite_eq_right h, ite_eq_left rfl] at h1
      exact zero_ne_one h1
    subst other
    obtain ⟨r, valid, ha, hb, hc⟩ := checks slot op i live placement
    obtain ⟨ha', hb', hc'⟩ := words points ((advice_iff selected cycle).2 hv)
    have result := mRecordChecks_sound op r valid
    rw [ha, hb, hc, ha', hb', hc'] at result
    unfold Rv64i.Configured.IntegerRecord
    unfold BridgeView.fetchedRow at mode
    rw [mode]
    cases op <;> exact result
  · simp only [BridgeView.fetchedRow, Constraints.Run.laneRow] at hv
    simp only [Rv64i.Configured.IntegerRecord, Constraints.Run.laneRow, ite_eq_right hv]

/-- Any two different tiles satisfy a symmetric disjointness law in either order. -/
private lemma tiles_disjoint {tiles : List SharedTile} {rel : SharedTile → SharedTile → Prop}
    (pairwise : tiles.Pairwise rel) (symm : ∀ a b, rel a b → rel b a)
    {a b : SharedTile} (ha : a ∈ tiles) (hb : b ∈ tiles) (hne : a ≠ b) : rel a b := by
  let _ : Std.Symm rel := ⟨fun {a b} => symm a b⟩
  exact pairwise.forall ha hb hne

/-- A placement lookup identifies the covering tile and the local offset. -/
private lemma inTile {n : ℕ} {p : RecordPlacement n} {slot : Fin (2 ^ n)}
    {op : MOpcode} {i : ℕ} (h : p.recordAt slot = some (op, i)) :
    ∃ tile ∈ p.tiles, tile.opcode = op ∧ tile.offset ≤ slot.val ∧
      slot.val < tile.offset + 2 ^ tile.logSize ∧ tile.localStart + (slot.val - tile.offset) = i := by
  obtain ⟨t, ht, he⟩ := Option.map_eq_some_iff.mp h
  have ht' := List.find?_some ht
  obtain ⟨hl, hr⟩ := of_decide_eq_true ht'
  exact ⟨t, List.mem_of_find?_eq_some ht, (Prod.mk.inj he).1, hl, hr, (Prod.mk.inj he).2⟩

/-- A local index returned by the common placement lies below that opcode's count. -/
private lemma inCensus {n : ℕ} {p : RecordPlacement n} {slot : Fin (2 ^ n)}
    {op : MOpcode} {i : ℕ} (h : p.recordAt slot = some (op, i)) : i < p.counts op := by
  obtain ⟨t, ht, ho, hl, hr, hi⟩ := inTile h
  rw [p.admitted.2.2.2] at ht
  exact (LayoutProof.tile_mem p.counts op i).mp ⟨t, ht, slot.val - t.offset, by omega, ho, hi⟩

/-- Different slots cannot contain the same local record. -/
private lemma sameSlot {n : ℕ} {p : RecordPlacement n} {slot other : Fin (2 ^ n)}
    {op : MOpcode} {i : ℕ} (h : p.recordAt slot = some (op, i))
    (h' : p.recordAt other = some (op, i)) : slot = other := by
  obtain ⟨a, ha, hoa, hla, hra, hia⟩ := inTile h
  obtain ⟨b, hb, hob, hlb, hrb, hib⟩ := inTile h'
  by_cases he : a = b
  · subst b
    exact Fin.ext (by omega)
  rw [p.admitted.2.2.2] at ha hb
  have disj := tiles_disjoint (LayoutProof.tile_intervals p.counts) (fun _ _ h e => (h e.symm).symm)
    ha hb he (hoa.trans hob.symm)
  omega

/-- The record returned by the arithmetic witness uses the indicated slot. -/
private lemma live_eq (witness : ArithmeticWitness view) (data : O.Data)
    {slot : Fin (2 ^ view.logRecords)} {op : MOpcode} {i : ℕ}
    (h : view.registration.placement.recordAt slot = some (op, i)) :
    witness.live data op i =
      { rs1 := view.recordWord .rs1 data slot
        rs2 := view.recordWord .rs2 data slot
        rd := view.recordWord .rdOut data slot
        advice := witness.advice data op i
        position := ArithmeticWitness.position view data slot
        zeroDivisor := decide (view.recordBit .shouldBranch data slot 0 = 1)
        overflow := decide (view.recordBit .jalrLowBit data slot 0 = 1)
        keysDiffer := decide (view.recordBit .keysDiffer data slot 0 = 1) } := by
  obtain ⟨other, he⟩ := Option.isSome_iff_exists.mp ((List.find?_isSome
    (p := fun t => decide (view.registration.placement.recordAt t = some (op, i)))).mpr
    ⟨slot, List.mem_finRange _, decide_eq_true h⟩)
  have hfound := List.find?_some he
  have heq := sameSlot h (of_decide_eq_true hfound)
  subst other
  rw [ArithmeticWitness.live, he]

/-- Each reserved opcode has one sparse block. Its height depends on capacity, and
its live prefix has the exact count bound to that capacity.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::m_blocks` -/
private lemma block_mem (witness : ArithmeticWitness view) (op : MOpcode)
    (hc : witness.layout.capacities op ≠ 0) :
    ∃ b ∈ witness.sparse.blocks, b.opcode = op ∧ b.records = witness.layout.counts op ∧
      b.logCapacity = Nat.clog 2 (witness.layout.capacities op) := by
  have hmem : op ∈ MOpcode.all := by rcases op with a | a <;> cases a <;> decide
  rw [witness.blocks, MLayout.classBlocks]
  exact ⟨_, List.mem_map.mpr ⟨op, List.mem_filter.mpr ⟨hmem, decide_eq_true hc⟩, rfl⟩,
    rfl, rfl, rfl⟩

/-- The integer equations and the sparse checks apply to the same live record.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
theorem arithmetic_operands_of_bridge : ArithmeticOperandsOfBridge := by
  intro O view witness hBound input data equations sparse slot op i _ placement
  have hi : i < witness.layout.counts op := by rw [witness.counts]; exact inCensus placement
  have dense := (mLayout_equations_iff_classEquations witness.layout witness.admitted
    hBound (witness.live data)).mp equations op i hi
  have reserved := hi.trans_le (witness.admitted.live_le op)
  obtain ⟨b, hb, ho, hc, hcap⟩ := block_mem witness op (by omega)
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.mp hb
  have hlt : i < 2 ^ b.logCapacity := by
    rw [hcap]
    exact reserved.trans_le (Nat.le_pow_clog (by decide) _)
  have check := sparse.1 j b hj i hlt
  simp only [SparseSources.records, ArithmeticWitness.sources, hj, ho, hc, ite_eq_left hi] at check
  refine ⟨⟨dense, check⟩, ?_⟩
  rw [live_eq witness data placement]
  exact ⟨rfl, rfl, rfl⟩

/-- The bridge passes the arithmetic witness at each live slot to the machine. -/
theorem arithmetic_integer_records : ArithmeticIntegerRecords := by
  intro O view witness hBound input data equations sparse selected hot parity membership
  apply integer_records_of_bridge view data selected hot parity membership
  intro slot op i live placement
  exact ⟨witness.live data op i, arithmetic_operands_of_bridge view witness hBound input data
    equations sparse slot op i live placement⟩

/-- Every local index below the census has a slot in the common table. -/
private lemma slot_exists {n : ℕ} (p : RecordPlacement n) {op : MOpcode} {i : ℕ}
    (h : i < p.counts op) : ∃ slot, p.recordAt slot = some (op, i) := by
  obtain ⟨t, ht, j, hj, ho, index⟩ := (LayoutProof.tile_mem p.counts op i).mpr h
  rw [← p.admitted.2.2.2] at ht
  have packing := LayoutProof.tile_packing p.admitted
  have hb := packing.bound ht
  let slot : Fin (2 ^ n) := ⟨t.offset + j, by omega⟩
  have hs : t.offset ≤ slot.val ∧ slot.val < t.offset + 2 ^ t.logSize := by
    dsimp only [slot]
    omega
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp ((List.find?_isSome
    (p := fun a : SharedTile => decide (a.offset ≤ slot.val ∧ slot.val < a.offset + 2 ^ a.logSize))).mpr
      ⟨t, ht, decide_eq_true hs⟩)
  have selected := List.find?_some hu
  have same : t = u := packing.unique ht (List.mem_of_find?_eq_some hu) hs
    (of_decide_eq_true selected)
  subst u
  refine ⟨slot, ?_⟩
  rw [RecordPlacement.recordAt, hu, Option.map_some, ho]
  simp [slot, index]

/-- The native sources that can occur in a projected arithmetic claim. -/
def native : SourceId → Prop
  | .rs1 | .rs2 | .rdOut | .shouldBranch | .jalrLowBit | .keysDiffer | .positionOneHot _ => True
  | _ => False

/-- Evaluate one primitive source on a record in class-local numbering. -/
def sourceBit (r : MRecord) (source : SourceId) (bit : Fin 64) : F128 :=
  match source with
  | .rs1 => boolField (r.rs1.getLsbD bit)
  | .rs2 => boolField (r.rs2.getLsbD bit)
  | .rdOut => boolField (r.rd.getLsbD bit)
  | .shouldBranch => boolField r.zeroDivisor
  | .jalrLowBit => boolField r.overflow
  | .keysDiffer => boolField r.keysDiffer
  | .positionOneHot d => if bit.val = (slice r.position.val (3 * d.val) 3).val then 1 else 0
  | _ => 0

/-- At a pointed cycle the witness recovers both position digits without loss. -/
private lemma position_eq {slot : Fin (2 ^ view.logRecords)} {cycle : Fin (2 ^ view.logT)}
    (points : PointsTo view data slot cycle) (positions : PositionSelected (fieldTable (view.trace data))) :
    ∀ d bit, view.recordBit (.positionOneHot d) data slot bit =
      if bit.val = (slice (ArithmeticWitness.position view data slot).val (3 * d.val) 3).val then 1 else 0 := by
  obtain ⟨pos, hp⟩ := positions cycle
  have hd (d : Fin 2) (bit : Fin 64) : view.recordBit (.positionOneHot d) data slot bit =
      if bit.val = (slice pos (3 * d.val) 3).val then 1 else 0 := by
    rw [recordBit_eq points, BridgeView.nativeSource]
    split
    · rename_i h
      fin_cases d
      · simpa only [Fin.ext_iff] using! (hp ⟨bit.val, h⟩).1
      · simpa only [Fin.ext_iff] using! (hp ⟨bit.val, h⟩).2
    · have h := (slice pos (3 * d.val) 3).isLt
      rw [ite_eq_right (by omega)]
  have htest (k : Fin 64) :
      (view.recordBit (.positionOneHot 0) data slot (Fin.ofNat 64 (k.val % 8)) = 1 ∧
       view.recordBit (.positionOneHot 1) data slot (Fin.ofNat 64 (k.val / 8)) = 1) ↔ k = pos := by
    rw [hd, hd]
    simp only [Fin.val_ofNat, Fin.val_zero, Fin.val_one, slice, Fin.ext_iff]
    split_ifs <;> simp <;> omega
  have eq : ArithmeticWitness.position view data slot = pos := by
    unfold ArithmeticWitness.position
    simp only [htest]
    obtain ⟨k, hk⟩ := Option.isSome_iff_exists.mp ((List.find?_isSome
      (p := fun i : Fin 64 => decide (i = pos))).mpr
      ⟨pos, List.mem_finRange _, decide_eq_true rfl⟩)
    rw [hk, Option.getD_some]
    simpa using List.find?_some hk
  rw [eq]
  exact hd

/-- A Boolean source is unchanged after the witness tests it against one. -/
private lemma recover_bit {v : F128} (h : IsBit v) : boolField (decide (v = 1)) = v := by
  rcases h with rfl | rfl <;> simp [boolField]

/-- Each native source is the same in the virtual and class-local records. -/
private lemma source_eq (witness : ArithmeticWitness view) (hot : view.pointer.OneHot view.live data)
    (positions : PositionSelected (fieldTable (view.trace data)))
    {slot : Fin (2 ^ view.logRecords)} {op : MOpcode} {i : ℕ}
    (placed : view.registration.placement.recordAt slot = some (op, i))
    (source : SourceId) (allowed : native source) (bit : Fin 64) :
    view.recordBit source data slot bit = sourceBit (witness.live data op i) source bit := by
  obtain ⟨cycle, points⟩ := selectedCycle hot slot
  rw [live_eq witness data placed]
  cases source <;> simp only [native] at allowed
  case positionOneHot d => exact position_eq points positions d bit
  all_goals
    simp only [sourceBit, BridgeView.recordWord, getLsbD_boolWord, recordBit_eq points,
      BridgeView.nativeSource]
    symm
    apply recover_bit
  case rs1 => exact rs1_isBit _ _ _ _ _
  case rs2 => exact rs2_isBit _ _ _ _ _
  case shouldBranch => exact column_isBit _ _ _
  case jalrLowBit => exact column_isBit _ _ _
  case keysDiffer => exact column_isBit _ _ _
  case rdOut =>
      have hembed : fieldTable (view.trace data) = mapTable bitHom (boolTable (view.trace data)) :=
        embed_eq_mapTable _
      rw [hembed, rdPre_map, incTable_map, ← map_add]
      exact isBit_bitHom _

/-- A primitive claim in global slot order. -/
def endpointHolds (view : BridgeView O) (data : O.Data) (e : PrimitiveEndpoint) : Prop :=
  e.value = ∑ slot, ∑ bit, (match view.registration.placement.recordAt slot with
      | some (op, i) => if op = e.opcode then e.weight i bit else 0
      | none => 0) * view.recordBit e.source data slot bit

/-- The tile bijection reindexes every live primitive claim into class-local order. -/
lemma endpoint_iff (witness : ArithmeticWitness view)
    (hot : view.pointer.OneHot view.live data) (positions : PositionSelected (fieldTable (view.trace data)))
    (e : PrimitiveEndpoint) (allowed : native e.source) :
    endpointHolds view data e ↔ e.value = ∑ i ∈ Finset.range (witness.layout.counts e.opcode),
      ∑ bit, e.weight i bit * sourceBit (witness.live data e.opcode i) e.source bit := by
  rw [endpointHolds, witness.counts]
  apply iff_of_eq
  congr 1
  let g (i : ℕ) := ∑ bit, e.weight i bit * sourceBit (witness.live data e.opcode i) e.source bit
  have local_sum (slot : Fin (2 ^ view.logRecords)) :
      (∑ bit, (match view.registration.placement.recordAt slot with
        | some (op, i) => if op = e.opcode then e.weight i bit else 0
        | none => 0) * view.recordBit e.source data slot bit) =
      ∑ i ∈ Finset.range (view.registration.placement.counts e.opcode),
        if view.registration.placement.recordAt slot = some (e.opcode, i) then g i else 0 := by
    cases he : view.registration.placement.recordAt slot with
    | none => simp
    | some pair =>
      rcases pair with ⟨op, i⟩
      by_cases hop : op = e.opcode
      · subst op
        have hi := inCensus he
        simp [source_eq witness hot positions he e.source allowed, g, hi]
      · simp [hop]
  simp only [local_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i hi => ?_
  obtain ⟨slot, hs⟩ := slot_exists view.registration.placement (Finset.mem_range.mp hi)
  rw [Finset.sum_eq_single slot, ite_eq_left hs]
  · exact fun j _ hj => ite_eq_right (fun h => hj (sameSlot h hs))
  · simp

end BinaryJoltQed.Piop.Integer.Bridge.MachineProofs
