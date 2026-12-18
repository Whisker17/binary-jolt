import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
import BinaryJoltQed.Piop.Integer.Records.Proofs.Committed
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Cube
import VCVio.OracleComp.SimSemantics.SimulateQ.FinMOfFn

/-!
# The logical vector of the committed arithmetic front

The original oracle answers Boolean queries on the packed sheets. At each live
rank the pointer certificate and membership claims identify the row that supplies
the native words. The two position chunks select the position on that row.

## Main definitions

* `committedFront` implements the projection by queries to the original commitment.

## Main results

* `committed_view` constructs the bridge over the oracles retained by this front.
* `committed_vector` identifies the two logical vectors on arbitrary verifier data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.MachineProofs

open Interactive Interaction OracleComp Verifier.Transcript Records Protocol Protocol.Tables
open private rank_none rank_record opcode_mem from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private position_hot from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Admission
open private column_bit from BinaryJoltQed.Piop.Integer.Records.Proofs.NativeTransfer
open private live_eq words recordBit_eq position_eq advice_iff from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine

/-- A query at a Boolean vertex recovers that entry of a finite table. -/
private theorem at_vertex {n : ℕ} (i : Fin (2 ^ n)) (table : Fin (2 ^ n) → SparseField) :
    multilinearAt (SparseProof.vertex n i.val) table = table i := by
  unfold multilinearAt
  rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _)]
  · simp [SparseProof.vertex_weight i.isLt i.isLt]
  · intro j _ different
    simp [SparseProof.vertex_weight i.isLt j.isLt, Fin.val_ne_of_ne different]

/-- Read every bit using the column, cycle and sheet coordinates in commitment order. -/
private def readSheets (p : Records.RecordPlacement) :
    OracleComp (recordInterface p).spec p.Witness :=
  Fin.mOfFn (2 ^ p.logSheets) fun sheet =>
    Fin.mOfFn (2 ^ p.logT) fun cycle =>
      Fin.mOfFn 256 fun column => do
        let value ← liftM ((recordInterface p).spec.query
          (SparseProof.vertex 8 column.val, SparseProof.vertex p.logT cycle.val,
            SparseProof.vertex p.logSheets sheet.val))
        pure ((fun bit : SparseField => decide (bit = 1)) value)

/-- The three Boolean evaluations recover even a malformed committed row. -/
private theorem read_sheets (p : Records.RecordPlacement) (sheets : p.Witness) :
    simulateQ ((OracleBundle.of p.Witness (recordInterface p)).answer sheets)
      (readSheets p) = pure (f := Id) sheets := by
  unfold readSheets
  apply simulateQ_fin_mOfFn_pure
  intro sheet
  apply simulateQ_fin_mOfFn_pure
  intro cycle
  apply simulateQ_fin_mOfFn_pure
  intro column
  rw [simulateQ_bind, simulateQ_spec_query]
  change decide (multilinearAt (SparseProof.vertex p.logSheets sheet.val) (fun s =>
    multilinearAt (SparseProof.vertex p.logT cycle.val) fun t =>
      multilinearAt (SparseProof.vertex 8 column.val) fun c =>
        boolField (sheets s t c)) = 1) = sheets sheet cycle column
  rw [at_vertex sheet, at_vertex cycle, at_vertex (n := 8) column]
  cases sheets sheet cycle column <;> simp [boolField]

variable {plan : ConfiguredLayout} (packing : plan.Packing)

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- retains the original commitment. `read_sheets` implements the logical projection on that oracle.
/-- Construct the front from the selected packing and the public exponent inputs.
The map computes the logical vector from the answers of the original oracle. -/
def committedFront (admitted : packing.placement.Admitted)
    (levels : ExponentSchedule plan.system.logBits) (sources : LogicalSources plan.system.logBits)
    (catalogue : SourceCatalogue plan sources) (Stage : Type)
    (carried : Set (Stage × packing.placement.Witness)) : CommittedFront where
  plan := plan
  packing := packing
  admitted := admitted
  levels := levels
  sources := sources
  catalogue := catalogue
  Stage := Stage
  carried := carried
  projection :=
    { f := (packedPlan packing).witnessBits
      impl := ⟨fun point => do
        let sheets ← readSheets packing.placement
        pure ((integerBitsInterface plan.system).answer
          ((packedPlan packing).witnessBits sheets) point)⟩
      law := by
        intro sheets point
        erw [simulateQ_bind, read_sheets]
        rfl }
  projection_eq _ := rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer
-- uses the same commitment. `RecordPlacement.committed_bridge` constructs the trace and pointers.
/-- The placement supplies a bridge over the original component of the extended
bundle. It uses the same public program and prepared sources, even with no live ranks.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem committed_view (front : CommittedFront)
    (program : BridgeProgram front.packing.placement front.stage.extended) :
    ∃ view : BridgeView front.stage.extended, program.Matches view ∧
      ∃ context : FrontOn view, context.front = front := by
  let p := front.packing.placement
  have capacities : p.capacity = front.plan.layout.capacities := front.plan.reservation
  have reserved : 0 < p.ranks := by
    have positive := front.plan.admitted.reserved
    simp only [Records.RecordPlacement.ranks, capacities]
    split
    · exact Nat.two_pow_pos _
    · exact positive
  obtain ⟨view, prepared, same, _⟩ := Records.RecordPlacement.committed_bridge p
    (bundle := front.stage.extended)
    (fun input => input.1) front.admitted program reserved
  have planned := prepared.2.2.1.trans program.planned
  rw [capacities] at planned
  exact ⟨view, prepared, ⟨front, rfl, planned, same⟩, rfl⟩

/-- Filtering the decoded commitment by class keeps the live local indices in order. -/
private theorem packed_record (sheets : packing.placement.Witness) (op : MOpcode) (i : ℕ)
    (live : i < plan.layout.counts op) :
    ((packedPlan packing).decoded sheets op)[i]? = some (packedRecord packing sheets op i) := by
  let entries := fun code => (List.range (plan.layout.counts code)).map
    (packedRecord packing sheets code)
  have filter (codes : List MOpcode) (distinct : codes.Nodup) :
      (codes.flatMap entries).filter (fun r => decide (r.op = op)) =
        if op ∈ codes then entries op else [] := by
    induction codes with
    | nil => simp
    | cons code codes ih =>
      obtain ⟨absent, tail⟩ := List.nodup_cons.mp distinct
      rw [List.flatMap_cons, List.filter_append, ih tail]
      by_cases equal : code = op
      · subst code
        have all : (entries op).filter (fun r => decide (r.op = op)) = entries op := by
          apply List.filter_eq_self.mpr
          intro r member
          obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
          exact decide_eq_true rfl
        simp [all, absent]
      · have none : (entries code).filter (fun r => decide (r.op = op)) = [] := by
          apply List.filter_eq_nil_iff.mpr
          intro r member
          obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
          simp [packedRecord, equal]
        simp [none, Ne.symm equal]
  change ((MOpcode.all.flatMap entries).filter (fun r => decide (r.op = op)))[i]? = _
  rw [filter _ (by decide), ite_eq_left (opcode_mem op)]
  simp [entries, live]

/-- Reading a narrow advice word clears the high bits before either decoder uses it. -/
private theorem packed_advice (sheets : packing.placement.Witness) (op : MOpcode) (i : ℕ) :
    (packedRecord packing sheets op i).advice.setWidth 64 = packing.placement.advice sheets op i := by
  have width : Constraints.Run.MOp.width op = op.width := by cases op <;> rfl
  apply BitVec.eq_of_getLsbD_eq
  intro bit bound
  let index : Fin 64 := ⟨bit, bound⟩
  change ((packing.placement.advice sheets op i).setWidth
    (Constraints.Run.MOp.width op) |>.setWidth 64).getLsbD index.val =
    (packing.placement.advice sheets op i).getLsbD index.val
  rw [width, BitVec.getLsbD_setWidth, BitVec.getLsbD_setWidth,
    Records.RecordPlacement.advice, getLsbD_boolWord]
  by_cases low : index.val < op.width
  · simp [low, index.isLt]
  · simp [low, Nat.le_of_not_gt low]

variable {O : OracleBundle} {view : BridgeView O} {input : O.Data}
  {slot : Fin (2 ^ view.logRecords)} {time : Fin (2 ^ view.logT)}

/-- The selected position in the opening field determines both three-bit chunks
of the position that the Boolean decoder reads from this row. -/
private theorem selected_position (points : PointsTo view input slot time)
    (positions : PositionSelected (fieldTable (view.trace input))) :
    (ArithmeticWitness.position view input slot).val =
      (laneParts (view.trace input) view.admitted.widths time).pos.toNat := by
  have selected : PositionSelected (boolTable (view.trace input)) := by
    intro cycle
    obtain ⟨position, chunks⟩ := positions cycle
    refine ⟨position, fun value => ?_⟩
    constructor
    · apply (bitHom : ZMod 2 →+* SparseField).injective
      rw [← posTable_map, ← embed_eq_mapTable, Tables.map_indicator]
      exact (chunks value).1
    · apply (bitHom : ZMod 2 →+* SparseField).injective
      rw [← posTable_map, ← embed_eq_mapTable, Tables.map_indicator]
      exact (chunks value).2
  have hot := position_hot _ selected time
  let pos := (laneParts (view.trace input) view.admitted.widths time).pos.toNat
  have digit (d : Fin 2) :
      slice (ArithmeticWitness.position view input slot).val (3 * d.val) 3 =
        slice pos (3 * d.val) 3 := by
    let index := slice pos (3 * d.val) 3
    let bit : Fin 64 := ⟨index.val, by have := index.isLt; omega⟩
    have hit : view.recordBit (.positionOneHot d) input slot bit = 1 := by
      rw [recordBit_eq points, BridgeView.nativeSource, dite_eq_left (show bit.val < 8 from index.isLt)]
      have decoded := positionSelected_laneParts (R := SparseField) (view.trace input)
        view.admitted.widths time (hot 0) (hot 1) index
      fin_cases d
      · exact decoded.1.trans (ite_eq_left rfl)
      · exact decoded.2.trans (ite_eq_left rfl)
    rw [position_eq points positions] at hit
    split at hit
    · exact Fin.ext (Eq.symm ‹bit.val = _›)
    · exact (zero_ne_one hit).elim
  have low := congrArg Fin.val (digit 0)
  have high := congrArg Fin.val (digit 1)
  have bound : pos < 64 := laneParts_pos_lt _ _ _
  simp only [slice, Fin.val_zero, Fin.val_one, pos] at low high bound
  omega

/-- The words and flags of a physical record, with the cycle read from its pointer. -/
private def nativeRecord {length : ℕ} (table : Fin length → Fin 256 → Bool)
    (widths : Layout.ChunkWidths) (rows : PublicRows (logKRam widths) (logKBytecode widths))
    (t : Fin length) (advice : Rv64i.Word) : MRecord :=
  let base := laneBase table widths rows t
  let parts := laneParts table widths t
  ⟨base.rs1Value, base.rs2Value, base.rdWriteValue, advice,
    ⟨parts.pos.toNat, laneParts_pos_lt table widths t⟩,
    parts.shouldBranch, parts.jalrLowBit, parts.keysDiffer⟩

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::affine
-- reads the destination before masking. `advice_iff` rules out stores on a member row.
/-- On an ADVICE row the unmasked destination agrees with the machine's destination. -/
private theorem native_record (witness : ArithmeticWitness view)
    {op : MOpcode} {i : ℕ} (lookup : view.registration.placement.recordAt slot = some (op, i))
    (active : slot.val < view.live) (points : PointsTo view input slot time)
    (positions : PositionSelected (fieldTable (view.trace input)))
    (selected : BytecodeSelected view input) (member : MembershipHolds view input) :
    witness.live input op i = nativeRecord (view.trace input) view.admitted.widths
      view.bytecode.pub time (witness.advice input op i) := by
  have advice := (member slot active).1
  rw [BridgeView.virtualSource, recordBit_eq points, view.registration.advice_eq] at advice
  have fetched := advice_iff selected time
  obtain ⟨left, right, result⟩ := words points (fetched.2 (fetched.1.mp advice))
  have flag (columnIndex : ℕ) :
      decide (column (fieldTable (view.trace input)) time columnIndex = 1) =
        Layout.readColumn (view.trace input time) columnIndex := by
    have read : column (fieldTable (view.trace input)) time columnIndex =
        boolField (Layout.readColumn (view.trace input time) columnIndex) :=
      column_bit (view.trace input) time columnIndex
    rw [read]
    cases Layout.readColumn (view.trace input time) columnIndex <;> simp [boolField]
  rw [live_eq witness input lookup, left, right, result]
  rw [nativeRecord, MRecord.mk.injEq]
  refine ⟨rfl, rfl, rfl, rfl, Fin.ext (selected_position points positions), ?_, ?_, ?_⟩
  · rw [recordBit_eq points]
    exact flag Layout.shouldBranchColumn
  · rw [recordBit_eq points]
    exact flag Layout.jalrLowBitColumn
  · rw [recordBit_eq points]
    exact flag Layout.keysDifferColumn

/-- At a live index the packed decoder reads the native fields at its pointer
and restores the class-width advice word. -/
private theorem packed_native (sheets : packing.placement.Witness) (op : MOpcode) (i : ℕ)
    (live : i < plan.layout.counts op) :
    (packedPlan packing).recordsOf sheets op i =
      nativeRecord (packing.placement.native sheets) packing.placement.widths
        packing.placement.publicRows (packing.placement.pointer sheets op i)
        (packing.placement.advice sheets op i) := by
  have fits : (packedRecord packing sheets op i).cycle < 2 ^ (packedPlan packing).logT :=
    (packing.placement.pointer sheets op i).isLt
  unfold ConfiguredLayout.recordsOf
  rw [packed_record packing sheets op i live]
  dsimp only
  rw [dite_eq_left fits]
  exact congrArg (nativeRecord (packing.placement.native sheets) packing.placement.widths
    packing.placement.publicRows (packing.placement.pointer sheets op i))
    (packed_advice packing sheets op i)

/-- Equality of the public rows and the committed trace gives the same native
record at the same cycle, even across the two spellings of the dimensions. -/
private theorem native_record_eq {logT otherLogT : ℕ} {widths otherWidths : Layout.ChunkWidths}
    {trace : Fin (2 ^ logT) → Fin 256 → Bool}
    {other : Fin (2 ^ otherLogT) → Fin 256 → Bool}
    {rows : PublicRows (logKRam widths) (logKBytecode widths)}
    {otherRows : PublicRows (logKRam otherWidths) (logKBytecode otherWidths)}
    (length : logT = otherLogT) (width : widths = otherWidths)
    (sameTrace : HEq trace other) (sameRows : HEq rows otherRows)
    (cycle : Fin (2 ^ logT)) (otherCycle : Fin (2 ^ otherLogT))
    (equal : cycle.val = otherCycle.val) (word : Rv64i.Word) :
    nativeRecord trace widths rows cycle word =
      nativeRecord other otherWidths otherRows otherCycle word := by
  subst logT widths
  rw [eq_of_heq sameTrace, eq_of_heq sameRows, Fin.ext equal]

variable (context : FrontOn view) (split : context.front.stage.Split) (data : O.Data)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- uses one placement. `checked_reads` supplies the pointer at each live physical rank.
/-- The committed decoder and the gather agree on every field of a live record. -/
private theorem committed_record (hot : view.pointer.OneHot view.live data)
    (positions : PositionSelected (fieldTable (view.trace data)))
    (selected : BytecodeSelected view data) (member : MembershipHolds view data)
    (op : MOpcode) (i : ℕ) (live : i < context.front.plan.layout.counts op) :
    (context.witness split).live data op i =
      context.front.stage.plan.recordsOf (context.data data).1 op i := by
  let p := context.front.packing.placement
  let sheets := (context.data data).1
  have reads := p.checked_reads (fun input => (context.data input).1) view context.same data
    context.front.admitted.2.2.2.2.2.2.1 hot positions selected
  have localBound : i < p.counts op := live.trans_eq (context.front.packing.live op).symm
  let rank := Fin.ofNat (2 ^ view.logRecords) (p.recordRanks op i).1
  have active : (p.recordRanks op i).1 < view.live := by
    rw [reads.2.1, ← not_le, ← rank_none, rank_record p op i localBound]
    simp
  have rankValue : rank.val = (p.recordRanks op i).1 :=
    Nat.mod_eq_of_lt (active.trans_le view.live_le)
  have lookup : view.registration.placement.recordAt rank = some (op, i) := by
    unfold Bridge.RecordPlacement.recordAt
    rw [view.registration.placement.admitted.2.2.2, context.same.counts, rankValue]
    exact rank_record p op i localBound
  let cycle := p.pointer sheets op i
  let t := Fin.cast (congrArg (2 ^ ·) context.same.traceLength.symm) cycle
  have points : PointsTo view data rank t := by
    intro j
    have indicator := (reads.2.2.2 op i localBound).2 j
    refine indicator.trans ?_
    change boolField (decide (cycle.val = j.val)) = _
    simp only [boolField, decide_eq_true_eq, Fin.ext_iff, t, Fin.val_cast]
    simp only [eq_comm (a := cycle.val)]
  have same := native_record_eq context.same.traceLength context.same.widths
    (context.same.trace data) context.same.publicRows t cycle rfl (p.advice sheets op i)
  refine (native_record (context.witness split) lookup (rankValue.trans_lt active) points
    positions selected member).trans (same.trans ?_)
  exact (packed_native context.front.packing sheets op i live).symm

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- retains the same arithmetic front. `committed_record` supplies every live slot.
/-- Both vectors read the same live records. Padding and guard bits are public, so
the equality holds at every index, independently of the prover's reported values. -/
theorem committed_vector (hot : view.pointer.OneHot view.live data)
    (positions : PositionSelected (fieldTable (view.trace data)))
    (selected : BytecodeSelected view data) (member : MembershipHolds view data) :
    context.front.stage.plan.bitsOf ((context.witness split).live data) =
      context.front.stage.bits (context.data data).1 := by
  let stage := context.front.stage
  let bridge := (context.witness split).live data
  let records := stage.plan.recordsOf (stage.witness (context.data data).1)
  have equal : recordAt stage.plan.layout.counts bridge =
      recordAt stage.plan.layout.counts records := by
    funext op i
    unfold recordAt
    split
    · exact committed_record context split data hot positions selected member op i ‹_›
    · rfl
  have slots (slot bit : ℕ) : stage.plan.layout.slotBit bridge slot bit =
      stage.plan.layout.slotBit records slot bit := by
    unfold MLayout.slotBit
    split
    · rfl
    · rw [equal]
  change stage.plan.layout.logicalVector bridge = stage.plan.layout.logicalVector records
  unfold MLayout.logicalVector
  funext position
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, slots]

end BinaryJoltQed.Piop.Integer.Bridge.MachineProofs
