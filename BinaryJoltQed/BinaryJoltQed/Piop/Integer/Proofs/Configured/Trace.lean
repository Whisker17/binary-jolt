import BinaryJoltQed.Piop.Integer.ConfiguredStatements
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout

/-!
# Configured M records on the trace

Coverage supplies a live pointer at each advice cycle. Membership identifies the operation
there, and the integer and sparse checks apply to the same local record. In the other
direction, each pointer chooses a row on which the encoder can use the machine result.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Records

/-- On an M row the machine obligation is the opcode's result equation. -/
private theorem integerRecord_iff_eval (row : Bytecode.BytecodeRow) (base : Bytecode.BaseWords)
    (opcode : MOpcode) (mode : row.mode = some (.mul opcode)) :
    Rv64i.Configured.IntegerRecord row base ↔
      base.rdWriteValue = opcode.eval base.rs1Value base.rs2Value := by
  rw [Rv64i.Configured.IntegerRecord, mode]
  cases opcode <;> rfl

-- CHECK: `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` uses
-- the live count of the block to distinguish actual records from padding.
/-- Each live opcode has a sparse block of sufficient capacity in either placement.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
private theorem live_block (layout : MLayout) (admitted : layout.Admitted)
    (opcode : MOpcode) (live : layout.counts opcode ≠ 0) :
    ∃ (index : ℕ) (block : Block), layout.classBlocks[index]? = some block ∧ block.opcode = opcode ∧
      block.records = layout.counts opcode ∧ layout.counts opcode ≤ 2 ^ block.logCapacity := by
  have le := admitted.live_le opcode
  have pos : layout.capacities opcode ≠ 0 := by omega
  have mem : opcode ∈ MOpcode.all := by rcases opcode with op | op <;> cases op <;> decide
  have placed : (⟨opcode, layout.counts opcode, Nat.clog 2 (layout.capacities opcode), 0⟩ : Block)
      ∈ layout.classBlocks :=
    List.mem_map.mpr ⟨opcode, List.mem_filter.mpr ⟨mem, decide_eq_true pos⟩, rfl⟩
  obtain ⟨index, found⟩ := List.mem_iff_getElem?.mp placed
  exact ⟨index, _, found, rfl, rfl, le.trans (Nat.le_pow_clog (by decide) _)⟩

/-- The sparse sources at a live local index read exactly the front's record.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
private theorem live_sparse_checks (plan : ConfiguredLayout) (witness : plan.Witness)
    (shape : SparseShape) (input : PrologueInput shape) (auxiliary : ℕ → SparseField)
    (blocks : shape.blocks = plan.layout.classBlocks)
    (relations : shape.SparseRelationsHold input (plan.sparseSources witness shape auxiliary))
    (opcode : MOpcode) (index : ℕ) (live : index < plan.layout.counts opcode) :
    SparseChecksHold opcode (plan.recordsOf witness opcode index) := by
  obtain ⟨i, block, found, same, count, capacity⟩ :=
    live_block plan.layout plan.admitted opcode (by omega)
  rw [← blocks] at found
  have checks := relations.1 i block found index (live.trans_le capacity)
  simpa only [SparseSources.records, ConfiguredLayout.sparseSources, found, same, count,
    ite_eq_left live] using checks

/-- The packed immediate determines the M opcode since both numbers fit in 128 bits. -/
private theorem mode_of_packed_code (imm : Rv64i.Word) (opcode : MOpcode)
    (packed : Bridge.rawField imm.toNat = Bridge.rawField opcode.index.val) :
    Constraints.Run.modeOfCode imm = some (.mul opcode) := by
  have wordBound : imm.toNat < 2 ^ 128 := lt_trans imm.isLt (by decide)
  have codeBound : opcode.index.val < 2 ^ 128 := lt_trans opcode.index.isLt (by decide)
  have equal := congrArg (fun x : BF128Ghash.ConcreteBF128Ghash => x.toBitVec.toNat) packed
  simp only [Bridge.rawField, BF128Ghash.toBitVec_ofBitVec, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt wordBound, Nat.mod_eq_of_lt codeBound] at equal
  rw [Constraints.Run.modeOfCode, equal]
  rcases opcode with op | op <;> cases op <;> rfl

/-- A one-hot pointer reduces each virtual source to the native entry at the named cycle. -/
private theorem source_at_pointer {bundle : OracleBundle} (view : Bridge.BridgeView bundle)
    (data : bundle.Data) (agreement : Bridge.VirtualAgreesWithTrace view data)
    (rank : Fin (2 ^ view.logRecords)) (live : rank.val < view.live)
    (cycle : Fin (2 ^ view.logT))
    (pointer : ∀ t, view.pointerIndicator data rank t = if t.val = cycle.val then 1 else 0)
    (source : Fin view.sourceCount) (bit : Fin (2 ^ Bridge.wordBits)) :
    view.virtualSource source data rank bit = view.sourceTable source data bit cycle := by
  rw [agreement source rank bit live, Finset.sum_eq_single cycle]
  · rw [pointer, ite_eq_left rfl, one_mul]
  · intro t _ different
    rw [pointer, ite_eq_right (fun h => different (Fin.ext h)), zero_mul]
  · exact fun missing => (missing (Finset.mem_univ _)).elim

/-- The fetched mode uses the immediate precisely when the advice selector is set. -/
private theorem fetched_mode (plan : ConfiguredLayout) (witness : plan.Witness)
    (cycle : Fin (2 ^ plan.logT)) :
    (plan.row witness cycle).mode =
      if (plan.row witness cycle).variant = some .ADVICE then
        Constraints.Run.modeOfCode (plan.row witness cycle).imm else none := by
  rfl

-- CHECK: `crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::tiles`
-- assigns each live pointer to its class before reading operands at that cycle.
/-- Coverage and membership supply a decoded record of the fetched opcode at every advice row. -/
private theorem covered_record (plan : ConfiguredLayout) (witness : plan.Witness)
    {bundle : OracleBundle} {view : Bridge.BridgeView bundle}
    {data : bundle.Data} (bridge : plan.BridgeHolds witness view data) (cycle : Fin (2 ^ plan.logT))
    (active : (plan.row witness cycle).variant = some .ADVICE) :
    ∃ (opcode : MOpcode) (index : ℕ) (record : Constraints.Run.CommittedMRecord),
      index < plan.layout.counts opcode ∧
      (plan.decoded witness opcode)[index]? = some record ∧ record.cycle = cycle.val ∧
      (plan.row witness cycle).mode = some (.mul opcode) := by
  let time := Fin.cast (congrArg (2 ^ ·) bridge.traceLength.symm) cycle
  have same : Fin.cast (congrArg (2 ^ ·) bridge.traceLength) time = cycle := Fin.ext rfl
  have native := bridge.nativeSources time
  dsimp only at native
  rw [same] at native
  have nonzero : Bridge.liveCountTable view data time ≠ 0 := by
    rw [bridge.coverage, native.1, ite_eq_left active]
    exact one_ne_zero
  unfold Bridge.liveCountTable at nonzero
  obtain ⟨rank, _, contributes⟩ := Finset.exists_ne_zero_of_sum_ne_zero nonzero
  have live : rank.val < view.live := by
    by_contra outside
    exact contributes (ite_eq_right outside)
  obtain ⟨opcode, index, record, _, inRange, decoded, code, _, pointer⟩ :=
    bridge.pointers rank live
  have points : time.val = record.cycle := by
    by_contra different
    rw [ite_eq_left live, pointer, ite_eq_right different] at contributes
    exact contributes rfl
  refine ⟨opcode, index, record, inRange, decoded, points.symm, ?_⟩
  have read := source_at_pointer view data bridge.agreement rank live time
    (by intro t; rw [pointer, points]) view.registration.immSource
  have packed := (bridge.membership rank live).2
  simp only [read, code] at packed
  rw [fetched_mode, ite_eq_left active]
  exact mode_of_packed_code _ _ (native.2.2.symm.trans packed)

/-- The checked live records determine the destination on every covered M row. -/
theorem configuredIntegerProof (sound : MulDivClassEquationsSound) : ConfiguredIntegerRecords := by
  intro plan witness bundle view data bridge equations shape input auxiliary
    blocks relations cycle
  by_cases active : (plan.row witness cycle).variant = some .ADVICE
  · obtain ⟨opcode, index, record, live, decoded, points, mode⟩ :=
      covered_record plan witness bridge cycle active
    have classes := (mLayout_equations_iff_classEquations plan.layout plan.admitted plan.bounded
      (plan.recordsOf witness)).mp equations
    have checks : MRecordChecks opcode (plan.recordsOf witness opcode index) :=
      ⟨classes opcode index live,
        live_sparse_checks plan witness shape input auxiliary blocks relations opcode index live⟩
    let base := Protocol.laneBase (plan.native witness) plan.widths plan.pub cycle
    apply (integerRecord_iff_eval _ base opcode mode).mpr
    have bound : record.cycle < 2 ^ plan.logT := points.symm ▸ cycle.isLt
    let decodedRecord := record.virtualize (plan.native witness) plan.widths plan.pub bound
    apply sound ⟨cycle.val, opcode, base.rs1Value, base.rs2Value, base.rdWriteValue,
      decodedRecord.fields⟩
    have time : (⟨record.cycle, bound⟩ : Fin (2 ^ plan.logT)) = cycle := Fin.ext points
    simpa only [recordChecks, ConfiguredLayout.recordsOf, decoded, dite_eq_left bound,
      decodedRecord, Constraints.Run.CommittedMRecord.virtualize, time, classRecord, base] using checks
  · rw [Rv64i.Configured.IntegerRecord, fetched_mode, ite_eq_right active]
    trivial

/-- An honest row at each live index supplies both the integer equations and sparse checks. -/
theorem configuredHonestProof (complete : MulDivClassEquationsComplete) :
    ConfiguredHonestRecords := by
  intro plan witness pointer modes honest records
  have checks : ∀ opcode index, index < plan.layout.counts opcode →
      MRecordChecks opcode (records opcode index) := by
    intro opcode index live
    let cycle := pointer opcode index
    let base := Protocol.laneBase (plan.native witness) plan.widths plan.pub cycle
    have result := (integerRecord_iff_eval _ base opcode (modes opcode index live)).mp (honest cycle)
    change recordChecks ⟨cycle.val, opcode, base.rs1Value, base.rs2Value, base.rdWriteValue,
      encodeIntegerFields opcode base.rs1Value base.rs2Value⟩
    rw [result]
    exact complete cycle.val opcode base.rs1Value base.rs2Value
  exact ⟨(mLayout_equations_iff_classEquations plan.layout plan.admitted plan.bounded records).mpr
    (fun opcode index live => (checks opcode index live).1),
    fun opcode index live => (checks opcode index live).2⟩

end BinaryJoltQed.Piop.Integer
