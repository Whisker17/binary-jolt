import BinaryJoltQed.Piop.Composition.Configured.Defs.Families
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Composition.Proofs.Machine
import BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
import BinaryJoltQed.Piop.Router.Slots.Proofs.Certificates

/-!
# Obligations of the M family

The M family covers lowering, the census, BitZ arithmetic, pointer coverage, advice parity and
virtual operands. Without M the family has no records, no batches and no ledger rows.

## Main results

* `m_encodes` and `m_extracts` relate M instructions and M records.
* `m_disabled` removes the family from RV64I and RV64I_Zicclsm.
* `m_placed` counts the honest M records of each opcode.
* `integerIdentities_of_bridge` transfers membership and parity to the decoded records.
* `m_ledger` identifies the M rows of the ledger and removes them without M.
-/

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Ledger Protocol Constraints.Run
open Integer.Records (live_configuration recovered_reserved)
open private clipped collectedBound collectedAt from BinaryJoltQed.Piop.Composition.Proofs.Machine.Cycles
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing
open private empty_candidate from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
open private candidateLayout from BinaryJoltQed.Spec.Proofs.Selection

/-- Padding the Sail execution gives the machine premises at the selected chunk widths. -/
private theorem paddedRun {shape : Shape} (inst : Instance shape) (steps : ℕ)
    (run : SailRelation inst steps) (header : honestHeader inst steps = some inst.header) :
    ∃ final, HonestPremises (logT := shape.logT) shape.configuration inst.admitted.widths
      (publicRows inst) inst.source (machineWindow inst) inst.statement.panic final := by
  obtain ⟨states, execution, _⟩ := run.run
  have bound : steps ≤ 2 ^ shape.logT := run.withinTrace
  have finalPc : haltPc inst steps = inst.finalPc := by
    obtain ⟨counts, _, eq⟩ := Option.map_eq_some_iff.mp header
    exact congrArg (fun h : Header shape.configuration shape.logT => h.finalPc) eq
  have sail := ((admissibleRun_iff_machine shape inst steps states).mp ⟨execution, finalPc⟩).2
  have selected := (MachineProof.atDimensions inst (fun w rows =>
    Machine.Run.AdmissibleSailRun inst.source (ramImage inst.base) w rows inst.statement.panic
      (ProtectedWord inst.base.protectedWords) steps states)).mpr sail
  have cover := (MachineProof.atDimensions inst (fun window _ =>
    ∀ k, Rv64i.CodeWord inst.source window k → ProtectedWord inst.base.protectedWords k)).mpr
    (source_rows_and_code_protected shape inst).2.2.2
  have valid := (MachineProof.selectedRows inst).2
  obtain ⟨σ, trace, reps, kept⟩ := Machine.Run.machine_trace valid.programAligned cover selected
  have pc := Option.some.inj ((reps (Fin.last steps)).pc.symm.trans selected.halts.1)
  obtain ⟨runs, _⟩ :=
    Machine.Run.pad_trace trace (by rw [pc]; exact selected.halts.2.1) kept bound
  obtain ⟨low, flag⟩ := MachineProof.windowFields inst
  exact ⟨_, flag, valid.admissible, valid.pcRange, by rw [low]; exact valid.rows,
    valid.rows.admitted, runs, trace.halts, pc.symm, trace.outputs⟩

section Encoding

open Rv64i
open Bytecode (Configuration BytecodeRow BaseWords SourceParts stores)
open Tables (PublicRows logKRam logKBytecode)
open private register_no_access from BinaryJoltQed.Constraints.Run.Proofs.Registers
open private lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private committedChecks from BinaryJoltQed.Piop.Integer.Proofs.Configured

/-- Aligned accesses obey the RV64I lane equations, including the zero write to x0. -/
private theorem alignedRegisterStep {K : ℕ} {cfg : Configuration} {prog : Program}
    {w : Window K} {σ τ : State K} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {i : Instr} (lines : cfg.BaseLines)
    (lower : Rv64i.Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Rv64i.Configured.laneWords cfg w.lowestAddress bc base parts))
    (integer : Rv64i.Configured.IntegerRecord bc base) (even : base.nextPc.getLsbD 0 = false)
    (executed : exec w i σ = some τ) (r : Reg) :
    τ.read r = σ.read r ^^^ (if r = bc.rd.setWidth 5 ∧ stores bc = false then parts.inc else 0) := by
  have update : exec w i σ = some (post σ bc base parts ob.ramIndex) ∧
      (bc.rd.setWidth 5 = 0 → base.rdWriteValue = 0 ∨ stores bc = true) := by
    cases access : i.isAccess with
    | false =>
      obtain ⟨eq, zero⟩ := register_no_access lines.2 lower ob lane integer access even
      exact ⟨eq, fun h => Or.inl (zero h)⟩
    | true =>
      have ordinary : i.inM = false := by cases i <;> first | rfl | contradiction
      rw [(lower_of_base_instruction _ _ _ _ ordinary).1] at lower
      cases lower
      rw [Rv64i.Configured.laneWords_of_baseLines lines] at lane
      have decoded := (Rv64i.laneWords_relation _ _ _ _ ob.pos).mp lane
      refine ⟨access_exec prog w σ i access base parts ob decoded, ?_⟩
      intro dest
      cases i with
      | load =>
        rw [rowOf_load_rd] at dest
        exact Or.inl (((load_decoded ..).mp decoded).2.1.trans (ite_eq_left dest))
      | store => exact Or.inr (rowOf_store_stores ..)
      | _ => contradiction
  rw [← Option.some.inj (update.1.symm.trans executed)]
  apply Run.read_post ob _ r
  intro hs hd
  have zero := (update.2 hd).resolve_right (by simp [hs])
  simpa [zero, ob.rdPre, hd, hs] using ob.rdWrite.symm

open Protocol.Tables (fetch regVal incTable wordBit)
open BinaryJoltQed.Run (regOf regOf_eq initialState)
open BinaryJoltQed.Run.Sound (regAt regAt_zero regAt_succ regVal_eq_regAt)

variable {cfg : Configuration} {logT : ℕ} {widths : Layout.ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {final : State (2 ^ logKRam widths)}
  {table : Fin (2 ^ logT) → Fin 256 → Bool} {straddle : List StraddleRecord}
  {integer : List MRecord} {encode : IntegerEncoder}
  (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
  (honest : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT)
    table straddle integer)

include prem honest in
/-- Induction over run prefixes identifies the register history with the architectural reads. -/
private theorem encodedRegister (ordinary : cfg.ap = false) (r : Fin 32) (b : Fin 64) :
    ∀ n ≤ 2 ^ logT, ∀ σ, run prog w n (initialState pub) = some σ →
      regAt widths (boolTable table) pub r b n = wordBit (σ.read (regOf r)) b := by
  intro n
  induction n with
  | zero =>
    intro _ σ before
    cases Option.some.inj before
    simp [regAt_zero, wordBit, initialState, State.read, Protocol.Tables.ofBool]
  | succ n ih =>
    intro hn τ after
    have lt : n < 2 ^ logT := hn
    obtain ⟨σ, before⟩ := Run.run_prefix prog w _ τ after (Nat.le_succ n)
    obtain ⟨i, bc, base, parts, hf, lower, ob, lane, int, row, _, cross⟩ :=
      honest.cycles ⟨n, lt⟩ σ before
    obtain ⟨even, k, stored, read⟩ := encoded_fetch prem hf lower ob row
    obtain ⟨_, i', hf', executed, _⟩ := (step_eq_some_iff _ _ _ _).mp
      (Run.run_step prog w _ σ τ before after)
    cases Option.some.inj (hf'.symm.trans hf)
    have step : τ.read (regOf r) = σ.read (regOf r) ^^^
        (if regOf r = bc.rd.setWidth 5 ∧ stores bc = false then parts.inc else 0) := by
      cases hz : cfg.zicclsm with
      | true => exact register_step ⟨hz, ordinary⟩ lower ob lane int even executed straddle n cross _
      | false => exact alignedRegisterStep ⟨hz, ordinary⟩ lower ob lane int even executed _
    rw [regAt_succ _ _ _ _ _ _ lt, ih lt.le σ before, step, read_inc row]
    simp only [wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor, Protocol.Tables.rdWa,
      Protocol.Tables.store, read, stored.rd, stored.store, store_digit, Run.one_add_ofBool,
      Run.ofBool_getLsbD_ite, ← regOf_eq stored.rd_lt]
    by_cases e : r.val = bc.rd.toNat <;> cases stores bc <;> simp [e, Protocol.Tables.ofBool]

include prem honest in
/-- Fetches give both operands and the increment recovers the full destination. -/
private theorem encodedBase (ordinary : cfg.ap = false) {j : Fin (2 ^ logT)}
    {σ : State (2 ^ logKRam widths)} {i : Instr} {bc : BytecodeRow} {base : BaseWords}
    {parts : SourceParts} (before : run prog w j.val (initialState pub) = some σ)
    (hf : prog σ.pc = some i) (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (row : table j = Run.committedRow widths ((σ.pc - pub.pcBase).toNat / 4) parts) :
    let native := Protocol.laneBase table widths pub j
    native.rs1Value = base.rs1Value ∧ native.rs2Value = base.rs2Value ∧
      native.rdWriteValue = base.rdWriteValue := by
  obtain ⟨_, k, stored, read⟩ := encoded_fetch prem hf lower ob row
  have get (x : BitVec 8) (hx : x.toNat < 32) (b : Fin 64) :
      ∑ u : Fin 32, (Protocol.Tables.ofBool (decide (u.val = x.toNat)) : ZMod 2) *
        regVal widths (boolTable table) pub u b j = wordBit (σ.read (x.setWidth 5)) b := by
    simp only [Protocol.Tables.ofBool, decide_eq_true_eq]
    rw [Run.sum_indicator _ _ hx, regVal_eq_regAt,
      encodedRegister prem honest ordinary _ b j.val j.isLt.le σ before, (regOf_eq hx _).mp rfl]
  dsimp only [Protocol.laneBase]
  refine ⟨Run.Sound.wordOf_eq_of_bits fun b => ?_, Run.Sound.wordOf_eq_of_bits fun b => ?_,
    Run.Sound.wordOf_eq_of_bits fun b => ?_⟩
  · simp only [Protocol.Tables.rs1, Protocol.Tables.rs1Ra, read, stored.rs1, ob.rs1]
    exact get _ stored.rs1_lt b
  · simp only [Protocol.Tables.rs2, Protocol.Tables.rs2Ra, read, stored.rs2, ob.rs2]
    exact get _ stored.rs2_lt b
  · simp only [Protocol.Tables.rdPre, Protocol.Tables.rdWa, read, stored.rd, get _ stored.rd_lt,
      Protocol.Tables.store, stored.store, store_digit, read_inc row, ob.rdWrite, ob.rdPre]
    simp only [wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor]
    cases stores bc <;> simp [Protocol.Tables.ofBool, CharTwo.add_self_eq_zero]

/-- The selected public row and the record list agree on both the opcode and advice parity. -/
private theorem adviceAt (j : Fin (2 ^ logT))
    (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
    (enc : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT)
      table straddle integer) :
    let row := Constraints.Run.laneRow cfg table widths pub j
    (∀ r ∈ mRecordsAt integer j.val, row.variant = some .ADVICE ∧
      row.imm.toNat = (Integer.Records.MOpcode.index r.op).val) ∧
    (mRecordsAt integer j.val).length % 2 = (decide (row.variant = some .ADVICE)).toNat := by
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt.le
  obtain ⟨i, bc, _, _, hf, lower, ob, _, _, row, records, _⟩ := enc.cycles j σ before
  obtain ⟨k, bc', pc, lower', stored⟩ := prem.rows _ _ hf
  cases Option.some.inj (lower'.symm.trans lower)
  rw [← pc, Run.pc_row prem.pcRange] at row
  obtain ⟨_, selected⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths table j
    (fun c hc => by
      rw [row]
      exact Run.committedRow_oneHot widths prem.admissible _ _ c (by simp [Layout.constraintChunks, hc]))
  have idx : Layout.bytecodeIndex widths (table j) = k.val := by
    rw [row, Run.bytecodeIndex_committedRow widths prem.admissible _ _ k.isLt]
  have read := fun f => (selected f).trans (congrArg f (Fin.ext idx : _ = k))
  have code := MachineProof.adviceCode lower
  dsimp only
  rw [laneRow_of_storesRow cfg table widths pub _ k i bc j (by rw [pc]; exact lower) stored read]
  cases active : activeMOp i <;> rw [active] at code records
  · simp [records, code]
  · simp [records.2, code.1, code.2]

include prem in
/-- The committed advice and the three virtual words satisfy the arithmetic and sparse checks. -/
private theorem virtualChecks (ordinary : cfg.ap = false)
    (enc : HonestEncoding cfg Integer.encodeIntegerFields widths pub prog w (initialState pub)
      (2 ^ logT) table straddle integer) (r : MRecord) (mem : r ∈ integer) :
    ∃ bound, Integer.recordChecks (r.committed.virtualize table widths pub bound) := by
  have bound := enc.integerInTrace r mem
  refine ⟨bound, ?_⟩
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs bound.le
  let j : Fin (2 ^ logT) := ⟨_, bound⟩
  obtain ⟨i, bc, base, parts, hf, lower, ob, _, int, row, hm, _⟩ := enc.cycles j σ before
  have here : r ∈ mRecordsAt integer j.val := by simp [mRecordsAt, j, mem]
  split at hm
  · rename_i op active
    rw [hm.2, List.mem_singleton] at here
    have native := encodedBase prem enc ordinary before hf lower ob row
    have decoded := Run.laneParts_committedRow widths prem.admissible table j _ _ row
      ob.ramIndex ob.pos
    have recover := virtualize_record j op base
      (Integer.encodeIntegerFields op base.rs1Value base.rs2Value)
      (pub := pub) (widths := widths) (table := table) native (by rw [decoded]; exact hm.1)
    have transfer (x : MRecord) (same : x = r) (hx : x.cycle < 2 ^ logT)
        (recovered : x.committed.virtualize table widths pub hx = x.withCommittedAdvice) :
        r.committed.virtualize table widths pub bound = r.withCommittedAdvice := by
      subst x
      exact recovered
    have eq := transfer _ here.symm j.isLt recover
    rw [eq, ← committedChecks, here, active_result lower int active]
    cases op <;> exact Integer.mulDivClassEquations_complete _ _ _ _
  · rw [hm] at here
    contradiction

end Encoding

-- CHECK: crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new
/-- On every honest table of a run, the M records pass the opcode checks and give each
`ADVICE` cycle odd parity. -/
theorem m_encodes : FamilyEncodes .m := by
  intro shape inst steps sheets relation header honest
  obtain ⟨_, prem⟩ := paddedRun inst steps relation header
  obtain ⟨table, rs, ms, enc, rfl⟩ := honest.encoding
  obtain ⟨states, execution, _⟩ := relation.run
  obtain ⟨mCount, sCount⟩ := MachineProof.census inst execution relation.withinTrace
  obtain ⟨integer, straddle⟩ := counts_of_honestHeader shape inst steps states
    relation.withinTrace execution header
  obtain ⟨mi, msCount, _⟩ :=
    honest_record_counts _ _ _ _ _ _ _ _ _ _ _ _ prem.runs enc
  have fits : inst.witnessGeometry.Fits rs ms :=
    ⟨fun op => (mi op).trans ((mCount op).trans ((integer op).1.symm.trans (integer op).2)),
      fun fam => (msCount fam).trans_le ((sCount fam).trans_le
        ((straddle fam).1.symm.trans_le (straddle fam).2))⟩
  let sheets := inst.placeRecords table rs ms
  obtain ⟨cover, _, _, project⟩ := witnessGeometry_lawful shape inst
  have proj := project table rs ms fits
    (honest_records_representable _ _ _ _ _ _ _ _ _ _ _ _ prem.runs enc)
    (honestEncoding_trace_fields shape inst _ _ _ _ _ _ _ prem.runs enc)
  have agree : NativeAgree inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩) table :=
    fun j c hc => proj.native j c (hc.trans_le cover)
  have perm : ((inst.decodeInteger sheets).map MRecord.committed).Perm
      (ms.map MRecord.committed) := proj.integer
  change IntegerIdentities inst sheets
  unfold IntegerIdentities
  dsimp only
  rw [agree.row (publicRows inst) shape.configuration]
  constructor
  · intro r mem
    have member : r.committed ∈ (inst.decodeInteger sheets).map MRecord.committed :=
      List.mem_map_of_mem mem
    obtain ⟨orig, horig, same⟩ := List.mem_map.mp (perm.mem_iff.mp member)
    have ordinary := Router.Slots.Routing.no_expansion _ inst.admitted.validRegistration.1
    obtain ⟨bound, ok⟩ := virtualChecks prem ordinary enc orig horig
    have pointer : orig.cycle = r.cycle := congrArg CommittedMRecord.cycle same
    have opcode : orig.op = r.op := congrArg CommittedMRecord.op same
    have inside : r.cycle < 2 ^ shape.logT := by rw [← pointer]; exact bound
    have here : orig ∈ mRecordsAt ms r.cycle := by simp [mRecordsAt, horig, pointer]
    obtain ⟨variant, imm⟩ := (adviceAt ⟨r.cycle, inside⟩ prem enc).1 orig here
    rw [opcode] at imm
    refine ⟨inside, variant, imm, ?_⟩
    have transfer (record : CommittedMRecord) (eq : record = orig.committed)
        (h : record.cycle < 2 ^ shape.logT) :
        Integer.recordChecks (record.virtualize table inst.admitted.widths (publicRows inst) h) := by
      subst record
      exact ok
    have checked := transfer r.committed same.symm inside
    simpa only [CommittedMRecord.virtualize, (agree.words (publicRows inst) rs).1, agree.parts]
      using checked
  · intro j
    have length := (perm.filter (fun r => r.cycle == j.val)).length_eq
    simp only [List.filter_map, Function.comp_def, MRecord.committed, List.length_map] at length
    exact (congrArg (· % 2) length).trans (adviceAt j prem enc).2

section Extraction

open Verifier.Transcript (F128)

open Rv64i hiding ofBool
open Bytecode (Configuration BytecodeRow BaseWords SourceParts stores)
open Tables (logKRam logKBytecode PublicRows ofBool)
open MachineProof (Selected selectedRows adviceCode adviceRecord)
open Run.Sound (regAt regAt_zero regAt_succ regVal_eq_regAt pcAt nextPc_eq
  post_read ofNat_reg_eq_zero ofNat_reg_inj setWidth_ofNat_reg wordOf_zero
  wordOf_add wordOf_mul wordOf_eq_of_bits bitHom_injective)
open private validSelection integerEntries loadsAdmitted discard from
  BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries
open private integerBound from BinaryJoltQed.Piop.Composition.Proofs.Machine.Replay
open private classRepresentative from BinaryJoltQed.Spec.Proofs.RunHeader
open private classOf from BinaryJoltQed.Spec.Proofs.Counts
open private lower_of_base_instruction cycleRelation_m_iff from BinaryJoltQed.Cycle.M

variable {shape : Shape} (inst : Instance shape) (sheets : Witness shape)

/-- The control residual excludes an invalid row at the one-hot bytecode address. -/
private theorem selectedAt (base : BaseIdentities inst sheets) (j : Fin (2 ^ shape.logT)) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let w := inst.admitted.widths
    let pub := publicRows inst
    ∃ k i row, Layout.bytecodeIndex w (B j) = k.val ∧ inst.source (pub.pc k) = some i ∧
      Rv64i.Configured.lower shape.configuration inst.base.lowestAddress.toBitVec
        (pub.pc k) i = some row ∧ Constraints.Run.StoresRow shape.configuration pub k row := by
  intro B w pub
  have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) base.2.1
  have valid := (selectedRows inst).2
  obtain ⟨bound, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) w B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have hv := validSelection valid.encoded B (inst.decodeStraddle sheets) (routes inst)
    j ⟨_, bound⟩ read (base.1 1 j)
  obtain ⟨i, bc, hf, lower, stored⟩ := valid.lists _ hv
  exact ⟨_, i, bc, rfl, hf, lower, stored⟩

/-- The PC history depends only on the entry PC and the next-PC columns. -/
private theorem extractedPc (base : BaseIdentities inst sheets) (n : ℕ)
    (bound : n ≤ 2 ^ shape.logT) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    (stateAt shape.configuration inst.admitted.widths B (inst.decodeStraddle sheets)
      (publicRows inst) n).pc = pcAt inst.admitted.widths B (publicRows inst) n := by
  intro B
  cases n with
  | zero =>
    have entry : EntryPc inst.admitted.widths (boolTable B) (publicRows inst) := by
      have mapped : traceBits (shape := shape) sheets = Tables.mapTable Tables.bitHom (boolTable B) :=
        Tables.embed_eq_mapTable B
      intro i
      apply bitHom_injective (F := F128)
      rw [← Tables.pc_map, ← mapped, Tables.map_wordBit, base.2.2.1]
    simp only [pcAt, dite_eq_left (Nat.two_pow_pos shape.logT)]
    exact (wordOf_eq_of_bits entry).symm
  | succ n =>
    have lt : n < 2 ^ shape.logT := bound
    let j : Fin (2 ^ shape.logT) := ⟨n, lt⟩
    rw [stateAt, dite_eq_left lt]
    simp only [cycleState, stepWithRecords, Run.postTotal]
    rw [dite_eq_left (laneParts_ramIndex_lt B inst.admitted.widths ⟨n, lt⟩), post_pc]
    exact nextPc_eq inst.admitted.widths B (publicRows inst) j

/-- The extracted PC fetches the instruction lowered to the selected row. -/
private theorem fetchedAt (base : BaseIdentities inst sheets) (j : Fin (2 ^ shape.logT)) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let w := inst.admitted.widths
    let pub := publicRows inst
    let pc := pcAt w B pub j.val
    let row := Constraints.Run.laneRow shape.configuration B w pub j
    ∃ i, inst.source pc = some i ∧
      Rv64i.Configured.lower shape.configuration (machineWindow inst).lowestAddress pc i =
        some row ∧ Tables.store w (boolTable B) pub j = ofBool (stores row) := by
  intro B w pub pc row
  obtain ⟨k, i, bc, addr, hf, lower, stored⟩ := selectedAt inst sheets base j
  have hot : Machine.Run.Hot w B := hot_of_embed B w (fun _ _ => rfl) base.2.1
  obtain ⟨_, selected⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) w B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have read (f : Fin (2 ^ logKBytecode w) → ZMod 2) :
      Tables.fetch w (boolTable B) f j = f k := (selected f).trans (congrArg f (Fin.ext addr))
  have pcEq : pc = pub.pc k := by
    simp only [pc, pcAt, dite_eq_left j.isLt, Tables.pc, read]
    exact wordOf_wordBit _
  have rowEq : row = bc := laneRow_of_storesRow _ _ _ _ _ _ _ _ _ lower stored read
  rw [pcEq, rowEq, (MachineProof.windowFields inst).1]
  refine ⟨i, hf, lower, ?_⟩
  rw [Tables.store, read, stored.store, store_digit]

/-- Each active Sail cycle has its own pointer in the decoded opcode bucket. -/
private theorem replayCounts (base : BaseIdentities inst sheets) (integer : IntegerIdentities inst sheets)
    (states : Fin (replay inst sheets + 1) → SailState) (rep : ReplayedBy inst sheets states)
    (index : Fin Verifier.mClassCount) :
    integerCount inst.source states index ≤ inst.admitted.header.integerCount index := by
  classical
  obtain ⟨op, rfl⟩ := classRepresentative index
  rw [(acceptedFields inst).1]
  refine le_trans ?_ (integerBound inst sheets op)
  let bucket := (inst.decodeInteger sheets).filter fun r => decide (r.op = op)
  have bound : replay inst sheets ≤ 2 ^ shape.logT := by
    unfold replay
    split
    · rename_i found
      exact Nat.le_of_lt_succ (Nat.find_spec found).choose
    · exact le_rfl
  unfold integerCount
  refine le_trans ?_ ((List.toFinset_card_le (bucket.map MRecord.cycle)).trans_eq (List.length_map _))
  apply Finset.card_le_card_of_injOn Fin.val
  · intro j hj
    have hit := (Finset.mem_filter.mp hj).2
    let cycle : Fin (2 ^ shape.logT) := ⟨j.val, j.isLt.trans_le bound⟩
    obtain ⟨i, fetch, lower, _⟩ := fetchedAt inst sheets base cycle
    have pc := (rep j.castSucc (Nat.lt_succ_of_lt cycle.isLt)).pc
    unfold extractedTrace Constraints.Run.extract traceBits at pc
    rw [Run.Sound.boolOf_embed] at pc
    simp only [Fin.val_castSucc] at pc
    rw [extractedPc inst sheets base j.val cycle.isLt.le] at pc
    change inst.source (pcAt inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩)
      (publicRows inst) j.val) = some i at fetch
    simp only [fetchedInstruction, sailPc, pc, Option.bind_some, fetch, classOf] at hit
    obtain ⟨op', active, same⟩ := Option.map_eq_some_iff.mp hit
    cases opcodeIndexInjective same
    have code := adviceCode lower
    rw [active] at code
    obtain ⟨r, mem, ptr, imm, _⟩ := adviceRecord inst sheets integer cycle code.1
    have eq : r.op = op := opcodeIndexInjective (Fin.ext (imm.symm.trans code.2))
    exact List.mem_toFinset.mpr (List.mem_map.mpr
      ⟨r, List.mem_filter.mpr ⟨mem, decide_eq_true eq⟩, ptr⟩)
  · exact fun _ _ _ _ eq => Fin.ext eq

/-- The aligned load equation also forces a discarded write to zero. -/
private theorem discardAligned {cfg : Configuration} (lines : cfg.BaseLines)
    {low pc : Word} {i : Instr} {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    (lower : Rv64i.Configured.lower cfg low pc i = some row)
    (pos : parts.pos.toNat < 64)
    (lane : Lane.CycleRelation (Rv64i.Configured.laneWords cfg low row base parts))
    (dest : row.rd.setWidth 5 = 0) (notStore : stores row = false) :
    base.rdWriteValue = 0 := by
  cases access : i.isAccess with
  | false =>
    have width := Rv64i.Configured.access_width_eq_none_of_lower_of_no_access lower access
    rw [Rv64i.Configured.lane_words_of_no_access lines.2 width] at lane
    let extended := { Configuration.rv64i with m := cfg.m, zicclsm := true }
    have unchanged : extended.ZicclsmLines := by
      unfold extended
      cases cfg.m <;> exact ⟨rfl, rfl⟩
    refine discard unchanged (i := i) (pc := pc) (low := low) lower pos ?_ dest notStore
    rw [Rv64i.Configured.lane_words_of_no_access unchanged.2 width]
    exact lane
  | true =>
    have mul : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ mul).1] at lower
    cases lower
    have decoded := (Rv64i.Configured.laneWords_relation _ _ _ _ _ pos).mp lane
    cases i with
    | load op rd a imm =>
      rw [Rv64i.Configured.decodedRelation_of_baseLines lines] at decoded
      rw [Rv64i.rowOf_load_rd] at dest
      rw [((Rv64i.load_decoded _ _ _ _ _ _ _ _).mp decoded).2.1,
        ite_eq_left dest]
    | store => simp at notStore
    | _ => contradiction

section Registers

open Run.Sound (regAt regAt_succ regAt_zero regVal_eq_regAt)
variable {T : ℕ} {w : Layout.ChunkWidths} {pub : PublicRows (logKRam w) (logKBytecode w)}
  {cfg : Configuration} {low : Word} {rs : List StraddleRecord}
  {B : Fin T → Fin 256 → Bool}

/-- The register scan starts at zero. Each write to x0 is gated off or has zero result. -/
private theorem zeroRegister (ordinary : cfg.ap = false) (hot : Machine.Run.Hot w B)
    (selected : Selected cfg low w B pub)
    (lanes : ∀ j, Lane.Holds (Constraints.Run.laneWitness rs B w pub cfg low j))
    (b : Fin 64) (n : ℕ) (hn : n ≤ T) :
    regAt w (boolTable B) pub 0 b n = 0 := by
  induction n with
  | zero => exact regAt_zero ..
  | succ n ih =>
    have lt : n < T := hn
    let j : Fin T := ⟨n, lt⟩
    obtain ⟨k, i, row, addr, lower, stored⟩ := selected j
    obtain ⟨_, read⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) w B j
      (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
    have fetch (f : Fin (2 ^ logKBytecode w) → ZMod 2) :
        Tables.fetch w (boolTable B) f j = f k := (read f).trans (congrArg f (Fin.ext addr))
    have rd (u : Fin 32) : Tables.rdWa w (boolTable B) pub u j =
        if u.val = row.rd.toNat then 1 else 0 := by
      rw [Tables.rdWa, fetch, stored.rd]
      simp [ofBool]
    rw [regAt_succ _ _ _ _ _ _ lt, rd]
    by_cases dest : (0 : Fin 32).val = row.rd.toNat
    · rw [ite_eq_left dest, one_mul]
      cases store : stores row with
      | true =>
        have gate : Tables.store w (boolTable B) pub j = 1 := by
          rw [Tables.store, fetch, stored.store, store_digit, store]
          rfl
        rw [gate, CharTwo.add_self_eq_zero, zero_mul, add_zero, ih lt.le]
      | false =>
        have lane := (Lane.holds_witness_iff _).mp (lanes j)
        rw [laneRow_of_storesRow _ _ _ _ _ _ _ _ _ lower stored fetch] at lane
        have value : (Constraints.Run.laneBase rs B w pub j).rdWriteValue = 0 := by
          have zero := ((Run.regOf_eq stored.rd_lt 0).mp dest).symm
          cases hz : cfg.zicclsm with
          | true => exact discard ⟨hz, ordinary⟩ lower (laneParts_pos_lt B w j) lane zero store
          | false => exact discardAligned ⟨hz, ordinary⟩ lower (laneParts_pos_lt B w j) lane zero store
        have bits := congrArg (fun x : Word => x.getLsbD b) value
        change (wordOf (fun t => Tables.rdPre w (boolTable B) pub t j +
          (1 + Tables.store w (boolTable B) pub j) * Tables.incTable (boolTable B) t j)).getLsbD b =
            (0 : Word).getLsbD b at bits
        have pre : Tables.rdPre w (boolTable B) pub b j = regAt w (boolTable B) pub 0 b n := by
          simp only [Tables.rdPre, rd, ← dest, ← Fin.ext_iff]
          simp [regVal_eq_regAt, j]
        rw [Run.Sound.getLsbD_wordOf, pre] at bits
        exact (by decide : ∀ x : ZMod 2, decide (x = 1) = false → x = 0) _
          (bits.trans (by simp [BitVec.getLsbD]))
    · rw [ite_eq_right dest, zero_mul, zero_mul, add_zero, ih lt.le]

end Registers

/-- The native register selectors read one register each at every selected instruction. -/
private theorem registerReads {T : ℕ} {w : Layout.ChunkWidths} {pub : PublicRows (logKRam w) (logKBytecode w)}
    {cfg : Configuration} {low : Word} {B : Fin T → Fin 256 → Bool}
    (hot : Machine.Run.Hot w B) (selected : Selected cfg low w B pub) :
    RegisterReads w (boolTable B) pub := by
  rw [registerReads_iff_oneHot]
  intro j
  obtain ⟨k, _, row, addr, _, stored⟩ := selected j
  obtain ⟨_, fetch⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) w B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  have read (f : Fin (2 ^ logKBytecode w) → ZMod 2) :
      Tables.fetch w (boolTable B) f j = f k := (fetch f).trans (congrArg f (Fin.ext addr))
  refine ⟨⟨_, stored.rs1_lt⟩, ⟨_, stored.rs2_lt⟩, ⟨_, stored.rd_lt⟩, ?_, ?_, ?_⟩ <;> intro u
  · rw [Tables.rs1Ra, read, stored.rs1]
    simp [Fin.ext_iff, ofBool]
  · rw [Tables.rs2Ra, read, stored.rs2]
    simp [Fin.ext_iff, ofBool]
  · rw [Tables.rdWa, read, stored.rd]
    simp [Fin.ext_iff, ofBool]

/-- At an M cycle there are no RAM records and the arithmetic result gives the write. -/
private theorem integerStep {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
    {σ : State K} {i : Instr} {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {records : List StraddleRecord} {j : ℕ}
    (aligned : prog.Aligned) (hf : prog σ.pc = some i) (mul : i.inM = true)
    (lower : Rv64i.Configured.lower cfg w.lowestAddress σ.pc i = some row)
    (lane : Lane.CycleRelation (Rv64i.Configured.laneWords cfg w.lowestAddress row base parts))
    (int : Rv64i.Configured.IntegerRecord row base)
    (rs1 : base.rs1Value = σ.read (row.rs1.setWidth 5))
    (rs2 : base.rs2Value = σ.read (row.rs2.setWidth 5))
    (pre : base.rdPreValue = σ.read (row.rd.setWidth 5))
    (write : base.rdWriteValue = base.rdPreValue ^^^ (if stores row then 0 else parts.inc))
    (idx : parts.ramIndex.toNat < K) (pos : parts.pos.toNat < 64)
    (listed : (prog base.nextPc).isSome)
    (empty : StraddleRecord.recordsAt records j = []) :
    step prog w σ = some (stepWithRecords σ row (Run.stateBase σ row parts base.nextPc)
      parts records j) := by
  let words := { base with ramReadValue := σ.ram ⟨_, idx⟩, prevAddress := 0, prevFT2 := 0 }
  have ob : Obligations prog w σ row words parts :=
    ⟨rs1, rs2, pre, write, idx, rfl, listed, pos⟩
  have rel : Lane.CycleRelation (Rv64i.Configured.laneWords cfg w.lowestAddress row words parts) := by
    unfold Rv64i.Configured.lower at lower
    split at lower
    · contradiction
    cases i <;> try contradiction
    all_goals
      dsimp only [rowOf] at lower
      cases lower
      have checked := (cycleRelation_m_iff _ _ _ _ _ _ _ _ base parts pos).mp lane
      apply (cycleRelation_m_iff _ _ _ _ _ _ _ _ words parts pos).mpr
      exact ⟨checked.1, checked.2⟩
  have arg : Rv64i.Configured.IntegerRecord row words := by
    exact int
  have executed := Rv64i.Configured.exec_of_cycle_m cfg prog w σ i mul row lower words parts ob rel arg
  rw [Run.Sound.stateBase_eq ob base.nextPc rfl rfl rfl]
  have update : stepWithRecords σ row words parts records j = post σ row words parts idx := by
    simp [stepWithRecords, recordDelta, empty, Run.postTotal, idx]
  rw [update]
  refine (step_eq_some_iff ..).mpr ⟨(aligned _ _ hf).1, i, hf, executed, ?_⟩
  obtain ⟨_, next⟩ := Option.isSome_iff_exists.mp listed
  rw [post_pc]
  exact ⟨(aligned _ _ next).1, listed⟩

/-- Register history is independent of RAM increments, including increments from crossing stores. -/
private theorem registerHistory {logT : ℕ} {cfg : Configuration} {widths : Layout.ChunkWidths}
    {B : Fin (2 ^ logT) → Fin 256 → Bool} {records : List StraddleRecord}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)}
    (reads : RegisterReads widths (boolTable B) pub)
    (zero : ∀ j i, Tables.regVal widths (boolTable B) pub 0 i j = 0)
    (storeAt : ∀ j, Tables.store widths (boolTable B) pub j =
      ofBool (stores (Constraints.Run.laneRow cfg B widths pub j)))
    (n : ℕ) (bound : n ≤ 2 ^ logT) :
    ∀ r : Fin 32, r ≠ 0 → (stateAt cfg widths B records pub n).read (BitVec.ofNat 5 r.val) =
      wordOf (fun i => regAt widths (boolTable B) pub r i n) := by
  induction n with
  | zero =>
    intro r _
    simp only [regAt_zero, wordOf_zero, stateAt, State.read, Run.initialState, ite_self]
  | succ n ih =>
    have lt : n < 2 ^ logT := bound
    let j : Fin (2 ^ logT) := ⟨n, lt⟩
    let σ := stateAt cfg widths B records pub n
    let row := Constraints.Run.laneRow cfg B widths pub j
    let parts := laneParts B widths j
    let base := Run.stateBase σ row parts (pcAt widths B pub (j.val + 1))
    have idx := Protocol.laneParts_ramIndex_lt B widths j
    have native : stateAt cfg widths B records pub (n + 1) =
        stepWithRecords σ row base parts records n := by
      rw [stateAt, dite_eq_left lt]
      unfold base
      rw [← nextPc_eq]
      rfl
    obtain ⟨_, _, rd, h₁, h₂, h₃, _⟩ := reads j
    have dest : row.rd = BitVec.ofNat 8 rd.val :=
      (Protocol.laneRow_registers B widths pub j _ _ _ h₁ h₂ h₃).2.2
    have store := storeAt j
    have read (r : Fin 32) :
        σ.read (BitVec.ofNat 5 r.val) = wordOf fun i => regAt widths (boolTable B) pub r i n := by
      by_cases hr : r = 0
      · subst r
        have zero (i : Fin 64) : regAt widths (boolTable B) pub 0 i n = 0 :=
          (regVal_eq_regAt widths (boolTable B) pub 0 i j).symm.trans (zero j i)
        simp [zero, wordOf_zero]
      · exact ih lt.le r hr
    have postEq : Run.postTotal σ row base parts = post σ row base parts idx := by
      rw [Run.postTotal, dite_eq_left idx]
    rw [native]
    intro r hr
    change (Run.postTotal σ row base parts).read _ = _
    have update (i : Fin 64) : regAt widths (boolTable B) pub r i (n + 1) =
        regAt widths (boolTable B) pub r i n +
          (if r = rd then 1 else 0) * (1 + ofBool (stores row)) *
            Protocol.Tables.incTable (boolTable B) i j := by
      rw [regAt_succ _ _ _ _ _ _ lt, h₃, store]
    rw [postEq, post_read, ite_eq_right (fun e => hr (ofNat_reg_eq_zero e)), dest,
      setWidth_ofNat_reg]
    simp only [update]
    by_cases e : r = rd
    · subst r
      rw [ite_eq_left rfl]
      change σ.read (row.rd.setWidth 5) ^^^ (if stores row then 0 else parts.inc) = _
      rw [dest, setWidth_ofNat_reg, read, wordOf_add]
      cases hs : stores row <;>
        simp [ofBool, CharTwo.add_self_eq_zero, wordOf_zero, Run.Sound.incWord (widths := widths),
          parts]
    · rw [ite_eq_right (fun eq => e (ofNat_reg_inj eq)), read]
      simp [e]

-- Comparing the extracted state with the routed lane unfolds both register and RAM histories.
set_option maxHeartbeats 500000 in
/-- Combine the selected row, the register history and the absence of a crossing at this cycle. -/
private theorem stepAtM (base : BaseIdentities inst sheets) (records : StraddleIdentities inst sheets)
    (integer : IntegerIdentities inst sheets) (j : Fin (2 ^ shape.logT))
    (family : cycleFamily inst sheets j = .m) : StepsAt inst sheets j := by
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let widths := inst.admitted.widths
  let pub := publicRows inst
  let cfg := shape.configuration
  let rs := inst.decodeStraddle sheets
  let σ := stateAt cfg widths B rs pub j.val
  have ordinary := Router.Slots.Routing.no_expansion _ inst.admitted.validRegistration.1
  have hot : Machine.Run.Hot widths B := hot_of_embed B widths (fun _ _ => rfl) base.2.1
  have selected : Selected cfg inst.base.lowestAddress.toBitVec widths B pub := by
    intro k
    obtain ⟨addr, i, bc, eq, _, lower, stored⟩ := selectedAt inst sheets base k
    exact ⟨addr, i, bc, eq, lower, stored⟩
  have loads : CrossingLoadsAdmitted cfg (routes inst).straddleLoad B widths pub := by
    cases hz : shape.configuration.zicclsm with
    | true => exact loadsAdmitted inst sheets ⟨hz, ordinary⟩ records
    | false =>
      intro _ t cross
      unfold crossingBit Bytecode.BytecodeRow.crossesWord at cross
      split at cross <;> simp [cfg, hz] at cross
  have routing := MachineProof.realizes inst F128 _ B rs hot
    (fun t => by obtain ⟨k, _, bc, addr, _, stored⟩ := selected t; exact ⟨k, bc, addr, stored⟩) loads
  obtain ⟨_, embed, lanes⟩ := (MachineProof.residualsIff routing records).mp base.1
  cases boolBits_eq_of_embed (b₁ := B) embed
  obtain ⟨_, ei, integerAt⟩ := integerEntries inst sheets integer
  cases boolBits_eq_of_embed (b₁ := B) ei
  obtain ⟨_, _, es, checked⟩ := records
  cases boolBits_eq_of_embed (b₁ := B) es
  have reads := registerReads hot selected
  have zero (t : Fin (2 ^ shape.logT)) (i : Fin 64) :
      Tables.regVal widths (boolTable B) pub 0 i t = 0 := by
    rw [regVal_eq_regAt]
    exact zeroRegister ordinary hot selected lanes i t.val t.isLt.le
  have history := registerHistory (records := rs) reads zero
    (fun t => (fetchedAt inst sheets base t).choose_spec.2.2) j.val j.isLt.le
  obtain ⟨i, hf, lower, store⟩ := fetchedAt inst sheets base j
  rw [← extractedPc inst sheets base _ j.isLt.le] at hf lower
  unfold cycleFamily extractedTrace Constraints.Run.extract traceBits at family
  rw [Run.Sound.boolOf_embed, Fin.val_castSucc, hf] at family
  have mul : i.inM = true := by
    cases active : i.inM
    · simp [Family.ofInstr, active] at family
      split at family <;> contradiction
    · rfl
  have noAccess : i.isAccess = false := by cases i <;> first | rfl | contradiction
  have empty := Rv64i.Configured.records_eq_nil_of_no_access
    (Rv64i.Configured.access_width_eq_none_of_lower_of_no_access lower noAccess) (checked j)
  have lane := (Lane.holds_witness_iff _).mp (lanes j)
  rw [← (MachineProof.windowFields inst).1] at lane
  have valid := (selectedRows inst).2
  have listed : (inst.source (Protocol.laneBase B widths pub j).nextPc).isSome := by
    rw [nextPc_eq]
    by_cases lt : j.val + 1 < 2 ^ shape.logT
    · obtain ⟨_, next, _⟩ := fetchedAt inst sheets base ⟨_, lt⟩
      exact Option.isSome_iff_exists.mpr ⟨_, next⟩
    · obtain ⟨fits, f, last, validRow, _⟩ := base.2.2.2.2.2
      obtain ⟨_, _, fetch, _⟩ := valid.lists f validRow
      rw [PublicRows.pc_finalRow fits last] at fetch
      simp only [pcAt, lt, ↓reduceDIte]
      exact Option.isSome_iff_exists.mpr ⟨_, fetch⟩
  have read (r : Fin 32) : σ.read (BitVec.ofNat 5 r.val) =
      wordOf (fun i => Protocol.Tables.regVal widths (boolTable B) pub r i j) := by
    by_cases hr : r = 0
    · subst r
      simp only [zero j, wordOf_zero]
      exact read_zero σ
    · rw [history r hr]
      simp only [regVal_eq_regAt]
  obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, reads⟩ := reads j
  have regs : (Constraints.Run.laneRow cfg B widths pub j).rs1 = BitVec.ofNat 8 r₁.val ∧
      (Constraints.Run.laneRow cfg B widths pub j).rs2 = BitVec.ofNat 8 r₂.val ∧
      (Constraints.Run.laneRow cfg B widths pub j).rd = BitVec.ofNat 8 rd.val :=
    Protocol.laneRow_registers B widths pub j r₁ r₂ rd h₁ h₂ h₃
  obtain ⟨e₁, e₂, e₃⟩ := regs
  unfold StepsAt extractedTrace Constraints.Run.extract traceBits
  rw [Run.Sound.boolOf_embed, Fin.val_succ, stateAt, dite_eq_left j.isLt]
  exact integerStep valid.programAligned hf mul lower lane (integerAt j) (by
    rw [e₁, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).1)) (by
    rw [e₂, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).2.1)) (by
    rw [e₃, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).2.2)) (by
    change wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j +
        (1 + Protocol.Tables.store widths (boolTable B) pub j) *
          Protocol.Tables.incTable (boolTable B) i j) =
      wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j) ^^^ _
    rw [wordOf_add, wordOf_mul, store, Run.Sound.incWord (widths := widths)]
    cases stores (Constraints.Run.laneRow cfg B widths pub j) <;>
      simp [ofBool, CharTwo.add_self_eq_zero, widths])
    (laneParts_ramIndex_lt B widths j) (laneParts_pos_lt B widths j) listed empty

end Extraction

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage
/-- The base, crossing and M claims make every M cycle of the extracted trace a machine step.
Under the base and M claims alone, each M class fits its header count and the BitZ slots on
the replayed Sail states. -/
theorem m_extracts : FamilyExtracts .m := by
  intro shape inst sheets
  refine ⟨stepAtM inst sheets, ?_⟩
  intro base integer _ states rep
  have counts := replayCounts inst sheets base integer states rep
  refine ⟨counts, fun plan mem => ?_⟩
  have valid := inst.admitted.bitzPlanValid
  rw [show inst.admitted.bitzPlan = some plan from mem] at valid
  have choice : selectedPlan inst.admitted.header.integerCapacity = some plan :=
    of_decide_eq_true valid
  have entries : inst.admitted.header.records.valid = true := by
    have admitted := inst.admitted.recordsValid
    simp only [recordsAdmitted, Bool.and_eq_true] at admitted
    exact admitted.1.1.1
  exact (Finset.sum_le_sum fun i _ => (counts i).trans (headerLive _ entries i)).trans
    (selectedSlots choice)

-- CHECK: crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::place_native_prefix
/-- Without M an admitted shape has no BitZ plan and no M placement. -/
theorem m_disabled : FamilyDisabled .m := by
  intro shape inst off
  have absent : shape.bitzPlan = none := by
    cases selected : shape.bitzPlan with
    | none => rfl
    | some plan =>
      obtain ⟨sparse, recovered⟩ := (plan_recovered inst plan selected).2
      have live := recovered_reserved inst sparse (by
        rw [acceptedPlan inst, selected, Option.bind_some]; exact recovered)
      exact absurd (live_configuration inst live).1 (by simp [off])
  obtain ⟨_, _, placed, same⟩ := empty_candidate inst absent
  have empty : shape.placement.integer = none := by rw [← same, candidateLayout placed]
  refine ⟨absent, empty, fun sheets => ?_⟩
  have decoded : inst.decodeInteger sheets = [] := by simp [Instance.decodeInteger, empty]
  refine ⟨decoded, ?_⟩
  simp [IntegerIdentities, decoded, Constraints.Run.mRecordsAt, NoAdviceRows, Bool.toNat]
  exact forall_congr' fun _ => decide_eq_false_iff_not

-- CHECK: crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new
/-- The honest header counts exactly the honest M records of each opcode. -/
theorem m_placed : FamilyPlaced .m := by
  intro shape inst steps relation header op
  obtain ⟨final, prem⟩ := paddedRun inst steps relation header
  obtain ⟨states, execution, _⟩ := relation.run
  obtain ⟨counts, _⟩ := counts_of_honestHeader shape inst steps states relation.withinTrace
    execution header
  have census := (MachineProof.census inst execution relation.withinTrace).1 op
  refine Eq.trans ?_ (census.trans ((counts op).1.symm.trans (counts op).2))
  obtain ⟨_, reached, halt⟩ := machine_halt_of_sail_relation inst steps relation
  have aligned := (MachineProof.selectedRows inst).2.programAligned
  let produce := fun j => (honestCycle inst steps j).bind CycleWitness.integer
  unfold mCount honestIntegerRecords
  rw [filter_length_by_index _ MRecord.cycle (collectedBound MRecord.cycle produce
    (2 ^ shape.logT)), filter_range_count]
  refine Finset.sum_congr rfl fun j hj => ?_
  have lt := Finset.mem_range.mp hj
  obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ prem.runs lt.le
  obtain ⟨next, after⟩ := Run.run_prefix _ _ _ _ prem.runs lt
  have step := Run.run_step _ _ _ _ _ before after
  obtain ⟨_, instr, fetch, executed, _⟩ := (Rv64i.step_eq_some_iff ..).mp step
  obtain ⟨_, row, _, lowered, _⟩ := prem.rows _ _ fetch
  rw [collectedAt MRecord.cycle produce ⟨j, lt⟩]
  simp only [produce, honestCycle, clipped aligned reached halt, before, Option.bind_eq_bind,
    Option.bind_some, fetch, step, lowered]
  cases made : cycleWords (Nat.two_pow_pos _) (machineWindow inst) state next instr row with
  | none =>
    have inactive : activeMOp instr = none := by
      cases instr <;> first | rfl | simp [cycleWords, Rv64i.shiftRoute] at made
    simp [inactive]
  | some pair =>
    obtain ⟨base, parts⟩ := pair
    cases active : activeMOp instr with
    | none => simp [integerAt, active]
    | some opcode =>
      by_cases same : opcode = op <;> simp [integerAt, active, same]

section Coverage

open Interactive Integer.Bridge Verifier.Transcript

/-- Counting the decoded list in a binary field retains multiplicities modulo two. -/
private theorem count_pointers (rs : List MRecord) (j : ℕ) :
    ((mRecordsAt rs j).length : F128) =
      ∑ i : Fin rs.length, if (rs.get i).cycle = j then (1 : F128) else 0 := by
  let hit := fun r : MRecord => if r.cycle = j then (1 : F128) else 0
  have count (xs : List MRecord) : ((mRecordsAt xs j).length : F128) = (xs.map hit).sum := by
    unfold mRecordsAt
    induction xs with
    | nil => simp
    | cons r xs ih =>
      by_cases here : r.cycle = j <;> simp [here, hit, ih, add_comm]
  rw [count]
  conv_lhs => rw [← List.ofFn_get rs, List.map_ofFn, List.sum_ofFn]
  rfl

/-- Each decoded list index contributes once to the live prefix of the coverage sum.
The reserved suffix contributes zero regardless of its size. -/
private theorem live_count_eq {B : OracleBundle} (v : BridgeView B) (d : B.Data)
    (rs : List MRecord) (size : rs.length = v.live)
    (points : ∀ i : Fin rs.length, ∃ j, j.val = (rs.get i).cycle ∧
      PointsTo v d (Fin.castLE (size.le.trans v.live_le) i) j)
    (cycle : Fin (2 ^ v.logT)) :
    ((mRecordsAt rs cycle.val).length : F128) = liveCountTable v d cycle := by
  rw [count_pointers, liveCountTable]
  let rank := Fin.castLE (size.le.trans v.live_le)
  refine Finset.sum_of_injOn rank ?_ (fun _ _ => Finset.mem_univ _) ?_ ?_
  · exact fun _ _ _ _ eq => Fin.ext (congrArg (@Fin.val (2 ^ v.logRecords)) eq)
  · intro r _ outside
    rw [ite_eq_right]
    exact fun live => outside ⟨⟨r.val, live.trans_eq size.symm⟩, Finset.mem_univ _, rfl⟩
  · intro i _
    obtain ⟨j, eq, hit⟩ := points i
    rw [ite_eq_left (show (rank i).val < v.live from i.isLt.trans_eq size), hit, ← eq]
    simp [Fin.ext_iff, eq_comm]

/-- The thirteen advice modes have distinct immediate codes. -/
private theorem immediate_of_mode (word : Rv64i.Word) (op : Integer.Records.MOpcode)
    (mode : modeOfCode word = some (.mul op)) : word.toNat = op.index.val := by
  unfold modeOfCode at mode
  split at mode <;> cases mode <;> assumption

/-- The coverage and membership tests give the selector, opcode and parity on the
original list once the live ranks and their arithmetic checks have been identified. -/
theorem integerIdentities_of_bridge {shape : Shape} (inst : Instance shape) (w : Witness shape)
    {B : OracleBundle} (v : BridgeView B) (d : B.Data) (native : NativeRows inst v.bytecode)
    (trace : HEq (v.trace d) (w ⟨0, Nat.two_pow_pos _⟩))
    (selected : BytecodeSelected v d) (hot : v.pointer.OneHot v.live d)
    (coverage : ParityCoverage v d) (membership : MembershipHolds v d)
    (size : (inst.decodeInteger w).length = v.live)
    (placed : ∀ i : Fin (inst.decodeInteger w).length,
      let r := (inst.decodeInteger w).get i
      let rank := Fin.castLE (size.le.trans v.live_le) i
      ∃ j localIndex, j.val = r.cycle ∧ PointsTo v d rank j ∧
        v.registration.placement.recordAt rank = some (r.op, localIndex))
    (checked : ∀ r ∈ inst.decodeInteger w, ∀ within,
      Integer.recordChecks (r.committed.virtualize (w ⟨0, Nat.two_pow_pos _⟩)
        inst.admitted.widths (publicRows inst) within)) : IntegerIdentities inst w := by
  obtain ⟨time, widths, cfg, pub, _⟩ := native
  have rows (j : Fin (2 ^ v.logT)) (k : Fin (2 ^ shape.logT)) (cycle : j.val = k.val) :
      v.fetchedRow d j = Constraints.Run.laneRow shape.configuration (w ⟨0, Nat.two_pow_pos _⟩)
        inst.admitted.widths (publicRows inst) k := by
    have transfer (t : ℕ) (u : Layout.ChunkWidths)
        (p : Tables.PublicRows (Tables.logKRam u) (Tables.logKBytecode u))
        (b : Fin (2 ^ t) → Fin 256 → Bool) (i : Fin (2 ^ t))
        (ht : t = shape.logT) (hu : u = inst.admitted.widths) (hp : HEq p (publicRows inst))
        (hb : HEq b (w ⟨0, Nat.two_pow_pos _⟩)) (hi : i.val = k.val) :
        Constraints.Run.laneRow shape.configuration b u p i =
          Constraints.Run.laneRow shape.configuration (w ⟨0, Nat.two_pow_pos _⟩)
            inst.admitted.widths (publicRows inst) k := by
      subst t u
      obtain rfl := eq_of_heq hp
      obtain rfl := eq_of_heq hb
      rw [Fin.ext hi]
    rw [BridgeView.fetchedRow, cfg]
    exact transfer _ _ _ _ j time widths (pub.trans (cast_heq _ _).symm) trace cycle
  have active := (MachineProofs.active_rows_of_bridge v d selected hot coverage membership).2
  constructor
  · intro r mem
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp mem
    obtain ⟨j, localIndex, cycle, points, place⟩ := placed i
    obtain ⟨k, _, op, _, target, actual, _, advice, mode, _⟩ :=
      active (Fin.castLE (size.le.trans v.live_le) i) (i.isLt.trans_eq size)
    have same : j = k := by
      by_contra ne
      have eq := (points j).symm.trans (target j)
      simp [ne] at eq
    subst k
    obtain ⟨rfl, _⟩ := Prod.mk.inj (Option.some.inj (actual.symm.trans place))
    have bound : ((inst.decodeInteger w).get i).cycle < 2 ^ shape.logT := by
      rw [← cycle, ← (show v.logT = shape.logT from time)]
      exact j.isLt
    rw [rows j ⟨_, bound⟩ cycle] at advice mode
    refine ⟨bound, advice, immediate_of_mode _ _ ?_, checked _ mem bound⟩
    simp only [Constraints.Run.laneRow] at advice mode ⊢
    rwa [ite_eq_left advice] at mode
  · intro cycle
    let j : Fin (2 ^ v.logT) := ⟨cycle.val, by rw [show v.logT = shape.logT from time]; exact cycle.isLt⟩
    have count := live_count_eq v d _ size (fun i => by
      obtain ⟨k, _, same, ptr, _⟩ := placed i
      exact ⟨k, same, ptr⟩) j
    have eq := coverage j
    rw [BridgeView.otherCountTable, add_zero, ← count] at eq
    have flag := variant_fetch v.bytecode (v.trace d) selected j
      (fun variant => Tables.ofBool (decide (variant = some .ADVICE)))
    change v.adviceTable d j = Tables.ofBool (decide ((v.fetchedRow d j).variant = some .ADVICE)) at flag
    rw [rows j cycle rfl] at flag
    have parity (n : ℕ) (b : Bool) (h : (n : F128) = Tables.ofBool b) : n % 2 = b.toNat := by
      cases b <;> simp [CharTwo.natCast_eq_ite, Nat.even_iff, Tables.ofBool] at h ⊢ <;> omega
    exact parity _ _ (eq.trans flag)

end Coverage

/-- A draw belongs to M exactly when its batch does. -/
private theorem integerDraws (batch : Ledger.Batch) (layer : ℕ) (draws : List Draw) (start : ℕ) :
    (drawPhases batch layer draws start).filter (fun p => phaseFamily p = .m) =
      if batch ∈ integerBatches then drawPhases batch layer draws start else [] := by
  by_cases h : batch ∈ integerBatches
  · rw [ite_eq_left h, List.filter_eq_self]
    intro p hp
    obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp hp
    simp [phaseFamily, h]
  · rw [ite_eq_right h, List.filter_eq_nil_iff]
    intro p hp
    obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp hp
    simp [phaseFamily, h]
    split <;> simp

/-- Every round of one batch has the same family as its other rounds. -/
private theorem integerRounds (batch : Ledger.Batch) (layer : ℕ) (name : String) (prices : List Price) :
    (roundPhases batch layer name prices).filter (fun p => phaseFamily p = .m) =
      if batch ∈ integerBatches then roundPhases batch layer name prices else [] := by
  by_cases h : batch ∈ integerBatches
  · rw [ite_eq_left h, List.filter_eq_self]
    intro p hp
    obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp hp
    simp [phaseFamily, h]
  · rw [ite_eq_right h, List.filter_eq_nil_iff]
    intro p hp
    obtain ⟨⟨_, _⟩, _, rfl⟩ := List.mem_map.mp hp
    simp [phaseFamily, h]
    split <;> simp

/-- Filtering preserves the front, sparse prologue and both bridge stages in ledger order. -/
private theorem integerRows (shape : Shape) : familyRows shape .m = integerPhases shape := by
  have front (counts : Fin Verifier.mClassCount → ℕ) (plan : BitzPlan) :
      ((arithmeticPhases counts plan ++ exponentPhases plan).filter fun p => phaseFamily p = .m) =
        arithmeticPhases counts plan ++ exponentPhases plan := by
    simp [arithmeticPhases, exponentPhases, List.filter_flatMap, integerDraws, integerRounds,
      integerBatches]
  have prologue (inputs : ScheduleInputs) :
      ((sparseProloguePhases inputs).filter fun p => phaseFamily p = .m) =
        sparseProloguePhases inputs := by
    unfold sparseProloguePhases
    split <;> simp [integerDraws, integerBatches]
  have coverage (bridge : BridgePlan) :
      ((coveragePhases bridge).filter fun p => phaseFamily p = .m) = coveragePhases bridge := by
    unfold coveragePhases
    split <;> simp [integerDraws, integerBatches]
  have opening (rounds : Option ℕ) :
      (((rounds.map openColumnsPhases).getD []).filter fun p => phaseFamily p = .m) = [] := by
    cases rounds <;> simp [openColumnsPhases, integerDraws, integerRounds, integerBatches]
  have arithmetic :
      (((shape.bitzPlan.map fun plan => arithmeticPhases (shape.header 0).integerCapacity plan ++
        exponentPhases plan).getD []).filter fun p => phaseFamily p = .m) =
        (shape.bitzPlan.map fun plan => arithmeticPhases (shape.header 0).integerCapacity plan ++
          exponentPhases plan).getD [] := by
    cases shape.bitzPlan with
    | none => rfl
    | some plan => exact front _ plan
  simp only [familyRows, ledger, List.filter_append, arithmetic, prologue, opening,
    List.filter_flatMap, coverage, spartanOuterPhases, routerSlotsPhases, routerCyclesPhases,
    pointerCertificatePhases, memoryReadPhases, memoryValuePhases, memoryBytecodePhases,
    reduceCyclesPhases, hostedRoundPhases, integerDraws, integerRounds]
  simp [integerBatches, integerPhases]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- The M rows of the ledger are the BitZ, sparse prologue, coverage and certificate rows.
Without M the ledger has none of them and no batch hosts an M member. -/
theorem m_ledger : FamilyLedger .m := by
  refine ⟨integerRows, ?_⟩
  intro shape inst off
  obtain ⟨absent, empty, _⟩ := m_disabled shape inst off
  have hosted : (ScheduleInputs.ofShape shape).hosted = hostedWithoutInteger shape := by
    funext batch
    cases batch <;> simp [ScheduleInputs.ofShape, hostedWithoutInteger, absent, empty]
  refine ⟨?_, hosted, ?_⟩
  · rw [integerRows]
    simp [integerPhases, absent, empty, sparseLoss]
  · unfold ledger
    simp only [hosted, absent, Option.map_none, Option.getD_none]
    simp [ScheduleInputs.ofShape, phasesWithoutInteger, sparseProloguePhases, sparseLoss,
      absent, empty, openColumnPhases, apply_ite (Option.map _)]
    split <;> rfl

end BinaryJoltQed.Piop.Composition.Configured
