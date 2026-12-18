import BinaryJoltQed.Piop.Integer.Records.Defs.Witness
import BinaryJoltQed.Run.Complete.History
import BinaryJoltQed.Cycle.Zicclsm

/-!
# Native reads of the honest M records

The register history starts at zero. Each cycle adds the committed increment to
the destination unless it is a store. A straddling load uses the value certified
by its record, and the extra RAM increments leave the register update unchanged.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Layout
open BinaryJoltQed.Protocol.Tables (logKRam logKBytecode)
open BinaryJoltQed.Constraints.Run (mRecordsAt activeMOp crossingFamily)
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)

section Step

variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
  {σ σ' : State K} {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
  {instr : Instr} {straddle : List StraddleRecord} {cycle : ℕ}

/-- In the absence of a data access, a discarded destination selects an empty output form. -/
private theorem discard_variant (lower : Configured.lower cfg w.lowestAddress σ.pc instr = some row)
    (noAccess : instr.isAccess = false) (zero : row.rd.setWidth 5 = 0) :
    ∃ v, row.variant = some v ∧ v.line.rdExpected = [] ∧ v.line.shift = none ∧
      v.line.access = none := by
  unfold Configured.lower at lower
  split at lower
  · contradiction
  have discarded {rd : Reg} (h : (rd.setWidth 8).setWidth 5 = 0) : rd = 0 := by
    simpa using h
  rename_i enabled
  cases lower
  cases instr
  case load | store => cases noAccess
  case' opImm operation _ _ _ => cases operation
  case' shiftImm operation _ _ _ => cases operation
  case' shiftImmW operation _ _ _ => cases operation
  case' op operation _ _ _ => cases operation
  case' opW operation _ _ _ => cases operation
  case' branch operation _ _ _ => cases operation
  all_goals
    simp only [rowOf, sourceRow] at zero
    simp only [rowOf, sourceRow, discarded zero, ↓reduceIte]
    exact ⟨_, rfl, rfl, rfl, rfl⟩

/-- If the destination is zero and there is no access, the lane equation forces zero output. -/
private theorem discard_value (lower : Configured.lower cfg w.lowestAddress σ.pc instr = some row)
    (noAccess : instr.isAccess = false) (zero : row.rd.setWidth 5 = 0)
    (decoded : DecodedRelation w.lowestAddress row base parts) : base.rdWriteValue = 0 := by
  obtain ⟨v, variant, rd, shift, access⟩ := discard_variant lower noAccess zero
  unfold DecodedRelation Configured.DecodedRelation at decoded
  rw [variant] at decoded
  rw [decoded.2.1]
  have line : v.lineFor .rv64i = v.line := rfl
  simp [BytecodeRow.outputs, variant, shiftOutput, loadOutput, line, rd, shift, access, Form.eval]

/-- A discarded non-store write of zero has no increment, even in the register history. -/
private theorem discard_increment (ob : Obligations prog w σ row base parts)
    (zeroValue : row.rd.setWidth 5 = 0 → base.rdWriteValue = 0) :
    stores row = false → row.rd.setWidth 5 = 0 → parts.inc = 0 := by
  intro notStore zero
  have write := ob.rdWrite
  simpa [zeroValue zero, ob.rdPre, zero, notStore] using write.symm

/-- Agreement with the machine address fixes the load's word index and byte offset. -/
private theorem load_location (ob : Obligations prog w σ row base parts)
    {address : Rv64i.Word} {size : ℕ} {first : Fin K} {offset : ℕ}
    (locate : w.locate address size = some (first, offset))
    (addressEq : Sources.fromParts row base parts w.lowestAddress .RamAddress =
      address - w.lowestAddress) :
    w.locate address size = some (⟨parts.ramIndex.toNat, ob.ramIndex⟩, parts.pos.toNat % 8) := by
  have fit := w.fits
  have relative := ramAddress_toNat row base parts w.lowestAddress
    (by have := ob.ramIndex; omega)
  rw [addressEq] at relative
  rw [locate]
  dsimp only [Window.locate] at locate
  split at locate
  · have pair := Option.some.inj locate
    rw [← pair]
    congr 2
    · apply Fin.ext
      dsimp only
      rw [relative]
      omega
    · rw [relative]
      omega
  · contradiction

/-- The crossing family in the honest encoding supplies exactly the records of this load. -/
private theorem load_records (enabled : cfg.zicclsm = true)
    (operation : LoadOp) (rd rs1 : Reg) (imm : BitVec 12)
    (ob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm)) base parts)
    (locate : w.locate (σ.read rs1 + sext imm) operation.width =
      some (⟨parts.ramIndex.toNat, ob.ramIndex⟩, parts.pos.toNat % 8))
    (records : match crossingFamily w σ (.load operation rd rs1 imm) with
      | some fam => ∃ record, recordsAt straddle cycle = [record] ∧ record.family = fam ∧
          record.Agrees cfg σ (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm)) base parts
      | none => recordsAt straddle cycle = []) :
    StraddleObligations cfg σ (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm))
      base parts straddle cycle := by
  have offset : parts.pos.toNat % 8 < 8 := Nat.mod_lt _ (by decide)
  by_cases cross : 8 < parts.pos.toNat % 8 + operation.width
  · simp only [crossingFamily, locate, cross, ↓reduceIte] at records
    obtain ⟨record, singleton, _, agrees⟩ := records
    refine ⟨?_, ?_⟩
    · simp [singleton, BytecodeRow.crosses_word_eq, load_access_width, enabled,
        straddles, offset, cross]
    · simpa [singleton] using agrees
  · simp only [crossingFamily, locate, cross, ↓reduceIte] at records
    constructor <;> simp [records, BytecodeRow.crosses_word_eq, load_access_width, enabled,
      straddles, cross]

/-- For a load, a checked native row and the crossing record give the step's register update. -/
private theorem load_step (ordinary : cfg.ap = false) (aligned : prog.Aligned)
    (operation : LoadOp) (rd rs1 : Reg) (imm : BitVec 12)
    (fetch : prog σ.pc = some (.load operation rd rs1 imm))
    (ob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm)) base parts)
    (lanes : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress
      (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm)) base parts))
    (records : match crossingFamily w σ (.load operation rd rs1 imm) with
      | some fam => ∃ record, recordsAt straddle cycle = [record] ∧ record.family = fam ∧
          record.Agrees cfg σ (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm)) base parts
      | none => recordsAt straddle cycle = [])
    (stepEq : step prog w σ = some σ') (r : Reg) :
    σ'.read r = σ.read r ^^^ (if r = rd then parts.inc else 0) := by
  have decoded := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lanes
  suffices h : (rd = 0 → base.rdWriteValue = 0) ∧
      σ'.read r = (post σ (rowOf w.lowestAddress σ.pc (.load operation rd rs1 imm))
        base parts ob.ramIndex).read r by
    rw [h.2, Run.read_post ob (discard_increment ob (by simpa using h.1))]
    simp
  cases enabled : cfg.zicclsm with
  | false =>
    have lines : cfg.BaseLines := ⟨enabled, ordinary⟩
    rw [Configured.decodedRelation_of_baseLines lines] at decoded
    have write := ((load_decoded ..).mp decoded).2.1
    have result := Configured.cycle_sound_all cfg lines prog aligned w σ _ fetch rfl
      base parts ob lanes
    rw [stepEq, Option.some.injEq] at result
    exact ⟨fun zero => by simp [write, zero], by rw [result]⟩
  | true =>
    have lines : cfg.ZicclsmLines := ⟨enabled, ordinary⟩
    obtain ⟨addr, write, _⟩ := (Configured.load_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp decoded
    have read := ob.rs2
    rw [rowOf_load_rs2] at read
    rw [read, add_sub_lowestAddress] at addr
    obtain ⟨_, i, hi, execute, _⟩ := (step_eq_some_iff prog w σ σ').mp stepEq
    cases Option.some.inj (hi.symm.trans fetch)
    cases loc : w.locate (σ.read rs1 + sext imm) operation.width with
    | none => simp [exec, loc] at execute
    | some pair =>
      obtain ⟨index, offset⟩ := pair
      have location := load_location ob loc addr
      have checked := load_records enabled operation rd rs1 imm ob location records
      have result := Configured.exec_of_checked_load lines operation rd rs1 imm ob decoded
        checked location
      rw [execute, Option.some.injEq] at result
      refine ⟨fun zero => by simp [write, zero], ?_⟩
      rw [result]
      unfold Configured.postWithRecord
      cases (recordsAt straddle cycle).head? <;> rfl

/-- The register read after a cycle includes exactly the native non-store increment. -/
private theorem read_step (ordinary : cfg.ap = false) (aligned : prog.Aligned)
    (fetch : prog σ.pc = some instr)
    (lower : Configured.lower cfg w.lowestAddress σ.pc instr = some row)
    (ob : Obligations prog w σ row base parts)
    (lanes : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress row base parts))
    (integer : Configured.IntegerRecord row base)
    (records : match crossingFamily w σ instr with
      | some fam => ∃ record, recordsAt straddle cycle = [record] ∧ record.family = fam ∧
          record.Agrees cfg σ row base parts
      | none => recordsAt straddle cycle = [])
    (stepEq : step prog w σ = some σ') (r : Reg) :
    σ'.read r = σ.read r ^^^
      (if r = row.rd.setWidth 5 ∧ stores row = false then parts.inc else 0) := by
  cases access : instr.isAccess with
  | false =>
    have width := Configured.access_width_eq_none_of_lower_of_no_access lower access
    rw [Configured.lane_words_of_no_access ordinary width] at lanes
    let simple := { cfg with zicclsm := false }
    have lines : simple.BaseLines := by
      refine ⟨rfl, ?_⟩
      rw [Configuration.ap_eq] at ordinary ⊢
      exact ordinary
    have result := Configured.cycle_sound_rv64im simple lines prog aligned w σ instr fetch row
      lower base parts ob (by rw [Configured.laneWords_of_baseLines lines]; exact lanes) integer
    rw [stepEq, Option.some.injEq] at result
    have decoded := (laneWords_relation _ _ _ _ ob.pos).mp lanes
    rw [result, Run.read_post ob (discard_increment ob fun h => discard_value lower access h decoded)]
  | true =>
    cases instr with
    | load operation rd rs1 imm =>
      change some (rowOf _ _ (.load operation rd rs1 imm)) = some row at lower
      cases lower
      simpa using load_step ordinary aligned operation rd rs1 imm fetch ob lanes records stepEq r
    | store operation rs2 rs1 imm =>
      change some (rowOf _ _ (.store operation rs2 rs1 imm)) = some row at lower
      cases lower
      obtain ⟨_, _, hi, execute, _⟩ := (step_eq_some_iff prog w σ σ').mp stepEq
      cases Option.some.inj (hi.symm.trans fetch)
      cases loc : w.locate (σ.read rs1 + sext imm) operation.width with
      | none => simp [exec, loc] at execute
      | some pair =>
        obtain ⟨_, _⟩ := pair
        simp only [exec, loc, Option.bind_eq_bind, Option.bind_some] at execute
        simp [rowOf_store_stores]
        split at execute <;> cases execute <;> rfl
    | _ => contradiction

end Step

section Census

/-- The count of an opcode splits into disjoint counts at the cycles of the trace. -/
private theorem partition_records (integer : List Constraints.Run.MRecord) (op : MOpcode)
    (T : ℕ) (inside : ∀ record ∈ integer, record.cycle < T) :
    (integer.filter fun r => decide (r.op = op)).length =
      ∑ j ∈ Finset.range T, ((mRecordsAt integer j).filter fun r => decide (r.op = op)).length := by
  induction integer with
  | nil => simp [mRecordsAt]
  | cons record rest ih =>
    have member := Finset.mem_range.mpr (inside record List.mem_cons_self)
    have recurrence (j : ℕ) :
        ((mRecordsAt (record :: rest) j).filter fun r => decide (r.op = op)).length =
          (if record.cycle = j then (if record.op = op then 1 else 0) else 0) +
          ((mRecordsAt rest j).filter fun r => decide (r.op = op)).length := by
      by_cases hj : record.cycle = j <;> by_cases hop : record.op = op <;>
        simp [mRecordsAt, hj, hop, Nat.add_comm]
    simp only [recurrence, Finset.sum_add_distrib, Finset.sum_ite_eq, member, ↓reduceIte,
      ← ih (fun r hr => inside r (List.mem_cons_of_mem _ hr))]
    by_cases hop : record.op = op <;> simp [hop, Nat.add_comm]

/-- A filtered range counts one occurrence at each cycle satisfying the predicate. -/
private theorem count_range (T : ℕ) (pred : ℕ → Bool) :
    ((List.range T).filter pred).length =
      ∑ j ∈ Finset.range T, if pred j then 1 else 0 := by
  induction T with
  | zero => simp
  | succ T ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih, Finset.sum_range_succ]
    cases h : pred T <;> simp [h]

/-- The honest list contains one record at each cycle that executes the active opcode. -/
theorem honest_count {p : RecordPlacement} {program : Program} {window : Window (2 ^ logKRam p.widths)}
    {finalState : State (2 ^ logKRam p.widths)} {table : Fin (2 ^ p.logT) → Fin 256 → Bool}
    {straddle : List StraddleRecord} {integer : List Constraints.Run.MRecord}
    (runs : run program window (2 ^ p.logT) (Run.initialState p.publicRows) = some finalState)
    (honest : Constraints.Run.HonestEncoding p.registration.configuration encodeFields p.widths
      p.publicRows program window (Run.initialState p.publicRows) (2 ^ p.logT) table straddle integer)
    (op : MOpcode) :
    (integer.filter fun record => decide (record.op = op)).length =
      Constraints.Run.mCount program window (Run.initialState p.publicRows) (2 ^ p.logT) op := by
  rw [partition_records _ _ _ honest.integerInTrace, Constraints.Run.mCount, count_range]
  apply Finset.sum_congr rfl
  intro j hj
  have lt := Finset.mem_range.mp hj
  obtain ⟨state, before⟩ := Run.run_prefix program window _ _ runs lt.le
  obtain ⟨instr, _, _, _, fetch, _, _, _, _, _, record, _⟩ := honest.cycles ⟨j, lt⟩ state before
  cases active : activeMOp instr with
  | none =>
    simp only [active] at record
    simp [before, fetch, active, record]
  | some operation =>
    simp only [active] at record
    by_cases eq : operation = op <;> simp [before, fetch, active, record.2, eq]

end Census

section Native

variable {p : RecordPlacement} {witness : p.Witness} {j : Fin (2 ^ p.logT)}
  {k : Fin (2 ^ logKBytecode p.widths)} {row : BytecodeRow} {parts : SourceParts}

/-- Any used column reads the same bit after the placement writes into the spare cells. -/
private theorem read_native {table : Fin (2 ^ p.logT) → Fin 256 → Bool} {template : p.Witness}
    (preserved : p.Preserves witness table template) (j : Fin (2 ^ p.logT)) (c : ℕ)
    (used : c < usedColumns p.widths) :
    readColumn (p.native witness j) c = readColumn (table j) c := by
  unfold readColumn
  split
  · exact preserved.1 _ _ used
  · rfl

/-- Agreement on all stored indicators of a list of chunks preserves its encoding. -/
private theorem encodes_congr {a b : Fin 256 → Bool} {cs : List (ℕ × ℕ)} {x : ℕ}
    (encoded : Run.Encodes a cs x)
    (agree : ∀ c ∈ cs, ∀ v, 1 ≤ v → v < 2 ^ c.2 →
      readColumn b (c.1 + v - 1) = readColumn a (c.1 + v - 1)) : Run.Encodes b cs x := by
  induction cs generalizing x with
  | nil => trivial
  | cons c cs ih =>
    obtain ⟨s, w⟩ := c
    simp only [Run.Encodes] at encoded ⊢
    refine ⟨fun v hv lt => ?_, ih encoded.2 (fun c hc => agree c (List.mem_cons_of_mem _ hc))⟩
    exact (iff_of_eq (congrArg (· = true) (agree _ List.mem_cons_self v hv lt))).trans
      (encoded.1 v hv lt)

/-- The one-hot bytecode address selects the stored row of this instruction. -/
private theorem native_fetch (encoded : Run.Encodes (p.native witness j)
    (bytecodeChunks p.widths) k.val) :
    ∀ f : Fin (2 ^ logKBytecode p.widths) → ZMod 2,
      Protocol.Tables.fetch p.widths (Protocol.boolTable (p.native witness)) f j = f k := by
  have index : bytecodeIndex p.widths (p.native witness j) = k.val :=
    encoded.indexOf_eq (by rw [Run.bytecodeChunks_widths]; exact k.isLt)
  obtain ⟨_, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) p.widths
    (p.native witness) j encoded.oneHot
  intro f
  rw [show Protocol.boolTable (p.native witness) =
    fun t c => (Protocol.Tables.ofBool (p.native witness t c) : ZMod 2) from rfl, fetch]
  exact congrArg f (Fin.ext index)

/-- The native bits of a committed cycle recover its fetched index and the M fields. -/
private structure NativeCycle (p : RecordPlacement) (witness : p.Witness)
    (j : Fin (2 ^ p.logT)) (k : Fin (2 ^ logKBytecode p.widths)) (parts : SourceParts) : Prop where
  fetch : ∀ f : Fin (2 ^ logKBytecode p.widths) → ZMod 2,
    Protocol.Tables.fetch p.widths (Protocol.boolTable (p.native witness)) f j = f k
  hot : ∀ d : Fin 2, Protocol.Tables.OneHot (p.native witness j) (posChunkStart d) 3
  position : (Protocol.laneParts (p.native witness) p.widths j).pos = parts.pos
  branch : (Protocol.laneParts (p.native witness) p.widths j).shouldBranch = parts.shouldBranch
  low : (Protocol.laneParts (p.native witness) p.widths j).jalrLowBit = parts.jalrLowBit
  differ : (Protocol.laneParts (p.native witness) p.widths j).keysDiffer = parts.keysDiffer
  inc : ∀ b : Fin 64, Protocol.Tables.incTable (Protocol.boolTable (p.native witness)) b j =
    Protocol.Tables.ofBool (parts.inc.getLsbD b)

/-- Read the honest native cycle from sheet zero using only columns below the layout bound. -/
private theorem native_cycle {table : Fin (2 ^ p.logT) → Fin 256 → Bool} {template : p.Witness}
    (admissible : Admissible p.widths) (preserved : p.Preserves witness table template)
    (committed : table j = Run.committedRow p.widths k.val parts) (pos : parts.pos.toNat < 64) :
    NativeCycle p witness j k parts := by
  have fixed : 81 ≤ usedColumns p.widths := le_startAt _ _ _
  have read (c : ℕ) (used : c < usedColumns p.widths) :
      readColumn (p.native witness j) c = readColumn (Run.committedRow p.widths k.val parts) c :=
    (read_native preserved j c used).trans (by rw [committed])
  have position := encodes_congr (b := p.native witness j)
    (Run.encodes_committedRow_pos p.widths k.val parts) (by
      intro c hc v hv lt
      apply read
      simp only [posChunks, Run.posChunkStart_zero, Run.posChunkStart_one, List.mem_cons,
        List.not_mem_nil, or_false] at hc
      rcases hc with rfl | rfl <;> simp only at lt ⊢ <;> omega)
  have code := encodes_congr (b := p.native witness j)
    (Run.encodes_committedRow_bytecode p.widths admissible k.val parts) (by
      intro c hc v hv lt
      apply read
      obtain ⟨i, rfl⟩ := Run.mem_addressChunks (List.mem_append_right (ramChunks p.widths) hc)
      have bound := chunkStart_add_le p.widths i i.isLt
      simp only [indicators] at bound
      simp only [usedColumns] at lt ⊢
      omega)
  have flags := Run.readColumn_committedRow_flags p.widths k.val parts
  refine ⟨native_fetch code, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro d
    apply position.oneHot (posChunkStart d, 3)
    fin_cases d <;> simp [posChunks]
  · have index := position.indexOf_eq (by simpa [posChunks] using pos)
    change BitVec.ofNat 8 (indexOf (p.native witness j) posChunks) = _
    rw [index, BitVec.ofNat_toNat, BitVec.setWidth_eq]
  · exact (read shouldBranchColumn (by unfold shouldBranchColumn; omega)).trans flags.1
  · exact (read jalrLowBitColumn (by unfold jalrLowBitColumn; omega)).trans flags.2.1
  · exact (read keysDifferColumn (by unfold keysDifferColumn; omega)).trans flags.2.2
  · intro b
    unfold Protocol.Tables.incTable Protocol.boolTable
    rw [Protocol.Tables.column_ofBool, read _ (by unfold incColumn; omega),
      Run.readColumn_committedRow_inc]

/-- On a stored row the configured selector and immediate read the lowered variant and code. -/
private theorem NativeCycle.fetched (native : NativeCycle p witness j k parts)
    (stored : Constraints.Run.StoresRow p.registration.configuration p.publicRows k row) :
    (p.row witness j).variant = row.variant ∧ (p.row witness j).imm = row.imm := by
  obtain ⟨q, v, selector, variant, indicator⟩ := stored.variant
  have selected : Protocol.selected (fun q' => Protocol.Tables.variant p.widths
      (Protocol.boolTable (p.native witness)) p.publicRows q' j) = some q := by
    have eq : (fun q' => Protocol.Tables.variant p.widths
        (Protocol.boolTable (p.native witness)) p.publicRows q' j) =
        fun q' => if q' = q then 1 else 0 := by
      funext q'
      rw [Protocol.Tables.variant, native.fetch, indicator]
      simp [Protocol.Tables.ofBool]
    rw [eq, Protocol.selected_indicator]
  simp only [RecordPlacement.row, Constraints.Run.laneRow, selected, Option.bind_some,
    variant, Protocol.Tables.imm, native.fetch, Protocol.wordOf_wordBit, stored.imm, and_true]
  exact selector

/-- The configured store selector agrees with the store predicate of the decoded row. -/
private theorem stored_store {cfg : Configuration} {a b : ℕ}
    {pub : Protocol.Tables.PublicRows a b} {index : Fin (2 ^ b)}
    (stored : Constraints.Run.StoresRow cfg pub index row) :
    pub.store index = stores row := by
  obtain ⟨_, v, _, variant, _⟩ := stored.variant
  rw [stored.store, stores, variant, Option.any_some]
  unfold Protocol.Configured.isStore
  rw [Variant.lineFor_eq_withFlags]
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> rfl

end Native

section History

variable {p : RecordPlacement} {witness : p.Witness} {program : Program}
  {window : Window (2 ^ logKRam p.widths)} {integer : List Constraints.Run.MRecord}
  {j : Fin (2 ^ p.logT)} {σ : State (2 ^ logKRam p.widths)}

/-- A lowered M instruction uses ADVICE exactly when its active opcode is present. -/
private theorem lowered_opcode {cfg : Configuration} {lowest pc : Rv64i.Word}
    {instr : Instr} {row : BytecodeRow} (lower : Configured.lower cfg lowest pc instr = some row) :
    match activeMOp instr with
    | none => row.variant ≠ some .ADVICE
    | some op => row.variant = some .ADVICE ∧ row.imm.toNat = (MOpcode.index op).val ∧
        row.mode = some (.mul op) := by
  unfold Configured.lower at lower
  split at lower
  · contradiction
  rename_i permitted
  cases instr
  case' opImm operation _ _ _ => cases operation
  case' shiftImm operation _ _ _ => cases operation
  case' shiftImmW operation _ _ _ => cases operation
  case' op operation _ _ _ => cases operation
  case' opW operation _ _ _ => cases operation
  case' branch operation _ _ _ => cases operation
  case' load operation _ _ _ => cases operation
  case' store operation _ _ _ => cases operation
  case mulDiv operation rd _ _ | mulDivW operation rd _ _ =>
    cases lower
    by_cases zero : rd = 0
    · simp [activeMOp, sourceRow, rowOf, zero, withRdX0]
    · simp only [activeMOp, sourceRow, rowOf, zero, ↓reduceIte]
      cases operation <;> exact ⟨trivial, rfl, trivial⟩
  all_goals
    cases lower
    simp only [activeMOp, rowOf, sourceRow]
    intro advice
    first | contradiction | split at advice <;> contradiction

/-- A cycle links the native reads, register transition and integer-list entry. -/
private structure TraceCycle (p : RecordPlacement) (witness : p.Witness)
    (program : Program) (window : Window (2 ^ logKRam p.widths))
    (integer : List Constraints.Run.MRecord)
    (j : Fin (2 ^ p.logT)) (σ : State (2 ^ logKRam p.widths)) where
  k : Fin (2 ^ logKBytecode p.widths)
  row : BytecodeRow
  base : BaseWords
  parts : SourceParts
  native : NativeCycle p witness j k parts
  stored : Constraints.Run.StoresRow p.registration.configuration p.publicRows k row
  obligations : Obligations program window σ row base parts
  transition : ∀ σ', step program window σ = some σ' → ∀ r, σ'.read r = σ.read r ^^^
    (if r = row.rd.setWidth 5 ∧ stores row = false then parts.inc else 0)
  membership : row.variant = some .ADVICE ↔ mRecordsAt integer j.val ≠ []
  record : ∀ r ∈ mRecordsAt integer j.val, mRecordsAt integer j.val = [r] ∧
    row.imm.toNat = (MOpcode.index r.op).val ∧
    base.rs1Value = r.rs1 ∧ base.rs2Value = r.rs2 ∧ base.rdWriteValue = r.rd ∧
    r.fields.writeTo parts = parts ∧ r.rd = Constraints.Run.MOp.eval r.op r.rs1 r.rs2 ∧
    r.fields = encodeFields r.op r.rs1 r.rs2

/-- Decode a cycle of the honest execution on the placed native sheet. -/
private theorem trace_cycle {table : Fin (2 ^ p.logT) → Fin 256 → Bool}
    {template : p.Witness} {straddle : List StraddleRecord}
    (admitted : p.Admitted)
    (valid : Constraints.Run.ValidInstance p.registration.configuration p.logT p.widths
      p.publicRows window.lowestAddress program)
    (honest : Constraints.Run.HonestEncoding p.registration.configuration encodeFields p.widths
      p.publicRows program window (Run.initialState p.publicRows) (2 ^ p.logT) table straddle integer)
    (preserved : p.Preserves witness table template)
    (before : run program window j.val (Run.initialState p.publicRows) = some σ) :
    Nonempty (TraceCycle p witness program window integer j σ) := by
  obtain ⟨instr, row, base, parts, fetch, lower, ob, lanes, result, committed, recs, cross⟩ :=
    honest.cycles j σ before
  obtain ⟨k, bc, pc, lowers, stored⟩ := valid.rows σ.pc instr fetch
  cases Option.some.inj (lowers.symm.trans lower)
  rw [← pc, Run.pc_row valid.pcRange] at committed
  have native := native_cycle valid.admissible preserved committed ob.pos
  have ordinary : p.registration.configuration.ap = false := by
    have scope := admitted.1
    simp only [Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
    simp [Configuration.ap_eq, scope.1.1.2, scope.1.2, scope.2]
  refine ⟨⟨k, row, base, parts, native, stored, ob,
    fun _ h => read_step ordinary valid.programAligned fetch lower ob lanes result cross h, ?_, ?_⟩⟩
  · have opcode := lowered_opcode lower
    cases active : activeMOp instr with
    | none =>
      simp only [active] at recs opcode
      simp [recs, opcode]
    | some op =>
      simp only [active] at recs opcode
      simp [recs.2, opcode.1]
  · intro r hr
    have opcode := lowered_opcode lower
    cases active : activeMOp instr with
    | none =>
      simp only [active] at recs
      simp [recs] at hr
    | some op =>
      simp only [active] at recs opcode
      rw [recs.2, List.mem_singleton] at hr
      subst r
      refine ⟨recs.2, opcode.2.1, rfl, rfl, rfl, recs.1, ?_, rfl⟩
      unfold Configured.IntegerRecord at result
      rw [opcode.2.2] at result
      cases op <;> exact result

/-- On the trace a table update equals the bit of the selected register increment. -/
private theorem TraceCycle.increment (h : TraceCycle p witness program window integer j σ)
    (r : Fin 32) (b : Fin 64) :
    Protocol.Tables.rdWa p.widths (Protocol.boolTable (p.native witness)) p.publicRows r j *
      (1 + Protocol.Tables.store p.widths (Protocol.boolTable (p.native witness)) p.publicRows j) *
      Protocol.Tables.incTable (Protocol.boolTable (p.native witness)) b j =
    Protocol.Tables.ofBool ((if Run.regOf r = h.row.rd.setWidth 5 ∧ stores h.row = false
      then h.parts.inc else 0).getLsbD b) := by
  rw [Protocol.Tables.rdWa, Protocol.Tables.store, h.native.fetch, h.native.fetch, h.stored.rd,
    stored_store h.stored, h.native.inc, Run.one_add_ofBool, Run.ofBool_getLsbD_ite]
  simp only [Run.regOf_eq h.stored.rd_lt]
  by_cases selected : Run.regOf r = h.row.rd.setWidth 5 <;>
    cases stores h.row <;> simp [Protocol.Tables.ofBool, selected]

/-- The native register history is the register file at each prefix of the run. -/
private theorem trace_registers
    (cycles : ∀ (j : Fin (2 ^ p.logT)) σ,
      run program window j.val (Run.initialState p.publicRows) = some σ →
        Nonempty (TraceCycle p witness program window integer j σ))
    (r : Fin 32) (b : Fin 64) :
    ∀ n ≤ 2 ^ p.logT, ∀ σ, run program window n (Run.initialState p.publicRows) = some σ →
      Run.Sound.regAt p.widths (Protocol.boolTable (p.native witness)) p.publicRows r b n =
        Protocol.Tables.ofBool ((σ.read (Run.regOf r)).getLsbD b) := by
  intro n
  induction n with
  | zero =>
    intro _ state before
    simp only [run, Option.some.injEq] at before
    subst state
    rw [Run.Sound.regAt_zero]
    simp [State.read, Run.initialState, Protocol.Tables.ofBool]
  | succ n ih =>
    intro le state after
    have lt : n < 2 ^ p.logT := by omega
    obtain ⟨previous, before⟩ := Run.run_prefix program window _ _ after (m := n) (by omega)
    obtain ⟨h⟩ := cycles ⟨n, lt⟩ previous before
    have stepEq := Run.run_step program window _ _ _ before after
    rw [Run.Sound.regAt_succ _ _ _ _ _ _ lt, ih lt.le previous before, h.increment,
      h.transition state stepEq, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor]

/-- The three register reads on the native sheet agree with the cycle's operands and result. -/
private theorem TraceCycle.words (h : TraceCycle p witness program window integer j σ)
    (cycles : ∀ (j : Fin (2 ^ p.logT)) σ,
      run program window j.val (Run.initialState p.publicRows) = some σ →
        Nonempty (TraceCycle p witness program window integer j σ))
    (before : run program window j.val (Run.initialState p.publicRows) = some σ) :
    let base := Protocol.laneBase (p.native witness) p.widths p.publicRows j
    base.rs1Value = h.base.rs1Value ∧ base.rs2Value = h.base.rs2Value ∧
      base.rdWriteValue = h.base.rdWriteValue := by
  have register (name : BitVec 8) (valid : name.toNat < 32) (b : Fin 64) :
      ∑ r : Fin 32, Protocol.Tables.ofBool (decide (r.val = name.toNat)) *
        Protocol.Tables.regVal p.widths (Protocol.boolTable (p.native witness)) p.publicRows r b j =
        Protocol.Tables.ofBool ((σ.read (name.setWidth 5)).getLsbD b) := by
    have indicator (r : Fin 32) :
        (Protocol.Tables.ofBool (decide (r.val = name.toNat)) : ZMod 2) =
          if r.val = name.toNat then 1 else 0 := by simp [Protocol.Tables.ofBool]
    simp only [indicator]
    rw [Run.sum_indicator _ _ valid, Run.Sound.regVal_eq_regAt,
      trace_registers cycles _ _ _ j.isLt.le σ before, (Run.regOf_eq valid _).mp rfl]
  have ob := h.obligations
  dsimp only [Protocol.laneBase]
  refine ⟨?_, ?_, ?_⟩
  · rw [ob.rs1]
    apply Run.Sound.wordOf_eq_of_bits
    intro bit
    simp only [Protocol.Tables.rs1, Protocol.Tables.rs1Ra, h.native.fetch, h.stored.rs1]
    exact register _ h.stored.rs1_lt bit
  · rw [ob.rs2]
    apply Run.Sound.wordOf_eq_of_bits
    intro bit
    simp only [Protocol.Tables.rs2, Protocol.Tables.rs2Ra, h.native.fetch, h.stored.rs2]
    exact register _ h.stored.rs2_lt bit
  · rw [ob.rdWrite, ob.rdPre]
    apply Run.Sound.wordOf_eq_of_bits
    intro bit
    simp only [Protocol.Tables.rdPre, Protocol.Tables.rdWa, Protocol.Tables.store,
      h.native.fetch, h.stored.rd, register _ h.stored.rd_lt, stored_store h.stored,
      h.native.inc, Protocol.Tables.wordBit, Run.one_add_ofBool, BitVec.getLsbD_xor,
      Protocol.Tables.ofBool_xor]
    cases stores h.row <;> simp [Protocol.Tables.ofBool]

/-- The placed native fields are the position and flags written by the honest encoder. -/
private theorem NativeCycle.fields {k : Fin (2 ^ logKBytecode p.widths)} {parts : SourceParts}
    (native : NativeCycle p witness j k parts) {fields : Constraints.Run.IntegerFields}
    (written : fields.writeTo parts = parts) :
    let decoded := Protocol.laneParts (p.native witness) p.widths j
    Fin.ofNat 64 decoded.pos.toNat = fields.position ∧
    decoded.shouldBranch = fields.zeroDivisor ∧ decoded.jalrLowBit = fields.overflow ∧
    decoded.keysDiffer = fields.keysDiffer := by
  refine ⟨?_, native.branch.trans (congrArg SourceParts.shouldBranch written.symm),
    native.low.trans (congrArg SourceParts.jalrLowBit written.symm),
    native.differ.trans (congrArg SourceParts.keysDiffer written.symm)⟩
  have pos := native.position.trans (congrArg SourceParts.pos written.symm)
  rw [pos]
  apply Fin.ext
  simp only [Constraints.Run.IntegerFields.writeTo, Fin.val_ofNat, BitVec.toNat_ofNat]
  omega

end History

/-- Every honest M record reads its native fields at the unique ADVICE cycle that it names. -/
theorem honest_trace (p : RecordPlacement) (admitted : p.Admitted) (program : Program)
    (window : Window (2 ^ logKRam p.widths)) (finalState : State (2 ^ logKRam p.widths))
    (table : Fin (2 ^ p.logT) → Fin 256 → Bool) (straddle : List StraddleRecord)
    (integer : List Constraints.Run.MRecord)
    (valid : Constraints.Run.ValidInstance p.registration.configuration p.logT p.widths
      p.publicRows window.lowestAddress program)
    (runs : run program window (2 ^ p.logT) (Run.initialState p.publicRows) = some finalState)
    (honest : Constraints.Run.HonestEncoding p.registration.configuration encodeFields p.widths
      p.publicRows program window (Run.initialState p.publicRows) (2 ^ p.logT) table straddle integer)
    (witness template : p.Witness) (preserved : p.Preserves witness table template) :
    Protocol.PositionSelected (Protocol.boolTable (p.native witness)) ∧
    Protocol.BytecodeRowSelected p.widths (Protocol.boolTable (p.native witness)) ∧
      ∀ j : Fin (2 ^ p.logT),
        let row := p.row witness j
        let base := Protocol.laneBase (p.native witness) p.widths p.publicRows j
        let parts := Protocol.laneParts (p.native witness) p.widths j
        (row.variant = some .ADVICE ↔ mRecordsAt integer j.val ≠ []) ∧
        ∀ r ∈ mRecordsAt integer j.val, mRecordsAt integer j.val = [r] ∧
          row.imm.toNat = (MOpcode.index r.op).val ∧ base.rs1Value = r.rs1 ∧
          base.rs2Value = r.rs2 ∧ base.rdWriteValue = r.rd ∧
          Fin.ofNat 64 parts.pos.toNat = r.fields.position ∧
          parts.shouldBranch = r.fields.zeroDivisor ∧ parts.jalrLowBit = r.fields.overflow ∧
          parts.keysDiffer = r.fields.keysDiffer ∧
          r.rd = Constraints.Run.MOp.eval r.op r.rs1 r.rs2 ∧
          r.fields = encodeFields r.op r.rs1 r.rs2 := by
  have cycles (j : Fin (2 ^ p.logT)) (σ : State (2 ^ logKRam p.widths))
      (before : run program window j.val (Run.initialState p.publicRows) = some σ) :=
    trace_cycle admitted valid honest preserved (j := j) before
  have atCycle (j : Fin (2 ^ p.logT)) : ∃ σ,
      run program window j.val (Run.initialState p.publicRows) = some σ ∧
        Nonempty (TraceCycle p witness program window integer j σ) := by
    obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ runs j.isLt.le
    exact ⟨σ, before, cycles j σ before⟩
  refine ⟨Protocol.positionSelected_of_oneHot (p.native witness) ?_, ?_, ?_⟩
  · intro j
    obtain ⟨_, _, ⟨h⟩⟩ := atCycle j
    exact h.native.hot
  · intro j
    obtain ⟨_, _, ⟨h⟩⟩ := atCycle j
    exact ⟨h.k, h.native.fetch⟩
  · intro j
    obtain ⟨σ, before, ⟨h⟩⟩ := atCycle j
    obtain ⟨variant, immediate⟩ := h.native.fetched h.stored
    refine ⟨by rw [variant]; exact h.membership, ?_⟩
    intro r member
    obtain ⟨singleton, code, left, right, dest, written, result, fields⟩ := h.record r member
    obtain ⟨first, second, output⟩ := h.words cycles before
    obtain ⟨pos, branch, low, differ⟩ := h.native.fields written
    exact ⟨singleton, (congrArg BitVec.toNat immediate).trans code, first.trans left,
      second.trans right, output.trans dest, pos, branch, low, differ, result, fields⟩

end BinaryJoltQed.Piop.Integer.Records
