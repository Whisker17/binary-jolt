import BinaryJoltQed.Constraints.Run.Proofs.Scan

/-!
# Register values in an encoded cycle

The register scan recovers the operands of an active integer operation and the value it
writes.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts Variant stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open private cycle_exec aligned_even from BinaryJoltQed.Cycle.Sound
open private lower_of_base_instruction cycleRelation_m_iff from BinaryJoltQed.Cycle.M

/-- A mask-three machine uses the ordinary control flow and misaligned access lines. -/
theorem lines_of_three {cfg : Configuration} (mask : cfg.mask = 3) : cfg.ZicclsmLines :=
  (Configuration.zicclsm_lines_iff_mask_mem cfg).mpr (by rw [mask]; decide)

/-- Non-memory source instructions targeting x0 select lines with zero destination output. -/
private theorem discard_result (low pc : Word) (i : Instr) (noAccess : i.isAccess = false)
    (zero : (rowOf low pc i).rd.setWidth 5 = 0) (s : Bytecode.Sources) :
    ((rowOf low pc i).outputs .rv64i s).rdExpected = 0 := by
  cases i <;> try contradiction
  case' op op _ _ _ => cases op
  case' opW op _ _ _ => cases op
  case' branch op _ _ _ => cases op
  case' opImm op _ _ _ => cases op
  case' shiftImm op _ _ _ => cases op
  case' shiftImmW op _ _ _ => cases op
  all_goals
    simp only [rowOf, sourceRow_rd] at zero
    subst_vars
    simp only [rowOf, sourceRow, ↓reduceIte, withRdX0, BytecodeRow.outputs, Bytecode.shiftOutput,
      Bytecode.loadOutput, Variant.lineFor, Configuration.rv64i, Configuration.ap_eq, Variant.line,
      Bool.or_self, Bytecode.Form.eval, List.foldl_nil, Option.map_none, Option.bind_none,
      Option.getD_none, BitVec.xor_zero]
    rfl

section Cycle
variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K} {σ τ : State K}
  {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts} {i : Instr}

/-- Non-memory register updates require only the actual successor PC to be even. -/
private theorem register_no_access (hap : cfg.ap = false)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (integer : Configured.IntegerRecord bc base) (noAccess : i.isAccess = false)
    (even : base.nextPc.getLsbD 0 = false) :
    exec w i σ = some (post σ bc base parts ob.ramIndex) ∧
      (bc.rd.setWidth 5 = 0 → base.rdWriteValue = 0) := by
  cases hm : i.inM with
  | true =>
    refine ⟨Configured.exec_of_cycle_m cfg prog w σ i hm bc lower base parts ob lane integer, ?_⟩
    unfold Configured.lower at lower
    split at lower
    · contradiction
    cases i <;> try contradiction
    all_goals
      cases lower
      simp only [rowOf, sourceRow_rd]
      exact ((cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ ob.pos).mp lane).2
  | false =>
    have width := Configured.access_width_eq_none_of_lower_of_no_access lower noAccess
    rw [Configured.lane_words_of_no_access hap width] at lane
    rw [(lower_of_base_instruction _ _ _ _ hm).1] at lower
    cases lower
    have decoded := (laneWords_relation _ _ _ _ ob.pos).mp lane
    constructor
    · rcases Instr.inS1_or_inS2_or_isAccess i hm with h | h | h
      · exact cycle_exec prog w σ i h base parts ob even decoded
      · obtain ⟨k, a, b, rd, imm, route⟩ := shiftRoute_of_inS2 i h
        have hs : stores (rowOf w.lowestAddress σ.pc i) = false := by
          rw [rowOf_shiftRoute route]
          exact stores_shift ..
        rw [post_of_not_stores _ _ _ _ _ hs]
        exact exec_of_decoded_shift prog w σ i route base parts ob decoded
      · simp [noAccess] at h
    · intro zero
      unfold DecodedRelation Configured.DecodedRelation at decoded
      split at decoded
      · contradiction
      · exact decoded.2.1.trans (discard_result _ _ _ noAccess zero _)

/-- The location in a successful load is the address authenticated by the lane. -/
private theorem load_location (lines : cfg.ZicclsmLines) (op : LoadOp) (rd a : Reg)
    (imm : BitVec 12)
    (ob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts)
    (dec : Configured.DecodedRelation cfg w.lowestAddress
      (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts)
    (executed : exec w (.load op rd a imm) σ = some τ) :
    w.locate (σ.read a + sext imm) op.width =
      some (⟨parts.ramIndex.toNat, ob.ramIndex⟩, parts.pos.toNat % 8) := by
  have addr := ((Configured.load_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp dec).1
  rw [ob.rs2, rowOf_load_rs2, add_sub_lowestAddress] at addr
  have fit := w.fits
  have idx := ob.ramIndex
  have rel := ramAddress_toNat (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts w.lowestAddress (by omega)
  rw [addr] at rel
  cases loc : w.locate (σ.read a + sext imm) op.width with
  | none => simp [exec, loc] at executed
  | some pair =>
    obtain ⟨k, off⟩ := pair
    obtain ⟨eq, lt, _⟩ := (locate_spec w _ _ k off
      (by cases op <;> simp [LoadOp.width])).mp loc
    congr 2
    · apply Fin.ext
      dsimp
      rw [BitVec.toNat_sub] at rel
      have := (σ.read a + sext imm).isLt
      have := w.lowestAddress.isLt
      omega
    · rw [BitVec.toNat_sub] at rel
      have := (σ.read a + sext imm).isLt
      have := w.lowestAddress.isLt
      omega

/-- For a load the honest encoding supplies the exact record required at a crossing. -/
private theorem register_load (lines : cfg.ZicclsmLines) (op : LoadOp) (rd a : Reg)
    (imm : BitVec 12) (records : List StraddleRecord) (j : ℕ)
    (ob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts)
    (dec : Configured.DecodedRelation cfg w.lowestAddress
      (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts)
    (executed : exec w (.load op rd a imm) σ = some τ)
    (cross : match crossingFamily w σ (.load op rd a imm) with
      | some fam => ∃ r, recordsAt records j = [r] ∧ r.family = fam ∧
          r.Agrees cfg σ (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts
      | none => recordsAt records j = []) (r : Reg) :
    τ.read r = (post σ (rowOf w.lowestAddress σ.pc (.load op rd a imm)) base parts ob.ramIndex).read r := by
  have loc := load_location lines op rd a imm ob dec executed
  have checked : StraddleObligations cfg σ (rowOf w.lowestAddress σ.pc (.load op rd a imm))
      base parts records j := by
    simp only [crossingFamily, loc] at cross
    constructor
    · rw [BytecodeRow.crosses_word_eq, load_access_width, lines.1]
      by_cases hc : 8 < parts.pos.toNat % 8 + op.width
      · simp only [hc, ↓reduceIte] at cross
        obtain ⟨_, hr, _⟩ := cross
        simp [hr, Bytecode.straddles, Nat.mod_lt _ (by decide : 0 < 8), hc]
      · simp only [hc, ↓reduceIte] at cross
        simp [cross, Bytecode.straddles, hc]
    · split at cross
      · obtain ⟨x, hx, _, agree⟩ := cross
        simp only [hx, List.mem_singleton]
        rintro _ rfl
        exact agree
      · simp [cross]
  rw [Configured.exec_of_checked_load lines op rd a imm ob dec checked loc,
    Option.some.injEq] at executed
  subst τ
  cases (recordsAt records j).head? <;> rfl

/-- Every encoded cycle updates each architectural register by the gated increment. -/
theorem register_step (lines : cfg.ZicclsmLines)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (integer : Configured.IntegerRecord bc base) (even : base.nextPc.getLsbD 0 = false)
    (executed : exec w i σ = some τ) (records : List StraddleRecord) (j : ℕ)
    (cross : match crossingFamily w σ i with
      | some fam => ∃ r, recordsAt records j = [r] ∧ r.family = fam ∧ r.Agrees cfg σ bc base parts
      | none => recordsAt records j = []) (r : Reg) :
    τ.read r = σ.read r ^^^ (if r = bc.rd.setWidth 5 ∧ stores bc = false then parts.inc else 0) := by
  have inc (zero : bc.rd.setWidth 5 = 0 → base.rdWriteValue = 0)
      (hs : stores bc = false) (hd : bc.rd.setWidth 5 = 0) : parts.inc = 0 := by
    have eq := ob.rdWrite
    simpa [zero hd, ob.rdPre, hd, hs] using eq.symm
  cases ha : i.isAccess with
  | false =>
    obtain ⟨ex, zero⟩ := register_no_access lines.2 lower ob lane integer ha even
    rw [← Option.some.inj (ex.symm.trans executed)]
    exact Run.read_post ob (inc zero) r
  | true =>
    have hm : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ hm).1] at lower
    cases lower
    have dec := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
    cases i with
    | load op rd a imm =>
      have zero := ((Configured.load_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp dec).2.1
      rw [register_load lines op rd a imm records j ob dec executed cross]
      apply Run.read_post ob
      exact inc (fun h => by rw [rowOf_load_rd] at h; rw [zero, ite_eq_left h])
    | store op src a imm =>
      simp only [rowOf_store_stores, Bool.true_eq_false, and_false, ↓reduceIte]
      cases loc : w.locate (σ.read a + sext imm) op.width with
      | none => simp [exec, loc] at executed
      | some pair =>
        obtain ⟨k, off⟩ := pair
        simp only [exec, loc, Option.bind_eq_bind, Option.bind_some] at executed
        split at executed <;> cases executed <;> simp [State.read]
    | _ => contradiction

end Cycle

open Protocol.Tables (fetch regVal incTable wordBit)
open BinaryJoltQed.Run (regOf regOf_eq initialState)
open BinaryJoltQed.Run.Sound (regAt regAt_zero regAt_succ regVal_eq_regAt)

variable {cfg : Configuration} {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {final : State (2 ^ logKRam widths)}
  {table : Fin (2 ^ logT) → Fin 256 → Bool} {straddle : List StraddleRecord}
  {integer : List MRecord} {encode : IntegerEncoder}
  (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
  (honest : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT)
    table straddle integer)

include prem in
/-- The committed address selects the stored row and listed successors have even PCs. -/
theorem encoded_fetch {j : Fin (2 ^ logT)} {σ : State (2 ^ logKRam widths)} {i : Instr}
    {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    (hf : prog σ.pc = some i) (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (row : table j = Run.committedRow widths ((σ.pc - pub.pcBase).toNat / 4) parts) :
    base.nextPc.getLsbD 0 = false ∧ ∃ k, StoresRow cfg pub k bc ∧
      ∀ f, fetch widths (boolTable table) f j = f k := by
  constructor
  · obtain ⟨next, hn⟩ := Option.isSome_iff_exists.mp ob.succ
    obtain ⟨k, _, pc, _⟩ := prem.rows _ _ hn
    rw [← pc]
    apply aligned_even
    have align := prem.pcRange.aligned
    simp only [PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat]
    omega
  · obtain ⟨k, row', pc, lower', stored⟩ := prem.rows _ _ hf
    cases Option.some.inj (lower'.symm.trans lower)
    rw [← pc, Run.pc_row prem.pcRange] at row
    have hot := Run.committedRow_oneHot widths prem.admissible k.val parts
    obtain ⟨_, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths table j
      (fun c hc => by rw [row]; exact hot c (by simp [Protocol.Layout.constraintChunks, hc]))
    refine ⟨k, stored, fun f => (read f).trans (congrArg f (Fin.ext ?_))⟩
    dsimp
    rw [row, Run.bytecodeIndex_committedRow widths prem.admissible _ _ k.isLt]

/-- Fixed increment columns read back bit by bit. -/
theorem read_inc {j : Fin (2 ^ logT)} {idx : ℕ} {parts : SourceParts}
    (row : table j = Run.committedRow widths idx parts) (b : Fin 64) :
    incTable (boolTable table) b j = wordBit parts.inc b := by
  have eq := Protocol.Tables.column_ofBool (R := ZMod 2) table j (Protocol.Layout.incColumn b)
  rw [row, Run.readColumn_committedRow_inc] at eq
  exact eq

include prem honest in
/-- Induction over run prefixes identifies the register history with the architectural reads. -/
theorem encoded_register (lines : cfg.ZicclsmLines) (r : Fin 32) (b : Fin 64) :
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
    have step := register_step lines lower ob lane int even executed straddle n cross (regOf r)
    rw [regAt_succ _ _ _ _ _ _ lt, ih lt.le σ before, step, read_inc row]
    simp only [wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor, Protocol.Tables.rdWa,
      Protocol.Tables.store, read, stored.rd, stored.store, store_digit, Run.one_add_ofBool,
      Run.ofBool_getLsbD_ite, ← regOf_eq stored.rd_lt]
    by_cases e : r.val = bc.rd.toNat <;> cases stores bc <;> simp [e, Protocol.Tables.ofBool]

include prem honest in
/-- Fetches give both operands and the increment recovers the full destination. -/
theorem encoded_base (lines : cfg.ZicclsmLines) {j : Fin (2 ^ logT)}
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
      encoded_register prem honest lines _ b j.val j.isLt.le σ before, (regOf_eq hx _).mp rfl]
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

/-- An active operation is precisely the mode checked by the integer argument. -/
theorem active_result {low pc : Word} {i : Instr} {bc : BytecodeRow} {base : BaseWords}
    {op : MOp} (lower : Configured.lower cfg low pc i = some bc)
    (int : Configured.IntegerRecord bc base) (active : activeMOp i = some op) :
    base.rdWriteValue = MOp.eval op base.rs1Value base.rs2Value := by
  unfold Configured.lower at lower
  split at lower
  · contradiction
  cases i <;> try contradiction
  all_goals
    cases lower
    simp only [activeMOp] at active
    split at active
    · contradiction
    rename_i nz
    cases active
    simp only [Configured.IntegerRecord, nz, ↓reduceIte] at int
    exact int

/-- Once the native values and flags agree, virtualization changes only the advice width. -/
theorem virtualize_record (j : Fin (2 ^ logT)) (op : MOp) (base : BaseWords)
    (fields : IntegerFields)
    (native : let b := Protocol.laneBase table widths pub j
      b.rs1Value = base.rs1Value ∧ b.rs2Value = base.rs2Value ∧ b.rdWriteValue = base.rdWriteValue)
    (flags : fields.writeTo (laneParts table widths j) = laneParts table widths j) :
    let r : MRecord := ⟨j.val, op, base.rs1Value, base.rs2Value, base.rdWriteValue, fields⟩
    r.committed.virtualize table widths pub j.isLt = r.withCommittedAdvice := by
  obtain ⟨a, b, d⟩ := native
  have hp := congrArg SourceParts.pos flags
  have pos : (laneParts table widths j).pos.toNat = fields.position.val := by
    change BitVec.ofNat 8 fields.position.val = _ at hp
    rw [← hp, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
  have f := congrArg SourceParts.shouldBranch flags
  have g := congrArg SourceParts.jalrLowBit flags
  have h := congrArg SourceParts.keysDiffer flags
  dsimp only [IntegerFields.writeTo] at f g h
  dsimp only [MRecord.committed, CommittedMRecord.virtualize, MRecord.withCommittedAdvice]
  rw [a, b, d, ← f, ← g, ← h]
  congr 2
  exact Fin.ext pos

end BinaryJoltQed.Constraints.Run
