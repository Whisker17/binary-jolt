import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingCycles

/-!
# Replay of honest encodings with aligned accesses

A base-line cycle has no port update. The RV64IM cycle theorem gives the whole
successor, including the value of every register. This allows the same RAM scan
and public-row selection as in the crossing case.
-/

namespace BinaryJoltQed.Machine.Run.AlignedEncoding

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (BytecodeRow Configuration BaseWords SourceParts stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts ProtectedWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks bytecodeIndex ramIndex)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool wordBit bitHom)
open BinaryJoltQed.Run (initialState committedRow regOf regOf_eq)
open BinaryJoltQed.Run.Sound (regAt regAt_zero regAt_succ regVal_eq_regAt)
open BinaryJoltQed.Piop.Composition.MachineProof (crossingDisabled noCrossingFamily)
open BinaryJoltQed.Machine.Run.Replay (Cycle selection)
open private register_no_access from BinaryJoltQed.Constraints.Run.Proofs.Registers
open private lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private final_row memory from BinaryJoltQed.Machine.Run.Proofs.Complete

section Cycle

variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
  {σ τ : State K} {i : Instr} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}

/-- Every aligned cycle updates the selected register by its non-store increment. -/
private theorem registerUpdate (lines : cfg.BaseLines ∧ prog.Aligned)
    (hf : prog σ.pc = some i) (hs : step prog w σ = some τ)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (integer : Configured.IntegerRecord bc base) (even : base.nextPc.getLsbD 0 = false)
    (r : Reg) :
    τ.read r = σ.read r ^^^ (if r = bc.rd.setWidth 5 ∧ stores bc = false then parts.inc else 0) := by
  have actual := Configured.cycle_sound_rv64im cfg lines.1 prog lines.2 w σ i hf bc lower
    base parts ob lane integer
  rw [Option.some.inj (hs.symm.trans actual)]
  apply Run.read_post ob
  intro notStore dest
  have zero : base.rdWriteValue = 0 := by
    cases access : i.isAccess with
    | false => exact (register_no_access lines.1.2 lower ob lane integer access even).2 dest
    | true =>
      have ordinary : i.inM = false := by cases i <;> first | rfl | contradiction
      rw [(lower_of_base_instruction _ _ _ _ ordinary).1] at lower
      cases lower
      have decoded := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
      rw [Configured.decodedRelation_of_baseLines lines.1] at decoded
      cases i with
      | load op rd a imm =>
        rw [rowOf_load_rd] at dest
        rw [((load_decoded ..).mp decoded).2.1, ite_eq_left dest]
      | store => rw [rowOf_store_stores] at notStore; contradiction
      | _ => contradiction
  simpa [zero, ob.rdPre, dest, notStore] using ob.rdWrite.symm

/-- The history placeholders are unused by all base lines, including the advice line. -/
private theorem normalize (lines : cfg.BaseLines)
    (member : ∀ v, bc.variant = some v → v ∈ cfg.variants)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts)) :
    Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc
      {base with prevAddress := 0, prevFT2 := 0} parts) := by
  rw [Configured.laneWords_of_baseLines lines] at lane ⊢
  by_cases advice : bc.variant = some .ADVICE
  · unfold laneWords Configured.laneWords BytecodeRow.outputs at lane ⊢
    simp only [advice] at lane ⊢
    exact lane
  rw [Protocol.laneWords_prev]
  · exact lane
  intro v hv
  obtain ⟨addr, ret, _⟩ := (Configuration.mem_variants_iff cfg v).mp (member v hv)
  exact (Configuration.mem_variants_iff _ _).mpr
    ⟨addr, ret, fun e => (advice (hv.trans (congrArg some e))).elim⟩

end Cycle

section Registers

open Protocol.Tables (fetch regVal incTable)

variable {cfg : Configuration} {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {final : State (2 ^ logKRam widths)}
  {table : Fin (2 ^ logT) → Fin 256 → Bool} {straddle : List StraddleRecord}
  {integer : List MRecord} {encode : IntegerEncoder}
  (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
  (honest : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT)
    table straddle integer)

include prem honest in
/-- Induction over run prefixes identifies the register history with the architectural reads. -/
private theorem encodedRegister (lines : cfg.BaseLines ∧ prog.Aligned) (r : Fin 32) (b : Fin 64) :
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
    have step := registerUpdate lines hf (Run.run_step prog w _ σ τ before after)
      lower ob lane int even (regOf r)
    rw [regAt_succ _ _ _ _ _ _ lt, ih lt.le σ before, step, read_inc row]
    simp only [wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor, Protocol.Tables.rdWa,
      Protocol.Tables.store, read, stored.rd, stored.store, store_digit, Run.one_add_ofBool,
      Run.ofBool_getLsbD_ite, ← regOf_eq stored.rd_lt]
    by_cases e : r.val = bc.rd.toNat <;> cases stores bc <;> simp [e, Protocol.Tables.ofBool]

include prem honest in
/-- Fetches give both operands and the increment recovers the full destination. -/
private theorem encodedBase (lines : cfg.BaseLines ∧ prog.Aligned) {j : Fin (2 ^ logT)}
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
      encodedRegister prem honest lines _ b j.val j.isLt.le σ before, (regOf_eq hx _).mp rfl]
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

end Registers

variable {cfg : Configuration} {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {final : State (2 ^ logKRam widths)}
  {B : Fin (2 ^ logT) → Fin 256 → Bool} {records : List StraddleRecord}
  {integer : List MRecord} {encode : IntegerEncoder}

variable (lines : cfg.BaseLines ∧ prog.Aligned)
  (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
  (honest : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT) B records integer)

include lines prem honest

/-- Decode one honest cycle, normalizing the two history placeholders to the table's zeros. -/
private theorem cycle (j : Fin (2 ^ logT)) :
    ∃ σ τ i bc base p k, Cycle cfg widths pub prog w B records j σ τ i bc base p k := by
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt.le
  obtain ⟨τ, after⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt
  obtain ⟨i, bc, base, p, hf, lower, ob, lane, int, row, _, cross⟩ := honest.cycles j σ before
  obtain ⟨_, i', hf', he, _⟩ := (step_eq_some_iff ..).mp (Run.run_step _ _ _ _ _ before after)
  cases Option.some.inj (hf'.symm.trans hf)
  obtain ⟨k, bc', pc, lower', stored⟩ := prem.rows _ _ hf
  cases Option.some.inj (lower'.symm.trans lower)
  rw [← pc, Run.pc_row prem.pcRange] at row
  rw [noCrossingFamily (prem.windowFlag.trans lines.1.1)] at cross
  change recordsAt records j.val = [] at cross
  let b := {base with prevAddress := 0, prevFT2 := 0}
  have member : ∀ v, bc.variant = some v → v ∈ cfg.variants := by
    intro v hv
    obtain ⟨q, u, hq, hu, _⟩ := stored.variant
    cases Option.some.inj (hu.symm.trans hv)
    exact List.mem_of_getElem? hq
  have ob' : Obligations prog w σ bc b p :=
    ⟨ob.rs1, ob.rs2, ob.rdPre, ob.rdWrite, ob.ramIndex, ob.ramRead, ob.succ, ob.pos⟩
  have lane' := normalize (w := w) lines.1 member lane
  have int' : Configured.IntegerRecord bc b := by
    unfold Configured.IntegerRecord at int ⊢
    split at int <;> simp_all only [b]
  have check : StraddleObligations cfg σ bc b p records j.val :=
    ⟨by rw [cross, crossingDisabled lines.1.1]; rfl, by simp [cross]⟩
  have postEq := Configured.cycle_sound_rv64im cfg lines.1 prog lines.2 w σ i hf bc lower
    b p ob' lane' int'
  have update := extraction_step_eq cfg lines.1.2 prog w σ i hf bc lower b p ob' lane'
    records j.val check
  rw [cross] at update
  have actual := Option.some.inj (postEq.symm.trans (Run.run_step prog w _ _ _ before after))
  have successor : stepWithRecords σ bc b p records j.val = τ := update.trans actual
  refine ⟨σ, τ, i, bc, b, p, k, before, after, hf, lower, pc, stored, row, ob', lane',
    int', check, Or.inl cross, successor, ?_, rfl, rfl⟩
  rw [← successor]
  change b.nextPc = (Run.postTotal σ bc b p).pc
  rw [Run.postTotal, dite_eq_left ob'.ramIndex, post_pc]

/-- All selected addresses and positions are one-hot. -/
private theorem hot : Hot widths B := by
  intro j
  obtain ⟨_, _, _, _, _, p, k, c⟩ := cycle lines prem honest j
  rw [c.row]
  exact Run.committedRow_oneHot widths prem.admissible k.val p

/-- A successful prefix fixes the fetched PC or, after the last cycle, the public final PC. -/
private theorem pc {n : ℕ} (bound : n ≤ 2 ^ logT) {σ : State (2 ^ logKRam widths)}
    (before : run prog w n (initialState pub) = some σ) : Run.Sound.pcAt widths B pub n = σ.pc := by
  by_cases lt : n < 2 ^ logT
  · obtain ⟨u, _, i, bc, _, _, _, c⟩ := cycle lines prem honest ⟨_, lt⟩
    cases Option.some.inj (before.symm.trans c.before)
    rw [Run.Sound.pcAt, dite_eq_left lt]
    change (laneRow cfg B widths pub ⟨n, lt⟩).pc = _
    rw [(selection prem c).1]
    exact (lowered_fields c.lower).2.2.1
  · have hn : n = 2 ^ logT := by omega
    subst n
    cases Option.some.inj (prem.runs.symm.trans before)
    simpa [Run.Sound.pcAt] using prem.final

/-- Replay of the table update and of the RAM scan agree with the machine at every prefix. -/
private theorem history (n : ℕ) (hn : n ≤ 2 ^ logT) :
    let σ := stateAt cfg widths B records pub n
    run prog w n (initialState pub) = some σ ∧ scanRam B widths records pub n = σ.ram := by
  induction n with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    have lt : n < 2 ^ logT := hn
    let j : Fin (2 ^ logT) := ⟨n, lt⟩
    obtain ⟨σ, τ, i, bc, base, p, k, c⟩ := cycle lines prem honest j
    obtain ⟨before, ram⟩ := ih lt.le
    have same := Option.some.inj (before.symm.trans c.before)
    obtain ⟨row, parts, addr, store⟩ := selection prem c
    have next : (Protocol.laneBase B widths pub j).nextPc = base.nextPc :=
      (Run.Sound.nextPc_eq widths B pub j).trans ((pc lines prem honest hn c.after).trans c.next.symm)
    have eq : stateAt cfg widths B records pub (n + 1) = τ := by
      rw [stateAt, dite_eq_left lt, same]
      change stepWithRecords σ (laneRow cfg B widths pub j)
        (Run.stateBase σ _ (laneParts B widths j) (Protocol.laneBase B widths pub j).nextPc)
        (laneParts B widths j) records j.val = τ
      rw [row, parts, next, Run.Sound.stateBase_eq c.ob _ rfl c.prev c.ft, c.update]
    dsimp only
    rw [eq]
    refine ⟨c.after, ?_⟩
    funext word
    rw [same] at ram
    change scanRam B widths records pub (j.val + 1) word = _
    rw [scan_step, ← c.update]
    have norm := Run.Sound.stateBase_eq c.ob _ rfl c.prev c.ft
    have changeRam := postTotal_ram σ bc p base.nextPc c.ob.ramIndex word
    rw [norm] at changeRam
    simp only [stepWithRecords, changeRam, nativeDelta, store, addr, incWord_eq B widths, parts]
    exact congrArg (fun x => x ^^^ _ ^^^ _) (congrFun ram word)

/-- When the run keeps a word, the two disjoint updates at that word vanish separately. -/
theorem protection (F : Type) [Field F] [CharP F 2] (ws : List (ℕ × ℕ))
    (kept : RunKeeps prog w (2 ^ logT) (initialState pub) (ProtectedWord ws)) :
    ProtectionHolds widths (fun j y => (ofBool (B j y) : F)) records pub ws := by
  apply (protection_iff F (hot lines prem honest) ws).mpr
  intro j word hw
  obtain ⟨σ, τ, i, bc, base, p, k, c⟩ := cycle lines prem honest j
  have same := kept _ j.isLt _ _ c.before (Run.run_step _ _ _ _ _ c.before c.after) word hw
  obtain ⟨before, ram⟩ := history lines prem honest j.val j.isLt.le
  obtain ⟨after, ram'⟩ := history lines prem honest (j.val + 1) j.isLt
  rw [Option.some.inj (before.symm.trans c.before)] at ram
  rw [Option.some.inj (after.symm.trans c.after)] at ram'
  rw [← ram', ← ram, scan_step] at same
  have disjoint : recordDelta records j.val word = 0 ∨ nativeDelta widths B pub j word = 0 := by
    obtain ⟨_, parts, _, store⟩ := selection prem c
    rcases c.exclusive with nil | load | zero
    · exact Or.inl (by simp [recordDelta, nil])
    · exact Or.inr (by simp [nativeDelta, store, load])
    · exact Or.inr (by simp [nativeDelta, incWord_eq B widths, parts, zero])
  rcases disjoint with zero | zero
  · refine ⟨?_, zero⟩
    simp [zero] at same
    simpa using congrArg (fun x => scanRam B widths records pub j.val word ^^^ x) same
  · refine ⟨zero, ?_⟩
    simp [zero] at same
    simpa using congrArg (fun x => scanRam B widths records pub j.val word ^^^ x) same

variable {routes : ConfiguredRoutes cfg}

/-- The replayed register and RAM histories give all six live base words of the cycle. -/
private theorem base_eq {j : Fin (2 ^ logT)} {σ τ : State (2 ^ logKRam widths)} {i : Instr}
    {bc : BytecodeRow} {base : BaseWords} {p : SourceParts} {k : Fin (2 ^ logKBytecode widths)}
    (c : Cycle cfg widths pub prog w B records j σ τ i bc base p k) :
    laneBase records B widths pub j = base := by
  have row := c.row
  rw [← Run.pc_row prem.pcRange k, c.pc] at row
  obtain ⟨rs1, rs2, write⟩ := encodedBase prem honest lines c.before c.fetch c.lower c.ob row
  have pre : (Protocol.laneBase B widths pub j).rdPreValue = base.rdPreValue := by
    obtain ⟨_, k', stored, read⟩ := encoded_fetch prem c.fetch c.lower c.ob row
    rw [c.ob.rdPre]
    apply Run.Sound.wordOf_eq_of_bits
    intro b
    simp only [Protocol.Tables.rdPre, Protocol.Tables.rdWa, read, stored.rd, ofBool,
      decide_eq_true_eq]
    rw [Run.sum_indicator _ _ stored.rd_lt, regVal_eq_regAt,
      encodedRegister prem honest lines _ b j.val j.isLt.le σ c.before,
      (Run.regOf_eq stored.rd_lt _).mp rfl]
  have next : (Protocol.laneBase B widths pub j).nextPc = base.nextPc :=
    (Run.Sound.nextPc_eq widths B pub j).trans
      ((pc lines prem honest j.isLt c.after).trans c.next.symm)
  have ram : wordOf (fun b => ramRead widths (boolTable B) records pub b j) = base.ramReadValue := by
    obtain ⟨before, mem⟩ := history lines prem honest _ j.isLt.le
    rw [Option.some.inj (before.symm.trans c.before)] at mem
    have idx := (selection prem c).2.2.1
    rw [(scan_agrees_with_history B widths records pub (hot lines prem honest)).2.1 j, c.ob.ramRead]
    unfold scanRead
    rw [dite_eq_left (by rw [idx]; exact c.ob.ramIndex), mem]
    exact congrArg _ (Fin.ext idx)
  have prev := c.prev
  have ft := c.ft
  unfold laneBase
  cases base
  simp only [BaseWords.mk.injEq]
  exact ⟨rs1, rs2, write, pre, ram, next, prev.symm, ft.symm⟩

/-- All three checks use the same decoded row, base words, and record-aware memory. -/
private theorem checks (j : Fin (2 ^ logT)) :
    Lane.Holds (laneWitness records B widths pub cfg w.lowestAddress j) ∧
    Configured.IntegerRecord (laneRow cfg B widths pub j) (laneBase records B widths pub j) ∧
    StraddleObligations cfg (tableState records B widths pub j) (laneRow cfg B widths pub j)
      (laneBase records B widths pub j) (laneParts B widths j) records j.val := by
  obtain ⟨σ, τ, i, bc, base, p, k, c⟩ := cycle lines prem honest j
  obtain ⟨row, parts, _⟩ := selection prem c
  rw [laneWitness, row, parts, base_eq lines prem honest c]
  refine ⟨(Lane.holds_witness_iff _).mpr c.lane, c.int, move_records c.checked ?_ rfl⟩
  obtain ⟨before, mem⟩ := history lines prem honest _ j.isLt.le
  rw [Option.some.inj (before.symm.trans c.before)] at mem
  rw [← mem]
  exact funext fun k => ((scan_agrees_with_history B widths records pub
    (hot lines prem honest)).1 k j).symm

omit prem honest in
/-- A disabled crossing bit makes the router independent of the load family. -/
private theorem admitted :
    CrossingLoadsAdmitted cfg routes.straddleLoad B widths pub := by
  intro _ j crossing
  rw [crossingBit, crossingDisabled lines.1.1] at crossing
  contradiction

variable (F : Type) [Field F] [CharP F 2]

/-- Public row selection transfers unchanged to the field of the proof. -/
private theorem selected (j : Fin (2 ^ logT)) :
    ∃ k bc, bytecodeIndex widths (B j) = k.val ∧ StoresRow cfg pub k bc ∧
      ∀ f : Fin (2 ^ logKBytecode widths) → F,
        Protocol.Tables.fetch widths (fun j y => ofBool (B j y)) f j = f k := by
  obtain ⟨σ, τ, i, bc, base, p, k, c⟩ := cycle lines prem honest j
  have addr : bytecodeIndex widths (B j) = k.val := by
    rw [c.row, Run.bytecodeIndex_committedRow widths prem.admissible _ _ k.isLt]
  obtain ⟨_, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := F) widths B j
    (fun d hd => hot lines prem honest j d (by simp [constraintChunks, hd]))
  exact ⟨k, bc, addr, c.stored, fun f => (read f).trans (congrArg f (Fin.ext addr))⟩

/-- The selected register indicators give both reads and the destination update, including x0. -/
private theorem registers :
    let bits := fun j y => (ofBool (B j y) : F)
    Protocol.RegisterReads widths bits pub ∧ Protocol.RegisterWrite widths bits pub := by
  intro bits
  have reads : Protocol.RegisterReads widths bits pub := by
    rw [Protocol.registerReads_iff_oneHot]
    intro j
    obtain ⟨k, bc, _, stored, read⟩ := selected lines prem honest F j
    refine ⟨⟨_, stored.rs1_lt⟩, ⟨_, stored.rs2_lt⟩, ⟨_, stored.rd_lt⟩, ?_, ?_, ?_⟩ <;> intro u
    · rw [Protocol.Tables.rs1Ra, read, stored.rs1]
      simp [Fin.ext_iff, ofBool]
    · rw [Protocol.Tables.rs2Ra, read, stored.rs2]
      simp [Fin.ext_iff, ofBool]
    · rw [Protocol.Tables.rdWa, read, stored.rd]
      simp [Fin.ext_iff, ofBool]
  refine ⟨reads, fun j => ⟨fun b => ?_, fun hs b => ?_⟩⟩
  · obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt.le
    unfold bits
    rw [Protocol.Tables.embed_eq_mapTable, Protocol.Tables.regVal_map, regVal_eq_regAt,
      encodedRegister prem honest lines _ _ _ j.isLt.le σ before, Protocol.Tables.map_wordBit]
    simp [Run.regOf, wordBit, ofBool]
  · obtain ⟨_, _, rd, _, _, sel, _⟩ := reads j
    simp [Protocol.Tables.rdPre, sel]
    rw [Protocol.Tables.regVal_succ]
    simp [sel]

/-- The final scan gives the masked outputs over every field of characteristic two. -/
private theorem outputs :
    OutputsAgree widths (fun j y => (ofBool (B j y) : F)) records pub := by
  obtain ⟨reach, mem⟩ := history lines prem honest _ le_rfl
  rw [Option.some.inj (reach.symm.trans prem.runs)] at mem
  intro k b
  rw [scan_final_bits (hot lines prem honest), mem]
  unfold Protocol.Tables.ioMask Protocol.Tables.valIo
  cases hk : pub.ioMask k
  · simp [ofBool]
  · rw [prem.outputs k hk, CharTwo.add_self_eq_zero, mul_zero]

/-- The replayed table satisfies every configured entry at each terminal point. -/
theorem equations (realize : RoutesRealize cfg widths pub w.lowestAddress routes)
    (r : Fin logT → F) :
    let bits := fun j y => (ofBool (B j y) : F)
    ConstraintEquations cfg widths bits records pub w.lowestAddress routes panic r
      (Run.columnRow bits r) := by
  intro bits
  have one := hot lines prem honest
  have checked := checks lines prem honest
  obtain ⟨reads, writes⟩ := registers lines prem honest F
  refine
    { laneRows := ⟨B, fun _ _ => rfl, fun j => (checked j).1⟩
      routedWitness := realize F _ B records one ?_ (admitted (routes := routes) lines)
      integerRecords := ⟨B, fun _ _ => rfl, fun j => (checked j).2.1⟩
      straddleRecords := ⟨honest.straddleInTrace, B, fun _ _ => rfl, fun j => (checked j).2.2⟩
      position := Protocol.positionSelected_of_oneHot B ?_
      bytecodeRow := ?_
      registerReads := reads
      registerWrite := writes
      ramAccess := memory F one
      pcSuccessor := Protocol.pcSuccessor_holds widths bits pub
      columnClaims := fun _ => rfl
      outputs := outputs lines prem honest F
      initialMemory := Protocol.initialMemory_holds widths bits pub
      entryPc := ?_
      finalRow := final_row prem
      chunksOneHot := ?_
      ramWord := ?_
      commitment := ?_ }
  · intro j
    obtain ⟨k, bc, addr, stored, _⟩ := selected lines prem honest F j
    exact ⟨k, bc, addr, stored⟩
  · intro j d
    exact one j (Protocol.Layout.posChunkStart d, 3)
      (by fin_cases d <;> simp [constraintChunks])
  · intro j
    obtain ⟨k, _, _, _, read⟩ := selected lines prem honest F j
    exact ⟨k, read⟩
  · intro b
    let j : Fin (2 ^ logT) := ⟨0, Nat.two_pow_pos _⟩
    obtain ⟨σ, τ, i, bc, base, p, k, c⟩ := cycle lines prem honest j
    have entry : σ = initialState pub := (Option.some.inj c.before).symm
    obtain ⟨k', _, addr, _, read⟩ := selected lines prem honest F j
    rw [c.row, Run.bytecodeIndex_committedRow widths prem.admissible _ _ k.isLt] at addr
    cases Fin.ext addr
    unfold Protocol.Tables.pc bits
    rw [read, c.pc, entry]
    rfl
  · intro d j
    have hd := one j _ (List.getElem_mem d.isLt)
    refine ⟨⟨_, Protocol.Tables.digit_lt _ _ _ hd⟩, fun v => ?_⟩
    unfold Protocol.Tables.mirrorChunk
    refine (Protocol.Tables.restoredEntry_oneHot _ _ _ (Protocol.Tables.column_ofBool _ _)
      _ _ _ hd v.isLt).trans ?_
    simp [Fin.ext_iff]
  · intro j
    obtain ⟨_, sel⟩ := Protocol.ramWordSelected_ramIndex (R := F) widths B j
      (fun d hd => one j d (by simp [constraintChunks, hd]))
    exact ⟨_, sel⟩
  · intro j y
    simp [bits, ofBool]

end BinaryJoltQed.Machine.Run.AlignedEncoding
