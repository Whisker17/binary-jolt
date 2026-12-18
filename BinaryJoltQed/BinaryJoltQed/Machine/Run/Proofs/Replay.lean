import BinaryJoltQed.Machine.Run.Proofs.Witness
import BinaryJoltQed.Run.Sound.Step

/-!
# Replaying any honest encoding, including protected stores

Every prefix of the replay gives the same RAM contents as the corresponding machine
execution.
-/

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (BytecodeRow Configuration BaseWords SourceParts stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts ProtectedWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks bytecodeIndex ramIndex)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool wordBit)
open BinaryJoltQed.Run (initialState committedRow)
open private register_no_access from BinaryJoltQed.Constraints.Run.Proofs.Registers
open private lower_of_base_instruction cycleRelation_m_iff from BinaryJoltQed.Cycle.M

section Cycle

variable {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
  {σ τ : State K} {i : Instr} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}

/-- Configured instruction rows ignore the two uncommitted history fields. -/
private theorem lane_normalize (lines : cfg.ZicclsmLines)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (member : ∀ v, bc.variant = some v → v ∈ cfg.variants)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts)) :
    Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc
      {base with prevAddress := 0, prevFT2 := 0} parts) := by
  cases ha : i.isAccess with
  | false =>
    by_cases isM : i.inM = true
    · unfold Configured.lower at lower
      split at lower
      · contradiction
      cases i <;> try contradiction
      all_goals
        cases lower
        apply (cycleRelation_m_iff _ _ _ _ _ _ _ _ _ _ ob.pos).mpr
        exact (cycleRelation_m_iff _ _ _ _ _ _ _ _ base parts ob.pos).mp lane
    have ordinary : bc.variant ≠ some .ADVICE := by
      have isBase := Bool.eq_false_iff.mpr isM
      rw [(lower_of_base_instruction _ _ _ _ isBase).1] at lower
      rw [← Option.some.inj lower]
      exact rowOf_ne_advice_of_base _ _ _ isBase
    have width := Configured.access_width_eq_none_of_lower_of_no_access lower ha
    rw [Configured.lane_words_of_no_access lines.2 width] at lane ⊢
    rw [Protocol.laneWords_prev]
    · exact lane
    intro v hv
    obtain ⟨addr, ret, _⟩ := (Configuration.mem_variants_iff cfg v).mp (member v hv)
    exact (Configuration.mem_variants_iff _ _).mpr
      ⟨addr, ret, fun e => (ordinary (hv.trans (congrArg some e))).elim⟩
  | true =>
    have hm : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ hm).1] at lower
    cases lower
    apply (Configured.laneWords_relation _ _ _ _ _ ob.pos).mpr
    have decoded := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
    cases i with
    | load =>
      exact (Configured.load_decoded_zicclsm lines _ _ _ _ _ _ _ _).mpr
        ((Configured.load_decoded_zicclsm lines _ _ _ _ _ _ base parts).mp decoded)
    | store =>
      exact (Configured.store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mpr
        ((Configured.store_decoded_zicclsm lines _ _ _ _ _ _ base parts).mp decoded)
    | _ => contradiction

/-- The honest list has the right parity, and a live record excludes a native RAM update. -/
private theorem honest_records (lines : cfg.ZicclsmLines)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (executed : exec w i σ = some τ) {records : List StraddleRecord} {j : ℕ}
    (cross : match crossingFamily w σ i with
      | some fam => ∃ r, recordsAt records j = [r] ∧ r.family = fam ∧ r.Agrees cfg σ bc base parts
      | none => recordsAt records j = []) :
    StraddleObligations cfg σ bc base parts records j ∧
      (recordsAt records j = [] ∨ stores bc = false ∨ parts.inc = 0) := by
  obtain ⟨family, idle⟩ := crossing_spec lines lower ob lane executed
  rw [family] at cross
  cases hc : bc.crossesWord cfg (parts.pos.toNat % 8) with
  | false =>
    simp only [hc, Bool.false_eq_true, ↓reduceIte] at cross
    exact ⟨⟨by simp [cross, hc], by simp [cross]⟩, Or.inl cross⟩
  | true =>
    simp only [hc, ↓reduceIte] at cross
    obtain ⟨r, hr, _, agree⟩ := cross
    refine ⟨⟨by simp [hr, hc], by simpa [hr] using agree⟩, Or.inr ?_⟩
    cases store : stores bc
    · exact Or.inl rfl
    · exact Or.inr (idle hc store)

/-- A listed successor is even, which suffices for replay without assuming program alignment. -/
private theorem replay_exec (lines : cfg.ZicclsmLines) (flag : w.zicclsm = true)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (integer : Configured.IntegerRecord bc base) (even : base.nextPc.getLsbD 0 = false)
    {records : List StraddleRecord} {j : ℕ}
    (checked : StraddleObligations cfg σ bc base parts records j) :
    exec w i σ = some (Configured.postWithRecord σ bc base parts ob.ramIndex
      (recordsAt records j).head?) := by
  cases ha : i.isAccess with
  | false =>
    have width := Configured.access_width_eq_none_of_lower_of_no_access lower ha
    rw [Configured.records_eq_nil_of_no_access width checked]
    exact (register_no_access lines.2 lower ob lane integer ha even).1
  | true =>
    have hm : i.inM = false := by cases i <;> first | rfl | contradiction
    rw [(lower_of_base_instruction _ _ _ _ hm).1] at lower
    cases lower
    exact Configured.exec_of_checked_access lines flag i ha ob
      ((Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane) checked

end Cycle

namespace Replay

variable {cfg : Configuration} {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {final : State (2 ^ logKRam widths)}
  {B : Fin (2 ^ logT) → Fin 256 → Bool} {records : List StraddleRecord}
  {integer : List MRecord} {encode : IntegerEncoder}

/-- The row, its authenticated words and the update determined by one honest cycle. -/
structure Cycle (cfg : Configuration) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (B : Fin (2 ^ logT) → Fin 256 → Bool)
    (records : List StraddleRecord) (j : Fin (2 ^ logT))
    (σ τ : State (2 ^ logKRam widths)) (i : Instr) (bc : BytecodeRow)
    (base : BaseWords) (p : SourceParts) (k : Fin (2 ^ logKBytecode widths)) : Prop where
  before : run prog w j.val (initialState pub) = some σ
  after : run prog w (j.val + 1) (initialState pub) = some τ
  fetch : prog σ.pc = some i
  lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc
  pc : pub.pc k = σ.pc
  stored : StoresRow cfg pub k bc
  row : B j = committedRow widths k.val p
  ob : Obligations prog w σ bc base p
  lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base p)
  int : Configured.IntegerRecord bc base
  checked : StraddleObligations cfg σ bc base p records j.val
  exclusive : recordsAt records j.val = [] ∨ stores bc = false ∨ p.inc = 0
  update : stepWithRecords σ bc base p records j.val = τ
  next : base.nextPc = τ.pc
  prev : base.prevAddress = 0
  ft : base.prevFT2 = 0

variable (lines : cfg.ZicclsmLines)
  (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
  (honest : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT) B records integer)

include lines prem honest

/-- Decode one honest cycle, normalizing the two history placeholders to the table's zeros. -/
theorem cycle (j : Fin (2 ^ logT)) :
    ∃ σ τ i bc base p k, Cycle cfg widths pub prog w B records j σ τ i bc base p k := by
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt.le
  obtain ⟨τ, after⟩ := Run.run_prefix _ _ _ _ prem.runs j.isLt
  obtain ⟨i, bc, base, p, hf, lower, ob, lane, int, row, _, cross⟩ := honest.cycles j σ before
  obtain ⟨_, i', hf', he, _⟩ := (step_eq_some_iff ..).mp (Run.run_step _ _ _ _ _ before after)
  cases Option.some.inj (hf'.symm.trans hf)
  obtain ⟨k, bc', pc, lower', stored⟩ := prem.rows _ _ hf
  cases Option.some.inj (lower'.symm.trans lower)
  have even := (encoded_fetch prem hf lower ob row).1
  rw [← pc, Run.pc_row prem.pcRange] at row
  obtain ⟨checked, exclusive⟩ := honest_records lines lower ob lane he cross
  let b := {base with prevAddress := 0, prevFT2 := 0}
  have member : ∀ v, bc.variant = some v → v ∈ cfg.variants := by
    intro v hv
    obtain ⟨q, u, hq, hu, _⟩ := stored.variant
    cases Option.some.inj (hu.symm.trans hv)
    exact List.mem_of_getElem? hq
  have ob' : Obligations prog w σ bc b p :=
    ⟨ob.rs1, ob.rs2, ob.rdPre, ob.rdWrite, ob.ramIndex, ob.ramRead, ob.succ, ob.pos⟩
  have lane' := lane_normalize lines lower ob member lane
  have int' : Configured.IntegerRecord bc b := by
    unfold Configured.IntegerRecord at int ⊢
    split at int <;> simp_all only [b]
  have check := move_records checked (τ := σ) rfl (next := b) rfl
  have postEq := replay_exec lines (prem.windowFlag.trans lines.1) lower ob' lane' int' even check
  have update := (extraction_step_eq cfg lines.2 prog w σ i hf bc lower b p ob' lane'
    records j.val check).trans (Option.some.inj (postEq.symm.trans he))
  refine ⟨σ, τ, i, bc, b, p, k, before, after, hf, lower, pc, stored, row, ob', lane',
    int', check, exclusive, update, ?_, rfl, rfl⟩
  rw [← update]
  change b.nextPc = (Run.postTotal σ bc b p).pc
  rw [Run.postTotal, dite_eq_left ob'.ramIndex, post_pc]

omit lines honest in
/-- The table fetches the stored row and recovers all committed parts. -/
theorem selection {j : Fin (2 ^ logT)} {σ τ : State (2 ^ logKRam widths)} {i : Instr}
    {bc : BytecodeRow} {base : BaseWords} {p : SourceParts} {k : Fin (2 ^ logKBytecode widths)}
    (c : Cycle cfg widths pub prog w B records j σ τ i bc base p k) :
    laneRow cfg B widths pub j = bc ∧ laneParts B widths j = p ∧
    ramIndex widths (B j) = p.ramIndex.toNat ∧ storesAt B widths pub j = stores bc := by
  have hot := Run.committedRow_oneHot widths prem.admissible k.val p
  have idx := Run.bytecodeIndex_committedRow widths prem.admissible k.val p k.isLt
  have addr : bytecodeIndex widths (B j) = k.val := c.row ▸ idx
  obtain ⟨lt, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (fun d hd => by rw [c.row]; exact hot d (by simp [constraintChunks, hd]))
  have same : (⟨_, lt⟩ : Fin (2 ^ logKBytecode widths)) = k := Fin.ext addr
  refine ⟨laneRow_of_storesRow cfg B widths pub w.lowestAddress k i bc j (by rw [c.pc]; exact c.lower)
    c.stored (fun f => (read f).trans (congrArg f same)),
    Run.laneParts_committedRow widths prem.admissible B j _ _ c.row c.ob.ramIndex c.ob.pos, ?_, ?_⟩
  · rw [c.row]
    exact (Run.encodes_committedRow_ram widths prem.admissible k.val p).indexOf_eq
      (by rw [Run.ramChunks_widths]; exact c.ob.ramIndex)
  · unfold storesAt
    rw [dite_eq_left lt, same, c.stored.store, store_digit]

/-- All selected addresses and positions are one-hot. -/
theorem hot : Hot widths B := by
  intro j
  obtain ⟨_, _, _, _, _, p, k, c⟩ := cycle lines prem honest j
  rw [c.row]
  exact Run.committedRow_oneHot widths prem.admissible k.val p

/-- A successful prefix fixes the fetched PC or, after the last cycle, the public final PC. -/
theorem pc {n : ℕ} (bound : n ≤ 2 ^ logT) {σ : State (2 ^ logKRam widths)}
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
theorem history (n : ℕ) (hn : n ≤ 2 ^ logT) :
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

end Replay
end BinaryJoltQed.Machine.Run
