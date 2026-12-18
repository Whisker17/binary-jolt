import BinaryJoltQed.Machine.Run.Proofs.Replay

/-!
# The configured entries on the replayed honest witness

The replayed witness satisfies the configured equations at every terminal point over a
field of characteristic two.
-/

namespace BinaryJoltQed.Machine.Run.Replay

open BinaryJoltQed.Constraints.Run
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Bytecode (BytecodeRow Configuration BaseWords SourceParts stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks bytecodeIndex)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool wordBit bitHom)
open BinaryJoltQed.Run (initialState)
open BinaryJoltQed.Run.Sound (regVal_eq_regAt ramVal_eq_ramAt ramAt_succ sum_prefix_succ)

variable {cfg : Configuration} {logT : ℕ} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
  {w : Window (2 ^ logKRam widths)} {panic : Bool} {final : State (2 ^ logKRam widths)}
  {B : Fin (2 ^ logT) → Fin 256 → Bool} {records : List StraddleRecord}
  {integer : List MRecord} {encode : IntegerEncoder} {routes : ConfiguredRoutes cfg}
  (lines : cfg.ZicclsmLines)
  (prem : HonestPremises (logT := logT) cfg widths pub prog w panic final)
  (honest : HonestEncoding cfg encode widths pub prog w (initialState pub) (2 ^ logT) B records integer)

include prem in
/-- The selected halt has the configured variant selector and zero operands. -/
private theorem final_row : FinalRowHalts cfg widths pub panic := by
  obtain ⟨k, bc, pc, lower, stored⟩ := prem.rows _ _ prem.halts
  have eq : bc = rowOf w.lowestAddress final.pc (Run.haltInstr panic) := by
    cases panic <;> exact Option.some.inj lower.symm
  subst bc
  obtain ⟨hv, imm, rs1, rs2⟩ := Run.rowOf_haltInstr w.lowestAddress final.pc panic
  obtain ⟨q, v, hq, variant, sel⟩ := stored.variant
  rw [hv, Option.some.injEq] at variant
  subst v
  refine ⟨prem.pcRange, k, Run.finalRow_of_pc prem.pcRange (pc.trans prem.final.symm),
    stored.valid, ⟨q, by simp [sel], hq⟩, by rw [stored.imm, imm]; rfl, ?_⟩
  congr 1
  funext u
  rw [stored.rs1, stored.rs2, rs1, rs2]

include prem in
/-- Every integer record is the encoder applied to the authenticated operands and result. -/
theorem integer_holds (arg : IntegerArgument)
    (enc : HonestEncoding cfg arg.encode widths pub prog w (initialState pub) (2 ^ logT)
      B records integer) (r : MRecord) (hr : r ∈ integer) : arg.Holds r := by
  have bound := enc.integerInTrace r hr
  obtain ⟨σ, before⟩ := Run.run_prefix _ _ _ _ prem.runs bound.le
  obtain ⟨i, bc, base, p, _, lower, _, _, int, _, hm, _⟩ := enc.cycles ⟨_, bound⟩ σ before
  have here : r ∈ mRecordsAt integer r.cycle := by simp [mRecordsAt, hr]
  split at hm
  · rename_i op active
    rw [hm.2, List.mem_singleton] at here
    rw [here, active_result lower int active]
    exact arg.complete _ _ _ _
  · rw [hm] at here
    contradiction

include lines prem honest

/-- The replayed register and RAM histories give all six live base words of the cycle. -/
private theorem base_eq {j : Fin (2 ^ logT)} {σ τ : State (2 ^ logKRam widths)} {i : Instr}
    {bc : BytecodeRow} {base : BaseWords} {p : SourceParts} {k : Fin (2 ^ logKBytecode widths)}
    (c : Cycle cfg widths pub prog w B records j σ τ i bc base p k) :
    laneBase records B widths pub j = base := by
  have row := c.row
  rw [← Run.pc_row prem.pcRange k, c.pc] at row
  obtain ⟨rs1, rs2, write⟩ := encoded_base prem honest lines c.before c.fetch c.lower c.ob row
  have pre : (Protocol.laneBase B widths pub j).rdPreValue = base.rdPreValue := by
    obtain ⟨_, k', stored, read⟩ := encoded_fetch prem c.fetch c.lower c.ob row
    rw [c.ob.rdPre]
    apply Run.Sound.wordOf_eq_of_bits
    intro b
    simp only [Protocol.Tables.rdPre, Protocol.Tables.rdWa, read, stored.rd, ofBool,
      decide_eq_true_eq]
    rw [Run.sum_indicator _ _ stored.rd_lt, regVal_eq_regAt,
      encoded_register prem honest lines _ b j.val j.isLt.le σ c.before,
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

/-- If the load family is absent, a crossing load would contribute to its zero count. -/
private theorem admitted (absent : routes.straddleLoad = false →
    crossingCount prog w (initialState pub) (2 ^ logT) .load = 0) :
    CrossingLoadsAdmitted cfg routes.straddleLoad B widths pub := by
  intro off j crossing
  obtain ⟨σ, τ, i, bc, base, p, k, c⟩ := cycle lines prem honest j
  obtain ⟨row, parts, _⟩ := selection prem c
  rw [crossingBit, row, parts] at crossing
  rw [row]
  obtain ⟨_, i', fetch, he, _⟩ := (step_eq_some_iff ..).mp (Run.run_step _ _ _ _ _ c.before c.after)
  cases Option.some.inj (fetch.symm.trans c.fetch)
  have family := (crossing_spec lines c.lower c.ob c.lane he).1
  cases store : stores bc with
  | true => rfl
  | false =>
    have nil := List.length_eq_zero_iff.mp (absent off)
    have no := List.filter_eq_nil_iff.mp nil j.val (List.mem_range.mpr j.isLt)
    simp [c.before, c.fetch, family, crossing, store] at no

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
      encoded_register prem honest lines _ _ _ j.isLt.le σ before, Protocol.Tables.map_wordBit]
    simp [Run.regOf, wordBit, ofBool]
  · obtain ⟨_, _, rd, _, _, sel, _⟩ := reads j
    simp [Protocol.Tables.rdPre, sel]
    rw [Protocol.Tables.regVal_succ]
    simp [sel]

omit lines prem honest in
/-- A selected RAM word reads its history, and each following history includes all port updates. -/
private theorem memory (one : Hot widths B) :
    RamAccess widths (fun j y => (ofBool (B j y) : F)) records pub := by
  intro j
  obtain ⟨lt, sel⟩ := Protocol.ramWordSelected_ramIndex (R := F) widths B j
    (fun d hd => one j d (by simp [constraintChunks, hd]))
  refine ⟨_, sel, fun b => ⟨?_, ?_⟩⟩
  · simp [ramRead, sel]
  · intro hs k
    simp only [ramVal, ramVal_eq_ramAt, Fin.lt_def]
    rw [ramAt_succ _ _ _ _ _ _ j.isLt, sum_prefix_succ, dite_eq_left j.isLt, sel]
    split <;> simp [add_assoc, add_left_comm, add_comm]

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
    (absent : routes.straddleLoad = false → crossingCount prog w (initialState pub) (2 ^ logT) .load = 0)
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
      routedWitness := realize F _ B records one ?_ (admitted lines prem honest absent)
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

end BinaryJoltQed.Machine.Run.Replay
