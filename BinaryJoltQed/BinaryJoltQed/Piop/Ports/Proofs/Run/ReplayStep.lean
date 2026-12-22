import BinaryJoltQed.Constraints.Run.Proofs.Statements
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
import BinaryJoltQed.Piop.Ports.Proofs.Run.ExtractAgreement

/-!
# Machine prefixes from the epoch-1 tables

The lane equations exclude invalid fetches and fix the register history. The live crossing
checks identify the committed RAM updates with the updates of the reconstructed records.
Together they authenticate the inputs and the successor of each machine step. The last
successor needs a valid public row at the final PC, independently of its variant.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (BaseWords BytecodeRow Configuration SourceParts stores)
open BinaryJoltQed.Piop.Composition.MachineProof (Selected)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (boolTable laneParts wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool bitHom mapTable)
open BinaryJoltQed.Run.Sound (pcAt nextPc_eq regVal_eq_regAt setWidth_ofNat_reg
  wordOf_zero wordOf_add wordOf_mul wordOf_eq_of_bits)
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open private registerReads zeroRegister registerHistory from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer

/-- When Zicclsm is disabled, even a pair of matching records is impossible. Any member
would force odd parity, whereas the crossing selector is zero. -/
private theorem checkedStep {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
    {σ : State K} {i : Instr} {row : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {rs : List StraddleRecord} {n : ℕ}
    (ordinary : cfg.ap = false) (flag : w.zicclsm = cfg.zicclsm) (aligned : prog.Aligned)
    (fetch : prog σ.pc = some i) (lower : Configured.lower cfg w.lowestAddress σ.pc i = some row)
    (ob : Obligations prog w σ row base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress row base parts))
    (integer : Configured.IntegerRecord row base)
    (checked : StraddleObligations cfg σ row base parts rs n) :
    step prog w σ = some (Run.stepWithRecords σ row base parts rs n) := by
  rw [extraction_step_eq cfg ordinary prog w σ i fetch row lower base parts ob lane rs n checked]
  cases enabled : cfg.zicclsm with
  | true =>
    exact Configured.cycle_sound_zicclsm cfg ordinary prog aligned w (flag.trans enabled)
      σ i fetch row lower base parts ob lane integer rs n checked
  | false =>
    have off : row.crossesWord cfg (parts.pos.toNat % 8) = false := by
      rw [BytecodeRow.crosses_word_eq]
      cases row.accessWidth <;> simp [enabled]
    have empty : recordsAt rs n = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro r mem
      have odd := odd_of_record ordinary lower ob lane checked mem
      simp [checked.parity, off] at odd
    rw [empty]
    exact Configured.cycle_sound_rv64im cfg ⟨enabled, ordinary⟩ prog aligned w
      σ i fetch row lower base parts ob lane integer

variable {logT : ℕ} {B : Fin (2 ^ logT) → Fin 256 → Bool} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {rows : List CrossingRow}
  {cfg : Configuration} {prog : Program} {w : Window (2 ^ logKRam widths)}

/-- The same selected bytecode row gives the register selectors, instruction and store gate. -/
private theorem replayFetch (inst : ValidInstance cfg logT widths pub w.lowestAddress prog)
    (hot : Machine.Run.Hot widths B)
    (lanes : ∀ j, Lane.Holds (laneWitness rows B widths pub cfg w.lowestAddress j))
    (j : Fin (2 ^ logT)) :
    (∃ k i row, Protocol.Layout.bytecodeIndex widths (B j) = k.val ∧
      Configured.lower cfg w.lowestAddress (pub.pc k) i = some row ∧ StoresRow cfg pub k row) ∧
    ∃ i, prog (pcAt widths B pub j.val) = some i ∧
      Configured.lower cfg w.lowestAddress (pcAt widths B pub j.val) i =
        some (laneRow cfg B widths pub j) ∧
      Protocol.Tables.store widths (boolTable B) pub j = ofBool (stores (laneRow cfg B widths pub j)) := by
  obtain ⟨bound, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (fun c hc => hot j c (by simp [constraintChunks, hc]))
  let k : Fin (2 ^ logKBytecode widths) := ⟨_, bound⟩
  change ∀ f, Protocol.Tables.fetch widths (boolTable B) f j = f k at read
  have valid : pub.valid k = true := by
    by_contra ne
    have bad : pub.valid k = false := by simpa using ne
    have zero : (fun q => Protocol.Tables.variant widths (boolTable B) pub q j) = fun _ => 0 := by
      funext q
      simp only [Protocol.Tables.variant, read, (inst.encoded.invalid k bad).1]
      rfl
    have none : (laneRow cfg B widths pub j).variant = Option.none := by
      simp only [laneRow, zero, show Protocol.selected (fun _ : Fin (2 ^ 6) => (0 : ZMod 2)) =
        Option.none by decide]
      rfl
    have lane := (Lane.holds_witness_iff _).mp (lanes j)
    have rel := (Configured.laneWords_relation _ _ _ _ _ (Protocol.laneParts_pos_lt B widths j)).mp lane
    unfold Configured.DecodedRelation at rel
    rw [none] at rel
    exact rel
  obtain ⟨i, bc, hf, lower, stored⟩ := inst.lists k valid
  refine ⟨⟨k, i, bc, rfl, lower, stored⟩, ?_⟩
  have pc : pcAt widths B pub j.val = pub.pc k := by
    simp only [pcAt, dite_eq_left j.isLt, Protocol.Tables.pc, read]
    exact Protocol.wordOf_wordBit _
  rw [pc, laneRow_of_storesRow cfg B widths pub _ k i bc j lower stored read]
  refine ⟨i, hf, lower, ?_⟩
  rw [Protocol.Tables.store, read, stored.store, store_digit]

private theorem replayPc (cfg : Configuration) (rows : List CrossingRow)
    (entry : Protocol.EntryPc widths (boolTable B) pub) (n : ℕ) (bound : n ≤ 2 ^ logT) :
    (stateAt B widths pub rows cfg n).pc = pcAt widths B pub n := by
  cases n with
  | zero =>
    simp only [pcAt, dite_eq_left (Nat.two_pow_pos logT)]
    exact (wordOf_eq_of_bits entry).symm
  | succ n =>
    have lt : n < 2 ^ logT := bound
    rw [stateAt, dite_eq_left lt]
    simp only [cycleState, stepWithRecords, Run.postTotal,
      dite_eq_left (Protocol.laneParts_ramIndex_lt B widths ⟨n, lt⟩), post_pc]
    exact nextPc_eq widths B pub ⟨n, lt⟩

/-- The register history proof applies to the reconstructed records once the live value
equations identify the lane witness and the extractor on those records. -/
private theorem replayRegisters {low : Word}
    (ordinary : cfg.ap = false) (hot : Machine.Run.Hot widths B)
    (selected : Selected cfg low widths B pub)
    (lanes : ∀ j, Lane.Holds (laneWitness rows B widths pub cfg low j))
    (storeAt : ∀ j, Protocol.Tables.store widths (boolTable B) pub j =
      ofBool (stores (laneRow cfg B widths pub j)))
    (straddling : RowsStraddle rows) (deltas : DeltasMatch B widths pub rows)
    (j : Fin (2 ^ logT)) (r : Fin 32) :
    (stateAt B widths pub rows cfg j.val).read (BitVec.ofNat 5 r.val) =
      wordOf (fun i => Protocol.Tables.regVal widths (boolTable B) pub r i j) := by
  rw [laneWitness_eq_of_deltasMatch B widths pub rows straddling deltas B cfg low] at lanes
  have zero (t : Fin (2 ^ logT)) (i : Fin 64) :
      Protocol.Tables.regVal widths (boolTable B) pub 0 i t = 0 := by
    rw [regVal_eq_regAt]
    exact zeroRegister ordinary hot selected lanes i t.val t.isLt.le
  by_cases hr : r = 0
  · subst r
    simp only [zero j, wordOf_zero]
    exact read_zero _
  have same := congrFun (extract_eq_of_deltasMatch cfg widths
    (fun t c => (ofBool (B t c) : ZMod 2)) rows pub straddling
    (by rw [Run.Sound.boolOf_embed]; exact deltas)) j.castSucc
  unfold extract Run.extract at same
  rw [Run.Sound.boolOf_embed, Fin.val_castSucc] at same
  rw [same, registerHistory (records := records B widths pub rows) (registerReads hot selected)
    zero storeAt j.val j.isLt.le r hr]
  simp only [regVal_eq_regAt]

/-- The native RAM read uses the committed scan before this cycle. The successor PC is
the next fetch, or the public final row when there is no next cycle. -/
private theorem replayObligations
    (inst : ValidInstance cfg logT widths pub w.lowestAddress prog)
    (ordinary : cfg.ap = false) (hot : Machine.Run.Hot widths B)
    (last : ∃ f, pub.finalRow = some f ∧ pub.valid f = true)
    (lanes : ∀ j, Lane.Holds (laneWitness rows B widths pub cfg w.lowestAddress j))
    (straddling : RowsStraddle rows) (deltas : DeltasMatch B widths pub rows)
    (j : Fin (2 ^ logT)) :
    Obligations prog w (stateAt B widths pub rows cfg j.val) (laneRow cfg B widths pub j)
      (laneBase rows B widths pub j) (laneParts B widths j) := by
  have fetch := replayFetch (w := w) inst hot lanes
  have selected : Selected cfg w.lowestAddress widths B pub := fun t => (fetch t).1
  have storeAt := fun t => (fetch t).2.choose_spec.2.2
  have read := replayRegisters ordinary hot selected lanes storeAt straddling deltas j
  obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, reads⟩ := registerReads hot selected j
  have regs : (laneRow cfg B widths pub j).rs1 = BitVec.ofNat 8 r₁.val ∧
      (laneRow cfg B widths pub j).rs2 = BitVec.ofNat 8 r₂.val ∧
      (laneRow cfg B widths pub j).rd = BitVec.ofNat 8 rd.val :=
    Protocol.laneRow_registers B widths pub j r₁ r₂ rd h₁ h₂ h₃
  obtain ⟨e₁, e₂, e₃⟩ := regs
  refine ⟨?_, ?_, ?_, ?_, Protocol.laneParts_ramIndex_lt B widths j, ?_, ?_,
    Protocol.laneParts_pos_lt B widths j⟩
  · rw [e₁, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).1)
  · rw [e₂, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).2.1)
  · rw [e₃, setWidth_ofNat_reg, read]
    exact congrArg wordOf (funext fun i => (reads i).2.2)
  · change wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j +
        (1 + Protocol.Tables.store widths (boolTable B) pub j) *
          Protocol.Tables.incTable (boolTable B) i j) =
      wordOf (fun i => Protocol.Tables.rdPre widths (boolTable B) pub i j) ^^^ _
    rw [wordOf_add, wordOf_mul, storeAt j, Run.Sound.incWord (widths := widths)]
    cases stores (laneRow cfg B widths pub j) <;> simp [ofBool, CharTwo.add_self_eq_zero]
  · have ramExp : logKRam widths ≤ 64 := by have := inst.dims.ram.2; omega
    have scan := (scanAgreesWithHistory B widths pub rows hot).2.1 j
    have idx := Protocol.laneParts_ramIndex_toNat B widths j
      (fun c hc => hot j c (by simp [constraintChunks, hc])) ramExp
    rw [stateAt_ram_eq_scanRam B widths pub rows cfg inst.encoded inst.lists ramExp hot]
    refine scan.trans ?_
    unfold scanRead
    rw [dite_eq_left (by rw [← idx]; exact Protocol.laneParts_ramIndex_lt B widths j)]
    exact congrArg _ (Fin.ext idx.symm)
  · change (prog (Protocol.laneBase B widths pub j).nextPc).isSome
    rw [nextPc_eq]
    by_cases lt : j.val + 1 < 2 ^ logT
    · obtain ⟨_, hf, _⟩ := (fetch ⟨_, lt⟩).2
      exact Option.isSome_iff_exists.mpr ⟨_, hf⟩
    · obtain ⟨f, final, valid⟩ := last
      obtain ⟨_, _, hf, _⟩ := inst.lists f valid
      rw [PublicRows.pc_finalRow inst.pcRange final] at hf
      simp only [pcAt, lt, ↓reduceDIte]
      exact Option.isSome_iff_exists.mpr ⟨_, hf⟩

/-- The native step and the XOR of all committed port writes yield the machine successor.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
private theorem replayStep
    (inst : ValidInstance cfg logT widths pub w.lowestAddress prog)
    (ordinary : cfg.ap = false) (flag : w.zicclsm = cfg.zicclsm)
    (hot : Machine.Run.Hot widths B) (entry : Protocol.EntryPc widths (boolTable B) pub)
    (last : ∃ f, pub.finalRow = some f ∧ pub.valid f = true)
    (lanes : ∀ j, Lane.Holds (laneWitness rows B widths pub cfg w.lowestAddress j))
    (integer : ∀ j, Configured.IntegerRecord (laneRow cfg B widths pub j) (laneBase rows B widths pub j))
    (straddling : RowsStraddle rows) (deltas : DeltasMatch B widths pub rows)
    (j : Fin (2 ^ logT))
    (checked : StraddleObligations cfg (stateAt B widths pub rows cfg j.val)
      (laneRow cfg B widths pub j) (laneBase rows B widths pub j) (laneParts B widths j)
      (records B widths pub rows) j.val) :
    step prog w (stateAt B widths pub rows cfg j.val) =
      some (stateAt B widths pub rows cfg (j.val + 1)) := by
  obtain ⟨i, hf, lower, _⟩ := (replayFetch (w := w) inst hot lanes j).2
  rw [← replayPc cfg rows entry _ j.isLt.le] at hf lower
  have ob := replayObligations (w := w) inst ordinary hot last lanes straddling deltas j
  have lane := (Lane.holds_witness_iff _).mp (lanes j)
  have machine := checkedStep ordinary flag inst.programAligned hf lower ob lane (integer j) checked
  rw [machine, stateAt, dite_eq_left j.isLt]
  simp only [cycleState, Run.Sound.stateBase_eq ob
    (wordOf fun b => Protocol.Tables.nextPC widths (boolTable B) pub b j) rfl rfl rfl,
    stepWithRecords, Run.stepWithRecords,
    recordDelta_eq_of_deltasMatch B widths pub rows straddling deltas]

/-- **Every extracted prefix is a machine run.** The configured lane and integer entries
and the two live crossing tables suffice for the steps, including the step to the public
final PC. No final instruction variant, output or protection check is needed here. -/
theorem replay_of_liveTables {F : Type} [Field F] [CharP F 2] [DecidableEq F]
    (inst : ValidInstance cfg logT widths pub w.lowestAddress prog)
    (ordinary : cfg.ap = false) (flag : w.zicclsm = cfg.zicclsm)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot widths bits) (entry : Protocol.EntryPc widths bits pub)
    (last : ∃ f, pub.finalRow = some f ∧ pub.valid f = true)
    (laneRows : LaneRowsHold cfg widths bits rows pub w.lowestAddress)
    (integerRows : IntegerRecordsHold cfg widths bits rows pub)
    (cycles : ℕ → LinkCycle)
    (decoded : ∀ j : Fin (2 ^ logT), cycles j.val =
      linkCycleOf cfg (laneRow cfg B widths pub j) (laneBase rows B widths pub j)
        (laneParts B widths j))
    (tables : ∀ family : Family, Table family)
    (layout : rows = (tables .load).live ++ (tables .store).live)
    (valid : ∀ f, (tables f).Valid)
    (inside : ∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam widths)
    (key : ∀ f α b u, TableKeyLinkAt logT (tables f) (fun n => (cycles n).key) α b u)
    (values : ∀ f, ∃ view v,
      ValueReads (tables f) view cycles (scanPairs B widths pub rows (tables f)) v ∧
      ValueHolds (tables f) view v)
    (selector : ℕ → Bool)
    (control : ∀ j : Fin (2 ^ logT), selector j.val =
      (laneRow cfg B widths pub j).crossesWord cfg ((laneParts B widths j).pos.toNat % 8))
    (coverage : CoverageHolds F128 logT selector [(tables .load).records, (tables .store).records]) :
    (∀ j : Fin (2 ^ logT), step prog w (extract cfg widths bits rows pub j.castSucc) =
      some (extract cfg widths bits rows pub j.succ)) ∧
    (∀ j : Fin (2 ^ logT + 1), run prog w j.val (Run.initialState pub) =
      some (extract cfg widths bits rows pub j)) ∧
    (extract cfg widths bits rows pub (Fin.last _)).pc = pub.final := by
  have hot := hot_of_embed B widths embed chunks
  have ramExp : logKRam widths ≤ 61 := by have := inst.dims.ram.2; omega
  obtain ⟨⟨straddling, _, C, ec, deltas, _⟩, checked⟩ :=
    straddleRecordsHold_of_liveTables B widths pub rows cfg inst.encoded inst.lists ramExp hot
      cycles decoded bits embed tables layout valid inside key values selector control coverage
  obtain ⟨D, ed, lanes⟩ := laneRows
  obtain ⟨E, ee, integer⟩ := integerRows
  cases embedded_unique embed ec
  cases embedded_unique embed ed
  cases embedded_unique embed ee
  have embedded : bits = fun j c => ofBool (B j c) := funext fun j => funext (embed j)
  have back : Run.boolOf bits = B := by rw [embedded, Run.Sound.boolOf_embed]
  have first : Protocol.EntryPc widths (boolTable B) pub := by
    have mapped : bits = mapTable bitHom (boolTable B) :=
      embedded.trans (Protocol.Tables.embed_eq_mapTable B)
    intro i
    apply Run.Sound.bitHom_injective (F := F)
    rw [← Protocol.Tables.pc_map, ← mapped, Protocol.Tables.map_wordBit, entry]
  have advance (j : Fin (2 ^ logT)) :
      step prog w (stateAt B widths pub rows cfg j.val) =
        some (stateAt B widths pub rows cfg (j.val + 1)) :=
    replayStep inst ordinary flag hot first last lanes integer straddling deltas j (checked j)
  have reached (n : ℕ) (hn : n ≤ 2 ^ logT) :
      run prog w n (Run.initialState pub) = some (stateAt B widths pub rows cfg n) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [run_add_cycles, ih (Nat.le_of_succ_le hn), Option.bind_eq_bind, Option.bind_some,
        Rv64i.run, advance ⟨n, hn⟩, Option.bind_eq_bind, Option.bind_some, Rv64i.run]
  unfold extract
  rw [back]
  refine ⟨advance, fun j => reached j.val (Nat.le_of_lt_succ j.isLt), ?_⟩
  rw [Fin.val_last, replayPc cfg rows first _ le_rfl]
  simp [pcAt]

end BinaryJoltQed.Constraints.Run.Epoch1
