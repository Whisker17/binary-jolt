import BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries
import BinaryJoltQed.Spec.Proofs.RunHeader

/-!
# Counting cycles of the extracted execution

Different active cycles need different pointers. Parity allows extra records, so
coverage gives upper bounds on the counts of the replayed run.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Piop.Composition.MachineProof

open Spec Protocol Verifier.Transcript Constraints.Run
open Rv64i (Window State StraddleRecord Instr run Halted)
open Tables (logKRam logKBytecode PublicRows ofBool)
open Machine.Run
open private Checked Checked.mk Checked.lines Checked.lane Checked.checked
  Checked.fetch Checked.history Checked.obligations from BinaryJoltQed.Machine.Run.Proofs.Sound
open private record_family from BinaryJoltQed.Machine.Run.Proofs.Witness
open private classRepresentative from BinaryJoltQed.Spec.Proofs.RunHeader

variable {shape : Shape} (inst : Instance shape)

/-- Changing the public indices transports the rows and machine window together. -/
theorem atDimensions (P : ∀ {a b : ℕ}, Window (2 ^ a) → PublicRows a b → Prop) :
    P (machineWindow inst) (publicRows inst) ↔
      P (ramWindow shape.configuration inst.base) inst.base.pub := by
  have changeIndices (a b : ℕ) (ha : a = inst.base.logKRam) (hb : b = inst.base.logKBytecode) :
      P (cast (congrArg (fun k => Window (2 ^ k)) ha.symm)
          (ramWindow shape.configuration inst.base))
        (cast (congrArg₂ PublicRows ha.symm hb.symm) inst.base.pub) ↔
        P (ramWindow shape.configuration inst.base) inst.base.pub := by
    subst a b
    rfl
  exact changeIndices _ _ (selectedDimensions inst).1 (selectedDimensions inst).2

/-- Reindexing preserves the RAM base and the misaligned-access policy. -/
theorem windowFields :
    (machineWindow inst).lowestAddress = inst.base.lowestAddress.toBitVec ∧
    (machineWindow inst).zicclsm = shape.configuration.zicclsm :=
  (atDimensions inst (fun window _ => window.lowestAddress = inst.base.lowestAddress.toBitVec ∧
    window.zicclsm = shape.configuration.zicclsm)).mpr ⟨rfl, rfl⟩

/-- The two census functions read the same run at the selected dimensions. -/
theorem census {n : ℕ} {states : Fin (n + 1) → SailState}
    (execution : AdmissibleRun inst n states) (bound : n ≤ 2 ^ shape.logT) :
    (∀ op, mCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
      (2 ^ shape.logT) op = integerCount inst.source states (Integer.Records.MOpcode.index op)) ∧
    ∀ fam, crossingCount inst.source (machineWindow inst) (Run.initialState (publicRows inst))
      (2 ^ shape.logT) fam = straddleCount inst.source states (headerFamily fam) :=
  (atDimensions inst (fun window rows =>
    (∀ op, mCount inst.source window (Run.initialState rows) (2 ^ shape.logT) op =
      integerCount inst.source states (Integer.Records.MOpcode.index op)) ∧
    ∀ fam, crossingCount inst.source window (Run.initialState rows) (2 ^ shape.logT) fam =
      straddleCount inst.source states (headerFamily fam))).mpr
    ⟨fun op => (integerCensus execution bound op).1, fun fam => (crossingCensus execution bound fam).1⟩

/-- Active M instructions are precisely the advice rows, with the opcode as immediate. -/
theorem adviceCode {cfg : Bytecode.Configuration} {low pc : Rv64i.Word} {i : Instr}
    {bc : Bytecode.BytecodeRow} (lower : Rv64i.Configured.lower cfg low pc i = some bc) :
    match activeMOp i with
    | some op => bc.variant = some .ADVICE ∧ bc.imm.toNat = (Integer.Records.MOpcode.index op).val
    | none => bc.variant ≠ some .ADVICE := by
  unfold Rv64i.Configured.lower at lower
  split at lower
  · contradiction
  cases i with
  | mulDiv op rd a b | mulDivW op rd a b =>
    cases lower
    by_cases hz : rd = 0 <;> simp only [activeMOp, Rv64i.rowOf, Rv64i.sourceRow, hz, ↓reduceIte]
    · decide
    · cases op <;> exact ⟨trivial, rfl⟩
  | _ =>
    cases lower
    have variant (v : Bytecode.Variant) (x y d : Rv64i.Reg) (imm : Rv64i.Word) :
        (Rv64i.sourceRow pc imm v x y d).variant =
          some (if d = 0 then Rv64i.withRdX0 v else v) := rfl
    simp only [activeMOp, Rv64i.rowOf, variant]
    repeat' first | decide | (split <;> try simp only [variant])

/-- A distinct index for each selected cycle bounds their count by the record list length. -/
private theorem countCovered {α : Type} {T : ℕ} (p : ℕ → Bool) (records : List α)
    (index : α → ℕ) (cover : ∀ j : Fin T, p j.val = true → ∃ r ∈ records, index r = j.val) :
    ((List.range T).filter p).length ≤ records.length := by
  rw [← List.toFinset_card_of_nodup (List.nodup_range.filter _)]
  refine (Finset.card_le_card (t := (records.map index).toFinset) ?_).trans
    ((List.toFinset_card_le _).trans_eq (List.length_map _))
  intro j hj
  obtain ⟨mem, hit⟩ := List.mem_filter.mp (List.mem_toFinset.mp hj)
  exact List.mem_toFinset.mpr (List.mem_map.mpr (cover ⟨j, List.mem_range.mp mem⟩ hit))

variable (sheets : Witness shape)

/-- Each live rank of an opcode is decoded at most once. -/
private theorem integerBound (op : MOp) :
    ((inst.decodeInteger sheets).filter fun r => r.op = op).length ≤
      inst.header.integerCount (Integer.Records.MOpcode.index op) := by
  rw [← rankCapacity inst op]
  unfold Instance.decodeInteger
  cases shape.placement.integer with
  | none => simp
  | some layout =>
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.filter_map, List.length_map, Function.comp_def]
    have eq := congrArg (fun xs : List (MOp × ℕ) =>
      (xs.filter fun x => x.1 = op).length) (List.zipIdx_map_fst 0 inst.integerRanks)
    simp only [List.filter_map, List.length_map, Function.comp_def] at eq
    exact eq.le

/-- The extraction invariant exposes the actual fetch and operands behind each cycle. -/
private theorem checkedTable (mask : shape.configuration.mask = 3)
    (sound : SoundPremises shape.configuration inst.admitted.widths
      (traceBits (shape := shape) sheets) (inst.decodeStraddle sheets) (publicRows inst)
      inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic inst.source) :
    Checked shape.configuration inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩)
      (inst.decodeStraddle sheets) (publicRows inst) (machineWindow inst) inst.source
      inst.statement.panic := by
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  obtain ⟨_, _, eq⟩ := sound.constraints
  obtain ⟨_, embed, lanes⟩ := eq.laneRows
  cases boolBits_eq_of_embed (b₁ := B) embed
  obtain ⟨_, ei, integer⟩ := eq.integerRecords
  cases boolBits_eq_of_embed (b₁ := B) ei
  obtain ⟨_, _, es, checked⟩ := eq.straddleRecords
  cases boolBits_eq_of_embed (b₁ := B) es
  have mapped : traceBits (shape := shape) sheets = Tables.mapTable Tables.bitHom (boolTable B) :=
    Tables.embed_eq_mapTable B
  have lines := lines_of_three mask
  obtain ⟨low, flag⟩ := windowFields inst
  refine Checked.mk lines (flag.trans lines.1) sound.aligned (by have := sound.dims.ram.2; omega)
    (hot_of_embed B _ (fun _ _ => rfl) eq.chunksOneHot) (low.symm ▸ sound.encoded)
    (low.symm ▸ sound.lists) ?_ ?_ ?_ eq.finalRow ?_ integer checked ?_
  · rw [registerReads_iff_oneHot]
    intro j
    obtain ⟨a, b, d, ha, hb, hd, _⟩ := eq.registerReads j
    refine ⟨a, b, d, fun u => Run.Sound.bitHom_injective (F := F128) ?_,
      fun u => Run.Sound.bitHom_injective (F := F128) ?_, fun u => Run.Sound.bitHom_injective (F := F128) ?_⟩
    · rw [← Tables.rs1Ra_map, ← mapped, ha, Tables.map_indicator]
    · rw [← Tables.rs2Ra_map, ← mapped, hb, Tables.map_indicator]
    · rw [← Tables.rdWa_map, ← mapped, hd, Tables.map_indicator]
  · intro j b
    apply Run.Sound.bitHom_injective (F := F128)
    rw [← Tables.regVal_map, ← mapped, (eq.registerWrite j).1, map_zero]
  · intro b
    apply Run.Sound.bitHom_injective (F := F128)
    rw [← Tables.pc_map, ← mapped, Tables.map_wordBit, eq.entryPc]
  · intro j
    rw [low]
    exact (Lane.holds_witness_iff _).mp (lanes j)
  · intro n hn
    have scan := scan_agrees_with_extract F128 _ _ _ _ B _ _ _ _ _ _ sound
      (fun _ _ => rfl) ⟨n, Nat.lt_succ_of_le hn⟩
    unfold Constraints.Run.extract traceBits at scan
    rw [Run.Sound.boolOf_embed] at scan
    exact scan


/-- Count active cycles using one pointer per cycle, ignoring any duplicate pairs. -/
private theorem coverage
    (h : Checked shape.configuration inst.admitted.widths (sheets ⟨0, Nat.two_pow_pos _⟩)
      (inst.decodeStraddle sheets) (publicRows inst) (machineWindow inst) inst.source
      inst.statement.panic)
    (integer : IntegerIdentities inst sheets)
    (extracted : Run.TraceRuns inst.source (machineWindow inst) (publicRows inst)
      inst.statement.panic (extractedTrace inst sheets)) :
    let w := machineWindow inst
    let start := Run.initialState (publicRows inst)
    (∀ op, mCount inst.source w start (2 ^ shape.logT) op ≤
      inst.header.integerCount (Integer.Records.MOpcode.index op)) ∧
    ∀ fam, crossingCount inst.source w start (2 ^ shape.logT) fam ≤
      inst.header.familySlots (headerFamily fam) := by
  intro w start
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let row := Constraints.Run.laneRow shape.configuration B inst.admitted.widths (publicRows inst)
  let state := stateAt shape.configuration inst.admitted.widths B
    (inst.decodeStraddle sheets) (publicRows inst)
  have trace : Run.TraceRuns inst.source w (publicRows inst) inst.statement.panic
      (T := 2 ^ shape.logT) (fun j => state j.val) := by
    unfold extractedTrace Constraints.Run.extract traceBits at extracted
    rw [Run.Sound.boolOf_embed] at extracted
    exact extracted
  have cycle (j : Fin (2 ^ shape.logT)) :
      ∃ i, run inst.source w j.val start = some (state j.val) ∧ inst.source (state j.val).pc = some i ∧
        Rv64i.Configured.lower shape.configuration w.lowestAddress (state j.val).pc i = some (row j) ∧
        crossingFamily w (state j.val) i =
          if crossingBit shape.configuration B inst.admitted.widths (publicRows inst) j then
            some (if Bytecode.stores (row j) then .store else .load) else none := by
    obtain ⟨i, fetch, lower, _⟩ := Checked.fetch h j
    rw [← (Checked.history h _ j.isLt.le).1] at fetch lower
    obtain ⟨_, i', other, executed, _⟩ := (Rv64i.step_eq_some_iff ..).mp (trace.steps j)
    cases Option.some.inj (other.symm.trans fetch)
    exact ⟨i, Run.Sail.run_prefix trace j.castSucc, fetch, lower,
      (crossing_spec (Checked.lines h) lower (Checked.obligations h j) (Checked.lane h j) executed).1⟩
  constructor
  · intro op
    refine le_trans ?_ (integerBound inst sheets op)
    unfold mCount
    apply countCovered _ _ MRecord.cycle
    intro j hit
    obtain ⟨i, reached, fetch, lower, _⟩ := cycle j
    simp only [reached, Option.bind_some, fetch, decide_eq_true_eq] at hit
    have code := adviceCode lower
    rw [hit] at code
    obtain ⟨r, mem, ptr, imm, _⟩ := adviceRecord inst sheets integer j code.1
    have eq : r.op = op := opcodeIndexInjective (Fin.ext (imm.symm.trans code.2))
    exact ⟨r, List.mem_filter.mpr ⟨mem, decide_eq_true eq⟩, ptr⟩
  · intro fam
    refine le_trans ?_ (straddleBound inst sheets fam)
    unfold crossingCount
    apply countCovered _ _ StraddleRecord.cycle
    intro j hit
    obtain ⟨i, reached, fetch, _, cross⟩ := cycle j
    simp only [reached, Option.bind_some, fetch, decide_eq_true_eq, cross] at hit
    split at hit
    · rename_i crossing
      have parity := (Checked.checked h j).parity
      unfold crossingBit at crossing
      rw [crossing] at parity
      obtain ⟨r, mem, ptr⟩ := recordOfOdd StraddleRecord.cycle
        (xs := inst.decodeStraddle sheets) (j := j.val) parity
      have agree := (Checked.checked h j).agrees r (List.mem_filter.mpr ⟨mem, beq_iff_eq.mpr ptr⟩)
      have family := (record_family (Checked.lines h) agree).trans (Option.some.inj hit)
      exact ⟨r, List.mem_filter.mpr ⟨mem, decide_eq_true family⟩, ptr⟩
    · contradiction

/-- The lifted Sail prefix ends exactly at the least halted state used by replay. -/
private theorem firstPrefix
    (trace : Run.TraceRuns inst.source (machineWindow inst) (publicRows inst) inst.statement.panic
      (extractedTrace inst sheets))
    (last : (extractedTrace inst sheets (Fin.last _)).pc = (publicRows inst).final)
    (kept : Rv64i.RunKeeps inst.source (machineWindow inst) (2 ^ shape.logT)
      (Run.initialState (publicRows inst)) (ProtectedWord inst.base.protectedWords)) :
    replay inst sheets ≤ 2 ^ shape.logT ∧
    ∃ states, AdmissibleRun inst (replay inst sheets) states ∧
      haltPc inst (replay inst sheets) = inst.finalPc := by
  classical
  have rep := (atDimensions inst (fun window rows =>
    Rv64i.Represents inst.source (ramImage inst.base) window (Run.initialState rows)
      (sailInit inst))).mpr (represents_sailInit shape inst)
  rw [← trace.initial] at rep
  have cover := (atDimensions inst (fun window _ =>
    ∀ k, Rv64i.CodeWord inst.source window k → ProtectedWord inst.base.protectedWords k)).mpr
    (source_rows_and_code_protected shape inst).2.2.2
  obtain ⟨n, hn, states, start, sail, reps, before⟩ :=
    lift_trace trace (Nat.two_pow_pos _) last cover kept rep
  have lifted := (atDimensions inst (fun window rows => AdmissibleSailRun inst.source
    (ramImage inst.base) window rows inst.statement.panic (ProtectedWord inst.base.protectedWords)
      n states)).mp sail
  have execution := (admissibleRun_iff_machine shape inst n states).mpr ⟨start, lifted⟩
  have halted : Halted inst.source (extractedTrace inst sheets ⟨n, Nat.lt_succ_of_le hn⟩) := by
    have pc := Option.some.inj ((reps (Fin.last n)).pc.symm.trans sail.halts.1)
    change (extractedTrace inst sheets ⟨n, Nat.lt_succ_of_le hn⟩).pc =
      (publicRows inst).final at pc
    rw [Halted, pc]
    exact ⟨sail.halts.2.1, _, sail.halts.2.2, by cases inst.statement.panic <;> rfl⟩
  have found : ∃ m, ∃ hm : m < 2 ^ shape.logT + 1,
      Halted inst.source (extractedTrace inst sheets ⟨m, hm⟩) :=
    ⟨n, Nat.lt_succ_of_le hn, halted⟩
  have same : replay inst sheets = n := by
    rw [replay, dite_eq_left found]
    refine le_antisymm (Nat.find_min' found ⟨_, halted⟩) (le_of_not_gt fun lt => ?_)
    exact before ⟨_, Nat.lt_succ_of_lt lt⟩ lt (Nat.find_spec found).2
  rw [same]
  exact ⟨hn, states, execution⟩

/-- Protection lifts the extracted trace to Sail, and coverage bounds each public census. -/
theorem replaySound (mask : shape.configuration.mask = 3)
    (identities : identitiesRelation inst sheets)
    (sound : SoundPremises shape.configuration inst.admitted.widths
      (traceBits (shape := shape) sheets) (inst.decodeStraddle sheets) (publicRows inst)
      inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic inst.source) :
    HaltingSailRun inst (replay inst sheets) := by
  have h := checkedTable inst sheets mask sound
  obtain ⟨_, _, integer, _, _, _, protect, _⟩ := identities
  obtain ⟨low, flag⟩ := windowFields inst
  rw [← low] at sound
  obtain ⟨trace, last⟩ := extract_trace mask flag sound
  have kept := extract_keeps trace sound protect
  obtain ⟨bound, states, execution, final⟩ := firstPrefix inst sheets trace last kept
  obtain ⟨ints, ports⟩ := coverage inst sheets h integer trace
  obtain ⟨mi, ms⟩ := census inst execution bound
  have counts (i) : integerCount inst.source states i ≤ inst.admitted.header.integerCount i := by
    obtain ⟨op, rfl⟩ := classRepresentative i
    rw [← mi, (acceptedFields inst).1]
    exact ints op
  refine ⟨⟨bound, states, execution, counts, ?_, ?_⟩, final⟩
  · intro plan mem
    have valid := inst.admitted.bitzPlanValid
    rw [show inst.admitted.bitzPlan = some plan from mem] at valid
    have choice : selectedPlan inst.admitted.header.integerCapacity = some plan :=
      of_decide_eq_true valid
    have entries : inst.admitted.header.records.valid = true := by
      have admitted := inst.admitted.recordsValid
      simp only [Spec.recordsAdmitted, Bool.and_eq_true] at admitted
      exact admitted.1.1.1
    exact (Finset.sum_le_sum fun i _ =>
      (counts i).trans (Spec.headerLive _ entries i)).trans (selectedSlots choice)
  · intro family
    obtain ⟨fam, rfl⟩ : ∃ fam, headerFamily fam = family := by
      cases family
      · exact ⟨.load, rfl⟩
      · exact ⟨.store, rfl⟩
    rw [← ms, (acceptedFields inst).1]
    exact ports fam

end BinaryJoltQed.Piop.Composition.MachineProof
