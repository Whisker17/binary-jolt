import BinaryJoltQed.Constraints.Run.Proofs.Counts

/-!
# Agreement on native columns

Agreement on the native columns preserves the reads, rows and states that the extractor
uses.
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts Variant stores)
open BinaryJoltQed.Protocol (boolTable wordOf laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

open Protocol.Layout
open Protocol.Tables hiding ramVal ramRead ramFinal source routedWitness

/-- Placement of the bytecode chunks can only extend the RAM column range. -/
private theorem end_append (xs ys : List ℕ) (s : ℕ) :
    startAt s xs xs.length ≤ startAt s (xs ++ ys) (xs ++ ys).length := by
  induction xs generalizing s with
  | nil => exact le_startAt _ _ _
  | cons x xs ih => exact ih _

variable {T : ℕ} {w : ChunkWidths} {B C : Fin T → Fin 256 → Bool}

/-- Agreement on the native prefix of each row. -/
def NativeAgree (w : ChunkWidths) (B C : Fin T → Fin 256 → Bool) : Prop :=
  ∀ j c, c.val < usedColumns w → B j c = C j c

/-- Reading the fixed fields and decoding RAM digits ignores every spare bit. -/
theorem NativeAgree.parts (h : NativeAgree w B C) : laneParts B w = laneParts C w := by
  funext j
  have fixed := fixed_le_used w
  have col (y : ℕ) (hy : y < usedColumns w) : readColumn (B j) y = readColumn (C j) y := by
    unfold readColumn
    split
    · exact h j _ hy
    · rfl
  have idx (cs : List (ℕ × ℕ)) (sub : ∀ c ∈ cs, c ∈ constraintChunks w) :
      indexOf (B j) cs = indexOf (C j) cs := by
    induction cs with
    | nil => rfl
    | cons c cs ih =>
      obtain ⟨s, k⟩ := c
      have bound : s + indicators k ≤ usedColumns w :=
        chunk_end_le (sub (s, k) (by simp))
      have digitEq (i : ℕ) : digitBit (B j) s k i = digitBit (C j) s k i := by
        unfold digitBit
        have subrange : ∀ x ∈ List.range (indicators k), s + x < usedColumns w :=
          fun x hx => by have := List.mem_range.mp hx; omega
        generalize List.range (indicators k) = xs at *
        generalize false = acc
        induction xs generalizing acc with
        | nil => rfl
        | cons x xs ih =>
          rw [List.foldl_cons, List.foldl_cons, col _ (subrange x (by simp))]
          exact ih (fun a ha => subrange a (by simp [ha])) _
      simp only [indexOf, digit, digitEq, ih (fun d hd => sub d (by simp [hd]))]
  have ram := idx (ramChunks w) (fun d hd => by simp [constraintChunks, hd])
  have pos := idx posChunks (fun d hd => by simp [constraintChunks_eq, hd])
  unfold posChunks at pos
  have inc (i : Fin 64) := col (incColumn i) (by unfold incColumn; omega)
  simp only [laneParts, ramIndex, ram, pos, inc, col keysDifferColumn (by unfold keysDifferColumn; omega),
    col shouldBranchColumn (by unfold shouldBranchColumn; omega),
    col jalrLowBitColumn (by unfold jalrLowBitColumn; omega)]

section Field
variable {F : Type} [Field F] [CharP F 2] {a b : Fin T → Fin 256 → F}

/-- The primitive reads through which the constraint tables depend on the commitment. -/
structure SameReads (w : ChunkWidths) (a b : Fin T → Fin 256 → F) : Prop where
  fetchEq : fetch w a = fetch w b
  ramEq : ramRa w a = ramRa w b
  posEq : posTable a = posTable b
  mirrorEq : mirrorChunk w a = mirrorChunk w b
  incEq : incTable a = incTable b
  sbEq : sbTable a = sbTable b
  variantEq : variantBits w a = variantBits w b

/-- The omitted zero digit also agrees because it is restored from the stored indicators. -/
theorem NativeAgree.reads (h : NativeAgree w B C) (F : Type) [Field F] [CharP F 2] :
    SameReads w (fun j c => (Protocol.Tables.ofBool (B j c) : F))
      (fun j c => Protocol.Tables.ofBool (C j c)) := by
  let x := fun j c => (Protocol.Tables.ofBool (B j c) : F)
  let y := fun j c => (Protocol.Tables.ofBool (C j c) : F)
  have fixed := fixed_le_used w
  have col (j : Fin T) (n : ℕ) (hn : n < usedColumns w) : column x j n = column y j n := by
    unfold column
    split
    · exact congrArg Protocol.Tables.ofBool (h j _ hn)
    · rfl
  have restored (s k : ℕ) (mem : (s, k) ∈ constraintChunks w) (v : ℕ) (hv : v < 2 ^ k)
      (j : Fin T) : restoredEntry x (fun d => s + d - 1) k v j =
        restoredEntry y (fun d => s + d - 1) k v j := by
    have bound : s + (2 ^ k - 1) ≤ usedColumns w := chunk_end_le mem
    unfold restoredEntry
    split
    · congr 1
      exact Finset.sum_congr rfl fun d hd => col j (s + d - 1) (by obtain ⟨_, _⟩ := Finset.mem_Ico.mp hd; omega)
    · exact col j (s + v - 1) (by omega)
  have prod (cs : List (ℕ × ℕ)) (sub : ∀ d ∈ cs, d ∈ constraintChunks w) :
      chunkProduct x cs = chunkProduct y cs := by
    induction cs with
    | nil => funext n j; rfl
    | cons c cs ih =>
      obtain ⟨s, k⟩ := c
      funext n j
      rw [chunkProduct, chunkProduct, restored s k (sub _ (by simp)) _ (Nat.mod_lt _ (by positivity)),
        ih (fun d hd => sub d (by simp [hd]))]
  change SameReads w x y
  constructor
  · funext f j
    simp only [fetch, bcRa, prod (bytecodeChunks w) (fun d hd => by simp [constraintChunks, hd])]
  · funext k j
    exact congrFun (congrFun (prod (ramChunks w) (fun d hd => by simp [constraintChunks, hd])) k.val) j
  · funext d v j
    exact restored _ _ (by fin_cases d <;> simp [constraintChunks]) _ v.isLt j
  · funext c v j
    exact restored _ _ (List.getElem_mem c.isLt) _ v.isLt j
  · funext i j
    exact col j (incColumn i) (by unfold incColumn; omega)
  · funext j
    exact col j shouldBranchColumn (by unfold shouldBranchColumn; omega)
  · funext z j
    unfold variantBits
    split
    · rename_i hz
      exact col j _ (hz.2.trans_le (end_append w.ram w.bytecode fixedColumns))
    · rfl

variable (pub : PublicRows (logKRam w) (logKBytecode w)) (rs : List StraddleRecord)

/-- Equality of the routed witness for arbitrary tensors, including both memory widths. -/
theorem SameReads.routed (h : SameReads w a b) {cfg : Configuration} (routes : ConfiguredRoutes cfg) :
    routedWitness w a rs pub routes = routedWitness w b rs pub routes := by
  have sel : select w a pub = select w b pub := by
    funext r
    cases r <;> funext u j <;>
      simp only [select, variant, shiftKind, accessKind, keyKind, branch, h.fetchEq, h.sbEq, h.posEq]
  have registers : regVal w a pub = regVal w b pub := by
    funext k i j
    simp only [regVal, store, rdWa, h.fetchEq, h.incEq]
  have first : rs1 w a pub = rs1 w b pub := by
    funext i j
    simp only [rs1, registers, rs1Ra, h.fetchEq]
  have second : rs2 w a pub = rs2 w b pub := by
    funext i j
    simp only [rs2, registers, rs2Ra, h.fetchEq]
  have dest : rdPre w a pub = rdPre w b pub := by
    funext i j
    simp only [rdPre, registers, rdWa, h.fetchEq]
  have immediate : imm w a pub = imm w b pub := by
    funext i j
    simp only [imm, h.fetchEq]
  have vw : variantWord w a pub = variantWord w b pub := by
    have successor : nextPC w a pub = nextPC w b pub := by
      funext i j
      simp only [nextPC, pc, h.fetchEq]
    have fallThrough : ft w a pub = ft w b pub := by funext i j; simp only [ft, h.fetchEq]
    have target : pcImm w a pub = pcImm w b pub := by funext i j; simp only [pcImm, h.fetchEq]
    have current : pc w a pub = pc w b pub := by funext i j; simp only [pc, h.fetchEq]
    rw [variantWord, variantWord, first, second, dest, immediate, successor, fallThrough, target, current]
  have cw : compareWord w a pub = compareWord w b pub := by
    rw [compareWord, compareWord, first, second, immediate]
  have src : source w a rs pub cfg.zicclsm routes.straddleLoad =
      source w b rs pub cfg.zicclsm routes.straddleLoad := by
    funext r
    cases r <;> funext u j <;>
      simp only [source, Protocol.Tables.source, vw, cw, second, dest,
        ramRead, ramVal, Protocol.Tables.ramVal, ft, pcImm, store, h.fetchEq, h.incEq, h.ramEq, h.variantEq]
  funext c j
  simp only [routedWitness, src, sel]

end Field

variable (pub : PublicRows (logKRam w) (logKBytecode w)) (rs : List StraddleRecord)

/-- Equality of the fetched row, including the reconstructed mode. -/
theorem NativeAgree.row (h : NativeAgree w B C) (cfg : Configuration) :
    laneRow cfg B w pub = laneRow cfg C w pub := by
  have hf : fetch w (boolTable B) = fetch w (boolTable C) := (h.reads (ZMod 2)).fetchEq
  funext j
  simp only [laneRow, variant, pc, imm, ft, pcImm, rs1Ra, rs2Ra, rdWa, hf]
  rfl

/-- All native base words and the pre-cycle state use only address products and fixed bits. -/
theorem NativeAgree.words (h : NativeAgree w B C) :
    Protocol.laneBase B w pub = Protocol.laneBase C w pub ∧
    laneBase rs B w pub = laneBase rs C w pub ∧ tableState rs B w pub = tableState rs C w pub := by
  have h' : SameReads w (boolTable B) (boolTable C) := h.reads (ZMod 2)
  refine ⟨?_, ?_, ?_⟩ <;> funext j <;>
    simp only [laneBase, Protocol.laneBase, tableState, rs1, rs2, rdPre, ramRead, ramVal,
      Protocol.Tables.ramRead, Protocol.Tables.ramVal, regVal, nextPC, pc, store, rs1Ra, rs2Ra,
      rdWa, h'.fetchEq, h'.incEq, h'.ramEq]

/-- The extractor uses the same rows, parts and successor PC on the two tables. -/
theorem NativeAgree.states (h : NativeAgree w B C) (cfg : Configuration) :
    stateAt cfg w B rs pub = stateAt cfg w C rs pub := by
  have hf : fetch w (boolTable B) = fetch w (boolTable C) := (h.reads (ZMod 2)).fetchEq
  funext n
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [stateAt, cycleState, h.row pub cfg, h.parts, nextPC, pc, hf, ih]

/-- Native agreement transports all entries given the destination column evaluation. -/
theorem NativeAgree.equations {F : Type} [Field F] [CharP F 2] {logT : ℕ}
    {w : ChunkWidths} {B C : Fin (2 ^ logT) → Fin 256 → Bool}
    (h : NativeAgree w B C) {cfg : Configuration} {rs : List StraddleRecord}
    {pub : PublicRows (logKRam w) (logKBytecode w)} {low : Word}
    {routes : ConfiguredRoutes cfg} {panic : Bool} {r : Fin logT → F}
    {claimed : Fin width → F}
    (eqs : ConstraintEquations cfg w (fun j c => Protocol.Tables.ofBool (C j c)) rs pub low
      routes panic r claimed) :
    let bits := fun j c => (Protocol.Tables.ofBool (B j c) : F)
    ConstraintEquations cfg w bits rs pub low routes panic r (Run.columnRow bits r) := by
  intro bits
  have reads := h.reads F
  have row := h.row pub cfg
  obtain ⟨_, base, state⟩ := h.words pub rs
  have parts := h.parts
  have witness : laneWitness rs B w pub cfg low = laneWitness rs C w pub cfg low := by
    funext j
    simp only [laneWitness, row, base, parts]
  have embed : ∀ j c, (Protocol.Tables.ofBool (C j c) : F) =
      Protocol.Tables.ofBool (C j c) := fun _ _ => rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, fun _ => rfl, ?_, ?_, ?_,
    eqs.finalRow, ?_, ?_, ?_⟩
  · obtain ⟨D, e, holds⟩ := eqs.laneRows
    cases embedded_unique embed e
    exact ⟨B, fun _ _ => rfl, witness.symm ▸ holds⟩
  · obtain ⟨D, e, identity⟩ := eqs.routedWitness
    cases embedded_unique embed e
    refine ⟨B, fun _ _ => rfl, fun c hc j => ?_⟩
    unfold bits
    rw [reads.routed pub rs routes, witness]
    simpa only [crossingCorrection, crossingBit, row, parts] using identity c hc j
  · obtain ⟨D, e, checked⟩ := eqs.integerRecords
    cases embedded_unique embed e
    refine ⟨B, fun _ _ => rfl, ?_⟩
    rw [row, base]
    exact checked
  · obtain ⟨bound, D, e, checked⟩ := eqs.straddleRecords
    cases embedded_unique embed e
    refine ⟨bound, B, fun _ _ => rfl, ?_⟩
    rw [state, row, base, parts]
    exact checked
  · unfold Protocol.PositionSelected bits
    rw [reads.posEq]
    exact eqs.position
  · unfold Protocol.BytecodeRowSelected bits
    rw [reads.fetchEq]
    exact eqs.bytecodeRow
  · simpa only [Protocol.RegisterReads, bits, rs1, rs2, rdPre, regVal, store, rdWa, rs1Ra,
      rs2Ra, reads.fetchEq, reads.incEq] using eqs.registerReads
  · simpa only [Protocol.RegisterWrite, bits, rdPre, regVal, rdWa, store, reads.fetchEq,
      reads.incEq] using eqs.registerWrite
  · simpa only [RamAccess, bits, ramRead, ramVal, Protocol.Tables.ramVal, store,
      reads.ramEq, reads.fetchEq, reads.incEq] using eqs.ramAccess
  · simpa only [Protocol.PcSuccessor, bits, nextPC, pc, reads.fetchEq] using eqs.pcSuccessor
  · simpa only [OutputsAgree, bits, ramFinal, Protocol.Tables.ramFinal, store, reads.ramEq,
      reads.fetchEq, reads.incEq] using eqs.outputs
  · simpa only [Protocol.InitialMemory, bits, regVal, rdWa, Protocol.Tables.ramVal, store,
      reads.ramEq, reads.fetchEq, reads.incEq] using eqs.initialMemory
  · simpa only [Protocol.EntryPc, bits, pc, reads.fetchEq] using eqs.entryPc
  · unfold Protocol.ChunksOneHot bits
    rw [reads.mirrorEq]
    exact eqs.chunksOneHot
  · unfold Protocol.RamWordSelected bits
    rw [reads.ramEq]
    exact eqs.ramWord
  · intro j c
    unfold bits
    cases B j c <;> simp [Protocol.Tables.ofBool]

end BinaryJoltQed.Constraints.Run
