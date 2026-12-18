import BinaryJoltQed.Constraints.Run.Proofs.VariantBlock

/-!
# Memory forms and their wires

Each memory wire reads the corresponding bit of the lane source, and the wires of a form
give the bits of its value.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

/-- Memory forms can read the increment only in the pass for crossing loads. -/
def available (cross : Bool) (s : Source) : Bool :=
  s == .RamReadValue || s == .RdPreValue || (s == .Inc && cross)

/-- The memory table check combines wire bounds with availability of the source word. -/
def checkedForm (cross : Bool) (f : Form) : Bool :=
  formWF f && f.all fun t => available cross t.source

/-- Both forms at each byte position satisfy the source discipline of their pass. -/
theorem memory_checks (cfg : Configuration) (a : AccessKind) {p : ℕ} (hp : p < 8) :
    checkedForm (Configured.skipsLoad cfg a p) ((loadFormForTable cfg a).getD p []) = true ∧
    checkedForm (Configured.skipsLoad cfg a p) ((storeFormForTable cfg a).getD p []) = true := by
  suffices ∀ i : Fin 8,
      checkedForm (Configured.skipsLoad cfg a i.val) ((loadFormForTable cfg a).getD i.val []) = true ∧
      checkedForm (Configured.skipsLoad cfg a i.val) ((storeFormForTable cfg a).getD i.val []) = true
    from this ⟨p,hp⟩
  unfold loadFormForTable storeFormForTable Configured.skipsLoad
  cases cfg.zicclsm <;> cases a <;> decide

/-- The two residual forms placed at a single memory selector. -/
def memoryBlock (cfg : Configuration) (ctx : Context) (a : AccessKind) (p : ℕ) : List Entry :=
  let h := p + 8 * cfg.accessKinds.idxOf a
  Configured.form cfg ctx .memory rdResidual h .NOOP ((loadFormForTable cfg a).getD p []) ++
    Configured.form cfg ctx .memory ramResidual h .NOOP ((storeFormForTable cfg a).getD p [])

/-- The ordinary pass uses non-skipped positions, the supplementary pass just the skipped ones. -/
def pass (cfg : Configuration) (ctx : Context) (cross : Bool) : List Entry :=
  cfg.accessKinds.flatMap fun a => (List.range 8).flatMap fun p =>
    if Configured.skipsLoad cfg a p = cross then memoryBlock cfg ctx a p else []

/-- The unoccupied builder makes the ordinary pass. -/
theorem main_pass (cfg : Configuration) (ctx : Context) :
    Configured.memoryToggles cfg ctx = pass cfg ctx false := by
  simp only [Configured.memoryToggles, pass, memoryBlock, Bool.eq_false_iff, ite_not]

/-- The crossing-load supplement makes the second pass. -/
theorem extra_pass (cfg : Configuration) (ctx : Context) :
    crossingLoadToggles cfg ctx = pass cfg ctx true := rfl

/-- The three possible source words of a memory form all fit the packed sort key. -/
theorem memory_form_bound (cfg : Configuration) (ctx : Context) (base h : ℕ)
    {f : Form} (hf : formWF f = true) :
    Block 1024 h (Configured.form cfg ctx .memory base h .NOOP f) := by
  refine block_flatMap fun w hw => ?_
  have hb := (formWires_lt hf hw).2
  intro e he
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp he
  refine ⟨?_, rfl⟩
  simp only [Configured.sources] at hx
  split at hx
  · rename_i n hn
    have small : n ≤ 2 := by
      revert hn
      cases w.source <;> cases cfg.zicclsm <;> simp [Configured.routerWord, routerWord] <;>
        intro h <;> omega
    split at hx
    · simp at hx
    · simp only [List.mem_singleton] at hx
      change x < 1024
      omega
  · simp at hx

/-- Both residual forms carry the selected kind and byte offset. -/
theorem memory_block_bound (cfg : Configuration) (ctx : Context) (a : AccessKind) {p : ℕ}
    (hp : p < 8) : Block 1024 (p + 8 * cfg.accessKinds.idxOf a) (memoryBlock cfg ctx a p) := by
  obtain ⟨hl,hs⟩ := memory_checks cfg a hp
  simp only [checkedForm, Bool.and_eq_true] at hl hs
  exact (memory_form_bound cfg ctx _ _ hl.1).append
    (memory_form_bound cfg ctx _ _ hs.1)

/-- The four-bit access kind and three-bit offset fit the selector field. -/
theorem pass_fits (cfg : Configuration) (ctx : Context) (cross : Bool) : Fits (pass cfg ctx cross) := by
  intro e he
  obtain ⟨a,ha,he⟩ := List.mem_flatMap.mp he
  obtain ⟨p,hp,he⟩ := List.mem_flatMap.mp he
  split at he
  · have lt := List.mem_range.mp hp
    obtain ⟨bound,sel⟩ := memory_block_bound cfg ctx a lt e he
    have := List.idxOf_lt_length_iff.mpr ha
    have size := cfg.accessKinds_length_le
    exact ⟨bound,by omega⟩
  · contradiction

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  (j : Fin T) (low : Word) (cfg : Configuration) (occupied : Bool)

/-- Read one of the three memory words at a valid source bit. -/
theorem memory_read {n i : ℕ} (hi : i < 64) (hn : n < 2 ∨
    (n = 2 ∧ cfg.zicclsm = true ∧ occupied = true)) :
    readSource B widths records pub j cfg occupied .memory (64 * n + i) =
      if n = 0 then ramRead widths (boolTable B) records pub ⟨i,hi⟩ j
      else if n = 1 then Protocol.Tables.rdPre widths (boolTable B) pub ⟨i,hi⟩ j
      else Protocol.Tables.incTable (boolTable B) ⟨i,hi⟩ j := by
  have lt : 64 * n + i < 2 ^ sourceBits cfg.zicclsm .memory := by
    simp only [sourceBits]
    rcases hn with hn | ⟨rfl,hz,_⟩
    · split <;> omega
    · rw [hz, ite_eq_left rfl]; omega
  have bit : (⟨(64 * n + i) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨i,hi⟩ :=
    Fin.ext (by simp only; omega)
  simp only [readSource, natExt, lt, ↓reduceDIte, source, bit, show (64 * n + i) / 64 = n by omega]
  split_ifs <;> first | rfl | grind

/-- A memory wire reads the corresponding bit of the configured lane source. -/
theorem memory_wire (ctx : Context) (col h c : ℕ) (w : Wire) (hi : w.bit < 64)
    (hr : available (cfg.zicclsm && occupied) w.source = true) :
    values (readSource B widths records pub j cfg occupied .memory) c
      (Configured.wire cfg ctx .memory col h .NOOP w) =
      if col = c then ofBool ((words B widths records pub j low cfg w.source).getLsbD w.bit)
      else 0 := by
  simp only [available, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at hr
  rcases hr with (hr | hr) | ⟨hr,hz,ho⟩
  · simp only [values, Configured.wire, Configured.sources, hr, Configured.routerWord,
      routerWord, reduceCtorEq, false_and, ↓reduceIte, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, add_zero, memory_read B widths records pub j cfg occupied hi
        (Or.inl (by decide : 0 < 2)), words, Sources.fromParts, laneBase,
      ofBool_getLsbD_wordOf' _ _ hi]
  · simp only [values, Configured.wire, Configured.sources, hr, Configured.routerWord,
      routerWord, reduceCtorEq, false_and, ↓reduceIte, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, add_zero, memory_read B widths records pub j cfg occupied hi
        (Or.inl (by decide : 1 < 2)), words, Sources.fromParts, laneBase, Protocol.laneBase,
      ofBool_getLsbD_wordOf' _ _ hi, one_ne_zero]
  · have inc := memory_read B widths records pub j cfg occupied hi (Or.inr ⟨rfl,hz,ho⟩)
    simp only [values, Configured.wire, Configured.sources, hr, Configured.routerWord,
      hz, reduceCtorEq, false_and, ↓reduceIte, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, add_zero, words, Sources.fromParts, laneParts,
      getLsbD_boolWord' _ _ hi]
    rw [inc]
    norm_num [Protocol.Tables.incTable, column_boolTable]

/-- A placed memory form contributes the corresponding bits of its evaluated word. -/
theorem memory_form (ctx : Context) (base h c : ℕ) {cross : Bool}
    (live : cross = true → cfg.zicclsm = true ∧ occupied = true)
    {f : Form} (check : checkedForm cross f = true) :
    values (readSource B widths records pub j cfg occupied .memory) c
      (Configured.form cfg ctx .memory base h .NOOP f) =
      bitAt base (f.eval (words B widths records pub j low cfg)) c := by
  simp only [checkedForm, Bool.and_eq_true] at check
  obtain ⟨wf, sources⟩ := check
  have reads : ∀ w ∈ formWires f, available (cfg.zicclsm && occupied) w.source = true := by
    intro w hw
    obtain ⟨t, ht, ht'⟩ := mem_formWires.mp hw
    obtain ⟨i, -, rfl⟩ := mem_termWires.mp ht'
    have hsrc := List.all_eq_true.mp sources t ht
    simp only [available, Bool.or_eq_true, Bool.and_eq_true] at hsrc ⊢
    exact hsrc.imp_right (fun ⟨inc,yes⟩ => ⟨inc, live yes⟩)
  have distribute : ∀ l : List Wire,
      values (readSource B widths records pub j cfg occupied .memory) c
        (l.flatMap fun w => Configured.wire cfg ctx .memory (base + w.out) h .NOOP w) =
      (l.map fun w => values (readSource B widths records pub j cfg occupied .memory) c
        (Configured.wire cfg ctx .memory (base + w.out) h .NOOP w)).sum := by
    intro l
    induction l with
    | nil => rfl
    | cons a l ih => rw [List.flatMap_cons, values_append, ih, List.map_cons, List.sum_cons]
  rw [Configured.form, distribute, List.map_congr_left fun w hw =>
    memory_wire B widths records pub j low cfg occupied ctx _ h c w
      (formWires_lt wf hw).2 (reads w hw), bitAt]
  split
  · rw [ofBool_getLsbD_form_eval _ f (c - base) (by omega)]
    refine congrArg List.sum (List.map_congr_left fun w _ => ?_)
    exact if_congr (by omega) rfl rfl
  · refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
    have := (formWires_lt wf hw).1
    simp only [show base + w.out ≠ c by omega, ↓reduceIte]

end BinaryJoltQed.Constraints.Run.Routing
