import BinaryJoltQed.Piop.Integer.Records.Proofs.Security
import BinaryJoltQed.Protocol.Constraints.Indices
import BinaryJoltQed.Spec.Proofs.AdmissionFacts
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# Admission and native reads for the integer records

The admitted records supply the native reads of the sparse checks. Coverage and the class
equations force the result at each active cycle.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Protocol

/-- The first failed header check aborts the computation before it can return a placement. -/
private theorem header_checks (p : RecordPlacement) (a : Spec.Admitted p.registration p.logT)
    (ok : Spec.admitHeader p.registration a.base.statement p.header a.placement a.bitzPlan = .ok a) :
    p.registration.configuration.InScope ∧
    Spec.recordsAdmitted p.registration p.logT p.header.records = true ∧ p.logT ≤ 31 := by
  obtain ⟨checked, _, _, counts, _⟩ := Spec.admissionFacts ok
  refine ⟨a.validRegistration.1, counts, ?_⟩
  by_contra! h
  have failed : Spec.admitBase a.base.statement p.logT p.header.logKRam.toNat p.header.finalPc =
      .error .traceExponentTooLarge := by
    simp [Spec.admitBase, h, show p.logT ≠ 0 by omega,
      Bind.bind, Except.bind, pure, Except.pure, throw]
    rfl
  rw [failed] at checked
  contradiction

/-- Replacing the RAM data and regrouping address chunks leave the encoded rows unchanged. -/
private theorem selected_rows {cfg : Bytecode.Configuration} (base : Spec.BaseAdmitted cfg)
    {a b : ℕ} (pub : Tables.PublicRows a b)
    (ram : a = base.logKRam) (code : b = base.logKBytecode) (rows : HEq pub base.pub) :
    Configured.RowsEncoded cfg base.lowestAddress.toBitVec pub := by
  subst a b
  obtain rfl := eq_of_heq rows
  have h := base.statement.program.encoded
  exact ⟨h.invalid, h.kinds, h.registers, h.target, h.window⟩

/-- Restricting the admitted rectangles to the suffix preserves bounds and separates the prefix.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
theorem selected_checks : SelectedPlacementAdmitted := by
  intro p a plan selected
  obtain ⟨ok, header, widths, ram, code, rows, sheets, suffix, caps, plans⟩ := selected
  obtain ⟨scope, counts, upper⟩ := header_checks p a ok
  obtain ⟨_, ⟨_, used, _⟩, height, _, inside, disjoint⟩ := a.placementValid
  rw [suffix.2.2.1, List.pairwise_append] at disjoint
  rw [suffix.2.2.1] at inside
  have lower := a.base.layout.1.trace.1
  rw [a.traceExponent] at lower
  refine ⟨⟨scope, counts, lower, upper, sheets.symm ▸ height, widths.symm ▸ used, suffix.1,
      ?_, disjoint.2.1, caps⟩, selected_rows a.base _ ram code rows, ?_, ?_⟩
  · intro rect mem
    rw [widths, sheets]
    exact inside _ (List.mem_append_right _ mem)
  · intro witness template table preserves rect mem sheet cycle column row left right top bottom
    apply preserves.2
    · obtain ⟨_, outside⟩ := inside rect (List.mem_append_left _ mem)
      rw [widths]
      by_cases hz : sheet.val = 0
      · simp [row, hz] at top
        have := cycle.isLt
        exact Or.inr (by unfold Spec.Admitted.widths; omega)
      · exact Or.inl hz
    · intro other hm
      have apart := disjoint.2.2 rect mem other hm
      unfold Spec.Rect.Disjoint at apart
      change _ ∨ _ ∨ row < _ ∨ _ ≤ row
      omega
  · have valid := a.bitzPlanValid
    cases plan <;> cases hp : a.bitzPlan <;> rw [hp] at plans valid
    · have empty (op : MOpcode) : p.capacity op = 0 := by
        rw [caps, header]
        by_contra nonzero
        have mem : op.index ∈ Spec.presentClasses a.header.integerCapacity :=
          List.mem_filter.mpr ⟨List.mem_finRange _, decide_eq_true nonzero⟩
        simp [Spec.bitzPlanAdmitted] at valid
        rw [valid] at mem
        exact List.not_mem_nil mem
      exact ⟨fun op => Nat.eq_zero_of_le_zero ((suffix.1.1 op).trans_eq (empty op)), empty⟩
    · contradiction
    · contradiction
    · exact ⟨plans.1, plans.2.1⟩

/-- A fetched ADVICE variant can only occur on a non-store public row. -/
theorem advice_read : RdOutOfAdvice := by
  intro p w lowest native bits encoded selected cycle advice
  obtain ⟨k, fetch⟩ := selected cycle
  have clear : p.publicRows.store k = false := by
    cases valid : p.publicRows.valid k with
    | false => exact (encoded.invalid k valid).2.2.2.2.2.1
    | true =>
      obtain ⟨q, v, variant, one, _, _, _, _, store, _⟩ := encoded.kinds k valid
      have chosen : Protocol.selected (fun x => Tables.variant p.widths bits p.publicRows x cycle) =
          some q := by
        unfold Protocol.selected
        apply LayoutProof.find_unique (List.mem_finRange q)
        · simp [Tables.variant, fetch, one, Tables.ofBool]
        · intro x _ hit
          by_contra ne
          simp [Tables.variant, fetch, one, ne, Tables.ofBool] at hit
      change (Protocol.selected (fun x => Tables.variant p.widths bits p.publicRows x cycle)).bind
        (fun x => p.registration.configuration.variants[x.val]?) = some .ADVICE at advice
      rw [chosen, Option.bind_some] at advice
      have eq := Option.some.inj (variant.symm.trans advice)
      rw [store, eq]
      unfold Configured.isStore Bytecode.Variant.lineFor
      cases p.registration.configuration.zicclsm <;> cases p.registration.configuration.ap <;> rfl
  have zero : Tables.store p.widths bits p.publicRows cycle = 0 := by
    rw [Tables.store, fetch, clear]; rfl
  refine ⟨zero, ?_⟩
  simp only [RecordPlacement.rdOut, laneBase, show Tables.store p.widths
    (boolTable native) p.publicRows cycle = 0 from zero, add_zero, one_mul]
  rfl

/-- A selected position makes the raw nonzero indicators one-hot in each digit. -/
private theorem position_hot {T : ℕ} (table : Fin T → Fin 256 → Bool)
    (selected : PositionSelected (boolTable table)) (j : Fin T) (d : Fin 2) :
    Tables.OneHot (table j) (Layout.posChunkStart d) 3 := by
  obtain ⟨pos, pick⟩ := selected j
  have hit (v : ℕ) (lo : 1 ≤ v) (hi : v < 2 ^ 3)
      (bit : Layout.readColumn (table j) (Layout.posChunkStart d + v - 1) = true) :
      (⟨v, hi⟩ : Fin (2 ^ 3)) = Tables.slice pos.val (3 * d.val) 3 := by
    have set : Tables.posTable (boolTable table) d ⟨v, hi⟩ j = 1 := by
      rw [Tables.posTable, Tables.restoredEntry, ite_eq_right (by exact Nat.ne_of_gt lo)]
      rw [show boolTable table = fun j y => (Tables.ofBool (table j y) : ZMod 2) from rfl,
        Tables.column_ofBool, bit]; rfl
    have eq : (if (⟨v, hi⟩ : Fin (2 ^ 3)) = Tables.slice pos.val (3 * d.val) 3
        then (1 : ZMod 2) else 0) = 1 := by
      fin_cases d
      · exact (pick ⟨v, hi⟩).1.symm.trans set
      · exact (pick ⟨v, hi⟩).2.symm.trans set
    split at eq
    · assumption
    · exact False.elim (zero_ne_one eq)
  intro v w lv hv lw hw bv bw
  exact congrArg Fin.val ((hit v lv hv bv).trans (hit w lw hw bw).symm)

/-- The stored position columns test the corresponding digits of the decoded word. -/
private theorem position_column {T : ℕ} (table : Fin T → Fin 256 → Bool)
    (widths : Layout.ChunkWidths) (selected : PositionSelected (boolTable table))
    (j : Fin T) (d : Fin 2) (c : Fin 7) :
    Layout.readColumn (table j) (Layout.posColumn d c) =
      decide ((Fin.ofNat 64 (laneParts table widths j).pos.toNat).val / 8 ^ d.val % 8 =
        c.val + 1) := by
  let v : Fin (2 ^ 3) := ⟨c.val + 1, by omega⟩
  have h := positionSelected_laneParts table widths (R := ZMod 2) j
    (position_hot table selected j 0) (position_hot table selected j 1) v
  have read : Tables.posTable (boolTable table) d v j =
      if v = Tables.slice (laneParts table widths j).pos.toNat (3 * d.val) 3 then 1 else 0 := by
    fin_cases d
    · exact h.1
    · exact h.2
  rw [Tables.posTable, Tables.restoredEntry, ite_eq_right (by simp [v]),
    show Layout.posChunkStart d + v.val - 1 = Layout.posColumn d c by
      simp [Layout.posChunkStart, Layout.posColumn, v],
    show boolTable table = fun j y => (Tables.ofBool (table j y) : ZMod 2) from rfl,
    Tables.column_ofBool] at read
  have pow : 2 ^ (3 * d.val) = 8 ^ d.val := by rw [pow_mul]; rfl
  have small := laneParts_pos_lt table widths j
  simp only [Tables.slice, Fin.ext_iff, pow, v, Tables.ofBool] at read
  rw [Fin.val_ofNat, Nat.mod_eq_of_lt small]
  apply Bool.eq_iff_iff.mpr
  rw [decide_eq_true_eq, eq_comm (a := _ % 8)]
  change _ ↔ c.val + 1 = (laneParts table widths j).pos.toNat / 8 ^ d.val % 2 ^ 3
  split_ifs at read <;> first | exact iff_of_true ‹_› ‹_› | exact iff_of_false ‹_› ‹_› |
    exact False.elim (one_ne_zero read) | exact False.elim (zero_ne_one read)

/-- Each admitted block uses its header count and enough slots for the live prefix.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
private theorem block_size (f : SparseFront) (h : f.Admitted) {i : ℕ} {b : Block}
    (get : f.shape.blocks[i]? = some b) :
    b.records = f.placement.counts b.opcode ∧ b.records ≤ 2 ^ b.logCapacity := by
  have counts := (selected_checks _ _ _ h.1).2.2.2
  unfold SparseFront.shape at get
  cases hp : f.plan with
  | none => simp [hp, shapeOfPlan] at get
  | some plan =>
    rw [hp] at get counts
    obtain ⟨_, count, capacity, _⟩ := LeafProof.block_info (h.2 plan hp).1
      (b := b) (List.mem_of_getElem? get)
    refine ⟨count.trans (congrFun counts.1 _), ?_⟩
    rw [count, capacity]
    exact ((h.2 plan hp).1.live_le _).trans (Nat.le_pow_clog (by decide) _)

/-- Sparse reads use the native position and the public dummy after the live prefix. -/
theorem sparse_reads : ConfiguredSparseSources := by
  intro f h data p w aux oracle src digits
  refine ⟨⟨?_, fun _ => rfl⟩, ?_⟩
  · intro b _ i _ record
    exact ⟨rfl, position_column _ p.widths digits.1 (p.pointer w b.opcode i)⟩
  · intro i b get
    obtain ⟨count, capacity⟩ := block_size f h get
    refine ⟨count, capacity, ?_⟩
    intro j _ record
    have read : record = if j < b.records then src.live b.opcode j else dummyRecord b.opcode := by
      unfold record
      rw [SparseSources.records, get]
    constructor
    · rw [read, count]; rfl
    · intro decoder bit
      rw [read]
      split
      · rfl
      · have shape : b.opcode.shape = .rem := eq_of_beq decoder
        simp [dummyRecord, shape, boolField]

open private live_iff from BinaryJoltQed.Piop.Integer.Records.Proofs.Security

/-- The two front checks together are exactly the record checks at live indices.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry` -/
theorem front_checks (f : SparseFront) (h : f.Admitted) (w : f.placement.Witness)
    (aux : ℕ → Bool) :
    (f.EquationsHold w ∧ f.shape.RecordChecksHold (f.placement.sparseSources f.shape w aux)) ↔
      ∀ op i, i < f.placement.counts op → MRecordChecks op (f.placement.liveRecord w op i) := by
  have counts := (selected_checks _ _ _ h.1).2.2.2
  unfold SparseFront.EquationsHold SparseFront.shape
  cases hp : f.plan with
  | none =>
    rw [hp] at counts
    have counts : ∀ op, f.placement.counts op = 0 := counts.1
    simp [shapeOfPlan, SparseShape.RecordChecksHold, counts]
  | some plan =>
    rw [hp] at counts
    have counts : plan.layout.counts = f.placement.counts := counts.1
    have ha := h.2 plan hp
    have sparse := live_iff ha (f.placement.sparseSources plan.shape w aux)
    rw [counts] at sparse
    have equations (bound : plan.layout.ResidualBounded) :=
      mLayout_equations_iff_classEquations _ ha.1 bound (f.placement.liveRecord w)
    simp only [Option.some.injEq, forall_eq']
    constructor
    · rintro ⟨⟨bound, eqs⟩, checks⟩ op i hi
      exact ⟨(equations bound).mp eqs op i (by rwa [counts]), sparse.mpr checks op i hi⟩
    · intro checks
      have bound := mLayout_residualBounded _ ha.1
      exact ⟨⟨bound, (equations bound).mpr fun op i hi =>
        (checks op i (by rwa [← counts])).1⟩, sparse.mp fun op i hi => (checks op i hi).2⟩

/-- An odd count supplies a live pointer even when the pointers need not be unique. -/
private theorem covering_record (p : RecordPlacement) (w : p.Witness) (bridge : p.BridgeHolds w)
    (j : Fin (2 ^ p.logT)) (active : (p.row w j).variant = some .ADVICE) :
    ∃ op i, i < p.counts op ∧ p.pointer w op i = j := by
  have odd := (bridge.2.2 j).mp active
  by_contra! missing
  have empty (op : MOpcode) :
      ((List.range (p.counts op)).filter fun i => p.pointer w op i == j).length = 0 := by
    simp [List.filter_eq_nil_iff]
    exact missing op
  simp [empty] at odd

/-- A class code in the immediate decodes to the original operation. -/
private theorem code_mode (word : Rv64i.Word) (op : MOpcode) (code : word.toNat = op.index.val) :
    Constraints.Run.modeOfCode word = some (.mul op) := by
  unfold Constraints.Run.modeOfCode
  rw [code]
  rcases op with s | s <;> cases s <;> rfl

/-- The live class equations force the write at every covered cycle. -/
theorem integer_of_checks : ConfiguredIntegerRecords := by
  intro f h data p w selected bridge equations sparse straddle j
  have mode : (p.row w j).mode = if (p.row w j).variant = some .ADVICE then
      Constraints.Run.modeOfCode (p.row w j).imm else none := rfl
  unfold Rv64i.Configured.IntegerRecord
  rw [mode]
  by_cases active : (p.row w j).variant = some .ADVICE
  · rw [ite_eq_left active]
    obtain ⟨op, i, hi, points⟩ := covering_record p w bridge j active
    have code := (bridge.2.1 op i hi).2
    rw [points] at code
    rw [code_mode _ op code]
    have checks := (front_checks f h w (payloadOf p f.shape.auxiliary data)).mp
      ⟨equations, sparse⟩ op i hi
    have result := mRecordChecks_sound op (p.liveRecord w op i) checks
    have write := (advice_read p w _ (selected_checks _ _ _ h.1).2.1 selected j active).2
    simp only [RecordPlacement.liveRecord, points, write] at result
    cases op <;> exact result
  · rw [ite_eq_right active]
    trivial

end BinaryJoltQed.Piop.Integer.Records
