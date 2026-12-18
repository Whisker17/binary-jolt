import BinaryJoltQed.Bytecode.Eval
import BinaryJoltQed.Protocol.Routes.Correct.Parity

/-!
# Route correctness: index bounds of the toggles

Every term of the forms that the lane builder places fits in one 64-bit word: its output bits
`dst, …, dst + len - 1` and its source bits lie below 64 (`termWF`). The decode tables satisfy this
for every RV64I variant, shift kind, access kind and key kind (finite checks by `decide`). Hence
every wire reads a source bit below 64 and writes an output bit below 64 (`formWires_lt`), and
every toggle of router `r` lies in the index ranges of `Tables.RouteTensor`
(`laneToggles_inRange`), where `Entry.code` is injective (`laneToggles_code_injective`).
-/

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Tables (LaneRouter)

/-! ## Well-formed terms -/

/-- A term fits in one word: it writes output bits below 64 and reads source bits below 64. -/
def termWF (t : Term) : Bool :=
  t.dst + t.len ≤ 64 && (if t.fill then t.src < 64 else t.src + t.len ≤ 64)

/-- Every term of the form fits in one word. -/
def formWF (f : Form) : Bool := f.all termWF

/-- The forms of a line that the lane builder places: its rail forms, its expected destination
and next-PC forms, its control form and `branchForm` (`Line.forms`). -/
abbrev routedForms (l : Line) : List Form := l.forms

/-- A wire of a term is the term's `i`-th output bit for some `i` below the term's length; it
reads source bit `src` of a fill term and `src + i` otherwise. -/
theorem mem_termWires {t : Term} {w : Wire} :
    w ∈ termWires t ↔ ∃ i < t.len, w = ⟨t.dst + i, t.source, t.src + if t.fill then 0 else i⟩ := by
  simp only [termWires, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨i, hi, rfl⟩; exact ⟨i, hi, rfl⟩
  · rintro ⟨i, hi, rfl⟩; exact ⟨i, hi, rfl⟩

/-- A wire of a form is a wire of one of its terms. -/
theorem mem_formWires {f : Form} {w : Wire} : w ∈ formWires f ↔ ∃ t ∈ f, w ∈ termWires t := by
  simp [formWires]

/-- The wires of a well-formed form read source bits below 64 and write output bits below 64. -/
theorem formWires_lt {f : Form} (hf : formWF f = true) {w : Wire} (hw : w ∈ formWires f) :
    w.out < 64 ∧ w.bit < 64 := by
  obtain ⟨t, ht, hw⟩ := mem_formWires.mp hw
  obtain ⟨i, hi, rfl⟩ := mem_termWires.mp hw
  have h := List.all_eq_true.mp hf t ht
  simp only [termWF, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨h₁, h₂⟩ := h
  refine ⟨by simp only; omega, ?_⟩
  cases hfill : t.fill <;> simp [hfill] at h₂ ⊢ <;> omega

/-- A positional table entry `l.getD pos []` is well-formed when every form of `l` is. -/
theorem formWF_getD {l : List Form} (h : l.all formWF = true) (pos : Nat) :
    formWF (l.getD pos []) = true := by
  rw [List.getD_eq_getElem?_getD]
  cases hp : l[pos]? with
  | none => rfl
  | some f => exact List.all_eq_true.mp h f (List.mem_of_getElem? hp)

/-! ## The decode tables are well-formed -/

/-- Every form of the line of an RV64I variant is well-formed. -/
theorem routedForms_wf :
    ∀ v ∈ Configuration.rv64i.variants, (routedForms (v.lineFor .rv64i)).all formWF = true := by
  decide

/-- Every shift form is well-formed. -/
theorem shiftFormTable_wf : ∀ k : ShiftKind, (shiftFormTable k).all formWF = true := by
  intro k; cases k <;> decide

/-- Every RV64I load form is well-formed. -/
theorem loadFormTable_wf :
    ∀ k ∈ Configuration.rv64i.accessKinds, (loadFormForTable .rv64i k).all formWF = true := by
  decide

/-- Every store form of an RV64I access kind is well-formed. -/
theorem storeFormTable_wf :
    ∀ k ∈ Configuration.rv64i.accessKinds, (storeFormTable k).all formWF = true := by
  decide

/-- The comparison keys of every key kind are well-formed. -/
theorem keys_wf : ∀ k : KeyKind, formWF k.keys.1 = true ∧ formWF k.keys.2 = true := by
  intro k; cases k <;> decide

theorem branchForm_wf : formWF branchForm = true := by decide

/-- The forms of the line of an RV64I variant are well-formed. -/
theorem line_wf {v : Variant} (hv : v ∈ Configuration.rv64i.variants) :
    (∀ f ∈ routedForms (v.lineFor .rv64i), formWF f = true) :=
  fun f hf => List.all_eq_true.mp (routedForms_wf v hv) f hf

/-! ## Source indices -/

/-- The indicator sources are committed sources of columns below 256. -/
theorem mem_indicatorSources_lt {s k i x : Nat} (hx : x ∈ indicatorSources s k i) : x < 768 := by
  simp only [indicatorSources, List.mem_map, List.mem_filter, committedSource] at hx
  obtain ⟨j, ⟨_, hj⟩, rfl⟩ := hx
  simp only [decide_eq_true_eq] at hj
  omega

/-- Every source that a wire of a source bit below 64 toggles lies in the router's source range. -/
theorem sources_lt (ctx : Context) (r : LaneRouter) (v : Variant) (src : Source) {bit : Nat}
    (hb : bit < 64) : ∀ x ∈ sources ctx r v src bit, x < 2 ^ r.sourceBits := by
  intro x hx
  cases r with
  | variant =>
    simp only [sources, LaneRouter.sourceBits] at hx ⊢
    cases src <;> simp only [variantSources, variantWord] at hx <;> (repeat' split at hx) <;>
      first
      | exact lt_of_lt_of_le (mem_indicatorSources_lt hx) (by norm_num)
      | (simp only [List.mem_cons, List.not_mem_nil, or_false, variantOne,
          committedSource, Layout.keysDifferColumn, Layout.shouldBranchColumn,
          Layout.jalrLowBitColumn] at hx; omega)
      | simp at hx
  | _ =>
    simp only [sources] at hx
    split at hx
    · rename_i n hn
      split at hx
      · simp at hx
      · simp only [List.mem_singleton] at hx
        subst hx
        cases src <;> simp [routerWord] at hn <;> subst hn <;> simp [LaneRouter.sourceBits] <;> omega
    · simp at hx

/-! ## Toggle ranges -/

/-- A list of toggles of router `r` whose columns lie below 448, whose sources lie in the
router's source range and whose selectors equal `h`. -/
def Good (r : LaneRouter) (h : Nat) (es : List Entry) : Prop :=
  ∀ e ∈ es, e.column < 448 ∧ e.source < 2 ^ r.sourceBits ∧ e.selector = h

theorem good_nil (r : LaneRouter) (h : Nat) : Good r h [] := by simp [Good]

theorem good_append {r : LaneRouter} {h : Nat} {a b : List Entry} (ha : Good r h a)
    (hb : Good r h b) : Good r h (a ++ b) := by
  intro e he
  rcases List.mem_append.mp he with h' | h'
  · exact ha e h'
  · exact hb e h'

theorem good_cons {r : LaneRouter} {h : Nat} {e : Entry} {es : List Entry}
    (he : e.column < 448 ∧ e.source < 2 ^ r.sourceBits ∧ e.selector = h) (hes : Good r h es) :
    Good r h (e :: es) := by
  intro x hx
  rcases List.mem_cons.mp hx with rfl | hx
  · exact he
  · exact hes x hx

theorem good_flatMap {α : Type} {r : LaneRouter} {h : Nat} {l : List α} {f : α → List Entry}
    (hf : ∀ x ∈ l, Good r h (f x)) : Good r h (l.flatMap f) := by
  intro e he
  obtain ⟨x, hx, he⟩ := List.mem_flatMap.mp he
  exact hf x hx e he

theorem good_wire (ctx : Context) (r : LaneRouter) (col h : Nat) (v : Variant) {w : Wire}
    (hc : col < 448) (hw : w.bit < 64) : Good r h (wire ctx r col h v w) := by
  intro e he
  simp only [wire, List.mem_map] at he
  obtain ⟨x, hx, rfl⟩ := he
  exact ⟨hc, sources_lt ctx r v w.source hw x hx, rfl⟩

theorem good_form (ctx : Context) (r : LaneRouter) (base h : Nat) (v : Variant) {f : Form}
    (hf : formWF f = true) (hb : base ≤ 384) : Good r h (form ctx r base h v f) :=
  good_flatMap fun _ hw =>
    good_wire ctx r _ h v (by have := (formWires_lt hf hw).1; omega) (formWires_lt hf hw).2

/-- The Variant toggles of an RV64I variant lie in the column range and the Variant source
range, and carry the variant's selector. -/
theorem good_variantToggles (ctx : Context) {v : Variant} (hv : v ∈ Configuration.rv64i.variants)
    (h : Nat) : Good .variant h (variantToggles ctx v h) := by
  have hwf := line_wf hv
  have mem : ∀ f, f ∈ routedForms (v.lineFor .rv64i) → formWF f = true := hwf
  simp only [routedForms, Line.forms] at mem
  unfold variantToggles
  simp only
  refine good_append (good_append (good_append (good_append ?_ ?_) ?_) ?_) ?_
  · refine good_cons ⟨by simp [Lane.controlResidualColumn], by simp [variantOne, LaneRouter.sourceBits], rfl⟩ ?_
    · revert mem
      cases (v.lineFor .rv64i).rails with
      | none => intro _; exact good_nil _ _
      | adder a b c =>
        intro mem
        simp only [List.cons_append, List.mem_cons, List.nil_append] at mem
        have ha := mem a (by simp)
        have hb := mem b (by simp)
        have hc := mem c (by simp)
        simp only [laneRails]
        refine good_append (good_append (good_append ?_ ?_) ?_) ?_
        · refine good_flatMap fun w hw => ?_
          simp only [List.mem_filter, List.flatMap_cons, List.flatMap_nil, List.append_nil,
            List.mem_append] at hw
          have hlt : w.out < 64 ∧ w.bit < 64 := by
            rcases hw.1 with hw | hw
            · exact formWires_lt hb hw
            · exact formWires_lt hc hw
          exact good_wire _ _ _ _ _ (by simp only [laneA]; omega) hlt.2
        · exact good_form _ _ _ _ _ ha (by decide)
        · exact good_form _ _ _ _ _ hc (by decide)
        · simp only [carryStep]
          refine good_flatMap fun w hw => ?_
          simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append] at hw
          have hlt : w.out < 64 ∧ w.bit < 64 := by
            rcases hw with hw | hw | hw
            · exact formWires_lt ha hw
            · exact formWires_lt hb hw
            · exact formWires_lt hc hw
          refine good_append (good_append ?_ ?_) ?_ <;> split <;>
            first
            | exact good_wire _ _ _ _ _ (by simp only [laneC]; omega) hlt.2
            | exact good_nil _ _
      | and a b c =>
        intro mem
        simp only [List.cons_append, List.mem_cons, List.nil_append] at mem
        simp only [laneRails]
        exact good_append (good_append (good_form _ _ _ _ _ (mem a (by simp)) (by decide))
          (good_form _ _ _ _ _ (mem b (by simp)) (by decide)))
          (good_form _ _ _ _ _ (mem c (by simp)) (by decide))
      | compare k lt =>
        intro mem
        simp only [List.cons_append, List.mem_cons, List.nil_append] at mem
        simp only [laneRails]
        refine good_append (good_append (good_append ?_ ?_) ?_) ?_
        · exact good_form _ _ _ _ _ (mem _ (by simp)) (by decide)
        · exact good_form _ _ _ _ _ (mem _ (by simp)) (by decide)
        · exact good_flatMap fun row hrow => good_wire _ _ _ _ _
            (by have := List.mem_range.mp hrow; simp only [laneA]; omega) (by simp)
        · simp only [lessThan]
          refine good_flatMap fun w hw => good_wire _ _ _ _ _ (by decide) ?_
          exact (formWires_lt (mem lt (by simp)) (List.mem_filter.mp hw).1).2
  · exact good_form _ _ _ _ _ (mem _ (by simp)) (by decide)
  · refine good_flatMap fun bit hbit => ?_
    have hb : bit < 64 := List.mem_range.mp hbit
    refine good_append (good_append (good_wire _ _ _ _ _ (by simp only [rdResidual]; omega) hb)
      (good_wire _ _ _ _ _ (by simp only [nextPCResidual]; omega) hb)) ?_
    split
    · exact good_wire _ _ _ _ _ (by simp only [ramResidual]; omega) hb
    · exact good_nil _ _
  · exact good_form _ _ _ _ _ (mem _ (by simp)) (by decide)
  · exact good_form _ _ _ _ _ (mem _ (by simp)) (by decide)

/-- The Compare router's toggles for key kind `k` at position `pos` lie in the column range and
the Compare source range, and carry the selector `pos + 64 · kind`. -/
theorem good_compareBlock (ctx : Context) (k : KeyKind) {pos : Nat} (hp : pos < 64) :
    Good .compare (pos + 64 * KeyKind.all.idxOf k) (compareBlock ctx k pos) := by
  unfold compareBlock
  have hkw := keys_wf k
  refine good_append (good_append ?_ ?_) ?_
  · exact good_flatMap fun w hw =>
      good_wire _ _ _ _ _ (by decide) (formWires_lt hkw.2 (List.mem_filter.mp hw).1).2
  · refine good_flatMap fun w hw => ?_
    have hlt : w.out < pos := by simpa using (List.mem_filter.mp hw).2
    have hb : w.bit < 64 := by
      rcases List.mem_append.mp (List.mem_filter.mp hw).1 with h | h
      · exact (formWires_lt hkw.1 h).2
      · exact (formWires_lt hkw.2 h).2
    exact good_wire _ _ _ _ _ (by simp only [laneB]; omega) hb
  · intro e he
    simp only [List.mem_singleton] at he
    subst he
    refine ⟨?_, by simp [LaneRouter.sourceBits], rfl⟩
    simp only [laneB]; omega

/-- Every toggle of router `r` lies in the index ranges of `Tables.RouteTensor`: its column is
below 448, its source below $2^{\mathrm{sourceBits}}$ and its selector below
$2^{\mathrm{selectBits}}$. -/
theorem laneToggles_inRange (ctx : Context) (r : LaneRouter) :
    ∀ e ∈ laneToggles ctx r,
      e.column < 448 ∧ e.source < 2 ^ r.sourceBits ∧ e.selector < 2 ^ r.selectBits := by
  intro e he
  cases r with
  | variant =>
    simp only [laneToggles] at he
    obtain ⟨⟨v, h⟩, hvh, he⟩ := List.mem_flatMap.mp he
    obtain ⟨hlt, hv⟩ := List.mem_zipIdx' hvh
    have hmem : v ∈ Configuration.rv64i.variants := hv ▸ List.getElem_mem hlt
    obtain ⟨hc, hs, rfl⟩ := good_variantToggles ctx hmem h e he
    refine ⟨hc, hs, ?_⟩
    have : Configuration.rv64i.variants.length < 2 ^ LaneRouter.selectBits .variant := by decide
    omega
  | shift =>
    simp only [laneToggles, shiftToggles] at he
    obtain ⟨k, _, he⟩ := List.mem_flatMap.mp he
    obtain ⟨pos, hpos, he⟩ := List.mem_flatMap.mp he
    have hp := List.mem_range.mp hpos
    obtain ⟨hc, hs, hsel⟩ :=
      good_form ctx .shift _ _ _ (formWF_getD (shiftFormTable_wf k) pos) (by decide) e he
    refine ⟨hc, hs, ?_⟩
    rw [hsel]
    have hk : ShiftKind.all.idxOf k ≤ 6 := List.idxOf_le_length
    simp only [LaneRouter.selectBits]
    omega
  | memory =>
    simp only [laneToggles, memoryToggles] at he
    obtain ⟨k, hk, he⟩ := List.mem_flatMap.mp he
    obtain ⟨pos, hpos, he⟩ := List.mem_flatMap.mp he
    have hp := List.mem_range.mp hpos
    obtain ⟨hc, hs, hsel⟩ := good_append
      (good_form ctx .memory rdResidual (pos + 8 * Configuration.rv64i.accessKinds.idxOf k) .NOOP
        (formWF_getD (loadFormTable_wf k hk) pos) (by decide))
      (good_form ctx .memory ramResidual _ .NOOP (formWF_getD (storeFormTable_wf k hk) pos)
        (by decide)) e he
    refine ⟨hc, hs, ?_⟩
    rw [hsel]
    have hk : Configuration.rv64i.accessKinds.idxOf k ≤ 11 :=
      (List.idxOf_le_length).trans (by decide)
    simp only [LaneRouter.selectBits]
    omega
  | compare =>
    simp only [laneToggles, compareToggles] at he
    obtain ⟨k, _, he⟩ := List.mem_flatMap.mp he
    obtain ⟨pos, hpos, he⟩ := List.mem_flatMap.mp he
    have hp := List.mem_range.mp hpos
    obtain ⟨hc, hs, hsel⟩ := good_compareBlock ctx k hp e he
    refine ⟨hc, hs, ?_⟩
    rw [hsel]
    have hk : KeyKind.all.idxOf k ≤ 5 := List.idxOf_le_length
    simp only [LaneRouter.selectBits]
    omega
  | branch =>
    simp only [laneToggles] at he
    obtain ⟨hc, hs, hsel⟩ := good_form ctx .branch nextPCResidual 0 .NOOP branchForm_wf (by decide) e he
    exact ⟨hc, hs, by simp [hsel, LaneRouter.selectBits]⟩

/-- Every toggle of router `r` satisfies `Entry.inRange`, so `laneRoute` can read it. -/
theorem laneToggles_entry_inRange (ctx : Context) (r : LaneRouter) :
    ∀ e ∈ laneToggles ctx r, e.inRange r = true := by
  intro e he
  obtain ⟨hc, hs, hh⟩ := laneToggles_inRange ctx r e he
  simp [Entry.inRange, hc, hs, hh]

/-- `Entry.code` is injective on the toggles of every router. -/
theorem laneToggles_code_injective (ctx : Context) (r : LaneRouter) :
    ∀ a ∈ laneToggles ctx r, ∀ b ∈ laneToggles ctx r, a.code = b.code → a = b := by
  have hs : 2 ^ r.sourceBits ≤ 1024 ∧ 2 ^ r.selectBits ≤ 512 := by
    cases r <;> simp [LaneRouter.sourceBits, LaneRouter.selectBits]
  intro a ha b hb hab
  obtain ⟨-, h₁, h₁'⟩ := laneToggles_inRange ctx r a ha
  obtain ⟨-, h₂, h₂'⟩ := laneToggles_inRange ctx r b hb
  exact code_injective ⟨by omega, by omega⟩ ⟨by omega, by omega⟩ hab

end BinaryJoltQed.Protocol.Routes
