import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Crossing
import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Memory
import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Shared

/-!
# Configured lane outputs outside the Memory router

Without expansion rows, the extra memory word leaves the shift, branch and rail outputs
unchanged.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

/-- The configured control word still fits its eleven witness columns. -/
theorem control_high {cfg : Configuration} (hap : cfg.ap = false) {v : Variant}
    (hv : v ∈ cfg.variants) (s : Sources)
    {i : Nat} (hi : 11 ≤ i) : ((v.lineFor cfg).control.eval s).getLsbD i = false := by
  by_cases h64 : i < 64
  · have h := ofBool_getLsbD_form_eval s (v.lineFor cfg).control i h64
    rw [List.sum_eq_zero] at h
    · cases hb : ((v.lineFor cfg).control.eval s).getLsbD i
      · rfl
      · rw [hb, ofBool_true] at h
        exact absurd h (by decide)
    · intro x hx
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
      have hw' := List.all_eq_true.mp (line_checks hap hv).2.2 w hw
      have hne : w.out ≠ i := by simp only [decide_eq_true_eq] at hw'; omega
      simp only [hne, ↓reduceIte]
  · exact BitVec.getLsbD_of_ge _ _ (by omega)

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool) (lowestAddress : BitVec 64)

/-- The ordinary Variant block binds the base words and contributes the configured forms. -/
theorem body_sum {v : Variant}
    (hstore : Tables.store widths (boolTable B) pub j = ofBool (Routes.isStore v))
    (hap : cfg.ap = false) (hv : v ∈ cfg.variants) (q c : Nat) :
    srcSum widths (boolTable B) pub .variant j
      (body cfg ⟨widths, lowestAddress.toNat⟩ v q) c =
      (if Lane.controlResidualColumn = c then 1 else 0) +
        srcSum widths (boolTable B) pub .variant j
          (laneRails ⟨widths, lowestAddress.toNat⟩ q v (v.lineFor cfg).rails) c +
        bitAt Lane.controlResidualColumn
          ((v.lineFor cfg).control.eval (laneSources B widths pub j lowestAddress)) c +
        (bitAt 256 (laneBase B widths pub j).rdWriteValue c +
          bitAt 384 (laneBase B widths pub j).nextPc c +
          (if bindsStoreValue v then bitAt 320 (laneParts B widths j).inc c else 0)) +
        bitAt 256
          ((v.lineFor cfg).rdExpected.eval (laneSources B widths pub j lowestAddress)) c +
        bitAt 384
          ((v.lineFor cfg).nextPcExpected.eval
            (laneSources B widths pub j lowestAddress)) c := by
  have hwf : ∀ f ∈ routedForms (v.lineFor cfg), formWF f = true :=
    fun f hf => List.all_eq_true.mp (line_checks hap hv).1 f hf
  have hrt : ∀ f ∈ routedForms (v.lineFor cfg), FormRoutable .variant f = true :=
    fun f hf => List.all_eq_true.mp (line_checks hap hv).2.1 f hf
  have mem : ∀ {f}, f ∈ [(v.lineFor cfg).rdExpected, (v.lineFor cfg).nextPcExpected,
      (v.lineFor cfg).control, branchForm] → f ∈ routedForms (v.lineFor cfg) :=
    fun hf => List.mem_append_right _ hf
  unfold body
  simp only [srcSum_cons, srcSum_append]
  rw [srcAt_variant_one, srcSum_bound B widths pub j lowestAddress hstore q c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf _ (mem (by simp)))
      (hrt _ (mem (by simp))) c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf _ (mem (by simp)))
      (hrt _ (mem (by simp))) c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf _ (mem (by simp)))
      (hrt _ (mem (by simp))) c]
  rfl

/-- The RAM history affects only the RAM-read source. -/
theorem source_eq (s : Source) (hn : s ≠ .RamReadValue) :
    configuredSources B widths pub j records cfg lowestAddress s =
      laneSources B widths pub j lowestAddress s := by
  cases s <;> first | contradiction | simp only [configuredSources, laneSources, Sources.fromParts,
    Constraints.Run.laneBase, Constraints.Run.laneRow, laneRow]

variable {u w : Sources} (hsource : ∀ s, s ≠ .RamReadValue → u s = w s)

include hsource in
/-- A form outside Memory has the same value with the configured RAM history. -/
theorem form_eq {r : LaneRouter} (hr : r ≠ .memory) {f : Form}
    (hf : FormRoutable r f = true) :
    f.eval u =
      f.eval w := by
  unfold Form.eval
  generalize (0#64) = acc
  induction f generalizing acc with
  | nil => rfl
  | cons t ts ih =>
    simp only [FormRoutable, List.all_cons, Bool.and_eq_true] at hf
    have hn : t.source ≠ .RamReadValue := by
      intro h
      have ht := hf.1
      rw [h] at ht
      cases r <;> first | contradiction | cases ht
    simp only [List.foldl_cons, Bytecode.Term.eval, hsource _ hn]
    exact ih hf.2 _

include hsource in
/-- Shift and Branch never consult the extra memory word. -/
theorem positional (hap : cfg.ap = false) (v : Variant) :
    shiftOutput cfg v u =
      shiftOutput .rv64i v w ∧
    branchOutput cfg v u =
      branchOutput .rv64i v w := by
  obtain ⟨_, hs, hb, _⟩ := common_line cfg hap v
  constructor
  · unfold shiftOutput
    rw [hs, hsource .Pos (by decide)]
    cases (v.lineFor .rv64i).shift with
    | none => rfl
    | some sh =>
      simp only [Option.map_some, Option.getD_some]
      apply form_eq hsource (r := .shift) (by decide)
      rw [List.getD_eq_getElem?_getD]
      cases h : (shiftFormTable sh.kind)[(w .Pos).toNat]? with
      | none => rfl
      | some f => exact List.all_eq_true.mp (shiftFormTable_routable sh.kind) _ (List.mem_of_getElem? h)
  · unfold branchOutput
    rw [hb, hsource .ShouldBranch (by decide),
      form_eq hsource (by decide : LaneRouter.branch ≠ .memory)
        branchForm_routable]

include hsource in
/-- Rail words depend only on the routable forms of the selected line. -/
theorem rails_eq (hap : cfg.ap = false) {v : Variant} (hv : v ∈ cfg.variants)
    (kd : Bool) (pos : ℕ) :
    Rv64i.railWords (v.lineFor cfg).rails u
        kd pos = Rv64i.railWords (v.lineFor cfg).rails w
          kd pos := by
  have he (f : Form) (hf : f ∈ routedForms (v.lineFor cfg)) :=
    form_eq hsource (by decide : LaneRouter.variant ≠ .memory)
      (List.all_eq_true.mp (line_checks hap hv).2.1 f hf)
  cases hr : (v.lineFor cfg).rails with
  | none => rfl
  | adder a b c =>
    simp only [Rv64i.railWords, he a (mem_forms_adder hr _ (by simp)),
      he b (mem_forms_adder hr _ (by simp)), he c (mem_forms_adder hr _ (by simp))]
  | and a b c =>
    simp only [Rv64i.railWords, he a (mem_forms_and hr _ (by simp)),
      he b (mem_forms_and hr _ (by simp)), he c (mem_forms_and hr _ (by simp))]
  | compare k lt =>
    simp only [Rv64i.railWords, he k.keys.1 (mem_forms_compare hr _ (by simp)),
      he k.keys.2 (mem_forms_compare hr _ (by simp)), he lt (mem_forms_compare hr _ (by simp))]

end

end BinaryJoltQed.Piop.Router.Slots.Routing
