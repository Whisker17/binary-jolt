import BinaryJoltQed.Constraints.Run.Proofs.Static
import BinaryJoltQed.Constraints.Run.Proofs.Variant

/-!
# Lane columns and the crossing bit

The ordinary lane contributes zero at the crossing column before the router adds the
crossing correction.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

/-- No wire writes above the control block or into its reserved crossing bit. -/
theorem control_zero {cfg : Configuration} (ha : cfg.ap = false) {v : Variant}
    (mem : v ∈ cfg.variants) (s : Sources) {i : ℕ}
    (hi : 11 ≤ i ∨ (cfg.zicclsm = true ∧ i = 3)) :
    ((v.lineFor cfg).control.eval s).getLsbD i = false := by
  by_cases lt : i < 64
  · have h := ofBool_getLsbD_form_eval s (v.lineFor cfg).control i lt
    rw [List.sum_eq_zero] at h
    · cases hb : ((v.lineFor cfg).control.eval s).getLsbD i
      · rfl
      · rw [hb, ofBool_true] at h
        exact absurd h (by decide)
    · intro x hx
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
      have good := of_decide_eq_true (List.all_eq_true.mp (line_checks ha mem).2.2 w hw)
      have ne : w.out ≠ i := by
        rcases hi with hi | ⟨hz,rfl⟩
        · omega
        · exact good.2 hz
      simp only [ne, ↓reduceIte]
  · exact BitVec.getLsbD_of_ge _ _ (by omega)

/-- A row with the selected variant binds the increment precisely on store lines. -/
theorem bind_eq {row : BytecodeRow} {v : Variant} (hv : row.variant = some v) :
    stores row = bindsStoreValue v := by
  rw [← store_digit .rv64i, hv, Option.any_some]
  rfl

/-- The five rail contributions to the witness column. -/
def railBits (rail : Word × Word × Word × Bool × Bool) (c : ℕ) : ZMod 2 :=
  (if Lane.rightKeyBitColumn = c then ofBool rail.2.2.2.1 else 0) +
  (if Lane.lessThanColumn = c then ofBool rail.2.2.2.2 else 0) +
  bitAt 64 rail.1 c + bitAt 128 rail.2.1 c + bitAt 192 rail.2.2.1 c

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  (j : Fin T) (low : Word) (cfg : Configuration) (occupied : Bool)

/-- The rails only use forms that are independent of the memory-read source. -/
theorem rail_eq {l : Line} (hrt : ∀ f ∈ l.forms, FormRoutable .variant f = true)
    (diff : Bool) (pos : ℕ) :
    Rv64i.railWords l.rails (words B widths records pub j low cfg) diff pos =
      Rv64i.railWords l.rails (laneSources B widths pub j low) diff pos := by
  have eq := fun f hf => eval_eq B widths records pub j low cfg (hrt f hf)
  unfold Rv64i.railWords
  cases hr : l.rails with
  | none => rfl
  | adder a b d =>
    have m := mem_forms_adder hr
    simp only [eq a (m _ (by simp)), eq b (m _ (by simp)), eq d (m _ (by simp))]
  | and a b d =>
    have m := mem_forms_and hr
    simp only [eq a (m _ (by simp)), eq b (m _ (by simp)), eq d (m _ (by simp))]
  | compare k lt =>
    have m := mem_forms_compare hr
    simp only [eq k.keys.1 (m _ (by simp)), eq k.keys.2 (m _ (by simp)), eq lt (m _ (by simp))]

variable {v : Variant} (ha : cfg.ap = false) (mem : v ∈ cfg.variants)
  (hstore : Protocol.Tables.store widths (boolTable B) pub j = ofBool (isStore v))

include ha mem hstore in
/-- The variant rails and the comparison router jointly fill all five rail components. -/
theorem rails (q c : ℕ) :
    srcSum widths (boolTable B) pub .variant j
        (laneRails ⟨widths,low.toNat⟩ q v (v.lineFor cfg).rails) c +
      compareValue B widths pub j low c (v.lineFor cfg).rails =
      railBits (Rv64i.railWords (v.lineFor cfg).rails (words B widths records pub j low cfg)
        (laneParts B widths j).keysDiffer (laneParts B widths j).pos.toNat) c := by
  have wf := List.all_eq_true.mp (line_checks ha mem).1
  have rt := List.all_eq_true.mp (line_checks ha mem).2.1
  rw [rail_eq B widths records pub j low cfg rt]
  cases hr : (v.lineFor cfg).rails with
  | none =>
    simp only [compareValue, Rv64i.railWords, railBits, laneRails, srcSum_nil,
      ofBool_false, ite_self, bitAt_zero, add_zero]
  | adder a b s =>
    simp only [compareValue, Rv64i.railWords, railBits, ofBool_false, ite_self, zero_add, add_zero]
    exact srcSum_rails_adder B widths pub j low hstore q
      (fun f hf => wf f (mem_forms_adder hr f hf)) (fun f hf => rt f (mem_forms_adder hr f hf)) c
  | and a b s =>
    simp only [compareValue, Rv64i.railWords, railBits, ofBool_false, ite_self, zero_add, add_zero]
    exact srcSum_rails_and B widths pub j low hstore q
      (fun f hf => wf f (mem_forms_and hr f hf)) (fun f hf => rt f (mem_forms_and hr f hf)) c
  | compare k lt =>
    simp only [compareValue, Rv64i.railWords, railBits]
    exact srcSum_rails_compare B widths pub j low hstore q
      (fun f hf => wf f (mem_forms_compare hr f hf)) (fun f hf => rt f (mem_forms_compare hr f hf))
      (Protocol.laneParts_pos_lt B widths j) c

include ha mem hstore in
/-- The ordinary variant forms fill control, the bound words and the two expected outputs. -/
theorem ordinary_columns (q c : ℕ) :
    srcSum widths (boolTable B) pub .variant j
      (ordinary ⟨widths,low.toNat⟩ v q (v.lineFor cfg)) c =
      (if Lane.controlResidualColumn = c then 1 else 0) +
        srcSum widths (boolTable B) pub .variant j
          (laneRails ⟨widths,low.toNat⟩ q v (v.lineFor cfg).rails) c +
        bitAt Lane.controlResidualColumn
          ((v.lineFor cfg).control.eval (words B widths records pub j low cfg)) c +
        (bitAt 256 (Protocol.laneBase B widths pub j).rdWriteValue c +
          bitAt 384 (Protocol.laneBase B widths pub j).nextPc c +
          (if bindsStoreValue v then bitAt 320 (laneParts B widths j).inc c else 0)) +
        bitAt 256 ((v.lineFor cfg).rdExpected.eval (words B widths records pub j low cfg)) c +
        bitAt 384 ((v.lineFor cfg).nextPcExpected.eval (words B widths records pub j low cfg)) c := by
  have wf := List.all_eq_true.mp (line_checks ha mem).1
  have rt := List.all_eq_true.mp (line_checks ha mem).2.1
  have out : ∀ {f}, f ∈ [(v.lineFor cfg).rdExpected, (v.lineFor cfg).nextPcExpected,
      (v.lineFor cfg).control, branchForm] → f ∈ routedForms (v.lineFor cfg) :=
    fun hf => List.mem_append_right _ hf
  have frm := fun base f hf => srcSum_form B widths pub j low (r := .variant) (v := v)
    (fun _ => hstore) base q (wf f hf) (rt f hf) c
  have ev := fun f hf => eval_eq B widths records pub j low cfg (rt f hf)
  simp only [ordinary, srcSum_cons, srcSum_append]
  rw [srcAt_variant_one, srcSum_bound B widths pub j low hstore q c,
    frm _ _ (out (by simp)), frm _ _ (out (by simp)), frm _ _ (out (by simp)),
    ev _ (out (by simp)), ev _ (out (by simp)), ev _ (out (by simp))]
  rfl

include ha mem in
/-- Expand the configured lane witness into rail bits and the four residuals. -/
theorem lane_bits {row : BytecodeRow} (hv : row.variant = some v) (base : BaseWords)
    (parts : SourceParts) (c : Fin 448) :
    ofBool ((Rv64i.Configured.laneWords cfg low row base parts).witness.column c.val) =
      let s := Sources.fromParts row base parts low
      railBits (Rv64i.railWords (v.lineFor cfg).rails s parts.keysDiffer parts.pos.toNat) c.val +
      bitAt Lane.controlResidualColumn ((v.lineFor cfg).control.eval s) c.val +
      (bitAt 256 base.rdWriteValue c.val + bitAt 384 base.nextPc c.val +
        if bindsStoreValue v then bitAt 320 parts.inc c.val else 0) +
      bitAt 256 ((v.lineFor cfg).rdExpected.eval s) c.val +
      bitAt 384 ((v.lineFor cfg).nextPcExpected.eval s) c.val +
      bitAt 256 (shiftOutput cfg v s) c.val +
      (bitAt 256 (loadOutput cfg v s) c.val + bitAt 320 (storeInc cfg v s) c.val) +
      bitAt 384 (branchOutput cfg v s) c.val +
      bitAt 384 (exitOutput cfg row.exit s) c.val := by
  rw [ofBool_column _ c.isLt]
  simp only [Rv64i.Configured.laneWords, hv, Lane.LaneWords.witness, BytecodeRow.outputs,
    bind_eq hv, straddleOutput, Configuration.hid_eq_false, Bool.false_eq_true, ↓reduceIte,
    BitVec.xor_zero, railBits]
  rw [bitAt_small _ _ _ (fun _ hi => control_zero ha mem _ (Or.inl hi))]
  simp only [bitAt_xor, bitAt_ite]
  ring

/-- The only small-block bit at the crossing column is control bit three. -/
theorem crossing_small (w : Lane.LaneWords) :
    w.witness.column crossingColumn = w.controlResidual.getLsbD 3 := by
  simp [Lane.Witness.column, Lane.Witness.word, Lane.LaneWords.witness, crossingColumn,
    Lane.controlResidualColumn, Lane.rightKeyBitColumn, Lane.lessThanColumn]
  cases w.lessThan <;> simp

include ha mem in
/-- The lane omits the crossing term, so this column vanishes before adding that term. -/
theorem lane_crossing (hz : cfg.zicclsm = true) (hv : (laneRow cfg B widths pub j).variant = some v) :
    (laneWitness records B widths pub cfg low j).column crossingColumn = false := by
  rw [laneWitness, crossing_small]
  simp only [Rv64i.Configured.laneWords, hv, BytecodeRow.outputs]
  rw [BitVec.getLsbD_setWidth]
  simp only [show 3 < 11 by decide, decide_true, Bool.true_and,
    control_zero ha mem _ (Or.inr ⟨hz,rfl⟩)]

end BinaryJoltQed.Constraints.Run.Routing
