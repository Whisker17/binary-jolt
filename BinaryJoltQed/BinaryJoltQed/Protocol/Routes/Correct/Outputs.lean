import BinaryJoltQed.Protocol.Routes.Correct.Rails
import BinaryJoltQed.Protocol.Routes.Correct.Selectors

/-!
# Route correctness: the output columns

At a cycle whose fetched row stores a source row with variant `v`, the routers other than the
rails fill the small-block control columns and the three residual blocks. The Variant router
places the control form, the expected rd and next-PC forms and the bound words RdWriteValue,
NextPC and (for a store that binds its value) Inc. The Shift, Memory and Branch routers place
the shift output, the load output and store increment, and the taken-branch target. This file
shows that these give, column by column over $\mathbb{F}_2$, the words that `Rv64i.laneWords`
puts in those blocks: the control residual and the rd, RAM and next-PC residuals.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

/-! ## The control residual -/

/-- The control form of every RV64I variant writes only bits below 11, the width of the
control residual (finite check). -/
theorem control_wires_lt : ∀ v ∈ Configuration.rv64i.variants,
    (formWires (v.lineFor .rv64i).control).all (fun w => decide (w.out < 11)) = true := by
  decide

/-- The control word of an RV64I variant vanishes from bit 11 on. -/
theorem getLsbD_control_eval {v : Variant} (hv : v ∈ Configuration.rv64i.variants) (s : Sources)
    {i : Nat} (hi : 11 ≤ i) : ((v.lineFor .rv64i).control.eval s).getLsbD i = false := by
  by_cases h64 : i < 64
  · have h := ofBool_getLsbD_form_eval s (v.lineFor .rv64i).control i h64
    rw [List.sum_eq_zero] at h
    · cases hb : ((v.lineFor .rv64i).control.eval s).getLsbD i
      · rfl
      · rw [hb, ofBool_true] at h
        exact absurd h (by decide)
    · intro x hx
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
      have hw' := List.all_eq_true.mp (control_wires_lt v hv) w hw
      have hne : w.out ≠ i := by simp only [decide_eq_true_eq] at hw'; omega
      simp only [hne, ↓reduceIte]
  · exact BitVec.getLsbD_of_ge _ _ (by omega)

/-- The small block of the lane witness: RightKeyBit at column 12, LessThan at column 0 and the
control residual from column 1, which reads the control word below bit 11. -/
theorem bitAt_small (rk lt : Bool) (ctl : BitVec 64)
    (hctl : ∀ i, 11 ≤ i → ctl.getLsbD i = false) (c : Nat) :
    bitAt 0 ((BitVec.ofNat 64 rk.toNat <<< Lane.rightKeyBitColumn) |||
        (BitVec.ofNat 64 lt.toNat <<< Lane.lessThanColumn) |||
        ((ctl.setWidth 11).zeroExtend 64 <<< Lane.controlResidualColumn)) c =
      (if Lane.rightKeyBitColumn = c then ofBool rk else 0) +
        (if Lane.lessThanColumn = c then ofBool lt else 0) +
        bitAt Lane.controlResidualColumn ctl c := by
  simp only [bitAt, Lane.rightKeyBitColumn, Lane.lessThanColumn, Lane.controlResidualColumn,
    Nat.zero_add, Nat.sub_zero, Nat.zero_le, true_and, BitVec.getLsbD_or,
    BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat, Nat.testBit_bool_toNat,
    BitVec.zeroExtend_eq_setWidth, BitVec.getLsbD_setWidth]
  by_cases zero : c = 0
  · subst c
    simp
  by_cases low : c < 12
  · simp [zero, Ne.symm zero, low, show 12 ≠ c by omega, show c < 64 by omega,
      show 1 ≤ c by omega, show ¬c < 1 by omega, show c < 1 + 64 by omega,
      show c - 1 < 11 by omega, show c - 1 < 64 by omega]
  rw [hctl _ (by omega)]
  by_cases key : c = 12
  · subst c
    simp
  simp [zero, Ne.symm zero, Ne.symm key, show c - 12 ≠ 0 by omega]
  by_cases inside : 1 ≤ c ∧ c < 65 <;> simp [inside]

/-! ## Words placed bit by bit -/

@[simp] theorem bitAt_zero_bv (base c : Nat) : bitAt base (0#64) c = 0 := bitAt_zero base c

/-- Bits `i < 64` of a word placed one by one at `base + i` give the word placed at `base`. -/
theorem sum_range_bitAt (base : Nat) (W : BitVec 64) (c : Nat) :
    ((List.range 64).map fun i =>
        if base + i = c then (ofBool (W.getLsbD i) : ZMod 2) else 0).sum = bitAt base W c := by
  rw [sum_range_offset (fun i => ofBool (W.getLsbD i)) base c 64, bitAt]
  exact if_congr (by omega) rfl rfl

section Cycle

variable {T : Nat} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) (lowestAddress : BitVec 64)

/-- The low three bits of the position source are the low position digit. -/
theorem laneSources_pos_mod :
    ((laneSources B widths pub j lowestAddress) .Pos).toNat % 8 = posDigit B j 0 := by
  have h₀ := posDigit_lt B j 0
  have hp := laneParts_pos_toNat B widths j
  simp only [laneSources, Sources.fromParts, BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth]
  have hlt := laneParts_pos_lt B widths j
  rw [Nat.mod_eq_of_lt (by omega : (laneParts B widths j).pos.toNat < 2 ^ 64)]
  omega

/-- The position source is the position of the source parts. -/
theorem laneSources_pos :
    ((laneSources B widths pub j lowestAddress) .Pos).toNat = (laneParts B widths j).pos.toNat := by
  have hlt := laneParts_pos_lt B widths j
  simp only [laneSources, Sources.fromParts, BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth]
  exact Nat.mod_eq_of_lt (by omega)

/-- **Shift columns.** The Shift router's term is the shift output placed in RdRes. -/
theorem shift_columns (v : Variant) (c : Nat) :
    (match (v.lineFor .rv64i).shift with
      | some sh => srcSum widths (boolTable B) pub .shift j
          (form ⟨widths, lowestAddress.toNat⟩ .shift rdResidual
            ((laneParts B widths j).pos.toNat + 64 * ShiftKind.all.idxOf sh.kind) .NOOP
            ((shiftFormTable sh.kind).getD ((laneParts B widths j).pos.toNat) [])) c
      | none => 0) =
      bitAt 256 (shiftOutput .rv64i v (laneSources B widths pub j lowestAddress)) c := by
  cases hsh : (v.lineFor .rv64i).shift with
  | none => simp [shiftOutput, hsh]
  | some sh =>
    have hwf := formWF_getD (shiftFormTable_wf sh.kind) ((laneParts B widths j).pos.toNat)
    have hrt : FormRoutable .shift
        ((shiftFormTable sh.kind).getD ((laneParts B widths j).pos.toNat) []) = true := by
      rw [List.getD_eq_getElem?_getD]
      cases hp : (shiftFormTable sh.kind)[(laneParts B widths j).pos.toNat]? with
      | none => rfl
      | some f =>
        exact List.all_eq_true.mp (shiftFormTable_routable sh.kind) f (List.mem_of_getElem? hp)
    simp only
    rw [srcSum_form B widths pub j lowestAddress (r := .shift) (v := .NOOP) (fun h => by cases h)
      _ _ hwf hrt c]
    simp only [shiftOutput, hsh, Option.map_some, Option.getD_some,
      laneSources_pos B widths pub j lowestAddress]
    rfl

/-- **Memory columns.** The Memory router's term is the load output placed in RdRes and the
store increment placed in RamRes. -/
theorem memory_columns {v : Variant} (hv : v ∈ Configuration.rv64i.variants) (c : Nat) :
    (match (v.lineFor .rv64i).access.bind (·.kind) with
      | some a => srcSum widths (boolTable B) pub .memory j
          (form ⟨widths, lowestAddress.toNat⟩ .memory rdResidual
              (posDigit B j 0 + 8 * Configuration.rv64i.accessKinds.idxOf a) .NOOP
              ((loadFormForTable .rv64i a).getD (posDigit B j 0) []) ++
            form ⟨widths, lowestAddress.toNat⟩ .memory ramResidual
              (posDigit B j 0 + 8 * Configuration.rv64i.accessKinds.idxOf a) .NOOP
              ((storeFormTable a).getD (posDigit B j 0) [])) c
      | none => 0) =
      bitAt 256 (loadOutput .rv64i v (laneSources B widths pub j lowestAddress)) c +
        bitAt 320 (storeInc .rv64i v (laneSources B widths pub j lowestAddress)) c := by
  have hmem := accessKind_mem v hv
  cases ha : (v.lineFor .rv64i).access.bind (·.kind) with
  | none => simp [loadOutput, storeInc, ha]
  | some a =>
    rw [ha] at hmem
    have ha' : a ∈ Configuration.rv64i.accessKinds := by simpa using hmem
    have routable : ∀ {l : List Form}, l.all (FormRoutable .memory) = true → ∀ p : Nat,
        FormRoutable .memory (l.getD p []) = true := by
      intro l hl p
      rw [List.getD_eq_getElem?_getD]
      cases hp : l[p]? with
      | none => rfl
      | some f => exact List.all_eq_true.mp hl f (List.mem_of_getElem? hp)
    simp only
    rw [srcSum_append,
      srcSum_form B widths pub j lowestAddress (r := .memory) (v := .NOOP) (fun h => by cases h) _ _
        (formWF_getD (loadFormTable_wf a ha') _) (routable (loadFormTable_routable a ha') _) c,
      srcSum_form B widths pub j lowestAddress (r := .memory) (v := .NOOP) (fun h => by cases h) _ _
        (formWF_getD (storeFormTable_wf a ha') _) (routable (storeFormTable_routable a ha') _) c]
    simp only [loadOutput, storeInc, ha, Option.map_some, Option.getD_some,
      laneSources_pos_mod B widths pub j lowestAddress]
    rfl

/-- **Branch columns.** The Branch router's term is the taken-branch target placed in NextPCRes. -/
theorem branch_columns (v : Variant) (c : Nat) :
    Tables.ofBool (isBranch v) *
        Tables.ofBool (Layout.readColumn (B j) Layout.shouldBranchColumn) *
        srcSum widths (boolTable B) pub .branch j
          (form ⟨widths, lowestAddress.toNat⟩ .branch nextPCResidual 0 .NOOP branchForm) c =
      bitAt 384 (branchOutput .rv64i v (laneSources B widths pub j lowestAddress)) c := by
  have hsb : ((laneSources B widths pub j lowestAddress) .ShouldBranch).getLsbD 0 =
      Layout.readColumn (B j) Layout.shouldBranchColumn := by
    have key : ∀ x : Bool, (if x = true then 1#64 else 0#64).getLsbD 0 = x := by decide
    exact key _
  rw [srcSum_form B widths pub j lowestAddress (r := .branch) (v := .NOOP) (fun h => by cases h) _ _
    branchForm_wf branchForm_routable c]
  simp only [branchOutput, hsb]
  unfold isBranch Configured.isBranch
  by_cases h₁ : (v.lineFor .rv64i).branch.isSome = true <;>
    by_cases h₂ : Layout.readColumn (B j) Layout.shouldBranchColumn = true <;>
    simp [h₁, h₂, nextPCResidual]

/-! ## The Variant router -/

variable {v : Variant} (hstore : Tables.store widths (boolTable B) pub j = ofBool (isStore v))

include hstore in
/-- The bound words: RdWriteValue into RdRes, NextPC into NextPCRes, and for a store that binds
its value, Inc into RamRes. -/
theorem srcSum_bound (q c : Nat) :
    srcSum widths (boolTable B) pub .variant j ((List.range 64).flatMap fun bit =>
        wire ⟨widths, lowestAddress.toNat⟩ .variant (rdResidual + bit) q v
          ⟨0, .RdWriteValue, bit⟩ ++
        wire ⟨widths, lowestAddress.toNat⟩ .variant (nextPCResidual + bit) q v ⟨0, .NextPC, bit⟩ ++
        if bindsStoreValue v then
          wire ⟨widths, lowestAddress.toNat⟩ .variant (ramResidual + bit) q v ⟨0, .Inc, bit⟩
        else []) c =
      bitAt 256 (laneBase B widths pub j).rdWriteValue c +
        bitAt 384 (laneBase B widths pub j).nextPc c +
        (if bindsStoreValue v then bitAt 320 (laneParts B widths j).inc c else 0) := by
  have hw := fun (col bit : Nat) (src : Source) (hb : bit < 64)
      (hr : Routable .variant src = true) =>
    srcSum_wire_bit B widths pub j lowestAddress (r := .variant) (v := v) (fun _ => hstore) col q
      (w := ⟨0, src, bit⟩) hb hr c
  rw [srcSum_flatMap]
  have step : ∀ bit ∈ List.range 64,
      srcSum widths (boolTable B) pub .variant j
        (wire ⟨widths, lowestAddress.toNat⟩ .variant (rdResidual + bit) q v
          ⟨0, .RdWriteValue, bit⟩ ++
          wire ⟨widths, lowestAddress.toNat⟩ .variant (nextPCResidual + bit) q v
            ⟨0, .NextPC, bit⟩ ++
          if bindsStoreValue v then
            wire ⟨widths, lowestAddress.toNat⟩ .variant (ramResidual + bit) q v ⟨0, .Inc, bit⟩
          else []) c =
        (if 256 + bit = c then
            (ofBool ((laneBase B widths pub j).rdWriteValue.getLsbD bit) : ZMod 2) else 0) +
          (if 384 + bit = c then
            (ofBool ((laneBase B widths pub j).nextPc.getLsbD bit) : ZMod 2) else 0) +
          (if bindsStoreValue v then (if 320 + bit = c then
            (ofBool ((laneParts B widths j).inc.getLsbD bit) : ZMod 2) else 0) else 0) := by
    intro bit hbit
    have hb := List.mem_range.mp hbit
    rw [srcSum_append, srcSum_append, srcSum_ite, hw _ bit .RdWriteValue hb rfl,
      hw _ bit .NextPC hb rfl, hw _ bit .Inc hb rfl]
    rfl
  rw [List.map_congr_left step, List.sum_map_add, List.sum_map_add, sum_range_bitAt,
    sum_range_bitAt]
  cases bindsStoreValue v
  · simp
  · simp only [↓reduceIte, sum_range_bitAt]

include hstore in
/-- **Variant router.** The Variant toggles of `v` give the control constant at column 1, the
rails, the control form, the bound words and the expected rd and next-PC forms. -/
theorem srcSum_variantToggles (hv : v ∈ Configuration.rv64i.variants) (q c : Nat) :
    srcSum widths (boolTable B) pub .variant j
      (variantToggles ⟨widths, lowestAddress.toNat⟩ v q) c =
      (if Lane.controlResidualColumn = c then 1 else 0) +
        srcSum widths (boolTable B) pub .variant j
          (laneRails ⟨widths, lowestAddress.toNat⟩ q v (v.lineFor .rv64i).rails) c +
        bitAt Lane.controlResidualColumn
          ((v.lineFor .rv64i).control.eval (laneSources B widths pub j lowestAddress)) c +
        (bitAt 256 (laneBase B widths pub j).rdWriteValue c +
          bitAt 384 (laneBase B widths pub j).nextPc c +
          (if bindsStoreValue v then bitAt 320 (laneParts B widths j).inc c else 0)) +
        bitAt 256
          ((v.lineFor .rv64i).rdExpected.eval (laneSources B widths pub j lowestAddress)) c +
        bitAt 384
          ((v.lineFor .rv64i).nextPcExpected.eval
            (laneSources B widths pub j lowestAddress)) c := by
  have hwf := line_wf hv
  have hrt : ∀ f ∈ routedForms (v.lineFor .rv64i), FormRoutable .variant f = true :=
    fun f hf => List.all_eq_true.mp (routedForms_routable v hv) f hf
  have mem : ∀ {f}, f ∈ [(v.lineFor .rv64i).rdExpected, (v.lineFor .rv64i).nextPcExpected,
      (v.lineFor .rv64i).control, branchForm] → f ∈ routedForms (v.lineFor .rv64i) :=
    fun hf => List.mem_append_right _ hf
  unfold variantToggles
  simp only [srcSum_cons, srcSum_append]
  rw [srcAt_variant_one, srcSum_bound B widths pub j lowestAddress hstore q c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf _ (mem (by simp)))
      (hrt _ (mem (by simp))) c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf _ (mem (by simp)))
      (hrt _ (mem (by simp))) c,
    srcSum_form B widths pub j lowestAddress (fun _ => hstore) _ _ (hwf _ (mem (by simp)))
      (hrt _ (mem (by simp))) c]
  rfl

end Cycle

end BinaryJoltQed.Protocol.Routes
