import BinaryJoltQed.Protocol.Routes.Correct.Outputs
import BinaryJoltQed.Protocol.Constraints.Entries

/-!
# Route correctness: the routed witness is the lane witness

At a cycle whose chunks are one-hot and whose fetched bytecode row stores a source row, the
routed witness at the lane route tensor (`Routes.laneRoute`) is, column by column, the lane
witness that `Rv64i.laneWords` builds (`routedWitness_column`). Summing the selected router
terms of `routedWitness_selected` block by block: the rails give LaneA, LaneB, LaneC,
RightKeyBit and LessThan (`Correct/Rails.lean`), and the Variant, Shift, Memory and Branch
routers give the control residual and the rd, RAM and next-PC residuals
(`Correct/Outputs.lean`). The control constant at column 1 cancels the correction term of
`routedWitness_selected`. Hence `RoutedWitnessMatches` holds for the 0/1 embedding of every
Boolean table whose chunks are one-hot and whose fetched rows store source rows
(`routedWitnessMatches_of_rows`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

/-! ## The outputs of a decoded row -/

/-- The outputs of a row with variant `v`. -/
theorem outputs_of_variant {row : BytecodeRow} {v : Variant} (hv : row.variant = some v)
    (s : Sources) :
    row.outputs .rv64i s =
      ⟨(v.lineFor .rv64i).rdExpected.eval s ^^^ shiftOutput .rv64i v s ^^^ loadOutput .rv64i v s,
        (v.lineFor .rv64i).nextPcExpected.eval s ^^^ branchOutput .rv64i v s ^^^
          straddleOutput .rv64i v s ^^^ exitOutput .rv64i row.exit s,
        storeInc .rv64i v s, (v.lineFor .rv64i).control.eval s⟩ := by
  simp only [BytecodeRow.outputs, hv]

/-- `rv64i` has no misaligned access correction. -/
theorem straddleOutput_rv64i (v : Variant) (s : Sources) : straddleOutput .rv64i v s = 0#64 := by
  have h : Configuration.rv64i.hid = false := rfl
  simp [straddleOutput, h]

/-- A row with Exit unset has no Exit output. -/
theorem exitOutput_false (cfg : Configuration) (s : Sources) : exitOutput cfg false s = 0#64 := by
  simp [exitOutput]

theorem bitAt_ite (b : Bool) (base : Nat) (W : BitVec 64) (c : Nat) :
    bitAt base (if b = true then W else 0#64) c = if b = true then bitAt base W c else 0 := by
  cases b <;> simp

/-! ## The forms of the rails -/

theorem mem_forms_adder {l : Line} {a b s : Form} (hr : l.rails = .adder a b s) :
    ∀ f ∈ [a, b, s], f ∈ l.forms := by
  intro f hf
  unfold Line.forms
  rw [hr]
  exact List.mem_append_left _ hf

theorem mem_forms_and {l : Line} {a b o : Form} (hr : l.rails = .and a b o) :
    ∀ f ∈ [a, b, o], f ∈ l.forms := by
  intro f hf
  unfold Line.forms
  rw [hr]
  exact List.mem_append_left _ hf

theorem mem_forms_compare {l : Line} {kk : KeyKind} {lt : Form} (hr : l.rails = .compare kk lt) :
    ∀ f ∈ [kk.keys.1, kk.keys.2, lt], f ∈ l.forms := by
  intro f hf
  unfold Line.forms
  rw [hr]
  exact List.mem_append_left _ hf

/-! ## The routed witness at one cycle -/

/-- The control constant cancels the correction term at column 1. -/
theorem control_correction (c : Nat) :
    (if Lane.controlResidualColumn = c then (1 : ZMod 2) else 0) + (if c = Lane.controlResidualColumn then 1 else 0) =
      0 := by
  by_cases h : c = Lane.controlResidualColumn
  · subst c
    decide
  · simp [h, Ne.symm h]

/-- **The routed witness at a cycle.** At a cycle `j` whose chunks are one-hot and whose
fetched bytecode row `k` stores a source row, every column of the routed witness at the lane
route tensor is the column of the lane witness. -/
theorem routedWitness_column {T : Nat} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64)
    (j : Fin T)
    (hot : ∀ c ∈ Layout.constraintChunks widths, Tables.OneHot (B j) c.1 c.2)
    {k : Fin (2 ^ logKBytecode widths)} (hk : Layout.bytecodeIndex widths (B j) = k.val)
    {row : BytecodeRow} (hs : StoresRow pub k row) (c : Fin 448) :
    Tables.routedWitness widths (boolTable B) pub (laneRoute widths lowestAddress.toNat) c j =
      ofBool ((laneWitness B widths pub lowestAddress j).column c.val) := by
  have hotB : ∀ c ∈ Layout.bytecodeChunks widths, Tables.OneHot (B j) c.1 c.2 :=
    fun c hc => hot c (by simp [Layout.constraintChunks, hc])
  have hot₀ := hot (Layout.posChunkStart 0, 3) (by simp [Layout.constraintChunks])
  have hot₁ := hot (Layout.posChunkStart 1, 3) (by simp [Layout.constraintChunks])
  obtain ⟨kv, hkv⟩ := k
  simp only at hk
  subst hk
  obtain ⟨_, hf'⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j hotB
  have hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Tables.fetch widths (boolTable B) f j = f ⟨_, hkv⟩ := fun f => hf' f
  obtain ⟨q, v, hvq, hv, hq⟩ := hs.variant
  have hmem : v ∈ Configuration.rv64i.variants := List.mem_of_getElem? hvq
  have hlv := laneRow_variant_of_storesRow B widths pub j hotB hkv row hs v hv
  have hstore := store_eq_isStore_of_storesRow B widths pub j hotB hkv row hs v hv
  have hbind : stores (laneRow B widths pub j) = bindsStoreValue v := by
    rw [stores_eq_isStore _ v hlv hmem]
    rfl
  have hex : (laneRow B widths pub j).exit = false := rfl
  have hwf := line_wf hmem
  have hrt : ∀ f ∈ routedForms (v.lineFor .rv64i), FormRoutable .variant f = true :=
    fun f hf => List.all_eq_true.mp (routedForms_routable v hmem) f hf
  have hpos := laneParts_pos_lt B widths j
  have hSh := shift_columns B widths pub j lowestAddress v c.val
  have hM := memory_columns B widths pub j lowestAddress hmem c.val
  have hcorr := control_correction c.val
  rw [routedWitness_selected B widths pub lowestAddress.toNat j hf hs hot₀ hot₁ hq hvq hv c,
    srcSum_variantToggles B widths pub j lowestAddress hstore hmem, branch_columns,
    ofBool_column _ c.isLt]
  simp only [laneWitness, Rv64i.laneWords, Rv64i.Configured.laneWords, hlv, Lane.LaneWords.witness,
    outputs_of_variant hlv, hbind, hex, straddleOutput_rv64i, exitOutput_false, BitVec.xor_zero]
  rw [bitAt_small _ _ _ (fun i hi => getLsbD_control_eval hmem _ hi)]
  simp only [bitAt_xor, bitAt_ite]
  revert hSh hM
  generalize (v.lineFor .rv64i).shift = osh
  generalize (v.lineFor .rv64i).access.bind (·.kind) = oa
  intro hSh hM
  cases osh <;> cases oa <;> simp only at hSh hM ⊢
  all_goals
    cases hr : (v.lineFor .rv64i).rails with
    | none =>
      simp only [Rv64i.railWords, laneRails, srcSum_nil, ofBool_false, ite_self, bitAt_zero]
      linear_combination hcorr + hSh + hM
    | adder a b s =>
      have hR := srcSum_rails_adder B widths pub j lowestAddress hstore q.val
        (fun f hf => hwf f (mem_forms_adder hr f hf))
        (fun f hf => hrt f (mem_forms_adder hr f hf)) c.val
      simp only [Rv64i.railWords, ofBool_false, ite_self]
      linear_combination hR + hcorr + hSh + hM
    | and a b o =>
      have hR := srcSum_rails_and B widths pub j lowestAddress hstore q.val
        (fun f hf => hwf f (mem_forms_and hr f hf))
        (fun f hf => hrt f (mem_forms_and hr f hf)) c.val
      simp only [Rv64i.railWords, ofBool_false, ite_self]
      linear_combination hR + hcorr + hSh + hM
    | compare kk lt =>
      have hR := srcSum_rails_compare B widths pub j lowestAddress hstore q.val
        (fun f hf => hwf f (mem_forms_compare hr f hf))
        (fun f hf => hrt f (mem_forms_compare hr f hf)) hpos c.val
      simp only [bitAt_xor] at hR
      simp only [Rv64i.railWords, bitAt_xor]
      linear_combination hR + hcorr + hSh + hM

/-- **Routed witness from stored rows.** For a Boolean table whose constraint chunks are one-hot
at every cycle and whose fetched bytecode row stores a source row at every cycle, the 0/1
embedding satisfies `RoutedWitnessMatches`: the routed witness at the lane route tensor is the
lane witness, column by column. -/
theorem routedWitnessMatches_of_rows {T : ℕ} (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64)
    (boolBits : Fin T → Fin 256 → Bool)
    (hot : ∀ j, ∀ c ∈ Layout.constraintChunks widths, Tables.OneHot (boolBits j) c.1 c.2)
    (hrow : ∀ j, ∃ (k : Fin (2 ^ logKBytecode widths)) (row : BytecodeRow),
      Layout.bytecodeIndex widths (boolBits j) = k.val ∧ StoresRow pub k row) :
    RoutedWitnessMatches widths (fun j y => (Tables.ofBool (boolBits j y) : ZMod 2)) pub
      lowestAddress := by
  refine ⟨boolBits, fun _ _ => rfl, fun c _ j => ?_⟩
  obtain ⟨k, row, hk, hs⟩ := hrow j
  exact routedWitness_column boolBits widths pub lowestAddress j (hot j) hk hs c

end BinaryJoltQed.Protocol.Routes
