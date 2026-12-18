import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Outputs
import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Transfer

/-!
# The configured routed witness at a stored row

At a stored row with one-hot address digits and admitted crossing loads, the routed witness
equals the lane witness plus the crossing correction.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool)

/-- The selected router blocks give the lane witness plus just the crossing correction. -/
theorem witness_column (lowestAddress : BitVec 64) (hap : cfg.ap = false)
    (hot : ∀ c ∈ Layout.constraintChunks widths, Tables.OneHot (B j) c.1 c.2)
    {k : Fin (2 ^ logKBytecode widths)} (hk : Layout.bytecodeIndex widths (B j) = k.val)
    {row : BytecodeRow} (hs : Constraints.Run.StoresRow cfg pub k row)
    (loads : Constraints.Run.CrossingLoadsAdmitted cfg occupied B widths pub) (c : Fin 448) :
    Constraints.Run.routedWitness widths (boolTable B) records pub
        (canonicalRoutes cfg widths lowestAddress occupied) c j =
      ofBool ((Constraints.Run.laneWitness records B widths pub cfg lowestAddress j).column c.val) +
        if c.val = Constraints.Run.crossingColumn then
          Constraints.Run.crossingCorrection cfg B widths records pub j else 0 := by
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
  have hmem : v ∈ cfg.variants := List.mem_of_getElem? hvq
  have hsel : selected (fun q' => Tables.variant widths (boolTable B) pub q' j) = some q := by
    have : (fun q' => Tables.variant widths (boolTable B) pub q' j) =
        fun q' => if q' = q then 1 else 0 := by
      funext q'
      simp only [Tables.variant]
      rw [hf]
      simp only [hq]
      by_cases e : q' = q <;> simp [ofBool, e]
    rw [this, selected_indicator]
  have hlv : (Constraints.Run.laneRow cfg B widths pub j).variant = some v := by
    simp only [Constraints.Run.laneRow, hsel, Option.bind_some]
    exact hvq
  have hstore : Tables.store widths (boolTable B) pub j = ofBool (Routes.isStore v) := by
    simp only [Tables.store]
    rw [hf]
    simp only [hs.store, hv, Option.any_some, (common_line cfg hap v).2.2.2]
  have hbind : stores (Constraints.Run.laneRow cfg B widths pub j) = bindsStoreValue v := by
    unfold stores
    rw [hlv]
    cases v <;> rfl
  have hex : (Constraints.Run.laneRow cfg B widths pub j).exit = false := rfl
  have hwf : ∀ f ∈ routedForms (v.lineFor cfg), formWF f = true :=
    fun f hf => List.all_eq_true.mp (line_checks hap hmem).1 f hf
  have hrt : ∀ f ∈ routedForms (v.lineFor cfg), FormRoutable .variant f = true :=
    fun f hf => List.all_eq_true.mp (line_checks hap hmem).2.1 f hf
  have hpos := laneParts_pos_lt B widths j
  have hcorr := control_correction c.val
  have hd : Constraints.Run.routedWitness widths (boolTable B) records pub
      (canonicalRoutes cfg widths lowestAddress occupied) c j =
      (∑ r, contribution B widths pub j records cfg occupied lowestAddress c r) +
        (if c.val = Lane.controlResidualColumn then 1 else 0) := by
    simp only [Constraints.Run.routedWitness, contribution, mul_assoc, canonicalRoutes]
  obtain ⟨hSh, hCompare, hBr⟩ :=
    shared_columns B widths pub j records cfg occupied hap lowestAddress c hf hs hot₀ hot₁ hv hmem
  have hM := Routing.memory_columns B widths pub j records cfg occupied hf hs hot₀ hap
    lowestAddress c hv hlv loads
  rw [hd, sum_laneRouter, hSh, hCompare, hBr, hM,
    variant_selected B widths pub j records cfg occupied hap lowestAddress c hf hq hvq,
    variant_split, column_append, ordinary_sources B widths pub j records cfg occupied _ hap hmem,
    crossing B widths pub j records cfg occupied _ _ hot₀ hlv,
    body_sum B widths pub j cfg lowestAddress hstore hap hmem, ofBool_column _ c.isLt]
  have hsour := source_eq B widths pub j records cfg lowestAddress
  obtain ⟨hsft, hbr⟩ := positional cfg hsour hap v
  have hrails := rails_eq cfg hsour hap hmem (laneParts B widths j).keysDiffer
    (laneParts B widths j).pos.toNat
  have he (f : Form) (hf : f ∈ [(v.lineFor cfg).rdExpected, (v.lineFor cfg).nextPcExpected,
      (v.lineFor cfg).control, branchForm]) :=
    form_eq hsour (by decide : LaneRouter.variant ≠ .memory) (hrt f (List.mem_append_right _ hf))
  simp only [Constraints.Run.laneWitness, Rv64i.Configured.laneWords, hlv, Lane.LaneWords.witness,
    BytecodeRow.outputs, hbind, hex, straddleOutput_eq_zero, exitOutput_false, BitVec.xor_zero]
  rw [hsft, hbr, hrails, he (v.lineFor cfg).rdExpected (by simp),
    he (v.lineFor cfg).nextPcExpected (by simp), he (v.lineFor cfg).control (by simp)]
  rw [bitAt_small _ _ _ (fun i hi => control_high hap hmem _ hi)]
  have hrd : (Constraints.Run.laneBase records B widths pub j).rdWriteValue =
      (laneBase B widths pub j).rdWriteValue := rfl
  have hpc : (Constraints.Run.laneBase records B widths pub j).nextPc =
      (laneBase B widths pub j).nextPc := rfl
  simp only [bitAt_xor, bitAt_ite, hrd, hpc]
  cases hr : (v.lineFor cfg).rails with
  | none =>
    simp only [Rv64i.railWords, laneRails, srcSum_nil, ofBool_false, ite_self, bitAt_zero]
    linear_combination hcorr
  | adder a b s =>
    have hR := srcSum_rails_adder B widths pub j lowestAddress hstore q.val
      (fun f hf => hwf f (mem_forms_adder hr f hf))
      (fun f hf => hrt f (mem_forms_adder hr f hf)) c.val
    simp only [Rv64i.railWords, ofBool_false, ite_self]
    linear_combination hR + hcorr
  | and a b o =>
    have hR := srcSum_rails_and B widths pub j lowestAddress hstore q.val
      (fun f hf => hwf f (mem_forms_and hr f hf))
      (fun f hf => hrt f (mem_forms_and hr f hf)) c.val
    simp only [Rv64i.railWords, ofBool_false, ite_self]
    linear_combination hR + hcorr
  | compare kk lt =>
    have hR := srcSum_rails_compare B widths pub j lowestAddress hstore q.val
      (fun f hf => hwf f (mem_forms_compare hr f hf))
      (fun f hf => hrt f (mem_forms_compare hr f hf)) hpos c.val
    simp only [bitAt_xor] at hR
    simp only [Rv64i.railWords, bitAt_xor]
    linear_combination hR + hcorr


end

end BinaryJoltQed.Piop.Router.Slots.Routing
