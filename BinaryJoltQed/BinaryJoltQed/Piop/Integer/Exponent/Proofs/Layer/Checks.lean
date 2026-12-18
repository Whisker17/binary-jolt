import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Interpolation

/-!
# The child-product check and the two-coordinate selector

A false parent claim can become true only through a Sum-check error or a collision at the two
random coordinates used to interpolate the four child values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.LayerProof

open Interactive Interaction Sumcheck BF128Ghash ExponentModel OracleComp
open scoped ENNReal Interactive.Choreo.ProtocolNotation

local notation "F" => ConcreteBF128Ghash

attribute [local instance] fieldComparison lawfulFieldComparison

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits) {q : ℕ}
    (p : Fin s.system.logBits → ZMod q)

local notation "B" => exponentOracles s a
local notation "bits" => frontTables s a

/-- The claim evaluated on the parent table at the specified depth. -/
def correct (table : (exponentOracles s a).Data → ℕ → ℕ → F) (l : ℕ) :
    Set (LayerState a l × (exponentOracles s a).Data) :=
  {x | x.1.claim = multilinearAt x.1.point (nodeTable a p (table x.2) l)}

/-- The corresponding relation in the honest run with an invariant carried on the data. -/
def honest (P : (exponentOracles s a).Data → Prop) (l : ℕ) :
    Set ((LayerState a l × (exponentOracles s a).Data) × Unit) :=
  {x | P x.1.2 ∧ x.1.1.claim = multilinearAt x.1.1.point
    (a.nodeTable p (frontTables s a x.1.2) l)}

variable (l : ℕ)

/-- The tail after all parent coordinates have been bound. -/
def children :
    Choreo.OracleScript (LayerState a l) (exponentOracles s a)
      (LayerState a (l + 1)) (exponentOracles s a)
      (PFunctor.FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec) :=
  protocol
    input finalRound, oracles tables
    prover sends values : Fin 4 → ConcreteBF128Ghash := fun child =>
      multilinearAt finalRound.point
        (a.childTable p (frontTables s a tables) l child)
    verifier checks "layer product" : finalRound.claim = ∏ child, values child
    verifier sends challenge selector : Fin 2 → ConcreteBF128Ghash
    output ⟨a.childPoint l finalRound.point selector,
        ∑ child : Fin 4, cubeWeight selector child * values child⟩, oracles tables

/-- A wrong child passes the selector only on a multilinear collision. -/
private theorem children_sound (table : (exponentOracles s a).Data → ℕ → ℕ → F) :
    (Choreo.oracleVerifier (children s a p l)).rbrSoundnessUsing
      {x | (product a p (table x.2) l).val.eval x.1.point = x.1.claim}
      (correct s a p table (l+1))
      ⟨Choreo.uniformDraw (PFunctor.FreeM.append layerChildrenProtocolSpec fun _ =>
        selectorProtocolSpec)⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles layerChildrenProtocolSpec
        (fun _ => selectorProtocolSpec) (fun _ => 0) fun _ _ => 2 * fieldAtom) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x,d⟩ hx => ?_
  refine .messageKeep fun v => ?_
  let w := fun i => multilinearAt x.point (childTable a p (table d) l i)
  let good (u : Fin 2 → F) := x.claim = (∏ i, v i) ∧ multilinearAt u v = multilinearAt u w
  refine .oracleChallenge good (fun _ => ?_) fun u => .done fun hn ha => hn ?_
  · change Pr{let u ← $ᵗ (Fin 2 → F)}[good u] ≤ 2 * fieldAtom
    by_cases h : x.claim = ∏ i, v i
    · have hv : v ≠ w := by
        intro he
        apply hx
        change (product a p (table d) l).val.eval x.point = x.claim
        rw [eval_product, h, he]
      have hc := mle_collision (n := 2) v w hv
      rw [Nat.cast_ofNat] at hc
      exact (prEvent_mono _ _ _ fun _ ht => ht.2).trans hc
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ ht => h ht.1).trans_le bot_le
  · obtain ⟨hc, ho⟩ := (Choreo.oracleVerifier_validAcceptance_iff _ x d _ _).mp ha
    refine ⟨of_decide_eq_true (hc _ (List.mem_singleton_self _)), ?_⟩
    exact ho.trans (child_interpolation a p (table d) l x.point u)

/-- A false parent claim can become true only at a bad round or selector. -/
theorem layer_sound (hl : l < a.layerCount)
    (table : (exponentOracles s a).Data → ℕ → ℕ → F) :
    (Choreo.oracleVerifier (exponentLayer s a p l)).rbrSoundnessUsing
      (correct s a p table l) (correct s a p table (l+1))
      ⟨Choreo.uniformDraw (layerProtocolSpec a l)⟩ (layerRoundError a l) := by
  have hr := rounds_sound B a bits p l (fun d => product a p (table d) l)
  have hi : {x : LayerState a l × (exponentOracles s a).Data |
        ((x.1.claim, (fun d => product a p (table d) l, []), x.1.point), x.2) ∈
          (layerSummand B).eqFactored.language (a.parentVars l)} = correct s a p table l :=
    Set.ext fun x => parent_iff a p l hl B table x.1 x.2
  erw [hi] at hr
  have res := Choreo.rbrSoundnessUsing_bind (layerRounds a B bits p l)
    (children s a p l) hr (children_sound s a p l table)
  unfold layerProtocolSpec
  erw [Choreo.uniformDraw_append]
  exact res

/-- Honest child values pass the product check and interpolate the next claim. -/
private theorem children_complete (P : (exponentOracles s a).Data → Prop) :
    Choreo.PerfectlyComplete (children s a p l)
      {x | P x.1.2 ∧ (layerProduct a p (frontTables s a x.1.2) l).val.eval x.1.1.point =
        x.1.1.claim} (honest s a p P (l+1)) := by
  rintro ⟨x,d⟩ w ⟨hp,hx⟩ obs hobs
  have he := eval_product a p (fun i j => bitValue (frontTables s a d i j)) l x.point
  simp only [product_bits, childTable_bits] at he
  have ht := hx.symm.trans he
  dsimp only at ht
  simp only [Choreo.jointRun, children, Choreo.withInputOracles] at hobs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hobs
  dsimp only at hobs
  rw [Choreo.jointRunAux_check, Choreo.jointRunAux_challenge] at hobs
  simp only [Choreo.jointRunAux_finish, simulateQ_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left,
    Choreo.VerifierComp.eval_monadPure] at hobs
  obtain ⟨_, ⟨u, -, rfl⟩, rfl⟩ := hobs
  have hv := child_interpolation a p (fun i j => bitValue (frontTables s a d i j)) l x.point u
  simp only [nodeTable_bits, childTable_bits] at hv
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
    Function.comp_apply]
  simp only [ht, decide_true, List.all_nil, Bool.and_true, ite_true]
  exact ⟨trivial, hp, hv.symm⟩

/-- The layer is perfectly complete on Boolean tables at every parent point. -/
theorem layer_complete (hl : l < a.layerCount) (P : (exponentOracles s a).Data → Prop) :
    Choreo.PerfectlyComplete (exponentLayer s a p l)
      (honest s a p P l) (honest s a p P (l+1)) := by
  have hr := rounds_complete B a bits p l P
  have hi : {x : (LayerState a l × (exponentOracles s a).Data) × Unit |
      P x.1.2 ∧ ((x.1.1.claim, (fun d => layerProduct a p (frontTables s a d) l, []),
        x.1.1.point), x.1.2) ∈ (layerSummand B).eqFactored.language (a.parentVars l)} =
      honest s a p P l := by
    refine Set.ext fun x => and_congr_right fun _ => ?_
    have he := parent_iff a p l hl B (fun d i j => bitValue (frontTables s a d i j))
      x.1.1 x.1.2
    simpa only [product_bits, nodeTable_bits] using he
  dsimp only at hr
  erw [hi] at hr
  exact Choreo.PerfectlyComplete.bind hr (children_complete s a p l P)

end BinaryJoltQed.Piop.Integer.LayerProof
