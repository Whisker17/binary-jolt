import BinaryJoltQed.Piop.Integer.Proofs.Stage.Transport
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Split
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Replay
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Eval

/-!
# Transferring the exponent checks to the configured binding

The configured split subtracts the public padding and binds each primitive source.
Its claims recover the logical sum even when the verifier takes the only piece
directly from the target.
-/

namespace BinaryJoltQed.Piop.Integer.StageProof

open Interactive Interaction OracleComp Choreo Verifier.Transcript

/-- The decoder and the two normalized lists together constrain every split value. -/
theorem claims_iff {n : ℕ} {src : LogicalSources n} (b : LeafBinding src)
    (s : ExponentSchedule n) {p : ℕ} (q : Fin n → ZMod p)
    (l : Fin (s.parentVars s.layerCount) → F128) (c : Fin s.equationCount → F128)
    (v : SplitValues s src) (bits : Fin (2 ^ n) → Bool) (tables : s.AuxiliaryTables) :
    (b.claims s q l c v).Holds bits tables ↔ v = b.splits s q l c bits tables := by
  simp only [LeafBinding.claims, LogicalClaims.Holds, normalizeEndpoints, splitDecoder,
    List.mem_filter, List.mem_ofFn, and_imp, forall_exists_index, forall_apply_eq_imp_iff,
    LogicalClaim.Holds, AuxiliaryClaim.HoldsOnTable, decide_eq_true_eq]
  constructor
  · rintro ⟨decoder, native, advice, aux⟩
    refine Prod.ext (funext fun i => ?_) (funext aux)
    cases h : src.kind i with
    | native => exact native i (by rw [h]; rfl) h
    | advice => exact advice i (by rw [h]; rfl) h
    | quotient | gap => exact decoder i (by rw [h]; rfl)
  · rintro rfl
    exact ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ => rfl⟩

variable (stage : IntegerStage) (data : stage.bundle.Data) (tables : stage.levels.AuxiliaryTables)
  (query : BitQuery stage.plan.system)
  (leaf : Fin (stage.levels.parentVars stage.levels.layerCount) → F128)
  (coeff : Fin stage.levels.equationCount → F128)

/-- Logical partitioning and configured source binding differ by exactly the public padding. -/
theorem split_eq (value : F128) :
    let a := stage.catalogue.binding.splits stage.levels query.point leaf coeff (stage.bits data) tables
    let b := (logicalBinding stage.sources).splits stage.levels query.point leaf coeff
      (stage.bits data) tables
    (∑ i, a.1 i + ∑ i, a.2 i =
      stage.catalogue.binding.target stage.levels query.point leaf coeff value) ↔
      ∑ i, b.1 i + ∑ i, b.2 i = value := by
  let weight := fun i : Fin (2 ^ stage.plan.system.logBits) =>
    stage.levels.tableWeight query.point leaf coeff 0 i
  have partition : (∑ i, ((logicalBinding stage.sources).splits stage.levels query.point leaf coeff
      (stage.bits data) tables).1 i) = ∑ i, weight i * bitValue (stage.bits data i) := by
    simp only [LeafBinding.splits, logicalBinding]
    rw [Finset.sum_comm]
    simp [ite_mul, weight]
  dsimp only
  unfold LeafBinding.target
  rw [partition, show (∑ i, weight i * bitValue (stage.bits data i)) = _ from
    reconstruct stage (stage.plan.recordsOf (stage.witness data)) weight, add_assoc, add_comm
      (stage.catalogue.binding.constant weight)]
  rw [← add_left_inj (stage.catalogue.binding.constant weight), add_assoc value,
    CharTwo.add_self_eq_zero, add_zero]
  rfl

open private split_roundtrip from BinaryJoltQed.Piop.Integer.Proofs.Stage.Replay

/-- The configured split passes the sum check with true claims exactly when its values
are the honest evaluations and their logical sum equals the original target. -/
theorem transfer (value : F128) (values : SplitValues stage.levels stage.sources) :
    let target := stage.catalogue.binding.target stage.levels query.point leaf coeff value
    let expected := stage.catalogue.binding.splits stage.levels query.point leaf coeff
      (stage.bits data) tables
    let logical := (logicalBinding stage.sources).splits stage.levels query.point leaf coeff
      (stage.bits data) tables
    ((∑ i, values.1 i) + (∑ i, values.2 i) = target ∧
      (stage.catalogue.binding.claims stage.levels query.point leaf coeff values).Holds
        (stage.bits data) tables) ↔
      values = expected ∧ (∑ i, logical.1 i) + (∑ i, logical.2 i) = value := by
  dsimp only
  rw [claims_iff, and_comm]
  exact and_congr_right fun eq => by
    rw [eq]
    exact split_eq stage data tables query leaf coeff value

/-- When there is a single piece the target supplies its value. Otherwise the sent
vector supplies every piece in order. In both cases the verifier recovers the honest split. -/
theorem honest_split (value : F128)
    (total :
      let logical := (logicalBinding stage.sources).splits stage.levels query.point leaf coeff
        (stage.bits data) tables
      (∑ i, logical.1 i) + (∑ i, logical.2 i) = value) :
    let target := stage.catalogue.binding.target stage.levels query.point leaf coeff value
    let expected := stage.catalogue.binding.splits stage.levels query.point leaf coeff
      (stage.bits data) tables
    valuesOfVector stage.levels stage.sources target (splitVector stage.levels stage.sources expected) =
      expected := by
  exact split_roundtrip (system := stage.plan.system)
    ((split_eq stage data tables query leaf coeff value).mpr total)

/-- A product layer leaves both bundles unchanged, including at dimension zero. -/
theorem keep_layer (system : IntegerSystem) (s : ExponentSchedule system.logBits)
    {p : ℕ} (q : Fin system.logBits → ZMod p) (layer : ℕ) (state : LayerState s layer) :
    Keeps (IntegerStage.logicalLayer system s q layer state) := by
  unfold IntegerStage.logicalLayer
  apply Keeps.bind
  · intro d tr
    unfold layerRounds
    erw [eval_mapStmt]
    dsimp only
    erw [Sumcheck.WeightedSummand.eval_sumcheckWith,
      Sumcheck.WeightedSummand.eval_sumcheckWith_data]
    exact FullFront.fix_layer _ _ _
  · exact fun _ _ _ => rfl

/-- The configured argument always returns the supplied logical tables. -/
theorem keep_argument :
    Keeps (IntegerStage.bindRecordLeaves stage.plan.system stage.levels stage.catalogue.binding
      query) := by
  unfold IntegerStage.bindRecordLeaves
  apply Keeps.bind
  · exact fun _ _ => rfl
  intro partials
  apply Keeps.bind
  · exact fun d tr => (FullFront.point_keeps _ _ d tr).1
  intro column
  apply Keeps.bind
  · exact fun d tr => (FullFront.send_keeps _ _ _ d tr).1
  intro roots
  apply Keeps.bind
  · exact fun d tr => (FullFront.point_keeps _ _ d tr).1
  intro slots
  apply keeps_loop (S := LayerState stage.levels) (round := layerProtocolSpec stage.levels)
  · exact fun i => keep_layer _ _ query.point i
  intro state d tr
  obtain ⟨leaves, coefficients, rest⟩ := tr
  have keep (target : F128) :
      Keeps (IntegerStage.recordSplits stage.plan.system stage.levels stage.catalogue.binding
        query state.point coefficients target state) := by
    unfold IntegerStage.recordSplits
    apply Keeps.bind
    · exact fun d tr => (FullFront.send_keeps _ _ _ d tr).1
    · exact fun _ _ _ => rfl
  exact keep (stage.catalogue.binding.target stage.levels query.point state.point coefficients
    (stage.levels.combinedValue state.point coefficients leaves partials)) d rest

end BinaryJoltQed.Piop.Integer.StageProof
