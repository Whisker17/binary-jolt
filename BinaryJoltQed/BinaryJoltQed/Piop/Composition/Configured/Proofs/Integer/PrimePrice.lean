import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.PrimePrice.Nodes
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow
import BinaryJoltQed.Piop.Integer.Proofs.Single
import BinaryJoltQed.Piop.Integer.Records.Proofs.Security

/-!
# Round-by-round prices of the configured integer front

The script uses only the endpoints of the prime interval. The proof uses the published
count to bound the error at the projection node. The ledger also budgets for composite
acceptance, which the ideal sampler excludes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.PrimePrice

open Interactive Interaction Integer Integer.Records Integer.Bridge Ledger
open scoped ENNReal
open private front_sound_of_large from BinaryJoltQed.Piop.Integer.Proofs.PlannedFront
open private pinned split_shape layout_eq auxiliary_variables from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base
open private acceptedPlan from BinaryJoltQed.Piop.Integer.Records.Proofs.Selected.Packing

variable {p : OracleProtocolSpec} {s : IntegerStage} {plan : Spec.BitzPlan}
  {shape : Spec.Shape} {inst : Spec.Instance shape} {front : CommittedFront}
  {cursor : LaneCursor} {schedule : PrimeSchedule}

/-- Equal endpoints give the same allowed primes, uniform draw and modular continuation.
`idealInterval` and `publishedInterval` supply both equalities by reduction.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
theorem endpoints (s : IntegerStage) {i j : SamplingInterval}
    (low : i.low = j.low) (high : i.high = j.high) :
    AllowedPrime i = AllowedPrime j ∧
    HEq (Choreo.uniformDraw (idealPrimeProtocolSpec i))
      (Choreo.uniformDraw (idealPrimeProtocolSpec j)) ∧
    HEq (idealBitzFrontOn s.plan.system s.bundle s.bits i)
      (idealBitzFrontOn s.plan.system s.bundle s.bits j) := by
  cases i
  cases j
  dsimp only at low high
  subst_vars
  exact ⟨rfl, HEq.rfl, HEq.rfl⟩

/-- The one-level verifier draws from the original interval and pays the published
floor price. The count comes from `BatchesSound` and the level test from
`LivePlan.arithmetic`. The equal endpoints reduce definitionally as in `endpoints`. -/
theorem published_single (h : PublishedPrimeCountBound) (s : IntegerStage)
    (one : s.levels.nonterminalCount = 0) (rank : Fin 12) (choice : Fin 5) :
    (Choreo.oracleVerifier (s.idealSingleFront one (idealInterval rank choice))).rbrSoundness
      s.inputLanguage s.singleLanguage
      (s.singleError (idealBitzFrontProtocolSpec (idealInterval rank choice) s.plan.system)
        (idealBitzFrontRoundError (publishedInterval h rank choice) s.plan.system)) :=
  ideal_single_front_round_by_round_sound s one (publishedInterval h rank choice)

/-- The same definitional transport through the auxiliary commitment needs only
the published counts from `BatchesSound`, for any rank and interval choice. -/
theorem published_multiple (h : PublishedPrimeCountBound) (s : IntegerStage)
    (rank : Fin 12) (choice : Fin 5) :
    (Choreo.oracleVerifier (s.idealBitzFront (idealInterval rank choice))).rbrSoundness
      s.inputLanguage s.outputLanguage
      (configuredError s.levels s.sources
        (idealBitzFrontProtocolSpec (idealInterval rank choice) s.plan.system)
        (idealBitzFrontRoundError (publishedInterval h rank choice) s.plan.system)) :=
  idealStage_round_by_round_sound s (publishedInterval h rank choice)

/-- The selected plan recovers the bound layout. A matching prime schedule exists
exactly when both cursor positions fit the transcript lane.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
theorem agreement (live : LivePlan inst) (cursor : LaneCursor) :
    arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount live.plan =
      some live.front.sparsePlan ∧
      ((∃ schedule, PrimeAgreement live.front.stage live.plan cursor schedule) ↔
        cursor.absorbed ≤ laneRate ∧ cursor.squeezed ≤ laneRate) := by
  refine ⟨live.recovered.trans (congrArg some (pinned live).1.symm), ?_⟩
  constructor
  · rintro ⟨schedule, _, _, _, _, entry, _⟩
    rw [← entry]
    exact schedule.entry_bounded
  intro bounded
  have recovered := live.admitted_plan
  rw [← (pinned live).1] at recovered
  obtain ⟨other, selected, schedule, agree⟩ := selected_prime inst live.front cursor bounded recovered
  rw [acceptedPlan inst, live.selected] at selected
  cases Option.some.inj selected
  exact ⟨schedule, agree⟩

/-- The fixed branch of `LivePlan.arithmetic` and `selected_prime` identify the source
used by `primeSchedule_fixed_lifts`. Its source constructor takes the count premise
from `BatchesSound` even though the fixed branch draws no prime.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
theorem fixed_lifts (h : PublishedPrimeCountBound)
    (agree : PrimeAgreement s plan cursor schedule) (branch : plan.prime = .fixed) :
    ∀ q hp hl hu, fixedSource plan.rank = .fixed q hp hl hu → 2 ^ s.plan.system.logBound ≤ q := by
  obtain ⟨system, _, rank, _, _, choice⟩ := agree
  rw [branch] at choice
  have source : schedule.source prothPrimes_prime h = fixedSource plan.rank := by
    unfold PrimeSchedule.source
    split at choice
    · rename_i fixed
      rw [ite_eq_left fixed]
      exact congrArg fixedSource rank
    · contradiction
  intro q hp hl hu eq
  rw [← system]
  exact (primeSchedule_fixed_lifts schedule prothPrimes_prime h q hp hl hu
    (source.trans eq)).le

/-- The ledger keeps each phase of the front selected by `LivePlan.selected`.
`fixed`, `sampled` and `exponent` provide the respective local prices. -/
private theorem in_ledger {a : PhaseMap p} {e : ChallengeNode oracleRoles p → ℝ≥0∞}
    {ps : List Phase} (selected : shape.bitzPlan = some plan)
    (part : ps = arithmeticPhases (shape.header 0).integerCapacity plan ∨ ps = exponentPhases plan)
    (prices : Priced ps a e) : Priced (ledger shape (ScheduleInputs.ofShape shape)) a e := by
  intro n
  obtain ⟨phase, mem, label, price⟩ := prices n
  refine ⟨phase, ?_, label, price⟩
  simp only [ledger, selected, Option.map_some, Option.getD_some, List.mem_append]
  rcases part with rfl | rfl <;> tauto

variable {a : PhaseMap p} {e : ChallengeNode oracleRoles p → ℝ≥0∞}

/-- `LivePlan.selected` and `agreement` recover the ledger and levels. Either
`fixed` or `sampled` gives the prefix price. One level adds only exponent checks. -/
theorem Priced.single (selected : shape.bitzPlan = some plan)
    (recovered : arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan =
      some front.sparsePlan)
    (prefixPrice : Priced (arithmeticPhases (shape.header 0).integerCapacity plan) a e) :
    Priced (ledger shape (ScheduleInputs.ofShape shape))
      (PhaseMap.single front.stage a) (front.stage.singleError p e) :=
  (in_ledger selected (.inl rfl) prefixPrice).append
    (in_ledger selected (.inr rfl) (exponent recovered front.sources))

/-- With the same premises as `Priced.single`, the auxiliary oracle adds no challenge.
`LivePlan.selected`, `agreement` and `fixed` or `sampled` supply the three facts. -/
theorem Priced.multiple (selected : shape.bitzPlan = some plan)
    (recovered : arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan =
      some front.sparsePlan)
    (prefixPrice : Priced (arithmeticPhases (shape.header 0).integerCapacity plan) a e) :
    Priced (ledger shape (ScheduleInputs.ofShape shape))
      (PhaseMap.multiple front.stage a)
      (configuredError front.stage.levels front.stage.sources p e) := by
  unfold PhaseMap.multiple configuredError
  exact (in_ledger selected (.inl rfl) prefixPrice).append
    ((no_draw rfl).append (in_ledger selected (.inr rfl) (exponent recovered front.sources)))

/-- `Priced.single` and `Priced.multiple` give the exact ideal prices. The extra
composite term in `Price.error` can only increase the charge for `Batches.proves_apply`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::projection_grind` -/
theorem Priced.le_charge (prices : Priced (ledger shape (ScheduleInputs.ofShape shape)) a e)
    (n : ChallengeNode oracleRoles p) : e n ≤ bridgeCharge shape (a n) := by
  obtain ⟨phase, mem, label, price⟩ := prices n
  rw [price, label, charge_of_mem mem, Phase.error]
  cases phase.price with
  | primeSample => exact le_self_add
  | _ => exact le_rfl

/-- The state function in the front soundness theorem also witnesses the larger
node bounds supplied by `Priced.le_charge`. -/
private theorem at_charge {B D : OracleBundle} {X Y : Type} [Choreo.HasUniformChallenges p]
    {batch : Choreo.OracleScript X B Y D p} {L : Set (X × B.Data)} {K : Set (Y × D.Data)}
    (sound : (Choreo.oracleVerifier batch).rbrSoundness L K e)
    (prices : Priced (ledger shape (ScheduleInputs.ofShape shape)) a e) :
    (Choreo.oracleVerifier batch).rbrSoundness L K (bridgeCharge shape ∘ a) := by
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff] at sound ⊢
  obtain ⟨state, bound⟩ := sound
  exact ⟨state, fun x hx m k path hr history =>
    (bound x hx m k path hr history).trans (prices.le_charge _)⟩

/-- The fixed one-level branch charges no projection. `BatchesSound` supplies the
count premise, `LivePlan.selected` and `agreement` supply the plan facts, and
`LivePlan.arithmetic` splits on the branch and the number of levels. -/
theorem single_fixed (h : PublishedPrimeCountBound) (selected : shape.bitzPlan = some plan)
    (recovered : arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan =
      some front.sparsePlan)
    (agree : PrimeAgreement front.stage plan cursor schedule) (branch : plan.prime = .fixed)
    (one : front.levels.nonterminalCount = 0) :
    (Choreo.oracleVerifier (front.stage.singleFront one (fixedSource plan.rank))).rbrSoundness
      front.stage.inputLanguage front.stage.singleLanguage
      (bridgeCharge shape ∘ PhaseMap.single front.stage
        (PhaseMap.fixed front.stage.plan.system plan.rank)) :=
  at_charge (single_front_round_by_round_sound front.stage one _ (fixed_lifts h agree branch))
    (Priced.single selected recovered (fixed recovered branch))

/-- The fixed front with an auxiliary commitment has the same lift condition.
`BatchesSound`, `LivePlan.selected`, `agreement` and the fixed branch of
`LivePlan.arithmetic` supply the premises. No lower bound on the layer count is needed. -/
theorem multiple_fixed (h : PublishedPrimeCountBound) (selected : shape.bitzPlan = some plan)
    (recovered : arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan =
      some front.sparsePlan)
    (agree : PrimeAgreement front.stage plan cursor schedule) (branch : plan.prime = .fixed) :
    (Choreo.oracleVerifier (front.stage.bitzFront (fixedSource plan.rank))).rbrSoundness
      front.stage.inputLanguage front.stage.outputLanguage
      (bridgeCharge shape ∘ PhaseMap.multiple front.stage
        (PhaseMap.fixed front.stage.plan.system plan.rank)) :=
  at_charge (front_sound_of_large front.stage _ (fixed_lifts h agree branch))
    (Priced.multiple selected recovered (fixed recovered branch))

/-- The one-level ledger covers `published_single` with the count from `BatchesSound`.
`LivePlan.selected`, `agreement` and the two tests in `LivePlan.arithmetic` give
the plan, layout, choice and one-level equality. -/
theorem single_sampled (h : PublishedPrimeCountBound) (selected : shape.bitzPlan = some plan)
    (recovered : arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan =
      some front.sparsePlan)
    {choice : Fin 5} (branch : plan.prime = .sampled choice)
    (one : front.levels.nonterminalCount = 0) :
    (Choreo.oracleVerifier (front.stage.idealSingleFront one
      (idealInterval plan.rank choice))).rbrSoundness front.stage.inputLanguage
      front.stage.singleLanguage (bridgeCharge shape ∘ PhaseMap.single front.stage
        (PhaseMap.sampled front.stage.plan.system (idealInterval plan.rank choice))) :=
  at_charge (published_single h front.stage one plan.rank choice)
    (Priced.single selected recovered (sampled h recovered branch))

/-- The ledger covers `published_multiple` with the count from `BatchesSound`,
the layout from `LivePlan.selected` and `agreement`, and the interval choice from
`LivePlan.arithmetic`. -/
theorem multiple_sampled (h : PublishedPrimeCountBound) (selected : shape.bitzPlan = some plan)
    (recovered : arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan =
      some front.sparsePlan)
    {choice : Fin 5} (branch : plan.prime = .sampled choice) :
    (Choreo.oracleVerifier (front.stage.idealBitzFront
      (idealInterval plan.rank choice))).rbrSoundness front.stage.inputLanguage
      front.stage.outputLanguage (bridgeCharge shape ∘ PhaseMap.multiple front.stage
        (PhaseMap.sampled front.stage.plan.system (idealInterval plan.rank choice))) :=
  at_charge (published_multiple h front.stage plan.rank choice)
    (Priced.multiple selected recovered (sampled h recovered branch))

open private sparseDraws_zero from BinaryJoltQed.Piop.Composition.Proofs.Position.Front

/-- `admitted_sparse` lets `decoder_inventory` count exactly two decoder pieces
per reserved remainder class. Thus the ledger and the prologue include the same linear term.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_loss` -/
private theorem sparse_loss (sp : SparsePlan) (valid : sp.Admitted) :
    sp.shape.prologueLoss = sparseLoss sp.layout.classBlocks
      (sp.shape.auxiliary.map AuxiliaryGeometry.variableCount) := by
  have empty : sp.shape.decoderPieces.isEmpty = true ↔
      (sp.layout.classBlocks.any fun b => SparseShape.hasDecoder b.opcode) = false := by
    rw [List.isEmpty_iff, ← List.length_eq_zero_iff, (decoder_inventory sp valid).1]
    simp [List.filter_eq_nil_iff]
  have base : (if sp.shape.decoderPieces.isEmpty && sp.shape.auxiliary.isNone then 0 else 1) =
      ((sp.shape.auxiliary.map AuxiliaryGeometry.variableCount).isSome ||
        sp.layout.classBlocks.any fun b => SparseShape.hasDecoder b.opcode).toNat := by
    cases sp.shape.auxiliary <;> cases flag : sp.layout.classBlocks.any
      (fun b => SparseShape.hasDecoder b.opcode) <;> simp [empty, flag]
  have cmp (b : Block) : SparseShape.comparisonDraws b - 1 =
      if SparseShape.hasComparison b.opcode then b.logCapacity + 7 else 0 := by
    unfold SparseShape.comparisonDraws
    split <;> rfl
  simp only [SparseShape.prologueLoss, sparseLoss, base, cmp, SparseShape.signExtensionDraws]
  rfl

/-- For every split in `LivePlan.arithmetic`, `split_shape` and `admitted_sparse`
identify the sparse charge. A zero-coordinate prologue has no node to price.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_loss` -/
theorem sparse (live : LivePlan inst) (split : live.front.stage.Split)
    (n : ChallengeNode oracleRoles (sparsePrologueProtocolSpec
      (live.front.stage.sparseShape split))) :
    sparsePrologueError (live.front.stage.sparseShape split) n =
      bridgeCharge shape (some (bridgeId .sparsePrologue)) := by
  revert n
  rw [split_shape live split]
  intro n
  have valid := admitted_sparse inst _ live.admitted_plan
  have loss : (ScheduleInputs.ofShape shape).sparsePrologueLoss = live.sparse.shape.prologueLoss := by
    have layout : live.sparse.layout =
        live.plan.boundLayout (shape.header 0).integerCapacity (shape.header 0).integerCount :=
      layout_eq live
    simp only [ScheduleInputs.ofShape, live.selected, Option.map_some, Option.getD_some,
      Option.bind_some, auxiliary_variables live, ← layout, sparse_loss live.sparse valid]
  have nonzero : (ScheduleInputs.ofShape shape).sparsePrologueLoss ≠ 0 := by
    rw [ne_eq, loss, sparse_loss _ valid, ← sparseDraws_zero _ valid]
    intro zero
    unfold sparsePrologueProtocolSpec at n
    rw [zero] at n
    exact n.val.elim
  let phase : Phase := ⟨bridgeId .sparsePrologue, "bridge.sparse prologue",
    .binary live.sparse.shape.prologueLoss⟩
  have mem : phase ∈ sparseProloguePhases (ScheduleInputs.ofShape shape) := by
    rw [sparseProloguePhases, ite_eq_right nonzero, loss]
    exact List.mem_cons_self
  have entry : phase ∈ ledger shape (ScheduleInputs.ofShape shape) := by
    simp only [ledger, List.mem_append]
    tauto
  refine Eq.trans ?_ (charge_of_mem entry).symm
  change (_ : ℝ≥0∞) = nodeError live.sparse.shape.prologueLoss
  rw [nodeError, fieldSize, field_card_eq_two_pow_128, Nat.cast_pow, Nat.cast_ofNat]
  rfl

end BinaryJoltQed.Piop.Composition.Configured.PrimePrice
