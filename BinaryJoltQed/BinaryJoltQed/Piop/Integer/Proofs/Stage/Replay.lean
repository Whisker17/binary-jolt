import BinaryJoltQed.Piop.Integer.ReplayStatements
import BinaryJoltQed.Piop.Integer.Proofs.Refinement
import BinaryJoltQed.Piop.CubicRounds

/-!
# Proofs of the arithmetic replay statements

These statements compare the draws, checks and outputs of the arithmetic stage and its
interactive protocol.

## Main definitions

The replay and its statements are in `Piop/Integer/Defs/StageReplay.lean` and
`Piop/Integer/ReplayStatements.lean`.

## Main results

* `sampler_replay_exhausted` covers a missing draw on either sampler exit.
* `arithmeticFront_replay_refines` and `absentFront_replay_refines` cover positive and zero M capacity.
* `fullLogicalFront_eval_agrees_ideal` compares the two logical fronts.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction Verifier.Transcript
open Verifier.Stages (runReplay_bind_ok)
open Choreo (VerifierCheck)

/-- A short stream fails at the first incomplete block of sixteen bytes. -/
private theorem rawDraws_exhausted (n : ℕ) (stream : List (Fin 256))
    (short : stream.length < 16 * n) :
    ((List.range n).mapM fun _ => squeezeRawDraw).run stream = .error .exhausted := by
  induction n generalizing stream with
  | zero => simp at short
  | succ n ih =>
    rw [List.range_succ_eq_map, List.mapM_cons]
    simp only [List.mapM_map, Function.comp_def]
    rw [StateT.run_bind]
    by_cases fits : 16 ≤ stream.length
    · let draw := Fin.ofNat (2 ^ 128) (littleEndian (stream.take 16))
      have first : squeezeRawDraw.run stream = pure (draw, stream.drop 16) := by
        simp only [squeezeRawDraw, squeezeBytes, StateT.run_bind, StateT.run_get, pure_bind,
          ite_eq_left fits]
        rfl
      rw [first, pure_bind, StateT.run_bind, ih _ (by rw [List.length_drop]; omega)]
      rfl
    · have first : squeezeRawDraw.run stream = .error .exhausted := by
        simp only [squeezeRawDraw, squeezeBytes, StateT.run_bind, StateT.run_get, pure_bind,
          ite_eq_right fits]
        rfl
      rw [first]
      rfl

/-- Reading the byte stream leaves it available to the sampler's continuation. -/
private theorem run_get {α : Type} (next : List (Fin 256) → Replay α)
    (stream : List (Fin 256)) :
    (get >>= next).run stream = (next stream).run stream := rfl

/-- When the tape asks for a draw past the byte stream, replay reports exhaustion. -/
theorem sampler_replay_exhausted : SamplerReplayExhausted := by
  intro interval work stream tape agrees short
  have tooMany : stream.length <
      16 * (runSampler interval work (rawDrawsOfStream stream)).2.drawsUsed := by
    by_contra! fits
    have same := runSampler_eq_of_prefix interval work (rawDrawsOfStream stream) tape
      (fun i hi => (agrees i (by omega)).symm)
    rw [same] at short
    exact Nat.not_lt_of_ge fits short
  rw [replayPrime, run_get]
  generalize runSampler interval work (rawDrawsOfStream stream) = sample at *
  obtain ⟨result, state⟩ := sample
  dsimp only
  rw [StateT.run_bind, rawDraws_exhausted _ _ tooMany]
  rfl

/-- A vector draw consumes its coordinates in order and preserves the suffix. -/
private theorem drawF_consumes {n : ℕ} {values : Vector F128 n} {stream unused : List F128}
    (drawn : (drawF (ε := ReplayFailure) n).runReplay stream = .ok (values, unused)) :
    stream = List.ofFn (fun i : Fin n => values[i]) ++ unused := by
  rw [ofFn_getElem_eq_toList]
  simp only [drawF, FS.runReplay] at drawn
  split_ifs at drawn; cases drawn
  simp

/-- The zero-dimensional point consumes nothing, and all other points use one vector draw. -/
private theorem vectorPoint_consumes {n : ℕ} {point : Fin n → F128} {stream unused : List F128}
    (drawn : (drawVectorPoint n).runReplay stream = .ok (point, unused)) :
    stream = List.ofFn point ++ unused := by
  cases n with
  | zero => cases drawn; simp
  | succ n =>
    rw [drawVectorPoint] at drawn
    obtain ⟨values, _, draw, returned⟩ := runReplay_bind_ok drawn
    cases returned
    exact drawF_consumes draw

/-- An accepted nonce check leaves the challenge stream untouched.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::draw_point` -/
private theorem after_grind {α : Type} {bits : ℕ} {nonce : Option UInt64}
    {next : Unit → FS ReplayFailure α} {stream unused : List F128} {result : α}
    (accepted : (checkGrind bits nonce >>= next).runReplay stream = .ok (result, unused)) :
    (next ()).runReplay stream = .ok (result, unused) := by
  obtain ⟨_, _, grind, tail⟩ := runReplay_bind_ok accepted
  simp only [checkGrind, FS.runReplay] at grind
  split at grind <;> cases grind
  exact tail

/-- A nonempty point first checks the nonce. Neither check consumes a field draw. -/
private theorem exponentPoint_consumes {n : ℕ} {point : Fin n → F128}
    {nonce : Option UInt64} {stream unused : List F128}
    (drawn : (drawExponentPoint n nonce).runReplay stream = .ok (point, unused)) :
    stream = List.ofFn point ++ unused := by
  simp only [drawExponentPoint] at drawn
  split at drawn
  case isFalse => cases drawn
  split at drawn
  · exact vectorPoint_consumes (after_grind drawn)
  · exact vectorPoint_consumes drawn

/-- Each round consumes one coordinate after absorbing its coefficients and checking its nonce.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_round` -/
private theorem layerRounds_consumes {n : ℕ} {point : Fin n → F128}
    {coefficients : Fin n → Fin 4 → F128} {stream unused : List F128}
    {nonces : Fin n → Option UInt64}
    (drawn : (drawLayerRounds n coefficients nonces).runReplay stream = .ok (point, unused)) :
    stream = List.ofFn point ++ unused := by
  induction n generalizing stream with
  | zero => cases drawn; simp
  | succ n ih =>
    rw [drawLayerRounds] at drawn
    split at drawn
    case isFalse => cases drawn
    obtain ⟨_, _, absorb, drawn⟩ := runReplay_bind_ok drawn
    cases absorb
    have drawn := after_grind drawn
    obtain ⟨_, _, first, drawn⟩ := runReplay_bind_ok drawn
    cases stream with
    | nil => cases first
    | cons head tail =>
      cases first
      obtain ⟨_, _, remaining, returned⟩ := runReplay_bind_ok drawn
      cases returned
      rw [List.ofFn_cons, List.cons_append, ← ih remaining]
      rfl

open Sumcheck Sumcheck.Impl.Representation

attribute [local instance] Hosted.fieldComparison Hosted.lawfulFieldComparison

/-- The omitted constant coefficient gives exactly the replay's next claim. -/
private theorem eval_decoded (claim parent : F128) (coefficients : Fin 4 → F128) (draw : F128) :
    evaluate F128 4 (layerCodec.decode (Rule.gruen parent) claim coefficients) draw =
      nextLayerClaim claim parent coefficients draw := by
  rw [evaluate_eq_sum_coeff, Fin.sum_univ_succ]
  erw [Fin.val_zero, pow_zero, mul_one,
    Codec.omitCoeff_zero_decode_gruen_coeff_zero parent claim coefficients, nextLayerClaim]
  refine congrArg (fun value : F128 => claim - parent * (∑ i, coefficients i) + value) ?_
  refine Finset.sum_congr rfl fun i _ => ?_
  have sent := Codec.omitCoeff_decode_coeff_succAbove (0 : Fin 5) (Rule.gruen parent)
    claim coefficients i
  rw [Fin.succAbove_zero] at sent
  erw [sent, Fin.val_succ]

/-- The weighted rounds check the reconstructed coefficient, record each draw in
order and update the claim by the replay fold. -/
private theorem eval_layer_rounds (B : OracleBundle) (data : B.Data) {n : ℕ}
    (state : (layerSummand B).Stmt n) (claim : F128) (parent : Fin n → F128)
    (messages : Fin n → Fin 4 → F128) (draws : Fin n → F128) :
    ∃ final : (layerSummand B).eqFactored.Stmt 0,
      ((layerSummand B).eqFactored.sumcheckWith layerCodec n Unit (claim, state, parent)).eval
        data (layerRoundTranscript n messages draws) =
        (List.replicate n (⟨"sum", true⟩ : VerifierCheck),
          ((List.finRange n).foldl (fun value i =>
            nextLayerClaim value (parent i) (messages i) (draws i)) claim, final), data) ∧
      final.1.2 = state.2 ++ List.ofFn draws := by
  induction n generalizing claim with
  | zero => exact ⟨(state, parent), rfl, by simp⟩
  | succ n ih =>
    let member := layerSummand B
    let tail := layerRoundTranscript n (Fin.tail messages) (Fin.tail draws)
    have step := Choreo.eval_bind (member.eqFactored.roundWith layerCodec n Unit (claim, state, parent))
      (member.eqFactored.sumcheckWith layerCodec n Unit) data ⟨messages 0, draws 0, ⟨⟩⟩ tail
    have check := member.eqFactored_omitCoeff_zero_determines (state, parent) claim (messages 0)
    erw [member.eqFactored.rule_apply (state, parent)] at check
    erw [WeightedSummand.eval_roundWith, decide_eq_true check] at step
    have fixed : (member.eqFactored.fixOracle (k := n) (draws 0)).f data = data := rfl
    erw [member.rule_eqFactored, eval_decoded, member.eqFactored_fixStmt, fixed] at step
    obtain ⟨final, evaluated, recorded⟩ := ih (member.fixStmt (draws 0) state)
      (nextLayerClaim claim (parent 0) (messages 0) (draws 0))
      (Fin.tail parent) (Fin.tail messages) (Fin.tail draws)
    refine ⟨final, ?_, ?_⟩
    · rw [List.finRange_succ, List.foldl_cons, List.foldl_map]
      refine step.trans ?_
      dsimp only [member, tail]
      erw [evaluated, List.replicate_succ]
      rfl
    · rw [recorded, List.ofFn_succ]
      change (state.2 ++ [draws 0]) ++ _ = _
      rw [List.append_assoc]
      rfl

variable {system : IntegerSystem} {levels : ExponentSchedule system.logBits}
  {sources : LogicalSources system.logBits}

/-- The interactive rounds compute the replay fold before checking the four children. -/
private theorem eval_layer {prime : ℕ} (point : Fin system.logBits → ZMod prime)
    (data : (logicalOracles system levels).Data) {layer : ℕ} (state : LayerState levels layer)
    (messages : LayerMessages levels layer) (draws : LayerDraws levels layer)
    (product : (List.finRange (levels.parentVars layer)).foldl (fun value round =>
      nextLayerClaim value (state.point round) (messages.coefficients round) (draws.rounds round))
        state.claim = ∏ child, messages.children child) :
    (IntegerStage.logicalLayer system levels point layer state).eval data
      (layerTranscript levels layer messages draws) =
      (List.replicate (levels.parentVars layer) (⟨"sum", true⟩ : VerifierCheck) ++
        [⟨"layer product", true⟩], ⟨levels.childPoint layer draws.rounds draws.selector,
        ∑ child : Fin 4, cubeWeight draws.selector child * messages.children child⟩, data) := by
  let B := logicalOracles system levels
  let initial := fun d : B.Data => layerProduct levels point (levels.logicalBits d.1 d.2) layer
  obtain ⟨final, evaluated, recorded⟩ := eval_layer_rounds B data (initial, [])
    state.claim state.point messages.coefficients draws.rounds
  have same : Hosted.pointOfChallenges (levels.parentVars layer) final.1.2 = draws.rounds := by
    funext i
    rw [recorded, List.nil_append]
    simp [Hosted.pointOfChallenges, List.getD, i.isLt]
  dsimp only [IntegerStage.logicalLayer, layerTranscript]
  erw [Choreo.eval_bind]
  dsimp only [layerRounds]
  erw [Choreo.eval_mapStmt, evaluated]
  dsimp only [Choreo.withInputOracles]
  erw [same, Choreo.eval, Choreo.eval_check, decide_eq_true product]
  rfl

/-- Absorbing a message has no effect on the replay stream. -/
private theorem replay_absorb {α : Type} (message : Msg) (next : Unit → FS ReplayFailure α)
    (stream : List F128) :
    (absorbMsg message >>= next).runReplay stream = (next ()).runReplay stream := rfl

/-- A conditional absorption leaves the same continuation in either branch. -/
private theorem replay_optional_absorb {α : Type} (condition : Prop) [Decidable condition]
    (message : Msg) (next : FS ReplayFailure α) (stream : List F128) :
    (if condition then absorbMsg message >>= fun _ => next else next).runReplay stream =
      next.runReplay stream := by
  split <;> rfl

/-- The accepted layers consume their rounds and selectors and pass the final state to the tail.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
private theorem replay_layers {prime : ℕ} (point : Fin system.logBits → ZMod prime)
    (data : (logicalOracles system levels).Data) {initial : LayerState levels 0} {n : ℕ}
    {messages : (i : Fin n) → LayerMessages levels i}
    {draws : (i : Fin n) → LayerDraws levels i} {finalState : LayerState levels n}
    {stream unused : List F128}
    (accepted : (replayLayers levels initial n messages).runReplay stream =
      .ok ((draws, finalState), unused)) :
    stream = (List.finRange n).flatMap (fun i =>
      List.ofFn (draws i).rounds ++ List.ofFn (draws i).selector) ++ unused ∧
    ∃ checks : List VerifierCheck, (∀ check ∈ checks, check.holds = true) ∧
    ∀ {A : Type} {q : OracleProtocolSpec} (tail : Choreo.OracleScript (LayerState levels n)
        (logicalOracles system levels) A (logicalOracles system levels) q)
        (tr : OracleTranscript q),
      (Choreo.repeatUp (T := LayerState levels) (B := fun _ => logicalOracles system levels)
        (W := fun _ => Unit) (p := layerProtocolSpec levels) n
        (fun i => IntegerStage.logicalLayer system levels point i) tail initial).eval data
        (repeatTranscript (layerProtocolSpec levels) n
          (fun i => layerTranscript levels i (messages i) (draws i)) tr) =
        let result := (tail finalState).eval data tr
        (checks ++ result.1, result.2) := by
  induction n generalizing unused with
  | zero =>
    cases accepted
    exact ⟨rfl, [], by simp, fun _ _ => rfl⟩
  | succ n ih =>
    rw [replayLayers] at accepted
    obtain ⟨⟨previous, state⟩, rest, earlier, accepted⟩ := runReplay_bind_ok accepted
    obtain ⟨consumed, checks, valid, evaluated⟩ := ih earlier
    obtain ⟨rounds, afterRounds, drawn, accepted⟩ := runReplay_bind_ok accepted
    rw [replay_absorb] at accepted
    split_ifs at accepted <;> try cases accepted
    have accepted := after_grind accepted
    obtain ⟨selector, _, selected, returned⟩ := runReplay_bind_ok accepted
    cases returned
    constructor
    · rw [consumed, layerRounds_consumes drawn, drawF_consumes selected, List.finRange_succ_last]
      simp only [List.flatMap_append, List.flatMap_map, Fin.snoc_castSucc,
        List.flatMap_cons, List.flatMap_nil, Fin.snoc_last, List.append_nil, List.append_assoc]
    · refine ⟨checks ++ (List.replicate (levels.parentVars n)
        (⟨"sum", true⟩ : VerifierCheck) ++ [⟨"layer product", true⟩]), ?_, ?_⟩
      · rw [List.forall_mem_append, List.forall_mem_append]
        refine ⟨valid, ⟨?_, by simp⟩⟩
        intro check mem
        rw [(List.mem_replicate.mp mem).2]
      intro A q tail tr
      let last : LayerDraws levels n := ⟨rounds, fun i => selector[i]⟩
      have layer := eval_layer (system := system) point data state (messages (Fin.last n)) last
        (by assumption)
      rw [Choreo.repeatUp_succ, repeatTranscript]
      simp only [Fin.snoc_castSucc, Fin.snoc_last]
      erw [evaluated, Choreo.eval_bind, layer]
      rw [List.append_assoc]

/-- The decoded split preserves any explicit payload and satisfies the sum without drawing. -/
private theorem replay_splits {payload : Option (SplitValues levels sources)}
    {target : F128} {values : SplitValues levels sources} {stream unused : List F128}
    (accepted : (decodeSplits system levels sources payload target).runReplay stream =
      .ok (values, unused)) :
    stream = unused ∧ (∀ sent, payload = some sent → values = sent) ∧
      (∑ piece, values.1 piece) + (∑ level, values.2 level) = target := by
  simp only [decodeSplits] at accepted
  split at accepted
  case isFalse => cases accepted
  cases payload <;> dsimp only at accepted
  all_goals
    split at accepted
    · rename_i sum
      cases accepted
      exact ⟨rfl, by simp, sum⟩
    · cases accepted

/-- With logical sources, binding the replay split constructs exactly the protocol claims. -/
private theorem logical_claims {prime : ℕ} (point : Fin system.logBits → ZMod prime)
    (leaf : Fin (levels.parentVars levels.layerCount) → F128)
    (coefficients : Fin levels.equationCount → F128) (splits : SplitValues levels sources) :
    (logicalBinding sources).claims levels point leaf coefficients splits =
      levels.logicalClaims sources point leaf coefficients splits := by
  simp only [LeafBinding.claims, logicalBinding, ExponentSchedule.logicalClaims, boundPieces,
    List.ofFn_eq_map]

/-- The column or slot point is implicit in dimension zero. -/
theorem eval_pointTranscript {A : Type} {B : OracleBundle} {n : ℕ}
    (x : A) (data : B.Data) (point : Fin n → F128) :
    (drawPoint A B n x).eval data (pointTranscript n point) = ([], point, data) := by
  cases n with
  | zero =>
    rw [show point = Fin.elim0 by funext i; exact Fin.elim0 i]
    rfl
  | succ => rfl

/-- Empty roots and splits have the unique empty value without a message. -/
theorem eval_fieldValuesTranscript {A : Type} {B : OracleBundle} {n : ℕ}
    (x : A) (data : B.Data) (honest : B.Data → Fin n → F128) (values : Fin n → F128) :
    (sendFieldValues A B n honest x).eval data (fieldValuesTranscript n values) =
      ([], values, data) := by
  cases n with
  | zero =>
    rw [show values = Fin.elim0 by funext i; exact Fin.elim0 i]
    rfl
  | succ => rfl

/-- A valid split survives serialization. A single value equals the adjusted target,
so omitting its message loses no information. -/
private theorem split_roundtrip {target : F128} {values : SplitValues levels sources}
    (sum : (∑ piece, values.1 piece) + (∑ level, values.2 level) = target) :
    valuesOfVector levels sources target (splitVector levels sources values) = values := by
  let joined := Fin.append values.1 values.2
  have total : ∑ i, joined i = target := by
    rw [Fin.sum_univ_add]
    simpa only [joined, Fin.append_left, Fin.append_right] using sum
  have entry (i : Fin (sources.pieceCount + levels.nonterminalCount)) :
      (if 1 < sources.pieceCount + levels.nonterminalCount then
        pointAt (splitVector levels sources values) i.val else target) = joined i := by
    by_cases multiple : 1 < sources.pieceCount + levels.nonterminalCount
    · have present : i.val < logicalSplitArity levels sources := by
        simp [logicalSplitArity, multiple]
      simp [multiple, pointAt, present, splitVector, i.isLt, joined]
    · rw [ite_eq_right multiple, ← total, Finset.sum_eq_single i]
      · intro j _ hj
        exact (hj (Fin.ext (by omega))).elim
      · simp
  exact Prod.ext (funext fun i =>
    (entry (i.castAdd levels.nonterminalCount)).trans (Fin.append_left _ _ i))
    (funext fun i => (entry (Fin.natAdd sources.pieceCount i)).trans (Fin.append_right _ _ i))

/-- Successful exponent replay preserves the modular prefix and passes all exponent checks.
The binding determines whether the claim is split on logical bits or the actual record tables.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
theorem replay_bound_exponent (binding : LeafBinding sources)
    (messages : ArithmeticMessages system levels sources)
    (modular : FrontReplay system) (bytes : List (Fin 256))
    (bits : system.Bits) (tables : levels.AuxiliaryTables)
    {stream unused : List F128} {result : ArithmeticReplay system levels sources}
    (accepted : (runExponent system levels sources binding messages modular
      bytes).runReplay stream = .ok (result, unused)) :
    result.modular = modular ∧ result.unusedBytes = bytes ∧
    stream = result.exponent.toList ++ unused ∧
    (∀ sent, messages.splits = some sent → result.splits = sent) ∧
    let evaluation := (IntegerStage.bindRecordLeaves system levels binding modular.output).eval
      (bits, tables)
      (exponentTranscript system levels sources messages result.exponent result.splits tables).2
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = ⟨modular.output, result.leaf, result.exponent.coefficients, result.splits⟩ ∧
      evaluation.2.2 = (bits, tables) ∧
      binding.claims levels modular.output.point result.leaf result.exponent.coefficients
        result.splits = result.output := by
  simp only [runExponent] at accepted
  split at accepted
  case isFalse => cases accepted
  rename_i admitted
  split at accepted
  case isFalse => cases accepted
  rename_i terminal
  rw [replay_absorb] at accepted
  obtain ⟨columns, rest, columnDraw, accepted⟩ := runReplay_bind_ok accepted
  simp only [replay_optional_absorb] at accepted
  obtain ⟨slots, afterSlots, slotDraw, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨⟨layers, leaf⟩, afterLayers, layerDraw, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨layerPrefix, checks, valid, layerEval⟩ :=
    replay_layers (system := system) modular.output.point (bits, tables) layerDraw
  rw [replay_absorb] at accepted
  split at accepted
  case isFalse => cases accepted
  rename_i leafCheck
  obtain ⟨coefficients, afterCoefficients, coefficientDraw, accepted⟩ := runReplay_bind_ok accepted
  obtain ⟨splits, _, decoded, returned⟩ := runReplay_bind_ok accepted
  cases returned
  obtain ⟨suffix, payload, splitSum⟩ := replay_splits decoded
  have restored := split_roundtrip (system := system) (levels := levels) (sources := sources) splitSum
  refine ⟨rfl, rfl, ?_, payload, ?_⟩
  · simp only [ExponentDraws.toList, exponentPoint_consumes columnDraw, exponentPoint_consumes slotDraw,
      layerPrefix, vectorPoint_consumes coefficientDraw, suffix, List.append_assoc]
  · dsimp only [IntegerStage.bindRecordLeaves, exponentTranscript, Choreo.withInputOracles]
    erw [Choreo.eval_bind (IntegerStage.logicalTerminalCheck system levels modular.output)
      _ (bits, tables) ⟨messages.partials, ⟨⟩⟩]
    simp only [IntegerStage.logicalTerminalCheck, Choreo.eval,
      Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
      Choreo.VerifierComp.eval_monadPure, OracleMap.id, OracleMap.weaken]
    erw [Choreo.eval_bind, eval_pointTranscript]
    dsimp only
    erw [Choreo.eval_bind, eval_fieldValuesTranscript]
    dsimp only
    erw [Choreo.eval_bind, eval_pointTranscript]
    dsimp only
    erw [layerEval]
    dsimp only [Choreo.withInputOracles, IntegerStage.recordSplits, Choreo.eval, Choreo.eval_check]
    erw [Choreo.eval_bind, eval_fieldValuesTranscript]
    simp only [Choreo.eval, restored,
      Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
      Choreo.VerifierComp.eval_monadPure, List.nil_append, List.forall_mem_cons,
      List.forall_mem_append, decide_eq_true_eq, admitted, terminal, leafCheck, splitSum]
    simp
    exact ⟨valid, rfl⟩

/-- An accepting replay returns the same pending claims as the complete interactive front.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem arithmeticFront_replay_refines : ArithmeticFrontReplayRefines := by
  intro reserved front system levels sources source messages bytes challenges
    unused result padding bits tables accepted
  simp only [runArithmeticFront, runBoundFront] at accepted
  split at accepted
  case h_2 => cases accepted
  rename_i record present
  split at accepted
  case isFalse => cases accepted
  rename_i commitment
  split at accepted
  case h_1 => cases accepted
  rename_i pair replay
  obtain ⟨modular, rest⟩ := pair
  obtain ⟨encoded, passed, query, oracles⟩ :=
    bitzFront_replay_refines system source messages.modular bytes rest modular padding bits replay
  obtain ⟨sameModular, sameBytes, consumed, payload, checks, split, preserved, output⟩ :=
    replay_bound_exponent (logicalBinding sources) messages modular rest bits tables accepted
  subst modular rest
  refine ⟨by rw [present, Option.map_some, commitment], encoded, consumed, payload, ?_⟩
  dsimp only [fullLogicalFront, arithmeticTranscript]
  erw [Choreo.eval_bind]
  simp only [query, oracles, List.forall_mem_append]
  dsimp only [logicalFront, logicalArgument]
  erw [Choreo.eval.eq_4, Choreo.eval_mapBundle, Choreo.eval_mapStmt]
  rw [logical_claims (system := system)] at output
  refine ⟨⟨passed, checks⟩, ?_, preserved⟩
  erw [split]
  exact output

/-- With no reserved M records, neither verifier consumes a challenge.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
theorem absentFront_replay_refines : AbsentFrontReplayRefines := by
  intro reserved front challenges Stage bundle stage tables empty
  rw [runAbsentFront, arithmeticFront_present_iff_reserved reserved front, empty]
  exact ⟨rfl, rfl⟩

/-- When the sampler returns an allowed prime, the logical fronts agree. -/
theorem fullLogicalFront_eval_agrees_ideal : FullLogicalFrontEvalAgreesIdeal := by
  intro system levels sources interval work draws prime sampled bits modular exponent
  obtain ⟨sameInput, sameChecks⟩ :=
    bitzFront_eval_agrees_ideal system interval work draws prime sampled bits modular
  dsimp only [fullLogicalFront, idealFullLogicalFront]
  erw [Choreo.eval_bind, Choreo.eval_bind (idealBitzFront system interval ())]
  simp only [sameInput, List.forall_mem_append, sameChecks, iff_self, and_self]

end BinaryJoltQed.Piop.Integer
