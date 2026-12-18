import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Piop.CubicRounds
import VCVio.OracleComp.Constructions.SampleableType.SchwartzZippel
import BinaryJoltQed.Piop.Straddle.Statements

/-!
# Proofs about the link draws, the straddle link and the hosted link members

The two reductions share the reported targets. A false identity for one family yields a
nonzero polynomial in the joint draw. After the draw, each cycle claim is a quadratic
Sum-check followed by a single message containing the link openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped ENNReal NNReal Interactive.Choreo.ProtocolNotation
open CPoly (CMvPolynomial)
open CompPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound)

attribute [local instance] fieldComparison lawfulFieldComparison

/-! ## The shared link claims -/

/-- Before any variables are fixed, the link product sums the two columns pointwise. -/
private theorem initial_link_claim (n : ℕ) (family : Family) (α : LinkCoefficients)
    (tables : LinkColumn → Fin (2 ^ n) → F128) (target : F128) :
    ((target, FixedPoint.initial n), tables) ∈ (linkSummand n family α).language ![0, 1] n ↔
      ∑ cycle, tables .weight cycle * linkTermTable family α tables cycle = target := by
  erw [Summand.mem_language]
  refine iff_of_eq (congrArg (· = target) (Fintype.sum_equiv finFunctionFinEquiv _ _ ?_))
  intro vertex
  have hGrid : (![0, 1] : Fin 2 → F128) ∘ vertex =
      fun index => ((vertex index : ℕ) : F128) := by
    funext index
    change (![0, 1] : Fin 2 → F128) (vertex index) = _
    generalize vertex index = bit
    fin_cases bit <;> simp
  change (linkResidual family α tables (FixedPoint.initial n)).eval _ = _
  rw [hGrid]
  simp only [linkResidual, restricted, FixedPoint.initial, CMvPolynomial.eval_mul,
    Spartan.eval_restrictTable_boolean, Spartan.columnPoint_nil, CMlPolynomialEval.eval_ofFn_boolean]

/-- The record and cycle sums agree exactly when they share a correct target. -/
theorem linkDraw_feeds_link : LinkDrawFeedsLink := by
  intro config claims data
  refine and_congr_right fun hTargets => forall_congr' fun port => ?_
  refine (initial_link_claim config.logT (config.plan.family port)
    (LinkCoefficients.ofVector (claims.links port).1) (claims.columns data port)
    (claims.targets port)).trans ?_
  rw [hTargets port]
  rfl

/-- The shared link summand preserves partial claims and pending router openings. -/
theorem linkMember_projects : LinkMemberProjects := by
  intro config claims data
  refine ⟨fun _ _ _ _ => Iff.rfl, ?_⟩
  simp only [comparisonLanguage, Set.mem_ofPred_eq, RouterClaims.startComparisons,
    RouterClaims.Pending, Nat.not_lt_zero, ↓reduceDIte]
  exact ⟨fun ⟨⟨quiet, targets, openings⟩, native, comparisons⟩ =>
    ⟨targets, quiet, native, fun port => ⟨openings port, comparisons port⟩⟩,
    fun ⟨targets, quiet, native, ports⟩ =>
      ⟨⟨quiet, targets, fun port => (ports port).1⟩, native, fun port => (ports port).2⟩⟩

/-- Each family retains its target, coefficients and point through the record projection. -/
theorem recordLinks_project : RecordLinksProject := by
  rintro ⟨plan, admitted, widths, oracle, accesses, records, codes, addresses, values⟩ input
  refine ⟨?_, ?_, ?_⟩
  · cases plan <;> intro port <;> change Fin _ at port <;> simp only [Occupancy.readers] at port <;>
      fin_cases port <;> rfl
  · intro family
    simp [LinkInput.recordLink, List.findSome?_eq_none_iff]
  · intro hBoth
    cases hBoth
    exact ⟨rfl, rfl⟩

/-! ## The joint draw -/

/-- For every joint draw, honest targets satisfy both sides of each identity. -/
theorem straddleLinkDraw_complete : StraddleLinkDrawComplete := by
  intro config oracle
  refine Choreo.PerfectlyComplete.completeness ?_ oracle
  rintro ⟨b, data⟩ w hInput obs hObs
  simp only [Choreo.jointRun, straddleLinkDraw, Choreo.withInputOracles,
    Choreo.jointRunAux_challenge, Choreo.jointRunAux_send, Choreo.jointRunAux_finish,
    Choreo.liftUnif_pure, pure_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop] at hObs
  obtain ⟨links, -, rfl⟩ := hObs
  refine ⟨rfl, (linkDraw_feeds_link config
    ⟨b, links, linkTargets config b links data⟩ data).mpr ⟨fun _ => rfl, ?_⟩⟩
  exact fun port => hInput port _ _

/-- The single vector challenge contributes the maximum family loss once. -/
theorem straddleLinkDraw_path_error_le : StraddleLinkDrawPathErrorLe := by
  rintro config otherLoss ⟨links, targets, ⟨⟩⟩
  rw [sum_challengeNodesOn_receiver (h := rfl), sum_challengeNodesOn_sender (h := rfl),
    challengeNodesOn_pure, Finset.sum_empty, add_zero]
  unfold linkDrawRoundError fieldShare
  rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
    ENNReal.coe_natCast, show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128,
    Nat.cast_pow, Nat.cast_ofNat]
  exact ENNReal.div_le_div_right (Nat.cast_le.mpr (le_max_right _ _)) _

section LinkPolynomial

open MvPolynomial

/-- Each coordinate of a joint draw belongs to a port and to one of its two draws. -/
private abbrev LinkCoordinate (config : PortConfig) :=
  (port : config.Port) × (Fin 3 ⊕ Fin (config.width port))

/-- Flattening the dependent vector is a bijection, hence preserves uniform sampling. -/
private def flattenLinks (config : PortConfig) :
    LinkVector config ≃ (LinkCoordinate config → F128) :=
  (Equiv.piCongrRight fun port : config.Port =>
    (Equiv.sumArrowEquivProdArrow (Fin 3) (Fin (config.width port)) F128).symm).trans
    (Equiv.piCurry (fun (port : config.Port) (_ : Fin 3 ⊕ Fin (config.width port)) => F128)).symm

variable {ι : Type} {m n : ℕ}

/-- The three drawn coefficients enter both sides of the identity linearly. -/
private def linearLink (key : Fin 3 → ι) (code address value : F128) : MvPolynomial ι F128 :=
  X (key 0) * C code + X (key 1) * C address + X (key 2) * C value

/-- The link form has total degree at most one even when some source is zero. -/
private theorem linearLink_degree (key : Fin 3 → ι) (code address value : F128) :
    (linearLink key code address value).totalDegree ≤ 1 := by
  have hTerm (i : Fin 3) (v : F128) :
      (X (key i) * C v : MvPolynomial ι F128).totalDegree ≤ 1 :=
    (totalDegree_mul _ _).trans (by simp)
  exact (totalDegree_add _ _).trans (max_le
    ((totalDegree_add _ _).trans (max_le (hTerm 0 code) (hTerm 1 address))) (hTerm 2 value))

/-- The Boolean equality weight as a polynomial in the record coordinates. -/
private def recordBasis (coord : Fin m → ι) (index : Fin (2 ^ m)) : MvPolynomial ι F128 :=
  ∏ i, (1 + X (coord i) + C (bits index i))

/-- There is one affine equality factor for each record coordinate. -/
private theorem recordBasis_degree (coord : Fin m → ι) (index : Fin (2 ^ m)) :
    (recordBasis coord index).totalDegree ≤ m := by
  refine (totalDegree_finsetProd _ _).trans ?_
  calc
    _ ≤ ∑ _i : Fin m, 1 := by
      refine Finset.sum_le_sum fun i _ => (totalDegree_add _ _).trans (max_le ?_ (by simp))
      exact (totalDegree_add _ _).trans (by simp)
    _ = m := by simp

/-- The cycle sum minus the record sum, with all trace words fixed before the draw. -/
private def discrepancy (family : Family) (cycles : Fin (2 ^ n) → LinkCycle)
    (records : Fin (2 ^ m) → Option StraddleRecord) (b : Fin 6 → F128)
    (key : Fin 3 → ι) (coord : Fin m → ι) : MvPolynomial ι F128 :=
  (∑ j, (∑ i, recordBasis coord i * C (match records i with
    | some record => if record.cycle = j.val then (1 : F128) else 0
    | none => 0)) * linearLink key (cycles j).code (lift (cycles j).address b)
        (lift (cycles j).rdPre b + loadIncrement family (lift (cycles j).inc b))) -
  ∑ i, recordBasis coord i * match records i with
    | some record => linearLink key (kindCodeField record.kind)
        (lift (BitVec.ofNat 64 (8 * record.baseWord)) b + lift (BitVec.ofNat 64 record.offset) b)
        (lift (recordValueWord family record) b)
    | none => 0

/-- Each summand uses at most one coefficient and one copy of the record basis. -/
private theorem discrepancy_degree (family : Family) (cycles : Fin (2 ^ n) → LinkCycle)
    (records : Fin (2 ^ m) → Option StraddleRecord) (b : Fin 6 → F128)
    (key : Fin 3 → ι) (coord : Fin m → ι) :
    (discrepancy family cycles records b key coord).totalDegree ≤ m + 1 := by
  unfold discrepancy
  refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
  · refine totalDegree_finsetSum_le fun j _ => (totalDegree_mul _ _).trans
      (Nat.add_le_add ?_ (linearLink_degree _ _ _ _))
    refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, Nat.add_zero]
    exact recordBasis_degree coord i
  · refine totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans
      (Nat.add_le_add (recordBasis_degree coord i) ?_)
    cases records i with
    | none => simp
    | some record => exact linearLink_degree _ _ _ _

/-- Evaluating the polynomial recovers exactly the link equality at the chosen coordinates. -/
private theorem discrepancy_zero (family : Family) (cycles : Fin (2 ^ n) → LinkCycle)
    (records : Fin (2 ^ m) → Option StraddleRecord) (b : Fin 6 → F128)
    (key : Fin 3 → ι) (coord : Fin m → ι) (x : ι → F128) :
    MvPolynomial.eval x (discrepancy family cycles records b key coord) = 0 ↔
      LinkIdentityAt family cycles records (LinkCoefficients.ofVector (x ∘ key)) b (x ∘ coord) := by
  simp only [discrepancy, map_sub, map_sum, map_mul, recordBasis, map_prod, map_add,
    map_one, eval_X, eval_C, sub_eq_zero]
  unfold LinkIdentityAt
  refine iff_of_eq (congrArg₂ Eq ?_ ?_)
  · simp only [recordWeight, Protocol.eq, linearLink, map_add, map_mul, eval_C, eval_X,
      cycleLinkValue, linkValue, LinkCoefficients.ofVector, Function.comp_apply]
    rfl
  · unfold recordLinkSum
    refine Finset.sum_congr rfl fun i _ => ?_
    cases records i <;> simp [linearLink, recordLinkValue, Protocol.eq, LinkCoefficients.ofVector]

end LinkPolynomial

/-- A false family identity supplies one nonzero polynomial on the whole challenge space. -/
private theorem false_link_polynomial (config : PortConfig) (b : Fin 6 → F128)
    (data : config.Oracle.Data) (hFalse : (b, data) ∉ linkDrawInputLanguage config) :
    ∃ p : MvPolynomial (LinkCoordinate config) F128,
      p ≠ 0 ∧ p.totalDegree ≤ linkLoss config ∧
      ∀ links targets, (⟨b, links, targets⟩, data) ∈ linkDrawOutputLanguage config →
        MvPolynomial.eval (flattenLinks config links) p = 0 := by
  classical
  unfold linkDrawInputLanguage at hFalse
  simp only [Set.mem_ofPred_eq, not_forall] at hFalse
  obtain ⟨port, α, point, hFail⟩ := hFalse
  let key : Fin 3 → LinkCoordinate config := fun i => ⟨port, .inl i⟩
  let coord : Fin (config.width port) → LinkCoordinate config := fun i => ⟨port, .inr i⟩
  let family := config.plan.family port
  let cycles := config.cycles data
  let records := (config.trace data).records port
  let p := discrepancy family cycles records b key coord
  have hEval (links : LinkVector config) :
      MvPolynomial.eval (flattenLinks config links) p = 0 ↔
        LinkIdentityAt family cycles records (LinkCoefficients.ofVector (links port).1)
          b (links port).2 :=
    discrepancy_zero family cycles records b key coord (flattenLinks config links)
  have hNonzero : p ≠ 0 := by
    let links : LinkVector config := Function.update (fun _ => (0, 0)) port
      (![α.kind, α.address, α.value], point)
    intro hZero
    have h := (hEval links).mp (by rw [hZero, map_zero])
    unfold links at h
    rw [Function.update_self] at h
    exact hFail h
  refine ⟨p, hNonzero, (discrepancy_degree family cycles records b key coord).trans
    (Finset.le_sup (f := fun i : config.Port => config.width i + 1) (Finset.mem_univ port)), ?_⟩
  intro links targets hOutput
  exact (hEval links).mpr (((linkDraw_feeds_link config ⟨b, links, targets⟩ data).mp hOutput).2 port)

/-- Schwartz–Zippel bounds the chance that a false family survives the joint draw. -/
theorem straddleLinkDraw_round_by_round_sound : StraddleLinkDrawRoundByRoundSound := by
  intro config
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨b, data⟩ hFalse => ?_
  have hPolynomial := false_link_polynomial config b data hFalse
  let p := hPolynomial.choose
  have hSpec := hPolynomial.choose_spec
  letI : SampleableType (LinkVector config) :=
    SampleableType.piOfFintype fun port : config.Port =>
      (Fin 3 → F128) × (Fin (config.width port) → F128)
  let bad := fun x => MvPolynomial.eval x p = 0
  have hBound : Pr{let links ← $ᵗ (LinkVector config)}[bad (flattenLinks config links)] ≤
      fieldShare (linkLoss config) := by
    rw [SampleableType.prEvent_uniformSample_equiv (flattenLinks config) bad, fieldShare,
      ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
      ENNReal.coe_natCast, ENNReal.coe_natCast]
    exact prEvent_eval_eq_zero_univ_le_div p hSpec.1 hSpec.2.1
  refine .oracleChallenge (fun links => bad (flattenLinks config links)) (fun _ => hBound)
    fun links => .messageKeep fun targets => .done fun hGood hAccept => hGood ?_
  have hVerified := (Choreo.oracleVerifier_validAcceptance_iff (straddleLinkDraw config)
    b data ⟨links, targets, ⟨⟩⟩ (linkDrawOutputLanguage config)).mp hAccept
  exact hSpec.2.2 links targets hVerified.2

/-- The draw preserves the attached witness, so extraction needs no auxiliary data. -/
theorem straddleLinkDraw_knowledge_sound : StraddleLinkDrawKnowledgeSound := by
  exact fun config => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (straddleLinkDraw_round_by_round_sound config)

/-! ## Replay of the link vector -/

/-- A successful field draw consumes precisely the entries of the returned vector. -/
private theorem draw_prefix {n : ℕ} {drawn unused : List F128} {values : Vector F128 n}
    (h : (drawF (ε := StageError) n).runReplay drawn = .ok (values, unused)) :
    drawn = values.toList ++ unused := by
  simp only [drawF, FS.runReplay] at h
  split at h <;> [skip; contradiction]
  split at h <;> [skip; contradiction]
  cases h
  simp

/-- Absorbing the reported targets consumes no replay challenges. -/
private theorem absorb_targets (targets drawn : List F128) :
    (absorbValues (ε := StageError) targets).runReplay drawn = .ok ((), drawn) := by
  induction targets with
  | nil => rfl
  | cons target targets ih => exact ih

/-- The dependent tail starts immediately after this port's coefficients and record point. -/
private theorem link_vector_prefix {n : ℕ} {width : Fin n → ℕ}
    {links : (i : Fin n) → (Fin 3 → F128) × (Fin (width i) → F128)}
    {drawn unused : List F128}
    (h : (linkVectorReplay n width).runReplay drawn = .ok (links, unused)) :
    drawn = (List.finRange n).flatMap (fun i =>
      List.ofFn (links i).1 ++ List.ofFn (links i).2) ++ unused := by
  induction n generalizing drawn with
  | zero =>
    cases h
    rfl
  | succ n ih =>
    rw [linkVectorReplay] at h
    obtain ⟨coeff, rest, hCoeff, h⟩ := runReplay_bind_ok h
    obtain ⟨point, tail, hPoint, h⟩ := runReplay_bind_ok h
    obtain ⟨remaining, last, hRemaining, h⟩ := runReplay_bind_ok h
    cases h
    rw [draw_prefix hCoeff, draw_prefix hPoint, ih hRemaining]
    simp only [List.finRange_succ, List.flatMap_cons, List.flatMap_map, List.append_assoc]
    rw [← ofFn_getElem_eq_toList coeff, ← ofFn_getElem_eq_toList point]
    rfl

/-- The replay preserves the family order, the reported targets and the witness. -/
theorem linkDraw_replay_refines : LinkDrawReplayRefines := by
  intro config b data targets drawn claims unused hReplay
  unfold linkDrawReplay at hReplay
  obtain ⟨links, rest, hLinks, hRest⟩ := runReplay_bind_ok hReplay
  obtain ⟨_, last, hAbsorb, hEnd⟩ := runReplay_bind_ok hRest
  rw [absorb_targets] at hAbsorb
  cases hAbsorb
  cases hEnd
  exact ⟨link_vector_prefix hLinks, rfl, rfl, fun _ h => (nomatch h), rfl⟩

/-! ## The quadratic link and its terminal check -/

/-- The multilinear extension commutes with the common linear combination of link columns. -/
private theorem linkTerm_at_point {n : ℕ} (family : Family) (α : LinkCoefficients)
    (point : Fin n → F128) (tables : LinkColumn → Fin (2 ^ n) → F128) :
    tableValue (linkTermTable family α tables) point =
      linkValue family α (tableValue (tables .code) point) (tableValue (tables .address) point)
        (tableValue (tables .rdPre) point) (tableValue (tables .inc) point) := by
  cases family <;>
    simp only [tableValue, CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
      MvPolynomial.MLE'_eval, linkTermTable, linkValue, loadIncrement, add_zero,
      Finset.mul_sum, ← Finset.sum_add_distrib] <;>
    exact Finset.sum_congr rfl fun _ _ => by ring

/-- With no variables left, the product evaluates to the terminal on honest openings. -/
theorem straddleLink_terminal_claim_iff : StraddleLinkTerminalClaimIff := by
  intro logT family α claimedSum point tables
  erw [Summand.mem_language_zero]
  change (linkResidual family α tables point).eval Fin.elim0 = _ ↔ _
  simp only [linkResidual, restricted, CMvPolynomial.eval_mul, Spartan.eval_restrictTable_zero]
  change tableValue (tables .weight) point.point *
    tableValue (linkTermTable family α tables) point.point = claimedSum ↔ _
  rw [linkTerm_at_point]
  cases family <;> rfl

/-- Rust distributes the load's value coefficient over the old destination and increment. -/
private theorem evaluate_link_eq (family : Family) (α : LinkCoefficients) (values : LinkOpenings) :
    evaluateLink (linkTerms family α) values.weight values.source = linkTerminal family α values := by
  cases family <;> simp [evaluateLink, linkTerms, LinkOpenings.source, linkTerminal,
    linkValue, loadIncrement, mul_add, add_assoc]

/-- The single message following the quadratic rounds checks the claimed sum at the fixed point. -/
private def reportLink (n : ℕ) (family : Family) (α : LinkCoefficients) :
    Choreo.OracleScript (F128 × FixedPoint n 0) (columnOracle LinkColumn n)
      (FixedPoint n 0 × LinkWire family) (columnOracle LinkColumn n)
      (openingsProtocolSpec (LinkWire family)) Unit Unit :=
  protocol
    input (s, r), oracles tables
    prover sends wire : LinkWire family := linkWireAt family r tables
    verifier checks "straddle link" : s = linkTerminal family α wire.memberOpenings
    output (r, wire), oracles tables

/-- The last verifier check uses Rust's link terms and returns the reported wire. -/
theorem straddleLink_final_check_matches_rust : StraddleLinkFinalCheckMatchesRust := by
  intro n family α statement tables rounds wire
  have hEval := Choreo.eval_bind
    ((linkSummand n family α).sumcheckWith ![0, 1] quadraticCodec n Unit statement)
    (reportLink n family α) tables rounds ⟨wire, ⟨⟩⟩
  dsimp only
  erw [hEval]
  refine ⟨?_, rfl⟩
  rw [List.forall_mem_append]
  refine and_congr_right fun _ => ?_
  rw [show wire.weight = wire.memberOpenings.weight from rfl, evaluate_link_eq]
  exact ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self), fun h check hMem => by
    obtain rfl := List.mem_singleton.mp hMem
    exact decide_eq_true h⟩

/-- Honest rounds reach a true final claim, so the honest wire passes the last check. -/
theorem straddleLink_complete : StraddleLinkComplete := by
  intro n family α oracle
  have hCodec : quadraticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have hRounds := (linkSummand n family α).sumcheckWith_perfectlyComplete ![0, 1]
    quadraticCodec hCodec n (W := Unit) ⊤ Summand.IsFixInvariant.top
  rw [Summand.relation_top, Summand.relation_top] at hRounds
  refine Choreo.PerfectlyComplete.completeness
    (Choreo.PerfectlyComplete.bind (s₂ := reportLink n family α) hRounds ?_) oracle
  rintro ⟨⟨sum, point⟩, tables⟩ w hClaim obs hObs
  have hTrue := ((straddleLink_terminal_claim_iff n family α sum point tables).mp hClaim).symm
  simp only [Choreo.jointRun, reportLink, Choreo.withInputOracles] at hObs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hObs
  simp only [Choreo.jointRunAux_finish, simulateQ_pure, support_bind, support_pure,
    Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left] at hObs
  subst obs
  refine ⟨?_, rfl⟩
  simp only [Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
    Choreo.VerifierComp.eval_monadPure, List.append_nil, List.all_cons, List.all_nil,
    Bool.and_true, Bool.true_and]
  exact ite_eq_left (decide_eq_true hTrue)

/-- A true output wire cannot repair a false final sum, so only the rounds cost error. -/
theorem straddleLink_round_by_round_sound : StraddleLinkRoundByRoundSound := by
  intro n family α
  have hReport : (Choreo.oracleVerifier (reportLink n family α)).rbrSoundnessUsing
      ((linkSummand n family α).language ![0, 1] 0) (linkOutputLanguage n family)
      ⟨Choreo.uniformDraw (openingsProtocolSpec (LinkWire family))⟩ (fun _ => 0) := by
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
      fun ⟨⟨sum, point⟩, tables⟩ hFalse => ?_
    refine .messageKeep fun wire => .done fun _ hAccept => hFalse ?_
    have hVerified := (Choreo.oracleVerifier_validAcceptance_iff (reportLink n family α)
      (sum, point) tables ⟨wire, ⟨⟩⟩ (linkOutputLanguage n family)).mp hAccept
    apply (straddleLink_terminal_claim_iff n family α sum point tables).mpr
    rw [← show wire = linkWireAt family point tables from hVerified.2]
    exact (of_decide_eq_true (hVerified.1 _ List.mem_cons_self)).symm
  have hComposed := Choreo.rbrSoundnessUsing_bind
    ((linkSummand n family α).sumcheckWith ![0, 1] quadraticCodec n Unit) (reportLink n family α)
    ((linkSummand n family α).sumcheckWith_rbrSoundness ![0, 1] quadraticCodec n) hReport
  refine (Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).2 ?_
  simp only [straddleLinkProtocolSpec, Choreo.uniformDraw_append]
  exact hComposed

/-- The link claims already carry the columns required for knowledge soundness. -/
theorem straddleLink_knowledge_sound : StraddleLinkKnowledgeSound := by
  exact fun n family α => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (straddleLink_round_by_round_sound n family α)

/-- Each quadratic round costs two over the field size and the wire costs zero. -/
theorem straddleLink_path_error_le : StraddleLinkPathErrorLe := by
  intro n family path
  simp only [straddleLinkRoundError, straddleLinkProtocolSpec, sum_challengeNodesOn_combineDraw,
    Finset.sum_const_zero, add_zero]
  refine (quadraticCodec.sum_challengeNodesOn_sumcheckRbrError_le n _).trans_eq ?_
  simp only [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast]
  rw [show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128]
  rw [Nat.cast_pow, Nat.cast_ofNat, ← mul_div_assoc, mul_comm]

/-! ## Replay of the quadratic rounds -/

open private decompress_eq_decode evaluate_coefficients from BinaryJoltQed.Piop.CubicRounds

/-- Compressed rounds follow the executable claim chain, appending challenges in draw order. -/
private theorem link_rounds {n k : ℕ} (family : Family) (α : LinkCoefficients)
    (fixed : FixedPoint n k) (tables : LinkColumn → Fin (2 ^ n) → F128)
    (messages : Fin k → CompressedRound 2) (challenges : Fin k → F128)
    (claims : Fin (k + 1) → F128)
    (hStep : ∀ i : Fin k, claims i.succ =
      Verifier.Sumcheck.eval (Verifier.Sumcheck.decompress (claims i.castSucc) (messages i))
        (challenges i)) :
    let evaluation := ((linkSummand n family α).sumcheckWith ![0, 1] quadraticCodec k Unit
      (claims 0, fixed)).eval tables (compressedRoundTranscript k messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((claims (Fin.last k),
        (⟨fixed.val ++ List.ofFn challenges, by simp [fixed.property]⟩ : FixedPoint n 0)), tables) := by
  induction k with
  | zero =>
    simp only [List.ofFn_zero, List.append_nil]
    exact ⟨fun _ h => (nomatch h), rfl⟩
  | succ k ih =>
    let S := linkSummand n family α
    let first : OracleTranscript quadraticCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := S.roundWith ![0, 1] quadraticCodec k Unit (claims 0, fixed)
    have hDetermines : quadraticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hFirst : ∃ checks : List Choreo.VerifierCheck,
        round.eval tables first = (checks, (Fin.tail claims 0, fixed.append (challenges 0)), tables) ∧
        ∀ check ∈ checks, check.holds = true := by
      refine ⟨_, Prod.ext (S.check_roundWith_of_determines ![0, 1] quadraticCodec
        hDetermines k Unit (claims 0) fixed tables
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_, ?_⟩
      · unfold round first
        erw [Summand.eval_roundWith, Summand.eval_round,
          ← decompress_eq_decode (claims 0) (messages 0), evaluate_coefficients]
        exact congrArg (fun next => ((next, fixed.append (challenges 0)), tables)) (hStep 0).symm
      · intro check hMember
        obtain rfl := List.mem_singleton.mp hMember
        rfl
    obtain ⟨checks, hFirst, hPass⟩ := hFirst
    have hEval := Choreo.eval_bind round (S.sumcheckWith ![0, 1] quadraticCodec k Unit)
      tables first (compressedRoundTranscript k (Fin.tail messages) (Fin.tail challenges))
    rw [hFirst] at hEval
    have hTail := ih (fixed.append (challenges 0)) (Fin.tail messages)
      (Fin.tail challenges) (Fin.tail claims) (fun i => hStep i.succ)
    dsimp only
    erw [hEval]
    refine ⟨List.forall_mem_append.mpr ⟨hPass, hTail.1⟩, hTail.2.trans ?_⟩
    simp only [FixedPoint.append, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- An accepting replay supplies the protocol's final claim, point and unchanged columns. -/
theorem straddleLink_replay_refines : StraddleLinkReplayRefines := by
  intro n family α claim messages nonces wire tables drawn point unused hReplay
  unfold straddleLinkReplay at hReplay
  obtain ⟨⟨finalClaim, draws⟩, rest, hRounds, hEnd⟩ := runReplay_bind_ok hReplay
  have hFinal : finalClaim = evaluateLink (linkTerms family α) wire.weight
      wire.memberOpenings.source := by
    by_contra h
    simp [h, failWith, FS.runReplay_bind, FS.runReplay] at hEnd
  simp [hFinal] at hEnd
  cases hEnd
  have hChain := link_rounds family α (FixedPoint.initial n) tables
    (fun i => messages[i]) (fun i => point[i]) (claimChain claim messages point)
    (claimChain_succ claim messages point)
  rw [claimChain_zero, rounds_claimChain hRounds] at hChain
  simp only [ofFn_getElem_eq_toList, FixedPoint.initial, List.nil_append] at hChain
  have hCheck := straddleLink_final_check_matches_rust n family α
    (claim, FixedPoint.initial n) tables
    (compressedRoundTranscript n (fun i => messages[i]) (fun i => point[i])) wire
  refine ⟨hCheck.1.mpr ⟨hChain.1, ?_⟩, hCheck.2.trans ?_⟩
  · exact (congrArg (fun result => result.1.1) hChain.2).trans hFinal
  · exact congrArg (fun result => ((result.1.2, wire), result.2)) hChain.2

/-! ## Hosted members -/

/-- Equality to the honest wire tests the increment column only for a load. -/
private theorem projected_openings {family : Family} (cells : RouterCells)
    (weight rdPre : F128) (inc : F128) (n : ℕ) (point : FixedPoint n 0)
    (tables : LinkColumn → Fin (2 ^ n) → F128) :
    let atPoint := fun col => tableValue (tables col) point.point
    ((point, ⟨cells, weight, rdPre, fun _ => inc⟩), tables) ∈ linkOutputLanguage n family ↔
      cells.code = atPoint .code ∧ cells.address = atPoint .address ∧
      weight = atPoint .weight ∧ rdPre = atPoint .rdPre ∧
      (family = .load → inc = atPoint .inc) := by
  cases cells
  simp only [linkOutputLanguage, Set.mem_ofPred_eq, linkWireAt, LinkWire.mk.injEq,
    RouterCells.mk.injEq, funext_iff, and_assoc]

/-- Rust's source list on a member computes the terminal on the corresponding wire. -/
private theorem member_terminal (family : Family) (α : LinkCoefficients)
    (cells : RouterCells) (weight rdPre inc : F128) :
    evaluateLink (linkTerms family α) weight
      (LinkOpenings.mk cells.code cells.address weight rdPre inc).source =
    linkTerminal family α (LinkWire.mk (family := family) cells weight rdPre
      (fun _ => inc)).memberOpenings := by
  exact (evaluate_link_eq family α ⟨cells.code, cells.address, weight, rdPre, inc⟩).trans
    (by cases family <;> rfl)

/-- In all four occupancy patterns the native counts and late weights use the same
load-first order, whether or not the verifier reads Advice. -/
theorem straddleWire_reconstructs : StraddleWireReconstructs := by
  intro advice load store values opening targets ports gather
  cases advice <;> cases load <;> cases store <;> constructor <;> rfl

/-- The router shares the cells once and projects the occupied families in load-first order. -/
theorem straddleMembers_project : StraddleMembersProject := by
  intro wire links inc rdPre members hMembers
  unfold straddleMembers at hMembers
  dsimp only at hMembers
  by_cases hShape : (links .load).isSome = (wire.families .load).isSome ∧
      (links .store).isSome = (wire.families .store).isSome ∧
      wire.cells.isSome = ((wire.families .load).isSome || (wire.families .store).isSome)
  case neg => simp [hShape] at hMembers
  rw [ite_eq_left hShape] at hMembers
  rcases hShape with ⟨hLoad, hStore, hCells⟩
  cases hL : wire.families .load
  case' some => cases inc
  all_goals
    cases hA : links .load <;>
      simp only [hL, hA, Option.isSome_some, Option.isSome_none, reduceCtorEq] at hLoad
  all_goals
    cases hS : wire.families .store <;> cases hB : links .store <;>
      simp only [hS, hB, Option.isSome_some, Option.isSome_none, reduceCtorEq] at hStore
  all_goals
    cases hC : wire.cells <;> simp [hC, hL, hS] at hCells
  all_goals
    simp [hC, hL, hS, hA, hB, straddleMember, List.foldlM, Option.bind_eq_bind,
      linkOutputSlots] at hMembers
  all_goals
    subst members
    simp [hC, hL, hS, hA, hB, hostedLinkOutputs, hostedLinkOutputs.loadIncrementSlot]
  all_goals
    try apply And.intro
  all_goals
    first
    | refine ⟨⟨_, _, rdPre, fun _ => 0⟩, rfl, rfl, rfl, member_terminal .store _ _ _ _ 0, ?_⟩
    | refine ⟨⟨_, _, rdPre, fun _ => _⟩, rfl, rfl, rfl, rfl, member_terminal .load _ _ _ _ _, ?_⟩
    simp [projected_openings]

/-! ## Agreement with the decoded row -/

/-- The catalogue assigns distinct nonzero codes to the admissible kinds. -/
private theorem decode_kind {family : Family} {kind : AccessKind}
    (hKind : kind ∈ family.kinds) (actual : Option AccessKind)
    (hCode : (match actual with | some k => kindCodeField k | none => 0) = kindCodeField kind) :
    actual = some kind := by
  have hBits := congrArg BF128Ghash.equivBitVec hCode
  let read := fun bits : BitVec 128 =>
    (none :: (Family.load.kinds ++ Family.store.kinds).map some)[bits.toNat]?.join
  have hRead : read (BitVec.ofNat 128 (kindCode kind)) = some kind := by
    unfold read
    cases family <;> cases kind <;> first
    | decide
    | simp [Family.kinds] at hKind
  cases actual with
  | none =>
    change BF128Ghash.equivBitVec 0 =
      BF128Ghash.equivBitVec (BF128Ghash.equivBitVec.symm _) at hBits
    rw [Equiv.apply_symm_apply] at hBits
    exact (congrArg read hBits).trans hRead
  | some k =>
    have hEqual := BF128Ghash.equivBitVec.symm.injective
      (show kindCodeField k = kindCodeField kind from hCode)
    have hActual : read (BitVec.ofNat 128 (kindCode k)) = some k ∨
        read (BitVec.ofNat 128 (kindCode k)) = none := by
      unfold read
      cases k <;> decide
    rw [hEqual, hRead] at hActual
    exact hActual.elim Eq.symm (fun h => nomatch h)

/-- XOR with the three low offset bits adds them to an aligned address. -/
private theorem address_xor (word offset : ℕ) (hOffset : offset < 8) :
    BitVec.ofNat 64 (8 * word) ^^^ BitVec.ofNat 64 offset =
      BitVec.ofNat 64 (8 * word + offset) := by
  have hNat : (8 * word) ^^^ offset = 8 * word + offset := by
    have hDiv := Nat.xor_div_two_pow (a := 8 * word) (b := offset) (n := 3)
    have hMod := Nat.xor_mod_two_pow (a := 8 * word) (b := offset) (n := 3)
    rw [Nat.div_eq_of_lt hOffset, Nat.xor_zero] at hDiv
    rw [Nat.mul_mod_right, Nat.zero_xor, Nat.mod_eq_of_lt hOffset] at hMod
    omega
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    ← Nat.xor_mod_two_pow, hNat]

/-- Reading all Boolean bit positions separates 64-bit words. -/
private theorem lift_injective {a b : BitVec 64}
    (h : ∀ p : Fin 6 → F128, lift a p = lift b p) : a = b := by
  refine BitVec.eq_of_getLsbD_eq fun i hi => ?_
  specialize h (bits (⟨i, hi⟩ : Fin 64))
  rw [lift_bits, lift_bits] at h
  change (if a.getLsbD i then (1 : F128) else 0) = (if b.getLsbD i then 1 else 0) at h
  cases ha : a.getLsbD i <;> cases hb : b.getLsbD i <;> simp_all

/-- Word lifting turns the XOR of the two link sources into field addition. -/
private theorem lift_bitvec_xor (a b : BitVec 64) (p : Fin 6 → F128) :
    lift (a ^^^ b) p = lift a p + lift b p := by
  exact Exec.lift_xor ⟨a⟩ ⟨b⟩ p

/-- A Boolean record point isolates the unique cycle named by a live record, if in range. -/
private theorem at_live_record {n m : ℕ} {family : Family} {cycles : Fin (2 ^ n) → LinkCycle}
    {records : Fin (2 ^ m) → Option StraddleRecord} (hIdentity : LinkIdentity family cycles records)
    {index : Fin (2 ^ m)} {record : StraddleRecord} (hLive : records index = some record)
    (α : LinkCoefficients) (b : Fin 6 → F128) :
    (∑ j, (if record.cycle = j.val then (1 : F128) else 0) *
      cycleLinkValue family α b (cycles j)) = recordLinkValue family α b record := by
  have h := hIdentity α b (bits index)
  simpa [LinkIdentityAt, recordWeight, recordLinkSum, eq_bits, ite_mul, hLive] using h

/-- Boolean record points and unit coefficients recover the three fields of every live record. -/
theorem straddleLink_identity_agrees : StraddleLinkIdentityAgrees := by
  intro n m family cycles records hKinds hIdentity index record hLive
  have hKind := hKinds index record hLive
  have hAt := at_live_record hIdentity hLive
  have hCycle : record.cycle < 2 ^ n := by
    by_contra hOutside
    have hMiss : ∀ j : Fin (2 ^ n), record.cycle ≠ j.val := fun j => by omega
    have hZero := hAt ⟨1, 0, 0⟩ 0
    simp [hMiss, recordLinkValue] at hZero
    exact nomatch decode_kind hKind none hZero
  let j : Fin (2 ^ n) := ⟨record.cycle, hCycle⟩
  have hValues (α : LinkCoefficients) (b : Fin 6 → F128) :
      cycleLinkValue family α b (cycles j) = recordLinkValue family α b record := by
    have h := hAt α b
    rw [Finset.sum_eq_single j] at h
    · simpa [j] using h
    · intro k _ hNe
      simp [show record.cycle ≠ k.val from fun e => hNe (Fin.ext e.symm)]
    · simp
  refine ⟨hCycle, ?_, ?_, ?_⟩
  · simpa [cycleLinkValue, linkValue, recordLinkValue] using hValues ⟨1, 0, 0⟩ 0
  · have hOffset := (of_decide_eq_true record.straddling).1
    rw [← address_xor _ _ hOffset]
    apply lift_injective
    intro b
    rw [lift_bitvec_xor]
    simpa [cycleLinkValue, linkValue, recordLinkValue] using hValues ⟨0, 1, 0⟩ b
  · apply lift_injective
    intro b
    have hValue := hValues ⟨0, 0, 1⟩ b
    cases family <;> simpa [cycleValueWord, cycleLinkValue, linkValue, recordLinkValue,
      loadIncrement, lift_bitvec_xor] using hValue

/-- The catalogue and address bounds recover the decoded kind, word, offset and value. -/
theorem straddleLink_gives_agreement : StraddleLinkGivesAgreement := by
  intro config family row base parts record hKind hRam hWord hAgree
  have hOffset : record.offset < 8 := (of_decide_eq_true record.straddling).1
  have hAddress := hAgree.address
  have hLow : parts.pos.zeroExtend 64 &&& 7#64 = BitVec.ofNat 64 (parts.pos.toNat % 8) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, BitVec.toNat_setWidth, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
    change (parts.pos.toNat % 2 ^ 64) &&& (2 ^ 3 - 1) = _
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_mod_of_dvd _ (by decide)]
    omega
  have hHigh : parts.ramIndex <<< 3 = BitVec.ofNat 64 (8 * parts.ramIndex.toNat) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq, BitVec.toNat_ofNat, Nat.mul_comm]
  dsimp only [linkCycleOf] at hAddress
  rw [hLow, hHigh, address_xor _ _ (Nat.mod_lt _ (by decide))] at hAddress
  have hNat := congrArg BitVec.toNat hAddress
  simp only [BitVec.toNat_ofNat] at hNat
  rw [Nat.mod_eq_of_lt (show 8 * parts.ramIndex.toNat + parts.pos.toNat % 8 < 2 ^ 64 by omega),
    Nat.mod_eq_of_lt (show 8 * record.baseWord + record.offset < 2 ^ 64 by omega)] at hNat
  refine ⟨decode_kind hKind _ hAgree.code, by omega, by omega, ?_, ?_⟩
  · intro hStore
    cases family with
    | store => exact hAgree.value.symm
    | load =>
      have hLoad : ∀ k ∈ Family.load.kinds, k.isStore = false := by decide
      exact Bool.noConfusion ((hLoad _ hKind).symm.trans hStore)
  · intro hLoad
    cases family with
    | load => exact hAgree.value.symm
    | store =>
      have hStore : ∀ k ∈ Family.store.kinds, k.isStore = true := by decide
      exact Bool.noConfusion ((hStore _ hKind).symm.trans hLoad)

end BinaryJoltQed.Piop.Straddle
