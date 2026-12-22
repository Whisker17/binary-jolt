import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PricesPrefix

/-!
# First failing check in the cycle batch

The evaluator returns checks in order, including checks after a failure.
The length of the initial run of passing checks locates the first failure.
We read the challenge counts from the two transcript paths at the bind
between the checked batch and the crossing draws. These are assigned ledger
charges. Evaluation on a complete transcript does not measure random tape
consumption by a short-circuiting implementation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Sumcheck CoreDefinitions
open Verifier Verifier.Transcript Router.Cycles Integer.Bridge Ledger Ledger.Epoch1
open Choreo (VerifierCheck)
open Reduce.Cycles (TableView)

private theorem round_checks (s : Summand F128 5) (n : ℕ) (input : F128 × s.Stmt n)
    (data : (s.Oracle n).Data) (tr : OracleTranscript (quinticCodec.sumcheckProtocolSpec n)) :
    ((s.sumcheckWith ![0, 1] quinticCodec n Unit input).eval data tr).1 =
      List.replicate n (⟨"sum", true⟩ : VerifierCheck) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨claim, stmt⟩ := input
    obtain ⟨msg, r, rest⟩ := tr
    have determines : quinticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr
        (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have step := Choreo.eval_bind (s.roundWith ![0, 1] quinticCodec n Unit (claim, stmt))
      (s.sumcheckWith ![0, 1] quinticCodec n Unit) data ⟨msg, r, ⟨⟩⟩ rest
    refine (congrArg Prod.fst step).trans ?_
    dsimp only
    erw [s.check_roundWith_of_determines ![0, 1] quinticCodec determines n Unit
      claim stmt data msg r, ih, List.replicate_succ, List.singleton_append]

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} {shape : ReplayShape}

set_option maxHeartbeats 600000 in
private theorem core_checks {B : OracleBundle} {S : Type} (batch : MemberBatch admitted B S)
    (lead : Fin batch.count) (stmt : S) (data : B.Data)
    (tr : OracleTranscript (configuredCoreSpec admitted.logT batch.count batch.Opening)) :
    ∃ terminal : Bool, ((checkedCore admitted batch lead true true stmt).eval data tr).1 =
      List.replicate admitted.logT (⟨"sum", true⟩ : VerifierCheck) ++
        [⟨"ProofShape: bigint coverage tail", true⟩,
         ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
         ⟨"router cycles", terminal⟩] := by
  let tail := fun _ : Path (quinticCodec.sumcheckProtocolSpec admitted.logT) =>
    OracleProtocolSpec.message batch.Opening fun _ => OracleProtocolSpec.done
  let rest := fun _ : Path (Batching.combineClaimsProtocolSpec (Fin batch.count → F128)) =>
    FreeM.append (quinticCodec.sumcheckProtocolSpec admitted.logT) tail
  rw [← Generic.Transcript.append_split _ rest tr]
  generalize Generic.Transcript.split _ rest tr = parts
  rcases parts with ⟨⟨weights, ⟨⟩⟩, body⟩
  rw [← Generic.Transcript.append_split _ tail body]
  generalize Generic.Transcript.split _ tail body = parts
  rcases parts with ⟨rounds, opening, ⟨⟩⟩
  unfold checkedCore
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_bind, Choreo.eval_mapBundle]
  dsimp only
  erw [round_checks, List.nil_append]
  exact ⟨_, rfl⟩

private theorem protocol_checks {S : Type} {phase : Option LinkPhase}
    (native : NativeConfiguration admitted oracles S phase) (stmt : S)
    (data : oracles.bundle.Data) (tr : OracleTranscript (configuredProtocolSpec admitted.logT
      phase (native.batch.withHosted admitted none).count
        (native.batch.withHosted admitted none).Opening)) :
    ∃ terminal : Bool,
      ((checkedProtocol admitted true true phase native none stmt).eval data tr).1 =
        List.replicate admitted.logT (⟨"sum", true⟩ : VerifierCheck) ++
          [⟨"ProofShape: bigint coverage tail", true⟩,
           ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
           ⟨"router cycles", terminal⟩] := by
  cases phase with
  | none =>
    exact core_checks (native.batch.withHosted admitted none)
      (native.batch.firstRouter admitted none) stmt data tr
  | some phase =>
    let tail := fun _ : Path (linkPhaseSpec phase) =>
      configuredCoreSpec admitted.logT (native.batch.withHosted admitted none).count
        (native.batch.withHosted admitted none).Opening
    rw [checkedProtocol, ← Generic.Transcript.append_split _ tail tr]
    dsimp only [Choreo.withInputOracles]
    generalize Generic.Transcript.split _ tail tr = parts
    rcases parts with ⟨⟨draws, targets, ⟨⟩⟩, body⟩
    erw [Choreo.eval_bind]
    exact core_checks (native.batch.withHosted admitted none)
      (native.batch.firstRouter admitted none) (LinkedInput.mk stmt draws targets) data body

private theorem bind_coverage {O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base O) O Unit Unit X p}
    {next : X → Choreo .oracle (.base O) O Unit Unit Y q}
    {data : O.Data} {tr : OracleTranscript (FreeM.append p fun _ => q)}
    (last : ∀ x d t, ∃ b : Bool, ((next x).eval d t).1 =
      [⟨"router.cycles: advice coverage without M", b⟩]) :
    let batch := (Generic.Transcript.split p (fun _ => q) tr).1
    ∃ b : Bool, ((first.bind next).eval data tr).1 =
      (first.eval data batch).1 ++ [⟨"router.cycles: advice coverage without M", b⟩] := by
  intro batch
  let result := first.eval data batch
  obtain ⟨b, eq⟩ := last result.2.1 result.2.2 (Generic.Transcript.split p (fun _ => q) tr).2
  refine ⟨b, ?_⟩
  rw [← Generic.Transcript.append_split p (fun _ => q) tr, Choreo.eval_bind]
  exact congrArg (fun xs => result.1 ++ xs) eq

private theorem no_checks_then {O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    {first : Choreo .oracle (.base O) O Unit Unit X p}
    {next : X → Choreo .oracle (.base O) O Unit Unit Y q}
    {data : O.Data} {tr : OracleTranscript (FreeM.append p fun _ => q)}
    (empty : ∀ t, (first.eval data t).1 = [])
    (last : ∀ x d t, ∃ b : Bool, ((next x).eval d t).1 =
      [⟨"router.cycles: advice coverage without M", b⟩]) :
    ∃ b : Bool, ((first.bind next).eval data tr).1 =
      [⟨"router.cycles: advice coverage without M", b⟩] := by
  obtain ⟨b, eq⟩ := bind_coverage (first := first) (next := next) (data := data) (tr := tr) last
  exact ⟨b, by simpa only [empty, List.nil_append] using eq⟩

private theorem draw_checks (O : OracleBundle) (n : ℕ) (data : O.Data)
    (tr : OracleTranscript (drawSpec n)) : ((drawVector O n ()).eval data tr).1 = [] := by
  cases n with
  | zero => rfl
  | succ n => obtain ⟨_, _⟩ := tr; rfl

private theorem bigint_checks {O : OracleBundle} {P : Type} (prepare : List F128 → F128 → Option P)
    {n : Option ℕ} (empty : n = none) (data : O.Data) (tr : OracleTranscript (bigintSpec n)) :
    ((bigintPrepare O prepare n ()).eval data tr).1 = [] := by
  subst n
  rfl

private theorem product_checks {O : OracleBundle} (present : Bool) (count : ℕ → O.Data → F128)
    {sizes : List ℕ} (empty : sizes = []) (data : O.Data)
    (tr : OracleTranscript (productRoundsSpec sizes)) :
    ((productRounds O present count 0 sizes ()).eval data tr).1 = [] := by
  subst sizes
  rfl

namespace CycleSource

variable (source : CycleSource host placement)

include source in
private theorem after_checks (output : host.Output) (data : oracles.bundle.Data)
    (tr : OracleTranscript host.afterBatchSpec) :
    ∃ b : Bool, ((host.afterBatch output).eval data tr).1 =
      [⟨"router.cycles: advice coverage without M", b⟩] := by
  unfold JoinHost.afterBatch
  refine no_checks_then (first := drawVector oracles.bundle host.families.crossingCount ())
    (draw_checks _ _ _) ?_
  intro betas d t
  refine no_checks_then (first := bigintPrepare oracles.bundle (host.prepareBigint output)
    host.registered.bigintDrawCount ())
    (bigint_checks (O := oracles.bundle) _ source.afterBatch_shape.2 _) ?_
  intro bigint d' t'
  refine no_checks_then (first := productRounds oracles.bundle host.advicePresent
    (fun index tables => (host.honestCounts output tables).getD index 0) 0 host.productShape ())
    (product_checks (O := oracles.bundle) _ _ source.afterBatch_shape.1 _) ?_
  intro outcome tables last
  exact ⟨_, rfl⟩

include source in
private theorem output_checks : host.registered.bigintFits = true ∧ host.membersOpen = true := by
  have big : host.registered.bigint.map Join.Provider.kind = none :=
    host.registered.bigint_kind.trans (congrArg Join.Families.bigintKind source.families)
  have absent : host.registered.bigint = none := by simpa using big
  constructor
  · simp only [Join.Registered.bigintFits, absent]
  · rw [JoinHost.membersOpen, JoinHost.phase, Join.Families.phase, source.families,
      Join.CrossingLinks.phase]
    split <;> rfl

set_option maxHeartbeats 600000 in
include source in
private theorem batch_checks (batch : host.Batch) (stmt : host.Statement)
    (data : oracles.bundle.Data) (tr : OracleTranscript (host.runSpec batch)) :
    ∃ terminal : Bool, ((host.runWith batch stmt).eval data tr).1 =
      ⟨"ProofShape: pending split", host.registered.splits (host.slots stmt)⟩ ::
        (List.replicate admitted.logT (⟨"sum", true⟩ : VerifierCheck) ++
          [⟨"ProofShape: bigint coverage tail", true⟩,
           ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
           ⟨"router cycles", terminal⟩]) := by
  let spec := configuredProtocolSpec admitted.logT host.phase
    (batch.batch.withHosted admitted none).count (batch.batch.withHosted admitted none).Opening
  rw [← Generic.Transcript.append_split spec (fun _ => OracleProtocolSpec.done) tr]
  generalize Generic.Transcript.split spec (fun _ => OracleProtocolSpec.done) tr = parts
  rcases parts with ⟨body, ⟨⟩⟩
  obtain ⟨terminal, checks⟩ := protocol_checks batch.toNativeConfiguration stmt data body
  refine ⟨terminal, ?_⟩
  unfold JoinHost.runWith
  erw [Choreo.eval_check, Choreo.eval_bind]
  dsimp only
  erw [source.output_checks.1, source.output_checks.2, checks]
  have test (b : Bool) : decide (b = true) = b := by cases b <;> rfl
  change (⟨"ProofShape: pending split", decide (host.registered.splits (host.slots stmt) = true)⟩
    : VerifierCheck) :: ((_ : List VerifierCheck) ++ []) = _
  rw [test, List.append_nil]

set_option maxHeartbeats 800000 in
private theorem run_checks (stmt : host.Statement) (data : oracles.bundle.Data)
    (tr : OracleTranscript source.checkedSpec) :
    let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
      (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tr).1
    ∃ coverage : Bool, ((source.run stmt).eval data tr).1 =
      ((host.runWith source.checkedBatch stmt).eval data batch).1 ++
        [⟨"router.cycles: advice coverage without M", coverage⟩] := by
  intro batch
  unfold run
  refine bind_coverage (first := host.runWith source.checkedBatch stmt) ?_
  intro checked d t
  rw [← Generic.Transcript.append_split host.afterBatchSpec (fun _ => OracleProtocolSpec.done) t]
  generalize Generic.Transcript.split host.afterBatchSpec (fun _ => OracleProtocolSpec.done) t = parts
  rcases parts with ⟨post, ⟨⟩⟩
  obtain ⟨b, eq⟩ := source.after_checks ((keyBatch host source.links).toBatch.result checked) d post
  refine ⟨b, ?_⟩
  erw [Choreo.eval_bind]
  exact (List.append_nil _).trans eq

end CycleSource

private theorem skip_rounds (n : ℕ) (tail : List VerifierCheck) :
    let checks := List.replicate n (⟨"sum", true⟩ : VerifierCheck) ++ tail
    (checks.takeWhile VerifierCheck.holds).length =
        (tail.takeWhile VerifierCheck.holds).length + n ∧
      checks.all VerifierCheck.holds = tail.all VerifierCheck.holds := by
  induction n with
  | zero => exact ⟨rfl, rfl⟩
  | succ n ih =>
    simp only [List.replicate_succ, List.cons_append]
    exact ⟨congrArg Nat.succ ih.1, ih.2⟩

private theorem check_positions (n : ℕ) (pending terminal coverage : Bool)
    (batch checks : List VerifierCheck)
    (body : batch = ⟨"ProofShape: pending split", pending⟩ ::
      (List.replicate n (⟨"sum", true⟩ : VerifierCheck) ++
        [⟨"ProofShape: bigint coverage tail", true⟩,
         ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
         ⟨"router cycles", terminal⟩]))
    (post : checks = batch ++ [⟨"router.cycles: advice coverage without M", coverage⟩]) :
    (checks.takeWhile VerifierCheck.holds).length =
        (if pending then (if terminal then (if coverage then n + 5 else n + 4) else n + 3)
         else 0) ∧
      batch.all VerifierCheck.holds = (pending && terminal) := by
  rw [post, body, List.cons_append, List.append_assoc]
  cases pending with
  | false => exact ⟨rfl, rfl⟩
  | true =>
    let outputs : List VerifierCheck :=
      [⟨"ProofShape: bigint coverage tail", true⟩,
       ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
       ⟨"router cycles", terminal⟩]
    constructor
    · refine (congrArg Nat.succ (skip_rounds n
        (outputs ++ [⟨"router.cycles: advice coverage without M", coverage⟩])).1).trans ?_
      rw [Nat.add_comm _ n]
      cases terminal <;> cases coverage <;> rfl
    · exact (skip_rounds n outputs).2.trans (by cases terminal <;> rfl)

private theorem boundary (n index batchCount fullCount : ℕ) (pending terminal coverage passed : Bool)
    (position : index =
      if pending then (if terminal then (if coverage then n + 5 else n + 4) else n + 3) else 0)
    (verdict : passed = (pending && terminal)) :
    (if index = 0 then 0 else if index = n + 3 then batchCount else fullCount) =
      (if pending then (if passed then fullCount else batchCount) else 0) := by
  rw [position, verdict]
  cases pending <;> cases terminal <;> cases coverage <;>
    simp

private theorem selected_batch (pending terminal passed : Bool)
    (batch full : List Ledger.Epoch1.Node) (verdict : passed = (pending && terminal)) :
    (if pending then (if passed then full else batch) else []) =
      (if pending then (if terminal then full else batch) else []) := by
  rw [verdict]
  cases pending <;> rfl

namespace CycleSource

set_option maxHeartbeats 1000000 in
/-- The first false check in the actual evaluation selects the challenge prefix.
A failed split precedes even the optional link. At the terminal check the link,
batching coefficients and all rounds have occurred. Only a successful terminal
reaches the joint crossing vector, even when advice coverage then fails. -/
private
theorem batch_rejection (source : CycleSource host placement) (dims : CycleDimensions host shape)
    (stmt : host.Statement) (data : oracles.bundle.Data) (tr : OracleTranscript source.checkedSpec) :
    let checks := ((source.run stmt).eval data tr).1
    let index := (checks.takeWhile VerifierCheck.holds).length
    let batch := (Generic.Transcript.split (host.runSpec source.checkedBatch)
      (fun _ => FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done) tr).1
    let nodes := challengeNodesOn oracleRoles source.checkedSpec (Generic.Transcript.path tr)
    let stop := if index = 0 then 0 else if index = admitted.logT + 3 then
        (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
      else nodes.card
    let pending := host.registered.splits (host.slots stmt)
    ∃ terminal coverage : Bool,
      checks = ((⟨"ProofShape: pending split", pending⟩ : VerifierCheck) ::
        (List.replicate admitted.logT (⟨"sum", true⟩ : VerifierCheck) ++
          [⟨"ProofShape: bigint coverage tail", true⟩,
           ⟨"router.cycles:ports: a port link needs inc_link and Advice(r_3)", true⟩,
           ⟨"router cycles", terminal⟩])) ++ [⟨"router.cycles: advice coverage without M", coverage⟩] ∧
      index = (if pending then
          (if terminal then (if coverage then admitted.logT + 5 else admitted.logT + 4)
           else admitted.logT + 3)
        else 0) ∧
      (shape.cycleEvents.flatMap Event.nodes).take stop =
        (if pending then
          (if terminal then (checkedCycleEvents shape).flatMap Event.nodes
           else (cycleBatchEvents shape).flatMap Event.nodes)
         else []) ∧
      (∑ c ∈ nodes.filter (fun c => before c < stop ∧ source.checkedPhases c ≠ none),
        (((cycleRows (checkedCycleEvents shape))[before c]?).map
          fun row => row.2.price.error).getD 0) =
        (((shape.cycleEvents.flatMap Event.nodes).take stop).map fun node => node.price.error).sum ∧
      (((shape.cycleEvents.flatMap Event.nodes).take stop).map fun node => node.price.error).sum ≤
        (((checkedCycleEvents shape).flatMap Event.nodes).map fun node => node.price.error).sum := by
  intro checks index batch nodes stop pending
  let body := ((host.runWith source.checkedBatch stmt).eval data batch).1
  obtain ⟨terminal, evaluated⟩ := source.batch_checks source.checkedBatch stmt data batch
  obtain ⟨coverage, post⟩ := source.run_checks stmt data tr
  obtain ⟨position, verdict⟩ :=
    check_positions admitted.logT pending terminal coverage body checks evaluated post
  have cut : stop = (if pending then
      (if body.all VerifierCheck.holds then nodes.card
       else (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card)
    else 0) :=
    boundary admitted.logT index
      (challengeNodesOn oracleRoles (host.runSpec source.checkedBatch) batch.path).card
      nodes.card pending terminal coverage (body.all VerifierCheck.holds) position verdict
  have charged := source.stopping_prefix_error dims stmt data tr
  have price := congrArg
    (fun xs : List Ledger.Epoch1.Node => (xs.map fun node => node.price.error).sum) charged.2.1
  refine ⟨terminal, coverage, post.trans (congrArg (fun xs : List VerifierCheck =>
    xs ++ [⟨"router.cycles: advice coverage without M", coverage⟩]) evaluated), position, ?_, ?_, ?_⟩
  · rw [cut]
    exact charged.2.1.trans (selected_batch pending terminal _ _ _ verdict)
  · rw [cut]
    exact charged.2.2.1.trans price.symm
  · rw [cut]
    exact price.trans_le charged.2.2.2

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
