import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SparseReport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReboundRoutes
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Integer.Proofs.Composition
import BinaryJoltQed.Piop.Integer.Proofs.Single
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Prefix
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Exponent
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostOutput

/-!
# Data carried from the reserved arithmetic prefix

The exponent depth determines the output bundle. On a multilevel wire the
second component is the entire transmitted oracle, including its unused bits.
The sparse and joint reports pass that same bundle to registration.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Hosted
open Integer Integer.Bridge
open Integer.Records (SparsePlan sparseDraw sparseDrawProtocolSpec)
open Straddle (Family)
open private Integer.finish_eval from BinaryJoltQed.Piop.Integer.Proofs.Single
open private cycle_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

namespace IntegerHost

open private CoverageJoin.host_configuration from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin

namespace SparseReport

open private reader from BinaryJoltQed.Piop.Composition.Proofs.Reduction.SparseReport

section Prefix

variable (st : IntegerStage) {s : OracleProtocolSpec}

/-- The message immediately after the modular query, before any exponent checks.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
private def messageAt (start : OracleProtocolSpec)
    (t : OracleTranscript (configuredProtocolSpec st.levels st.sources start)) :
    st.levels.Payload :=
  (Generic.Transcript.split start
    (fun _ => configuredPayloadProtocolSpec st.levels st.sources) t).2.1

private theorem checks_data (one : st.levels.nonterminalCount = 0)
    (x : st.Stage × BitQuery st.plan.system) (d : st.bundle.Data)
    (t : OracleTranscript (logicalArgumentProtocolSpec st.levels st.sources)) :
    ((st.singleChecks one x).eval d t).2.2 = d := by
  unfold IntegerStage.singleChecks
  dsimp only
  rewrite [Choreo.eval_check, StageProof.keep_eval]
  rfl

private theorem finish_data (x : st.Stage × BitQuery st.plan.system) (d : st.bundle.Data)
    (t : OracleTranscript (configuredPayloadProtocolSpec st.levels st.sources)) :
    ((st.finishFront x).eval d t).2.2 = (d, t.1) := by
  obtain ⟨earlier, query⟩ := x
  obtain ⟨payload, rest⟩ := t
  rw [Integer.finish_eval, StageProof.open_eval]

/-- Select the parser along with its dependent wire. Only its two laws mention
the evaluation, so parsing needs neither an input datum nor a successful check. -/
private structure DataLaw {stage : IntegerStage} (r : Reader stage) where
  read : stage.levels.nonterminalCount ≠ 0 → OracleTranscript r.moves.spec → stage.levels.Payload
  original : ∀ (d : stage.bundle.Data) (t : OracleTranscript r.moves.spec),
    r.queries.original.f (r.first.eval d t).2.2 = d
  auxiliary : ∀ (many : stage.levels.nonterminalCount ≠ 0) (d : stage.bundle.Data)
    (t : OracleTranscript r.moves.spec),
    (r.queries.payload many).f (r.first.eval d t).2.2 = read many t

variable [Choreo.HasUniformChallenges s]
    (pre : Script st.bundle st.bundle (st.Stage × BitQuery st.plan.system) s)

private def singleLaw (one : st.levels.nonterminalCount = 0)
    (kept : ∀ (d : st.bundle.Data) (t : OracleTranscript s), (pre.eval d t).2.2 = d) :
    DataLaw (reader (s := st.singleProtocolSpec s) (FrontOracles.single st one)
      (pre.bind (st.singleChecks one))) := by
  refine ⟨fun many => (many one).elim, ?_, fun many => (many one).elim⟩
  intro d t
  change ((pre.bind (st.singleChecks one)).eval d t).2.2 = d
  let q := logicalArgumentProtocolSpec st.levels st.sources
  let cut := Generic.Transcript.split s (fun _ => q) t
  rw [← Generic.Transcript.append_split s (fun _ => q) t, Choreo.eval_bind]
  have same := checks_data st one (pre.eval d cut.1).2.1 (pre.eval d cut.1).2.2 cut.2
  exact same.trans (kept d cut.1)

private def multipleLaw
    (kept : ∀ (d : st.bundle.Data) (t : OracleTranscript s), (pre.eval d t).2.2 = d) :
    DataLaw (reader (s := configuredProtocolSpec st.levels st.sources s)
      (FrontOracles.multiple st) (pre.bind st.finishFront)) := by
  have pair (d : st.bundle.Data)
      (t : OracleTranscript (configuredProtocolSpec st.levels st.sources s)) :
      ((pre.bind st.finishFront).eval d t).2.2 = (d, messageAt st s t) := by
    let q := configuredPayloadProtocolSpec st.levels st.sources
    let cut := Generic.Transcript.split s (fun _ => q) t
    conv_lhs => rw [← Generic.Transcript.append_split s (fun _ => q) t]
    rw [Choreo.eval_bind]
    have same := finish_data st (pre.eval d cut.1).2.1 (pre.eval d cut.1).2.2 cut.2
    exact same.trans (congrArg (fun data => (data, cut.2.1)) (kept d cut.1))
  exact ⟨fun _ => messageAt st s, fun d t => congrArg Prod.fst (pair d t),
    fun _ d t => congrArg Prod.snd (pair d t)⟩

end Prefix

section Selected

variable {input : FrontPacking} {valid : input.ReaderValid} {arithmetic : input.Arithmetic}

local notation "st" => CommittedFront.stage (FrontPacking.front input valid arithmetic)
local notation "R" => selected input valid arithmetic

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
private def selectedLaw : DataLaw R := by
  let ctx := StageProof.context st
  let source := fixedSource arithmetic.plan.rank
  simp only [selected]
  split
  · rename_i one
    cases arithmetic.plan.prime with
    | fixed =>
      exact singleLaw st (ctx.bitzFront source ()) one
        (fun d t => (frontContext_bitzFront_preserves _ ctx source () d t).1)
    | sampled choice =>
      let interval := idealInterval arithmetic.plan.rank choice
      exact singleLaw st (ctx.idealBitzFront interval ()) one
        (fun d t => (frontContext_idealBitzFront_preserves _ ctx interval () d t).1)
  · cases arithmetic.plan.prime with
    | fixed =>
      exact multipleLaw st (ctx.bitzFront source ())
        (fun d t => (frontContext_bitzFront_preserves _ ctx source () d t).1)
    | sampled choice =>
      let interval := idealInterval arithmetic.plan.rank choice
      exact multipleLaw st (ctx.idealBitzFront interval ())
        (fun d t => (frontContext_idealBitzFront_preserves _ ctx interval () d t).1)

/-- Read the auxiliary oracle from the selected fixed or sampled prime wire. -/
def payloadAt (many : (st).levels.nonterminalCount ≠ 0) (t : OracleTranscript (R).moves.spec) :
    (st).levels.Payload :=
  (selectedLaw (input := input) (valid := valid) (arithmetic := arithmetic)).read many t

/-- The original projection is unchanged also when the prefix rejects. -/
theorem first_original (d : (st).bundle.Data) (t : OracleTranscript (R).moves.spec) :
    (R).queries.original.f ((R).first.eval d t).2.2 = d :=
  (selectedLaw (input := input) (valid := valid) (arithmetic := arithmetic)).original d t

/-- The other projection retains even the bits outside the live tables. -/
theorem first_payload (many : (st).levels.nonterminalCount ≠ 0)
    (d : (st).bundle.Data) (t : OracleTranscript (R).moves.spec) :
    ((R).queries.payload many).f ((R).first.eval d t).2.2 =
      payloadAt (input := input) (valid := valid) (arithmetic := arithmetic) many t :=
  (selectedLaw (input := input) (valid := valid) (arithmetic := arithmetic)).auxiliary many d t

end Selected

section Report

variable {B : OracleBundle} {front : CommittedFront} {queries : FrontOracles B front.stage}
    {plan : SparsePlan} (setup : FrontSetup front queries)
    (configuration : setup.bridge.bytecode.configuration =
      setup.placed.frame.registration.configuration)
    (pointer : ℕ → ℕ) (ρ σ : Family → ℕ → ℕ) (seed : B.Data)
    (pinned : front.Pinned plan)

/-- The joint host retains the bundle on which it projected its sparse members. -/
theorem joint_data (prologue : Prologue B) (d : B.Data)
    (t : OracleTranscript (CoverageJoin.outerMoves setup.bridge.logT prologue.batch.shapes).spec) :
    ((CoverageJoin.joint setup prologue).eval d t).2.2 = d := by
  obtain ⟨tau, body⟩ := t
  exact Reduce.Cycles.host_data (routedPart (bundle := B) (jointWitness setup.placed) tau)
    (projectMembers (bundle := B) (extended := prologue.stage.extended)
      prologue.queries.extend prologue.batch.members)
    (Fin.append ![0] prologue.batch.claims) d body

private theorem prepend_eq (xs : List Choreo.VerifierCheck) {u v : ReboundCoverage.Outcome}
    (same : u = v) : (xs ++ u.1, u.2) = (xs ++ v.1, v.2) :=
  congrArg (fun w : ReboundCoverage.Outcome => (xs ++ w.1, w.2)) same

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- The coverage evaluation can use the data from before the sparse draw.
The two transcript casts affect only the wires. -/
theorem afterSplit_data (result : front.stage.Stage × front.stage.Split) (d : B.Data)
    (tr : OracleTranscript (splitMoves setup plan).spec) :
  let cut := Generic.Transcript.split (sparseDrawProtocolSpec plan.shape.drawCount)
    (fun _ => (reportMoves setup plan).spec) tr
  let same := congrArg (fun shape : Integer.Records.SparseShape => sparseDrawProtocolSpec shape.drawCount)
    (pinned_shape pinned result.2)
  let wire := (congrArg (fun w => OracleTranscript w) same).mpr cut.1
  let count := (front.stage.sparseShape result.2).drawCount
  let a := (sparseDraw front.stage.Stage B count result.1).eval d wire
  let x := a.2.1
  let moves := CoverageJoin.outerMoves setup.bridge.logT (sparseWindows plan.shape)
  let parts := Generic.Transcript.split moves.spec (fun _ => (ReboundCoverage.moves setup).spec) cut.2
  let windows := congrArg (fun shapes => (CoverageJoin.outerMoves setup.bridge.logT shapes).spec)
    (prologue_windows pinned queries result.2 x)
  let j := (CoverageJoin.joint setup (Prologue.ofSparse queries result.2 x)).eval a.2.2
    ((congrArg (fun w => OracleTranscript w) windows).mpr parts.1)
  let z := (ReboundCoverage.afterReport setup configuration pointer ρ seed result.2 x j.2.1).eval
    d parts.2
  a.2.2 = d ∧ j.2.2 = d ∧
    (afterSplit setup configuration pointer ρ seed pinned result).eval d tr =
      (a.1 ++ (j.1 ++ z.1), z.2) ∧
    ReboundCoverage.AtReport setup configuration pointer ρ seed result.2 x j.2.1 d parts.2 z := by
  intro cut same wire count a x moves parts windows j z
  have facts := afterSplit_eval setup configuration pointer ρ seed pinned result d tr
  have sparse : a.2.2 = d := congrArg Prod.snd (congrArg Prod.snd facts.1)
  have joint : j.2.2 = d := (joint_data setup (Prologue.ofSparse queries result.2 x) a.2.2
    ((congrArg (fun w => OracleTranscript w) windows).mpr parts.1)).trans sparse
  refine ⟨sparse, joint, facts.2.1.trans ?_,
    ReboundCoverage.afterReport_eval setup configuration pointer ρ seed result.2 x j.2.1 d parts.2⟩
  exact prepend_eq a.1 (prepend_eq j.1 (congrArg (fun data =>
    (ReboundCoverage.afterReport setup configuration pointer ρ seed result.2 x j.2.1).eval
      data parts.2) joint))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem afterSplit_routes (result : front.stage.Stage × front.stage.Split) (d : B.Data)
    (tr : OracleTranscript (splitMoves setup plan).spec) :
    (afterSplit setup configuration pointer ρ seed pinned result).eval d tr =
      (afterSplit setup configuration pointer σ seed pinned result).eval d tr := by
  have left := afterSplit_data setup configuration pointer ρ seed pinned result d tr
  have right := afterSplit_data setup configuration pointer σ seed pinned result d tr
  refine left.2.2.1.trans (Eq.trans ?_ right.2.2.1.symm)
  rw [ReboundCoverage.afterReport_routes setup configuration pointer ρ σ seed]

end Report

section Decoded

open Router.Cycles Protocol

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}
    (front : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (route : Family → ℕ → ℕ) (cert : PointerCertificateView b) (access : FrontAccess front)
    (seed : B.Data) (cov : Coverage b)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- At any decoded cut of the grouped reader the integer continuation receives
the coverage datum. Neither slot nor cycle checks need to pass. -/
theorem through_data (d : B.Data)
    (path : ReboundCoverage.Cut p b.bytecode (CoveredCycles.closing front pointer route cov)
      (CoveredCycles.localTail front).spec) :
    let xs := path.1
    let c := CoveredCycles.closing front pointer route cov
    let slot := (GroupedSlots.slots p b.bytecode c xs).eval d path.2.1
    let m := CoveredCycles.joined front fit pointer route cov xs
    let i := CoveredCycles.integer front fit pointer route cov xs
    let tail := (CoveredCycles.remaining front).spec
    let split := Generic.Transcript.split i.checked.checkedSpec (fun _ => tail)
      (cast (congrArg (fun w => OracleTranscript w)
        (CoveredCycles.schedule front fit pointer route cov xs)) path.2.2)
    let cycle := (i.checked.run slot.2.1).eval slot.2.2 split.1
    let last := ((withInteger m i cert front access cycle.2.1).run tail
      (CoveredCycles.remaining_follows front fit pointer route cov cert access seed xs cycle.2.1)).eval
        d split.2
    slot.2.2 = d ∧ cycle.2.2 = d ∧
      (CoveredCycles.run front fit pointer route cov cert access seed xs slot.2.1).eval
        slot.2.2 path.2.2 = (cycle.1 ++ last.1, last.2) := by
  intro xs c slot m i tail split cycle last
  have slots : slot.2.2 = d := (GroupedSlots.slots_eval p b.bytecode c xs d path.2.1).1
  have kept : cycle.2.2 = d := (cycle_data i.checked slot.2.1 slot.2.2 split.1).trans slots
  have step := CoveredCycles.run_eval front fit pointer route cov cert access seed
    xs slot.2.1 slot.2.2 path.2.2
  exact ⟨slots, kept, step.trans (prepend_eq cycle.1 (congrArg (fun data =>
    ((withInteger m i cert front access cycle.2.1).run tail
      (CoveredCycles.remaining_follows front fit pointer route cov cert access seed xs cycle.2.1)).eval
        data split.2) kept))⟩

end Decoded

section Run

variable {input : FrontPacking} {valid : input.ReaderValid} {arithmetic : input.Arithmetic}
    (host : input.Host valid arithmetic (selected input valid arithmetic).queries)
    (pointer : ℕ → ℕ) (ρ σ : Family → ℕ → ℕ)
    (seed : (selected input valid arithmetic).bundle.Data)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Identify both oracle projections at the actual prefix cut while retaining
the complete ordered evaluation, including the empty-bundle return. -/
theorem run_data (d : (input.front valid arithmetic).stage.bundle.Data)
    (tr : OracleTranscript (moves host).spec) :
    let start := selected input valid arithmetic
    let tail := splitMoves host.setup (input.sparse arithmetic.levels)
    let cut := Generic.Transcript.split start.moves.spec (fun _ => tail.spec) tr
    let q := start.first.eval d cut.1
    let fit := CoverageJoin.host_configuration host
    let pinned := input.pinned valid arithmetic
    let last := (afterSplit host.setup fit pointer ρ seed pinned q.2.1).eval q.2.2 cut.2
    start.queries.original.f q.2.2 = d ∧
      (∀ many, (start.queries.payload many).f q.2.2 =
        payloadAt (input := input) (valid := valid) (arithmetic := arithmetic) many cut.1) ∧
      (run host pointer ρ seed).eval d tr = (q.1 ++ last.1, last.2) ∧
      Evaluated host.setup fit pointer ρ seed pinned q.2.1 q.2.2 cut.2 last := by
  intro start tail cut q fit pinned last
  exact ⟨first_original (input := input) (valid := valid) (arithmetic := arithmetic) d cut.1,
    fun many => first_payload (input := input) (valid := valid) (arithmetic := arithmetic)
      many d cut.1, run_eval host pointer ρ seed d tr⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Changing only the crossing route leaves the entire verifier evaluation
unchanged. Both runs retain the very same M provider and arithmetic wire. -/
theorem run_routes (d : (input.front valid arithmetic).stage.bundle.Data)
    (tr : OracleTranscript (moves host).spec) :
    (run host pointer ρ seed).eval d tr = (run host pointer σ seed).eval d tr := by
  let start := selected input valid arithmetic
  let tail := splitMoves host.setup (input.sparse arithmetic.levels)
  let cut := Generic.Transcript.split start.moves.spec (fun _ => tail.spec) tr
  let q := start.first.eval d cut.1
  have same := afterSplit_routes host.setup (CoverageJoin.host_configuration host)
    pointer ρ σ seed (input.pinned valid arithmetic) q.2.1 q.2.2 cut.2
  exact (run_eval host pointer ρ seed d tr).1.trans
    ((prepend_eq q.1 same).trans (run_eval host pointer σ seed d tr).1.symm)

end Run

end SparseReport
end IntegerHost
end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
