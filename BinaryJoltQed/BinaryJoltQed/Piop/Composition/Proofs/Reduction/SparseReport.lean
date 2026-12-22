import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReboundCoverage

/-!
# The sparse draw and joint report before grouped M registration

Both transcript cuts are fixed before sampling. Only the wires are transported,
so the report still indexes the endpoints, slot input and opening access used
by the continuation. The dimension witness is independent of the running data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Hosted
open Integer Integer.Bridge
open Integer.Records (SparseOutput SparsePlan sparseDraw sparseDrawProtocolSpec)
open Straddle (Family)

namespace IntegerHost

open private CoverageJoin.bind_eval CoverageJoin.host_configuration from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin

namespace SparseReport

variable {B C : OracleBundle} {s t : OracleProtocolSpec}

private theorem aligned_bind_eval {u : OracleProtocolSpec} {X : Type} (same : s = u)
    (first : Script B C X s) (next : X → Script C .empty Unit t)
    (d : B.Data) (tr : OracleTranscript (FreeM.append u fun _ => t)) :
    let cut := Generic.Transcript.split u (fun _ => t) tr
    let q := first.eval d ((congrArg (fun w => OracleTranscript w) same).mpr cut.1)
    let last := (next q.2.1).eval q.2.2 cut.2
    ((CoverageJoin.align same first).bind next).eval d tr = (q.1 ++ last.1, last.2) := by
  have step := CoverageJoin.bind_eval (CoverageJoin.align same first) next d tr
  dsimp only at step
  rw [CoverageJoin.align_eval] at step
  exact step

private theorem ordered (out middle last : ReboundCoverage.Outcome)
    (xs ys : List Choreo.VerifierCheck)
    (first : out = (xs ++ middle.1, middle.2))
    (second : middle = (ys ++ last.1, last.2)) :
    out = (xs ++ (ys ++ last.1), last.2) := by
  rw [first, second]

section Report

variable {front : CommittedFront} {queries : FrontOracles B front.stage}
    {plan : SparsePlan} (setup : FrontSetup front queries)
    (configuration : setup.bridge.bytecode.configuration =
      setup.placed.frame.registration.configuration)
    (pointer : ℕ → ℕ) (route : Family → ℕ → ℕ) (seed : B.Data)
    (pinned : front.Pinned plan)

/-- The joint outer batch followed by coverage, grouped slots and their suffix. -/
def reportMoves (plan : SparsePlan) : Moves :=
  (CoverageJoin.outerMoves setup.bridge.logT (sparseWindows plan.shape)).followedBy
    (ReboundCoverage.moves setup)

/-- The joint batch uses the projected members and claims of this very split. -/
def afterDraw (split : front.stage.Split)
    (x : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount) :
    Script B .empty Unit (reportMoves setup plan).spec :=
  let same := congrArg (fun shapes => (CoverageJoin.outerMoves setup.bridge.logT shapes).spec)
    (prologue_windows pinned queries split x)
  (CoverageJoin.align same (CoverageJoin.joint setup (Prologue.ofSparse queries split x))).bind
    (ReboundCoverage.afterReport setup configuration pointer route seed split x)

/-- At zero width the first block is already done. -/
def splitMoves (plan : SparsePlan) : Moves :=
  (Moves.batch (sparseDrawProtocolSpec plan.shape.drawCount)).followedBy (reportMoves setup plan)

/-- Start on the returned arithmetic stage and exponent split.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def afterSplit (result : front.stage.Stage × front.stage.Split) :
    Script B .empty Unit (splitMoves setup plan).spec :=
  let same := congrArg (fun shape : Integer.Records.SparseShape => sparseDrawProtocolSpec shape.drawCount)
    (pinned_shape pinned result.2)
  let draw := sparseDraw front.stage.Stage B (front.stage.sparseShape result.2).drawCount result.1
  (CoverageJoin.align same draw).bind (afterDraw setup configuration pointer route seed pinned result.2)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Split the actual wire twice. The coverage child receives the joint output,
its returned datum and exactly the unread tail, even on rejecting transcripts. -/
def Evaluated (result : front.stage.Stage × front.stage.Split) (d : B.Data)
    (tr : OracleTranscript (splitMoves setup plan).spec) (out : ReboundCoverage.Outcome) : Prop :=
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
  let z := (ReboundCoverage.afterReport setup configuration pointer route seed result.2 x j.2.1).eval
    j.2.2 parts.2
  a = ([], Integer.Records.updateOutput result.1 count (sparseCoordinates count wire), d) ∧
    out = (a.1 ++ (j.1 ++ z.1), z.2) ∧
    ReboundCoverage.AtReport setup configuration pointer route seed result.2 x j.2.1 j.2.2 parts.2 z

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- No reachability, acceptance or route agreement is required. -/
theorem afterSplit_eval (result : front.stage.Stage × front.stage.Split) (d : B.Data)
    (tr : OracleTranscript (splitMoves setup plan).spec) :
    Evaluated setup configuration pointer route seed pinned result d tr
      ((afterSplit setup configuration pointer route seed pinned result).eval d tr) := by
  unfold Evaluated
  intro cut same wire count a x moves parts windows j z
  let middle := (afterDraw setup configuration pointer route seed pinned result.2 x).eval a.2.2 cut.2
  refine ⟨sparse_eval result.1 d count wire, ordered _ middle z a.1 j.1 ?_ ?_,
    ReboundCoverage.afterReport_eval setup configuration pointer route seed result.2 x j.2.1
      j.2.2 parts.2⟩
  · exact aligned_bind_eval same (sparseDraw front.stage.Stage B count result.1)
      (afterDraw setup configuration pointer route seed pinned result.2) d tr
  · exact aligned_bind_eval windows (CoverageJoin.joint setup (Prologue.ofSparse queries result.2 x))
      (ReboundCoverage.afterReport setup configuration pointer route seed result.2 x) a.2.2 cut.2

end Report

section Arithmetic

/-- Package the output bundle with its projections and the arithmetic reader
that produces it. The payload itself is supplied only by running the reader. -/
structure Reader (stage : IntegerStage) where
  bundle : OracleBundle
  queries : FrontOracles bundle stage
  moves : Moves
  first : Script stage.bundle bundle (stage.Stage × stage.Split) moves.spec

private def reader {stage : IntegerStage} (queries : FrontOracles B stage)
    (first : Script stage.bundle B (stage.Stage × stage.Split) s)
    [Choreo.HasUniformChallenges s] : Reader stage :=
  ⟨B, queries, Moves.batch s, first⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- The nonterminal count controls the auxiliary oracle, even for an idle
reservation. The selected prime plan independently controls the first draw.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def selected (input : FrontPacking) (valid : input.ReaderValid) (arithmetic : input.Arithmetic) :
    Reader (input.front valid arithmetic).stage :=
  let stage := (input.front valid arithmetic).stage
  if one : arithmetic.levels.nonterminalCount = 0 then
    let queries := FrontOracles.single stage one
    match arithmetic.plan.prime with
    | .fixed => reader queries (stage.singleFront one (fixedSource arithmetic.plan.rank) ())
    | .sampled choice => reader queries
        (stage.idealSingleFront one (idealInterval arithmetic.plan.rank choice) ())
  else
    let queries := FrontOracles.multiple stage
    match arithmetic.plan.prime with
    | .fixed => reader queries (stage.bitzFront (fixedSource arithmetic.plan.rank) ())
    | .sampled choice => reader queries
        (stage.idealBitzFront (idealInterval arithmetic.plan.rank choice) ())

variable {input : FrontPacking} {valid : input.ReaderValid} {arithmetic : input.Arithmetic}
    (host : input.Host valid arithmetic (selected input valid arithmetic).queries)
    (pointer : ℕ → ℕ) (route : Family → ℕ → ℕ)
    (seed : (selected input valid arithmetic).bundle.Data)

/-- The whole reserved schedule is fixed before the arithmetic prefix. -/
def moves : Moves :=
  (selected input valid arithmetic).moves.followedBy
    (splitMoves host.setup (input.sparse arithmetic.levels))

/-- Only the selected bundle needs a compatible host. The seed fixes dimensions
and is never substituted for data returned by the arithmetic prefix. -/
def run : Script (input.front valid arithmetic).stage.bundle .empty Unit (moves host).spec :=
  (selected input valid arithmetic).first.bind
    (afterSplit host.setup (CoverageJoin.host_configuration host) pointer route seed
      (input.pinned valid arithmetic))

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Retain the arithmetic checks before the sparse and joint checks and the
entire grouped child, using the split and datum from this transcript. -/
theorem run_eval (d : (input.front valid arithmetic).stage.bundle.Data)
    (tr : OracleTranscript (moves host).spec) :
    let start := selected input valid arithmetic
    let tail := splitMoves host.setup (input.sparse arithmetic.levels)
    let cut := Generic.Transcript.split start.moves.spec (fun _ => tail.spec) tr
    let q := start.first.eval d cut.1
    let fit := CoverageJoin.host_configuration host
    let pinned := input.pinned valid arithmetic
    let last := (afterSplit host.setup fit pointer route seed pinned q.2.1).eval q.2.2 cut.2
    (run host pointer route seed).eval d tr = (q.1 ++ last.1, last.2) ∧
      Evaluated host.setup fit pointer route seed pinned q.2.1 q.2.2 cut.2 last := by
  intro start tail cut q fit pinned last
  exact ⟨CoverageJoin.bind_eval start.first
      (afterSplit host.setup fit pointer route seed pinned) d tr,
    afterSplit_eval host.setup fit pointer route seed pinned q.2.1 q.2.2 cut.2⟩

end Arithmetic

end SparseReport

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
