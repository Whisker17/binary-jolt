import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ConcreteInteger
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Front
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FrontPacking

/-!
# From the reserved arithmetic front to crossing registration

Keep the arithmetic split, sparse draw and joint report of the placed front.
At the rebinding cut use the split crossing reader. Its successful continuation
constructs the M-first slot host. The earlier direct slot continuation is unused.
This is a typed split schedule, with no identification of grouped draws.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Hosted
open Integer Integer.Bridge
open Integer.Records (SparseOutput SparsePlan MLayout sparseDraw sparseDrawProtocolSpec)
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open Choreo (VerifierCheck)
open private readBoth from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private postMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

namespace IntegerHost

open private planned registered_plan integerMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
open private reservedSlots joinedCore enclosingMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger

namespace CoverageJoin

abbrev Route := Family → ℕ → ℕ

/-- One wire for the crossing routes, with agreement on the entire evaluation. -/
structure Joined (B : OracleBundle) (s : OracleProtocolSpec) where
  script : Route → Script B .empty Unit s
  agree : ∀ ρ σ d tr, (script ρ).eval d tr = (script σ).eval d tr

variable {B C : OracleBundle} {s t : OracleProtocolSpec} {X : Type}

private theorem bind_eval (first : Script B C X s) (next : X → Script C .empty Unit t)
    (d : B.Data) (tr : OracleTranscript (FreeM.append s fun _ => t)) :
    let split := Generic.Transcript.split s (fun _ => t) tr
    let q := first.eval d split.1
    let last := (next q.2.1).eval q.2.2 split.2
    (first.bind next).eval d tr = (q.1 ++ last.1, last.2) := by
  intro split q last
  conv_lhs => rw [← Generic.Transcript.append_split s (fun _ => t) tr]
  exact Choreo.eval_bind first next d split.1 split.2

/-- Bind an earlier batch, including a possible change of oracle bundle. -/
def prepend (first : Script B C X s) (next : X → Joined C t) :
    Joined B (FreeM.append s fun _ => t) where
  script ρ := first.bind fun x => (next x).script ρ
  agree ρ σ d tr := by
    let split := Generic.Transcript.split s (fun _ => t) tr
    let q := first.eval d split.1
    exact (bind_eval first (fun x => (next x).script ρ) d tr).trans
      ((congrArg (fun z : List VerifierCheck × Unit × OracleBundle.empty.Data =>
        (q.1 ++ z.1, z.2)) ((next q.2.1).agree ρ σ q.2.2 split.2)).trans
        (bind_eval first (fun x => (next x).script σ) d tr).symm)

/-- The continuation receives the actual return and oracle data even on a
complete transcript whose first batch failed. -/
theorem prepend_eval (first : Script B C X s) (next : X → Joined C t)
    (ρ : Route) (d : B.Data) (tr : OracleTranscript (FreeM.append s fun _ => t)) :
    let split := Generic.Transcript.split s (fun _ => t) tr
    let q := first.eval d split.1
    let last := ((next q.2.1).script ρ).eval q.2.2 split.2
    ((prepend first next).script ρ).eval d tr = (q.1 ++ last.1, last.2) :=
  bind_eval first (fun x => (next x).script ρ) d tr

/-- Transport only the wire. In particular the dependent report is unchanged. -/
def align (same : s = t) (first : Script B C X s) : Script B C X t :=
  (congrArg (Script B C X) same).mp first

theorem align_eval (same : s = t) (first : Script B C X s) (d : B.Data)
    (tr : OracleTranscript t) :
    (align same first).eval d tr = first.eval d ((congrArg (fun w => OracleTranscript w) same).mpr tr) := by
  subst t
  rfl

private theorem aligned_prepend_eval {u : OracleProtocolSpec} (same : s = u)
    (first : Script B C X s) (next : X → Joined C t) (ρ : Route) (d : B.Data)
    (tr : OracleTranscript (FreeM.append u fun _ => t)) :
    let cut := Generic.Transcript.split u (fun _ => t) tr
    let q := first.eval d ((congrArg (fun w => OracleTranscript w) same).mpr cut.1)
    let last := ((next q.2.1).script ρ).eval q.2.2 cut.2
    ((prepend (align same first) next).script ρ).eval d tr = (q.1 ++ last.1, last.2) := by
  subst u
  exact prepend_eval first next ρ d tr

section Registration

variable {b : BridgeView B} {p : Placement (committedTable b)}
    (layout : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (certificate : PointerCertificateView b) (access : FrontAccess layout)

/-- Expose precisely the dimensions of the rebound view that enter the wire. -/
def registrationMoves (a : Admitted) (frame : PlacedHeader) (reservation : Spec.IntegerPlacement)
    (layout : MLayout) (levels : ℕ) (w : RecordWindows) : Moves :=
  let fs := families frame
  let cycles := (joinedCore a.logT fs 5 (w.sources + w.reads + fs.crossingCount)).followedBy
    ((postMoves fs).followedBy .done)
  let tail := (reservedSlots frame).followedBy
    (cycles.followedBy (integerMoves a frame reservation layout levels))
  letI : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  (Moves.batch (coverageProtocolSpec w.logRecords w.endpoints)).followedBy
    (Moves.batch (bothSpec frame tail.spec))

def scheduled (a : Admitted) (frame : PlacedHeader) (reservation : Spec.IntegerPlacement)
    (layout : MLayout) (levels : ℕ) : Moves :=
  registrationMoves a frame reservation layout levels (planned frame reservation layout)

abbrev actualSpec (layout : IntegerLayout p) :=
  FreeM.append (coverageProtocolSpec b.logRecords b.registration.endpointCount)
    fun _ => bothSpec p.frame (enclosingMoves layout 5).spec

set_option maxHeartbeats 600000 in
theorem actual_spec (seed : B.Data) :
    actualSpec layout = (scheduled b.admitted p.frame layout.reservation
      layout.front.stage.plan.layout layout.front.stage.levels.nonterminalCount).spec :=
  congrArg (fun w => (registrationMoves b.admitted p.frame layout.reservation
    layout.front.stage.plan.layout layout.front.stage.levels.nonterminalCount w).spec)
    (registered_plan layout seed)

/-- The continuation at the coverage cut. Its argument fixes the M
prefix. The checked selections determine the remaining gathers. -/
def afterCoverage (seed : B.Data) (ρ : Route) (cov : Coverage b) :
    Script B .empty Unit (bothSpec p.frame (enclosingMoves layout 5).spec) :=
  let src := Placed.fixed p b.bytecode ρ
  both p src (Batches.discard B ()) fun xs =>
    let pieces := parts layout pointer ρ cov xs
    (withM layout pointer fit certificate access src cov xs pieces).run
      (enclosingMoves layout 5).spec
      ((enclosing_integer layout seed).1 fit pointer certificate access ρ cov xs)

/-- The inhabitant is used only in proofs of schedule equalities. -/
def registered (seed : B.Data) (ρ : Route) : Script B .empty Unit (actualSpec layout) :=
  fromCoverage layout pointer fit certificate access (Placed.fixed p b.bytecode ρ)
    (parts layout pointer ρ) (enclosingMoves layout 5).spec
    ((enclosing_integer layout seed).1 fit pointer certificate access ρ)

/-- The only coverage batch ends at the dependent crossing continuation. -/
theorem registered_bind (seed : B.Data) (ρ : Route) :
    registered layout fit pointer certificate access seed ρ =
      (coverageProtocol b b.registration.endpointValues).bind
        (afterCoverage layout fit pointer certificate access seed ρ) := rfl

set_option maxHeartbeats 800000 in
private theorem registered_agree (seed d : B.Data) (ρ σ : Route)
    (tr : OracleTranscript (actualSpec layout)) :
    (registered layout fit pointer certificate access seed ρ).eval d tr =
      (registered layout fit pointer certificate access seed σ).eval d tr := by
  obtain ⟨_, h⟩ := registered_integer layout fit pointer certificate access d
  exact (h tr).2.2.2 ρ σ

set_option maxHeartbeats 1200000 in
/-- The split reader either stops at the offending message or gives the concrete
five-router builder its checked selections and the unread slot wire. The M
provider uses the point, coefficients and values of this very coverage draw.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem registered_eval (seed d : B.Data) (ρ : Route)
    (tr : OracleTranscript (actualSpec layout)) :
    let wire := (enclosingMoves layout 5).spec
    let src := Placed.fixed p b.bytecode ρ
    let split := Generic.Transcript.split (coverageProtocolSpec b.logRecords
      b.registration.endpointCount) (fun _ => bothSpec p.frame wire) tr
    let q := (coverageProtocol b b.registration.endpointValues).eval d split.1
    let cov := q.2.1
    let first := fromM layout pointer cov
    let weights := gatherWeight b.registration b.live cov.membershipPoint cov.coefficients
    let reply := readBoth p.frame wire split.2
    let stop := (Choreo.check "misaligned value identity" false
      (Batches.discard B ())).eval q.2.2 ⟨⟩
    let last := reply.toOption.elim stop fun path =>
      let batch := withM layout pointer fit certificate access src cov path.1
        (parts layout pointer ρ cov path.1)
      (batch.run wire ((enclosing_integer layout seed).1 fit pointer certificate access
        ρ cov path.1)).eval q.2.2 path.2
    (q.1 = [] ∧ q.2.2 = d) ∧
      (∀ xs : Selections p.frame, (register first src xs).gathers =
        mGathers b weights cov.gatherValues pointer ++
          ((xs.load.entry src).toList ++ (xs.store.entry src).toList).flatMap
            (fun c => [c.gather, c.ram])) ∧
      (registered layout fit pointer certificate access seed ρ).eval d tr =
        (q.1 ++ last.1, last.2) := by
  intro wire src split q cov first weights reply stop last
  obtain ⟨_, h⟩ := registered_integer layout fit pointer certificate access d
  exact ⟨(h tr).1, (h tr).2.1 ρ, (h tr).2.2.1 ρ⟩

def onLayout (seed : B.Data) : Joined B (scheduled b.admitted p.frame layout.reservation
    layout.front.stage.plan.layout layout.front.stage.levels.nonterminalCount).spec where
  script ρ := align (actual_spec layout seed) (registered layout fit pointer certificate access seed ρ)
  agree ρ σ d tr := by
    let same := actual_spec layout seed
    let run := registered layout fit pointer certificate access seed
    exact (align_eval same (run ρ) d tr).trans
      ((registered_agree layout fit pointer certificate access seed d ρ σ _).trans
        (align_eval same (run σ) d tr).symm)

end Registration

section Joint

variable {front : CommittedFront} {queries : FrontOracles B front.stage}
    {plan : SparsePlan} (setup : FrontSetup front queries)
    (configuration : setup.bridge.bytecode.configuration =
      setup.placed.frame.registration.configuration)
    (pointer : ℕ → ℕ) (seed : B.Data)
    (split : front.stage.Split)
    (out : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT) (Prologue.ofSparse queries split out).batch.shapes)

def afterOuterMoves : Moves :=
  scheduled setup.bridge.admitted setup.placed.frame setup.reservation
    front.stage.plan.layout front.stage.levels.nonterminalCount

private theorem shape (configuration : setup.bridge.bytecode.configuration =
    setup.placed.frame.registration.configuration) : BridgeShape setup.placed := by
  refine ⟨configuration, setup.load.trans ?_, setup.store.trans ?_⟩
  ·   simp [families, cycleFamilies, crossingLinks]
      cases (portGeometry setup.placed.frame).occupied .load <;> rfl
  ·   simp [families, cycleFamilies, crossingLinks]
      cases (portGeometry setup.placed.frame).occupied .store <;> rfl

include configuration in
/-- Rebinding changes the endpoint vector, retaining the placed reader, the
pointer certificate and access to the original and any auxiliary columns. -/
theorem reboundShape :
    BridgeShape (bridge := (setup.rebind split out output).order.registeredView) setup.placed :=
  let h := shape setup configuration
  ⟨h.configuration, h.load, h.store⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
def afterReport : Joined B (afterOuterMoves setup).spec :=
  let r := setup.rebind split out output
  onLayout r.layout (reboundShape setup configuration split out output)
    pointer r.certificate r.access seed

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Undo only the public dimension transport. The registration script uses the
actual joint endpoint values, and the eventual slot input projects that report. -/
theorem afterReport_eval (ρ : Route) (d : B.Data)
    (tr : OracleTranscript (afterOuterMoves setup).spec) :
    let r := setup.rebind split out output
    let result := (Prologue.ofSparse queries split out).finish (logT := setup.bridge.logT) output
    let fit := reboundShape setup configuration split out output
    let same : actualSpec r.layout = (afterOuterMoves setup).spec := actual_spec r.layout seed
    let wire := (congrArg (fun w => OracleTranscript w) same).mpr tr
    r.order.registeredView.registration.endpointValues = result.endpoints.values ∧
      r.layout.front.slots = slotInput (domain := ⟨setup.bridge.logT⟩)
        (shapes := (Prologue.ofSparse queries split out).batch.shapes) output ∧
      ((afterReport setup configuration pointer seed split out output).script ρ).eval d tr =
        (registered r.layout fit pointer r.certificate r.access seed ρ).eval d wire := by
  intro r result fit same wire
  have report := setup.registered_output split out output
  exact ⟨report.2.1, report.2.2,
    align_eval same (registered r.layout fit pointer r.certificate r.access seed ρ) d tr⟩

def outerMoves (logT : ℕ) (shapes : List MemberShape) : Moves :=
  Moves.batch (OracleProtocolSpec.challenge (Fin (6 + logT) → F128)
    (hostProtocolSpec (outerShape logT) shapes))

/-- The joint script of `fromPrologue` up to its first bind. -/
def joint (sparse : Prologue B) :
    Script B B (HostOutput (outerShape setup.bridge.logT) sparse.batch.shapes)
      (outerMoves setup.bridge.logT sparse.batch.shapes).spec :=
  let members := projectMembers (bundle := B) (extended := sparse.stage.extended)
    sparse.queries.extend sparse.batch.members
  Choreo.challenge (Fin (6 + setup.bridge.logT) → F128) fun tau =>
    hostProtocol (routedPart (bundle := B) (jointWitness setup.placed) tau)
      members (Fin.append ![0] sparse.batch.claims)

def afterDrawMoves (plan : SparsePlan) : Moves :=
  (outerMoves setup.bridge.logT (sparseWindows plan.shape)).followedBy (afterOuterMoves setup)

def afterDraw (pinned : front.Pinned plan) (split : front.stage.Split)
    (out : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount) :
    Joined B (afterDrawMoves setup plan).spec :=
  let same := congrArg (fun shapes => (outerMoves setup.bridge.logT shapes).spec)
    (prologue_windows pinned queries split out)
  prepend (align same (joint setup (Prologue.ofSparse queries split out)))
    (afterReport setup configuration pointer seed split out)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
/-- Split one transcript after the hosted reports. Every check of this joint
batch precedes those of registration on its return, including failed checks. -/
theorem afterDraw_eval (pinned : front.Pinned plan) (split : front.stage.Split)
    (out : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (ρ : Route) (d : B.Data) (tr : OracleTranscript (afterDrawMoves setup plan).spec) :
    let moves := outerMoves setup.bridge.logT (sparseWindows plan.shape)
    let cut := Generic.Transcript.split moves.spec (fun _ => (afterOuterMoves setup).spec) tr
    let same := congrArg (fun shapes => (outerMoves setup.bridge.logT shapes).spec)
      (prologue_windows pinned queries split out)
    let q := (joint setup (Prologue.ofSparse queries split out)).eval d
      ((congrArg (fun w => OracleTranscript w) same).mpr cut.1)
    let last := ((afterReport setup configuration pointer seed split out q.2.1).script ρ).eval
      q.2.2 cut.2
    ((afterDraw setup configuration pointer seed pinned split out).script ρ).eval d tr =
      (q.1 ++ last.1, last.2) := by
  intro moves cut same q last
  exact aligned_prepend_eval same (joint setup (Prologue.ofSparse queries split out))
    (afterReport setup configuration pointer seed split out) ρ d tr

def splitMoves (plan : SparsePlan) : Moves :=
  (Moves.batch (sparseDrawProtocolSpec plan.shape.drawCount)).followedBy (afterDrawMoves setup plan)

/-- One sparse challenge, omitted at zero width, then the single joint batch. -/
def afterSplit (pinned : front.Pinned plan) (result : front.stage.Stage × front.stage.Split) :
    Joined B (splitMoves setup plan).spec :=
  let same := congrArg (fun shape : Integer.Records.SparseShape => sparseDrawProtocolSpec shape.drawCount)
    (pinned_shape pinned result.2)
  let draw := sparseDraw front.stage.Stage B (front.stage.sparseShape result.2).drawCount result.1
  prepend (align same draw) (afterDraw setup configuration pointer seed pinned result.2)

theorem afterSplit_eval (pinned : front.Pinned plan) (result : front.stage.Stage × front.stage.Split)
    (ρ : Route) (d : B.Data) (tr : OracleTranscript (splitMoves setup plan).spec) :
    let cut := Generic.Transcript.split (sparseDrawProtocolSpec plan.shape.drawCount)
      (fun _ => (afterDrawMoves setup plan).spec) tr
    let same := congrArg (fun shape : Integer.Records.SparseShape => sparseDrawProtocolSpec shape.drawCount)
      (pinned_shape pinned result.2)
    let t := (congrArg (fun w => OracleTranscript w) same).mpr cut.1
    let count := (front.stage.sparseShape result.2).drawCount
    let x := Integer.Records.updateOutput result.1 count (sparseCoordinates count t)
    ((afterSplit setup configuration pointer seed pinned result).script ρ).eval d tr =
      ((afterDraw setup configuration pointer seed pinned result.2 x).script ρ).eval d cut.2 := by
  intro cut same t count x
  have h := aligned_prepend_eval same (sparseDraw front.stage.Stage B count result.1)
    (afterDraw setup configuration pointer seed pinned result.2) ρ d tr
  dsimp only at h
  rw [sparse_eval] at h
  exact h

end Joint

section Arithmetic

variable {input : FrontPacking} {valid : input.ReaderValid} {arithmetic : input.Arithmetic}
    {queries : FrontOracles B (input.front valid arithmetic).stage}

private theorem host_configuration (host : input.Host valid arithmetic queries) :
    host.setup.bridge.bytecode.configuration = host.setup.placed.frame.registration.configuration := by
  change host.bridge.bytecode.configuration = host.placed.frame.registration.configuration
  rw [host.same]
  exact host.commitment.configuration.trans input.configuration

/-- Attach the placed continuation to any of the four arithmetic prefixes.
The bundle after the prefix determines the type of the scheduling witness. -/
def attach (host : input.Host valid arithmetic queries) (pointer : ℕ → ℕ) (seed : B.Data)
    (first : Script (input.front valid arithmetic).stage.bundle B
      (Unit × (input.front valid arithmetic).stage.Split) s) [Choreo.HasUniformChallenges s] :
    Σ moves : Moves, Joined (input.front valid arithmetic).stage.bundle moves.spec :=
  let moves := splitMoves host.setup (input.sparse arithmetic.levels)
  ⟨(Moves.batch s).followedBy moves, prepend first
    (afterSplit host.setup (host_configuration host) pointer seed (input.pinned valid arithmetic))⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
/-- The prefix may have committed an auxiliary oracle. Both the split and that
exact output bundle are supplied to the sparse draw. -/
theorem attach_eval (host : input.Host valid arithmetic queries) (pointer : ℕ → ℕ) (seed : B.Data)
    (first : Script (input.front valid arithmetic).stage.bundle B
      (Unit × (input.front valid arithmetic).stage.Split) s) [Choreo.HasUniformChallenges s]
    (ρ : Route) (d : (input.front valid arithmetic).stage.bundle.Data)
    (tr : OracleTranscript (attach host pointer seed first).1.spec) :
    let moves := splitMoves host.setup (input.sparse arithmetic.levels)
    let cut := Generic.Transcript.split s (fun _ => moves.spec) tr
    let q := first.eval d cut.1
    let next := afterSplit host.setup (host_configuration host) pointer seed
      (input.pinned valid arithmetic) q.2.1
    let last := (next.script ρ).eval q.2.2 cut.2
    ((attach host pointer seed first).2.script ρ).eval d tr = (q.1 ++ last.1, last.2) :=
  prepend_eval first
    (afterSplit host.setup (host_configuration host) pointer seed (input.pinned valid arithmetic))
    ρ d tr

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1200000 in
/-- Select once by reservation plan and exponent depth, before the first draw.
The Boolean tables witness only that the two concrete oracle types are inhabited.
The script takes its data from the caller and the actual auxiliary message.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def run (input : FrontPacking) (valid : input.ReaderValid) (arithmetic : input.Arithmetic)
    (single : ∀ one, input.Host valid arithmetic
      (FrontOracles.single (input.front valid arithmetic).stage one))
    (multiple : arithmetic.levels.nonterminalCount ≠ 0 → input.Host valid arithmetic
      (FrontOracles.multiple (input.front valid arithmetic).stage))
    (pointer : ℕ → ℕ) :
    Σ moves : Moves, Joined (input.front valid arithmetic).stage.bundle moves.spec :=
  let stage := (input.front valid arithmetic).stage
  let original : stage.bundle.Data := fun _ _ _ => false
  if one : arithmetic.levels.nonterminalCount = 0 then
    match arithmetic.plan.prime with
    | .fixed => attach (single one) pointer original
        (stage.singleFront one (fixedSource arithmetic.plan.rank) ())
    | .sampled choice => attach (single one) pointer original
        (stage.idealSingleFront one (idealInterval arithmetic.plan.rank choice) ())
  else
    let extended : stage.extended.Data := (original, fun _ => false)
    match arithmetic.plan.prime with
    | .fixed => attach (multiple one) pointer extended
        (stage.bitzFront (fixedSource arithmetic.plan.rank) ())
    | .sampled choice => attach (multiple one) pointer extended
        (stage.idealBitzFront (idealInterval arithmetic.plan.rank choice) ())

end Arithmetic

end CoverageJoin

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
