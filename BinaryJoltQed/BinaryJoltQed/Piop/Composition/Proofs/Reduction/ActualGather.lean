import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CausalStrategy
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.FinalGather

/-!
# Adaptive play at the last registered crossing

After a successful decode, expose the prover actions before the triple, before
the lanes and before the slot mix. Only the private action on the triple moves
across a fresh draw. The comparison retains the residual prover itself and the
verifier's evaluation on every unread transcript, including failed checks.

The cut prices below count whole ledger rows. No intermediate RBR charge is
assigned between the triple and the lanes. A common typed continuation still
needs its own certificate and an identification with the staged verifier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open private prefix_data eval_retain from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot

namespace ActualGather

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (slotsNative slotsShape)
open Router.Slots.Virtual (Weights VirtualOutput prefixProtocolSpec prefixProtocol prefixClaims
  virtualOutput batchProtocolSpec batchProtocol jointShape configuredProtocol)
open VirtualOperands (ExitShape)
open Integer.Bridge (wordBits)
open Straddle (Family ValueFields)
open FinalGather (History groupedSpec)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

abbrev Triple := Fin 3 → F128
abbrev Lanes := Fin 2 → F128
abbrev Five := Fin 5 → F128

def triple (z : Five) : Triple := ![z 0, z 1, z 2]
def lanes (z : Five) : Lanes := ![z 3, z 4]

theorem reassemble (z : Five) : Fin.append (triple z) (lanes z) = z := by
  have law := closing_round.2.1 z
  rw [closing_round.1] at law
  exact law

/-- The next unread move after the mix belongs to the six joint rounds. The
native rounds, port messages, folds and the caller's suffix stay on this branch. -/
abbrev remaining (e : ExitShape) (q : OracleProtocolSpec) :=
  let body := FreeM.append (Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits) fun _ =>
    OracleProtocolSpec.message F128 fun _ =>
      OracleProtocolSpec.message (Fin e.fieldCount → F128) fun _ =>
        FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ =>
          OracleProtocolSpec.message (Fin slotsShape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done
  FreeM.append (FreeM.append body fun _ => OracleProtocolSpec.done) fun _ => q

abbrev separate (e : ExitShape) (q : OracleProtocolSpec) :=
  OracleProtocolSpec.challenge Triple (FreeM.append (batchProtocolSpec e) fun _ => q)

abbrev together (e : ExitShape) (q : OracleProtocolSpec) :=
  FreeM.append (groupedSpec e) fun _ => q

variable {e : ExitShape} {q : OracleProtocolSpec}

def expand (e : ExitShape) (q : OracleProtocolSpec)
    (tr : OracleTranscript (together e q)) : OracleTranscript (separate e q) :=
  ⟨triple tr.1, lanes tr.1, tr.2⟩

/-- Packing and expanding leave the mix, all later messages and the complete
suffix transcript untouched. In particular every split play is represented. -/
def transcripts (e : ExitShape) (q : OracleProtocolSpec) :
    OracleTranscript (together e q) ≃ OracleTranscript (separate e q) where
  toFun := expand e q
  invFun t := ⟨Fin.append t.1 t.2.1, t.2.2⟩
  left_inv := by
    rintro ⟨z, t⟩
    exact congrArg (fun w => (⟨w, t⟩ : OracleTranscript (together e q))) (reassemble z)
  right_inv := by
    rintro ⟨c, l, t⟩
    have pair := closing_round.2.2.1 c l
    rw [closing_round.1] at pair
    exact congrArg (fun w : Triple × Lanes =>
      (⟨w.1, w.2, t⟩ : OracleTranscript (separate e q))) pair

/-- The residual strategy retains its original transcript-dependent output type. -/
abbrev Rest (e : ExitShape) (q : OracleProtocolSpec)
    (O : OracleTranscript (separate e q) → Type) (c : Triple) (l : Lanes) (w : Weights) :=
  OracleProverStrategy unifSpec (remaining e q) (fun t => O ⟨c, l, w, t⟩)

variable {O : OracleTranscript (separate e q) → Type}

abbrev Ready (e : ExitShape) (q : OracleProtocolSpec)
    (O : OracleTranscript (separate e q) → Type) (c : Triple) (l : Lanes) :=
  ProbComp ((w : Weights) → Rest e q O c l w)

def splitHead (p : OracleProverStrategy unifSpec (separate e q) O) :
    ProbComp ((c : Triple) → ProbComp ((l : Lanes) → Ready e q O c l)) := p

def fusedHead (p : OracleProverStrategy unifSpec (together e q)
    (fun t => O (expand e q t))) :
    ProbComp ((z : Five) → Ready e q O (triple z) (lanes z)) := p

/-- Sample the original handler once. The action producing the lane handler
sees just the triple. Run the selected child before the separate mix draw. -/
def fuse (p : OracleProverStrategy unifSpec (separate e q) O) :
    OracleProverStrategy unifSpec (together e q) (fun t => O (expand e q t)) :=
  show ProbComp ((z : Five) → Ready e q O (triple z) (lanes z)) from
    splitHead p >>= fun f => pure fun z => f (triple z) >>= fun g => g (lanes z)

variable {Ω : Type}

/-- Stop immediately after the independent slot mix, with the entire residual
strategy available to the observer. No transcript sampler is an input. -/
def splitPlay (p : OracleProverStrategy unifSpec (separate e q) O)
    (observe : ∀ c l w, Rest e q O c l w → ProbComp Ω) : ProbComp Ω := do
  let f ← splitHead p
  let c ← $ᵗ Triple
  let g ← f c
  let l ← $ᵗ Lanes
  let ready ← g l
  let w ← $ᵗ Weights
  observe c l w (ready w)

def fusedPlay (p : OracleProverStrategy unifSpec (together e q) (fun t => O (expand e q t)))
    (observe : ∀ z w, Rest e q O (triple z) (lanes z) w → ProbComp Ω) : ProbComp Ω := do
  let f ← fusedHead (O := O) p
  let z ← $ᵗ Five
  let ready ← f z
  let w ← $ᵗ Weights
  observe z w (ready w)

private theorem commute (k : (c : Triple) → ProbComp ((l : Lanes) → Ready e q O c l))
    (finish : ∀ c, ((l : Lanes) → Ready e q O c l) → Lanes → ProbComp Ω) :
    (($ᵗ Triple) >>= fun c => k c >>= fun g => ($ᵗ Lanes) >>= finish c g) =ᵈ
      (($ᵗ Five) >>= fun z => k (triple z) >>= fun g => finish (triple z) g (lanes z)) := by
  intro event
  have law := closing_interleave k finish event
  simp only [_root_.map_bind]
  exact law

private theorem feed {A H : Type} (start : ProbComp A) (pack : A → H) (k : H → ProbComp Ω) :
    ((start >>= fun a => pure (pack a)) >>= k) = (start >>= fun a => k (pack a)) := by
  simp only [bind_assoc, LawfulMonad.pure_bind]

/-- Equality of the laws at the next prover move. This applies to every
randomized prover at this history, with no support or honesty condition. -/
theorem residual_law (p : OracleProverStrategy unifSpec (separate e q) O)
    (observe : ∀ c l w, Rest e q O c l w → ProbComp Ω) :
    splitPlay p observe =ᵈ
      fusedPlay (O := O) (fuse p) (fun z => observe (triple z) (lanes z)) := by
  unfold splitPlay fusedPlay fusedHead fuse
  rw [feed]
  simp only [bind_assoc]
  refine _root_.EvalDistEq.bind_right (splitHead p) fun f => ?_
  let finish := fun c (g : (l : Lanes) → Ready e q O c l) l =>
    g l >>= fun ready => ($ᵗ Weights) >>= fun w => observe c l w (ready w)
  exact commute (O := O) f finish

variable {a : Admitted} {B D : OracleBundle} {view : Reduce.Cycles.TableView a B}
  {p : Placement view} {f : Family} {X : Type}

/-- Context at a decoded response, before either draw. The provider can be
`noM` or `fromM`. The history fixes any nonclosing load independently of c. -/
structure Decoded (p : Placement view) (f : Family) where
  prog : Memory.Bytecode.NativeConfiguration a
  first : Earlier p.frame B a.logT
  route : Family → ℕ → ℕ
  history : History p.frame f
  routing : Router.Slots.NativeRouting ⟨a.logT⟩ B
  input : Router.Slots.Input ⟨a.logT⟩
  x : Point p.frame f
  msg : Message f
  sent : ValueFields F128
  ok : decode f msg = some sent

abbrev exitOf (p : Placement view) := (families p.frame).exitShape
abbrev Result (p : Placement view) := VirtualOutput ⟨a.logT⟩ (exitOf p)
abbrev Unread (e : ExitShape) :=
  FreeM.append (prefixProtocolSpec e) fun _ => OracleProtocolSpec.done

namespace Decoded

variable (u : Decoded p f)

def sample (c : Triple) : Sample p.frame f := ⟨u.x, u.msg, u.sent, u.ok, c⟩

def selections (c : Triple) := u.history.extend (u.sample c)

def gathers (last : Sample p.frame f) :=
  (register u.first (Placed.fixed p u.prog u.route) (u.history.extend last)).gathers

def slots (last : Sample p.frame f) : Script B B (Result p) (batchProtocolSpec (exitOf p)) :=
  batchProtocol ⟨a.logT⟩ u.routing (u.gathers last) (exitOf p) u.input

/-- Every triple selects the actual nonempty branch, including at idle reservations. -/
theorem configured (stop : Script B B (Result p) OracleProtocolSpec.done) (c : Triple) :
    let src := Placed.fixed p u.prog u.route
    let last := u.sample c
    let gs := (register u.first src (u.selections c)).gathers
    gs = u.history.earlier u.first src ++ [(last.gather src).gather, (last.gather src).ram] ∧
    HEq (configuredProtocol ⟨a.logT⟩ u.routing (exitOf p) gs u.input) (u.slots last) := by
  intro src last gs
  exact ⟨u.history.registered u.first src last,
    (FinalGather.sends p u.prog u.first u.route u.history u.routing u.input stop
      u.x u.msg u.sent u.ok).1 last⟩

/-- The grouped script retains the draw alongside the actual virtual slot result. -/
def grouped : Script B B (Five × Result p) (groupedSpec (exitOf p)) :=
  Choreo.challenge Five fun z =>
    let gs := u.gathers (u.sample (triple z))
    (prefixProtocol (slotsNative u.routing u.input (lanes z)) a.logT gs (exitOf p)
      (prefixClaims u.input (lanes z) gs)).bind fun r =>
        Choreo.done (z, virtualOutput u.input (lanes z) gs r) (OracleMap.id B)

/-- Expose the very script protected by FinalGather, with its unchanged state,
output language and ledger. The simulation below does not require that state. -/
theorem certificate (data : B.Data) :
    let src := Placed.fixed p u.prog u.route
    let pre := u.history.earlier u.first src
    let truth := Straddle.trueFields a.logT (shape p.frame f)
      (Placed.witness p u.prog data f) (records u.x) (theta u.x)
    let prior := (pre.map fun g => g.residual a.logT data).sum
    FinalGather.AtHistory p u.prog u.first u.route u.history u.routing u.input
      data u.x u.msg u.sent u.ok ↔
    Router.Slots.Checked u.grouped data
      ((u.input, data) ∈ Router.Slots.inputLanguage u.routing ∧
        prior = 0 ∧ u.sent.discrepancy truth = 0)
      (fun y d => (y.2, d) ∈ Router.Slots.Virtual.outputLanguage u.routing
        (u.gathers (u.sample (triple y.1))) (exitOf p))
      (FinalGather.charges f (exitOf p)) := by
  intro src pre truth prior
  exact Iff.rfl

private theorem retain_draw {A V : Type}
    (mix : Triple → Lanes → Script B B A (prefixProtocolSpec e)) (report : Triple → Lanes → A → V)
    (data : B.Data) (z : Five)
    (t : OracleTranscript (Unread e))
    (kept : ∀ tr, ((mix (triple z) (lanes z)).eval data tr).2.2 = data)
    (P : V → Prop) (post : ∀ x, P (report (triple z) (lanes z) x))
    (split : Script B B V (batchProtocolSpec e))
    (joint : Script B B (Five × V) (groupedSpec e))
    (hs : split = Choreo.challenge Lanes fun l =>
      (mix (triple z) l).bind fun x => Choreo.done (report (triple z) l x) (OracleMap.id B))
    (hj : joint = Choreo.challenge Five fun w =>
      (mix (triple w) (lanes w)).bind fun x =>
        Choreo.done (w, report (triple w) (lanes w) x) (OracleMap.id B)) :
    let run := split.eval data ⟨lanes z, t⟩
    joint.eval data ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
    run.2.2 = data ∧ P run.2.1 := by
  obtain ⟨tr, ⟨⟩, rfl⟩ : ∃ a b, Generic.Transcript.append (prefixProtocolSpec e)
      (fun _ => OracleProtocolSpec.done) a b = t := ⟨_, _, Generic.Transcript.append_split _ _ t⟩
  subst split
  intro run
  let m := mix (triple z) (lanes z)
  let out := report (triple z) (lanes z)
  have one : run = ((m.eval data tr).1, out (m.eval data tr).2.1, data) :=
    eval_retain m out data tr (kept tr)
  have two : joint.eval data ⟨z, Generic.Transcript.append (prefixProtocolSpec e)
      (fun _ => OracleProtocolSpec.done) tr ⟨⟩⟩ =
      ((m.eval data tr).1, (z, out (m.eval data tr).2.1), data) := by
    rw [hj]
    exact eval_retain m (fun x => (z, out x)) data tr (kept tr)
  rw [one, two]
  exact ⟨rfl, rfl, post _⟩

/-- Retaining the vector changes only the result projection. Neither evaluation
needs a passing prefix. The slot calls preserve even a rejecting input datum. -/
theorem slot_eval (data : B.Data) (z : Five) (t : OracleTranscript (Unread (exitOf p))) :
    let run := (u.slots (u.sample (triple z))).eval data ⟨lanes z, t⟩
    u.grouped.eval data ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
    run.2.2 = data ∧ run.2.1.claims.laneCoefficients = lanes z ∧
    run.2.1.count = (u.gathers (u.sample (triple z))).length := by
  let gs := fun c => u.gathers (u.sample c)
  exact retain_draw (V := Result p) (e := exitOf p)
    (fun c l => prefixProtocol (slotsNative u.routing u.input l) a.logT (gs c) (exitOf p)
      (prefixClaims u.input l (gs c)))
    (fun c l => virtualOutput (exit := exitOf p) u.input l (gs c)) data z t
    (prefix_data _ _ _ _ _ data)
    (fun v => v.claims.laneCoefficients = lanes z ∧ v.count = (gs (triple z)).length)
    (fun _ => ⟨rfl, rfl⟩) (u.slots (u.sample (triple z))) u.grouped rfl rfl

/-- After successful decoding, append the caller's continuation to the actual
slot batch selected by the trace, low and high coefficients. -/
def original (stop : Script B D X OracleProtocolSpec.done)
    (next : Selections p.frame → Result p → Script B D X q) :
    Script B D X (separate (exitOf p) q) :=
  afterMessage stop (fun last => (u.slots last).bind (next (u.history.extend last)))
    u.x u.msg (some u.sent) u.ok

def retained (next : Selections p.frame → Result p → Script B D X q) :
    Script B D X (together (exitOf p) q) :=
  u.grouped.bind fun y => next (u.selections (triple y.1)) y.2

private theorem resume_draw {C Y : Type} {r : OracleProtocolSpec}
    (s : Script B B Y (OracleProtocolSpec.challenge C r)) (k : Y → Script B D X q)
    (d : B.Data) (c : C) (t : OracleTranscript r) (rest : OracleTranscript q)
    (cs : List Choreo.VerifierCheck) (y : Y) (d' : B.Data)
    (run : s.eval d ⟨c, t⟩ = (cs, y, d')) (kept : d' = d) :
    (s.bind k).eval d ⟨c, Generic.Transcript.append r (fun _ => q) t rest⟩ =
      (cs ++ ((k y).eval d rest).1, ((k y).eval d rest).2) := by
  subst d'
  have eq := Choreo.eval_bind s k d ⟨c, t⟩ rest
  rw [run] at eq
  exact eq

private theorem projections {A H K : Type} (v : A × H × K) :
    v = (v.1, v.2.1, v.2.2) := rfl

private theorem resume_pair {V : Type}
    (split : Script B B V (batchProtocolSpec e))
    (joint : Script B B (Five × V) (groupedSpec e))
    (k : Five → V → Script B D X q)
    (data : B.Data) (z : Five) (t : OracleTranscript (Unread e)) (rest : OracleTranscript q)
    {P : V → Prop}
    (facts : let run := split.eval data ⟨lanes z, t⟩
      joint.eval data ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
      run.2.2 = data ∧ P run.2.1) :
    let tail := Generic.Transcript.append (Unread e) (fun _ => q) t rest
    let run := split.eval data ⟨lanes z, t⟩
    let out := (k z run.2.1).eval data rest
    (split.bind (k z)).eval data ⟨lanes z, tail⟩ = (run.1 ++ out.1, out.2) ∧
    (joint.bind fun y => k y.1 y.2).eval data ⟨z, tail⟩ = (run.1 ++ out.1, out.2) := by
  intro tail run out
  exact ⟨resume_draw (r := Unread e) split (k z) data (lanes z) t rest run.1 run.2.1 run.2.2
      (projections run) facts.2.1,
    resume_draw (r := Unread e) joint (fun y => k y.1 y.2) data z t rest
      run.1 (z, run.2.1) run.2.2 facts.1 facts.2.1⟩

/-- The suffix receives precisely the split registration, evaluated slot return
and datum. Its checks are appended to the same ordered list on both paths. -/
theorem resume_eval (stop : Script B D X OracleProtocolSpec.done)
    (next : Selections p.frame → Result p → Script B D X q)
    (data : B.Data) (z : Five) (t : OracleTranscript (Unread (exitOf p)))
    (rest : OracleTranscript q) :
    let tail := Generic.Transcript.append (Unread (exitOf p)) (fun _ => q) t rest
    let run := (u.slots (u.sample (triple z))).eval data ⟨lanes z, t⟩
    let out := (next (u.selections (triple z)) run.2.1).eval data rest
    (u.original stop next).eval data ⟨triple z, lanes z, tail⟩ =
      (run.1 ++ out.1, out.2) ∧
    (u.retained next).eval data ⟨z, tail⟩ = (run.1 ++ out.1, out.2) := by
  have pair := resume_pair (e := exitOf p) (u.slots (u.sample (triple z))) u.grouped
    (fun w => next (u.selections (triple w))) data z t rest
    (P := fun v => v.claims.laneCoefficients = lanes z ∧
      v.count = (u.gathers (u.sample (triple z))).length) (u.slot_eval data z t)
  have start := accept stop (fun last => (u.slots last).bind (next (u.history.extend last)))
    u.x u.msg u.sent u.ok (triple z) data
    ⟨lanes z, Generic.Transcript.append (Unread (exitOf p)) (fun _ => q) t rest⟩
  exact ⟨start.trans pair.1, pair.2⟩

theorem evaluation (stop : Script B D X OracleProtocolSpec.done)
    (next : Selections p.frame → Result p → Script B D X q)
    (data : B.Data) (tr : OracleTranscript (together (exitOf p) q)) :
    (u.original stop next).eval data (expand (exitOf p) q tr) =
      (u.retained next).eval data tr := by
  obtain ⟨z, t⟩ := tr
  obtain ⟨slot, rest, rfl⟩ : ∃ r v, Generic.Transcript.append (Unread (exitOf p))
      (fun _ => q) r v = t := ⟨_, _, Generic.Transcript.append_split _ _ t⟩
  have eq := u.resume_eval stop next data z slot rest
  exact eq.1.trans eq.2.symm

/-- In the direction from a supplied split transcript, the grouped result has
exactly the original evaluation, including the check list on a rejecting play. -/
theorem pack_eval (stop : Script B D X OracleProtocolSpec.done)
    (next : Selections p.frame → Result p → Script B D X q)
    (data : B.Data) (tr : OracleTranscript (separate (exitOf p) q)) :
    (u.retained next).eval data ((transcripts (exitOf p) q).symm tr) =
      (u.original stop next).eval data tr := by
  let equiv := transcripts (exitOf p) q
  exact (u.evaluation stop next data (equiv.symm tr)).symm.trans
    (congrArg (fun t => (u.original stop next).eval data t) (equiv.apply_symm_apply tr))

private theorem hidden_lanes (x : Ω) :
    (pure x : ProbComp Ω) =ᵈ (($ᵗ Lanes) >>= fun _ => pure x) := by
  classical
  intro event
  rw [LawfulMonad.bind_pure_comp, prEvent_map, prEvent_pure]
  by_cases pass : event x
  · rw [ite_eq_left pass]
    exact ((prEvent_eq_one_iff _ _).mpr fun _ _ => pass).symm
  · rw [ite_eq_right pass]
    exact (prEvent_eq_zero_of_forall_not _ _ fun _ => pass).symm

/-- A registration decision can stop the split program before the lanes.
The grouped program exposes neither lanes nor mix on that branch. This law
quantifies over decisions on the actual selections. It does not identify the
fallible Rust implementation with a total Lean registration.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem registration_cut {Out : OracleTranscript (separate (exitOf p) q) → Type}
    (prover : OracleProverStrategy unifSpec (separate (exitOf p) q) Out)
    (proceed : Selections p.frame → Bool) (refuse : Selections p.frame → Ω)
    (observe : ∀ c l w, Rest (exitOf p) q Out c l w → ProbComp Ω) :
    let play := fun c (g : (l : Lanes) → Ready (exitOf p) q Out c l) l =>
      g l >>= fun ready => ($ᵗ Weights) >>= fun w => observe c l w (ready w)
    (splitHead prover >>= fun f => ($ᵗ Triple) >>= fun c => f c >>= fun g =>
      if proceed (u.selections c) then ($ᵗ Lanes) >>= play c g
      else pure (refuse (u.selections c))) =ᵈ
    (splitHead prover >>= fun f => ($ᵗ Five) >>= fun z => f (triple z) >>= fun g =>
      if proceed (u.selections (triple z)) then play (triple z) g (lanes z)
      else pure (refuse (u.selections (triple z)))) := by
  intro play
  refine _root_.EvalDistEq.bind_right (splitHead prover) fun f => ?_
  let finish := fun c g l =>
    if proceed (u.selections c) then play c g l else pure (refuse (u.selections c))
  refine _root_.EvalDistEq.trans ?_ (commute (O := Out) f finish)
  refine _root_.EvalDistEq.bind_right ($ᵗ Triple) fun c => ?_
  refine _root_.EvalDistEq.bind_right (f c) fun g => ?_
  by_cases yes : proceed (u.selections c) = true
  · simp only [finish, ite_eq_left yes]
    exact fun _ => rfl
  · simp only [finish, ite_eq_right yes]
    exact hidden_lanes _

private theorem optional_eval {A Y : Type} {g h : A → Y} (agree : ∀ t, g t = h t) :
    (fun rest : Option A => rest.map g) = (fun rest => rest.map h) :=
  congrArg (fun k (rest : Option A) => rest.map k) (funext agree)

/-- A split observer can retain the response strategy itself, refuse to supply
the rest, or examine the entire ordered evaluation for any remaining plays.
The same observer sees the same private strategy, selections and unread moves
in the fused experiment. The third draw is still the independent slot mix.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem adaptive (stop : Script B D X OracleProtocolSpec.done)
    (next : Selections p.frame → Result p → Script B D X q) (data : B.Data)
    {Out : OracleTranscript (separate (exitOf p) q) → Type}
    (prover : OracleProverStrategy unifSpec (separate (exitOf p) q) Out)
    (observe : ∀ c l w, Rest (exitOf p) q Out c l w → Five → Selections p.frame →
      (Option (OracleTranscript (remaining (exitOf p) q)) →
        Option (List Choreo.VerifierCheck × X × D.Data)) → ProbComp Ω) :
    splitPlay prover (fun c l w player =>
      observe c l w player (Fin.append c l) (u.selections c) fun rest =>
        rest.map fun t => (u.original stop next).eval data ⟨c, l, w, t⟩) =ᵈ
    fusedPlay (O := Out) (fuse prover) (fun z w player =>
      observe (triple z) (lanes z) w player z (u.selections (triple z)) fun rest =>
        rest.map fun t => (u.retained next).eval data ⟨z, w, t⟩) := by
  let left := fun c l w (player : Rest (exitOf p) q Out c l w) =>
    observe c l w player (Fin.append c l) (u.selections c) fun rest =>
      rest.map fun t => (u.original stop next).eval data ⟨c, l, w, t⟩
  let right := fun z w (player : Rest (exitOf p) q Out (triple z) (lanes z) w) =>
    observe (triple z) (lanes z) w player z (u.selections (triple z)) fun rest =>
      rest.map fun t => (u.retained next).eval data ⟨z, w, t⟩
  have same : (fun z => left (triple z) (lanes z)) = right := by
    funext z w player
    dsimp only [left, right]
    rw [reassemble]
    refine congrArg (observe (triple z) (lanes z) w player z (u.selections (triple z))) ?_
    apply optional_eval
    intro t
    exact u.evaluation stop next data ⟨z, w, t⟩
  have law := residual_law prover left
  rw [same] at law
  exact law

/-- Any whole-row stopping rule on the observed checks, result and returned
data agrees, even if that rule sees a failed slot or suffix check. The sum
here charges just the grouped slot segment, never the suffix. -/
theorem stopping {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s)
    (aux : AdmittedShape.Auxiliary) (frame : p.frame = i.frame)
    (stop : Script B D X OracleProtocolSpec.done)
    (next : Selections p.frame → Result p → Script B D X q) (data : B.Data)
    (cut : List Choreo.VerifierCheck × X × D.Data → ℕ)
    (z : Five) (t : OracleTranscript (Unread (exitOf p))) (rest : OracleTranscript q) :
    let tail := Generic.Transcript.append (Unread (exitOf p)) (fun _ => q) t rest
    let split := (u.original stop next).eval data ⟨triple z, lanes z, tail⟩
    let packed := (u.retained next).eval data ⟨z, tail⟩
    let spec := groupedSpec (exitOf p)
    let path := Generic.Transcript.path (roles := oracleRoles) (s := spec)
      (⟨z, t⟩ : OracleTranscript spec)
    let nodes := challengeNodesOn oracleRoles spec path
    let err := FinalGather.charges f (exitOf p)
    let ns := (FinalGather.rows f).map Prod.snd
    split.1.all Choreo.VerifierCheck.holds = packed.1.all Choreo.VerifierCheck.holds ∧
    cut split = cut packed ∧
    (∑ c ∈ nodes, if before c < cut packed then err c else 0) =
      ((ns.take (cut split)).map (·.price.error)).sum ∧
    (∑ c ∈ nodes, err c) = Ledger.nodeError 36 ∧
    Ledger.nodeError 36 ≤ (AdmittedShape.replay i aux).ledgerError := by
  intro tail split packed spec path nodes err ns
  have agree : split = packed := u.evaluation stop next data ⟨z, tail⟩
  obtain ⟨_, _, _, _, _, _, _, _, bound, paths⟩ := FinalGather.prices i aux frame u.history
  rw [agree]
  exact ⟨rfl, rfl, (paths path).1 (cut packed), (paths path).2, bound⟩

end Decoded

end ActualGather

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
