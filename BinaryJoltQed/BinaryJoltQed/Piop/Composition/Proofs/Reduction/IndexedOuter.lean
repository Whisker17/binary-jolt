import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Commitment
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SelectedNative
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostOutput
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Replay

/-!
# The public Spartan outer batch without an M reservation

The shape fixes the challenge and host dimensions. Each instance supplies its own
program and selected reader on the first oracle bundle. The host returns the entire
outer statement, so crossing registration can retain it until the slot batch.

* `run_eq` exposes the script at the public dimension, including the honest sends.
* `run_eval` identifies every check and the full return on any supplied transcript.
* `slotInput_eq` recovers the input at the reader's dimension from that public return.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.IndexedOuter

open Interactive Interaction Hosted Router.Cycles Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader)
open CrossingRegistration (Script outerWitness)
open private CrossingRegistration.AdmittedShape.disabled from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.AdmittedShape

/-- Six row coordinates precede the cycle coordinates. The host has one native
claim and no additional members.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
abbrev wire (t : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin (6 + t) → F128) (hostProtocolSpec (outerShape t) [])

/-- All statements at this shape use the same tree, including failing transcripts. -/
abbrev spec (s : Shape) := wire s.logT

@[reducible] instance specUniform (s : Shape) : Choreo.HasUniformChallenges (spec s) :=
  inferInstanceAs (Choreo.HasUniformChallenges (OracleProtocolSpec.challenge
    (Fin (6 + s.logT) → F128) (hostProtocolSpec (outerShape s.logT) [])))

variable {s : Shape}

/-- The projection forgets only the empty input of the first oracle message. -/
abbrev placement (i : Instance s) :=
  (reader i).placement (B := Bundle s) (Commitment.original s).f

/-- Keep all committed sheets available while reading the native trace on sheet zero. -/
abbrev oracles (i : Instance s) : ConfiguredOracles (reader i).admitted where
  bundle := Bundle s
  trace := CrossingRegistration.Placed.trace (placement i)

/-- The public branch covers disabled M and the enabled front with no plan.
An enabled reservation with zero live counts still has a plan. -/
theorem branch_iff (i : Instance s) :
    s.placement.integer = none ↔
      s.configuration.m = false ∨ (s.configuration.m = true ∧ s.bitzPlan = none) := by
  rw [i.placed.integer_none_iff, i.placed.plan_none_iff]
  cases flag : s.configuration.m with
  | false =>
    exact iff_of_true (CrossingRegistration.AdmittedShape.disabled i .integerM flag) (Or.inl rfl)
  | true => simp

/-- Neither binary product family contributes a member in the admitted scope.
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs::rounds` -/
theorem no_products (i : Instance s) :
    Full.Epoch1.familyCapacity s.records .gfMultiply = 0 ∧
    Full.Epoch1.familyCapacity s.records .carrylessMultiply = 0 := by
  have scope := i.scope
  simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
  exact ⟨CrossingRegistration.AdmittedShape.disabled i .gfMultiply scope.1.1.2,
    CrossingRegistration.AdmittedShape.disabled i .carrylessMultiply scope.1.1.1⟩

/-- The enabled empty front has no pointer. A positive idle reservation is excluded
by the same capacity test. The reader retains the actual M configuration.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
theorem unreserved (off : s.placement.integer = none) (i : Instance s) :
    (placement i).frame.placement.integer.isSome = false ∧ s.bitzPlan = none ∧
    (reader i).program.configuration.m = s.configuration.m ∧
    ∀ j, s.integerCapacity j = 0 ∧ i.header.integerCount j = 0 := by
  have zero := i.placed.integer_none_iff.mp off
  refine ⟨congrArg Option.isSome off, i.placed.plan_none_iff.mpr zero, ?_,
    i.placed.unreserved zero⟩
  rw [(reader i).config]

/-- The routed witness used before either crossing response is sent. -/
def witness (i : Instance s) :
    (Bundle s).Data → Fin 448 → Fin (2 ^ (reader i).admitted.logT) → F128 :=
  outerWitness (oracles := oracles i) (placement i) (reader i).program

/-- The trace and both live lists come from the original message. Load occupancy
selects the public routes even when the reserved table has no live rows.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
theorem witness_eq (i : Instance s) (d : (Bundle s).Data) :
    let r := reader i
    let bits : BitTable r.admitted := fun j =>
      d.2 ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) r.time.symm) j)
    let rows := (i.frame.decodeTable d.2 .load).live ++ (i.frame.decodeTable d.2 .store).live
    let routes := Router.Slots.canonicalRoutes r.program.configuration r.admitted.widths
      r.admitted.lowestAddress.toBitVec ((portGeometry i.frame).occupied .load)
    witness i d = Constraints.Run.Epoch1.routedWitness r.admitted.widths
      (fieldTable bits) rows r.program.pub routes := by
  have same : (placement i).witness d = d.2 :=
    ((reader i).reads (B := Bundle s) (Commitment.original s).f d).1
  unfold witness outerWitness
  rewrite [same]
  rfl

/-- Use the reader chosen before seeing any sheets. -/
def part (i : Instance s) (tau : Fin (6 + (reader i).admitted.logT) → F128) :
    NativePart (Bundle s) (outerShape (reader i).admitted.logT) :=
  routedPart (logT := (reader i).admitted.logT) (bundle := Bundle s) (witness i) tau

private def batch {B : OracleBundle} {t : ℕ}
    (native : (Fin (6 + t) → F128) → NativePart B (outerShape t)) :
    Script B B (HostOutput (outerShape t) []) (wire t) :=
  Choreo.challenge (Fin (6 + t) → F128) fun tau =>
    hostProtocol (native tau) (shapes := []) noMembers ![0]

private def reindex {B : OracleBundle} {t u : ℕ} (h : t = u)
    (outer : Script B B (HostOutput (outerShape u) []) (wire u)) :
    Script B B (HostOutput (outerShape t) []) (wire t) :=
  cast (congrArg (fun n => Script B B (HostOutput (outerShape n) []) (wire n)) h.symm) outer

/-- The frame uses the trace exponent of the shape, even if placement adds sheets. -/
theorem time (i : Instance s) : s.logT = (reader i).admitted.logT := (reader i).time

/-- Draw the equality point and run the routed zero-claim host on the original bundle.
Both disabled M and enabled M without a reservation use this batch.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_with_products` -/
def run (_off : s.placement.integer = none) :
    Choreo.OracleScript (Instance s) (Bundle s)
      (HostOutput (outerShape s.logT) []) (Bundle s) (spec s) Unit Unit :=
  fun i => reindex (time i) (batch (part i))

private theorem reindex_batch {B : OracleBundle} {t u : ℕ} (h : t = u)
    (table : B.Data → Fin 448 → Fin (2 ^ u) → F128) :
    reindex h (batch (routedPart (bundle := B) (logT := u) table)) =
      batch (routedPart (bundle := B) (logT := t)
        (fun d c j => table d c (Fin.cast (congrArg (2 ^ ·) h) j))) := by
  subst u
  rfl

/-- At the public dimension only the cycle index of the routed witness changes.
This identifies the script itself before fixing any oracle datum or transcript. -/
theorem run_eq (off : s.placement.integer = none) (i : Instance s) :
    run off i = Choreo.challenge (Fin (6 + s.logT) → F128) fun tau =>
      hostProtocol (routedPart (bundle := Bundle s) (logT := s.logT)
        (fun d c j => witness i d c (Fin.cast (congrArg (2 ^ ·) (time i)) j)) tau)
        (shapes := []) noMembers ![0] :=
  reindex_batch (B := Bundle s) (time i) (witness i)

/-- The same equality draw, round messages and terminal reports at the reader's size. -/
def readerTranscript (i : Instance s) (tr : OracleTranscript (spec s)) :
    OracleTranscript (wire (reader i).admitted.logT) :=
  cast (congrArg (fun n => OracleTranscript (wire n)) (time i)) tr

private theorem reindex_eval {B : OracleBundle} {t u : ℕ} (h : t = u)
    (native : (Fin (6 + u) → F128) → NativePart B (outerShape u))
    (d : B.Data) (tr : OracleTranscript (wire t)) :
    let play := cast (congrArg (fun n => OracleTranscript (wire n)) h) tr
    let q := (hostProtocol (native play.1) (shapes := []) noMembers ![0]).eval d play.2
    (reindex h (batch native)).eval d tr =
      (q.1, cast (congrArg (fun n => HostOutput (outerShape n) []) h.symm) q.2.1, d) := by
  subst u
  obtain ⟨tau, body⟩ := tr
  exact Prod.ext rfl (Prod.ext rfl
    (Reduce.Cycles.host_data (native tau) (ss := []) noMembers ![0] d body))

/-- Evaluation keeps the complete host check list, point, coefficients, reports and
residual, together with the unchanged input datum. No check has to pass. -/
theorem run_eval (off : s.placement.integer = none) (i : Instance s)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s)) :
    let play := readerTranscript i tr
    let q := (hostProtocol (part i play.1) (shapes := []) noMembers ![0]).eval d play.2
    (run off i).eval d tr =
      (q.1, cast (congrArg (fun n => HostOutput (outerShape n) []) (time i).symm)
        q.2.1, d) :=
  reindex_eval (time i) (part i) d tr

/-- The slot statement at the public trace dimension, computed from the host return. -/
def nextInput (off : s.placement.integer = none) (i : Instance s)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s)) : Router.Slots.Input ⟨s.logT⟩ :=
  slotInput (domain := ⟨s.logT⟩) (shapes := []) ((run off i).eval d tr).2.1

private theorem reindex_slot {t u : ℕ} (h : t = u) (result : HostOutput (outerShape u) []) :
    cast (congrArg (fun n => Router.Slots.Input ⟨n⟩) h)
      (slotInput (domain := ⟨t⟩) (shapes := [])
        (cast (congrArg (fun n => HostOutput (outerShape n) []) h.symm) result)) =
    slotInput (domain := ⟨u⟩) (shapes := []) result := by
  subst u
  rfl

/-- Registration can use the public return at the selected reader's dimension.
The input agrees with the projection in `CrossingRegistration.fromOuter` on every play. -/
theorem slotInput_eq (off : s.placement.integer = none) (i : Instance s)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s)) :
    let play := readerTranscript i tr
    let q := (hostProtocol (part i play.1) (shapes := []) noMembers ![0]).eval d play.2
    cast (congrArg (fun n => Router.Slots.Input ⟨n⟩) (time i))
      (nextInput off i d tr) =
      slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) q.2.1 := by
  intro play q
  rw [nextInput, run_eval]
  exact reindex_slot (time i) q.2.1

/-- With no added members the native window is the whole point. The six row
coordinates come first, followed by the cycle coordinates and the A, B, C claims.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
theorem nextInput_fields (off : s.placement.integer = none) (i : Instance s)
    (d : (Bundle s).Data) (tr : OracleTranscript (spec s)) :
    let result := ((run off i).eval d tr).2.1
    let point : Fin (6 + s.logT) → F128 := result.1
    let values := result.2.2.1
    nextInput off i d tr =
      ⟨fun j => point (Fin.castAdd s.logT j), fun j => point (Fin.natAdd 6 j),
        values 0, values 1, values 2⟩ := by
  intro result point values
  have full := Reduce.Cycles.tailPoint_self point
  exact congrArg (fun x : Fin (6 + s.logT) → F128 =>
    (⟨fun j => x (Fin.castAdd s.logT j), fun j => x (Fin.natAdd 6 j),
      values 0, values 1, values 2⟩ : Router.Slots.Input ⟨s.logT⟩)) full

end BinaryJoltQed.Piop.Composition.Epoch1.IndexedOuter
