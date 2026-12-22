import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges

/-!
# Crossing registration on the outer transcript without M

The response to a reserved point determines the type of the remaining transcript.
A failed load has no coefficients or store point. A failed store retains the load
selection and has no coefficients or slot suffix. A successful pair supplies both
the checked selections and the remaining transcript to the continuation.

This decomposition concerns complete typed inputs. The outer check list is kept
even when it already contains a failure. A byte reader can stop earlier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles
open Reduce.Cycles (TableView)
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open Choreo (VerifierCheck)
open private same_registration realize slots_eq from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges

universe u v

/- Use the same dependent choice of specification as `reserved`. Reducing its
decision once transports the script and transcript reader together. -/
private def atSpec (C : OracleProtocolSpec → Type u) (p : Prop) [Decidable p]
    (s t : OracleProtocolSpec) (yes : p → C s) (no : ¬p → C t) :
    C (if p then s else t) := by
  by_cases h : p
  · rw [ite_eq_left h]
    exact yes h
  · rw [ite_eq_right h]
    exact no h

private theorem atSpec_rel (C : OracleProtocolSpec → Type u) (D : OracleProtocolSpec → Type v)
    (R : ∀ s, C s → D s → Prop) (p : Prop) [dec : Decidable p] (s t : OracleProtocolSpec)
    (a : p → C s) (b : ¬p → C t) (c : p → D s) (d : ¬p → D t)
    (yes : ∀ h, R s (a h) (c h)) (no : ∀ h, R t (b h) (d h)) :
    R (if p then s else t) (atSpec C p s t a b) (atSpec D p s t c d) := by
  cases dec with
  | isTrue h => exact yes h
  | isFalse h => exact no h

variable {frame : PlacedHeader} {family : Family} {tail : OracleProtocolSpec}
    {bundle out : OracleBundle} {Result : Type}

private abbrev Rejected (frame : PlacedHeader) (family : Family) :=
  Point frame family × { msg : Message family // decode family msg = none }

private abbrev Reply (frame : PlacedHeader) (family : Family) (tail : OracleProtocolSpec) :=
  Except (Rejected frame family) (Selection frame family × OracleTranscript tail)

private def readResponse (active : (portGeometry frame).occupied family = true)
    (x : Point frame family) (msg : Message family) :
    (answer : Option (ValueFields F128)) → decode family msg = answer →
      OracleTranscript (afterSpec tail answer) → Reply frame family tail
  | none, bad => fun _ => .error (x, ⟨msg, bad⟩)
  | some sent, checked => fun ⟨coefficients, rest⟩ =>
      .ok (⟨some ⟨x, msg, sent, checked, coefficients⟩, active.symm⟩, rest)

private def readActive (active : (portGeometry frame).occupied family = true) :
    OracleTranscript (oneSpec frame family tail) → Reply frame family tail
  | ⟨x, msg, rest⟩ => readResponse (tail := tail) active x msg (decode family msg) rfl rest

/-- Zero capacity leaves the entire suffix untouched. An idle reservation still
reads a point and message, with the same decoder even for an all-zero vector. -/
private def readReserved (frame : PlacedHeader) (family : Family) (tail : OracleProtocolSpec) :
    OracleTranscript (reservedSpec frame family tail) → Reply frame family tail :=
  atSpec (fun s => OracleTranscript s → Reply frame family tail)
    ((portGeometry frame).occupied family = true) (oneSpec frame family tail) tail
    (fun h => readActive (tail := tail) h)
    (fun h tr => .ok (⟨none, (Bool.eq_false_iff.mpr h).symm⟩, tr))

private def resume {X E : Type} (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : X → Script bundle out Result tail) (data : bundle.Data)
    (reply : Except E (X × OracleTranscript tail)) :=
  reply.toOption.elim ((Choreo.check "misaligned value identity" false stop).eval data ⟨⟩)
    (fun path => (next path.1).eval data path.2)

private theorem response_eval (active : (portGeometry frame).occupied family = true)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection frame family → Script bundle out Result tail)
    (data : bundle.Data) (x : Point frame family) (msg : Message family)
    (answer : Option (ValueFields F128)) (checked : decode family msg = answer)
    (tr : OracleTranscript (afterSpec tail answer)) :
    (afterMessage stop (fun sample => next ⟨some sample, active.symm⟩)
      x msg answer checked).eval data tr =
      resume stop next data (readResponse (tail := tail) active x msg answer checked tr) := by
  cases answer with
  | none =>
    cases tr
    rfl
  | some sent =>
    obtain ⟨coefficients, rest⟩ := tr
    rfl

section Registration

variable {admitted : Admitted} {view : TableView admitted bundle}
    (placed : Placement view) (sources : Sources bundle)

private theorem reserved_eval (family : Family)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection placed.frame family → Script bundle out Result tail)
    (data : bundle.Data) :
    ∀ tr : OracleTranscript (reservedSpec placed.frame family tail),
      (reserved placed sources family stop next).eval data tr =
        resume stop next data (readReserved placed.frame family tail tr) := by
  refine atSpec_rel (Script bundle out Result)
    (fun s => OracleTranscript s → Reply placed.frame family tail)
    (fun _ code read => ∀ tr, code.eval data tr = resume stop next data (read tr))
    ((portGeometry placed.frame).occupied family = true) (oneSpec placed.frame family tail) tail
    (fun h => one placed sources family stop fun sample => next ⟨some sample, h.symm⟩)
    (fun h => next ⟨none, (Bool.eq_false_iff.mpr h).symm⟩)
    (fun h => readActive (tail := tail) h)
    (fun h tr => .ok (⟨none, (Bool.eq_false_iff.mpr h).symm⟩, tr)) ?_ ?_
  · rintro h ⟨x, msg, tr⟩
    exact response_eval h stop next data x msg (decode family msg) rfl tr
  · intro h tr
    rfl

private abbrev PairReply (frame : PlacedHeader) (tail : OracleProtocolSpec) :=
  Except (Rejected frame .load ⊕ (Selection frame .load × Rejected frame .store))
    (Selections frame × OracleTranscript tail)

private def afterLoad (load : Selection frame .load) :
    Reply frame .store tail → PairReply frame tail
  | .error bad => .error (.inr (load, bad))
  | .ok (store, rest) => .ok (⟨load, store⟩, rest)

private def readBoth (frame : PlacedHeader) (tail : OracleProtocolSpec)
    (tr : OracleTranscript (bothSpec frame tail)) : PairReply frame tail :=
  match readReserved frame .load (reservedSpec frame .store tail) tr with
  | .error bad => .error (.inl bad)
  | .ok (load, rest) => afterLoad load (readReserved frame .store tail rest)

private theorem afterLoad_eval (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections frame → Script bundle out Result tail)
    (data : bundle.Data) (load : Selection frame .load) (reply : Reply frame .store tail) :
    resume stop (fun store => next ⟨load, store⟩) data reply =
      resume stop next data (afterLoad load reply) := by
  cases reply with
  | error => rfl
  | ok pair =>
    obtain ⟨store, rest⟩ := pair
    rfl

/-- The response and unread suffix work for every continuation and oracle datum. -/
private theorem both_eval (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections placed.frame → Script bundle out Result tail)
    (data : bundle.Data) (tr : OracleTranscript (bothSpec placed.frame tail)) :
    (both placed sources stop next).eval data tr =
      resume stop next data (readBoth placed.frame tail tr) := by
  have loadEval := reserved_eval (tail := reservedSpec placed.frame .store tail)
    placed sources .load stop (fun load =>
      reserved placed sources .store stop fun store => next ⟨load, store⟩) data tr
  refine loadEval.trans ?_
  unfold readBoth
  cases readReserved placed.frame .load (reservedSpec placed.frame .store tail) tr with
  | error => rfl
  | ok pair =>
    obtain ⟨load, rest⟩ := pair
    have store := reserved_eval placed sources .store stop (fun s => next ⟨load, s⟩) data rest
    exact store.trans
      (afterLoad_eval stop next data load (readReserved placed.frame .store tail rest))

private theorem both_checks (next : Selections placed.frame → Script bundle .empty Unit tail)
    (data : bundle.Data) (tr : OracleTranscript (bothSpec placed.frame tail)) :
    ((both placed sources (Batches.discard bundle ()) next).eval data tr).1 =
      (readBoth placed.frame tail tr).toOption.elim
        [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
        (fun path => ((next path.1).eval data path.2).1) := by
  rw [both_eval]
  cases readBoth placed.frame tail tr <;> rfl

private theorem bind_registration {s : OracleProtocolSpec} {X : Type}
    (first : Script bundle bundle X s)
    (next : X → Selections placed.frame → Script bundle .empty Unit tail)
    (data : bundle.Data)
    (tr : OracleTranscript (FreeM.append s fun _ => bothSpec placed.frame tail)) :
    let parts := Generic.Transcript.split s (fun _ => bothSpec placed.frame tail) tr
    let q := first.eval data parts.1
    ((first.bind fun x => both placed sources (Batches.discard bundle ()) (next x)).eval data tr).1 =
      q.1 ++ (readBoth placed.frame tail parts.2).toOption.elim
        [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
        (fun path => ((next q.2.1 path.1).eval q.2.2 path.2).1) := by
  intro parts q
  rw [← Generic.Transcript.append_split s (fun _ => bothSpec placed.frame tail) tr,
    Choreo.eval_bind]
  exact congrArg (fun checks => q.1 ++ checks)
    (both_checks placed sources (next q.2.1) q.2.2 parts.2)

end Registration

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle}

set_option maxHeartbeats 800000 in
private theorem build_one (placed : Placement view)
    (program : Memory.Bytecode.NativeConfiguration admitted)
    (configuration : program.configuration = placed.frame.registration.configuration)
    (scope : program.configuration.InScope = true)
    (noInteger : placed.frame.placement.integer.isSome = false)
    (src : Sources oracles.bundle) (samples : Selections placed.frame) :
    let first := noM (oracles := oracles) placed noInteger
    let p : Native oracles placed :=
      { program := program
        configuration := configuration
        scope := scope
        absent := noInteger
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    ∃ parts : CycleParts oracles placed.frame (register first src samples).gathers,
      cycleHost first src samples parts = p.host ∧
      ∀ access input, withoutM placed noInteger program configuration access src samples parts input =
        p.source.withSlots p.binding input (p.source.noIntegerScript noInteger access) := by
  intro first p
  have same : HEq p.registered (register first src samples) :=
    same_registration p.registered (register first src samples) p.families rfl rfl rfl rfl rfl rfl
  have built : ∃ parts : CycleParts oracles placed.frame (register first src samples).gathers,
      cycleHost first src samples parts = p.host :=
    realize (oracles := oracles) first src samples p.registered p.families same rfl
      p.host.native p.host.ports p.host.straddles p.host.nativeWire p.source.contract
  obtain ⟨parts, hostEq⟩ := built
  refine ⟨parts, hostEq, ?_⟩
  intro access input
  let source : CycleSource (cycleHost first src samples parts) placed :=
    ⟨parts.contract, program, configuration, rfl, layout first src samples⟩
  exact slots_eq p hostEq source (binding first src samples parts) rfl access input

set_option maxHeartbeats 800000 in
/-- Fix the native builder before seeing the outer input or any transcript. Read the
two reservations in order from the actual suffix of the outer batch. The error
holds either the rejected load or the preceding load selection and rejected store.
The success holds the selections and the untouched continuation transcript.

The response determines evaluation for arbitrary continuations. Given a common
suffix schedule, the checks of `fromOuter` are exactly the outer checks followed
by rejection or by the selected script on the outer result and returned data.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem outer_registration (placed : Placement view)
    (program : Memory.Bytecode.NativeConfiguration admitted)
    (configuration : program.configuration = placed.frame.registration.configuration)
    (scope : program.configuration.InScope = true)
    (noInteger : placed.frame.placement.integer.isSome = false)
    (pointer : Family → ℕ → ℕ) :
    let src := Placed.fixed placed program pointer
    let first := noM (oracles := oracles) placed noInteger
    let plan := fun samples : Selections placed.frame =>
      ({ program := program
         configuration := configuration
         scope := scope
         absent := noInteger
         load := samples.load.entry src
         store := samples.store.entry src
         loadKind := samples.load.kind src
         storeKind := samples.store.kind src
         layout := layout first src samples } : Native oracles placed)
    ∃ build : (∀ samples : Selections placed.frame,
        CycleParts oracles placed.frame (register first src samples).gathers),
      (∀ samples, cycleHost first src samples (build samples) = (plan samples).host ∧
        ∀ access input,
          withoutM placed noInteger program configuration access src samples (build samples) input =
            (plan samples).source.withSlots (plan samples).binding input
              ((plan samples).source.noIntegerScript noInteger access)) ∧
      ∀ (tail : OracleProtocolSpec) (data : oracles.bundle.Data)
        (tr : OracleTranscript (FreeM.append (OracleProtocolSpec.challenge
          (Fin (6 + admitted.logT) → F128) (hostProtocolSpec (outerShape admitted.logT) []))
          fun _ => bothSpec placed.frame tail)),
      let outer : Script oracles.bundle oracles.bundle (HostOutput (outerShape admitted.logT) [])
          (OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
            (hostProtocolSpec (outerShape admitted.logT) [])) :=
        Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
          hostProtocol (routedPart (bundle := oracles.bundle) (outerWitness placed program) tau)
            (shapes := []) noMembers ![0]
      let parts := Generic.Transcript.split (OracleProtocolSpec.challenge
        (Fin (6 + admitted.logT) → F128) (hostProtocolSpec (outerShape admitted.logT) []))
        (fun _ => bothSpec placed.frame tail) tr
      let q := outer.eval data parts.1
      let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) q.2.1
      let response := readBoth placed.frame tail parts.2
      (∀ (out : OracleBundle) (X : Type)
        (stop : Script oracles.bundle out X OracleProtocolSpec.done)
        (next : Selections placed.frame → Script oracles.bundle out X tail),
        (both placed src stop next).eval q.2.2 parts.2 =
          response.toOption.elim ((Choreo.check "misaligned value identity" false stop).eval
            q.2.2 ⟨⟩) (fun path => (next path.1).eval q.2.2 path.2)) ∧
      ∀ (access : Openings.ColumnAccess view)
        (follows : ∀ samples i, (withoutM placed noInteger program configuration access src
          samples (build samples) i).Follows tail),
      ((fromOuter placed noInteger program configuration access src build tail follows).eval
        data tr).1 =
        q.1 ++ response.toOption.elim [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
          (fun path => (((withoutM placed noInteger program configuration access src
            path.1 (build path.1) input).run tail (follows path.1 input)).eval q.2.2 path.2).1) := by
  intro src first plan
  have ready := build_one (oracles := oracles) placed program configuration scope noInteger src
  refine ⟨fun samples => (ready samples).choose, fun samples => (ready samples).choose_spec, ?_⟩
  intro tail data tr outer parts q input response
  constructor
  · intro out X stop next
    exact both_eval placed src stop next q.2.2 parts.2
  · intro access follows
    exact bind_registration (tail := tail) placed src outer (fun output samples =>
      let i := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) output
      (withoutM placed noInteger program configuration access src samples (ready samples).choose
        i).run tail (follows samples i)) data tr

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
