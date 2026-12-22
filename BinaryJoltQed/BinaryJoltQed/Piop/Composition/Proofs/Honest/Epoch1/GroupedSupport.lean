import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange

/-!
# Honest support at the last crossing draw

The first three coordinates select the closing sample. The last two give the
native lanes. The grouped and slot observations share the entire unread prefix,
including its mix, and pass the same cumulative verdict to the continuation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp PFunctor Verifier Verifier.Transcript
open Straddle (Family ValueFields)
open VirtualOperands (ExitShape)
open Router.Slots (slotsNative)
open Router.Slots.Virtual (RoutedGather batchProtocolSpec configuredProtocolSpec
  prefixProtocolSpec prefixProtocol prefixClaims virtualOutput)
open FinalGather (groupedSpec)
open ActualGather (Decoded Five Triple Lanes triple lanes Unread exitOf)
open private draw_child from BinaryJoltQed.Piop.Composition.Proofs.Reduction.ForwardResponses
open private draw_step from BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestResponses

namespace GroupedSupport

variable {B D : OracleBundle} {Y : Type} {q : OracleProtocolSpec}

section Projection

variable {A V : Type} {s : OracleProtocolSpec}

private theorem bind_support (head : Script B B A s) (k : A → Script B D Y q)
    (d : B.Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((head.bind k).jointRunAux () d ok) ↔
      ∃ mid ∈ support (head.jointRunAux () d ok),
        ∃ last ∈ support ((k mid.2.1.1.1).jointRunAux mid.2.1.2 mid.2.1.1.2 mid.2.2.isSome),
          obs = ⟨Generic.Transcript.append s (fun _ => q) mid.1 last.1, last.2⟩ :=
  Choreo.mem_support_jointRunAux_bindPath_iff (p₂ := fun _ => q) head (fun _ => k) () d ok

-- Only the final pure return loses the tag. A failed prefix still returns its
-- prover claim and oracle data, even though the verifier result is absent.
private theorem project_done (z : Five) (value : V) (w : Unit) (d : B.Data) (ok : Bool) :
    let tagged : Script B B (Five × V) OracleProtocolSpec.done :=
      Choreo.done (z, value) (OracleMap.id B)
    let plain : Script B B V OracleProtocolSpec.done := Choreo.done value (OracleMap.id B)
    ∀ a ∈ support (tagged.jointRunAux w d ok),
      ∃ b ∈ support (plain.jointRunAux w d ok),
        a.1 = b.1 ∧ a.2.1.1 = ((z, b.2.1.1.1), b.2.1.1.2) ∧
          a.2.2.isSome = b.2.2.isSome := by
  intro tagged plain a ha
  simp only [tagged, Choreo.done, Choreo.jointRunAux_finish, mem_support_pure_iff] at ha
  subst a
  simp only [plain, Choreo.done, Choreo.jointRunAux_finish, mem_support_pure_iff]
  refine ⟨_, rfl, rfl, rfl, ?_⟩
  cases ok <;> rfl

private theorem project_body (body : Script B B A s) (report : A → V) (z : Five)
    (d : B.Data) (ok : Bool) :
    let tagged := body.bind fun x => Choreo.done (z, report x) (OracleMap.id B)
    let plain := body.bind fun x => Choreo.done (report x) (OracleMap.id B)
    ∀ a ∈ support (tagged.jointRunAux () d ok),
      ∃ b ∈ support (plain.jointRunAux () d ok),
        a.1 = b.1 ∧ a.2.1.1 = ((z, b.2.1.1.1), b.2.1.1.2) ∧
          a.2.2.isSome = b.2.2.isSome := by
  intro tagged plain a ha
  obtain ⟨mid, hm, last, hl, rfl⟩ := (bind_support body
    (fun x => Choreo.done (z, report x) (OracleMap.id B)) d ok a).mp ha
  obtain ⟨out, supported, same, claim, flag⟩ :=
    project_done (B := B) z (report mid.2.1.1.1) mid.2.1.2 mid.2.1.1.2 mid.2.2.isSome last hl
  refine ⟨⟨Generic.Transcript.append s (fun _ => OracleProtocolSpec.done) mid.1 out.1, out.2⟩,
    (bind_support body (fun x => Choreo.done (report x) (OracleMap.id B)) d ok _).mpr
      ⟨mid, hm, out, supported, rfl⟩, ?_, claim, flag⟩
  have tr := congrArg (Generic.Transcript.append s (fun _ => OracleProtocolSpec.done) mid.1) same
  exact tr

private theorem project_draw {e : ExitShape}
    (mix : Triple → Lanes → Script B B A (prefixProtocolSpec e))
    (report : Triple → Lanes → A → V)
    (joint : Script B B (Five × V) (groupedSpec e))
    (split : Triple → Script B B V (batchProtocolSpec e))
    (hj : joint = Choreo.challenge Five fun z =>
      (mix (triple z) (lanes z)).bind fun x =>
        Choreo.done (z, report (triple z) (lanes z) x) (OracleMap.id B))
    (hs : ∀ c, split c = Choreo.challenge Lanes fun l =>
      (mix c l).bind fun x => Choreo.done (report c l x) (OracleMap.id B))
    (d : B.Data) (ok : Bool) :
    ∀ a ∈ support (joint.jointRunAux () d ok),
      ∃ (z : Five) (t : OracleTranscript (Unread e)),
        ∃ m ∈ support ((split (triple z)).jointRunAux () d ok),
          a.1 = ⟨z, t⟩ ∧ m.1 = ⟨lanes z, t⟩ ∧
          a.2.1.1 = ((z, m.2.1.1.1), m.2.1.1.2) ∧ a.2.2.isSome = m.2.2.isSome := by
  subst joint
  intro a ha
  obtain ⟨z, child, run, rfl⟩ := draw_child
    (fun w : Five => (mix (triple w) (lanes w)).bind fun x =>
      Choreo.done (w, report (triple w) (lanes w) x) (OracleMap.id B)) d ok a ha
  obtain ⟨b, hb, same, claim, flag⟩ :=
    project_body (mix (triple z) (lanes z)) (report (triple z) (lanes z)) z d ok child run
  refine ⟨z, b.1, ⟨⟨lanes z, b.1⟩, b.2⟩, ?_, ?_, rfl, claim, flag⟩
  · rw [hs]
    exact draw_step (fun l => (mix (triple z) l).bind fun x =>
      Choreo.done (report (triple z) l x) (OracleMap.id B)) (lanes z) d b.1 ok b.2 hb
  · have tr := congrArg (fun t : OracleTranscript (Unread e) =>
      (⟨z, t⟩ : OracleTranscript (groupedSpec e))) same
    exact tr

end Projection

variable {a : Admitted} {view : Reduce.Cycles.TableView a B} {p : Placement view} {f : Family}

/-- Project the actual five-field draw to the slot observation. The unread
transcript includes the native multiplier and the one shared gather multiplier.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
theorem grouped_forward (u : Decoded p f) (d : B.Data) (ok : Bool) :
    ∀ mid ∈ support (u.grouped.jointRunAux () d ok),
      ∃ (z : Five) (t : OracleTranscript (Unread (exitOf p))),
        ∃ m ∈ support ((u.slots (u.sample (triple z))).jointRunAux () d ok),
          mid.1 = ⟨z, t⟩ ∧ m.1 = ⟨lanes z, t⟩ ∧
          mid.2.1.1 = ((z, m.2.1.1.1), m.2.1.1.2) ∧ mid.2.2.isSome = m.2.2.isSome := by
  let gs := fun c => u.gathers (u.sample c)
  exact project_draw (e := exitOf p) (V := ActualGather.Result p)
    (fun c l => prefixProtocol (slotsNative u.routing u.input l) a.logT (gs c) (exitOf p)
      (prefixClaims u.input l (gs c)))
    (fun c l => virtualOutput (exit := exitOf p) u.input l (gs c)) u.grouped
    (fun c => u.slots (u.sample c)) rfl (fun _ => rfl) d ok

-- Read the supported claim before specializing the slot and grouped scripts.
private theorem slot_return (z : Five) (t : OracleTranscript (Unread (exitOf p)))
    (s : Script B B (ActualGather.Result p) (batchProtocolSpec (exitOf p)))
    (g : Script B B (Five × ActualGather.Result p) (groupedSpec (exitOf p)))
    (count : ℕ) (d : B.Data) (ok : Bool)
    (facts : let r := s.eval d ⟨lanes z, t⟩
      g.eval d ⟨z, t⟩ = (r.1, (z, r.2.1), r.2.2) ∧ r.2.2 = d ∧
      r.2.1.claims.laneCoefficients = lanes z ∧ r.2.1.count = count) :
    ∀ m ∈ support (s.jointRunAux () d ok), m.1 = ⟨lanes z, t⟩ →
      m.2.1.1.2 = d ∧ m.2.1.1.1.claims.laneCoefficients = lanes z ∧
        m.2.1.1.1.count = count := by
  intro m run slot
  have reported : m.2.1.1 = (s.eval d m.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim s () d ok m run
  rewrite [slot] at reported
  rewrite [reported]
  exact facts.2

/-- Split the retained run on its actual transcript. The triple determines
the selections and the remaining two coordinates are the returned lanes.
No premise concerns the truth of the slot claims or the incoming flag. -/
theorem retained_forward (u : Decoded p f)
    (next : Selections p.frame → ActualGather.Result p → Script B D Y q)
    (d : B.Data) (ok : Bool) :
    ∀ obs ∈ support ((u.retained next).jointRunAux () d ok),
      ∃ (z : Five) (t : OracleTranscript (Unread (exitOf p))),
        let xs := u.selections (triple z)
        ∃ m ∈ support ((u.slots (u.sample (triple z))).jointRunAux () d ok),
          ∃ last ∈ support ((next xs m.2.1.1.1).jointRunAux () m.2.1.1.2 m.2.2.isSome),
            m.1 = ⟨lanes z, t⟩ ∧ m.2.1.1.2 = d ∧
            m.2.1.1.1.claims.laneCoefficients = lanes z ∧
            m.2.1.1.1.count = (u.gathers (u.sample (triple z))).length ∧
            obs = ⟨Generic.Transcript.append (groupedSpec (exitOf p)) (fun _ => q)
              ⟨z, t⟩ last.1, last.2⟩ := by
  intro obs supported
  let k := fun y : Five × ActualGather.Result p => next (u.selections (triple y.1)) y.2
  obtain ⟨mid, hm, last, hl, eq⟩ := (bind_support u.grouped k d ok obs).mp supported
  obtain ⟨z, t, m, run, tr, slot, claim, flag⟩ := grouped_forward u d ok mid hm
  have unit : mid.2.1.2 = () := Subsingleton.elim _ _
  rw [claim, flag, unit] at hl
  rw [tr] at eq
  refine ⟨z, t, m, run, last, hl, slot, ?_⟩
  obtain ⟨kept, coeff, count⟩ :=
    slot_return (p := p) z t (u.slots (u.sample (triple z))) u.grouped
      (u.gathers (u.sample (triple z))).length d ok (u.slot_eval d z t) m run slot
  exact ⟨kept, coeff, count, eq⟩

-- Transport the transcript and the full return together. The option on the
-- verifier side changes type too, so retain its flag across the transport.
private theorem reindex {s t : OracleProtocolSpec} {V W : Type}
    (plain : Script B B V s) (configured : Script B B W t)
    (wire : s = t) (out : V = W) (same : HEq configured plain)
    (d : B.Data) (ok : Bool) :
    ∀ raw ∈ support (plain.jointRunAux () d ok),
      ∃ m ∈ support (configured.jointRunAux () d ok),
        m.1 = GroupedSlots.pull wire raw.1 ∧ m.2.1.1.1 = cast out raw.2.1.1.1 ∧
        m.2.1.1.2 = raw.2.1.1.2 ∧ m.2.2.isSome = raw.2.2.isSome := by
  subst t W
  have eq : configured = plain := eq_of_heq same
  subst configured
  exact fun raw run => ⟨raw, run, rfl, rfl, rfl, rfl⟩

private theorem batch_wire (e : ExitShape) (gs : List (RoutedGather B)) (present : gs ≠ []) :
    batchProtocolSpec e = configuredProtocolSpec e gs := by
  cases gs with
  | nil => exact (present rfl).elim
  | cons => rfl

open GroupedSlots (Gs slots resume result_eq)
open Commitment (Closing decodedReply)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1000000 in
/-- The decoded closing reply passes exactly the configured return to its
selection-indexed callback. The grouped transcript keeps the original draw
and suffix, even when the incoming flag or a later check is false.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem configured_forward (p : Placement view) (n : Memory.Bytecode.NativeConfiguration a)
    (c : Closing p) (history : FinalGather.History p.frame f)
    (x : Point p.frame f) (msg : Message f) (sent : ValueFields F128)
    (good : decode f msg = some sent)
    (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B D Y q)
    (d : B.Data) (ok : Bool) :
    let u := decodedReply p n c history x msg sent good
    ∀ obs ∈ support ((u.retained (resume p n c occ k)).jointRunAux () d ok),
      ∃ (z : Five) (t : OracleTranscript (Unread (exitOf p))),
        let xs := u.selections (triple z)
        ∃ wire : batchProtocolSpec (exitOf p) = configuredProtocolSpec (exitOf p) (Gs p n c xs),
          ∃ raw ∈ support ((u.slots (u.sample (triple z))).jointRunAux () d ok),
            ∃ m ∈ support ((slots p n c xs).jointRunAux () d ok),
              ∃ last ∈ support ((k xs m.2.1.1.1).jointRunAux () m.2.1.1.2 m.2.2.isSome),
                raw.1 = ⟨lanes z, t⟩ ∧ m.1 = GroupedSlots.pull wire raw.1 ∧
                m.2.1.1.1 = cast (result_eq p n c occ xs) raw.2.1.1.1 ∧
                m.2.1.1.2 = raw.2.1.1.2 ∧ raw.2.1.1.2 = d ∧
                m.2.2.isSome = raw.2.2.isSome ∧
                raw.2.1.1.1.claims.laneCoefficients = lanes z ∧
                raw.2.1.1.1.count = (Gs p n c xs).length ∧
                obs = ⟨Generic.Transcript.append (groupedSpec (exitOf p)) (fun _ => q)
                  ⟨z, t⟩ last.1, last.2⟩ := by
  intro u obs supported
  obtain ⟨z, t, raw, hr, last, hl, tr, kept, coeff, count, eq⟩ :=
    retained_forward u (resume p n c occ k) d ok obs supported
  let xs := u.selections (triple z)
  have wire := batch_wire (exitOf p) (Gs p n c xs) (GroupedSlots.nonempty p n c occ xs)
  let stop : Script B B (ActualGather.Result p) OracleProtocolSpec.done :=
    Choreo.done raw.2.1.1.1 (OracleMap.id B)
  have same := (u.configured stop (triple z)).2
  obtain ⟨m, hm, transcript, output, data, flag⟩ :=
    reindex (u.slots (u.sample (triple z))) (slots p n c xs) wire (result_eq p n c occ xs)
      same d ok raw hr
  refine ⟨z, t, wire, raw, hr, m, hm, last, ?_, tr, transcript, output, data, kept, flag,
    coeff, count, eq⟩
  rw [output, data, flag]
  exact hl

end GroupedSupport

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
