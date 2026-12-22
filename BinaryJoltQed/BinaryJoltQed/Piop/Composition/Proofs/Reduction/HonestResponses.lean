import BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration

/-!
# Honest crossing responses on typed transcripts

At a fixed datum each occupied family sends its value vector after the point
draw. Successful decoding exposes the coefficient draw. The reader recovers
the checked selections and leaves the suffix intact. The honest run extends
any supported continuation outcome, preserving its incoming check flag.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields cycleValueWord)
open Router.Slots.Virtual (RoutedGather)
open private Reply readResponse readActive readReserved atSpec_rel afterLoad readBoth both_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration

variable {bundle out : OracleBundle} {Result : Type} {tail : OracleProtocolSpec}
    {frame : PlacedHeader} {family : Family}

/-- The free challenge query can return any specified value at this node. -/
private theorem draw_step {X : Type} (k : X → Script bundle out Result tail)
    (x : X) (data : bundle.Data) (rest : OracleTranscript tail) (ok : Bool)
    (r : ((Result × out.Data) × Unit) × Option (Result × out.Data))
    (run : ⟨rest, r⟩ ∈ support ((k x).jointRunAux () data ok)) :
    ⟨⟨x, rest⟩, r⟩ ∈ support ((Choreo.challenge X k).jointRunAux () data ok) := by
  simp only [Choreo.jointRunAux, mem_support_bind_iff, Choreo.support_drawRootChal,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff]
  exact ⟨x, Set.mem_univ _, ⟨rest, r⟩, run, rfl⟩

/-- The deterministic send reads just the data and the preceding prefix.
Its dependent continuation is indexed by the message it actually produced. -/
private theorem send_step {X : Type} {spec : X → OracleProtocolSpec}
    (msg : bundle.Data → X) (k : ∀ x, Script bundle out Result (spec x))
    (data : bundle.Data) (rest : OracleTranscript (spec (msg data))) (ok : Bool)
    (r : ((Result × out.Data) × Unit) × Option (Result × out.Data))
    (run : ⟨rest, r⟩ ∈ support ((k (msg data)).jointRunAux () data ok)) :
    let code : Script bundle out Result (OracleProtocolSpec.message X spec) :=
      Choreo.send (P' := fun _ => Unit) X (fun w d => pure ⟨msg d, w⟩) k
    ⟨⟨msg data, rest⟩, r⟩ ∈ support (code.jointRunAux () data ok) := by
  intro code
  simp only [code, Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind,
    mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage, mem_support_pure_iff]
  exact ⟨⟨rest, r⟩, run, rfl⟩

/-- Eliminate the decoder result before constructing a coefficient transcript.
The rejected branch has no such transcript. -/
private theorem decoded_step (active : (portGeometry frame).occupied family = true)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection frame family → Script bundle out Result tail)
    (data : bundle.Data) (point : Point frame family) (msg : Message family)
    (answer : Option (ValueFields F128)) (checked : decode family msg = answer)
    (sent : ValueFields F128) (good : answer = some sent) (coeff : Fin 3 → F128)
    (rest : OracleTranscript tail) :
    let sel : Selection frame family :=
      ⟨some ⟨point, msg, sent, checked.trans good, coeff⟩, active.symm⟩
    let code := afterMessage stop (fun x => next ⟨some x, active.symm⟩) point msg answer checked
    ∃ tr : OracleTranscript (afterSpec tail answer),
      readResponse (tail := tail) active point msg answer checked tr = .ok (sel, rest) ∧
      ∀ ok r, ⟨rest, r⟩ ∈ support ((next sel).jointRunAux () data ok) →
        ⟨tr, r⟩ ∈ support (code.jointRunAux () data ok) := by
  subst good
  intro sel code
  refine ⟨⟨coeff, rest⟩, rfl, ?_⟩
  exact fun ok r run => draw_step (fun c => next
    ⟨some ⟨point, msg, sent, checked, c⟩, active.symm⟩) coeff data rest ok r run

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (s : Sources bundle) (data : bundle.Data)

private theorem active_step (active : (portGeometry p.frame).occupied family = true)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection p.frame family → Script bundle out Result tail)
    (sample : Sample p.frame family)
    (hon : sample.message = honest p s family sample.point data) (rest : OracleTranscript tail) :
    let sel : Selection p.frame family := ⟨some sample, active.symm⟩
    let code := one p s family stop fun x => next ⟨some x, active.symm⟩
    ∃ tr : OracleTranscript (oneSpec p.frame family tail),
      readActive (tail := tail) active tr = .ok (sel, rest) ∧
      ∀ ok r, ⟨rest, r⟩ ∈ support ((next sel).jointRunAux () data ok) →
        ⟨tr, r⟩ ∈ support (code.jointRunAux () data ok) := by
  obtain ⟨point, msg, sent, checked, coeff⟩ := sample
  change msg = honest p s family point data at hon
  subst msg
  intro sel code
  let value := honest p s family point
  let resumeAt := fun (q : Point p.frame family) (m : Message family) =>
    afterMessage stop (fun x => next ⟨some x, active.symm⟩) q m (decode family m) rfl
  obtain ⟨tr, read, extend⟩ := decoded_step active stop next data point (value data)
    (decode family (value data)) rfl sent checked coeff rest
  refine ⟨⟨point, value data, tr⟩, read, ?_⟩
  intro ok r run
  let child : Point p.frame family → Script bundle out Result
      (OracleProtocolSpec.message (Message family) fun m => afterSpec tail (decode family m)) :=
    fun q => Choreo.send (P' := fun _ => Unit) (Message family)
      (fun w d => pure ⟨honest p s family q d, w⟩) (resumeAt q)
  exact draw_step child point data ⟨value data, tr⟩ ok r
    (send_step (spec := fun m => afterSpec tail (decode family m)) value (resumeAt point)
      data tr ok r (extend ok r run))

private theorem reserved_step (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection p.frame family → Script bundle out Result tail)
    (sel : Selection p.frame family)
    (hon : ∀ x ∈ sel.sample.toList, x.message = honest p s family x.point data)
    (rest : OracleTranscript tail) :
    ∃ tr : OracleTranscript (reservedSpec p.frame family tail),
      readReserved p.frame family tail tr = .ok (sel, rest) ∧
      ∀ ok r, ⟨rest, r⟩ ∈ support ((next sel).jointRunAux () data ok) →
        ⟨tr, r⟩ ∈ support ((reserved p s family stop next).jointRunAux () data ok) := by
  refine atSpec_rel (Script bundle out Result)
    (fun spec => OracleTranscript spec → Reply p.frame family tail)
    (fun spec code read => ∃ tr : OracleTranscript spec, read tr = .ok (sel, rest) ∧
      ∀ ok r, ⟨rest, r⟩ ∈ support ((next sel).jointRunAux () data ok) →
        ⟨tr, r⟩ ∈ support (code.jointRunAux () data ok))
    ((portGeometry p.frame).occupied family = true) (oneSpec p.frame family tail) tail
    (fun h => one p s family stop fun x => next ⟨some x, h.symm⟩)
    (fun h => next ⟨none, (Bool.eq_false_iff.mpr h).symm⟩)
    (fun h => readActive (tail := tail) h)
    (fun h tr => .ok (⟨none, (Bool.eq_false_iff.mpr h).symm⟩, tr)) ?_ ?_
  · intro active
    obtain ⟨opt, present⟩ := sel
    cases opt with
    | none => exact (Bool.false_ne_true (present.trans active)).elim
    | some x => exact active_step p s data active stop next x (hon x List.mem_cons_self) rest
  · intro missing
    obtain ⟨opt, present⟩ := sel
    cases opt with
    | none => exact ⟨rest, rfl, fun _ _ run => run⟩
    | some x => exact (missing present.symm).elim

/-- Compose the two dependent readers with the very same continuation.
The outer load step sees the store script, never a future store response. -/
private theorem both_steps (xs : Selections p.frame)
    (hl : ∀ x ∈ xs.load.sample.toList, x.message = honest p s .load x.point data)
    (hs : ∀ x ∈ xs.store.sample.toList, x.message = honest p s .store x.point data)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections p.frame → Script bundle out Result tail) (rest : OracleTranscript tail) :
    ∃ tr : OracleTranscript (bothSpec p.frame tail),
      readBoth p.frame tail tr = .ok (xs, rest) ∧
      (∀ publicSources : Sources bundle,
        (both p publicSources stop next).eval data tr = (next xs).eval data rest) ∧
      ∀ ok r, ⟨rest, r⟩ ∈ support ((next xs).jointRunAux () data ok) →
        ⟨tr, r⟩ ∈ support ((both p s stop next).jointRunAux () data ok) := by
  let store := fun load : Selection p.frame .load =>
    reserved p s .store stop fun st => next ⟨load, st⟩
  obtain ⟨middle, readStore, sendStore⟩ := reserved_step p s data stop
    (fun st => next ⟨xs.load, st⟩) xs.store hs rest
  obtain ⟨tr, readLoad, sendLoad⟩ := reserved_step p s data stop store xs.load hl middle
  have read : readBoth p.frame tail tr = .ok (xs, rest) := by
    unfold readBoth
    rw [readLoad]
    change afterLoad xs.load (readReserved p.frame .store tail middle) = _
    rewrite [readStore]
    rfl
  refine ⟨tr, read, ?_, fun ok r run => sendLoad ok r (sendStore ok r run)⟩
  intro publicSources
  rewrite [both_eval p publicSources stop next data tr, read]
  rfl

/-- For every pair of draws, the same checked selections work for every
continuation and every unread suffix. On these transcripts the public
evaluation resumes at that suffix. The support assertion uses the prover
on the placed data and makes no acceptance assumption about the suffix.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem honest_responses (prog : Memory.Bytecode.NativeConfiguration admitted)
    (first : Earlier p.frame bundle admitted.logT)
    (points : (f : Family) → Point p.frame f) (coeff : Family → Fin 3 → F128)
    (inside : ∀ f, ∀ g < (p.frame.census f).live,
      ((Placed.table p data f).row g).cycle < 2 ^ admitted.logT)
    (loads : ∀ g h j, (p.frame.census .load).unrank g = some (h, j) →
      cycleValueWord .load (Placed.cycle p prog data ((Placed.table p data .load).row g).cycle) =
        Straddle.resultWord (Family.load.pair h) (Placed.oldPair p prog data .load g))
    (stores : ∀ g h j, (p.frame.census .store).unrank g = some (h, j) → ∀ lane < 2, ∀ z < 64,
      (Placed.table p data .store).deltaColumn F128 g (64 * lane + z) =
        Straddle.boolF ((Straddle.deltaWord (Family.store.pair h) (Placed.oldPair p prog data .store g)
          (cycleValueWord .store (Placed.cycle p prog data ((Placed.table p data .store).row g).cycle))
          lane).getLsbD z))
    (padding : ∀ g, (p.frame.census .store).live ≤ g → g < p.frame.ranks .store →
      ∀ i < 128, (Placed.table p data .store).deltaColumn F128 g i = 0) :
    let real := Placed.sources p prog data
    let chosen := fun (f : Family) (sel : Selection p.frame f) =>
      ∀ x ∈ sel.sample.toList, x.point = points f ∧ x.coefficients = coeff f ∧
        x.message = honest p real f (points f) data
    let residual := fun g : RoutedGather bundle => g.residual admitted.logT data
    let zeros := fun f : Family => if p.frame.ranks f != 0 then [(0 : F128), 0] else []
    let expected := (first.provider.toList.flatMap Join.Provider.gathers).map residual ++
      (zeros .load ++ zeros .store)
    let realizes := fun (xs : Selections p.frame) (src : Sources bundle) =>
      (register first src xs).gathers.map residual = expected ∧
      ∀ {target : OracleBundle} {Y : Type} {spec : OracleProtocolSpec}
        (stop : Script bundle target Y OracleProtocolSpec.done)
        (next : Selections p.frame → Script bundle target Y spec) (rest : OracleTranscript spec),
        ∃ tr : OracleTranscript (bothSpec p.frame spec),
          readBoth p.frame spec tr = .ok (xs, rest) ∧
          (∀ publicSources : Sources bundle,
            (both p publicSources stop next).eval data tr = (next xs).eval data rest) ∧
          ∀ ok r, ⟨rest, r⟩ ∈ support ((next xs).jointRunAux () data ok) →
            ⟨tr, r⟩ ∈ support ((both p src stop next).jointRunAux () data ok)
    ∃ xs : Selections p.frame,
      chosen .load xs.load ∧ chosen .store xs.store ∧ realizes xs real ∧
      ∀ route : Family → ℕ → ℕ, (∀ f, ∀ g < (p.frame.census f).live,
        route f g = ((Placed.table p data f).row g).cycle) →
        realizes xs (Placed.fixed p prog route) := by
  intro real chosen residual zeros expected realizes
  obtain ⟨xs, load, store, sums, routes, _⟩ :=
    honest_selections p prog data first points coeff inside loads stores padding
  have hl : chosen .load xs.load := fun x hx =>
    ⟨(load x hx).1, (load x hx).2.1, (load x hx).2.2.1⟩
  have hs : chosen .store xs.store := fun x hx =>
    ⟨(store x hx).1, (store x hx).2.1, (store x hx).2.2.1⟩
  have run (src : Sources bundle)
      (same : ∀ f, honest p src f (points f) data = honest p real f (points f) data)
      (ordered : (register first src xs).gathers.map residual = expected) : realizes xs src := by
    have sent (f : Family) (sel : Selection p.frame f) (h : chosen f sel)
        (x : Sample p.frame f) (hx : x ∈ sel.sample.toList) :
        x.message = honest p src f x.point data := by
      rw [(h x hx).1]
      exact (h x hx).2.2.trans (same f).symm
    refine ⟨ordered, ?_⟩
    intro target Y spec stop next rest
    exact both_steps p src data xs (sent .load xs.load hl) (sent .store xs.store hs) stop next rest
  refine ⟨xs, hl, hs, run real (fun _ => rfl) sums, ?_⟩
  intro route live
  exact run (Placed.fixed p prog route) (routes route live).1 (routes route live).2

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
