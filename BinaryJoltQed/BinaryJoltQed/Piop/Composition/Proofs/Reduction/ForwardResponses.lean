import BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestResponses

/-!
# Reading the selections of a supported honest crossing run

The point is read from the run before determining the honest message. Its
decoder chooses the transcript type for the coefficient draw. Each reservation
passes the same datum, incoming check flag and eventual outcome to its tail.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction OracleComp Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields ValueHolds cycleValueWord trueFields)
open Router.Slots.Virtual (RoutedGather)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private Reply readResponse readActive readReserved atSpec_rel afterLoad readBoth both_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private load_values store_values zero_block routed_message live_increment from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestSelections

variable {bundle out : OracleBundle} {Result : Type} {tail : OracleProtocolSpec}
    {frame : PlacedHeader} {family : Family}

/-- A challenge exposes its actual child run, including the final outcome. -/
private theorem draw_child {X : Type} (k : X → Script bundle out Result tail)
    (data : bundle.Data) (ok : Bool) :
    ∀ obs ∈ support ((Choreo.challenge X k).jointRunAux () data ok),
      ∃ x, ∃ child ∈ support ((k x).jointRunAux () data ok),
        obs = ⟨⟨x, child.1⟩, child.2⟩ := by
  intro obs run
  simp only [Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at run
  obtain ⟨x, _, child, supported, rfl⟩ := run
  exact ⟨x, child, supported, rfl⟩

/-- The child's transcript type depends on exactly the message computed at this prefix. -/
private theorem send_child {X : Type} {spec : X → OracleProtocolSpec}
    (msg : bundle.Data → X) (k : ∀ x, Script bundle out Result (spec x))
    (data : bundle.Data) (ok : Bool) :
    let code : Script bundle out Result (OracleProtocolSpec.message X spec) :=
      Choreo.send (P' := fun _ => Unit) X (fun w d => pure ⟨msg d, w⟩) k
    ∀ obs ∈ support (code.jointRunAux () data ok),
      ∃ child ∈ support ((k (msg data)).jointRunAux () data ok),
        obs = ⟨⟨msg data, child.1⟩, child.2⟩ := by
  intro code obs run
  simp only [code, Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind,
    mem_support_bind_iff, Choreo.support_simulateQ_liftChalMessage, mem_support_pure_iff] at run
  obtain ⟨child, supported, rfl⟩ := run
  exact ⟨child, supported, rfl⟩

/-- Eliminate the dependent decoder result before inspecting the next draw. -/
private theorem forward_decoded (active : (portGeometry frame).occupied family = true)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection frame family → Script bundle out Result tail)
    (data : bundle.Data) (point : Point frame family) (msg : Message family)
    (answer : Option (ValueFields F128)) (checked : decode family msg = answer)
    (sent : ValueFields F128) (good : answer = some sent) (ok : Bool) :
    let code := afterMessage stop (fun x => next ⟨some x, active.symm⟩) point msg answer checked
    ∀ obs ∈ support (code.jointRunAux () data ok),
      ∃ (coeff : Fin 3 → F128) (rest : OracleTranscript tail),
        let sel : Selection frame family :=
          ⟨some ⟨point, msg, sent, checked.trans good, coeff⟩, active.symm⟩
        readResponse (tail := tail) active point msg answer checked obs.1 = .ok (sel, rest) ∧
        ⟨rest, obs.2⟩ ∈ support ((next sel).jointRunAux () data ok) := by
  subst good
  intro code obs run
  let k := fun c : Fin 3 → F128 =>
    next ⟨some ⟨point, msg, sent, checked, c⟩, active.symm⟩
  obtain ⟨coeff, child, supported, rfl⟩ := draw_child k data ok obs run
  exact ⟨coeff, child.1, rfl, supported⟩

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (s : Sources bundle) (data : bundle.Data)

/-- Invert the challenge and the deterministic send. The message fixes the
type of the remaining transcript, which may depend on the decoder result. -/
private theorem forward_active (active : (portGeometry p.frame).occupied family = true)
    (valid : ∀ point : Point p.frame family,
      ∃ sent, decode family (honest p s family point data) = some sent)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection p.frame family → Script bundle out Result tail) (ok : Bool) :
    let code := one p s family stop fun x => next ⟨some x, active.symm⟩
    ∀ obs ∈ support (code.jointRunAux () data ok),
      ∃ (sel : Selection p.frame family) (rest : OracleTranscript tail),
        readActive (tail := tail) active obs.1 = .ok (sel, rest) ∧
        (∀ x ∈ sel.sample.toList, x.message = honest p s family x.point data) ∧
        ⟨rest, obs.2⟩ ∈ support ((next sel).jointRunAux () data ok) := by
  intro code obs run
  let resumeAt := fun (q : Point p.frame family) (m : Message family) =>
    afterMessage stop (fun x => next ⟨some x, active.symm⟩) q m (decode family m) rfl
  let sendAt : Point p.frame family → Script bundle out Result
      (OracleProtocolSpec.message (Message family) fun m => afterSpec tail (decode family m)) :=
    fun q => Choreo.send (P' := fun _ => Unit) (Message family)
      (fun w d => pure ⟨honest p s family q d, w⟩) (resumeAt q)
  obtain ⟨point, afterPoint, sentRun, rfl⟩ := draw_child sendAt data ok obs run
  obtain ⟨afterSend, child, rfl⟩ :=
    send_child (spec := fun m => afterSpec tail (decode family m))
      (honest p s family point) (resumeAt point) data ok afterPoint sentRun
  obtain ⟨sent, checked⟩ := valid point
  let msg := honest p s family point data
  obtain ⟨coeff, rest, read, resume⟩ :=
    forward_decoded active stop next data point msg (decode family msg) rfl sent checked ok
      afterSend child
  let sample : Sample p.frame family := ⟨point, msg, sent, checked, coeff⟩
  refine ⟨⟨some sample, active.symm⟩, rest, read, ?_, resume⟩
  intro x hx
  change x ∈ [sample] at hx
  rewrite [List.mem_singleton.mp hx]
  rfl

/-- Capacity controls both the script and the reader. Zero live rows in a
positive reservation still take the active branch. -/
private theorem forward_reserved (family : Family)
    (valid : ∀ point : Point p.frame family,
      ∃ sent, decode family (honest p s family point data) = some sent)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selection p.frame family → Script bundle out Result tail) (ok : Bool) :
    ∀ obs ∈ support ((reserved p s family stop next).jointRunAux () data ok),
      ∃ (sel : Selection p.frame family) (rest : OracleTranscript tail),
        readReserved p.frame family tail obs.1 = .ok (sel, rest) ∧
        (∀ x ∈ sel.sample.toList, x.message = honest p s family x.point data) ∧
        ⟨rest, obs.2⟩ ∈ support ((next sel).jointRunAux () data ok) := by
  refine atSpec_rel (Script bundle out Result)
    (fun spec => OracleTranscript spec → Reply p.frame family tail)
    (fun _ code read => ∀ obs ∈ support (code.jointRunAux () data ok),
      ∃ (sel : Selection p.frame family) (rest : OracleTranscript tail),
        read obs.1 = .ok (sel, rest) ∧
        (∀ x ∈ sel.sample.toList, x.message = honest p s family x.point data) ∧
        ⟨rest, obs.2⟩ ∈ support ((next sel).jointRunAux () data ok))
    ((portGeometry p.frame).occupied family = true) (oneSpec p.frame family tail) tail
    (fun h => one p s family stop fun x => next ⟨some x, h.symm⟩)
    (fun h => next ⟨none, (Bool.eq_false_iff.mpr h).symm⟩)
    (fun h => readActive (tail := tail) h)
    (fun h tr => .ok (⟨none, (Bool.eq_false_iff.mpr h).symm⟩, tr)) ?_ ?_
  · exact fun h => forward_active p s data h valid stop next ok
  · intro h obs run
    exact ⟨⟨none, (Bool.eq_false_iff.mpr h).symm⟩, obs.1, rfl,
      fun _ hx => (List.not_mem_nil hx).elim, run⟩

/-- The store run is the actual continuation of the extracted load selection. -/
private theorem forward_both
    (valid : ∀ f (point : Point p.frame f),
      ∃ sent, decode f (honest p s f point data) = some sent)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections p.frame → Script bundle out Result tail) (ok : Bool) :
    ∀ obs ∈ support ((both p s stop next).jointRunAux () data ok),
      ∃ (xs : Selections p.frame) (rest : OracleTranscript tail),
        readBoth p.frame tail obs.1 = .ok (xs, rest) ∧
        (∀ x ∈ xs.load.sample.toList, x.message = honest p s .load x.point data) ∧
        (∀ x ∈ xs.store.sample.toList, x.message = honest p s .store x.point data) ∧
        ⟨rest, obs.2⟩ ∈ support ((next xs).jointRunAux () data ok) := by
  intro obs run
  let store := fun load : Selection p.frame .load =>
    reserved p s .store stop fun st => next ⟨load, st⟩
  obtain ⟨load, middle, readLoad, hl, storeRun⟩ :=
    forward_reserved p s data .load (valid .load) stop store ok obs run
  obtain ⟨st, rest, readStore, hs, child⟩ :=
    forward_reserved p s data .store (valid .store) stop (fun st => next ⟨load, st⟩) ok
      ⟨middle, obs.2⟩ storeRun
  refine ⟨⟨load, st⟩, rest, ?_, hl, hs, child⟩
  unfold readBoth
  rw [readLoad]
  change afterLoad load (readReserved p.frame .store tail middle) = _
  change readReserved p.frame .store tail middle = .ok (st, rest) at readStore
  rewrite [readStore]
  rfl

variable (prog : Memory.Bytecode.NativeConfiguration admitted)

/-- The Boolean value identities imply successful decoding at every point
on this datum, including the inactive part of the allocated table. -/
private theorem checked_point
    (inside : ∀ g < (p.frame.census family).live,
      ((Placed.table p data family).row g).cycle < 2 ^ admitted.logT)
    (values : ValueHolds (Placed.table p data family) 0 (Placed.witness p prog data family))
    (point : Point p.frame family) :
    decode family (honest p (Placed.sources p prog data) family point data) =
      some (trueFields admitted.logT (shape p.frame family) (Placed.witness p prog data family)
        (records point) (theta point)) := by
  have zero : Straddle.valuePoly (shape p.frame family) (Placed.witness p prog data family)
      (records point) (theta point) = 0 := by
    unfold Straddle.valuePoly
    refine Finset.sum_eq_zero fun g hg => Finset.sum_eq_zero fun i hi => ?_
    have bit : (Placed.witness p prog data family).residual (shape p.frame family) g i = 0 :=
      values g (Finset.mem_range.mp hg) i (Finset.mem_range.mp hi)
    rw [bit, mul_zero]
  exact honest_checked p (Placed.sources p prog data) data point inside zero

/-- Every supported run determines checked samples at the points and triples
read from its own transcript. Each reservation contributes trace then RAM after
the unchanged M prefix. The unread suffix supports the same outcome without
requiring the continuation to accept. Live agreement suffices for a fixed route.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::queue`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem forward_responses (first : Earlier p.frame bundle admitted.logT)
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
      ∀ i < 128, (Placed.table p data .store).deltaColumn F128 g i = 0)
    (stop : Script bundle out Result OracleProtocolSpec.done)
    (next : Selections p.frame → Script bundle out Result tail) (ok : Bool) :
    let real := Placed.sources p prog data
    let chosen := fun (src : Sources bundle) (f : Family) (sel : Selection p.frame f) =>
      sel.sample.isSome = (p.frame.ranks f != 0) ∧
      ∀ x ∈ sel.sample.toList,
        x.message = honest p src f x.point data ∧
        x.message = honest p real f x.point data ∧
        decode f x.message = some x.sent ∧
        x.sent = trueFields admitted.logT (shape p.frame f) (Placed.witness p prog data f)
          (records x.point) (theta x.point)
    let residual := fun g : RoutedGather bundle => g.residual admitted.logT data
    let zeros := fun f : Family => if p.frame.ranks f != 0 then [(0 : F128), 0] else []
    let expected := (first.provider.toList.flatMap Join.Provider.gathers).map residual ++
      (zeros .load ++ zeros .store)
    let forward := fun src : Sources bundle =>
      ∀ obs ∈ support ((both p src stop next).jointRunAux () data ok),
        ∃ (xs : Selections p.frame) (rest : OracleTranscript tail),
          readBoth p.frame tail obs.1 = .ok (xs, rest) ∧
          chosen src .load xs.load ∧ chosen src .store xs.store ∧
          (register first src xs).gathers.map residual = expected ∧
          (∀ x ∈ xs.store.sample.toList,
            let fourth := x.message ⟨3, by decide⟩
            x.sent.delta = some fourth ∧
            fourth = (∑ g ∈ Finset.range (p.frame.census .store).live, ∑ i ∈ Finset.range 128,
              cubeWeight (records x.point) g * cubeWeight (theta x.point) i *
                (Placed.table p data .store).deltaColumn F128 g i) ∧
            ((p.frame.census .store).live = 0 → fourth = 0)) ∧
          (∀ publicSources : Sources bundle,
            (both p publicSources stop next).eval data obs.1 = (next xs).eval data rest) ∧
          ⟨rest, obs.2⟩ ∈ support ((next xs).jointRunAux () data ok)
    forward real ∧
      ∀ route : Family → ℕ → ℕ, (∀ f, ∀ g < (p.frame.census f).live,
        route f g = ((Placed.table p data f).row g).cycle) →
        forward (Placed.fixed p prog route) := by
  intro real chosen residual zeros expected forward
  have values (f : Family) :
      ValueHolds (Placed.table p data f) 0 (Placed.witness p prog data f) := by
    cases f with
    | load => exact load_values (Placed.reads p prog data .load) loads
    | store =>
      have valid : (Placed.table p data .store).Valid :=
        ⟨p.frame.census_live_le_ranks .store, p.frame.ranks_le_pow .store⟩
      exact store_values valid (Placed.reads p prog data .store) stores padding
  have checked (f : Family) (point : Point p.frame f) :=
    checked_point (family := f) p data prog (inside f) (values f) point
  have run (src : Sources bundle)
      (same : ∀ f (point : Point p.frame f),
        honest p src f point data = honest p real f point data)
      (ordered : ∀ xs : Selections p.frame,
        (register first src xs).gathers.map residual =
          (register first real xs).gathers.map residual) : forward src := by
    have valid (f : Family) (point : Point p.frame f) :
        ∃ sent, decode f (honest p src f point data) = some sent := by
      rw [same f point]
      exact ⟨_, checked f point⟩
    intro obs supported
    obtain ⟨xs, rest, read, hl, hs, resume⟩ :=
      forward_both p src data valid stop next ok obs supported
    have selected (f : Family) (sel : Selection p.frame f)
        (sent : ∀ x ∈ sel.sample.toList, x.message = honest p src f x.point data) :
        chosen src f sel := by
      refine ⟨sel.present, ?_⟩
      intro x hx
      have msg := (sent x hx).trans (same f x.point)
      refine ⟨sent x hx, msg, x.checked, Option.some.inj ?_⟩
      exact x.checked.symm.trans ((congrArg (decode f) msg).trans (checked f x.point))
    have load := selected .load xs.load hl
    have store := selected .store xs.store hs
    refine ⟨xs, rest, read, load, store, ?_, ?_, ?_, resume⟩
    · have gathers := reported_gathers p prog data first xs
      have zero := gathers.2.2 (fun x hx => (load.2 x hx).2.1)
        (fun x hx => (store.2 x hx).2.1)
      rw [zero_block xs.load, zero_block xs.store] at zero
      exact (ordered xs).trans (gathers.1.trans zero)
    · intro x hx fourth
      have msg := (store.2 x hx).2.1
      have fourth_eq : fourth = honest p real .store x.point data ⟨3, by decide⟩ :=
        congrArg (fun m : Message .store => m ⟨3, by decide⟩) msg
      have sum := fourth_eq.trans (live_increment p prog data x.point padding)
      have delta := ((reported_shares p prog data x).2.2.2 msg).2.2
      refine ⟨delta.trans (congrArg some fourth_eq.symm), sum, ?_⟩
      intro idle
      rw [sum, idle, Finset.range_zero, Finset.sum_empty]
    · intro publicSources
      rewrite [both_eval p publicSources stop next data obs.1, read]
      rfl
  refine ⟨run real (fun _ _ => rfl) (fun _ => rfl), ?_⟩
  intro route live
  exact run (Placed.fixed p prog route)
    (fun f point => routed_message (family := f) p prog data route (live f) point)
    (fun xs => (realize_live p prog first xs route data live).2.2.1)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
