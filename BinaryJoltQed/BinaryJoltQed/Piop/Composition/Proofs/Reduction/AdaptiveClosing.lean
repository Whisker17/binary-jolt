import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BudgetSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.InactiveStore

/-!
# Adaptive crossing replies at the evaluated slot return

The value point protects a polynomial on the incoming datum. The message
can depend on the point, but the earlier residual sum cannot. A store opens
the unscaled fourth field on the original cells. An earlier load uses its
own triple, and only the final reply shares a draw with the native lanes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open private Native.digits_bound from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native

namespace CrossingRegistration

open private residual_vertex weight_degree total_zero from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.InactiveStore
open private Placed.push_live from BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting
open private gather_bound from BinaryJoltQed.Piop.Composition.Proofs.Reduction.ClosingPrice
open private Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

namespace AdaptiveClosing

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Router.Slots (Checked Errors)
open Router.Slots.Virtual (RoutedGather)
open Router.Cycles
open ActualGather (Decoded Five Triple Unread exitOf lanes triple)
open FinalGather (History)
open Commitment (Closing decodedReply afterClosing closingReply closingUniform bothReplies)
open BudgetSlots (closingRate closingPrice earlierRate earlierPrice)
open Straddle (Family ValueFields valuePoly)
open Integer.Front (vertex)
open Reduce.Ports.Epoch1 (placedRows selector)
open Memory.Bytecode.HostComposition (errors)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {a : Admitted} {B D : OracleBundle} {view : Reduce.Cycles.TableView a B}
    {s : Spec.Epoch1.Shape} {f : Family} {q : OracleProtocolSpec} {Y : Type}
    (p : Placement view) (n : Memory.Bytecode.NativeConfiguration a) (d : B.Data)

/-- At a store this is exactly the unmasked residual of the original tensor. -/
def residual (f : Family) (x : Point p.frame f) : F128 :=
  valuePoly (shape p.frame f) (Placed.witness p n d f) (records x) (theta x)

/-- All three consequences belong to the same point draw. -/
structure Truth (f : Family) : Prop where
  identity : ∀ x, residual p n d f x = 0
  equations : Straddle.ValueHolds (Placed.table p d f) 0 (Placed.witness p n d f)
  padding : f = .store → ∀ g, selector (.ofPlaced p.frame) .store g = 0 →
    (placedRows p.frame (p.bit d) .store g).delta = 0

theorem of_identity (allPoints : ∀ x, residual p n d f x = 0) : Truth p n d f := by
  refine ⟨allPoints, ?_, ?_⟩
  · intro g hg i hi
    let rank : Fin (2 ^ p.frame.logRecords f) := ⟨g, hg⟩
    let bit : Fin (2 ^ f.valueBits) := ⟨i, hi⟩
    let x : Point p.frame f := Fin.append (vertex rank) (vertex bit)
    have recs : records x = vertex rank := funext fun j =>
      Fin.append_left (vertex rank) (vertex bit) j
    have word : theta x = vertex bit := funext fun j =>
      Fin.append_right (vertex rank) (vertex bit) j
    have zero := allPoints x
    rw [residual, recs, word] at zero
    exact (residual_vertex (shape p.frame f) (Placed.witness p n d f) rank bit).symm.trans zero
  · intro eq
    subst f
    exact inactive_store_of_identity p n d allPoints

private theorem degree (f : Family) :
    Integer.Records.DrawProof.Low (p.frame.logRecords f + f.valueBits)
      (fun x : Point p.frame f => residual p n d f x) := by
  unfold residual valuePoly
  refine Integer.Records.DrawProof.Low.sum _ fun g => ?_
  refine Integer.Records.DrawProof.Low.sum _ fun i => ?_
  have rank := weight_degree (m := p.frame.logRecords f) (Fin.castAdd f.valueBits) g
  have word := weight_degree (m := f.valueBits) (Fin.natAdd (p.frame.logRecords f)) i
  exact (rank.mul word).scale ((Placed.witness p n d f).residual (shape p.frame f) g i)

/-- A false fixed prior makes the event empty. Otherwise failure of any
vertex equation or of the identity itself witnesses a nonzero polynomial. -/
theorem point_bound (f : Family) (keep : Prop) (bad : ¬ (keep ∧ Truth p n d f)) :
    Pr{let x ← $ᵗ (Point p.frame f)}[keep ∧ residual p n d f x = 0] ≤
      Ledger.nodeError (p.frame.logRecords f + f.valueBits) := by
  by_cases held : keep
  · obtain ⟨poly, deg, evaluates⟩ := degree p n d f
    have nz : poly ≠ 0 := by
      intro zero
      apply bad
      refine ⟨held, of_identity p n d fun x => ?_⟩
      exact (evaluates x).symm.trans (by rw [zero, map_zero])
    refine le_trans ?_ (prEvent_eval_eq_zero_univ_le_div poly nz deg)
    exact prEvent_mono _ _ _ fun x h => (evaluates x).trans h.2
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => held h.1).trans_le bot_le

private theorem load_inside (i : ℕ) :
    ((Placed.table p d .load).row i).cycle < 2 ^ a.logT := by
  let read := fun digit => p.frame.readRecord (p.witness d) (.crossing (.cycle .load i digit))
  have bound := Native.digits_bound read (Spec.straddleWidths p.frame.logT) 0
  simp only [Nat.zero_add, pow_zero, Spec.straddleSum] at bound
  change Spec.readPointer (Spec.straddleWidths p.frame.logT) read < 2 ^ a.logT
  rw [← p.trace, Spec.readPointer, Spec.pointerIndicators, List.map_map]
  exact bound

private theorem load_zero (x : Point p.frame .load) (m : Message .load)
    (sent : ValueFields F128) (ok : decode .load m = some sent)
    (shares : sent.discrepancy (Commitment.replyFields p n .load x d) = 0) :
    residual p n d .load x = 0 := by
  have valid : (shape p.frame .load).Valid :=
    ⟨p.frame.census_live_le_ranks .load, p.frame.ranks_le_pow .load⟩
  have identity := Straddle.trueFields_total a.logT (shape p.frame .load)
    (Placed.witness p n d .load) valid (fun i _ => load_inside p d i) (records x) (theta x)
  have absentDelta : sent.delta = Option.none := by
    have absent := Straddle.readValues_delta (family := .load) (values := List.ofFn m)
      (sent := sent) ok
    cases h : sent.delta with
    | none => rfl
    | some v => rw [h] at absent; cases absent
  refine identity.symm.trans (total_zero
    (Straddle.readValues_total (family := .load) (values := List.ofFn m) (sent := sent) ok)
    shares ?_)
  exact congrArg (fun v : Option F128 => v.getD 0) absentDelta

/-- The incoming native claim and the sum of all earlier gathers, including
the preceding load when present. Neither depends on the closing point. -/
def Keep (c : Closing p) (pre : List (RoutedGather B)) : Prop :=
  (c.input, d) ∈ Router.Slots.inputLanguage c.routing ∧
    (pre.map fun g => g.residual a.logT d).sum = 0

def Prior (c : Closing p) (h : History p.frame f) : Prop :=
  Keep p d c (h.earlier c.first (Placed.fixed p n c.route))

variable {p}

/-- Only the closing store adds an opening obligation to the slot language. -/
def Extra : {f : Family} → Decoded p f → Prop
  | .load, _ => True
  | .store, u => StoreOpening p d u.x u.sent

def Mid (u : Decoded p f) (y : Five × ActualGather.Result p) (data : B.Data) : Prop :=
  (y.2, data) ∈ Router.Slots.Virtual.outputLanguage u.routing
    (u.gathers (u.sample (triple y.1))) (exitOf p) ∧ Extra d u

variable [Choreo.HasUniformChallenges q]
    (next : Selections p.frame → ActualGather.Result p → Script B D Y q)
    (post : Y → D.Data → Prop) (cost : Errors q)

/-- The continuation is requested only for the actual slot evaluation, with
the exact lanes and count, on a passing prefix. Its root must protect the
output language and, for a store, the opening on these very cells. -/
def AtSlot (u : Decoded p f) : Prop :=
  ∀ (z : Five) (t : OracleTranscript (Unread (exitOf p))),
    let last := u.sample (triple z)
    let run := (u.slots last).eval d ⟨lanes z, t⟩
    (∀ chk ∈ run.1, chk.holds = true) → run.2.2 = d →
    run.2.1.claims.laneCoefficients = lanes z → run.2.1.count = (u.gathers last).length →
    Checked (next (u.selections (triple z)) run.2.1) run.2.2
      (Mid d u (z, run.2.1) run.2.2) post cost

private theorem retained (u : Decoded p f) (state : Prop)
    (first : Checked u.grouped d state (Mid d u) (FinalGather.charges f (exitOf p)))
    (later : AtSlot d next post cost u) :
    Checked (u.retained next) d state post
      (errors (p := FinalGather.groupedSpec (exitOf p)) (FinalGather.charges f (exitOf p)) cost) := by
  have bindSlots (split : Five → Script B B (ActualGather.Result p)
        (Router.Slots.Virtual.batchProtocolSpec (exitOf p)))
      (joint : Script B B (Five × ActualGather.Result p) (FinalGather.groupedSpec (exitOf p)))
      (facts : ∀ z (t : OracleTranscript (Unread (exitOf p))),
        let run := (split z).eval d ⟨lanes z, t⟩
        joint.eval d ⟨z, t⟩ = (run.1, (z, run.2.1), run.2.2) ∧
        run.2.2 = d ∧ run.2.1.claims.laneCoefficients = lanes z ∧
        run.2.1.count = (u.gathers (u.sample (triple z))).length)
      (cert : Checked joint d state (Mid d u) (FinalGather.charges f (exitOf p)))
      (step : ∀ z (t : OracleTranscript (Unread (exitOf p))),
        let run := (split z).eval d ⟨lanes z, t⟩
        (∀ chk ∈ run.1, chk.holds = true) → run.2.2 = d →
        run.2.1.claims.laneCoefficients = lanes z →
        run.2.1.count = (u.gathers (u.sample (triple z))).length →
        Checked (next (u.selections (triple z)) run.2.1) run.2.2
          (Mid d u (z, run.2.1) run.2.2) post cost) :
      Checked (joint.bind fun y => next (u.selections (triple y.1)) y.2) d state post
        (errors (FinalGather.charges f (exitOf p)) cost) := by
    refine Router.Slots.Checked.bind_evaluated (s := joint) (q := q)
      (k := fun y => next (u.selections (triple y.1)) y.2) (cost := cost) cert ?_
    rintro ⟨z, t⟩ passed
    have eq := facts z t
    rw [eq.1] at passed ⊢
    exact step z t passed eq.2.1 eq.2.2.1 eq.2.2.2
  exact bindSlots (fun z => u.slots (u.sample (triple z))) u.grouped (u.slot_eval d) first later

/-- No arbitrary slot result occurs in this premise. The point, decoded
message and earlier history determine the registration for each five-vector. -/
def Continuation (c : Closing p) (h : History p.frame f) : Prop :=
  ∀ (x : Point p.frame f) (m : Message f) (sent : ValueFields F128)
    (ok : decode f m = some sent),
    AtSlot d next post cost (decodedReply p n c h x m sent ok)

private theorem grouped (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (same : p.frame = i.frame) (c : Closing p) (h : History p.frame f)
    (sums : c.routing.SumsToClaim) (terms : c.routing.FinalValueMatches)
    (live : ∀ j < (p.frame.census f).live,
      c.route f j = ((Placed.table p d f).row j).cycle)
    (binary : f = .store → ∀ j k, view.cells d j k = 0 ∨ view.cells d j k = 1)
    (x : Point p.frame f) (m : Message f) (sent : ValueFields F128)
    (ok : decode f m = some sent) :
    let u := decodedReply p n c h x m sent ok
    Checked u.grouped d (Prior p n d c h ∧ residual p n d f x = 0)
      (Mid d u) (FinalGather.charges f (exitOf p)) := by
  cases f with
  | load =>
    intro u
    have cert := (u.certificate d).mp (FinalGather.checked i aux p same n c.first c.route
      h c.routing c.input sums terms d live x m sent ok).2
    refine Checked.weaken cert ?_ (fun _ _ out => out.1)
    rintro ⟨native, prior, shares⟩
    exact ⟨⟨native, prior⟩, load_zero p n d x m sent ok shares⟩
  | store =>
    intro u
    have cert := checked_store_closing p d i aux same u sums terms live (binary rfl)
    refine Checked.weaken cert ?_ (fun _ _ out => out)
    exact fun facts => ⟨facts.1, facts.2.2.2⟩

variable (stop : Script B D Y OracleProtocolSpec.done)

private theorem stop_checked (state : Prop) :
    Checked (Choreo.check "misaligned value identity" false stop) d state post (fun _ => 0) := by
  refine ⟨Router.Slots.Checked.rejected fun tr accepted => ?_⟩
  exact Bool.false_ne_true (accepted.1 _ List.mem_cons_self)

/-- The answer index is eliminated together with its decoding proof. Failure
has the terminal wire and success goes directly to the grouped batch. -/
theorem message_checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (same : p.frame = i.frame) (c : Closing p) (h : History p.frame f)
    (sums : c.routing.SumsToClaim) (terms : c.routing.FinalValueMatches)
    (live : ∀ j < (p.frame.census f).live,
      c.route f j = ((Placed.table p d f).row j).cycle)
    (binary : f = .store → ∀ j k, view.cells d j k = 0 ∨ view.cells d j k = 1)
    (later : Continuation n d next post cost c h)
    (x : Point p.frame f) (m : Message f) (answer : Option (ValueFields F128))
    (ok : decode f m = answer) :
    letI := closingUniform (exitOf p) q answer
    Checked (afterClosing p n c h stop next x m answer ok) d
      (Prior p n d c h ∧ residual p n d f x = 0) post
      (closingRate f (exitOf p) cost answer) := by
  cases answer with
  | none => exact stop_checked d post stop _
  | some sent =>
    exact retained d next post cost (decodedReply p n c h x m sent ok) _
      (grouped n d i aux same c h sums terms live binary x m sent ok) (later x m sent ok)

/-- A lone load, lone store or store after a load uses the original point
rate and the same grouped child rate. No hypothesis requires positive live
counts. The earlier sum is fixed before the point, even on idle tables.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem closing_checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (same : p.frame = i.frame) (c : Closing p) (h : History p.frame f)
    (sums : c.routing.SumsToClaim) (terms : c.routing.FinalValueMatches)
    (live : ∀ j < (p.frame.census f).live,
      c.route f j = ((Placed.table p d f).row j).cycle)
    (binary : f = .store → ∀ j k, view.cells d j k = 0 ∨ view.cells d j k = 1)
    (later : Continuation n d next post cost c h) :
    Checked (closingReply p n c h stop next) d
      (Prior p n d c h ∧ Truth p n d f) post (closingPrice p.frame f cost) := by
  let _ := @Choreo.HasUniformChallenges.message (Message f)
    (fun m => Commitment.closingChild (exitOf p) q (decode f m)) fun m =>
      closingUniform (exitOf p) q (decode f m)
  unfold closingReply Commitment.reply
  refine Checked.draw (fun x => Prior p n d c h ∧ residual p n d f x = 0)
    (point_bound p n d f (Prior p n d c h)) ?_
  intro x
  refine ⟨.messageKeep fun m => ?_⟩
  exact Classical.choice (message_checked n d next post cost stop i aux same c h sums terms
    live binary later x m (decode f m) rfl)

section Both

variable (c : Closing p) (l : p.frame.ranks .load ≠ 0) (st : p.frame.ranks .store ≠ 0)

/-- The part independent even of the earlier load. With no M provider the
sum is empty, but the native input is still required. -/
def Before : Prop :=
  Keep p d c (c.first.provider.toList.flatMap Join.Provider.gathers)

/-- The fixed route and the placed pointer agree only where the trace
push reads them. The RAM pair uses the same old words on both sides. -/
private theorem earlier_sum
    (live : ∀ j < (p.frame.census .load).live,
      c.route .load j = ((Placed.table p d .load).row j).cycle)
    (sample : Sample p.frame .load) :
    let pre := c.first.provider.toList.flatMap Join.Provider.gathers
    let h : History p.frame .store := .both l st sample
    let gs := h.earlier c.first (Placed.fixed p n c.route)
    let δ := sample.sent.discrepancy (Commitment.replyFields p n .load sample.point d)
    let z := sample.coefficients
    (gs.map fun g => g.residual a.logT d).sum =
      (pre.map fun g => g.residual a.logT d).sum +
        (z 0 * δ 0 + (z 1 * δ 1 + z 2 * δ 2)) := by
  intro pre h gs δ z
  let fixed := sample.gather (Placed.fixed p n c.route)
  let placed := sample.gather (Placed.sources p n d)
  have push : fixed.table.push fixed.weight = placed.table.push placed.weight :=
    Placed.push_live fixed.table placed.table rfl live fixed.weight
  have trace : fixed.gather.residual a.logT d = placed.gather.residual a.logT d :=
    congrArg (fun w => [VirtualOperands.pair a.logT w (fixed.source d)].sum - fixed.value) push
  have ram : fixed.ram.residual a.logT d = placed.ram.residual a.logT d := rfl
  have shares := reported_shares p n d sample
  have list : gs = pre ++ [fixed.gather, fixed.ram] := rfl
  rw [list, List.map_append, List.sum_append, List.map_cons, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_singleton]
  exact congrArg (fun t : F128 => (pre.map fun g => g.residual a.logT d).sum + t)
    (congrArg₂ (fun a b : F128 => a + b) (trace.trans shares.1) (ram.trans shares.2.1))

/-- The three discrepancies are fixed before the nonclosing triple. The
store identity is also independent of this draw and is carried intact. -/
private theorem triple_bound
    (live : ∀ j < (p.frame.census .load).live,
      c.route .load j = ((Placed.table p d .load).row j).cycle)
    (x : Point p.frame .load) (m : Message .load) (sent : ValueFields F128)
    (ok : decode .load m = some sent)
    (bad : ¬ ((Before d c ∧ Truth p n d .store) ∧ residual p n d .load x = 0)) :
    Pr{let z ← $ᵗ Triple}[
      Prior p n d c (.both l st ⟨x, m, sent, ok, z⟩) ∧ Truth p n d .store] ≤
      Ledger.nodeError 1 := by
  by_cases fixed : (c.input, d) ∈ Router.Slots.inputLanguage c.routing ∧ Truth p n d .store
  · let pre := c.first.provider.toList.flatMap Join.Provider.gathers
    let b := (pre.map fun g => g.residual a.logT d).sum
    let δ := sent.discrepancy (Commitment.replyFields p n .load x d)
    have wrong : b ≠ 0 ∨ ∃ j, δ j ≠ 0 := by
      by_contra no
      have right := not_or.mp no
      have zero : δ = 0 := funext fun j => not_ne_iff.mp fun nz => right.2 ⟨j, nz⟩
      exact bad ⟨⟨⟨fixed.1, not_ne_iff.mp right.1⟩, fixed.2⟩, load_zero p n d x m sent ok zero⟩
    have price : Ledger.nodeError 1 = (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
      change ((1 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞) = _
      rw [Nat.cast_one, one_div]
    rw [price]
    refine le_trans ?_ (gather_bound b δ wrong)
    refine prEvent_mono _ _ _ fun z good => ?_
    exact (earlier_sum n d c l st live ⟨x, m, sent, ok, z⟩).symm.trans good.1.2
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => fixed ⟨h.1.1, h.2⟩).trans_le bot_le

private theorem earlier_message
    (live : ∀ j < (p.frame.census .load).live,
      c.route .load j = ((Placed.table p d .load).row j).cycle)
    (child : Sample p.frame .load → Script B D Y q)
    (later : ∀ sample, Checked (child sample) d
      (Prior p n d c (.both l st sample) ∧ Truth p n d .store) post cost)
    (x : Point p.frame .load) (m : Message .load) (answer : Option (ValueFields F128))
    (ok : decode .load m = answer) :
    letI := afterUniform q answer
    Checked (afterMessage stop child x m answer ok) d
      ((Before d c ∧ Truth p n d .store) ∧ residual p n d .load x = 0)
      post (earlierRate cost answer) := by
  cases answer with
  | none => exact stop_checked d post stop _
  | some sent =>
    exact Checked.draw (k := fun z : Triple => child ⟨x, m, sent, ok, z⟩)
      (err := BudgetSlots.drawRate Triple (Ledger.nodeError 1) cost)
      (fun z => Prior p n d c (.both l st ⟨x, m, sent, ok, z⟩) ∧ Truth p n d .store)
      (triple_bound n d c l st live x m sent ok) (fun z => later ⟨x, m, sent, ok, z⟩)

private theorem earlier_checked
    (live : ∀ j < (p.frame.census .load).live,
      c.route .load j = ((Placed.table p d .load).row j).cycle)
    (child : Sample p.frame .load → Script B D Y q)
    (later : ∀ sample, Checked (child sample) d
      (Prior p n d c (.both l st sample) ∧ Truth p n d .store) post cost) :
    Checked (Commitment.tripleReply p n .load stop child) d
      ((Before d c ∧ Truth p n d .store) ∧ Truth p n d .load)
      post (earlierPrice p.frame cost) := by
  let _ := @Choreo.HasUniformChallenges.message (Message .load)
    (fun m => afterSpec q (decode .load m)) fun m => afterUniform q (decode .load m)
  unfold Commitment.tripleReply Commitment.reply
  refine Checked.draw (fun x => (Before d c ∧ Truth p n d .store) ∧ residual p n d .load x = 0)
    (point_bound p n d .load (Before d c ∧ Truth p n d .store)) ?_
  intro x
  refine ⟨.messageKeep fun m => ?_⟩
  exact Classical.choice (earlier_message n d post cost stop c l st live child later x m
    (decode .load m) rfl)

/-- Load then store on one datum. The earlier sample is the actual history
of the closing store. Either rejection stops before that reply's coefficients.
Both identities and padding use only the two point prices, the earlier triple
and the single grouped slot certificate, followed by the caller's suffix.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem both_checked (i : Spec.Epoch1.Instance s) (aux : AdmittedShape.Auxiliary)
    (same : p.frame = i.frame)
    (sums : c.routing.SumsToClaim) (terms : c.routing.FinalValueMatches)
    (live : ∀ k, ∀ j < (p.frame.census k).live,
      c.route k j = ((Placed.table p d k).row j).cycle)
    (binary : ∀ j k, view.cells d j k = 0 ∨ view.cells d j k = 1)
    (later : ∀ sample, Continuation n d next post cost c (.both l st sample)) :
    Checked (bothReplies p n c stop next l st) d
      ((Before d c ∧ Truth p n d .store) ∧ Truth p n d .load)
      post (earlierPrice p.frame (closingPrice p.frame .store cost)) := by
  exact earlier_checked n d post (closingPrice p.frame .store cost) stop c l st (live .load)
    (fun sample => closingReply p n c (.both l st sample) stop next)
    (fun sample => closing_checked n d next post cost stop i aux same c (.both l st sample)
      sums terms (live .store) (fun _ => binary) (later sample))

end Both

end AdaptiveClosing

end CrossingRegistration

end BinaryJoltQed.Piop.Composition.Epoch1
