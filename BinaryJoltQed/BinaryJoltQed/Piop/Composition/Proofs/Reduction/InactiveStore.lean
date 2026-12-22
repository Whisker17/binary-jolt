import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ActualGather
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhysicalWeights

/-!
# Inactive store increments at the straddle value point

The live trace and RAM terms share a point with the unmasked increment tensor.
A checked response with those three discrepancies zero and the fourth field
opened gives one zero of the residual. Its degree bounds the cost of drawing
that point when any inactive increment is nonzero. Only the identity at all
points is used to recover individual bits.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open private Native.digits_bound from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native

namespace CrossingRegistration

open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open scoped ENNReal
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields valuePoly trueFields)
open Reduce.Cycles (TableView)
open Reduce.Ports.Epoch1 (placedRows selector placedStore_delta_zero)
open Integer.Front (vertex at_vertex)
open Integer.Records.DrawProof (Low)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open Router.Slots (Checked)

variable {a : Admitted} {B : OracleBundle} {view : TableView a B}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration a) (d : B.Data)

/-- The independent fourth field is opened on the original cells, at the
record and word coordinates drawn before the three gather coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
def StoreOpening (x : Point p.frame .store) (sent : ValueFields F128) : Prop :=
  let inc : Increment := ⟨cubeWeight (records x), theta x, sent.delta.getD 0⟩
  let claim := tensor p (Packet.deltaClaim (.ofPlaced p.frame) inc)
  claim.value = ∑ i, ∑ j, claim.weight i j * view.cells d i j

/-- One residual on a fixed datum, independent of the response and the later draws. -/
def storeResidual (x : Point p.frame .store) : F128 :=
  valuePoly (shape p.frame .store) (Placed.witness p prog d .store) (records x) (theta x)

-- Even malformed indicator digits decode to a cycle in range.
private theorem store_inside (i : ℕ) :
    ((Placed.table p d .store).row i).cycle < 2 ^ a.logT := by
  let read := fun digit => p.frame.readRecord (p.witness d) (.crossing (.cycle .store i digit))
  have bound := Native.digits_bound read (Spec.straddleWidths p.frame.logT) 0
  simp only [Nat.zero_add, pow_zero, Spec.straddleSum] at bound
  change Spec.readPointer (Spec.straddleWidths p.frame.logT) read < 2 ^ a.logT
  rw [← p.trace, Spec.readPointer, Spec.pointerIndicators, List.map_map]
  exact bound

private theorem total_zero {sent truth : ValueFields F128}
    (checked : sent.total = 0) (shares : sent.discrepancy truth = 0)
    (fourth : sent.delta.getD 0 = truth.delta.getD 0) : truth.total = 0 := by
  have t : truth.trace = sent.trace := sub_eq_zero.mp (congrFun shares 0)
  have l : truth.low = sent.low := sub_eq_zero.mp (congrFun shares 1)
  have h : truth.high = sent.high := sub_eq_zero.mp (congrFun shares 2)
  rw [ValueFields.total, t, l, h, ← fourth]
  exact checked

/-- The actual four-field check and its two independent opening obligations
give the unmasked straddle identity at this point, even on an idle reservation.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem store_residual_at (x : Point p.frame .store) (msg : Message .store)
    (sent : ValueFields F128) (ok : decode .store msg = some sent)
    (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1)
    (shares : sent.discrepancy (trueFields a.logT (shape p.frame .store)
      (Placed.witness p prog d .store) (records x) (theta x)) = 0)
    (opened : StoreOpening p d x sent) :
    storeResidual p prog d x = 0 := by
  have valid : (shape p.frame .store).Valid :=
    ⟨p.frame.census_live_le_ranks .store, p.frame.ranks_le_pow .store⟩
  have identity := Straddle.trueFields_total a.logT (shape p.frame .store)
    (Placed.witness p prog d .store) valid (fun i _ => store_inside p d i) (records x) (theta x)
  refine identity.symm.trans (total_zero
    (Straddle.readValues_total (family := .store) (values := List.ofFn msg) (sent := sent) ok)
    shares ?_)
  have fourth := Placed.store_tensor p (Placed.sources p prog d) d x (sent.delta.getD 0) binary
  unfold StoreOpening at opened
  exact opened.trans fourth.symm

private theorem residual_vertex {f : Family} (s : Straddle.ValueShape f)
    (w : Straddle.ValueWitness F128) (g : Fin (2 ^ s.logRecords)) (i : Fin (2 ^ f.valueBits)) :
    valuePoly s w (vertex g) (vertex i) = w.residual s g.val i.val := by
  calc
    _ = Integer.multilinearAt (vertex g) (fun j =>
          Integer.multilinearAt (vertex i) (fun k => w.residual s j.val k.val)) := by
      simp only [valuePoly, Family.outputWidth, Integer.multilinearAt, Finset.sum_range,
        Finset.mul_sum, mul_assoc, cubeWeight, Integer.cubeWeight]
    _ = _ := by rw [at_vertex, at_vertex]

private theorem store_equations (allPoints : ∀ x, storeResidual p prog d x = 0) :
    Straddle.ValueHolds (Placed.table p d .store) 0 (Placed.witness p prog d .store) := by
  intro g hg i hi
  let rank : Fin (2 ^ p.frame.logRecords .store) := ⟨g, hg⟩
  let bit : Fin (2 ^ Family.store.valueBits) := ⟨i, hi⟩
  let x : Point p.frame .store := Fin.append (vertex rank) (vertex bit)
  have recs : records x = vertex rank := funext fun j =>
    Fin.append_left (vertex rank) (vertex bit) j
  have word : theta x = vertex bit := funext fun j =>
    Fin.append_right (vertex rank) (vertex bit) j
  have zero := allPoints x
  rw [storeResidual, recs, word] at zero
  exact (residual_vertex (shape p.frame .store) (Placed.witness p prog d .store) rank bit).symm.trans
    zero

/-- Boolean record and word points isolate every equation. The reads and the
placed rows both use the same oracle datum. Beyond capacity there is no cell.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::draw` -/
theorem inactive_store_of_identity (allPoints : ∀ x, storeResidual p prog d x = 0) :
    ∀ g, selector (.ofPlaced p.frame) .store g = 0 →
      (placedRows p.frame (p.bit d) .store g).delta = 0 :=
  placedStore_delta_zero p.frame (p.bit d) (Placed.reads p prog d .store)
    (store_equations p prog d allPoints)

private theorem weight_degree {n m : ℕ} (coord : Fin m → Fin n) (index : ℕ) :
    Low m (fun x : Fin n → F128 => cubeWeight (fun j => x (coord j)) index) := by
  unfold cubeWeight
  refine Low.product fun i => ?_
  have linear : Low 1 (fun x : Fin n → F128 => x (coord i)) :=
    ⟨MvPolynomial.X (coord i), by simp, by simp⟩
  by_cases bit : index.testBit i = true
  · simp only [ite_eq_left bit]
    exact linear
  · simp only [ite_eq_right bit]
    exact (Low.const 1).sub linear

private theorem residual_degree (frame : PlacedHeader) (w : Straddle.ValueWitness F128) :
    Low (frame.logRecords .store + Family.store.valueBits) (fun x : Point frame .store =>
      valuePoly (shape frame .store) w (records x) (theta x)) := by
  unfold valuePoly
  refine Low.sum _ fun g => ?_
  refine Low.sum _ fun i => ?_
  have rank := weight_degree (m := frame.logRecords .store)
    (Fin.castAdd Family.store.valueBits) g
  have word := weight_degree (m := Family.store.valueBits)
    (Fin.natAdd (frame.logRecords .store)) i
  exact (rank.mul word).scale (w.residual (shape frame .store) g i)

/-- One nonzero inactive increment fixes a nonzero polynomial before the
registration draw. Its degree counts the record coordinates and seven word
coordinates, including the lane bit. No gather or later draw is charged here.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::draw` -/
theorem inactive_store_bound
    (bad : ¬ ∀ g, selector (.ofPlaced p.frame) .store g = 0 →
      (placedRows p.frame (p.bit d) .store g).delta = 0) :
    Pr{let x ← $ᵗ (Point p.frame .store)}[storeResidual p prog d x = 0] ≤
      Ledger.nodeError (p.frame.logRecords .store + 7) := by
  obtain ⟨q, degree, evaluates⟩ := residual_degree p.frame (Placed.witness p prog d .store)
  have nonzero : q ≠ 0 := by
    intro zero
    apply bad
    apply inactive_store_of_identity p prog d
    intro x
    exact (evaluates x).symm.trans (by rw [zero, map_zero])
  refine le_trans ?_ (prEvent_eval_eq_zero_univ_le_div q nonzero degree)
  exact prEvent_mono _ _ _ fun x hx => (evaluates x).trans hx

/-- The message can depend on the entire point. A failed four-field check
cannot witness this event. The independent tensor uses the very same point.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
def StoreResponse (x : Point p.frame .store) : Prop :=
  ∃ (msg : Message .store) (sent : ValueFields F128), decode .store msg = some sent ∧
    sent.discrepancy (trueFields a.logT (shape p.frame .store)
      (Placed.witness p prog d .store) (records x) (theta x)) = 0 ∧
    StoreOpening p d x sent

theorem StoreResponse.zero (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1)
    {x : Point p.frame .store} (response : StoreResponse p prog d x) :
    storeResidual p prog d x = 0 := by
  obtain ⟨msg, sent, ok, shares, opened⟩ := response
  exact store_residual_at p prog d x msg sent ok binary shares opened

/-- For original sheets the field-to-bit correspondence is unconditional.
Even existence of an adaptive response meeting both downstream checks at a
bad commitment is bounded by the single value-point loss. -/
theorem original_store_bound (frame : PlacedHeader)
    (time : frame.logT = a.logT) (ram : frame.logKRam = a.logKRam)
    (widths : frame.widths = a.widths) (sheets : frame.Sheets) :
    let placed := Original.placement frame a time ram widths
    (¬ ∀ g, selector (.ofPlaced frame) .store g = 0 →
      (placedRows frame (placed.bit sheets) .store g).delta = 0) →
    Pr{let x ← $ᵗ (Point frame .store)}[StoreResponse placed prog sheets x] ≤
      Ledger.nodeError (frame.logRecords .store + 7) := by
  intro placed bad
  refine le_trans ?_ (inactive_store_bound placed prog sheets bad)
  exact prEvent_mono _ _ _ fun _ response =>
    StoreResponse.zero placed prog sheets (Original.binary frame a sheets) response

open private Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-- Protect the inactive rows at the actual record and word draw. On success
the remaining verifier must protect the three discrepancies and the independent
tensor on this same input. A rejected message needs no such certificate.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem checked_store_one {out : OracleBundle} {Result : Type} {tail : OracleProtocolSpec}
    [Choreo.HasUniformChallenges tail] (src : Sources B)
    (stop : Script B out Result OracleProtocolSpec.done)
    (next : Sample p.frame .store → Script B out Result tail)
    (keep : Prop) (post : Result → out.Data → Prop)
    (err : Router.Slots.Errors (oneSpec p.frame .store tail))
    (price : err ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError (p.frame.logRecords .store + 7))
    (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1)
    (branches : ∀ (x : Point p.frame .store) (msg : Message .store) (sent : ValueFields F128),
      decode .store msg = some sent →
      letI := afterUniform tail (decode .store msg)
      Checked (afterMessage stop next x msg (decode .store msg) rfl) d
        (keep ∧ sent.discrepancy (trueFields a.logT (shape p.frame .store)
          (Placed.witness p prog d .store) (records x) (theta x)) = 0 ∧
          StoreOpening p d x sent) post (errChild oracleRoles (errChild oracleRoles err x) msg)) :
    Checked (one p src .store stop next) d
      (keep ∧ ∀ g, selector (.ofPlaced p.frame) .store g = 0 →
        (placedRows p.frame (p.bit d) .store g).delta = 0) post err := by
  let _ := @Choreo.HasUniformChallenges.message (Message .store)
    (fun msg => afterSpec tail (decode .store msg)) fun msg =>
      afterUniform tail (decode .store msg)
  unfold one
  refine Checked.draw (fun x => keep ∧ storeResidual p prog d x = 0) ?_ ?_
  · intro bad
    refine le_trans ?_ price.symm.le
    by_cases held : keep
    · refine le_trans ?_ (inactive_store_bound p prog d fun good => bad ⟨held, good⟩)
      exact prEvent_mono _ _ _ fun _ h => h.2
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => held h.1).trans_le bot_le
  · intro x
    refine ⟨.messageKeep fun msg => ?_⟩
    by_cases failed : decode .store msg = none
    · refine Router.Slots.Checked.rejected fun tr accepted => ?_
      have reject := (Placed.reject_before_suffix p src stop next x msg failed d).2 tr
      exact Bool.false_ne_true (reject.symm.trans (List.all_eq_true.mpr accepted.1))
    refine Classical.choice ?_
    obtain ⟨sent, ok⟩ := Option.isSome_iff_exists.mp (Option.isSome_iff_ne_none.mpr failed)
    let _ := afterUniform tail (decode .store msg)
    have cert := branches x msg sent ok
    exact Checked.weaken (prior := keep ∧ storeResidual p prog d x = 0)
      (result := post) cert (fun h => ⟨h.1, store_residual_at p prog d x msg sent ok
        binary h.2.1 h.2.2⟩) (fun _ _ h => h)

open ActualGather (Decoded exitOf triple)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The closing slot certificate retains the prior residual, the native input
and the three discrepancies. Add the fourth opening to its output obligations
to protect the sampled polynomial equation on the original datum. The route
is fixed before the point and only needs to agree on live ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem checked_store_closing {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s)
    (aux : AdmittedShape.Auxiliary) (same : p.frame = i.frame) (u : Decoded p .store)
    (sums : u.routing.SumsToClaim) (terms : u.routing.FinalValueMatches)
    (live : ∀ j < (p.frame.census .store).live,
      u.route .store j = ((Placed.table p d .store).row j).cycle)
    (binary : ∀ j k, view.cells d j k = 0 ∨ view.cells d j k = 1) :
    let pre := u.history.earlier u.first (Placed.fixed p u.prog u.route)
    let truth := trueFields a.logT (shape p.frame .store) (Placed.witness p u.prog d .store)
      (records u.x) (theta u.x)
    let prior := (pre.map fun g => g.residual a.logT d).sum
    Checked u.grouped d
      (((u.input, d) ∈ Router.Slots.inputLanguage u.routing ∧ prior = 0) ∧
        u.sent.discrepancy truth = 0 ∧ StoreOpening p d u.x u.sent ∧
        storeResidual p u.prog d u.x = 0)
      (fun y next => (y.2, next) ∈ Router.Slots.Virtual.outputLanguage u.routing
        (u.gathers (u.sample (triple y.1))) (exitOf p) ∧ StoreOpening p d u.x u.sent)
      (FinalGather.charges .store (exitOf p)) := by
  intro pre truth prior
  by_cases opened : StoreOpening p d u.x u.sent
  · have cert := (u.certificate d).mp (FinalGather.checked i aux p same u.prog u.first
      u.route u.history u.routing u.input sums terms d live u.x u.msg u.sent u.ok).2
    refine cert.weaken ?_ (fun _ _ h => h.1)
    rintro ⟨native, earlier, shares⟩
    exact ⟨⟨native, earlier⟩, shares, opened,
      store_residual_at p u.prog d u.x u.msg u.sent u.ok binary shares opened⟩
  · exact Checked.impossible fun _ h => opened h.2

end CrossingRegistration

open Verifier Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Ports.Epoch1 (PlacedCertificates)
open CrossingRegistration (storeResidual inactive_store_of_identity)

/-- The pointer certificates are separate obligations. The store needs its
earlier polynomial identity only when reserved, including a store without a load. -/
theorem CrossingWeight.decode_of_store_identity {a : Admitted} {o : ConfiguredOracles a}
    {h : JoinHost a o} {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (source : CycleSource h p) (d : o.bundle.Data)
    (checks : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      PlacedCertificates p.frame (p.bit d) f)
    (store : .store ∈ occupiedFamilies (portGeometry p.frame) →
      ∀ x, storeResidual p source.native d x = 0) :
    CrossingWeight.Decode source d :=
  CrossingWeight.decode_of_certificates source d checks fun occupied =>
    inactive_store_of_identity p source.native d (store occupied)

end BinaryJoltQed.Piop.Composition.Epoch1
