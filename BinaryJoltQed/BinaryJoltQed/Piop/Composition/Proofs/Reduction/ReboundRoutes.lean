import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReboundCoverage
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ConcreteInteger

/-!
# Crossing routes on the rebound coverage wire

The report and M pointer are fixed. A rejected value has no coefficient
child. On a decoded path each registration indexes its own slot transcript,
but both come from one batch prefix and the same unread cycle transcript.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles
open Integer Integer.Bridge Protocol Hosted
open Integer.Records (SparseOutput)
open Straddle (Family)
open Commitment (Closing closingSpec)
open FinalGather (History)
open private GroupedSlots.child_cases from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange
open private run_applyBatch from BinaryJoltQed.Piop.Composition.Proofs.Carry

namespace IntegerHost

open private enclosingMoves prefix_specs from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger

namespace ReboundCoverage

open Router.Slots
open GroupedSlots (Gs pull)
open private ReboundCoverage.configured last_branch load_branch continueAt continue_path
  exchange_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReboundCoverage

variable {B : OracleBundle}

section Reader

variable {a : Admitted} {v : Reduce.Cycles.TableView a B} {q : OracleProtocolSpec}
    (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a)

private theorem batch_spec (gs : List (Virtual.RoutedGather B)) (nz : gs ≠ []) :
    Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs =
      Virtual.batchProtocolSpec (ActualGather.exitOf p) := by
  cases gs with
  | nil => exact (nz rfl).elim
  | cons => rfl

-- M alone uses the whole configured prefix. Eliminate the gather index
-- before comparing the two transports of the supplied wire.
private theorem bare_path (gs : List (Virtual.RoutedGather B)) (nz : gs ≠ [])
    (left : GroupedSlots.wire p.frame q = FreeM.append
      (Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs) (fun _ => q))
    (common : GroupedSlots.wire p.frame q = FreeM.append
      (Virtual.batchProtocolSpec (ActualGather.exitOf p)) (fun _ => q))
    (tr : OracleTranscript (GroupedSlots.wire p.frame q))
    (consume : OracleTranscript (Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs) →
      OracleTranscript q → Outcome) :
    let path := Generic.Transcript.split
      (Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs) (fun _ => q) (pull left tr)
    let shared := Generic.Transcript.split
      (Virtual.batchProtocolSpec (ActualGather.exitOf p)) (fun _ => q) (pull common tr)
    consume path.1 path.2 = consume (ReboundCoverage.configured p gs nz shared.1) shared.2 := by
  cases gs with
  | nil => exact (nz rfl).elim
  | cons => rfl

variable (c c' : Closing p)
    (left : ∀ xs, Gs p n c xs ≠ []) (right : ∀ xs, Gs p n c' xs ≠ [])
    (L : Option (Cut p n c q) → Outcome) (R : Option (Cut p n c' q) → Outcome)
    (stop : L none = R none)
    (decoded : ∀ (xs : Selections p.frame)
      (t : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p)))
      (rest : OracleTranscript q),
      L (some ⟨xs, ReboundCoverage.configured p (Gs p n c xs) (left xs) t, rest⟩) =
      R (some ⟨xs, ReboundCoverage.configured p (Gs p n c' xs) (right xs) t, rest⟩))

include stop decoded

set_option maxHeartbeats 600000 in
private theorem last_congr {f : Family} (h : History p.frame f)
    (occ : p.frame.ranks .load ≠ 0 ∨ p.frame.ranks .store ≠ 0)
    (tr : OracleTranscript (closingSpec p.frame f q)) :
    L (readLast p n c h occ tr) = R (readLast p n c' h occ tr) := by
  obtain ⟨x, m, t⟩ := tr
  rcases GroupedSlots.child_cases (Commitment.closingChild (ActualGather.exitOf p) q)
      (decode f m) t with ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · rewrite (config := { transparency := .default })
      [last_branch (q := q) p n c h occ x m, last_branch (q := q) p n c' h occ x m]
    exact stop
  · obtain ⟨z, tail⟩ := u
    rewrite (config := { transparency := .default })
      [last_branch (q := q) p n c h occ x m, last_branch (q := q) p n c' h occ x m]
    let parts := Generic.Transcript.split (ActualGather.Unread (ActualGather.exitOf p))
      (fun _ => q) tail
    exact decoded (h.extend ⟨x, m, sent, good, ActualGather.triple z⟩)
      ⟨ActualGather.lanes z, parts.1⟩ parts.2

private theorem pair_congr (l : p.frame.ranks .load ≠ 0) (s : p.frame.ranks .store ≠ 0)
    (tr : OracleTranscript (oneSpec p.frame .load (closingSpec p.frame .store q))) :
    L (readBoth p n c l s tr) = R (readBoth p n c' l s tr) := by
  obtain ⟨x, m, t⟩ := tr
  rcases GroupedSlots.child_cases (afterSpec (closingSpec p.frame .store q))
      (decode .load m) t with ⟨bad, u, rfl⟩ | ⟨sent, good, u, rfl⟩
  · rewrite (config := { transparency := .default })
      [load_branch (q := q) p n c l s x m, load_branch (q := q) p n c' l s x m]
    exact stop
  · obtain ⟨coeff, rest⟩ := u
    rewrite (config := { transparency := .default })
      [load_branch (q := q) p n c l s x m, load_branch (q := q) p n c' l s x m]
    exact last_congr p n c c' left right L R stop decoded
      (.both l s ⟨x, m, sent, good, coeff⟩) (.inl l) rest

set_option maxHeartbeats 600000 in
private theorem cut_congr (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (active' : ∀ u ∈ c'.first.provider, u.gathers ≠ [])
    (tr : OracleTranscript (GroupedSlots.wire p.frame q)) :
    L (readCut p n c active tr) = R (readCut p n c' active' tr) := by
  unfold readCut
  by_cases hl : p.frame.ranks .load = 0
  · by_cases hs : p.frame.ranks .store = 0
    · simp only [dite_eq_left hl, dite_eq_left hs]
      let xs := GroupedSlots.absentSelections p.frame hl hs
      have a₁ := GroupedSlots.wire_configured (q := q) p n c active hl hs
      have a₂ := GroupedSlots.wire_configured (q := q) p n c' active' hl hs
      have common := a₁.trans (congrArg (fun w : OracleProtocolSpec =>
        FreeM.append w fun _ => q) (batch_spec p (Gs p n c xs) (left xs)))
      have one := bare_path (q := q) p (Gs p n c xs) (left xs) a₁ common tr
        (fun t r => L (some ⟨xs, t, r⟩))
      have two := bare_path (q := q) p (Gs p n c' xs) (right xs) a₂ common tr
        (fun t r => R (some ⟨xs, t, r⟩))
      let shared := Generic.Transcript.split (Virtual.batchProtocolSpec (ActualGather.exitOf p))
        (fun _ => q) (pull common tr)
      exact one.trans ((decoded xs shared.1 shared.2).trans two.symm)
    · simp only [dite_eq_left hl, dite_eq_right hs]
      exact last_congr p n c c' left right L R stop decoded (.storeOnly hl hs) (.inr hs)
        (pull (GroupedSlots.wire_store p.frame q hl hs) tr)
  · by_cases hs : p.frame.ranks .store = 0
    · simp only [dite_eq_right hl, dite_eq_left hs]
      exact last_congr p n c c' left right L R stop decoded (.loadOnly hl hs) (.inl hl)
        (pull (GroupedSlots.wire_load p.frame q hl hs) tr)
    · simp only [dite_eq_right hl, dite_eq_right hs]
      exact pair_congr p n c c' left right L R stop decoded hl hs
        (pull (GroupedSlots.wire_both p.frame q hl hs) tr)

end Reader

-- The outer run chooses a tail by proof. The supplied prefix path lets
-- run_applyBatch identify that tail with the continuation's actual wire.
private theorem append_step {X : Type} {s planned q : OracleProtocolSpec}
    (eq : s = planned) (batch : Script B B X s) (phases : PhaseMap s)
    (k : X → Batches B) (runs : ∀ x, (k x).Follows q)
    (h : (Batches.step batch phases k).Follows (FreeM.append planned fun _ => q))
    (d : B.Data) (t : OracleTranscript planned) (rest : OracleTranscript q) :
    let slot := batch.eval d (pull eq.symm t)
    let later := ((k slot.2.1).run q (runs slot.2.1)).eval slot.2.2 rest
    ((Batches.step batch phases k).run _ h).eval d
      (Generic.Transcript.append planned (fun _ => q) t rest) =
        (slot.1 ++ later.1, later.2) := by
  subst planned
  intro slot later
  have bind : (Batches.step batch phases k).run _ h =
      batch.bind (fun x => (k x).run q (runs x)) :=
    run_applyBatch (fun _ : Unit => batch) id phases (fun _ : Unit => k)
      (fun _ => runs) (fun _ => h) () (Generic.Transcript.append s (fun _ => q) t rest)
  rewrite [bind]
  exact Choreo.eval_bind batch (fun x => (k x).run q (runs x)) d t rest

private theorem configured_pull {a : Admitted} {v : Reduce.Cycles.TableView a B}
    (p : Placement v) (gs : List (Virtual.RoutedGather B)) (nz : gs ≠ [])
    (same : Virtual.configuredProtocolSpec (ActualGather.exitOf p) gs =
      Virtual.batchProtocolSpec (ActualGather.exitOf p))
    (t : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p))) :
    ReboundCoverage.configured p gs nz t = pull same.symm t := by
  cases gs with
  | nil => exact (nz rfl).elim
  | cons => rfl

section Layout

variable {b : BridgeView B} {p : Placement (committedTable b)}
    (front : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (route : Family → ℕ → ℕ) (cert : PointerCertificateView b) (access : FrontAccess front)
    (seed : B.Data) (cov : Coverage b)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem slot_play (xs : Selections p.frame)
    (h : (withM front pointer fit cert access (Placed.fixed p b.bytecode route) cov xs
      (parts front pointer route cov xs)).Follows (enclosingMoves front 5).spec)
    (d : B.Data) (t : OracleTranscript (Virtual.batchProtocolSpec (ActualGather.exitOf p)))
    (rest : OracleTranscript (CoveredCycles.localTail front).spec) :
    let c := CoveredCycles.closing front pointer route cov
    let k := CoveredCycles.run front fit pointer route cov cert access seed
    let wire := (enclosingMoves front 5).spec
    let batch := withM front pointer fit cert access (Placed.fixed p b.bytecode route) cov xs
      (parts front pointer route cov xs)
    continueAt p b.bytecode c k d (some ⟨xs, ReboundCoverage.configured p (Gs p b.bytecode c xs)
      (CoveredCycles.registration front pointer route cov xs).1 t, rest⟩) =
      (batch.run wire h).eval d (Generic.Transcript.append
        (Virtual.batchProtocolSpec (ActualGather.exitOf p))
        (fun _ => (CoveredCycles.localTail front).spec) t rest) := by
  intro c k wire batch
  have same : Virtual.configuredProtocolSpec (ActualGather.exitOf p) (Gs p b.bytecode c xs) =
      Virtual.batchProtocolSpec (ActualGather.exitOf p) :=
    (prefix_specs front pointer (Placed.fixed p b.bytecode route) cov xs
      (parts front pointer route cov xs) (CoveredCycles.integer front fit pointer route cov xs).checked).1
  rewrite [configured_pull p (Gs p b.bytecode c xs)
    (CoveredCycles.registration front pointer route cov xs).1 same t]
  let tail := CoveredCycles.batches front fit pointer route cov cert access xs
  have step := append_step (q := (CoveredCycles.localTail front).spec) same
    (GroupedSlots.slots p b.bytecode c xs) (PhaseMap.hosted .routerSlots 2) tail
    (CoveredCycles.follows front fit pointer route cov cert access seed xs) h d t rest
  exact (continue_path p b.bytecode c k d ⟨xs, pull same.symm t, rest⟩).trans step.symm

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
/-- With the same M coverage, compare both actual grouped readers. A failed
identity ends before its coefficients. Successful paths include the pending
split, the cycle and integer checks and the final opening in order.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem afterCoverage_routes (ρ σ : Family → ℕ → ℕ) (d : B.Data)
    (tr : OracleTranscript (CoveredCycles.moves front).spec) :
    (CoveredCycles.afterCoverage front fit pointer ρ cov cert access seed).eval d tr =
      (CoveredCycles.afterCoverage front fit pointer σ cov cert access seed).eval d tr := by
  let c := fun r => CoveredCycles.closing front pointer r cov
  let k := fun r => CoveredCycles.run front fit pointer r cov cert access seed
  have active := AdmittedShape.coverage_active front pointer cov
  have first := exchange_eval (q := (CoveredCycles.localTail front).spec)
    p b.bytecode (c ρ) active (k ρ) d tr
  have second := exchange_eval (q := (CoveredCycles.localTail front).spec)
    p b.bytecode (c σ) active (k σ) d tr
  refine first.trans (Eq.trans ?_ second.symm)
  refine cut_congr (q := (CoveredCycles.localTail front).spec)
    p b.bytecode (c ρ) (c σ)
    (fun xs => (CoveredCycles.registration front pointer ρ cov xs).1)
    (fun xs => (CoveredCycles.registration front pointer σ cov xs).1)
    (continueAt p b.bytecode (c ρ) (k ρ) d) (continueAt p b.bytecode (c σ) (k σ) d)
    rfl ?_ active active tr
  intro xs t rest
  obtain ⟨runs, same⟩ := concrete_integer front fit pointer cert access seed
  have left := slot_play front fit pointer ρ cert access seed cov xs (runs ρ cov xs) d t rest
  have right := slot_play front fit pointer σ cert access seed cov xs (runs σ cov xs) d t rest
  exact left.trans ((same ρ σ cov xs d (Generic.Transcript.append
    (Virtual.batchProtocolSpec (ActualGather.exitOf p))
    (fun _ => (CoveredCycles.localTail front).spec) t rest)).trans right.symm)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
/-- Both readers continue from the coverage response and data obtained at
this split of the supplied transcript. -/
theorem bindCoverage_routes (ρ σ : Family → ℕ → ℕ) (d : B.Data)
    (tr : OracleTranscript (actualSpec front)) :
    (bindCoverage front fit pointer ρ cert access seed).eval d tr =
      (bindCoverage front fit pointer σ cert access seed).eval d tr := by
  let parts := Generic.Transcript.split (coverageProtocolSpec b.logRecords
    b.registration.endpointCount) (fun _ => (CoveredCycles.moves front).spec) tr
  let q := (coverageProtocol b b.registration.endpointValues).eval d parts.1
  have same := afterCoverage_routes front fit pointer cert access seed q.2.1 ρ σ q.2.2 parts.2
  exact (bindCoverage_eval front fit pointer ρ cert access seed d tr).trans
    ((congrArg (fun child : Outcome => (q.1 ++ child.1, child.2)) same).trans
      (bindCoverage_eval front fit pointer σ cert access seed d tr).symm)

end Layout

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- At one sparse output and joint report, arbitrary crossing routes give
the same ordered checks and full return on every continuation transcript.
The provider pointer stays fixed, including for an idle M reservation.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem afterReport_routes {committed : CommittedFront} {queries : FrontOracles B committed.stage}
    (setup : FrontSetup committed queries)
    (configuration : setup.bridge.bytecode.configuration =
      setup.placed.frame.registration.configuration)
    (pointer : ℕ → ℕ) (ρ σ : Family → ℕ → ℕ) (seed : B.Data)
    (split : committed.stage.Split)
    (sparse : SparseOutput committed.stage.Stage (committed.stage.sparseShape split).drawCount)
    (output : HostOutput (outerShape setup.bridge.logT)
      (Prologue.ofSparse queries split sparse).batch.shapes)
    (d : B.Data) (tr : OracleTranscript (moves setup).spec) :
    (afterReport setup configuration pointer ρ seed split sparse output).eval d tr =
      (afterReport setup configuration pointer σ seed split sparse output).eval d tr := by
  let r := setup.rebind split sparse output
  let fit := CoverageJoin.reboundShape setup configuration split sparse output
  let same : actualSpec r.layout = (moves setup).spec := schedule r.layout seed
  let wire := (congrArg (fun w => OracleTranscript w) same).mpr tr
  have left := CoverageJoin.align_eval same
    (bindCoverage r.layout fit pointer ρ r.certificate r.access seed) d tr
  have right := CoverageJoin.align_eval same
    (bindCoverage r.layout fit pointer σ r.certificate r.access seed) d tr
  exact left.trans ((bindCoverage_routes r.layout fit pointer r.certificate r.access seed
    ρ σ d wire).trans right.symm)

end ReboundCoverage
end IntegerHost
end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
