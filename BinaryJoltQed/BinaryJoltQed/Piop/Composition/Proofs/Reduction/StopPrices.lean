import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.LiveReply
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PathBudget

/-!
# Prices at rejected crossing replies

The value point precedes the checked message. A rejected closing message has
no child challenges. With two reservations, a decoded load has already spent
its point and one three-coordinate gather before the store point.

The path identities hold for arbitrary position weights. The numerical
specializations use the slot events of the admitted replay after any earlier
coverage, leaving the grouped gather, slot rounds and later rows unread.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PathBudget

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields)
open Reduce.Ports.StraddleFamily (headerFamily)
open CrossingRegistration CrossingRegistration.AdmittedShape
open Commitment (closingSpec closingChild)
open Classical

variable {p : OracleProtocolSpec} {M : Type} [AddCommMonoid M]

/-- Transport just the unread path along the checked answer. -/
def branchPath (k : Option (ValueFields F128) → OracleProtocolSpec)
    {actual answer : Option (ValueFields F128)} (h : actual = answer)
    (rest : Path (k answer)) : Path (k actual) := by
  cases h
  exact rest

/-- The path in `bothReplies` after a successful first check. The intervening
receiver is the load triple. The store continuation is inside the checked child. -/
def loadedPath (frame : PlacedHeader) (q : OracleProtocolSpec)
    (msg : Message .load) {sent : ValueFields F128} (good : decode .load msg = some sent)
    (store : Path (closingSpec frame .store q)) :
    Path (oneSpec frame .load (closingSpec frame .store q)) :=
  ⟨⟨⟩, msg, branchPath (afterSpec (closingSpec frame .store q)) good ⟨⟨⟩, store⟩⟩

section Positions

/-- Use the sampler-independent form of the position while transporting paths. -/
private def weights (p : OracleProtocolSpec) (path : Path p) (f : ℕ → M) : M :=
  ∑ c ∈ challengeNodesOn oracleRoles p path,
    if Subsingleton ((challengeSpec oracleRoles p).Range c) then 0 else f (before c)

private theorem onDraw_sum (u : Choreo.UniformChallenges p) (path : Path p) (f : ℕ → M) :
    (∑ c ∈ challengeNodesOn oracleRoles p path, onDraw u f c) = weights p path f := by
  simp only [weights, onDraw, before_eq u]

private theorem weights_branch (k : Option (ValueFields F128) → OracleProtocolSpec)
    {actual answer : Option (ValueFields F128)} (h : actual = answer)
    (rest : Path (k answer)) (f : ℕ → M) :
    weights (k actual) (branchPath k h rest) f = weights (k answer) rest f := by
  cases h
  rfl

private theorem weights_draw {X : Type} (charged : ¬ Subsingleton X)
    (rest : Path p) (f : ℕ → M) :
    weights (OracleProtocolSpec.challenge X p) ⟨⟨⟩, rest⟩ f =
      f 0 + weights p rest (fun j => f (1 + j)) := by
  conv_lhs => rw [weights]
  rw [sum_challengeNodesOn_receiver rfl]
  change (if Subsingleton X then 0 else f 0) +
    weights p rest (fun j => f ((if Subsingleton X then 0 else 1) + j)) = _
  simp only [ite_eq_right charged]

private theorem weights_message {X : Type} (k : X → OracleProtocolSpec)
    (x : X) (rest : Path (k x)) (f : ℕ → M) :
    weights (OracleProtocolSpec.message X k) ⟨x, rest⟩ f = weights (k x) rest f := by
  conv_lhs => rw [weights]
  rw [sum_challengeNodesOn_sender rfl]
  change weights (k x) rest (fun j => f (0 + j)) = _
  simp only [Nat.zero_add]

private theorem point_charged (frame : PlacedHeader) (family : Family) :
    ¬ Subsingleton (Point frame family) := by
  have pos : 0 < frame.logRecords family + family.valueBits := by
    cases family <;> simp only [Straddle.Family.valueBits] <;> omega
  exact (BinarySample.vector pos).charged

/-- No challenge of any kind survives the failed value identity. -/
theorem closing_stopped (frame : PlacedHeader) (family : Family) (q : OracleProtocolSpec)
    (msg : Message family) (bad : decode family msg = none)
    (rest : Path (closingChild (families frame).exitShape q (decode family msg))) :
    challengeNodesOn oracleRoles
      (closingChild (families frame).exitShape q (decode family msg)) rest = ∅ := by
  have empty : ∀ c : ChallengeNode oracleRoles
      (closingChild (families frame).exitShape q (decode family msg)), False := by
    rw [bad]
    exact fun c => c.val.elim
  exact Finset.eq_empty_iff_forall_notMem.mpr fun c _ => (empty c).elim

private theorem closing_weights (frame : PlacedHeader) (family : Family) (q : OracleProtocolSpec)
    (msg : Message family) (bad : decode family msg = none)
    (rest : Path (closingChild (families frame).exitShape q (decode family msg))) (f : ℕ → M) :
    weights (closingSpec frame family q) ⟨⟨⟩, msg, rest⟩ f = f 0 := by
  unfold closingSpec
  rw [weights_draw (point_charged frame family), weights_message]
  unfold weights
  rw [closing_stopped frame family q msg bad rest, Finset.sum_empty, add_zero]

/-- Only position zero is visited, regardless of the continuation or sampler. -/
theorem closing_stop_positions (frame : PlacedHeader) (family : Family) (q : OracleProtocolSpec)
    (u : Choreo.UniformChallenges (closingSpec frame family q))
    (msg : Message family) (bad : decode family msg = none)
    (rest : Path (closingChild (families frame).exitShape q (decode family msg))) (f : ℕ → M) :
    (∑ c ∈ challengeNodesOn oracleRoles (closingSpec frame family q) ⟨⟨⟩, msg, rest⟩,
      onDraw u f c) = f 0 :=
  (onDraw_sum u ⟨⟨⟩, msg, rest⟩ f).trans (closing_weights frame family q msg bad rest f)

/-- On the two-family path the store point is position two. The load gather
at position one contributes once, irrespective of the three coefficients. -/
theorem store_stop_positions (frame : PlacedHeader) (q : OracleProtocolSpec)
    (u : Choreo.UniformChallenges (oneSpec frame .load (closingSpec frame .store q)))
    (first : Message .load) {sent : ValueFields F128} (good : decode .load first = some sent)
    (msg : Message .store) (bad : decode .store msg = none)
    (rest : Path (closingChild (families frame).exitShape q (decode .store msg))) (f : ℕ → M) :
    (∑ c ∈ challengeNodesOn oracleRoles (oneSpec frame .load (closingSpec frame .store q))
      (loadedPath frame q first good ⟨⟨⟩, msg, rest⟩), onDraw u f c) =
        f 0 + (f 1 + f 2) := by
  rw [onDraw_sum]
  unfold loadedPath oneSpec
  rw [weights_draw (point_charged frame .load), weights_message]
  erw [weights_branch (afterSpec (closingSpec frame .store q)) good]
  change f 0 + weights (OracleProtocolSpec.challenge (Fin 3 → F128) (closingSpec frame .store q))
    ⟨⟨⟩, ⟨⟩, msg, rest⟩ (fun j => f (1 + j)) = _
  erw [weights_draw (BinarySample.vector (by decide : 0 < 3)).charged,
    closing_weights frame .store q msg bad rest]

end Positions

section Exchanges

open private squeeze_rows from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-- The full exchange still contains the two distinct parts of the closing
squeeze. Neither part is reached on a bad reply.
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather` -/
theorem closing_nodes (family : Spec.StraddleFamily) (m : ℕ) :
    let n := straddleValueWidth family m
    (exchange family m true).flatMap Event.nodes =
      [⟨.draw (.straddleValue family) 0, .binary n⟩,
       ⟨.draw (.straddleGather family) 0, .binary 1⟩,
       ⟨.draw (.straddleGather family) 1, .binary 1⟩] := by
  intro n
  have pos : 0 < n := by
    unfold n
    cases family <;> simp only [straddleValueWidth] <;> omega
  have value := squeeze_rows (.straddleValue family) (.phase 1) (group (.point n) 0)
    rfl (group_coordinates (.point n) 0) pos
  have loss : phaseLoss (group (.point n) 0) = n := by
    simp [group, GroupKind.len, pos.ne', phaseLoss, GroupKind.loss, relationBit]
  rw [loss] at value
  have point : (draw (.straddleValue family) (.phase 1) [group (.point n) 0]).flatMap
      Event.nodes = [⟨.draw (.straddleValue family) 0, .binary n⟩] := by
    simp only [← cycleRows_nodes, value, List.map_cons, List.map_nil]
  rw [exchange, List.flatMap_append, List.flatMap_append, point]
  rfl

/-- A rejected closing reply spends exactly its point, even with arbitrary
prices after the scheduled exchange.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem failed_closing (frame : PlacedHeader) (family : Family) (q : OracleProtocolSpec)
    (u : Choreo.UniformChallenges (closingSpec frame family q))
    (later : List Ledger.Epoch1.Node)
    (msg : Message family) (bad : decode family msg = none)
    (rest : Path (closingChild (families frame).exitShape q (decode family msg))) :
    let events := exchange (headerFamily family) (frame.logRecords family) true
    (∑ c ∈ challengeNodesOn oracleRoles (closingSpec frame family q) ⟨⟨⟩, msg, rest⟩,
      atNode u (events.flatMap Event.nodes ++ later) c) =
        nodeError (frame.logRecords family + family.valueBits) := by
  intro events
  unfold atNode events
  rw [closing_stop_positions frame family q u msg bad rest, closing_nodes]
  cases family <;> rfl

/-- The first value identity passed. Charge the load point, its gather and the
store point against the concatenated exchanges before the store stops. -/
theorem failed_store_after_load (frame : PlacedHeader) (q : OracleProtocolSpec)
    (u : Choreo.UniformChallenges (oneSpec frame .load (closingSpec frame .store q)))
    (later : List Ledger.Epoch1.Node)
    (first : Message .load) {sent : ValueFields F128} (good : decode .load first = some sent)
    (msg : Message .store) (bad : decode .store msg = none)
    (rest : Path (closingChild (families frame).exitShape q (decode .store msg))) :
    let events := exchange .load (frame.logRecords .load) false ++
      exchange .store (frame.logRecords .store) true
    (∑ c ∈ challengeNodesOn oracleRoles (oneSpec frame .load (closingSpec frame .store q))
        (loadedPath frame q first good ⟨⟨⟩, msg, rest⟩),
      atNode u (events.flatMap Event.nodes ++ later) c) =
        nodeError (frame.logRecords .load + 6) +
          (nodeError 1 + nodeError (frame.logRecords .store + 7)) := by
  intro events
  unfold atNode events
  rw [store_stop_positions frame q u first good msg bad rest, List.flatMap_append,
    load_nodes, closing_nodes]
  rfl

end Exchanges

section Replay

local notation "replay" => CrossingRegistration.AdmittedShape.replay

/-- Start at the first crossing point. Earlier M coverage, if present, has
already consumed its priced nodes. Keep the full window and any later prices. -/
def crossingBudget (r : ReplayShape) (later : List Ledger.Epoch1.Node) :=
  (r.slotEvents.flatMap Event.nodes).drop ((coverageInputs r).flatMap Event.nodes).length ++ later

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

/-- Without an M reservation this is the entire slot ledger, even when the
enabled but unreserved front has a no-pointer check. -/
theorem crossingBudget_unreserved (off : s.placement.integer = none)
    (later : List Ledger.Epoch1.Node) :
    crossingBudget (replay i a) later = (replay i a).slotEvents.flatMap Event.nodes ++ later := by
  have absent := (unreserved i a (i.placed.integer_none_iff.mp off)).2.2.2.2.1
  simp [crossingBudget, coverageInputs, absent]

private theorem budget_start {events : List Event}
    (inputs : (replay i a).slotInputEvents = coverageInputs (replay i a) ++ events)
    (later : List Ledger.Epoch1.Node) :
    ∃ extra, crossingBudget (replay i a) later = events.flatMap Event.nodes ++ extra := by
  obtain ⟨w, _, slots, _⟩ := slot_window i a
  have finish : ((replay i a).exit .slots).flatMap Event.nodes = [] := rfl
  have split : (replay i a).slotEvents.flatMap Event.nodes =
      (coverageInputs (replay i a)).flatMap Event.nodes ++ (events.flatMap Event.nodes ++ w.nodes) := by
    simp only [slots, inputs, List.flatMap_append, finish, List.flatMap_cons, List.flatMap_nil,
      Event.nodes, List.append_nil, List.append_assoc]
  refine ⟨w.nodes ++ later, ?_⟩
  rw [crossingBudget, split, List.drop_left, List.append_assoc]

/-- With only a load reserved, the grouped closing branch stops at its
three-field message. The charge uses the selected record width. -/
theorem rejected_load_only (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store = 0)
    (q : OracleProtocolSpec) (u : Choreo.UniformChallenges (closingSpec i.frame .load q))
    (later : List Ledger.Epoch1.Node)
    (msg : Message .load) (bad : decode .load msg = none)
    (rest : Path (closingChild (families i.frame).exitShape q (decode .load msg))) :
    (∑ c ∈ challengeNodesOn oracleRoles (closingSpec i.frame .load q) ⟨⟨⟩, msg, rest⟩,
      atNode u (crossingBudget (replay i a) later) c) =
        nodeError (i.frame.logRecords .load + 6) := by
  obtain ⟨_, _, inputs, _⟩ := load_only i a load store q
  obtain ⟨extra, start⟩ := budget_start i a inputs later
  rw [start]
  exact failed_closing i.frame .load q u extra msg bad rest

/-- A lone store has an additional lane coordinate and a four-field message. -/
theorem rejected_store_only (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store ≠ 0)
    (q : OracleProtocolSpec) (u : Choreo.UniformChallenges (closingSpec i.frame .store q))
    (later : List Ledger.Epoch1.Node)
    (msg : Message .store) (bad : decode .store msg = none)
    (rest : Path (closingChild (families i.frame).exitShape q (decode .store msg))) :
    (∑ c ∈ challengeNodesOn oracleRoles (closingSpec i.frame .store q) ⟨⟨⟩, msg, rest⟩,
      atNode u (crossingBudget (replay i a) later) c) =
        nodeError (i.frame.logRecords .store + 7) := by
  obtain ⟨_, _, inputs, _⟩ := store_only i a load store q
  obtain ⟨extra, start⟩ := budget_start i a inputs later
  rw [start]
  exact failed_closing i.frame .store q u extra msg bad rest

/-- The decoded first load spends one gather row before the rejected store.
This is the wire of `Commitment.bothReplies` on the selected reservations. -/
theorem rejected_store_both (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store ≠ 0)
    (q : OracleProtocolSpec)
    (u : Choreo.UniformChallenges (oneSpec i.frame .load (closingSpec i.frame .store q)))
    (later : List Ledger.Epoch1.Node)
    (first : Message .load) {sent : ValueFields F128} (good : decode .load first = some sent)
    (msg : Message .store) (bad : decode .store msg = none)
    (rest : Path (closingChild (families i.frame).exitShape q (decode .store msg))) :
    (∑ c ∈ challengeNodesOn oracleRoles (oneSpec i.frame .load (closingSpec i.frame .store q))
        (loadedPath i.frame q first good ⟨⟨⟩, msg, rest⟩),
      atNode u (crossingBudget (replay i a) later) c) =
        nodeError (i.frame.logRecords .load + 6 + 1 + (i.frame.logRecords .store + 7)) := by
  obtain ⟨_, _, inputs, _⟩ := both_occupied i a load store q
  obtain ⟨extra, start⟩ := budget_start i a inputs later
  rw [start]
  refine (failed_store_after_load i.frame q u extra first good msg bad rest).trans ?_
  simp only [nodeError, Nat.cast_add, div_eq_mul_inv, add_mul, add_assoc]

/-- A concrete failed first reply reaches neither the triple nor the closing store. -/
theorem bad_first_load (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store ≠ 0)
    (q : OracleProtocolSpec) [Choreo.HasUniformChallenges q] (later : List Ledger.Epoch1.Node) :
    let next := closingSpec i.frame .store q
    let msg : Message .load := ![1, 0, 0]
    decode .load msg = none ∧
      ∃ rest : Path (afterSpec next (decode .load msg)),
        (∑ c ∈ challengeNodesOn oracleRoles (oneSpec i.frame .load next) ⟨⟨⟩, msg, rest⟩,
          atNode (oneUniform i.frame .load next).uniform (crossingBudget (replay i a) later) c) =
            nodeError (i.frame.logRecords .load + 6) := by
  intro next msg
  have bad : decode .load msg = none := by
    change Straddle.readValues .load [(1 : F128), 0, 0] = none
    simp [Straddle.readValues]
  obtain ⟨_, _, inputs, _⟩ := both_occupied i a load store q
  obtain ⟨extra, start⟩ := budget_start i a inputs later
  let rest := branchPath (afterSpec next) bad ⟨⟩
  refine ⟨bad, rest, ?_⟩
  rw [start, List.flatMap_append, List.append_assoc]
  exact failed_load i.frame next
    ((exchange .store (i.frame.logRecords .store) true).flatMap Event.nodes ++ extra) msg bad rest

/-- A valid zero load followed by a store whose values sum to one. This path
exists for every tail, even if that tail itself has no complete path. -/
theorem bad_closing_store (load : i.frame.ranks .load ≠ 0) (store : i.frame.ranks .store ≠ 0)
    (q : OracleProtocolSpec)
    (u : Choreo.UniformChallenges (oneSpec i.frame .load (closingSpec i.frame .store q)))
    (later : List Ledger.Epoch1.Node) :
    let first : Message .load := ![0, 0, 0]
    let msg : Message .store := ![1, 0, 0, 0]
    decode .store msg = none ∧
      ∃ (good : decode .load first = some ⟨0, 0, 0, none⟩)
        (rest : Path (closingChild (families i.frame).exitShape q (decode .store msg))),
        (∑ c ∈ challengeNodesOn oracleRoles (oneSpec i.frame .load (closingSpec i.frame .store q))
            (loadedPath i.frame q first good ⟨⟨⟩, msg, rest⟩),
          atNode u (crossingBudget (replay i a) later) c) =
            nodeError (i.frame.logRecords .load + 6 + 1 + (i.frame.logRecords .store + 7)) := by
  intro first msg
  have good : decode .load first = some ⟨0, 0, 0, none⟩ := by
    change Straddle.readValues .load [(0 : F128), 0, 0] = _
    simp [Straddle.readValues]
  have bad : decode .store msg = none := by
    change Straddle.readValues .store [(1 : F128), 0, 0, 0] = none
    simp [Straddle.readValues]
  let rest := branchPath (closingChild (families i.frame).exitShape q) bad ⟨⟩
  exact ⟨bad, good, rest, rejected_store_both i a load store q u later first good msg bad rest⟩

end Replay

end BinaryJoltQed.Piop.Composition.Epoch1.PathBudget
