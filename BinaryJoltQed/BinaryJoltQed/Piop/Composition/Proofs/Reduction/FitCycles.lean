import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles

/-!
# The checked cycle block of the public ledger

Without an M reservation the cycle coverage check consumes no row. The
memory reader starts immediately after the optional crossing weights.
The cycle block fits before any fitting memory tail, and its node prices
agree with the staged error for every selection on the original sheets.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.FitCycles

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open CrossingRegistration.ResumeCycles (localTail memoryTail)
open Commitment (reader)
open Router.Slots (Errors)
open Memory.Bytecode.HostComposition (errors)
open PathBudget (Fits atNode)
open BinaryDraws (price)
open private CrossingRegistration.cycleMoves CrossingRegistration.router_specs from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private CrossingRegistration.decode_encode from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistration
open private PublicRows.one_part from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
open private cycleRows_append linear_rows squeeze_rows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private Configured.LinkProof.degrees from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Price
open private linear_loss from BinaryJoltQed.Piop.Ledger.Proofs.Statements

local notation "replay" => AdmittedShape.replay

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

/-- The fixed schedule before memory, including the post-batch weights. -/
def block : Moves := CrossingRegistration.cycleMoves (reader i).admitted.logT (families i.frame)

/-- The public-program suffix, including any deferred column opening. -/
def memoryNodes (r : ReplayShape) : List Ledger.Epoch1.Node :=
  (r.readEvents ++ r.valueEvents ++ r.bytecodeEvents ++
    r.reductionEvents ++ r.openingEvents).flatMap Event.nodes

/-- Both disabled and enabled-empty M leave the coverage check in place.
The admitted replay has neither product reads nor a pointer certificate.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem cycle_events (off : s.placement.integer = none) :
    let r := replay i a
    r.cycleEvents = checkedCycleEvents r ++ [.check .coverage] := by
  intro r
  have products : r.products = [] := rfl
  have absent : r.reserved = none :=
    (AdmittedShape.unreserved i a (i.placed.integer_none_iff.mp off)).2.2.2.2.1
  simp only [ReplayShape.cycleEvents, products, absent, Option.toList_none,
    List.flatMap_nil, List.append_nil, checkedCycleEvents, cycleBatchEvents]

private theorem one_linear (site : Site) (n : ℕ) :
    PublicRows.rows (plainLinear site n) = cycleRows (plainLinear site n) :=
  PublicRows.one_part site .plain (group (.linear n) 0) rfl

private theorem checked_rows (r : ReplayShape) :
    PublicRows.rows (checkedCycleEvents r) = cycleRows (checkedCycleEvents r) := by
  have inputs : PublicRows.rows (if r.crossings.isEmpty then [] else [.absorb .cycleInputs]) =
      cycleRows (if r.crossings.isEmpty then [] else [.absorb .cycleInputs]) := by
    split <;> rfl
  have rounds (w : Ledger.Epoch1.Window) :
      PublicRows.rows (sumcheck w) = cycleRows (sumcheck w) := by
    unfold sumcheck
    split <;> rfl
  have terminal : PublicRows.rows (r.exit .cycles) = cycleRows (r.exit .cycles) := rfl
  simp only [checkedCycleEvents, cycleBatchEvents, PublicRows.rows_append, cycleRows_append,
    PublicRows.one_part .link (.phase 1) r.linkGroups rfl, inputs, one_linear, rounds, terminal]

/-- The width at each indexed node agrees with the checked cycle price table. -/
theorem cycle_rows (off : s.placement.integer = none) :
    let r := replay i a
    PublicRows.rows r.cycleEvents = cycleRows (checkedCycleEvents r) := by
  intro r
  have events : r.cycleEvents = checkedCycleEvents r ++ [.check .coverage] :=
    cycle_events i a off
  rw [events, PublicRows.rows_append, checked_rows]
  exact List.append_nil _

private theorem link_rows (gs : List ChallengeGroup) :
    cycleRows (draw .link (.phase 1) [gs]) =
      if coordinates gs = 0 then []
      else [(coordinates gs, ⟨.draw .link 0, .binary (phaseLoss gs)⟩)] := by
  split
  · rename_i empty
    simp [draw, fieldDraw, empty, cycleRows]
  · rename_i pos
    exact squeeze_rows .link (.phase 1) gs rfl rfl (Nat.pos_of_ne_zero pos)

private theorem weight_rows (n : ℕ) :
    cycleRows (plainLinear .straddleWeights n) =
      if n = 0 then [] else [(n, ⟨.draw .straddleWeights 0, .binary 1⟩)] := by
  cases n with
  | zero => rfl
  | succ n =>
    have pos := Nat.succ_pos n
    rw [linear_rows _ pos, linear_loss pos.ne', ite_eq_right pos.ne']

private theorem round_rows (r : ReplayShape) :
    cycleRows (sumcheck ⟨.cycles, .binary, r.logT, 5, r.cycleMembers, [], []⟩) =
      PublicRows.roundRows .cycles r.logT 5 := by
  let w : Ledger.Epoch1.Window := ⟨.cycles, .binary, r.logT, 5, r.cycleMembers, [], []⟩
  have hosted : hostedDegrees w.rounds w.degree w.members = List.replicate r.logT 5 :=
    Configured.LinkProof.degrees r.logT (r.pending.toNat + r.crossings.length)
  have deg : w.degrees = List.replicate r.logT 5 := by
    simp only [Window.degrees, w, List.getD_nil, Nat.max_zero]
    rw [List.zipIdx_map_fst]
    exact hosted
  change cycleRows (sumcheck w) = _
  rw [sumcheck, hosted]
  split
  · rename_i empty
    have zero := List.length_eq_zero_iff.mpr (List.isEmpty_iff.mp empty)
    rw [List.length_replicate] at zero
    rewrite [zero]
    rfl
  · simp only [cycleRows, List.flatMap_cons, List.flatMap_nil, List.append_nil, Event.nodes,
      Window.nodes, deg]
    rfl

/-- The joint pending claim contributes one batching coefficient when either
crossing is reserved. The final vector has one coordinate per reservation
and one price even with two families. Idle ranks do not change these widths.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem ordered (off : s.placement.integer = none) :
    let r := replay i a
    let k := r.crossings.length
    PublicRows.rows r.cycleEvents =
      (if coordinates r.linkGroups = 0 then ([] : List PublicRows.Row)
        else [(coordinates r.linkGroups, ⟨.draw .link 0, .binary (phaseLoss r.linkGroups)⟩)]) ++
      ([(5 + ((!r.crossings.isEmpty).toNat + k),
        ⟨.draw (.batching .cycles) 0, .binary 1⟩)] : List PublicRows.Row) ++
      PublicRows.roundRows .cycles r.logT 5 ++
      (if k = 0 then ([] : List PublicRows.Row)
        else [(k, ⟨.draw .straddleWeights 0, .binary 1⟩)]) := by
  intro r k
  have absent : r.reserved = none :=
    (AdmittedShape.unreserved i a (i.placed.integer_none_iff.mp off)).2.2.2.2.1
  have pending : r.pending = !r.crossings.isEmpty := by
    rewrite [ReplayShape.pending, absent]
    rfl
  have inputs : cycleRows (if r.crossings.isEmpty then [] else [.absorb .cycleInputs]) = [] := by
    split <;> rfl
  have terminal : cycleRows (r.exit .cycles) = [] := rfl
  have pos : 0 < 5 + r.cycleMembers.length := Nat.add_pos_left (by decide) _
  have batch := linear_rows (.batching .cycles) pos
  rw [linear_loss pos.ne'] at batch
  have width : r.cycleMembers.length = (!r.crossings.isEmpty).toNat + k := by
    rw [ReplayShape.cycleMembers, List.length_replicate, pending]
  have same : PublicRows.rows r.cycleEvents = cycleRows (checkedCycleEvents r) :=
    cycle_rows i a off
  rw [same]
  simp only [checkedCycleEvents, cycleBatchEvents, cycleRows_append, inputs, terminal,
    List.append_nil, link_rows, batch, round_rows, weight_rows]
  rw [width]

/-- The next charged position after cycles is position zero of the read ledger. -/
theorem later_eq (off : s.placement.integer = none) :
    let r := replay i a
    PublicRows.later r = (cycleRows (checkedCycleEvents r)).map Prod.snd ++ memoryNodes r := by
  intro r
  have image : r.imageEvents = [] := rfl
  have nodes : r.cycleEvents.flatMap Event.nodes =
      (cycleRows (checkedCycleEvents r)).map Prod.snd :=
    (PublicRows.rows_nodes r.cycleEvents).symm.trans (congrArg (List.map Prod.snd)
      (cycle_rows i a off))
  simp only [PublicRows.later, memoryNodes, image, List.append_nil, List.flatMap_append, nodes,
    List.append_assoc]

/-- Put the cycle cut back into the public list, after the actual slot rows. -/
theorem public_cut (off : s.placement.integer = none) :
    let r := replay i a
    Configured.publicNodes s =
      (PublicRows.outerRows s ++ PublicRows.slotRows s ++
        cycleRows (checkedCycleEvents r)).map Prod.snd ++ memoryNodes r := by
  intro r
  rw [PublicRows.noM i a off, later_eq i a off]
  simp only [List.map_append, List.append_assoc, r]

/-- The reader transports time from this frame. Both crossing dimensions
come from its reservations and the M bit from the admitted placement. -/
theorem dimensions (p : Native (ResumeCycles.oracles i) (ResumeCycles.placement i)) :
    CycleDimensions p.host (replay i a) := by
  refine ⟨rfl, (reader i).time.symm, congrArg Join.Families.load p.families,
    congrArg Join.Families.store p.families, ?_, rfl, rfl⟩
  exact (congrArg Join.Families.integer p.families).trans (AdmittedShape.occupancy i a).2.1.symm

/- A zero response witnesses only that the fixed schedule has an implementation.
No claim about its agreement with any committed table is used. -/
private theorem selection (frame : Spec.Epoch1.PlacedHeader) (f : Straddle.Family) :
    Nonempty (Selection frame f) := by
  by_cases occ : (portGeometry frame).occupied f = true
  · let v : Straddle.ValueFields F128 := ⟨0, 0, 0, if f = .store then some 0 else none⟩
    have delta : v.delta.isSome = decide (f = .store) := by cases f <;> rfl
    have zero : v.total = 0 := by cases f <;> simp [v, Straddle.ValueFields.total]
    let sample : Sample frame f :=
      ⟨fun _ => 0, encode v f, v, CrossingRegistration.decode_encode (family := f) v delta zero,
        fun _ => 0⟩
    exact ⟨⟨some sample, occ.symm⟩⟩
  · exact ⟨⟨none, (Bool.eq_false_iff.mpr occ).symm⟩⟩

/-- Every path through the common cycle block draws the exact ordered rows.
The verifier route and the values received at registration do not index the wire. -/
theorem draws (off : s.placement.integer = none) :
    BinaryDraws (block i).spec (cycleRows (checkedCycleEvents (replay i a))) := by
  obtain ⟨lo⟩ := selection i.frame .load
  obtain ⟨st⟩ := selection i.frame .store
  let p := ResumeCycles.plan off i (fun _ _ => 0) ⟨lo, st⟩
  have same : p.source.checkedSpec = (block i).spec := (CrossingRegistration.router_specs p).2
  rw [← same]
  exact p.source.run_prices (dimensions i a p)

/-- Start at the actual continuation of the slot return. Only the unread
memory-through-opening part needs its own space proof. -/
theorem fits (off : s.placement.integer = none)
    (tail : Fits (memoryTail i).uniform (memoryNodes (replay i a))) :
    Fits (localTail i).uniform (PublicRows.later (replay i a)) := by
  rw [later_eq i a off]
  exact PathBudget.prepend_binary (p := (block i).spec) (q := (memoryTail i).spec)
    (memoryTail i).uniform (localTail i).uniform _ _ (draws i a off) tail

/-- The suffix retains its own positions and singleton convention, even
before proving that its charged lookups fit. -/
theorem atNode_eq (off : s.placement.integer = none) :
    atNode (localTail i).uniform (PublicRows.later (replay i a)) =
      errors (p := (block i).spec) (q := (memoryTail i).spec)
        (price (cycleRows (checkedCycleEvents (replay i a))))
        (atNode (memoryTail i).uniform (memoryNodes (replay i a))) := by
  rw [later_eq i a off]
  exact PathBudget.atNode_prepend_binary (p := (block i).spec) (q := (memoryTail i).spec)
    (memoryTail i).uniform (localTail i).uniform (draws i a off) _

/-- Transport along the very schedule equality used to resume the reader.
For every pair of selections the first error is the staged cycle error,
including the crossing vector once. -/
theorem staged (off : s.placement.integer = none)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame) :
    let p := ResumeCycles.plan off i route xs
    let cost : Errors (localTail i).spec :=
      atNode (localTail i).uniform (PublicRows.later (replay i a))
    let e : (localTail i).spec =
        FreeM.append p.source.checkedSpec (fun _ => (memoryTail i).spec) :=
      ResumeCycles.schedule off i route xs
    (e ▸ cost : Errors (FreeM.append p.source.checkedSpec fun _ => (memoryTail i).spec)) =
      errors (cycleWeightError p.source (nodeError (phaseLoss (replay i a).linkGroups)))
        (atNode (memoryTail i).uniform (memoryNodes (replay i a))) := by
  intro p cost e
  have first : (block i).spec = p.source.checkedSpec :=
    (CrossingRegistration.router_specs p).2.symm
  refine (congrArg (fun err : Errors (localTail i).spec =>
    (e ▸ err : Errors (FreeM.append p.source.checkedSpec fun _ => (memoryTail i).spec)))
      (atNode_eq i a off)).trans ?_
  exact p.source.staged_weight_errors (dimensions i a p) (q := (memoryTail i).spec) first
    (atNode (memoryTail i).uniform (memoryNodes (replay i a))) e

private theorem same_events {r t : ReplayShape} (time : r.logT = t.logT)
    (cross : r.crossings = t.crossings) (pending : r.pending = t.pending) :
    checkedCycleEvents r = checkedCycleEvents t := by
  have terminal : r.exit .cycles = t.exit .cycles := by
    simp [ReplayShape.exit, ReplayShape.closure]
  simp only [checkedCycleEvents, cycleBatchEvents, ReplayShape.linkGroups,
    ReplayShape.cycleMembers, time, cross, pending, terminal]

/-- The projection used by the failed-cycle alternative has precisely the
same checked events. No other replay fields need to be identified. -/
theorem projection (p : Native (ResumeCycles.oracles i) (ResumeCycles.placement i)) :
    checkedCycleEvents (replay i a) = checkedCycleEvents p.cycleProjection := by
  refine same_events (r := replay i a) (t := p.cycleProjection) (reader i).time rfl ?_
  exact congrArg (fun b => b || (replay i a).gathered)
    ((dimensions i a p).integer.symm.trans p.cycle_dimensions.integer)

/-- Use a table indexed by all challenges only when the remaining rows have
that price alignment. Fit alone would not justify this change of index. -/
theorem price_eq (off : s.placement.integer = none)
    (p : Native (ResumeCycles.oracles i) (ResumeCycles.placement i))
    (later : List PublicRows.Row)
    (aligned : atNode (memoryTail i).uniform (memoryNodes (replay i a)) =
      price (s := (memoryTail i).spec) later) :
    atNode (localTail i).uniform (PublicRows.later (replay i a)) =
      price (s := (localTail i).spec)
        (cycleRows (checkedCycleEvents p.cycleProjection) ++ later) := by
  rw [atNode_eq i a off, aligned, ← projection i a p]
  exact ((draws i a off).price_append (memoryTail i).spec later).symm

end BinaryJoltQed.Piop.Composition.Epoch1.FitCycles
