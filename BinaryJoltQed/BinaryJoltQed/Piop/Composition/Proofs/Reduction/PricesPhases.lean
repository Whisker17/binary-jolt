import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
import BinaryJoltQed.Piop.Composition.Proofs.Position.Batches

/-!
# Challenge labels of the checked cycle script

The ledger identifies each draw by site and part. The staged script numbers the
draws separately from the rounds. The crossing weights come after the rounds,
but their draw index immediately follows the batching coefficients.

* `cycle_phase_order` translates every ledger entry without dropping any part.
* `CycleSource.staged_names` checks the labels on the actual batch and its continuation.
* `CycleSource.ordered_challenges` matches each entry to one challenge on every path.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open private cycleRows_append cycleWindow cycle_window_size ledgerLinks link_positive
  no_link_rows link_width squeeze_rows linear_rows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-- The optional link shifts the batching and crossing draw indices by one.
A second part at any of these sites would have no label. -/
def cycleLabel (linked : Bool) : NodeId → Option PhaseId
  | .draw .link 0 => some ⟨.routerCycles, 0, .draw 0⟩
  | .draw (.batching .cycles) 0 => some ⟨.routerCycles, 0, .draw linked.toNat⟩
  | .round .cycles i => some ⟨.routerCycles, 0, .round i⟩
  | .draw .straddleWeights 0 => some ⟨.routerCycles, 0, .draw (1 + linked.toNat)⟩
  | _ => none

/-- The list ends with one joint draw exactly when a crossing is occupied. -/
def cyclePhaseIds (shape : ReplayShape) : List PhaseId :=
  let draws := 1 + (shape.load.isSome || shape.store.isSome).toNat
  hostedIds .routerCycles draws shape.logT ++
    if shape.crossings.length = 0 then [] else [⟨.routerCycles, 0, .draw draws⟩]

private def labels (linked : Bool) (events : List Event) : List (Option PhaseId) :=
  (cycleRows events).map fun row => cycleLabel linked row.2.id

private theorem labels_append (linked : Bool) (a b : List Event) :
    labels linked (a ++ b) = labels linked a ++ labels linked b := by
  simp only [labels, cycleRows_append, List.map_append]

private theorem round_labels (shape : ReplayShape) (linked : Bool) :
    labels linked (sumcheck (cycleWindow shape)) =
      (List.range shape.logT).map fun i => some (⟨.routerCycles, 0, .round i⟩ : PhaseId) := by
  have size : (cycleWindow shape).degrees.length = shape.logT := by
    simp only [Window.degrees, List.length_map, List.length_zipIdx, cycleWindow,
      cycle_window_size]
  unfold sumcheck
  split
  · rename_i empty
    have zero := List.length_eq_zero_iff.mpr (List.isEmpty_iff.mp empty)
    change (hostedDegrees shape.logT 5 shape.cycleMembers).length = 0 at zero
    rw [cycle_window_size] at zero
    simp [labels, cycleRows, zero]
  · rw [← size, List.range_eq_range', ← List.zipIdx_map_snd 0 (cycleWindow shape).degrees]
    simp only [labels, cycleRows, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      Event.nodes, Window.nodes, List.map_map, Function.comp_def]
    rfl

private theorem link_labels (shape : ReplayShape) (linked : Bool) :
    labels linked (draw .link (.phase 1) [shape.linkGroups]) =
      if (ledgerLinks shape).present then [some ⟨.routerCycles, 0, .draw 0⟩] else [] := by
  unfold labels
  split
  · rename_i present
    simp only [squeeze_rows .link (.phase 1) shape.linkGroups rfl (link_width shape)
      (link_positive shape present), List.map_cons, List.map_nil, cycleLabel]
  · rename_i absent
    simp only [no_link_rows shape absent, List.map_nil]

private theorem weight_labels (n : ℕ) (linked : Bool) :
    labels linked (plainLinear .straddleWeights n) =
      if n = 0 then [] else [some ⟨.routerCycles, 0, .draw (1 + linked.toNat)⟩] := by
  cases n with
  | zero => rfl
  | succ n =>
    simp [labels, linear_rows .straddleWeights (Nat.succ_pos n), cycleLabel]

/-- In order, each ledger node has exactly the local label for its draw or
round. In particular two crossing coefficients still give one labelled node. -/
theorem cycle_phase_order (shape : ReplayShape) :
    ((checkedCycleEvents shape).flatMap Event.nodes).map
        (fun node => cycleLabel (shape.load.isSome || shape.store.isSome) node.id) =
      (cyclePhaseIds shape).map some := by
  let linked := (ledgerLinks shape).present
  have inputs : labels linked
      (if shape.crossings.isEmpty then [] else [.absorb .cycleInputs]) = [] := by
    split <;> rfl
  have terminal : labels linked (shape.exit .cycles) = [] := rfl
  have batch : labels linked (plainLinear (.batching .cycles) (5 + shape.cycleMembers.length)) =
      [some ⟨.routerCycles, 0, .draw linked.toNat⟩] := by
    have pos : 0 < 5 + shape.cycleMembers.length := Nat.add_pos_left (by decide) _
    simp only [labels, linear_rows (.batching .cycles) pos, List.map_cons, List.map_nil, cycleLabel]
  have rounds := round_labels shape linked
  unfold cycleWindow at rounds
  rw [← cycleRows_nodes, List.map_map]
  change labels linked (checkedCycleEvents shape) =
    (hostedIds .routerCycles (1 + linked.toNat) shape.logT ++
      if shape.crossings.length = 0 then [] else
        [(⟨.routerCycles, 0, .draw (1 + linked.toNat)⟩ : PhaseId)]).map some
  simp only [checkedCycleEvents, cycleBatchEvents, labels_append, inputs, terminal, batch,
    link_labels, rounds, weight_labels, List.append_nil, List.map_append, hostedIds,
    List.map_map, Function.comp_def]
  unfold linked
  cases (ledgerLinks shape).present <;> by_cases h : shape.crossings.length = 0 <;>
    simp only [h, ↓reduceIte] <;> rfl

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} {shape : ReplayShape}

/-- The host fixes the opening types even before any prover messages are supplied. -/
private theorem key_opening (source : CycleSource host placement) :
    Nonempty (keyBatch host source.links).batch.Opening := by
  have native : Nonempty host.native.batch.Opening := by
    rw [host.nativeWire]
    exact ⟨⟨⟨Verifier.Stages.Router.Cycles.Values.ofVector (Vector.replicate 18 0),
      fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0⟩, fun _ => 0⟩⟩
  have ports : Nonempty host.ports.Opening := by
    rw [host.ports.wire]
    exact ⟨⟨fun _ => ⟨0, 0⟩, 0, fun _ => 0⟩⟩
  obtain ⟨a⟩ := native
  obtain ⟨b⟩ := ports
  let keys : StraddleOpening host.load host.store := ⟨fun _ => ⟨0, 0⟩, 0⟩
  unfold keyBatch
  split
  · exact ⟨((a, b, (0 : host.Values)), keys)⟩
  · exact ⟨((a, b), keys)⟩

private theorem configured_count (shape : ReplayShape) (Opening : Type) [Nonempty Opening] :
    Count (configuredProtocolSpec shape.logT (ledgerLinks shape).phase
      (5 + shape.cycleMembers.length) Opening)
      ((1 + (ledgerLinks shape).present.toNat) + shape.logT) := by
  have core : Count (configuredCoreSpec shape.logT (5 + shape.cycleMembers.length) Opening)
      (1 + shape.logT) := by
    have : Nonempty (Fin (5 + shape.cycleMembers.length)) :=
      ⟨⟨0, Nat.add_pos_left (by decide : 0 < 5) _⟩⟩
    have terminal : Count (OracleProtocolSpec.message Opening fun _ =>
        OracleProtocolSpec.done) 0 := .message fun _ => .done
    exact .challenge ((Count.sumcheck quinticCodec shape.logT).append terminal)
  unfold Join.CrossingLinks.phase
  cases h : (ledgerLinks shape).present with
  | false => exact core
  | true =>
    let phase : LinkPhase :=
      ⟨(ledgerLinks shape).drawCount, false, false, 0, 0, shape.load.isSome, shape.store.isSome⟩
    have : Nonempty (Fin phase.draws) := ⟨⟨0, link_positive shape h⟩⟩
    have link : Count (linkPhaseSpec phase) 1 := .challenge (.message fun _ => .done)
    rw [Nat.add_assoc]
    exact link.append core

namespace CycleSource

open private links_eq crossing_count from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

variable (source : CycleSource host placement)

/-- The phase map supplied to the first step of `source.staged`. -/
def checkedPhases : PhaseMap source.checkedSpec :=
  PhaseMap.append _ _ (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat))
    (PhaseMap.append _ _ source.postPhases (fun node => node.val.elim))

include source in
private theorem link_present (dims : CycleDimensions host shape) :
    host.phase.isSome = (ledgerLinks shape).present := by
  have phase : host.phase = (ledgerLinks shape).phase :=
    congrArg Join.CrossingLinks.phase (links_eq source dims)
  rw [phase, Join.CrossingLinks.phase]
  cases (ledgerLinks shape).present <;> rfl

private theorem batch_spells (dims : CycleDimensions host shape) :
    Spells (spec := host.runSpec (keyBatch host source.links).toBatch)
      (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat))
      (hostedIds .routerCycles (1 + (ledgerLinks shape).present.toNat) shape.logT) := by
  let batch := (keyBatch host source.links).batch
  have : Nonempty batch.Opening := key_opening source
  have count : batch.count = 5 + shape.cycleMembers.length := source.key_count dims
  have phase : host.phase = (ledgerLinks shape).phase :=
    congrArg Join.CrossingLinks.phase (links_eq source dims)
  have core := configured_count shape batch.Opening
  rw [← count, ← phase] at core
  have total : Count (host.runSpec (keyBatch host source.links).toBatch)
      ((1 + (ledgerLinks shape).present.toNat) + shape.logT) := by
    have h : Count (configuredProtocolSpec admitted.logT host.phase batch.count batch.Opening)
        ((1 + (ledgerLinks shape).present.toNat) + shape.logT) := by
      rw [dims.cycles]
      exact core
    exact h.append Count.done
  rw [source.link_present dims]
  exact total.hosted .routerCycles

private theorem post_spells (dims : CycleDimensions host shape) :
    Spells source.postPhases
      (if shape.crossings.length = 0 then [] else
        [⟨.routerCycles, 0, .draw (1 + (ledgerLinks shape).present.toNat)⟩]) := by
  have total : Count host.afterBatchSpec (if shape.crossings.length = 0 then 0 else 1) := by
    rw [JoinHost.afterBatchSpec, source.afterBatch_shape.1, source.afterBatch_shape.2,
      crossing_count dims]
    cases shape.crossings.length with
    | zero => exact .done
    | succ n => exact .challenge .done
  unfold postPhases
  rw [source.link_present dims]
  split <;> rename_i h
  · rw [ite_eq_left h] at total
    exact total.empty _
  · rw [ite_eq_right h] at total
    exact total.single _

/-- Every possible sequence of cycle messages gives the same phase order. -/
theorem checked_spells (dims : CycleDimensions host shape) :
    Spells source.checkedPhases (cyclePhaseIds shape) := by
  have rest := (source.post_spells dims).append
    (Spells.done (fun node => node.val.elim))
  rw [List.append_nil] at rest
  exact (source.batch_spells dims).append rest

/-- Check the phase map in `staged` itself, with no restriction on the output
used by the next batch. -/
theorem staged_names (dims : CycleDimensions host shape) (statement : host.Statement)
    (rest : CycleResult host source.links placement → Batches oracles.bundle)
    {ids : List PhaseId} (later : ∀ output, (rest output).Names ids) :
    (source.staged statement rest).Names (cyclePhaseIds shape ++ ids) :=
  .step (source.checked_spells dims) later

end CycleSource

/-- A scalar has width one. A nonempty vector is a single challenge with all
of its coordinates, including when its width is also one. -/
inductive BinarySample : Type → ℕ → Prop where
  | scalar : BinarySample F128 1
  | vector {n : ℕ} (pos : 0 < n) : BinarySample (Fin n → F128) n

/-- Every represented sample has at least two outcomes. -/
theorem BinarySample.charged {X : Type} {n : ℕ} (sample : BinarySample X n) :
    ¬ Subsingleton X := by
  cases sample with
  | scalar => exact not_subsingleton F128
  | vector pos =>
    have : Nonempty (Fin _) := ⟨⟨0, pos⟩⟩
    exact not_subsingleton _

open private width from BinaryJoltQed.Piop.Composition.Proofs.Position.Path

/-- Every actual challenge has a ledger row of the correct width. Since the
vectors are nonempty, the local index also counts the preceding charged nodes. -/
theorem BinaryDraws.sample_at {s : OracleProtocolSpec} {rows : List (ℕ × Ledger.Epoch1.Node)}
    (draws : BinaryDraws s rows) (c : ChallengeNode oracleRoles s) :
    PhaseMap.localIndex c = before c ∧
      ∃ row, rows[before c]? = some row ∧
        BinarySample ((challengeSpec oracleRoles s).Range c) row.1 := by
  induction draws with
  | done => exact c.val.elim
  | message _ ih =>
    rcases c with ⟨_ | ⟨x, child⟩, h⟩
    · exact nomatch h
    · obtain ⟨index, entry⟩ := ih x ⟨child, h⟩
      refine ⟨congrArg (0 + ·) index, ?_⟩
      rw [before, show width (.message _) = 0 from rfl, Nat.zero_add]
      exact entry
  | @scalar rest row rows _ ih =>
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, h⟩
    · exact ⟨rfl, (1, row), rfl, .scalar⟩
    · obtain ⟨index, entry⟩ := ih ⟨child, h⟩
      have one : width (.challenge F128) = 1 := by simp [width, not_subsingleton F128]
      simp only [OracleProtocolSpec.challenge, before, one]
      refine ⟨congrArg (1 + ·) index, ?_⟩
      simp only [Nat.one_add, List.getElem?_cons_succ]
      exact entry
  | @vector rest row rows n pos _ ih =>
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, h⟩
    · exact ⟨rfl, (n, row), rfl, .vector pos⟩
    · obtain ⟨index, entry⟩ := ih ⟨child, h⟩
      have one : width (.challenge (Fin n → F128)) = 1 := by
        simp [width, (BinarySample.vector pos).charged]
      simp only [OracleProtocolSpec.challenge, before, one]
      refine ⟨congrArg (1 + ·) index, ?_⟩
      simp only [Nat.one_add, List.getElem?_cons_succ]
      exact entry

private theorem label_at {i : ℕ} {row : ℕ × Ledger.Epoch1.Node}
    (found : (cycleRows (checkedCycleEvents shape))[i]? = some row) :
    ∃ id, (cyclePhaseIds shape)[i]? = some id ∧
      cycleLabel (shape.load.isSome || shape.store.isSome) row.2.id = some id := by
  have same := congrArg (fun ids : List (Option PhaseId) => ids[i]?) (cycle_phase_order shape)
  simp only [← cycleRows_nodes, List.getElem?_map, found, Option.map_some] at same
  cases h : (cyclePhaseIds shape)[i]? with
  | none => simp [h] at same
  | some id => exact ⟨id, rfl, by simpa [h] using same⟩

namespace CycleSource

variable (source : CycleSource host placement)

/-- Every ledger entry of the checked fragment has a unique challenge on the
path at that index. The challenge has the entry's width and its label in the
staged phase map. This includes the joint vector after the terminal check.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem ordered_challenges (dims : CycleDimensions host shape) (path : Path source.checkedSpec)
    {i : ℕ} {row : ℕ × Ledger.Epoch1.Node}
    (found : (cycleRows (checkedCycleEvents shape))[i]? = some row) :
    ∃! c : ChallengeNode oracleRoles source.checkedSpec,
      c ∈ challengeNodesOn oracleRoles source.checkedSpec path ∧
      PhaseMap.localIndex c = i ∧
      BinarySample ((challengeSpec oracleRoles source.checkedSpec).Range c) row.1 ∧
      ∃ id, source.checkedPhases c = some id ∧
        cycleLabel (shape.load.isSome || shape.store.isSome) row.2.id = some id := by
  have draws := source.run_prices dims
  have spells := source.checked_spells dims
  obtain ⟨id, label, site⟩ := label_at found
  obtain ⟨c, ⟨mem, charged, index⟩, unique⟩ :=
    spells.ordered path i (List.getElem?_eq_some_iff.mp label).choose
  obtain ⟨localEq, entry, atIndex, sample⟩ := draws.sample_at c
  rw [index, found] at atIndex
  obtain rfl := Option.some.inj atIndex
  refine ⟨c, ⟨mem, localEq.trans index, sample, id, ?_, site⟩, ?_⟩
  · rw [(spells.lookup c).2 charged, index, label]
  · rintro d ⟨onPath, hd, sampled, _⟩
    exact unique d ⟨onPath, sampled.charged, (draws.sample_at d).1.symm.trans hd⟩

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
