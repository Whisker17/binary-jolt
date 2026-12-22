import BinaryJoltQed.Piop.Composition.Defs.Reduction.Suffix
import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.FrontRows

/-!
# Prices for the checked cycle batch and its crossing weights

The cycle script draws the optional link vector, the joint batching vector and one
field element per round. Only after the terminal check does it draw the crossing
weights. Each vector occupies one challenge node, even with both families present.

* `CycleSource.run_prices` matches those moves to the initial events of the cycle
  ledger. It stops before M coverage and the pointer certificate.
* `BinaryDraws.prefix_error` sums the ledger charges up to any stopping position,
  including a rejection before the first draw or before the crossing weights.
* `CycleSource.staged_prices` composes the result with a continuation for every
  possible output of the checked batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)

/-- A scalar or vector of the specified width for each ledger entry, in order,
on every branch of the protocol tree. A message consumes no entry. -/
inductive BinaryDraws : OracleProtocolSpec → List (ℕ × Ledger.Epoch1.Node) → Prop where
  | done : BinaryDraws OracleProtocolSpec.done []
  | message {X : Type} {rest : X → OracleProtocolSpec} {rows}
      (next : ∀ x, BinaryDraws (rest x) rows) :
      BinaryDraws (OracleProtocolSpec.message X rest) rows
  | scalar {rest : OracleProtocolSpec} {row : Ledger.Epoch1.Node} {rows}
      (next : BinaryDraws rest rows) :
      BinaryDraws (OracleProtocolSpec.challenge F128 rest) ((1, row) :: rows)
  | vector {rest : OracleProtocolSpec} {row : Ledger.Epoch1.Node} {rows} {n : ℕ}
      (positive : 0 < n) (next : BinaryDraws rest rows) :
      BinaryDraws (OracleProtocolSpec.challenge (Fin n → F128) rest) ((n, row) :: rows)

namespace BinaryDraws

variable {s t : OracleProtocolSpec} {xs ys : List (ℕ × Ledger.Epoch1.Node)}

/-- Binding to a fixed schedule concatenates the two lists of draws. -/
theorem append (first : BinaryDraws s xs) (later : BinaryDraws t ys) :
    BinaryDraws (s.append fun _ => t) (xs ++ ys) := by
  induction first with
  | done => exact later
  | message _ ih => exact .message ih
  | scalar _ ih => exact .scalar ih
  | vector pos _ ih => exact .vector pos ih

private def charge (rows : List (ℕ × Ledger.Epoch1.Node)) (k i : ℕ) : ℝ≥0∞ :=
  (((rows.take k)[i]?).map fun row => row.2.price.error).getD 0

/-- The price at a challenge's position, zero if the verifier stopped earlier. -/
def prefixPrice (rows : List (ℕ × Ledger.Epoch1.Node)) (k : ℕ)
    (c : ChallengeNode oracleRoles s) : ℝ≥0∞ :=
  charge rows k (PhaseMap.localIndex c)

/-- On every ArkLib path, the first `k` challenges cost exactly the first `k`
ledger entries. This also covers a full path when `k` exceeds the number of draws. -/
theorem prefix_error (h : BinaryDraws s xs) (path : Path s) (k : ℕ) :
    (∑ c ∈ challengeNodesOn oracleRoles s path, prefixPrice xs k c) =
      ((xs.take k).map fun row => row.2.price.error).sum := by
  induction h generalizing k with
  | done => simp [OracleProtocolSpec.done, challengeNodesOn]
  | @message X rest rows _ ih =>
    obtain ⟨x, path⟩ := path
    rw [sum_challengeNodesOn_sender rfl]
    change (∑ c ∈ challengeNodesOn oracleRoles (rest x) path,
      charge rows k (0 + PhaseMap.localIndex c)) = _
    simp only [Nat.zero_add]
    exact ih x path k
  | @scalar rest row rows _ ih | @vector rest row rows _ _ _ ih =>
    cases k with
    | zero => simp [prefixPrice, charge]
    | succ k =>
      obtain ⟨⟨⟩, path⟩ := path
      rw [sum_challengeNodesOn_receiver rfl, List.take_succ_cons, List.map_cons, List.sum_cons]
      change row.price.error + (∑ c ∈ challengeNodesOn oracleRoles rest path,
        charge ((_, row) :: rows) (k + 1) (1 + PhaseMap.localIndex c)) =
          row.price.error + ((rows.take k).map fun r => r.2.price.error).sum
      simp only [charge, Nat.one_add, List.take_succ_cons, List.getElem?_cons_succ]
      exact congrArg (row.price.error + ·) (ih path k)

private theorem rounds (n : ℕ) (nodes : List Ledger.Epoch1.Node) (size : nodes.length = n) :
    BinaryDraws (quinticCodec.sumcheckProtocolSpec n) (nodes.map fun node => (1, node)) := by
  induction n generalizing nodes with
  | zero =>
    rw [List.length_eq_zero_iff.mp size]
    exact .done
  | succ n ih =>
    cases nodes with
    | nil => simp at size
    | cons node nodes =>
      have step : BinaryDraws quinticCodec.roundProtocolSpec [(1, node)] :=
        .message fun _ => .scalar .done
      exact step.append (ih nodes (Nat.succ.inj size))

end BinaryDraws

/-- In the cycle batch each squeeze has a single priced part. Its whole vector
belongs to that node. Each round contributes one scalar. -/
def cycleRows (events : List Event) : List (ℕ × Ledger.Epoch1.Node) :=
  events.flatMap fun e => e.nodes.map fun node =>
    let width := match e with
      | .squeeze d => d.coordinates
      | _ => 1
    (width, node)

/-- Forgetting widths recovers the ledger entries, with all multiplicities. -/
theorem cycleRows_nodes (events : List Event) :
    (cycleRows events).map Prod.snd = events.flatMap Event.nodes := by
  simp [cycleRows, List.map_flatMap, Function.comp_def]

private theorem cycleRows_append (a b : List Event) :
    cycleRows (a ++ b) = cycleRows a ++ cycleRows b := by
  simp only [cycleRows, List.flatMap_append]

/-- The scheduled events through the terminal check and the absorb of the outputs. -/
def cycleBatchEvents (shape : ReplayShape) : List Event :=
  draw .link (.phase 1) [shape.linkGroups] ++
    (if shape.crossings.isEmpty then [] else [.absorb .cycleInputs]) ++
    plainLinear (.batching .cycles) (5 + shape.cycleMembers.length) ++
    sumcheck ⟨.cycles, .binary, shape.logT, 5, shape.cycleMembers, [], []⟩ ++
    shape.exit .cycles

/-- The cycle batch and the subsequent weights, up to the coverage continuation. -/
def checkedCycleEvents (shape : ReplayShape) : List Event :=
  cycleBatchEvents shape ++ plainLinear .straddleWeights shape.crossings.length

/-- The rest of the cycle schedule starts after these events, including on the M path. -/
theorem checkedCycleEvents_prefix (shape : ReplayShape) :
    ∃ later, shape.cycleEvents = checkedCycleEvents shape ++ later := by
  unfold ReplayShape.cycleEvents
  simp only [checkedCycleEvents, cycleBatchEvents, List.append_assoc]
  exact ⟨_, rfl⟩

private theorem squeeze_rows (site : Site) (guard : Guard) (groups : List ChallengeGroup)
    (priced : guard.priced = true) {n : ℕ} (width : coordinates groups = n) (pos : 0 < n) :
    cycleRows (draw site guard [groups]) =
      [(n, ⟨.draw site 0, .binary (phaseLoss groups)⟩)] := by
  simp [cycleRows, draw, fieldDraw, width, pos.ne', Event.nodes, Squeeze.nodes,
    priced, Squeeze.coordinates, Squeeze.groups, Field.price]

private theorem linear_rows (site : Site) {n : ℕ} (pos : 0 < n) :
    cycleRows (plainLinear site n) =
      [(n, ⟨.draw site 0, .binary (phaseLoss (group (.linear n) 0))⟩)] :=
  squeeze_rows site .plain _ rfl (group_coordinates (.linear n) 0) pos

/-- Zero crossings skip the draw. Two crossings require two coefficients but
only one ledger entry.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem crossing_prices (n : ℕ) :
    BinaryDraws (drawSpec n) (cycleRows (plainLinear .straddleWeights n)) := by
  cases n with
  | zero => exact .done
  | succ n =>
    rw [linear_rows _ (Nat.succ_pos n)]
    exact .vector (Nat.succ_pos n) .done

private def cycleWindow (shape : ReplayShape) : Window :=
  ⟨.cycles, .binary, shape.logT, 5, shape.cycleMembers, [], []⟩

private theorem cycle_window_size (shape : ReplayShape) :
    (hostedDegrees shape.logT 5 shape.cycleMembers).length = shape.logT := by
  have longest (n : ℕ) :
      (List.replicate n (List.replicate shape.logT 2)).foldr
        (fun degrees longest => max degrees.length longest) shape.logT = shape.logT := by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, List.foldr_cons, ih, List.length_replicate, max_self]
  simp only [hostedDegrees, List.length_ofFn, ReplayShape.cycleMembers, longest]

private theorem cycle_rounds (shape : ReplayShape) :
    BinaryDraws (quinticCodec.sumcheckProtocolSpec shape.logT)
      (cycleRows (sumcheck (cycleWindow shape))) := by
  have size := cycle_window_size shape
  have len : (cycleWindow shape).nodes.length = shape.logT := by
    simp only [Window.nodes, List.length_map, List.length_zipIdx, Window.degrees,
      cycleWindow, size]
  unfold sumcheck
  split
  · rename_i empty
    have zero := List.length_eq_zero_iff.mpr (List.isEmpty_iff.mp empty)
    change (hostedDegrees shape.logT 5 shape.cycleMembers).length = 0 at zero
    exact BinaryDraws.rounds _ [] (size.symm.trans zero).symm
  · simp only [cycleRows, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      Event.nodes]
    exact BinaryDraws.rounds _ _ len

private theorem core_prices (shape : ReplayShape) (Opening : Type) :
    BinaryDraws (configuredCoreSpec shape.logT (5 + shape.cycleMembers.length) Opening)
      (cycleRows (plainLinear (.batching .cycles) (5 + shape.cycleMembers.length)) ++
        cycleRows (sumcheck (cycleWindow shape))) := by
  have positive : 0 < 5 + shape.cycleMembers.length := Nat.add_pos_left (by decide) _
  have terminal : BinaryDraws (OracleProtocolSpec.message Opening fun _ =>
      OracleProtocolSpec.done) [] := .message fun _ => .done
  have tail := (cycle_rounds shape).append terminal
  rw [List.append_nil] at tail
  rw [linear_rows _ positive]
  exact .vector positive tail

private def ledgerLinks (shape : ReplayShape) : Join.CrossingLinks :=
  ⟨[], 0, 0, shape.load, shape.store⟩

private theorem link_width (shape : ReplayShape) :
    coordinates shape.linkGroups = (ledgerLinks shape).drawCount := by
  have empty : coordinates [] = 0 := rfl
  cases hl : shape.load <;> cases hs : shape.store <;>
    simp [ReplayShape.linkGroups, ReplayShape.crossings, hl, hs, coords_append,
      group_coordinates, GroupKind.len, ledgerLinks, Join.CrossingLinks.drawCount,
      Join.crossingDraws, empty, Nat.add_assoc]

private theorem link_positive (shape : ReplayShape)
    (present : (ledgerLinks shape).present = true) : 0 < (ledgerLinks shape).drawCount := by
  cases hl : shape.load <;> cases hs : shape.store <;>
    simp [ledgerLinks, Join.CrossingLinks.present, Join.CrossingLinks.drawCount,
      Join.crossingDraws, hl, hs] at present ⊢

private theorem no_link_rows (shape : ReplayShape)
    (absent : ¬ (ledgerLinks shape).present = true) :
    cycleRows (draw .link (.phase 1) [shape.linkGroups]) = [] := by
  have empty : shape.linkGroups = [] := by
    cases hl : shape.load <;> cases hs : shape.store <;>
      simp [ledgerLinks, Join.CrossingLinks.present, hl, hs,
        ReplayShape.linkGroups, ReplayShape.crossings] at absent ⊢
  rw [empty]
  rfl

private theorem configured_prices (shape : ReplayShape) (Opening : Type) :
    BinaryDraws (configuredProtocolSpec shape.logT (ledgerLinks shape).phase
      (5 + shape.cycleMembers.length) Opening) (cycleRows (cycleBatchEvents shape)) := by
  have inputs : cycleRows (if shape.crossings.isEmpty then [] else [.absorb .cycleInputs]) =
      [] := by
    split <;> rfl
  have terminal : cycleRows (shape.exit .cycles) = [] := rfl
  simp only [cycleBatchEvents, cycleRows_append, inputs, terminal, List.append_nil,
    List.append_assoc]
  unfold Join.CrossingLinks.phase
  split
  · rename_i present
    have pos := link_positive shape present
    let phase : LinkPhase :=
      ⟨(ledgerLinks shape).drawCount, false, false, 0, 0, shape.load.isSome, shape.store.isSome⟩
    have link : BinaryDraws (linkPhaseSpec phase)
        (cycleRows (draw .link (.phase 1) [shape.linkGroups])) := by
      rw [squeeze_rows .link (.phase 1) shape.linkGroups rfl (link_width shape) pos]
      exact .vector pos (.message fun _ => .done)
    exact link.append (core_prices shape Opening)
  · rename_i absent
    rw [no_link_rows shape absent, List.nil_append, configuredProtocolSpec]
    exact core_prices shape Opening

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} {shape : ReplayShape}

/-- The public dimensions needed from the epoch-1 instance. A generic native batch
can contain extra members. Here the five routers are the entire native batch.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
structure CycleDimensions (host : JoinHost admitted oracles) (shape : ReplayShape) : Prop where
  /-- Key and gather members enter separately from the native routers. -/
  native : host.native.batch.count = 5
  /-- The trace fixes the number of rounds. -/
  cycles : admitted.logT = shape.logT
  /-- The load reservation fixes its presence and record dimension. -/
  load : host.families.load = shape.load
  /-- The store reservation is independent of the load reservation. -/
  store : host.families.store = shape.store
  /-- Only reserved M records supply a gather. -/
  integer : host.families.integer = shape.reserved.isSome
  /-- Masks 0–3 omit field multiplication. -/
  gf : shape.gf = none
  /-- Masks 0–3 omit carryless multiplication. -/
  cl : shape.cl = none

namespace CycleSource

variable (source : CycleSource host placement) (dims : CycleDimensions host shape)

include dims in
private theorem crossing_count :
    host.families.crossingCount = shape.crossings.length := by
  rw [Join.Families.crossingCount, dims.load, dims.store, ReplayShape.crossings]
  cases shape.load <;> cases shape.store <;> rfl

include source dims in
private theorem links_eq : host.families.links = ledgerLinks shape := by
  have flags : host.families.flags = [] := congrArg Join.Families.flags source.families
  have classes : host.families.classes = [] := congrArg Join.Families.classes source.families
  simp [Join.Families.links, Join.Families.portGroups, ledgerLinks, dims.load, dims.store,
    flags, classes]

include source dims in
private theorem port_count_zero : host.ports.count = 0 := by
  rw [host.ports.count_eq, portFlagsOf, portClassesOf, Join.Families.phase,
    source.links_eq dims, Join.CrossingLinks.phase]
  split <;> rfl

include source dims in
private theorem joins_pending : host.registered.joins = shape.pending := by
  have products : host.registered.products = [] :=
    List.map_eq_nil_iff.mp (show host.registered.products.map Join.Provider.kind = [] from
      host.registered.products_kind.trans (congrArg Join.Families.binaryKinds source.families))
  have big : host.registered.bigint.map Join.Provider.kind = none :=
    host.registered.bigint_kind.trans (congrArg Join.Families.bigintKind source.families)
  have bigint : host.registered.bigint = none := by simpa using big
  have load := host.registered.load_records.trans dims.load
  have store := host.registered.store_records.trans dims.store
  rw [Join.Registered.joins, Join.Registered.joinProviders, products, bigint,
    ReplayShape.pending, ReplayShape.gathered, ReplayShape.products, dims.gf, dims.cl,
    ReplayShape.crossings, ← load, ← store, ← dims.integer, ← host.registered.integer_present,
    Join.Registered.scalar]
  cases host.registered.integer <;> cases host.registered.load <;>
    cases host.registered.store <;> rfl

/-- The joint coefficient count includes at most one pending claim, followed
by exactly one key member for each occupied family.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem key_count (dims : CycleDimensions host shape) :
    (keyBatch host source.links).batch.count = 5 + shape.cycleMembers.length := by
  have families : (straddleFamilies host.load host.store).length = shape.crossings.length := by
    rw [← crossing_count dims, Join.Families.crossingCount]
    unfold JoinHost.load JoinHost.store
    cases host.families.load <;> cases host.families.store <;> rfl
  rw [ReplayShape.cycleMembers, List.length_replicate, ← source.joins_pending dims]
  unfold keyBatch
  split
  · rename_i joins
    change host.native.batch.count + (host.ports.count + 1) +
      (straddleFamilies host.load host.store).length = _
    simp [dims.native, source.port_count_zero dims, families, joins]
    omega
  · rename_i joins
    change host.native.batch.count + host.ports.count +
      (straddleFamilies host.load host.store).length = _
    simp [dims.native, source.port_count_zero dims, families, Bool.eq_false_iff.mpr joins]

/-- The last possible challenge before checking the cycle outputs is the final
round challenge. This part excludes the subsequent crossing weights. -/
theorem batch_prices (dims : CycleDimensions host shape) :
    BinaryDraws (host.runSpec (keyBatch host source.links).toBatch)
      (cycleRows (cycleBatchEvents shape)) := by
  let batch := (keyBatch host source.links).batch
  have core : BinaryDraws (configuredProtocolSpec admitted.logT host.phase batch.count
      batch.Opening) (cycleRows (cycleBatchEvents shape)) := by
    have count : batch.count = 5 + shape.cycleMembers.length := source.key_count dims
    have phase : host.phase = (ledgerLinks shape).phase :=
      congrArg Join.CrossingLinks.phase (source.links_eq dims)
    have h := configured_prices shape batch.Opening
    rw [← count, ← dims.cycles, ← phase] at h
    exact h
  have h := core.append BinaryDraws.done
  rw [List.append_nil] at h
  exact h

include source dims in
/-- Crossing coefficients precede the coverage check. There is no product or
Xbigint draw between them and coverage for masks 0–3. -/
theorem post_prices :
    BinaryDraws host.afterBatchSpec
      (cycleRows (plainLinear .straddleWeights shape.crossings.length)) := by
  rw [JoinHost.afterBatchSpec, source.afterBatch_shape.1, source.afterBatch_shape.2,
    crossing_count dims]
  have h := (crossing_prices shape.crossings.length).append BinaryDraws.done
  rw [List.append_nil] at h
  exact h

/-- The schedule in the type of `source.run`, including the check between its
two scripts. The check itself adds no move. -/
abbrev checkedSpec : OracleProtocolSpec :=
  FreeM.append (host.runSpec (keyBatch host source.links).toBatch) fun _ =>
    FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done

/-- The cycle fragment draws the scheduled number of field elements at each
ledger position, regardless of the prover's messages. -/
theorem run_prices (dims : CycleDimensions host shape) :
    BinaryDraws source.checkedSpec (cycleRows (checkedCycleEvents shape)) := by
  rw [checkedCycleEvents, cycleRows_append]
  have post := (source.post_prices dims).append BinaryDraws.done
  rw [List.append_nil] at post
  exact (source.batch_prices dims).append post

/-- Summing the charges on the checked script up to any rejection gives the
corresponding prefix of the epoch-1 ledger. No accepting transcript is required. -/
theorem run_prefix_error (dims : CycleDimensions host shape) (path : Path source.checkedSpec)
    (k : ℕ) :
    (∑ c ∈ challengeNodesOn oracleRoles source.checkedSpec path,
      BinaryDraws.prefixPrice (cycleRows (checkedCycleEvents shape)) k c) =
      ((((checkedCycleEvents shape).flatMap Event.nodes).take k).map
        fun node => node.price.error).sum := by
  rw [(source.run_prices dims).prefix_error path k, ← cycleRows_nodes, ← List.map_take]
  simp only [List.map_map, Function.comp_def]

/-- Compose the actual staged script with any continuation of fixed schedule.
The continuation must work for every result, including the opening and the
crossing coefficients from this run. -/
theorem staged_prices (dims : CycleDimensions host shape) (statement : host.Statement)
    (rest : CycleResult host source.links placement → Batches oracles.bundle)
    {tail : OracleProtocolSpec} {rows : List (ℕ × Ledger.Epoch1.Node)}
    (follows : ∀ output, (rest output).Follows tail) (prices : BinaryDraws tail rows) :
    (source.staged statement rest).Follows (source.checkedSpec.append fun _ => tail) ∧
      BinaryDraws (source.checkedSpec.append fun _ => tail)
        (cycleRows (checkedCycleEvents shape) ++ rows) :=
  ⟨⟨tail, rfl, follows⟩, (source.run_prices dims).append prices⟩

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
