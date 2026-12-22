import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Price
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PricesPhases
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition

/-!
# Pointwise prices for the checked cycle script

A bind starts the continuation at the first unused row. The proof follows the
challenge node itself, so it needs neither an inhabited path nor a phase label.
The batch uses the link groups of the replay shape, one batching vector and the
actual degrees of its hosted window. The crossing weights have their own row
only when a registration is present.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Ledger Ledger.Epoch1
open Memory.Bytecode.HostComposition (errors)
open Reduce.Cycles (TableView)

namespace BinaryDraws

open private charge from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

variable {s t : OracleProtocolSpec} {xs : List (ℕ × Ledger.Epoch1.Node)}

/-- Read a table by local challenge index. This counts even singleton challenges. -/
def indexed (s : OracleProtocolSpec) {A : Type} (f : ℕ → A)
    (c : ChallengeNode oracleRoles s) : A :=
  f (PhaseMap.localIndex c)

/-- A message keeps the index on every branch. A scalar or a whole vector advances
it once. The continuation is arbitrary, including any deterministic challenges. -/
theorem indexed_append (first : BinaryDraws s xs) (t : OracleProtocolSpec)
    {A : Type} (f : ℕ → A) :
    indexed (s.append fun _ => t) f =
      combineDraw (m := fun _ => A) oracleRoles s (fun _ => t)
        (indexed s f) (fun _ => indexed t (fun i => f (xs.length + i))) := by
  induction first generalizing f with
  | done =>
    exact congrArg (indexed t (A := A)) (funext fun i => congrArg f (Nat.zero_add i).symm)
  | @message X rest rows _ ih =>
    funext c
    rcases c with ⟨_ | ⟨x, child⟩, h⟩
    · exact nomatch h
    · have step := congrFun (ih x (fun i => f (0 + i))) ⟨child, h⟩
      have shift : (fun i => f (0 + (rows.length + i))) = (fun i => f (rows.length + i)) :=
        funext fun i => congrArg f (Nat.zero_add _)
      exact step.trans (congrArg (fun g => combineDraw (m := fun _ => A) oracleRoles
        (rest x) (fun _ => t) (indexed (rest x) (fun i => f (0 + i)))
        (fun _ => indexed t g) ⟨child, h⟩) shift)
  | @scalar rest row rows _ ih | @vector rest row rows _ _ _ ih =>
    funext c
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, h⟩
    · rfl
    · have step := congrFun (ih (fun i => f (1 + i))) ⟨child, h⟩
      have shift : (fun i => f (1 + (rows.length + i))) =
          (fun i => f (rows.length + 1 + i)) := by
        funext i
        rw [← Nat.add_assoc, Nat.add_comm 1]
      exact step.trans (congrArg (fun g => combineDraw (m := fun _ => A) oracleRoles
        rest (fun _ => t) (indexed rest (fun i => f (1 + i)))
        (fun _ => indexed t g) ⟨child, h⟩) shift)

/-- At a cut of any size the first script gets its original prefix prices.
Only the unused part of the cut can reach the second script. -/
theorem prefixPrice_append (first : BinaryDraws s xs) (t : OracleProtocolSpec)
    (ys : List (ℕ × Ledger.Epoch1.Node)) (k : ℕ) :
    prefixPrice (s := s.append fun _ => t) (xs ++ ys) k =
      errors (prefixPrice (s := s) xs k) (prefixPrice (s := t) ys (k - xs.length)) := by
  have left : indexed s (charge (xs ++ ys) k) = prefixPrice xs k := by
    funext c
    obtain ⟨pos, row, found, _⟩ := first.sample_at c
    have bound : PhaseMap.localIndex c < xs.length := by
      rw [pos]
      exact (List.getElem?_eq_some_iff.mp found).choose
    simp only [indexed, prefixPrice, charge, List.getElem?_take, List.getElem?_append_left bound]
  have right : indexed t (fun i => charge (xs ++ ys) k (xs.length + i)) =
      prefixPrice ys (k - xs.length) := by
    funext c
    have cut : xs.length + PhaseMap.localIndex c < k ↔
        PhaseMap.localIndex c < k - xs.length := by omega
    simp only [indexed, prefixPrice, charge, List.getElem?_take, cut,
      List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]
  exact (first.indexed_append t (charge (xs ++ ys) k)).trans
    (congrArg₂ (errors (p := s) (q := t)) left right)

/-- Full price at the node, using all rows. -/
def price (rows : List (ℕ × Ledger.Epoch1.Node)) (c : ChallengeNode oracleRoles s) : ℝ≥0∞ :=
  prefixPrice rows rows.length c

/-- The two component assignments agree at every node of the append, even when
one schedule is empty. There is no requirement on prices in the continuation. -/
theorem price_append (first : BinaryDraws s xs) (t : OracleProtocolSpec)
    (ys : List (ℕ × Ledger.Epoch1.Node)) :
    price (s := s.append fun _ => t) (xs ++ ys) =
      errors (price (s := s) xs) (price (s := t) ys) := by
  have eq := first.prefixPrice_append t ys (xs ++ ys).length
  rw [List.length_append, Nat.add_sub_cancel_left] at eq
  have full : prefixPrice (s := s) xs (xs.length + ys.length) = price xs := by
    funext c
    simp only [price, prefixPrice, charge, List.take_of_length_le (Nat.le_add_right _ _),
      List.take_length]
  rw [full, ← List.length_append] at eq
  exact eq

/-- The final return after a checked script introduces no challenge. -/
theorem price_done (first : BinaryDraws s xs) :
    price (s := s.append fun _ => OracleProtocolSpec.done) xs =
      errors (q := OracleProtocolSpec.done) (price (s := s) xs) (fun _ => 0) := by
  have empty : price (s := OracleProtocolSpec.done) [] = (fun _ => 0) :=
    funext fun c => c.val.elim
  have eq := first.price_append OracleProtocolSpec.done []
  rw [List.append_nil, empty] at eq
  exact eq

/-- Transport the same table across an equality of scripts. -/
theorem price_cast (e : s = t) (rows : List (ℕ × Ledger.Epoch1.Node)) :
    (e ▸ price (s := s) rows : ChallengeNode oracleRoles t → ℝ≥0∞) = price rows := by
  cases e
  rfl

/-- The exact indexed row determines both the sample type and the error. -/
theorem price_at (draws : BinaryDraws s xs) (c : ChallengeNode oracleRoles s) :
    ∃ row, xs[PhaseMap.localIndex c]? = some row ∧
      BinarySample ((challengeSpec oracleRoles s).Range c) row.1 ∧
      price xs c = row.2.price.error := by
  obtain ⟨pos, row, found, sample⟩ := draws.sample_at c
  refine ⟨row, pos.symm ▸ found, sample, ?_⟩
  simp only [price, prefixPrice, charge, List.take_length, pos, found, Option.map_some,
    Option.getD_some]

/-- A one-row schedule charges the row once at the vector, regardless of width. -/
theorem price_singleton {row : ℕ × Ledger.Epoch1.Node} (draws : BinaryDraws s [row]) :
    price (s := s) [row] = fun _ => row.2.price.error := by
  funext c
  obtain ⟨r, found, _, cost⟩ := draws.price_at c
  have same : r = row := List.mem_singleton.mp (List.mem_of_getElem? found)
  exact cost.trans (congrArg (fun entry : ℕ × Ledger.Epoch1.Node => entry.2.price.error) same)

end BinaryDraws

open BinaryDraws (price)
open private Configured.LinkProof.degrees from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Price
open private linear_loss nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private cycleRows_append cycleWindow cycle_window_size ledgerLinks link_positive
  no_link_rows link_width squeeze_rows linear_rows configured_prices cycle_rounds from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-- The hosted degree at each cycle index is five. Each added quadratic
member has the same window and there are no prefix overrides. -/
private theorem cycle_round_entry (shape : ReplayShape) (i : ℕ) (hi : i < shape.logT) :
    (cycleRows (sumcheck (cycleWindow shape)))[i]? =
      some (1, ⟨.round .cycles i, .binary 5⟩) := by
  have degrees : hostedDegrees shape.logT 5 shape.cycleMembers =
      List.replicate shape.logT 5 :=
    Configured.LinkProof.degrees shape.logT (shape.pending.toNat + shape.crossings.length)
  have inside : i < (List.replicate shape.logT 5).length := by
    rw [List.length_replicate]
    exact hi
  have degree : (cycleWindow shape).degrees[i]? = some 5 := by
    simp only [Window.degrees, cycleWindow, List.getD_nil, Nat.max_zero]
    rw [List.zipIdx_map_fst, degrees, List.getElem?_eq_getElem inside, List.getElem_replicate]
  unfold sumcheck
  split
  · rename_i empty
    have zero := List.length_eq_zero_iff.mpr (List.isEmpty_iff.mp empty)
    change (hostedDegrees shape.logT 5 shape.cycleMembers).length = 0 at zero
    rw [cycle_window_size] at zero
    omega
  · simp only [cycleRows, List.flatMap_cons, List.flatMap_nil, List.append_nil, Event.nodes,
      Window.nodes, List.getElem?_map, List.getElem?_zipIdx, degree, Option.map_some,
      Nat.zero_add]
    rfl

private theorem rounds_price (shape : ReplayShape) (Opening : Type) :
    errors (q := OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
      (quinticCodec.sumcheckRbrError shape.logT) (fun _ => 0) =
        price (cycleRows (sumcheck (cycleWindow shape))) := by
  funext c
  obtain ⟨hi, cost⟩ := Configured.LinkProof.codec_cost quinticCodec shape.logT Opening c
  have terminal : BinaryDraws (OracleProtocolSpec.message Opening fun _ =>
      OracleProtocolSpec.done) [] := .message fun _ => .done
  have draws := (cycle_rounds shape).append terminal
  rw [List.append_nil] at draws
  obtain ⟨row, found, _, paid⟩ := draws.price_at c
  rw [cycle_round_entry shape _ hi] at found
  cases Option.some.inj found
  exact cost.trans paid.symm

open Sumcheck in
private theorem core_price (shape : ReplayShape) (Opening : Type) :
    configuredCoreRoundError shape.logT (5 + shape.cycleMembers.length) Opening =
      price (cycleRows (plainLinear (.batching .cycles) (5 + shape.cycleMembers.length)) ++
        cycleRows (sumcheck (cycleWindow shape))) := by
  let n := 5 + shape.cycleMembers.length
  have pos : 0 < n := Nat.add_pos_left (by decide : 0 < 5) _
  let coeff := Batching.combineClaimsProtocolSpec (Fin n → F128)
  let tail := FreeM.append (quinticCodec.sumcheckProtocolSpec shape.logT) fun _ =>
    OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done
  let rows := cycleRows (plainLinear (.batching .cycles) n)
  have first : BinaryDraws coeff rows := by
    unfold rows
    rw [linear_rows _ pos]
    exact .vector pos .done
  have coeffPrice : price (s := coeff) rows = (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
    unfold rows at first ⊢
    rw [linear_rows _ pos, linear_loss pos.ne'] at first ⊢
    exact first.price_singleton.trans (funext fun _ => nodeError_one)
  have joined := first.price_append tail (cycleRows (sumcheck (cycleWindow shape)))
  rw [coeffPrice, ← rounds_price shape Opening] at joined
  exact joined.symm

private theorem configured_price (shape : ReplayShape) (Opening : Type) :
    configuredRoundError shape.logT (nodeError (phaseLoss shape.linkGroups))
      (ledgerLinks shape).phase (5 + shape.cycleMembers.length) Opening =
        price (cycleRows (cycleBatchEvents shape)) := by
  have inputs : cycleRows (if shape.crossings.isEmpty then [] else [.absorb .cycleInputs]) =
      [] := by
    split <;> rfl
  have terminal : cycleRows (shape.exit .cycles) = [] := rfl
  simp only [cycleBatchEvents, cycleRows_append, inputs, terminal, List.append_nil,
    List.append_assoc]
  unfold Join.CrossingLinks.phase
  by_cases present : (ledgerLinks shape).present = true
  · rw [ite_eq_left present]
    have pos := link_positive shape present
    let phase : LinkPhase :=
      ⟨(ledgerLinks shape).drawCount, false, false, 0, 0, shape.load.isSome, shape.store.isSome⟩
    let linkRows := cycleRows (draw .link (.phase 1) [shape.linkGroups])
    have link : BinaryDraws (linkPhaseSpec phase) linkRows := by
      unfold linkRows
      rw [squeeze_rows .link (.phase 1) shape.linkGroups rfl (link_width shape) pos]
      exact .vector pos (.message fun _ => .done)
    have linkPrice : price (s := linkPhaseSpec phase) linkRows =
        (fun _ => nodeError (phaseLoss shape.linkGroups)) := by
      unfold linkRows at link ⊢
      rw [squeeze_rows .link (.phase 1) shape.linkGroups rfl (link_width shape) pos] at link ⊢
      exact link.price_singleton
    have joined := link.price_append
      (configuredCoreSpec shape.logT (5 + shape.cycleMembers.length) Opening)
      (cycleRows (plainLinear (.batching .cycles) (5 + shape.cycleMembers.length)) ++
        cycleRows (sumcheck (cycleWindow shape)))
    rw [linkPrice, ← core_price shape Opening] at joined
    exact joined.symm
  · rw [ite_eq_right present, no_link_rows shape present, List.nil_append]
    exact core_price shape Opening

namespace CycleSource

open private links_eq crossing_count from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view} {shape : ReplayShape}
    (source : CycleSource host placement)

/-- Pointwise price of the checked batch, through the opening and the return.
The link error is the loss of the replay shape's actual groups.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
theorem batch_price (dims : CycleDimensions host shape) :
    host.runRoundError (nodeError (phaseLoss shape.linkGroups)) source.checkedBatch =
      price (cycleRows (cycleBatchEvents shape)) := by
  let batch := (keyBatch host source.links).batch
  have count : batch.count = 5 + shape.cycleMembers.length := source.key_count dims
  have phase : host.phase = (ledgerLinks shape).phase :=
    congrArg Join.CrossingLinks.phase (links_eq source dims)
  have draws := configured_prices shape batch.Opening
  have cost := configured_price shape batch.Opening
  rw [← count, ← dims.cycles, ← phase] at draws cost
  have joined := draws.price_done
  rw [← cost] at joined
  exact joined.symm

include source in
/-- There is no intervening Xbigint or product move. The zero case reduces
to `done` and every successor case to a single vector followed by `done`. -/
theorem post_spec (dims : CycleDimensions host shape) :
    host.afterBatchSpec = drawSpec shape.crossings.length := by
  rw [JoinHost.afterBatchSpec, source.afterBatch_shape.1, source.afterBatch_shape.2,
    crossing_count dims]
  cases shape.crossings.length <;> rfl

include source in
/-- A post-batch node forces a positive registration count. It occupies index zero
and owns the whole vector. In particular, the zero case has no such node.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem post_node (dims : CycleDimensions host shape)
    (c : ChallengeNode oracleRoles host.afterBatchSpec) :
    0 < host.families.crossingCount ∧ PhaseMap.localIndex c = 0 ∧
      cycleRows (plainLinear .straddleWeights shape.crossings.length) =
        [(host.families.crossingCount, ⟨.draw .straddleWeights 0, .binary 1⟩)] ∧
      price (cycleRows (plainLinear .straddleWeights shape.crossings.length)) c = nodeError 1 := by
  have draws := source.post_prices dims
  obtain ⟨row, found, _, _⟩ := draws.price_at c
  have bound := (List.getElem?_eq_some_iff.mp found).choose
  have pos : 0 < shape.crossings.length := by
    by_contra bad
    rw [Nat.eq_zero_of_not_pos bad] at bound
    exact Nat.not_lt_zero _ bound
  have rows := linear_rows .straddleWeights pos
  rw [linear_loss pos.ne'] at rows
  rw [rows] at draws bound
  rw [crossing_count dims, rows]
  exact ⟨pos, Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ bound), rfl,
    congrFun draws.price_singleton c⟩

include source in
/-- This gives the pointwise target for the crossing proof. A live-row count
is irrelevant once a family has a registration. -/
theorem post_price (dims : CycleDimensions host shape) :
    price (s := host.afterBatchSpec)
        (cycleRows (plainLinear .straddleWeights shape.crossings.length)) =
      fun _ => if host.families.crossingCount = 0 then 0 else nodeError 1 := by
  funext c
  obtain ⟨pos, _, _, cost⟩ := source.post_node dims c
  rw [ite_eq_right pos.ne']
  exact cost

/-- The checked script's ledger assignment, decomposed at both actual binds.
This identifies the required cost of the crossing step independently of its
soundness proof. The last return has an empty schedule. -/
theorem checked_price (dims : CycleDimensions host shape) :
    errors (host.runRoundError (nodeError (phaseLoss shape.linkGroups)) source.checkedBatch)
      (errors (p := host.afterBatchSpec) (q := OracleProtocolSpec.done)
        (fun _ => if host.families.crossingCount = 0 then 0 else nodeError 1) (fun _ => 0)) =
      price (s := source.checkedSpec) (cycleRows (checkedCycleEvents shape)) := by
  have joined := (source.batch_prices dims).price_append
    (FreeM.append host.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cycleRows (plainLinear .straddleWeights shape.crossings.length))
  rw [(source.post_prices dims).price_done, source.post_price dims] at joined
  rw [source.batch_price dims, checkedCycleEvents, cycleRows_append]
  exact joined.symm

/-- Each row on a path owns exactly one labelled challenge with the given width
and the computed error. The error follows from the indexed lookup alone. -/
theorem priced_challenges (dims : CycleDimensions host shape) (path : Path source.checkedSpec)
    {i : ℕ} {row : ℕ × Ledger.Epoch1.Node}
    (found : (cycleRows (checkedCycleEvents shape))[i]? = some row) :
    ∃! c : ChallengeNode oracleRoles source.checkedSpec,
      c ∈ challengeNodesOn oracleRoles source.checkedSpec path ∧
      PhaseMap.localIndex c = i ∧
      BinarySample ((challengeSpec oracleRoles source.checkedSpec).Range c) row.1 ∧
      (∃ id, source.checkedPhases c = some id ∧
        cycleLabel (shape.load.isSome || shape.store.isSome) row.2.id = some id) ∧
      errors (host.runRoundError (nodeError (phaseLoss shape.linkGroups)) source.checkedBatch)
        (errors (p := host.afterBatchSpec) (q := OracleProtocolSpec.done)
          (fun _ => if host.families.crossingCount = 0 then 0 else nodeError 1) (fun _ => 0)) c =
        row.2.price.error := by
  obtain ⟨c, ⟨mem, index, sample, label⟩, unique⟩ := source.ordered_challenges dims path found
  refine ⟨c, ⟨mem, index, sample, label, ?_⟩, ?_⟩
  · obtain ⟨entry, lookup, _, cost⟩ := (source.run_prices dims).price_at c
    rw [index, found] at lookup
    obtain rfl := Option.some.inj lookup
    rw [source.checked_price dims]
    exact cost
  · rintro d ⟨onPath, pos, width, named, _⟩
    exact unique d ⟨onPath, pos, width, named⟩

/-- Transport the concatenated table to any equal script and split it before
the suffix. The suffix uses its own local indices starting at zero. -/
theorem checked_price_append (dims : CycleDimensions host shape)
    {tail q : OracleProtocolSpec} (later : List (ℕ × Ledger.Epoch1.Node))
    (e : tail = FreeM.append source.checkedSpec fun _ => q) :
    (e ▸ price (s := tail) (cycleRows (checkedCycleEvents shape) ++ later) :
      ChallengeNode oracleRoles (FreeM.append source.checkedSpec fun _ => q) → ℝ≥0∞) =
      errors
        (errors (host.runRoundError (nodeError (phaseLoss shape.linkGroups)) source.checkedBatch)
          (errors (p := host.afterBatchSpec) (q := OracleProtocolSpec.done)
            (fun _ => if host.families.crossingCount = 0 then 0 else nodeError 1) (fun _ => 0)))
        (price (s := q) later) := by
  rw [BinaryDraws.price_cast, source.checked_price dims]
  exact (source.run_prices dims).price_append q later

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
