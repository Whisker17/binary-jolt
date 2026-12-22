import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailShape
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostInput

/-!
# Replay rows and the joint receiver of the no-M cycle reduction

Replay retains separate native and straddle sites. The verifier samples one
product before hosted batching. Its width equals the sum of the replay widths.
Both schedules use the load reservation for the increment and share one address
across occupied crossings. They agree at the batch and each cycle round.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReductionRows

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1 Hosted Reduce.Cycles
open Reduce.Ports.Epoch1 (Geometry fieldPlan crossingClaims crossingClaimCount CrossingClaim)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary dimension)
open Commitment (reader)
open PublicRows (Row rows_append rows_nodes roundNodes roundRows)
open BinaryDraws (price prefixPrice)
open Memory.Bytecode.HostComposition (errors)
open private CrossingRegistration.columnCount from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private PublicLedger.crossing_present from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicLedger
open private PublicRows.linear PublicRows.round_count from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
open private cycle_host_rounds cycle_degree_schedule from
  BinaryJoltQed.Piop.Reduce.Cycles.Proofs.PathError
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private BinaryDraws.charge from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private BadCycle.split_price from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
open private CrossingRegistration.scheduled_draws from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.LedgerPrefix

local notation "replay" => AdmittedShape.replay
local notation "rows" => PublicRows.rows

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (u : Auxiliary)

def load : Bool := (portGeometry i.frame).occupied .load
def store : Bool := (portGeometry i.frame).occupied .store
def active : Bool := load i || store i
def tensors : ℕ := crossingClaimCount (.ofPlaced i.frame)

abbrev view := Original.table i.frame (reader i).admitted

/-- The shape used at the last bind, after the packet lengths are transported. -/
def batch := reductionShape (reader i).admitted (CrossingRegistration.columnCount i.frame)
  (tensors i)

def moves := (TailShape.windows i).reduction (CrossingRegistration.columnCount i.frame)
  (tensors i)

theorem reduction_spec : (moves i).spec = reduceCyclesProtocolSpec (view i) (batch i) := rfl

/-- Store delta precedes the fields, ordered by family and then by the
deduplicated field plan. Capacity one still includes cycle padding.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
theorem ordered_claims (g : Geometry) :
    crossingClaims g =
      (if g.ports.occupied .store then [CrossingClaim.delta] else []) ++
      (if g.ports.occupied .load then List.ofFn (CrossingClaim.field (geometry := g) .load) else []) ++
      (if g.ports.occupied .store then List.ofFn (CrossingClaim.field (geometry := g) .store) else []) := by
  cases hl : g.ports.occupied .load <;> cases hs : g.ports.occupied .store <;>
    simp [crossingClaims, Reduce.Ports.occupiedFamilies, hl, hs]

/-- The four masks have widths zero, load fields, one plus store fields,
and one plus both field counts. Live counts do not select the mask. -/
theorem tensor_width :
    let g := Geometry.ofPlaced i.frame
    tensors i = (store i).toNat +
      (if load i then (fieldPlan g .load).length else 0) +
      (if store i then (fieldPlan g .store).length else 0) := by
  intro g
  change crossingClaimCount g = (g.ports.occupied .store).toNat +
    (if g.ports.occupied .load then (fieldPlan g .load).length else 0) +
    (if g.ports.occupied .store then (fieldPlan g .store).length else 0)
  rw [crossingClaimCount, ordered_claims]
  cases g.ports.occupied .load <;> cases g.ports.occupied .store <;> simp <;> omega

theorem active_eq : active i = decide (tensors i ≠ 0) :=
  PublicLedger.crossing_present (.ofPlaced i.frame)

/-- A positive reservation suffices, including an idle table. -/
theorem reserved (f : Straddle.Family) (pos : 0 < i.frame.ranks f) :
    active i = true ∧ tensors i ≠ 0 ∧ s.configuration.zicclsm = true := by
  have onFlag : (portGeometry i.frame).occupied f = true := by
    simp [portGeometry, pos.ne']
  have any : active i = true := by
    cases f <;> simp [active, load, store, onFlag]
  have present := any
  rw [active_eq] at present
  refine ⟨any, of_decide_eq_true present, ?_⟩
  cases h : s.configuration.zicclsm with
  | true => rfl
  | false =>
    obtain ⟨ranks, _, _, _, disabled, _⟩ := AdmittedShape.crossing_capacity i f
    exact False.elim (pos.ne' (ranks.trans (disabled h)))

theorem crossings_eq : (!(replay i u).crossings.isEmpty) = active i := by
  change (!(((dimension i.frame .load).map (Spec.StraddleFamily.load, ·)).toList ++
    ((dimension i.frame .store).map (Spec.StraddleFamily.store, ·)).toList).isEmpty) =
    ((portGeometry i.frame).occupied .load || (portGeometry i.frame).occupied .store)
  unfold dimension
  cases (portGeometry i.frame).occupied .load <;>
    cases (portGeometry i.frame).occupied .store <;> rfl

theorem noM (off : s.placement.integer = none) :
    (replay i u).reserved = none ∧ (replay i u).bridged = false ∧
    (replay i u).familyReduction = active i := by
  obtain ⟨_, _, _, _, absent, _, zero⟩ := AdmittedShape.unreserved i u
    (i.placed.integer_none_iff.mp off)
  have products : (replay i u).products = [] := rfl
  refine ⟨absent, ?_, ?_⟩
  · simp [ReplayShape.bridged, absent, products]
  · rw [PublicLedger.family_present, zero, Nat.zero_add]
    exact (active_eq i).symm

private theorem count_indices (xs : List (ℕ × ℕ)) :
    (Finset.univ.filter fun j : Fin xs.length => (xs.get j).2 ≠ 1).card =
      xs.countP (fun c => c.2 ≠ 1) := by
  let weight : ℕ × ℕ → ℕ := fun c => if c.2 ≠ 1 then 1 else 0
  have count : (xs.map weight).sum = xs.countP (fun c => c.2 ≠ 1) := by
    rw [List.countP_eq_length_filter]
    induction xs with
    | nil => rfl
    | cons c cs ih =>
      rw [List.map_cons, List.sum_cons, ih]
      by_cases h : c.2 = 1 <;> simp [weight, h, Nat.add_comm]
  rw [← count]
  conv_rhs => rw [← List.ofFn_get xs, List.map_ofFn, List.sum_ofFn]
  change _ = ∑ j : Fin xs.length, if (xs.get j).2 ≠ 1 then (1 : ℕ) else 0
  rw [Finset.sum_boole, Nat.cast_id]

/-- The filtered Fin indices count positions even if two chunk widths agree. -/
theorem mirrors (r : ReplayShape) :
    (certifiedMirrorSet r.widths).chunks.card = r.certifiedChunks :=
  count_indices (Protocol.Layout.constraintChunks r.widths)

theorem added :
    (batch i).addedCount = (load i).toNat + (active i).toNat := by
  change (if load i then 1 else 0) + (if active i then 1 else 0) = _
  cases load i <;> cases active i <;> rfl

theorem family_size : familySize (batch i) = tensors i := by
  change (if tensors i = 0 then none else some (tensors i)).getD 0 = tensors i
  cases tensors i <;> rfl

theorem mirror_width : (batch i).mirror.chunks.card = (replay i u).certifiedChunks := by
  change (certifiedMirrorSet (reader i).admitted.widths).chunks.card = _
  rw [(TailShape.readerDimensions i).2.2.1]
  exact mirrors (replay i u)

variable {a : Admitted}

/-- Width before the final family vector in the product receiver. -/
def nativeWidth (sh : BatchShape a) : ℕ :=
  5 + sh.addedCount + 2 + sh.mirror.chunks.card

theorem native_width :
    nativeWidth (batch i) = 7 + (replay i u).certifiedChunks +
      (load i).toNat + (active i).toNat := by
  rw [nativeWidth, added, mirror_width i u]
  omega

/-- The replay and the placed bits reduction both include the increment
exactly when the load has reserved ranks, even with no live records.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::of_families`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
theorem replay_native_width (off : s.placement.integer = none) :
    (replay i u).reduceChallenges = nativeWidth (batch i) := by
  have inc : (replay i u).load.isSome = load i := by
    change (dimension i.frame .load).isSome = (portGeometry i.frame).occupied .load
    unfold dimension
    cases (portGeometry i.frame).occupied .load <;> rfl
  rw [ReplayShape.reduceChallenges, inc, (noM i u off).2.1, crossings_eq, native_width i u]
  simp only [Bool.toNat_false]
  omega

/-- A joint sample is laid out in order without interleaving the fields
of different factors. Empty vectors are allowed. -/
private def joinPair (n m : ℕ) (X : Type) :
    ((Fin n → F128) × (Fin m → F128) × X) ≃ ((Fin (n + m) → F128) × X) :=
  (Equiv.prodAssoc (Fin n → F128) (Fin m → F128) X).symm.trans
    (Equiv.prodCongr (Fin.appendEquiv (α := F128) n m) (Equiv.refl X))

def coefficients (sh : BatchShape a) :
    MemberCoefficients sh ≃ (Fin (nativeWidth sh + familySize sh) → F128) :=
  (joinPair 5 sh.addedCount
    ((Fin 2 → F128) × (Fin sh.mirror.chunks.card → F128) × (Fin (familySize sh) → F128))).trans
  ((joinPair (5 + sh.addedCount) 2
    ((Fin sh.mirror.chunks.card → F128) × (Fin (familySize sh) → F128))).trans
  ((joinPair (5 + sh.addedCount + 2) sh.mirror.chunks.card (Fin (familySize sh) → F128)).trans
    (Fin.appendEquiv (α := F128) (nativeWidth sh) (familySize sh))))

theorem coefficients_apply (sh : BatchShape a) (c : MemberCoefficients sh) :
    coefficients sh c = Fin.append
      (Fin.append (Fin.append (Fin.append c.1 c.2.1) c.2.2.1) c.2.2.2.1) c.2.2.2.2 := rfl

/-- The false-input bound applies to the entire product, before batching. -/
theorem joint_bound (x : ConfiguredInput (view i) (batch i) × (Original.bundle i.frame).Data)
    (bad : x ∉ inputLanguage (view i) (batch i)) :
    Pr{let c ← $ᵗ (MemberCoefficients (batch i))}[x ∈ afterDraw (view i) (batch i) c] ≤
      nodeError 1 := by
  rw [nodeError_one]
  exact draw_bound x bad

/-- The replay always lists the family member when occupied. -/
def members (r : ReplayShape) : List (List ℕ) :=
  if r.familyReduction then [List.replicate r.logT 2] else []

def roundWindow (r : ReplayShape) : Ledger.Epoch1.Window :=
  ⟨.reduction, .binary, r.logT, r.reduceDegree, members r, [], []⟩

private theorem degrees (r : ReplayShape) :
    hostedDegrees r.logT r.reduceDegree (members r) = List.replicate r.logT r.reduceDegree := by
  have hd : 2 ≤ r.reduceDegree := le_trans (by decide : 2 ≤ 3) (le_max_left _ _)
  have base (j : Fin r.logT) :
      paddedDegree r.logT r.logT (fun _ => r.reduceDegree) j = r.reduceDegree := by
    simp [paddedDegree, j.isLt]
  have family (j : Fin r.logT) :
      paddedDegree r.logT (List.replicate r.logT 2).length
        (List.replicate r.logT 2).get j ≤ r.reduceDegree := by
    unfold paddedDegree
    split
    · simpa using hd
    · omega
  unfold members
  split
  · unfold hostedDegrees
    simp only [List.foldr_cons, List.foldr_nil, List.length_replicate, max_self]
    exact (congrArg List.ofFn (funext fun j => (congrArg (max _) (base j)).trans
      (max_eq_right (family j)))).trans (List.ofFn_const _ _)
  · exact (congrArg List.ofFn (funext base)).trans (List.ofFn_const _ _)

theorem window_degrees (r : ReplayShape) :
    (roundWindow r).degrees = List.replicate r.logT r.reduceDegree := by
  simp only [Ledger.Epoch1.Window.degrees, roundWindow, List.getD_nil, Nat.max_zero]
  rw [List.zipIdx_map_fst, degrees]

/-- An occupied family contributes either one checked native claim or
one deferred member. The selected reader uses the replay closure test. -/
theorem hosted_components (off : s.placement.integer = none) :
    let v := view i
    let sh := batch i
    (nativeShape v sh).claimCount = 4 + (active i && !v.grows).toNat ∧
    familyShapes v sh = (if active i && v.grows then [familyShape (reader i).admitted] else []) ∧
    familyDeferred v sh = (replay i u).grows := by
  intro v sh
  have family : sh.familyCount.isSome = active i := by
    rw [active_eq]
    change (if tensors i = 0 then none else some (tensors i)).isSome = _
    cases tensors i <;> rfl
  refine ⟨?_, ?_, ?_⟩
  · simp only [nativeShape, checkedCount, familyChecked, family]
    cases (active i && !v.grows) <;> rfl
  · rw [familyShapes, familyDeferred, family]
  · obtain ⟨_, _, _, _, _, _, zero⟩ := AdmittedShape.unreserved i u
      (i.placed.integer_none_iff.mp off)
    have dims := (TailShape.windowDimensions i).2.2.2.2
    have eq := PublicLedger.deferred_eq i u (TailShape.windows i) dims.1 dims.2.1
    rw [zero, Nat.zero_add] at eq
    exact eq

theorem hosted_width (off : s.placement.integer = none) :
    let v := view i
    let sh := batch i
    (nativeShape v sh).claimCount + (familyShapes v sh).length = 4 + (active i).toNat ∧
    4 + (members (replay i u)).length = 4 + (active i).toNat := by
  intro v sh
  obtain ⟨count, shapes, _⟩ := hosted_components i u off
  rw [count, shapes, members, (noM i u off).2.2]
  cases active i <;> cases (view i).grows <;> exact ⟨rfl, rfl⟩

/-- Agreement of the actual time, all the degrees and the replay window,
even when direct closure changes the list of hosted members.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::degrees` -/
theorem hosted_rounds :
    let v := view i
    let sh := batch i
    let r := replay i u
    hostRounds (nativeShape v sh) (familyShapes v sh) = r.logT ∧
    3 ≤ r.reduceDegree ∧
    (∀ j, degreeSchedule (nativeShape v sh) (familyShapes v sh) j = r.reduceDegree) ∧
    List.ofFn (degreeSchedule (nativeShape v sh) (familyShapes v sh)) =
      (roundWindow r).degrees := by
  intro v sh r
  have time : hostRounds (nativeShape v sh) (familyShapes v sh) = r.logT :=
    (cycle_host_rounds v sh).trans (TailShape.readerDimensions i).1
  have deg : ∀ j, degreeSchedule (nativeShape v sh) (familyShapes v sh) j = r.reduceDegree :=
    fun j => (cycle_degree_schedule v sh j).trans
      (congrArg Verifier.Stages.Reduce.Cycles.degreeFor (TailShape.readerDimensions i).2.2.1)
  refine ⟨time, le_max_left _ _, deg, ?_⟩
  refine (congrArg List.ofFn (funext deg)).trans ?_
  rw [List.ofFn_const, time, window_degrees]

/-- The only possible gamma group belongs to straddles. Its first segment
is the store increment and its second includes both families' fields. -/
theorem family_groups (off : s.placement.integer = none) :
    let r := replay i u
    r.familyGroups = if active i then
      [(.straddle, r.store.isSome.toNat + r.families.straddleEndpoints,
        r.families.straddleDeferred)] else [] := by
  intro r
  have gf : r.gf = none := rfl
  have cl : r.cl = none := rfl
  have empty : r.crossings.isEmpty = !active i := by
    rw [← crossings_eq i u, Bool.not_not]
  obtain ⟨absent, _, family⟩ := noM i u off
  rw [ReplayShape.familyGroups, gf, cl, empty, absent, family]
  cases active i <;> rfl

def native (r : ReplayShape) : Row :=
  (r.reduceChallenges, ⟨.draw (.challenges .reduction) 0, .binary 1⟩)

def gammaRows : List Row :=
  if active i then [(tensors i, ⟨.draw (.familyGammas .straddle) 0, .binary 1⟩)] else []

def rest (n t d : ℕ) : List Row :=
  (n, ⟨.draw (.batching .reduction) 0, .binary 1⟩) :: roundRows .reduction t d

theorem gamma_length : (gammaRows i).length = (active i).toNat := by
  unfold gammaRows
  cases active i <;> rfl

private theorem gamma_part (off : s.placement.integer = none) :
    rows ((replay i u).familyGroups.flatMap fun (family, tensor, deferred) =>
      draw (.familyGammas family) .plain [group (.linear (tensor + deferred)) 0]) =
      gammaRows i := by
  have count : (replay i u).store.isSome.toNat + (replay i u).families.straddleEndpoints +
      (replay i u).families.straddleDeferred = tensors i := AdmittedShape.family_count i u
  rw [family_groups i u off, gammaRows]
  cases h : active i with
  | false => rfl
  | true =>
    have pos : 0 < tensors i := Nat.pos_of_ne_zero
      (of_decide_eq_true ((active_eq i).symm.trans h))
    simp only [↓reduceIte, List.flatMap_cons, List.flatMap_nil, List.append_nil, count]
    exact PublicRows.linear (.familyGammas .straddle) _ pos

private theorem round_rows (r : ReplayShape) (time : 0 < r.logT) :
    rows (sumcheck (roundWindow r)) = roundRows .reduction r.logT r.reduceDegree := by
  have nonempty : (hostedDegrees r.logT r.reduceDegree (members r)).isEmpty = false := by
    rw [degrees]
    cases h : r.logT with
    | zero => omega
    | succ n => rw [List.replicate_succ]; rfl
  have eq : sumcheck (roundWindow r) = [.rounds (roundWindow r)] := by
    unfold sumcheck
    exact ite_eq_right (Bool.eq_false_iff.mp nonempty)
  rw [eq]
  change (roundWindow r).nodes.map (fun node => (1, node)) ++ [] = _
  rw [List.append_nil, Ledger.Epoch1.Window.nodes, window_degrees]
  rfl

/-- Native, optional gamma, batching and the scalar rounds in the original
ledger. No row is dropped or assigned a different identifier.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
theorem replay_split (off : s.placement.integer = none) :
    let r := replay i u
    rows r.reductionEvents = [native r] ++ gammaRows i ++
      rest (4 + (active i).toNat) r.logT r.reduceDegree := by
  intro r
  have time : 0 < r.logT := i.dimensions.hTrace.1
  have pos : 0 < r.reduceChallenges := by unfold ReplayShape.reduceChallenges; omega
  have mix : 0 < 4 + (members r).length := by omega
  have exit : rows (r.exit .reduction) = [] := rfl
  have width : 4 + (members r).length = 4 + (active i).toNat := (hosted_width i u off).2
  rw [ReplayShape.reductionEvents]
  change rows (plainLinear (.challenges .reduction) r.reduceChallenges ++
    r.familyGroups.flatMap (fun (family, tensor, deferred) =>
      draw (.familyGammas family) .plain [group (.linear (tensor + deferred)) 0]) ++
    plainLinear (.batching .reduction) (4 + (members r).length) ++
    sumcheck (roundWindow r) ++ r.exit .reduction) = _
  rw [rows_append, rows_append, rows_append, rows_append, exit, List.append_nil,
    PublicRows.linear (.challenges .reduction) _ pos, gamma_part i u off,
    PublicRows.linear (.batching .reduction) _ mix, width, round_rows r time]
  simp only [native, rest, List.append_assoc, List.cons_append, List.nil_append]

/-- The actual replay block represented by the product receiver. -/
def block : List Row := native (replay i u) :: gammaRows i

/-- A local representative, with the actual joint width and the native price. -/
def joint : Row :=
  (nativeWidth (batch i) + familySize (batch i), (native (replay i u)).2)

def hostedRows : List Row :=
  rest (4 + (active i).toNat) (replay i u).logT (replay i u).reduceDegree

def localRows : List Row := joint i u :: hostedRows i u

theorem block_length : (block i u).length = 1 + (active i).toNat := by
  rw [block, List.length_cons, gamma_length, Nat.add_comm]

theorem block_width (off : s.placement.integer = none) :
    ((block i u).map Prod.fst).sum = (joint i u).1 := by
  have gamma : ((gammaRows i).map Prod.fst).sum = tensors i := by
    rw [gammaRows, active_eq]
    cases tensors i <;> simp
  rw [block, List.map_cons, List.sum_cons, gamma]
  change (replay i u).reduceChallenges + tensors i =
    nativeWidth (batch i) + familySize (batch i)
  rw [replay_native_width i u off, family_size]

theorem block_prices :
    (joint i u).2.price.error = nodeError 1 ∧
    ((block i u).map fun r => r.2.price.error) =
      nodeError 1 :: (if active i then [nodeError 1] else []) := by
  refine ⟨rfl, ?_⟩
  unfold block gammaRows
  cases active i <;> rfl

theorem joint_le_block :
    (joint i u).2.price.error ≤ ((block i u).map fun r => r.2.price.error).sum := by
  rw [(block_prices i u).1, (block_prices i u).2, List.sum_cons]
  exact le_self_add

/-- Expose the raw block without affecting the host or any later events. -/
theorem replay_append (off : s.placement.integer = none) (later : List Event) :
    rows ((replay i u).reductionEvents ++ later) =
      block i u ++ (hostedRows i u ++ rows later) := by
  rw [rows_append, replay_split i u off]
  simp only [block, hostedRows, List.append_assoc, List.cons_append, List.nil_append]

theorem replay_nodes (off : s.placement.integer = none) :
    (replay i u).reductionEvents.flatMap Event.nodes =
      (block i u).map Prod.snd ++ (hostedRows i u).map Prod.snd := by
  rw [← rows_nodes, ← List.map_append, replay_split i u off]
  simp only [block, hostedRows, List.cons_append, List.nil_append]

theorem round_entry {t j : ℕ} (d : ℕ) (inside : j < t) :
    (roundRows .reduction t d)[j]? = some (1, ⟨.round .reduction j, .binary d⟩) := by
  have bound : j < (List.replicate t d).length := by
    rw [List.length_replicate]
    exact inside
  simp only [roundRows, roundNodes, List.getElem?_map, List.getElem?_zipIdx,
    List.getElem?_eq_getElem bound, List.getElem_replicate, Option.map_some, Nat.zero_add]

/-- Position two is already a scalar round for the script, while the
occupied replay has spent its second row on the straddle coefficients. -/
theorem occupied_shift (off : s.placement.integer = none) (onFlag : active i = true) :
    let r := replay i u
    (rows r.reductionEvents)[1]? =
      some (tensors i, ⟨.draw (.familyGammas .straddle) 0, .binary 1⟩) ∧
    (rows r.reductionEvents)[2]? =
      some (5, ⟨.draw (.batching .reduction) 0, .binary 1⟩) ∧
    (localRows i u)[2]? = some (1, ⟨.round .reduction 0, .binary r.reduceDegree⟩) ∧
    3 ≤ r.reduceDegree := by
  intro r
  rw [replay_split i u off, gammaRows, onFlag]
  exact ⟨rfl, rfl, round_entry r.reduceDegree (show 0 < r.logT from i.dimensions.hTrace.1),
    le_max_left _ _⟩

/-- One joint draw, one batch and all cycle rounds. -/
theorem local_length : (localRows i u).length = 2 + (replay i u).logT := by
  simp only [localRows, hostedRows, rest, List.length_cons, roundRows, List.length_map,
    PublicRows.round_count]
  omega

theorem replay_length (off : s.placement.integer = none) :
    (rows (replay i u).reductionEvents).length =
      (localRows i u).length + (active i).toNat := by
  rw [replay_split i u off, local_length]
  simp only [List.length_append, List.length_cons, List.length_nil, gamma_length, rest,
    roundRows, List.length_map, PublicRows.round_count]
  omega

theorem receiver_count : Count (moves i).spec (localRows i u).length := by
  rw [local_length]
  have h := (TailShape.windows i).count_reduction (CrossingRegistration.columnCount i.frame)
    (tensors i)
  rw [(TailShape.windowDimensions i).1] at h
  exact h

/-- The receiver is nontrivial even when all added and family factors are empty. -/
theorem joint_receiver :
    Nontrivial (MemberCoefficients (batch i)) ∧
    Nonempty (MemberCoefficients (batch i) ≃ (Fin (joint i u).1 → F128)) :=
  ⟨inferInstance, ⟨coefficients (batch i)⟩⟩

private theorem host_draws (shape : NativeShape) (ss : List MemberShape) (n t d : ℕ)
    (count : shape.claimCount + ss.length = n) (pos : 0 < n)
    (time : hostRounds shape ss = t) :
    BinaryDraws (hostProtocolSpec shape ss) (rest n t d) := by
  have terminal : BinaryDraws (hostTerminalProtocolSpec shape ss) [] :=
    .message fun _ => .message fun _ => .done
  have size : (roundNodes .reduction t d).length = hostRounds shape ss :=
    (PublicRows.round_count .reduction t d).trans time.symm
  have rounds : BinaryDraws (hostRoundsProtocolSpec shape ss) (roundRows .reduction t d) :=
    CrossingRegistration.scheduled_draws _ _ _ _ size
  have tail := rounds.append terminal
  rw [List.append_nil] at tail
  subst n
  exact .vector pos tail

theorem hosted_draws (off : s.placement.integer = none) :
    BinaryDraws (hostProtocolSpec (nativeShape (view i) (batch i))
      (familyShapes (view i) (batch i))) (hostedRows i u) :=
  host_draws _ _ _ _ _ (hosted_width i u off).1 (Nat.add_pos_left (by decide : 0 < 4) _)
    (hosted_rounds i u).1

private theorem host_price (shape : NativeShape) (ss : List MemberShape) (n t d : ℕ)
    (time : hostRounds shape ss = t) (degree : ∀ j, degreeSchedule shape ss j = d) :
    price (s := hostProtocolSpec shape ss) (rest n t d) = hostRbrError shape ss := by
  let rs := rest n t d
  let f := BinaryDraws.charge rs rs.length
  have first : f 0 = nodeError 1 := by
    unfold f BinaryDraws.charge
    rw [List.take_length]
    rfl
  have later (j : ℕ) (hj : j < hostRounds shape ss) : f (1 + j) = nodeError d := by
    rw [time] at hj
    unfold f BinaryDraws.charge
    rw [List.take_length, Nat.one_add]
    simp only [rs, rest, List.getElem?_cons_succ, round_entry d hj, Option.map_some,
      Option.getD_some]
    rfl
  funext c
  exact (Composition.Configured.host_cost shape ss d degree f first later c).symm

theorem hosted_price (off : s.placement.integer = none) :
    let shape := nativeShape (view i) (batch i)
    let ss := familyShapes (view i) (batch i)
    price (s := hostProtocolSpec shape ss) (hostedRows i u) = hostRbrError shape ss := by
  intro shape ss
  obtain ⟨time, _, deg, _⟩ := hosted_rounds i u
  have width := (hosted_width i u off).1
  unfold hostedRows
  rw [← width]
  exact host_price shape ss _ _ _ time deg

private theorem coefficient_price (sh : BatchShape a) (n : ℕ) (later : List Row) :
    price (s := coefficientProtocolSpec sh)
      ((n, ⟨.draw (.challenges .reduction) 0, .binary 1⟩) :: later) =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  funext c
  rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, _⟩
  · simp only [price, prefixPrice, BinaryDraws.charge, List.take_length]
    exact nodeError_one
  · exact child.elim

/-- The actual product costs one inverse cardinality. Appending arbitrary
rows cannot alter this charge or any of the hosted charges. -/
theorem reduction_price (off : s.placement.integer = none) (later : List Row) :
    price (s := (moves i).spec) (localRows i u ++ later) =
      reduceCyclesRoundError (view i) (batch i) := by
  let v := view i
  let sh := batch i
  let host := hostProtocolSpec (nativeShape v sh) (familyShapes v sh)
  let tail := host.append fun _ => OracleProtocolSpec.done
  have draws := hosted_draws i u off
  have full : BinaryDraws tail (hostedRows i u) := by
    have h := draws.append BinaryDraws.done
    rw [List.append_nil] at h
    exact h
  have keep : price (s := tail) (hostedRows i u ++ later) =
      price (s := tail) (hostedRows i u) := by
    funext c
    obtain ⟨row, found, _⟩ := full.price_at c
    have lt := (List.getElem?_eq_some_iff.mp found).choose
    simp only [price, prefixPrice, BinaryDraws.charge, List.take_length,
      List.getElem?_append_left lt]
  have paid := draws.price_done
  rw [hosted_price i u off] at paid
  have start : Count (coefficientProtocolSpec sh) 1 := .challenge .done
  have split := BadCycle.split_price start tail
    (joint i u :: (hostedRows i u ++ later))
  have fee : price (s := coefficientProtocolSpec sh)
      (joint i u :: (hostedRows i u ++ later)) =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    coefficient_price sh (joint i u).1 _
  have drop : (joint i u :: (hostedRows i u ++ later)).drop 1 = hostedRows i u ++ later := rfl
  rw [fee, drop, keep, paid] at split
  exact split

theorem local_price (off : s.placement.integer = none) :
    price (s := (moves i).spec) (localRows i u) =
      reduceCyclesRoundError (view i) (batch i) := by
  simpa only [List.append_nil] using reduction_price i u off []

/-- The continuation starts immediately after the typed reduction. This
statement leaves its script and rows arbitrary. -/
theorem price_append (off : s.placement.integer = none) (q : OracleProtocolSpec)
    (later : List Row) :
    price (s := (moves i).spec.append fun _ => q) (localRows i u ++ later) =
      errors (reduceCyclesRoundError (view i) (batch i)) (price (s := q) later) := by
  have split := BadCycle.split_price (receiver_count i u) q (localRows i u ++ later)
  rw [List.drop_left, reduction_price i u off later] at split
  exact split

end BinaryJoltQed.Piop.Composition.Epoch1.ReductionRows
