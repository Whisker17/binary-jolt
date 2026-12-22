import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoreMatching
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices

/-!
# Loss of matching the crossing keys at a uniform link draw

A failing draw fixes one occupied family before sampling. On both sides of its
equation each live rank contributes a multilinear weight times a linear key.
The two sums may use different code and address values. Their difference has
degree at most the record dimension plus one in the full link vector.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction OracleComp Protocol Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge Integer.Records.DrawProof Reduce.Ports Ledger Ledger.Epoch1
open Reduce.Cycles (TableView)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open scoped ENNReal

namespace MatchingLoss

open Reduce.Ports.Parameters
open private charged charged_append point_charge le_fold_max from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

private theorem pair_charge {r : ℕ} {gs : List ChallengeGroup}
    (h : ⟨.linear 2, [r]⟩ ∈ gs) : charged r gs ≤ phaseLoss gs := by
  let bits := (gs.flatMap fun group => group.relations.map relationBit).dedup
  have hb : relationBit r ∈ bits :=
    List.mem_dedup.mpr (List.mem_flatMap.mpr ⟨_, h, by simp⟩)
  have hn : bits.isEmpty ≠ true := fun he => by simp [List.isEmpty_iff.mp he] at hb
  unfold phaseLoss
  rw [ite_eq_right hn]
  exact le_fold_max (List.mem_map.mpr ⟨_, hb, rfl⟩)

private theorem segment_loss (before after : List ChallengeGroup) (m r : ℕ) :
    m + 1 ≤ phaseLoss (before ++
      ((Ledger.group (.linear 2) r ++ Ledger.group (.point m) r) ++ after)) := by
  refine le_trans ?_ (pair_charge (r := r) ?_)
  · have pair : charged r (Ledger.group (.linear 2) r) = 1 := by
      simp [charged, Ledger.group, GroupKind.len, GroupKind.loss]
    rw [charged_append, charged_append, charged_append, point_charge, pair]
    omega
  · simp [Ledger.group, GroupKind.len]

/-- A zero-dimensional point contributes no group, but its coefficient pair
still gives this relation loss one. The other relation need not be present. -/
private theorem crossing_loss {shape : ReplayShape} {tag : Spec.StraddleFamily} {m : ℕ}
    (mem : (tag, m) ∈ shape.crossings) : m + 1 ≤ phaseLoss shape.linkGroups := by
  have h : (tag, m) ∈ shape.crossings.zipIdx.map Prod.fst := by
    rw [List.zipIdx_map_fst]
    exact mem
  obtain ⟨⟨entry, r⟩, hm, he⟩ := List.mem_map.mp h
  change entry = (tag, m) at he
  subst entry
  obtain ⟨s, t, splitAt⟩ := List.mem_iff_append.mp hm
  unfold ReplayShape.linkGroups
  rw [splitAt, List.flatMap_append, List.flatMap_cons]
  exact segment_loss _ _ m r

variable {n : ℕ} {g : PortGeometry} {family : StraddleFamily}

private theorem coordinate (j : ℕ) :
    Low 1 (fun x : Fin n → F128 => (List.ofFn x).getD j 0) := by
  have eq (x : Fin n → F128) :
      (List.ofFn x).getD j 0 = Integer.Records.drawAt x j := by
    by_cases h : j < n <;> simp [List.getD, Integer.Records.drawAt, h]
  simp_rw [eq]
  exact Low.draw _

private theorem weight_low (reserved : ReservedTable g family) (rank : ℕ) :
    Low (g.recordBits family) (fun x : Fin n → F128 =>
      cubeWeight (reserved.point (List.ofFn x)) rank) := by
  refine Low.mono ?_ reserved.dimension.le
  unfold cubeWeight
  refine Low.product fun i => ?_
  have coord : Low 1 (fun x : Fin n → F128 => reserved.point (List.ofFn x) i) :=
    coordinate (keyStart g family + 2 + i.val)
  by_cases h : rank.testBit i = true
  · simp only [ite_eq_left h]
    exact coord
  · simp only [ite_eq_right h]
    exact (Low.const 1).sub coord

private theorem key_low (g : PortGeometry) (family : StraddleFamily) (c a : F128) :
    Low 1 (fun x : Fin n → F128 => (keyCoefficients g (List.ofFn x) family).combine c a) :=
  ((coordinate (keyStart g family + 0)).scale c).add
    ((coordinate (keyStart g family + 1)).scale a)

private theorem live_low (reserved : ReservedTable g family) (code address : ℕ → F128) :
    Low (g.recordBits family + 1) (fun x : Fin n → F128 =>
      Straddle.keyRecordSum reserved.table.records code address
        (keyCoefficients g (List.ofFn x) family) (reserved.point (List.ofFn x))) := by
  unfold Straddle.keyRecordSum
  refine Low.sum _ fun rank => ?_
  exact (weight_low reserved rank).mul (key_low g family (code rank) (address rank))

private def atCycle {size : ℕ} (column : Fin size → F128) (j : ℕ) : F128 :=
  if h : j < size then column ⟨j, h⟩ else 0

/-- Push each rank to its own cycle. No injectivity or agreement of the two
pairs of columns is required. -/
private theorem trace_live (table : Straddle.Table family) (logT : ℕ)
    (code address : Fin (2 ^ logT) → F128) (α : Straddle.KeyCoefficients F128)
    (u : Fin table.logRecords → F128)
    (inside : ∀ i < table.census.live, (table.row i).cycle < 2 ^ logT) :
    (∑ j : Fin (2 ^ logT), Straddle.pushWeight table.records (cubeWeight u) j.val *
      α.combine (code j) (address j)) =
    Straddle.keyRecordSum table.records
      (fun i => atCycle code (table.row i).cycle)
      (fun i => atCycle address (table.row i).cycle) α u := by
  refine Eq.trans ?_ (Straddle.keyCycleSum_eq logT table.records
    (atCycle code) (atCycle address) α u inside)
  unfold Straddle.keyCycleSum
  rw [← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [atCycle, dite_eq_left j.isLt]
  rfl

end MatchingLoss

namespace Native

open MatchingLoss

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}
    (plan : Native oracles placement) {shape : ReplayShape}

/-- The occupied family's dimension appears in the ledger, including a store
in the first position when there is no load. -/
theorem key_degree_le_loss (dims : CycleDimensions plan.host shape)
    (family : StraddleFamily) (mem : family ∈ occupiedFamilies (portGeometry placement.frame)) :
    (portGeometry placement.frame).recordBits family + 1 ≤ phaseLoss shape.linkGroups := by
  let g := portGeometry placement.frame
  change g.recordBits family + 1 ≤ phaseLoss shape.linkGroups
  have present : g.occupied family = true := (List.mem_filter.mp mem).2
  cases family with
  | load =>
    have dim : shape.load = (crossingLinks g).load :=
      dims.load.symm.trans (congrArg Join.Families.load plan.families)
    apply crossing_loss (tag := .load)
    rw [ReplayShape.crossings, dim]
    apply List.mem_append_left
    simp [crossingLinks, present]
  | store =>
    have dim : shape.store = (crossingLinks g).store :=
      dims.store.symm.trans (congrArg Join.Families.store plan.families)
    apply crossing_loss (tag := .store)
    rw [ReplayShape.crossings, dim]
    apply List.mem_append_right
    simp [crossingLinks, present]

/-- A false universal family equation gives a nonzero polynomial of degree
at most m + 1 that vanishes whenever this family's actual equation holds. -/
theorem keyMatchAt_test (statement : plan.Statement) (data : oracles.bundle.Data)
    (family : StraddleFamily) :
    Test ((portGeometry placement.frame).recordBits family + 1)
      (∀ x, plan.source.KeyMatchAt statement data x family)
      (fun x => plan.source.KeyMatchAt statement data x family) := by
  let g := portGeometry placement.frame
  let reserved := plan.source.tables data family
  let b := EvalContext.slice (plan.input statement).slotPoint 0 6
  let code := Tables.fetch admitted.widths (fieldTable (plan.source.trace data))
    (Memory.Bytecode.straddleRowTable plan.source.native)
  let address := fun j => addressValue admitted.widths b (plan.source.trace data j)
  have valid : reserved.table.Valid := plan.valid data family
  have inside : ∀ i < reserved.table.census.live, (reserved.table.row i).cycle < 2 ^ admitted.logT :=
    fun i _ => plan.cycle_bound data family i
  refine Test.eq
    (live_low (n := linkDrawCount plan.host.phase) reserved
      reserved.table.recordCode (reserved.table.recordAddress b))
    (live_low reserved
      (fun i => atCycle code (reserved.table.row i).cycle)
      (fun i => atCycle address (reserved.table.row i).cycle)) ?_ Iff.rfl
  intro x
  let α := keyCoefficients g (List.ofFn x) family
  let u := reserved.point (List.ofFn x)
  exact iff_of_eq (congrArg₂ (fun a b : F128 => a = b)
    (Straddle.keyRecordSum_eq_linkTableTarget reserved.table
      (valid.1.trans valid.2) α b u).symm
    (trace_live reserved.table admitted.logT code address α u inside))

/-- Fix a discrepant draw and family before sampling the entire link vector.
All matches lie in the zero set of this one family's discrepancy polynomial. -/
theorem key_matching_bound (dims : CycleDimensions plan.host shape)
    (statement : plan.Statement) (data : oracles.bundle.Data)
    (bad : ∃ witness, ¬ plan.source.KeyMatching statement data witness) :
    Pr{let x ← $ᵗ (Fin (linkDrawCount plan.host.phase) → F128)}[
      plan.source.KeyMatching statement data x] ≤ nodeError (phaseLoss shape.linkGroups) := by
  obtain ⟨witness, failed⟩ := bad
  obtain ⟨family, h⟩ := not_forall.mp failed
  obtain ⟨mem, mismatch⟩ := not_imp.mp h
  obtain ⟨p, nz, degree, vanishes⟩ := (plan.keyMatchAt_test statement data family).2
    (fun allDraws => mismatch (allDraws witness))
  have bound := degree.trans (plan.key_degree_le_loss dims family mem)
  refine le_trans ?_ (prEvent_eval_eq_zero_univ_le_div p nz bound)
  exact prEvent_mono _ _ _ fun x hx => vanishes x (hx family mem)

end Native

end BinaryJoltQed.Piop.Composition.Epoch1
