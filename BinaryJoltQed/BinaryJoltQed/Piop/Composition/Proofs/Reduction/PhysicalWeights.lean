import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.WeightBinding
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.PlacedDecoding
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

/-!
# The two crossing openings on placed rows

Before the crossing draw, the key opening and the final block of joined outputs
have separate meanings. Both interpolate a push through the same live cycle
pointers. The first uses the public record point, the second the registered
trace weights restricted to the actual word-bit point. Earlier provider outputs
and shared cells are retained independently.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingWeight

open Interactive Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports Reduce.Ports.Epoch1
open JoinHost (CrossingInput)
open VirtualOperands (RecordTable)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private CrossingRegistration.Placed.registered_route from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (source : CycleSource host p) (r : (keyBatch host source.links).batch.Out)
    (d : o.bundle.Data)

/-- Agreement is required only where the registered push reads a pointer. -/
def Route : Prop :=
  ∀ c ∈ host.registered.crossings, ∀ i < c.table.live,
    c.table.pointer i = ((source.tables d c.family).table.row i).cycle

/-- Decoding concerns the physical indicators of the same datum as the openings. -/
def Decode : Prop :=
  ∀ f ∈ occupiedFamilies (portGeometry p.frame),
    RanksDecode (.ofPlaced p.frame) f (placedRows p.frame (p.bit d) f)
      (source.tables d f).table.row

/-- The sample projections suffice for the route condition, also with an earlier M
provider. The route itself is fixed independently of the word and cycle draws. -/
theorem route_of_registration (first : CrossingRegistration.Earlier p.frame o.bundle a.logT)
    (pointer : Straddle.Family → ℕ → ℕ) (samples : CrossingRegistration.Selections p.frame)
    (registered : host.registered.crossings =
      (CrossingRegistration.register first
        (CrossingRegistration.Placed.fixed p source.native pointer) samples).crossings)
    (agree : ∀ f ∈ occupiedFamilies (portGeometry p.frame), ∀ i < (p.frame.census f).live,
      pointer f i = ((source.tables d f).table.row i).cycle) :
    Route source d := by
  intro c mem i hi
  have occupied : c.family ∈ occupiedFamilies (portGeometry p.frame) := by
    rw [← show host.registered.crossings.map (·.family) = occupiedFamilies (portGeometry p.frame)
      from source.layout.1]
    exact List.mem_map.mpr ⟨c, mem, rfl⟩
  rw [registered] at mem
  obtain ⟨size, ptr⟩ := CrossingRegistration.Placed.registered_route first
    (CrossingRegistration.Placed.fixed p source.native pointer) samples mem
  rw [ptr]
  exact agree c.family occupied i (hi.trans_eq size)

/-- The store needs its own inactive increment equation. Binary cells alone
do not supply this equation. -/
theorem decode_of_certificates
    (checks : ∀ f ∈ occupiedFamilies (portGeometry p.frame),
      PlacedCertificates p.frame (p.bit d) f)
    (padding : .store ∈ occupiedFamilies (portGeometry p.frame) →
      ∀ g, selector (.ofPlaced p.frame) .store g = 0 →
        (placedRows p.frame (p.bit d) .store g).delta = 0) :
    Decode source d := by
  intro f mem
  refine (placedRows_decode_iff p.frame (p.bit d) f ?_).mp (checks f mem)
  intro store
  subst f
  exact padding mem

/-- The MLE of a pushed weight is the live row sum. This also handles an
occupied table whose whole reservation is idle. -/
private theorem routed_sum {G : Geometry} {f : StraddleFamily}
    {rows : Vertex (G.recordBits f) → Row G f} {decoded : ℕ → Straddle.Projected}
    (fits : G.Fits f) (decodes : RanksDecode G f rows decoded)
    (t : RecordTable) (size : t.live = G.live f)
    (route : ∀ i < t.live, t.pointer i = (decoded i).cycle)
    (w : ℕ → F128) {n : ℕ} (trace : G.ports.logCycles = n) (x : Fin n → F128) :
    (∑ g, selector G f g * (w (vertexIndex g) * (rows g).cycleAt (x ∘ Fin.cast trace))) =
      ∑ j : Fin (2 ^ n), cubeWeight x j.val * Straddle.pushWeight t w j.val := by
  subst n
  have inside (i : ℕ) (hi : i < t.live) : t.pointer i < 2 ^ G.ports.logCycles := by
    rw [route i hi]
    have live : i < G.live f := hi.trans_eq size
    obtain ⟨_, row⟩ := RanksDecode.atRank G f decodes live
      (lt_of_lt_of_le live (G.live_le f fits))
    exact row.cycleBound
  have push := Straddle.sum_pushWeight_mul _ t w (cubeWeight x) inside
  rw [← Fin.sum_univ_eq_sum_range] at push
  refine Eq.trans ?_ (Eq.trans push.symm ?_)
  · rw [size]
    refine sum_live G f fits
      (fun g => w (vertexIndex g) * (rows g).cycleAt x)
      (fun i => w i * cubeWeight x (t.pointer i)) ?_
    intro g live
    have row := decodes g
    rw [ite_eq_left live] at row
    have lt : vertexIndex g < t.live := live.trans_eq size.symm
    rw [row.cycleAt_eq, indexPoint, weight_bits, route _ lt]
    exact congrArg (fun i => w (vertexIndex g) * cubeWeight x i) (Nat.mod_eq_of_lt row.cycleBound)
  · exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

private theorem atBit_push {B : OracleBundle} (c : CrossingInput B) (n : ℕ)
    (j : Fin (2 ^ n)) :
    Join.atBit n c.bitPoint (c.crossing.table.push c.crossing.weight) j =
      Straddle.pushWeight c.crossing.table c.traceWeight j.val := by
  simp only [Join.atBit, Straddle.pushWeight, RecordTable.push, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i hi => ?_
  by_cases hit : c.crossing.table.pointer i = j.val
  · simp only [ite_eq_left hit, CrossingInput.traceWeight, ite_eq_left (Finset.mem_range.mp hi)]
  · simp only [ite_eq_right hit, mul_zero, Finset.sum_const_zero]

include source in
/-- The public census and capacity agree before any crossing coefficient is drawn. -/
theorem registered_size (c : Join.CrossingGather o.bundle) (mem : c ∈ host.registered.crossings) :
    c.table.live = (Geometry.ofPlaced p.frame).live c.family ∧
    (Geometry.ofPlaced p.frame).Fits c.family := by
  obtain ⟨census, ranks, _⟩ := source.layout.2 c mem
  unfold Geometry.Fits Geometry.live
  rw [← census, ← ranks]
  exact ⟨rfl, c.valid.1⟩

/-- Restrict the registered trace weight at the batch's bit point and push it
to the cycle point. No scale is cancelled.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem trace_weight_row (route : Route source d) (decode : Decode source d)
    (c : CrossingInput o.bundle) (mem : c.crossing ∈ host.registered.crossings)
    (bit : c.bitPoint = host.bitPoint ((keyBatch host source.links).joinOutput r)) :
    let out := (keyBatch host source.links).joinOutput r
    (rowSums source r d c.crossing.family c).2 =
      Integer.multilinearAt (host.cyclePoint out) (Join.atBit a.logT (host.bitPoint out)
        (c.crossing.table.push c.crossing.weight)) := by
  intro out
  obtain ⟨size, fits⟩ := registered_size source c.crossing mem
  have occupied : c.crossing.family ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports := by
    rw [← source.layout.1]
    exact List.mem_map.mpr ⟨_, mem, rfl⟩
  have push := routed_sum fits (decode _ occupied) c.crossing.table size
    (route _ mem) c.traceWeight p.trace (host.cyclePoint out)
  refine Eq.trans ?_ (Eq.trans push ?_)
  · dsimp only [rowSums]
    refine Finset.sum_congr rfl fun g _ => ?_
    by_cases live : vertexIndex g < c.crossing.table.live
    · have inside := live.trans_eq size
      have sel : selector (.ofPlaced p.frame) c.crossing.family g = 1 := by
        simp [selector, Reduce.Ports.bitValue, inside]
      rewrite [sel, one_mul]
      rfl
    · simp only [CrossingInput.traceWeight, ite_eq_right live, zero_mul, mul_zero]
  · change c.bitPoint = host.bitPoint out at bit
    rw [← bit]
    unfold Integer.multilinearAt
    exact Finset.sum_congr rfl fun j _ =>
      congrArg (fun y => cubeWeight (host.cyclePoint out) j.val * y) (atBit_push c a.logT j).symm

private theorem key_sum {G : Geometry} {f : StraddleFamily}
    {rows : Vertex (G.recordBits f) → Row G f} {decoded : ℕ → Straddle.Projected}
    (fits : G.Fits f) (decodes : RanksDecode G f rows decoded)
    (u : Fin (G.recordBits f) → F128) {n : ℕ} (trace : G.ports.logCycles = n)
    (x : Fin n → F128) :
    (∑ g, jointTable G f u g * (rows g).cycleAt (x ∘ Fin.cast trace)) =
      Straddle.tableValue (fun j : Fin (2 ^ n) =>
        Straddle.pushWeight (toTable G f decoded).records (cubeWeight u) j.val) x := by
  have push := routed_sum fits decodes (toTable G f decoded).records rfl
    (fun _ _ => rfl) (cubeWeight u) trace x
  refine Eq.trans ?_ (Eq.trans push ?_)
  · exact Finset.sum_congr rfl fun _ _ => by unfold jointTable; ac_rfl
  · rw [Straddle.tableValue, Router.Cycles.eval_table_eq_mleAt, Protocol.EvalContext.mleAt]
    exact Finset.sum_congr rfl fun j _ => congrArg (fun z => z *
      Straddle.pushWeight (toTable G f decoded).records (cubeWeight u) j.val)
        (weight_bits x j).symm

/-- The link draw used by the physical joint tile is the one used by the
appended key member. The cycle point is the actual batch output point. -/
theorem key_weight_row (decode : Decode source d)
    (c : CrossingInput o.bundle) (mem : c.crossing ∈ host.registered.crossings)
    (i : Fin (straddleFamilies host.load host.store).length)
    (family : (occupiedFamilies (portGeometry p.frame)).getD i.val .load = c.crossing.family) :
    let out := (keyBatch host source.links).joinOutput r
    (rowSums source r d c.crossing.family c).1 =
      (source.links.openingAt out.linked out.point d).weights i := by
  intro out
  let keys := keyOutput host (geometry := .ofPlaced p.frame)
    (matchesGeometry_of_families host source.families) source.links r
  let draws := List.ofFn keys.links.draws
  have occupied : c.crossing.family ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports := by
    rw [← source.layout.1]
    exact List.mem_map.mpr ⟨_, mem, rfl⟩
  have push := key_sum (registered_size source _ mem).2 (decode _ occupied)
    (keyPoint (portGeometry p.frame) draws c.crossing.family) p.trace (host.cyclePoint out)
  refine push.trans ?_
  rw [(source.output_points out).2.1]
  let table := fun f => source.tables d f
  change _ = Straddle.tableValue (fun j : Fin (2 ^ a.logT) =>
    let t := table ((occupiedFamilies (portGeometry p.frame)).getD i.val .load)
    Straddle.pushWeight t.table.records (cubeWeight (t.point draws)) j.val) out.point
  rw [family]
  rfl

include source in
/-- Key coordinates and scalar crossing outputs have the same order. -/
theorem family_order :
    straddleFamilies host.load host.store = occupiedFamilies (portGeometry p.frame) := by
  let g := portGeometry p.frame
  have fit := matchesGeometry_of_families host (geometry := .ofPlaced p.frame) source.families
  rw [fit.load, fit.store]
  change straddleFamilies (g.occupied .load) (g.occupied .store) = occupiedFamilies g
  simp only [straddleFamilies, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases g.occupied .load <;> cases g.occupied .store <;> rfl

include source in
private theorem key_count :
    (straddleFamilies host.load host.store).length = host.registered.crossings.length := by
  rw [family_order source]
  have length := congrArg List.length source.layout.1
  rw [List.length_map] at length
  exact length.symm

include source in
private theorem family_at (i : ℕ) (hi : i < host.registered.crossings.length) :
    let fs := occupiedFamilies (portGeometry p.frame)
    let f := host.registered.crossings[i].family
    f ∈ fs ∧ fs.idxOf f = i ∧ fs.getD i .load = f := by
  intro fs f
  have order : host.registered.crossings.map (·.family) = fs := source.layout.1
  have bound : i < fs.length := by rw [← order, List.length_map]; exact hi
  have same : fs[i] = f := by
    simp only [← order, List.getElem_map, f]
  have unique : fs.Nodup :=
    List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
  rw [← same]
  exact ⟨List.getElem_mem bound, unique.idxOf_getElem _ bound,
    List.getD_eq_getElem _ _ bound⟩

private theorem find_member {B : OracleBundle} (xs : List (CrossingInput B))
    (unique : (xs.map fun c => c.crossing.family).Nodup) (c : CrossingInput B) (mem : c ∈ xs) :
    xs.find? (fun x => x.crossing.family == c.crossing.family) = some c := by
  induction xs with
  | nil => contradiction
  | cons x xs ih =>
    simp only [List.map_cons, List.nodup_cons] at unique
    rcases List.mem_cons.mp mem with same | tail
    · subst c
      simp
    · have miss : x.crossing.family ≠ c.crossing.family := fun eq =>
        unique.1 (List.mem_map.mpr ⟨c, tail, eq.symm⟩)
      simp [miss, ih unique.2 tail]

include source in
/-- Lookup at the zero vector selects the actual registration and the unscaled
report at that same position, including a lone store at position zero.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
theorem selected_index (out : host.Output) (i : ℕ) (hi : i < host.registered.crossings.length) :
    let g := host.registered.crossings[i]
    let weights := host.registered.crossingWeights (List.ofFn out.values)
    (host.crossingInputs out 0).find? (fun x => x.crossing.family == g.family) =
      some ⟨g, 0, weights.getD i 0, host.scalarAlpha out.linked.statement, host.bitPoint out⟩ := by
  intro g weights
  let scales := List.ofFn (0 : Fin host.families.crossingCount → F128)
  have length : weights.length = host.registered.crossings.length :=
    host.registered.crossingWeights_length out.values
  have count : scales.length = host.registered.crossings.length :=
    List.length_ofFn.trans host.registered.crossings_length.symm
  have paired : (scales.zip weights).length = host.registered.crossings.length := by
    rw [List.length_zip, count, length, min_self]
  have order : (host.crossingInputs out 0).map (fun c => c.crossing.family) =
      occupiedFamilies (portGeometry p.frame) := by
    have entries : (host.crossingInputs out 0).map (·.crossing) = host.registered.crossings := by
      simp only [JoinHost.crossingInputs, List.map_map]
      exact List.map_fst_zip paired.ge
    refine Eq.trans ?_ (show host.registered.crossings.map (·.family) =
      occupiedFamilies (portGeometry p.frame) from source.layout.1)
    simpa only [List.map_map, Function.comp_def] using
      congrArg (List.map (fun x : Join.CrossingGather o.bundle => x.family)) entries
  let c : CrossingInput o.bundle :=
    ⟨g, 0, weights.getD i 0, host.scalarAlpha out.linked.statement, host.bitPoint out⟩
  refine find_member (host.crossingInputs out 0) ?_ c ?_
  · rw [order]
    exact List.Nodup.filter _ (by decide : [StraddleFamily.load, StraddleFamily.store].Nodup)
  · have scale : scales[i]? = some 0 := by
      rw [List.getElem?_eq_getElem (hi.trans_eq count.symm)]
      simp [scales]
    have w : weights[i]? = some (weights.getD i 0) := by
      have lt := hi.trans_eq length.symm
      rw [List.getD_eq_getElem _ _ lt, List.getElem?_eq_getElem lt]
    have entry : host.registered.crossings[i]? = some g := List.getElem?_eq_getElem hi
    have hit : (host.registered.crossings.zip (scales.zip weights))[i]? =
        some (g, 0, weights.getD i 0) :=
      List.getElem?_zip_eq_some.mpr ⟨entry, List.getElem?_zip_eq_some.mpr ⟨scale, w⟩⟩
    exact List.mem_map.mpr ⟨_, List.mem_iff_getElem?.mpr ⟨i, hit⟩, rfl⟩

private theorem cast_weights {l s l' s' : Bool} (hl : l = l') (hs : s = s')
    (z : StraddleOpening l s) :
    List.ofFn (cast (congrArg₂ StraddleOpening hl hs) z).weights = List.ofFn z.weights := by
  subst l' s'
  rfl

private theorem lists_iff {xs ys : List F128} {n : ℕ} (hx : xs.length = n)
    (hy : ys.length = n) :
    xs = ys ↔ ∀ i, i < n → xs.getD i 0 = ys.getD i 0 := by
  constructor
  · intro eq i _
    rw [eq]
  · intro eq
    refine List.ext_getElem (hx.trans hy.symm) fun i hi hj => ?_
    rw [← List.getD_eq_getElem _ 0 hi, ← List.getD_eq_getElem _ 0 hj]
    exact eq i (hi.trans_eq hx)

private theorem selected_pair (route : Route source d) (decode : Decode source d)
    (i : ℕ) (hi : i < host.registered.crossings.length) :
    let batch := keyBatch host source.links
    let out := batch.joinOutput r
    let z := batch.crossing r
    let want := source.links.openingAt out.linked out.point d
    let g := host.registered.crossings[i]
    let weights := host.registered.crossingWeights (List.ofFn out.values)
    let honest := host.registered.crossingWeights
      (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out))
    let c : CrossingInput o.bundle :=
      ⟨g, 0, weights.getD i 0, host.scalarAlpha out.linked.statement, host.bitPoint out⟩
    reported source r g.family c = rowSums source r d g.family c ↔
      (List.ofFn z.weights).getD i 0 = (List.ofFn want.weights).getD i 0 ∧
      weights.getD i 0 = honest.getD i 0 := by
  intro batch out z want g weights honest c
  have mem : c.crossing ∈ host.registered.crossings := List.getElem_mem hi
  obtain ⟨_, index, family⟩ := family_at source i hi
  let j : Fin (straddleFamilies host.load host.store).length :=
    ⟨i, hi.trans_eq (key_count source).symm⟩
  have key : (rowSums source r d g.family c).1 = (List.ofFn want.weights).getD i 0 := by
    have bound : i < (List.ofFn want.weights).length := by rw [List.length_ofFn]; exact j.isLt
    rw [List.getD_eq_getElem _ _ bound, List.getElem_ofFn]
    exact key_weight_row source r d decode c mem j family
  have trace : (rowSums source r d g.family c).2 = honest.getD i 0 := by
    unfold honest
    rw [Join.Registered.crossingWeights_honest, List.getD_eq_getElem _ _ (by
      rw [List.length_map]; exact hi), List.getElem_map]
    exact trace_weight_row source r d route decode c mem rfl
  have report : (reported source r g.family c).1 = (List.ofFn z.weights).getD i 0 := by
    change (occupiedFamilies (portGeometry p.frame)).idxOf g.family = i at index
    let fit := matchesGeometry_of_families host (geometry := .ofPlaced p.frame) source.families
    change (List.ofFn (cast (congrArg₂ StraddleOpening fit.load fit.store) z).weights).getD
      ((occupiedFamilies (portGeometry p.frame)).idxOf g.family) 0 = _
    rw [cast_weights fit.load fit.store z, index]
  rw [Prod.ext_iff, key, trace, report]
  rfl

/-- Both separate equations are precisely the key weight vector and the
unscaled crossing suffix. Neither side requires truth of earlier providers. -/
theorem separate_iff (route : Route source d) (decode : Decode source d) :
    let batch := keyBatch host source.links
    let out := batch.joinOutput r
    (Separate source r d ↔
      (batch.crossing r).weights = (source.links.openingAt out.linked out.point d).weights ∧
      host.registered.crossingWeights (List.ofFn out.values) =
        host.registered.crossingWeights
          (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out))) := by
  intro batch out
  let n := host.registered.crossings.length
  have keys (z : StraddleOpening host.load host.store) :
      (List.ofFn z.weights).length = n := List.length_ofFn.trans (key_count source)
  have suffix : (host.registered.crossingWeights
      (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out))).length = n := by
    rw [Join.Registered.crossingWeights_honest, List.length_map]
  let z := batch.crossing r
  let want := source.links.openingAt out.linked out.point d
  have fields : z.weights = want.weights ↔
      List.ofFn z.weights = List.ofFn want.weights := List.ofFn_injective.eq_iff.symm
  rw [fields, lists_iff (keys z) (keys want),
    lists_iff (host.registered.crossingWeights_length out.values) suffix]
  constructor
  · intro separate
    have both (i : ℕ) (hi : i < n) :=
      (selected_pair source r d route decode i hi).mp
        (separate _ (List.mem_filter.mp (family_at source i hi).1).2 _
          (selected_index source out i hi))
    exact ⟨fun i hi => (both i hi).1, fun i hi => (both i hi).2⟩
  · rintro ⟨weights, traces⟩
    dsimp only [Separate]
    intro f active c selected
    have occupied : f ∈ occupiedFamilies (Geometry.ofPlaced p.frame).ports :=
      List.mem_filter.mpr ⟨by cases f <;> simp, active⟩
    rw [← source.layout.1] at occupied
    obtain ⟨g, mem, rfl⟩ := List.mem_map.mp occupied
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have found := selected_index source out i hi
    have same := Option.some.inj (selected.symm.trans found)
    subst c
    exact (selected_pair source r d route decode i hi).mpr ⟨weights i hi, traces i hi⟩

private theorem split_outputs (out : host.Output) (data : o.bundle.Data) :
    let reg := host.registered
    let off := ((reg.integer.toList ++ reg.products ++ reg.bigint.toList).map
      Join.Provider.outputCount).sum
    let A := List.ofFn out.values
    let H := reg.honestOutputs data (host.bitPoint out) (host.cyclePoint out)
    (∀ j, out.values j = H.getD j.val 0) ↔
      A.take off = H.take off ∧ reg.crossingWeights A = reg.crossingWeights H := by
  intro reg off A H
  have lenA : A.length = reg.outputCount := List.length_ofFn
  have lenH : H.length = reg.outputCount :=
    Join.providerOutputs_length reg.joinProviders data (host.bitPoint out) (host.cyclePoint out)
  have slice (xs : List F128) (len : xs.length = reg.outputCount) :
      reg.crossingWeights xs = xs.drop off := by
    change (xs.drop off).take reg.crossings.length = xs.drop off
    apply List.take_of_length_le
    rw [List.length_drop, len, reg.outputCount_crossings]
    exact le_of_eq (Nat.add_sub_cancel_left off reg.crossings.length)
  have values : (∀ j, out.values j = H.getD j.val 0) ↔ A = H := by
    rw [lists_iff lenA lenH]
    constructor
    · intro eq i hi
      unfold A
      rw [List.getD_eq_getElem _ _ (hi.trans_eq lenA.symm), List.getElem_ofFn]
      exact eq ⟨i, hi⟩
    · intro eq j
      have e := eq j.val j.isLt
      unfold A at e
      rw [List.getD_eq_getElem _ _ (j.isLt.trans_eq lenA.symm), List.getElem_ofFn] at e
      exact e
  rw [values, slice A lenA, slice H lenH]
  constructor
  · intro eq
    rw [eq]
    exact ⟨rfl, rfl⟩
  · rintro ⟨first, last⟩
    exact (List.take_append_drop off A).symm.trans
      ((congrArg₂ List.append first last).trans (List.take_append_drop off H))

/-- The joined member keeps all products and trailing reads before the scalar
crossings. In the port-only branch the entire output vector is empty. -/
theorem joined_values_iff (out : host.Output) (data : o.bundle.Data) :
    let reg := host.registered
    let off := ((reg.integer.toList ++ reg.products ++ reg.bigint.toList).map
      Join.Provider.outputCount).sum
    let A := List.ofFn out.values
    let H := reg.honestOutputs data (host.bitPoint out) (host.cyclePoint out)
    (reg.joins = true → ∀ j, out.values j = H.getD j.val 0) ↔
      (reg.joins = true → A.take off = H.take off) ∧
        reg.crossingWeights A = reg.crossingWeights H := by
  intro reg off A H
  by_cases joins : reg.joins = true
  · constructor
    · intro values
      obtain ⟨first, last⟩ := (split_outputs out data).mp (values joins)
      exact ⟨fun _ => first, last⟩
    · rintro ⟨first, last⟩ _
      exact (split_outputs out data).mpr ⟨first joins, last⟩
  · have empty : reg.joinProviders = [] := by
      simpa [Join.Registered.joins] using joins
    have count : reg.outputCount = 0 := by simp [Join.Registered.outputCount, empty]
    have values : ∀ j, out.values j = H.getD j.val 0 := by
      intro j
      exact False.elim (Nat.not_lt_zero _ (j.isLt.trans_eq count))
    exact ⟨fun _ => ⟨fun h => (joins h).elim, ((split_outputs out data).mp values).2⟩,
      fun _ _ => values⟩

private theorem opening_iff {l s : Bool} (z want : StraddleOpening l s) :
    z = want ↔ z.cells = want.cells ∧ z.weights = want.weights := by
  cases z
  cases want
  simp

/-- Recover the two individual openings from the pre-draw state, or split true
openings into that state. Earlier provider outputs are taken at the same bit
and cycle points. This makes no inference from a combined check at fixed scale.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem physical_openings_iff (route : Route source d) (decode : Decode source d) :
    let batch := keyBatch host source.links
    let out := batch.joinOutput r
    let z := batch.crossing r
    let want := source.links.openingAt out.linked out.point d
    let reg := host.registered
    let H := reg.honestOutputs d (host.bitPoint out) (host.cyclePoint out)
    let off := ((reg.integer.toList ++ reg.products ++ reg.bigint.toList).map
      Join.Provider.outputCount).sum
    ((reg.joins = true → ∀ j, out.values j = H.getD j.val 0) ∧ z = want) ↔
      (reg.joins = true → (List.ofFn out.values).take off = H.take off) ∧
        z.cells = want.cells ∧ Separate source r d := by
  intro batch out z want reg H off
  have joined := joined_values_iff out d
  have separate := separate_iff source r d route decode
  dsimp only at joined separate
  rw [joined, opening_iff z want, separate]
  exact ⟨fun ⟨⟨first, last⟩, cells, weights⟩ => ⟨first, cells, weights, last⟩,
    fun ⟨first, cells, weights, last⟩ => ⟨⟨first, last⟩, cells, weights⟩⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingWeight
