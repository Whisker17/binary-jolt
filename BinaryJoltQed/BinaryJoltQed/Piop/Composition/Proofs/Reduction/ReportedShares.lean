import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveGathers
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreTensorPadding

/-!
# Crossing gather residuals at a placed witness

The trace pushes to cycles, while the two old words stay on live ranks.
The increment uses the full store allocation and has no gather coefficient.
All three comparisons use the same commitment and the original checked fields.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueFields tileWeights trueFields)
open VirtualOperands (Omega RecordTable pair pair_smul)
open Router.Slots.Virtual (RoutedGather liveWeight)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open BinaryJoltQed.Constraints.Run (MRecord RecordsRepresentable)
open BinaryJoltQed.Rv64i (StraddleRecord)

variable {bundle : OracleBundle} {frame : PlacedHeader} {family : Family}

/-- The live mask removes only zero tile weights, even at zero live count. -/
private theorem lane_pair (v : Straddle.ValueShape family) (valid : v.Valid)
    (w : Straddle.ValueWitness F128) (u : Fin v.logRecords → F128)
    (θ : Fin family.valueBits → F128) (k : Straddle.Component) (lane : ℕ) (a : F128) :
    pair v.logRecords
      (liveWeight (v.table w) (fun g b => a * Omega.eval (tileWeights family v.census u θ k) g b))
      (fun g => w.oldWords g lane) =
    a * Straddle.ramValue v w lane (tileWeights family v.census u θ k) := by
  simp only [pair, Straddle.ramValue, Finset.mul_sum]
  refine Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun b hb => ?_
  let z := Omega.eval (tileWeights family v.census u θ k) g b
  have mask : (if g < v.census.live then a * z else 0) = a * z := by
    by_cases live : g < v.census.live
    · exact ite_eq_left live
    have absent : v.census.unrank g = none := by
      cases hu : v.census.unrank g with
      | none => rfl
      | some p => exact (live ((v.census.unrank_isSome_iff g).mp (by simp [hu]))).elim
    trans (0 : F128)
    · exact ite_eq_right live
    unfold z
    rw [Straddle.tileWeights_eval (family := family) v.census (valid.1.trans valid.2) u θ k
      (Finset.mem_range.mp hb), absent]
    exact (mul_zero a).symm
  exact (congrArg (fun t : F128 => t * w.oldWords g lane b) mask).trans
    (mul_assoc a z (w.oldWords g lane b))

private theorem paired (logT : ℕ) (c : Join.CrossingGather bundle) (data : bundle.Data)
    (committed : VirtualOperands.Committed F128) :
    let w := registeredWitness c data committed
    let truth := trueFields logT c.shape w c.recordPoint c.theta
    let δ := c.sent.discrepancy truth
    c.gather.residual logT data = c.coefficients 0 * δ 0 ∧
    c.ram.residual logT data = c.coefficients 1 * δ 1 + c.coefficients 2 * δ 2 := by
  intro w truth δ
  let ω := tileWeights c.family c.shape.census c.recordPoint c.theta
  constructor
  · change [pair logT (c.table.push (fun g b => c.coefficients 0 * Omega.eval (ω .trace) g b))
      (c.source data)].sum - c.coefficients 0 * c.sent.trace =
        c.coefficients 0 * (truth.trace - c.sent.trace)
    rewrite [List.sum_singleton, RecordTable.push_smul, pair_smul, mul_sub]
    rfl
  · have lane := lane_pair c.shape c.valid w c.recordPoint c.theta
    change [pair c.shape.logRecords (liveWeight (c.shape.table w)
        (fun g b => c.coefficients 1 * Omega.eval (ω .low) g b)) (fun g => w.oldWords g 0),
      pair c.shape.logRecords (liveWeight (c.shape.table w)
        (fun g b => c.coefficients 2 * Omega.eval (ω .high) g b)) (fun g => w.oldWords g 1)].sum -
      (c.coefficients 1 * c.sent.low + c.coefficients 2 * c.sent.high) =
      c.coefficients 1 * (truth.low - c.sent.low) + c.coefficients 2 * (truth.high - c.sent.high)
    rewrite [List.sum_cons, List.sum_singleton, lane .low 0 (c.coefficients 1),
      lane .high 1 (c.coefficients 2), add_sub_add_comm, mul_sub, mul_sub]
    rfl

private theorem idle_pair (logT : ℕ) (c : Join.CrossingGather bundle) (data : bundle.Data)
    (idle : c.table.live = 0) :
    c.gather.residual logT data = -c.gather.value ∧ c.ram.residual logT data = -c.ram.value := by
  constructor
  · change [pair logT (c.table.push c.weight) (c.source data)].sum - c.gather.value = _
    simp [pair, RecordTable.push, idle]
  · let old := c.ramSources.old data (Ports.PortId.ofStraddle c.family).familyIndex
    change [pair c.table.logRecords (liveWeight c.table (c.laneWeight 0)) (old 0),
      pair c.table.logRecords (liveWeight c.table (c.laneWeight 1)) (old 1)].sum - c.ram.value = _
    simp [pair, liveWeight, idle]

/-- A checked encoding determines the fields even without a separate polynomial hypothesis. -/
private theorem checked_encoding (v sent : ValueFields F128)
    (delta : v.delta.isSome = decide (family = .store))
    (h : decode family (encode v family) = some sent) : sent = v := by
  obtain ⟨t, l, r, d⟩ := v
  cases family <;> cases d <;> simp at delta
  · simp only [decode, encode, arity, List.ofFn_succ, List.ofFn_zero] at h
    change Straddle.readValues .load [t, l, r] = some sent at h
    simp only [Straddle.readValues] at h
    split at h
    · exact (Option.some.inj h).symm
    · contradiction
  · rename_i inc
    simp only [decode, encode, arity, List.ofFn_succ, List.ofFn_zero] at h
    change Straddle.readValues .store [t, l, r, inc] = some sent at h
    simp only [Straddle.readValues] at h
    split at h
    · exact (Option.some.inj h).symm
    · contradiction

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted) (data : bundle.Data)

/-- The two residuals use independent coefficients, including zero. An idle
family still charges the reported shares. A checked honest message cancels
each gather separately and reports the correct optional increment.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem reported_shares (x : Sample p.frame family) :
    let s := Placed.sources p prog data
    let c := x.gather s
    let truth := trueFields admitted.logT (shape p.frame family) (Placed.witness p prog data family)
      (records x.point) (theta x.point)
    let δ := x.sent.discrepancy truth
    c.gather.residual admitted.logT data = x.coefficients 0 * δ 0 ∧
    c.ram.residual admitted.logT data = x.coefficients 1 * δ 1 + x.coefficients 2 * δ 2 ∧
    ((p.frame.census family).live = 0 →
      c.gather.residual admitted.logT data = -c.gather.value ∧
      c.ram.residual admitted.logT data = -c.ram.value) ∧
    (x.message = honest p s family x.point data →
      c.gather.residual admitted.logT data = 0 ∧ c.ram.residual admitted.logT data = 0 ∧
      x.sent.delta = truth.delta) := by
  intro s c truth δ
  have h : c.gather.residual admitted.logT data = x.coefficients 0 * δ 0 ∧
      c.ram.residual admitted.logT data = x.coefficients 1 * δ 1 + x.coefficients 2 * δ 2 :=
    paired admitted.logT c data (Placed.witness p prog data family).committed
  refine ⟨h.1, h.2, idle_pair admitted.logT c data, ?_⟩
  intro msg
  have checked := x.checked
  rw [msg] at checked
  have same : x.sent = truth := checked_encoding (family := family) truth x.sent
    (Straddle.trueFields_delta admitted.logT (shape p.frame family) (Placed.witness p prog data family)
      (records x.point) (theta x.point)) checked
  have ht : δ 0 = 0 := sub_eq_zero.mpr (congrArg ValueFields.trace same.symm)
  have hl : δ 1 = 0 := sub_eq_zero.mpr (congrArg ValueFields.low same.symm)
  have hh : δ 2 = 0 := sub_eq_zero.mpr (congrArg ValueFields.high same.symm)
  refine ⟨?_, ?_, congrArg ValueFields.delta same⟩
  · rw [h.1, ht, mul_zero]
  · rw [h.2, hl, hh, mul_zero, mul_zero, add_zero]

/-- The fourth field targets the unscaled tensor. Only the reduction to an
empty live sum uses the placement and padding hypotheses.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::fold_tiles` -/
theorem reported_increment (x : Sample p.frame .store)
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) :
    let s := Placed.sources p prog data
    let truth := trueFields admitted.logT (shape p.frame .store) (Placed.witness p prog data .store)
      (records x.point) (theta x.point)
    let inc : Increment := ⟨cubeWeight (records x.point), theta x.point, x.sent.delta.getD 0⟩
    let claim := tensor p (Packet.deltaClaim (.ofPlaced p.frame) inc)
    let evaluated := ∑ i, ∑ j, claim.weight i j * view.cells data i j
    (x.gather s).sent.delta = some claim.value ∧
    evaluated - claim.value = truth.delta.getD 0 - x.sent.delta.getD 0 ∧
    (x.message = honest p s .store x.point data → evaluated - claim.value = 0) ∧
    (∀ (native : Fin (2 ^ p.frame.logT) → Fin 256 → Bool)
        (straddle : List StraddleRecord) (integer : List MRecord),
      p.witness data = p.frame.placeRecords native straddle integer →
      RecordsRepresentable (2 ^ p.frame.logT) (2 ^ p.frame.logKRam) straddle integer →
      Straddle.CountsMatch .store (p.frame.census .store) (Straddle.familyRecords .store straddle) →
      (p.frame.census .store).live = 0 → evaluated - claim.value = -claim.value) := by
  intro s truth inc claim evaluated
  have opened : evaluated = truth.delta.getD 0 :=
    (Placed.store_tensor p s data x.point inc.target binary).symm
  refine ⟨?_, congrArg (fun a => a - claim.value) opened, ?_, ?_⟩
  · have present : x.sent.delta.isSome = true := (x.shares s).2.2.2
    obtain ⟨d, hd⟩ := Option.isSome_iff_exists.mp present
    change x.sent.delta = some (x.sent.delta.getD 0)
    simp only [hd, Option.getD_some]
  · intro msg
    have same : x.sent.delta = truth.delta :=
      ((reported_shares p prog data x).2.2.2 msg).2.2
    change evaluated - x.sent.delta.getD 0 = 0
    rw [opened, same, sub_self]
  · intro native straddle integer packed rep counts idle
    have zero : evaluated = 0 := ((Placed.store_tensor_live p s data x.point inc.target
      native straddle integer binary packed rep counts).2.2 idle).2
    rw [zero, zero_sub]

private theorem ordered_pairs {logT : ℕ} (first : Earlier frame bundle logT)
    (s : Sources bundle) (xs : Selections frame) (f : RoutedGather bundle → F128)
    (block : (kind : Family) → Sample frame kind → List F128)
    (each : ∀ kind (x : Sample frame kind), [f (x.gather s).gather, f (x.gather s).ram] =
      block kind x) :
    (register first s xs).gathers.map f =
      (first.provider.toList.flatMap Join.Provider.gathers).map f ++
        (xs.load.sample.toList.flatMap (block .load) ++
         xs.store.sample.toList.flatMap (block .store)) := by
  let products := fun c : Join.CrossingGather bundle => [c.gather, c.ram]
  have entry {kind : Family} (sel : Selection frame kind) :
      ((sel.entry s).toList.flatMap products).map f = sel.sample.toList.flatMap (block kind) := by
    unfold Selection.entry
    cases sel.sample with
    | none => rfl
    | some x =>
      change [f (x.gather s).gather, f (x.gather s).ram] = block kind x ++ []
      rw [List.append_nil, each]
  rw [gather_order, List.map_append]
  refine congrArg (fun ys => (first.provider.toList.flatMap Join.Provider.gathers).map f ++ ys) ?_
  change (((xs.load.entry s).toList ++ (xs.store.entry s).toList).flatMap products).map f = _
  rw [List.flatMap_append, List.map_append, entry xs.load, entry xs.store]

/-- M retains its full residual prefix. Each selected family contributes its
trace and RAM discrepancies in order, also on a fixed route agreeing only on
live ranks. The route condition transfers residuals at this datum alone.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem reported_gathers (first : Earlier p.frame bundle admitted.logT) (xs : Selections p.frame) :
    let s := Placed.sources p prog data
    let f := fun g : RoutedGather bundle => g.residual admitted.logT data
    let block := fun (kind : Family) (x : Sample p.frame kind) =>
      let truth := trueFields admitted.logT (shape p.frame kind) (Placed.witness p prog data kind)
        (records x.point) (theta x.point)
      let δ := x.sent.discrepancy truth
      [x.coefficients 0 * δ 0, x.coefficients 1 * δ 1 + x.coefficients 2 * δ 2]
    let expected := (first.provider.toList.flatMap Join.Provider.gathers).map f ++
      (xs.load.sample.toList.flatMap (block .load) ++ xs.store.sample.toList.flatMap (block .store))
    (register first s xs).gathers.map f = expected ∧
    (∀ route : Family → ℕ → ℕ, (∀ kind, ∀ i < (p.frame.census kind).live,
      route kind i = ((Placed.table p data kind).row i).cycle) →
      (register first (Placed.fixed p prog route) xs).gathers.map f = expected) ∧
    ((∀ x ∈ xs.load.sample.toList, x.message = honest p s .load x.point data) →
      (∀ x ∈ xs.store.sample.toList, x.message = honest p s .store x.point data) →
      expected = (first.provider.toList.flatMap Join.Provider.gathers).map f ++
        (xs.load.sample.toList.flatMap (fun _ => [0, 0]) ++
         xs.store.sample.toList.flatMap (fun _ => [0, 0]))) := by
  intro s f block expected
  have actual : (register first s xs).gathers.map f = expected := by
    refine ordered_pairs first s xs f block ?_
    intro kind x
    have h := reported_shares p prog data x
    exact congrArg₂ (fun a b : F128 => [a, b]) h.1 h.2.1
  refine ⟨actual, fun route live =>
    (realize_live p prog first xs route data live).2.2.1.trans actual, ?_⟩
  intro load store
  have zeros (kind : Family) (x : Sample p.frame kind)
      (msg : x.message = honest p s kind x.point data) : block kind x = [0, 0] := by
    have h := reported_shares p prog data x
    have z := h.2.2.2 msg
    exact congrArg₂ (fun a b : F128 => [a, b]) (h.1.symm.trans z.1) (h.2.1.symm.trans z.2.1)
  unfold expected
  refine congrArg (fun ys => (first.provider.toList.flatMap Join.Provider.gathers).map f ++ ys) ?_
  refine congrArg₂ (fun a b : List F128 => a ++ b) ?_ ?_
  · exact List.flatMap_congr fun x hx => zeros .load x (load x hx)
  · exact List.flatMap_congr fun x hx => zeros .store x (store x hx)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
