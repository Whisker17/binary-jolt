import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReportedShares
import BinaryJoltQed.Piop.Straddle.Proofs.Equations

/-!
# Honest crossing selections at one placed datum

The live word equations and the allocated store padding imply the value check
at every drawn point. Capacity determines which messages are sent. The two
zero residuals of each reservation follow the unchanged M prefix.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Verifier Verifier.Transcript Router.Cycles
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family ValueReads ValueHolds cycleValueWord trueFields)
open Router.Slots.Virtual (RoutedGather)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open private Placed.push_live from BinaryJoltQed.Piop.Composition.Proofs.Reduction.LiveRouting

variable {family : Family} {frame : PlacedHeader} {bundle : OracleBundle}
    {cycles : ℕ → Straddle.LinkCycle} {old : ℕ → BitVec 128} {w : Straddle.ValueWitness F128}

private theorem load_values {t : Straddle.Table .load} (reads : ValueReads t 0 cycles old w)
    (loads : ∀ g h j, t.census.unrank g = some (h, j) →
      cycleValueWord .load (cycles (t.row g).cycle) =
        Straddle.resultWord (Family.load.pair h) (old g)) :
    ValueHolds t 0 w := by
  intro g _
  cases hu : t.census.unrank g with
  | none =>
    intro i _
    simp [Straddle.ValueWitness.residual, Straddle.Table.valueShape, hu]
  | some p =>
    obtain ⟨h, j⟩ := p
    have live := (t.census.unrank_isSome_iff g).mp (by simp [hu])
    exact (Straddle.residual_load_iff (t.valueShape 0) w hu
      (cycleValueWord .load (cycles (t.row g).cycle)) (old g)
      (by rw [reads.pointer]; exact reads.sources g live) (reads.oldWords g live)).mpr
      (loads g h j hu)

private theorem store_values {t : Straddle.Table .store} (valid : t.Valid)
    (reads : ValueReads t 0 cycles old w)
    (stores : ∀ g h j, t.census.unrank g = some (h, j) → ∀ lane < 2, ∀ z < 64,
      t.deltaColumn F128 g (64 * lane + z) =
        Straddle.boolF ((Straddle.deltaWord (Family.store.pair h) (old g)
          (cycleValueWord .store (cycles (t.row g).cycle)) lane).getLsbD z))
    (padding : ∀ g, t.census.live ≤ g → g < t.ranks → ∀ i < 128, t.deltaColumn F128 g i = 0) :
    ValueHolds t 0 w := by
  intro g _
  cases hu : t.census.unrank g with
  | none =>
    by_cases stored : g < t.ranks
    · have inactive : t.census.live ≤ g := Nat.le_of_not_lt fun live => by
        have present := (t.census.unrank_isSome_iff g).mpr live
        simp [hu] at present
      refine (Straddle.residual_store_inactive_iff (t.valueShape 0) w hu stored).mpr ?_
      intro i hi
      exact (reads.committed rfl g stored i hi).trans (padding g inactive stored i hi)
    intro i _
    simp [Straddle.ValueWitness.residual, Straddle.Table.valueShape, hu, stored]
  | some p =>
    obtain ⟨h, j⟩ := p
    have live := (t.census.unrank_isSome_iff g).mp (by simp [hu])
    refine (Straddle.residual_store_iff (t.valueShape 0) valid w hu
      (cycleValueWord .store (cycles (t.row g).cycle)) (old g)
      (by rw [reads.pointer]; exact reads.sources g live) (reads.oldWords g live)).mpr ?_
    intro lane hl z hz
    have bit : 64 * lane + z < 128 := by omega
    exact (reads.committed rfl g (live.trans_le valid.1) _ bit).trans (stores g h j hu lane hl z hz)

private theorem zero_block (sel : Selection frame family) :
    sel.sample.toList.flatMap (fun _ => [(0 : F128), 0]) =
      if frame.ranks family != 0 then [0, 0] else [] := by
  change _ = if (portGeometry frame).occupied family then [(0 : F128), 0] else []
  rw [← sel.present]
  cases sel.sample <;> rfl

variable {admitted : Admitted} {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted) (data : bundle.Data)

private theorem select_honest (point : Point p.frame family) (coeff : Fin 3 → F128)
    (inside : ∀ g < (p.frame.census family).live,
      ((Placed.table p data family).row g).cycle < 2 ^ admitted.logT)
    (values : ValueHolds (Placed.table p data family) 0 (Placed.witness p prog data family)) :
    let s := Placed.sources p prog data
    let truth := trueFields admitted.logT (shape p.frame family) (Placed.witness p prog data family)
      (records point) (theta point)
    ∃ sel : Selection p.frame family, ∀ x ∈ sel.sample.toList,
      x.point = point ∧ x.coefficients = coeff ∧ x.message = honest p s family point data ∧
      x.sent = truth ∧ decode family x.message = some x.sent := by
  intro s truth
  by_cases occupied : (portGeometry p.frame).occupied family = true
  · have zero : Straddle.valuePoly (shape p.frame family) (Placed.witness p prog data family)
        (records point) (theta point) = 0 := by
      unfold Straddle.valuePoly
      refine Finset.sum_eq_zero fun g hg => Finset.sum_eq_zero fun i hi => ?_
      have bit : (Placed.witness p prog data family).residual (shape p.frame family) g i = 0 :=
        values g (Finset.mem_range.mp hg) i (Finset.mem_range.mp hi)
      rw [bit, mul_zero]
    have checked : decode family (honest p s family point data) = some truth :=
      honest_checked p s data point inside zero
    let sample : Sample p.frame family := ⟨point, honest p s family point data, truth, checked, coeff⟩
    refine ⟨⟨some sample, occupied.symm⟩, ?_⟩
    intro x hx
    change x ∈ [sample] at hx
    rw [List.mem_singleton.mp hx]
    exact ⟨rfl, rfl, rfl, rfl, checked⟩
  · refine ⟨⟨none, (Bool.eq_false_iff.mpr occupied).symm⟩, ?_⟩
    intro x hx
    exact (List.not_mem_nil hx).elim

/-- The trace push is the only part of the honest response that uses the route. -/
private theorem routed_message (route : Family → ℕ → ℕ)
    (live : ∀ g < (p.frame.census family).live,
      route family g = ((Placed.table p data family).row g).cycle)
    (point : Point p.frame family) :
    honest p (Placed.fixed p prog route) family point data =
      honest p (Placed.sources p prog data) family point data := by
  let v := shape p.frame family
  let u : Fin v.logRecords → F128 := records point
  let a := placedSources p (Placed.fixed p prog route) data family
  let b := Placed.witness p prog data family
  have push := Placed.push_live (v.table a) (v.table b) rfl live
    (VirtualOperands.Omega.eval (Straddle.tileWeights family v.census u (theta point) .trace))
  let response := trueFields admitted.logT v a u (theta point)
  have same : response = trueFields admitted.logT v b u (theta point) :=
    congrArg (fun weight : VirtualOperands.Weight F128 =>
      { response with
        trace := VirtualOperands.pair admitted.logT weight (a.sources family.valueSource) }) push
  exact congrArg (fun fields => encode fields family) same

/-- The fourth field reads precisely the live increment sum when the unused
allocated ranks are clear. The rest of the Boolean cube has no delta read. -/
private theorem live_increment (point : Point p.frame .store)
    (padding : ∀ g, (p.frame.census .store).live ≤ g → g < p.frame.ranks .store →
      ∀ i < 128, (Placed.table p data .store).deltaColumn F128 g i = 0) :
    honest p (Placed.sources p prog data) .store point data ⟨3, by decide⟩ =
      ∑ g ∈ Finset.range (p.frame.census .store).live, ∑ i ∈ Finset.range 128,
        cubeWeight (records point) g * cubeWeight (theta point) i *
          (Placed.table p data .store).deltaColumn F128 g i := by
  let w := Placed.witness p prog data .store
  have read := (Placed.reads p prog data .store).committed rfl
  change [(VirtualOperands.deltaRead 0 (p.frame.ranks .store)
    (cubeWeight (records point)) (theta point)).eval w.committed].sum = _
  simp only [List.sum_singleton, VirtualOperands.TensorRead.eval, VirtualOperands.deltaRead]
  rw [← Finset.sum_subset (Finset.range_mono (p.frame.census_live_le_ranks .store))]
  · refine Finset.sum_congr rfl fun g hg => Finset.sum_congr rfl fun i hi => ?_
    have stored := (Finset.mem_range.mp hg).trans_le (p.frame.census_live_le_ranks .store)
    exact congrArg (fun bit => cubeWeight (records point) g * cubeWeight (theta point) i * bit)
      (read g stored i (Finset.mem_range.mp hi))
  · intro g hg outside
    have inactive : (p.frame.census .store).live ≤ g :=
      Nat.le_of_not_lt fun h => outside (Finset.mem_range.mpr h)
    have stored := Finset.mem_range.mp hg
    refine Finset.sum_eq_zero fun i hi => ?_
    have zero : w.committed 0 g i = 0 :=
      (read g stored i (Finset.mem_range.mp hi)).trans
        (padding g inactive stored i (Finset.mem_range.mp hi))
    rw [zero, mul_zero]

/-- Construct both checked selections from the decoded word equations at one
datum. Each positive capacity contributes a trace and a RAM gather, even at
zero live count. A fixed route need agree only where the trace is read.
The binary-cell condition is needed only to interpret the placed tensor.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::fold_tiles`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem honest_selections (first : Earlier p.frame bundle admitted.logT)
    (points : (f : Family) → Point p.frame f) (coeff : Family → Fin 3 → F128)
    (inside : ∀ f, ∀ g < (p.frame.census f).live,
      ((Placed.table p data f).row g).cycle < 2 ^ admitted.logT)
    (loads : ∀ g h j, (p.frame.census .load).unrank g = some (h, j) →
      cycleValueWord .load (Placed.cycle p prog data ((Placed.table p data .load).row g).cycle) =
        Straddle.resultWord (Family.load.pair h) (Placed.oldPair p prog data .load g))
    (stores : ∀ g h j, (p.frame.census .store).unrank g = some (h, j) → ∀ lane < 2, ∀ z < 64,
      (Placed.table p data .store).deltaColumn F128 g (64 * lane + z) =
        Straddle.boolF ((Straddle.deltaWord (Family.store.pair h) (Placed.oldPair p prog data .store g)
          (cycleValueWord .store (Placed.cycle p prog data ((Placed.table p data .store).row g).cycle))
          lane).getLsbD z))
    (padding : ∀ g, (p.frame.census .store).live ≤ g → g < p.frame.ranks .store →
      ∀ i < 128, (Placed.table p data .store).deltaColumn F128 g i = 0) :
    let s := Placed.sources p prog data
    let chosen := fun (f : Family) (sel : Selection p.frame f) =>
      ∀ x ∈ sel.sample.toList, x.point = points f ∧ x.coefficients = coeff f ∧
        x.message = honest p s f (points f) data ∧
        x.sent = trueFields admitted.logT (shape p.frame f) (Placed.witness p prog data f)
          (records (points f)) (theta (points f)) ∧ decode f x.message = some x.sent
    let residual := fun g : RoutedGather bundle => g.residual admitted.logT data
    let zeros := fun f : Family => if p.frame.ranks f != 0 then [(0 : F128), 0] else []
    let expected := (first.provider.toList.flatMap Join.Provider.gathers).map residual ++
      (zeros .load ++ zeros .store)
    ∃ xs : Selections p.frame,
      chosen .load xs.load ∧ chosen .store xs.store ∧
      (register first s xs).gathers.map residual = expected ∧
      (∀ route : Family → ℕ → ℕ, (∀ f, ∀ g < (p.frame.census f).live,
        route f g = ((Placed.table p data f).row g).cycle) →
        (∀ f, honest p (Placed.fixed p prog route) f (points f) data =
          honest p s f (points f) data) ∧
        (register first (Placed.fixed p prog route) xs).gathers.map residual = expected) ∧
      (∀ x ∈ xs.store.sample.toList,
        let fourth := x.message ⟨3, by decide⟩
        let inc : Increment := ⟨cubeWeight (records x.point), theta x.point, fourth⟩
        let claim := tensor p (Packet.deltaClaim (.ofPlaced p.frame) inc)
        x.sent.delta = some fourth ∧
        fourth = (∑ g ∈ Finset.range (p.frame.census .store).live, ∑ i ∈ Finset.range 128,
          cubeWeight (records x.point) g * cubeWeight (theta x.point) i *
            (Placed.table p data .store).deltaColumn F128 g i) ∧
        ((p.frame.census .store).live = 0 → fourth = 0) ∧
        ((∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) →
          fourth = ∑ i, ∑ j, claim.weight i j * view.cells data i j)) := by
  intro s chosen residual zeros expected
  obtain ⟨load, hl⟩ := select_honest (family := .load) p prog data (points .load) (coeff .load)
    (inside .load) (load_values (Placed.reads p prog data .load) loads)
  have valid : (Placed.table p data .store).Valid :=
    ⟨p.frame.census_live_le_ranks .store, p.frame.ranks_le_pow .store⟩
  obtain ⟨store, hs⟩ := select_honest (family := .store) p prog data (points .store) (coeff .store)
    (inside .store) (store_values valid (Placed.reads p prog data .store) stores padding)
  let xs : Selections p.frame := ⟨load, store⟩
  have message (f : Family) (sel : Selection p.frame f) (ok : chosen f sel)
      (x : Sample p.frame f) (hx : x ∈ sel.sample.toList) :
      x.message = honest p s f x.point data := by
    rw [(ok x hx).1]
    exact (ok x hx).2.2.1
  have gathers := reported_gathers p prog data first xs
  have tail := gathers.2.2 (message .load load hl) (message .store store hs)
  rw [zero_block xs.load, zero_block xs.store] at tail
  refine ⟨xs, hl, hs, gathers.1.trans tail, ?_, ?_⟩
  · intro route live
    exact ⟨fun f => routed_message (family := f) p prog data route (live f) (points f),
      (gathers.2.1 route live).trans tail⟩
  intro x hx fourth inc claim
  have msg := message .store store hs x hx
  have fourth_eq : fourth = honest p s .store x.point data ⟨3, by decide⟩ :=
    congrArg (fun m : Message .store => m ⟨3, by decide⟩) msg
  have sum := fourth_eq.trans (live_increment p prog data x.point padding)
  refine ⟨?_, sum, ?_,
    fun binary => fourth_eq.trans (Placed.store_tensor p s data x.point fourth binary)⟩
  · have delta := ((reported_shares p prog data x).2.2.2 msg).2.2
    exact delta.trans (congrArg some fourth_eq.symm)
  · intro idle
    rw [sum, idle, Finset.range_zero, Finset.sum_empty]

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
