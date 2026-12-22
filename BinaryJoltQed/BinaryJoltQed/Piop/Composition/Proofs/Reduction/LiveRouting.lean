import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes

/-!
# Live routing of a crossing after M coverage

Only live ranks contribute to the trace push. The RAM weights already index those
ranks directly. For a placement of representable records with matching counts,
the remaining route condition says exactly that the selected pointer at a tile
rank is the cycle of the record arranged there.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open Reduce.Ports.Epoch1
open Router.Slots.Virtual (liveWeight)
open VirtualOperands (RecordTable Weight pair)
open BinaryJoltQed.Constraints.Run (MRecord RecordsRepresentable)
open BinaryJoltQed.Rv64i (StraddleRecord)
open private entry_sample from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes

variable {bundle : OracleBundle}

private theorem registered_route {frame : PlacedHeader} {logT : ℕ}
    (first : Earlier frame bundle logT) (s : Sources bundle) (samples : Selections frame)
    {c : Join.CrossingGather bundle} (mem : c ∈ (register first s samples).crossings) :
    c.table.live = (frame.census c.family).live ∧ c.table.pointer = s.pointer c.family := by
  change c ∈ (samples.load.entry s).toList ++ (samples.store.entry s).toList at mem
  have sample : ∃ (f : Family) (x : Sample frame f), c = x.gather s := by
    rcases List.mem_append.mp mem with h | h
    · exact entry_sample samples.load s h
    · exact entry_sample samples.store s h
  obtain ⟨f, x, rfl⟩ := sample
  exact ⟨rfl, rfl⟩

private theorem push_live (a b : RecordTable) (size : a.live = b.live)
    (agree : ∀ i < b.live, a.pointer i = b.pointer i) (w : Weight F128) :
    a.push w = b.push w := by
  funext j bit
  unfold RecordTable.push
  rw [size]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [agree i (Finset.mem_range.mp hi)]

private theorem pair_live (t : RecordTable) (fits : t.live ≤ 2 ^ t.logRecords)
    (w s : Weight F128) :
    pair t.logRecords (liveWeight t w) s =
      ∑ i ∈ Finset.range t.live, ∑ b ∈ Finset.range 64, w i b * s i b := by
  unfold pair
  rw [← Finset.sum_subset (Finset.range_mono fits)]
  · refine Finset.sum_congr rfl fun i hi => ?_
    simp only [liveWeight, ite_eq_left (Finset.mem_range.mp hi)]
  · intro i _ outside
    simp [liveWeight, show ¬i < t.live by simpa using outside]

private theorem arranged_route_iff (frame : PlacedHeader) (family : Family) (route : ℕ → ℕ)
    (native : Fin (2 ^ frame.logT) → Fin 256 → Bool)
    (straddle : List StraddleRecord) (integer : List MRecord)
    (rep : RecordsRepresentable (2 ^ frame.logT) (2 ^ frame.logKRam) straddle integer)
    (counts : Straddle.CountsMatch family (frame.census family)
      (Straddle.familyRecords family straddle)) :
    (∀ i < (frame.census family).live,
      route i = (frame.decodeRow (frame.placeRecords native straddle integer) family i).cycle) ↔
    ∀ i r, Straddle.arrange family (frame.census family)
      (Straddle.familyRecords family straddle) i = some r → route i = r.cycle := by
  have decoded (i : ℕ) (r : StraddleRecord)
      (found : Straddle.arrange family (frame.census family)
        (Straddle.familyRecords family straddle) i = some r) :
      (frame.decodeRow (frame.placeRecords native straddle integer) family i).cycle = r.cycle := by
    have live := (Straddle.arrange_isSome_iff counts i).mp (Option.isSome_iff_exists.mpr ⟨r, found⟩)
    have row := frame.decodeRow_live native straddle integer rep family live
    unfold Spec.Epoch1.PlacedHeader.honestRow Straddle.honestRow at row
    rw [found] at row
    exact congrArg Straddle.Projected.cycle row
  constructor
  · intro agree i r found
    have live := (Straddle.arrange_isSome_iff counts i).mp (Option.isSome_iff_exists.mpr ⟨r, found⟩)
    exact (agree i live).trans (decoded i r found)
  · intro routed i live
    obtain ⟨r, found⟩ := Option.isSome_iff_exists.mp ((Straddle.arrange_isSome_iff counts i).mpr live)
    exact (routed i r found).trans (decoded i r found).symm

variable {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}

/-- Each selected RAM lane contributes its live sum. Agreement on the live prefix
suffices for every trace weight, including the registered gather's weight. A reserved
family with no live rows contributes three zeros for every fixed route.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem selected_m_live_routing (front : IntegerLayout placed) (pointer : ℕ → ℕ)
    (route : Family → ℕ → ℕ) (coverage : Coverage bridge) (samples : Selections placed.frame)
    (parts : CycleParts (cycleOracles bridge) placed.frame
      (register (fromM front pointer coverage) (fixed placed bridge.bytecode route) samples).gathers)
    (after : (cycleHost (oracles := cycleOracles bridge) (fromM front pointer coverage)
      (fixed placed bridge.bytecode route) samples parts).AfterBatch)
    {family : Family} {input : JoinHost.CrossingInput bundle}
    (selected : Crossings.fromRouter after family = some input)
    (data : bundle.Data)
    (checks : ∀ (u : Reduce.Ports.Epoch1.Input (.ofPlaced placed.frame))
        (params : Parameters (.ofPlaced placed.frame) family),
      (oneHotMember (.ofPlaced placed.frame) family u params).sum
        (placedRows placed.frame (placed.bit data)) = 0) :
    let c := input.crossing
    let t := table placed data c.family
    let cycles := cycle placed bridge.bytecode data
    let old := oldPair placed bridge.bytecode data c.family
    let agree := ∀ i < t.census.live, route c.family i = (t.row i).cycle
    let traceSum := ∑ i ∈ Finset.range t.census.live, ∑ b ∈ Finset.range 64,
      c.weight i b * Straddle.wordBits (F := F128)
        (Straddle.cycleValueWord c.family (cycles (t.row i).cycle)) b
    let laneSum := fun k : Fin 2 => ∑ i ∈ Finset.range t.census.live, ∑ b ∈ Finset.range 64,
      c.laneWeight k i b * Straddle.pairBits (F := F128) (old i) k.val b
    let routedTrace := c.gather.products.map (fun p => p.pairing bridge.logT data)
    let routedRam := c.ram.products.map (fun p => p.pairing bridge.logT data)
    routedRam = [laneSum 0, laneSum 1] ∧
    (agree → (∀ w : Weight F128, c.table.push w = t.records.push w) ∧ routedTrace = [traceSum]) ∧
    (t.census.live = 0 → routedTrace = [0] ∧ routedRam = [0, 0]) ∧
    (∀ (native : Fin (2 ^ placed.frame.logT) → Fin 256 → Bool)
        (straddle : List StraddleRecord) (integer : List MRecord),
      placed.witness data = placed.frame.placeRecords native straddle integer →
      RecordsRepresentable (2 ^ placed.frame.logT) (2 ^ placed.frame.logKRam) straddle integer →
      Straddle.CountsMatch c.family t.census (Straddle.familyRecords c.family straddle) →
      (agree ↔ ∀ i r, Straddle.arrange c.family t.census
        (Straddle.familyRecords c.family straddle) i = some r → route c.family i = r.cycle)) := by
  intro c t cycles old agree traceSum laneSum routedTrace routedRam
  let first := fromM front pointer coverage
  let s := fixed placed bridge.bytecode route
  let host := cycleHost (oracles := cycleOracles bridge) first s samples parts
  have mem := (registered_of_selected (host := host) (after := after) selected).1
  obtain ⟨size, routed⟩ := registered_route first s samples (c := c) mem
  obtain ⟨_, _, _, _, ramPairs, tracePair⟩ :=
    selected_m_reads front pointer route coverage samples parts after selected data checks
  have fits : t.records.live ≤ 2 ^ t.records.logRecords :=
    (placed.frame.census_live_le_ranks c.family).trans (placed.frame.ranks_le_pow c.family)
  have lanes : routedRam = [laneSum 0, laneSum 1] := by
    exact ramPairs.trans (congrArg₂ (fun a b : F128 => [a, b])
      (pair_live t.records fits (c.laneWeight 0) (fun i => Straddle.pairBits (old i) 0))
      (pair_live t.records fits (c.laneWeight 1) (fun i => Straddle.pairBits (old i) 1)))
  have aligned (h : agree) :
      (∀ w : Weight F128, c.table.push w = t.records.push w) ∧ routedTrace = [traceSum] := by
    have push := push_live c.table t.records size (by
      intro i hi
      rw [routed]
      exact h i hi)
    have zero : pair bridge.logT (c.table.push c.weight - t.records.push c.weight)
        (c.source data) = 0 := by
      rw [push, sub_self]
      simp [pair]
    exact ⟨push, tracePair.trans (congrArg (fun z => [z])
      ((congrArg (traceSum + ·) zero).trans (add_zero traceSum)))⟩
  refine ⟨lanes, aligned, ?_, ?_⟩
  · intro empty
    have vacuous : agree := by
      intro i hi
      rw [empty] at hi
      exact (Nat.not_lt_zero i hi).elim
    rw [(aligned vacuous).2, lanes]
    simp [traceSum, laneSum, empty]
  · intro native straddle integer packed rep counts
    change (∀ i < (placed.frame.census c.family).live, route c.family i =
      (placed.frame.decodeRow (placed.witness data) c.family i).cycle) ↔ _
    rw [packed]
    exact arranged_route_iff placed.frame c.family (route c.family) native straddle integer rep counts

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed
