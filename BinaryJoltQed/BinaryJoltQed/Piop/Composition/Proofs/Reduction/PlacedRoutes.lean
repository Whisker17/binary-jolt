import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistrationPlaced
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Claim

/-!
# Crossing products selected after M coverage

The two RAM products stay on the live ranks. The trace product pushes to cycles.
We separate its evaluation along the checked indicators from the contribution of
the difference between the registered and decoded pushes. The latter need not
vanish just because the committed pointers pass their mirror checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open Reduce.Ports (Vertex vertexIndex mirror_digits_iff)
open Reduce.Ports.Epoch1
open Router.Slots.Virtual (liveWeight)
open VirtualOperands (RecordTable Weight pair)
open private read_placed_pointer from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.PlacedDecoding

variable {bundle : OracleBundle}

private theorem checked_inside (frame : PlacedHeader) (bits : PlacedBits frame) (family : Family)
    (checks : ∀ (input : Reduce.Ports.Epoch1.Input (.ofPlaced frame))
        (params : Parameters (.ofPlaced frame) family),
      (oneHotMember (.ofPlaced frame) family input params).sum (placedRows frame bits) = 0) :
    let t := frame.decodeTable (placedSheets frame bits) family
    ∀ i < t.records.live, t.records.pointer i < 2 ^ frame.logT := by
  intro t i live
  let m := (Geometry.ofPlaced frame).recordBits family
  have bound : i < 2 ^ m := lt_of_lt_of_le live
    ((frame.census_live_le_ranks family).trans (frame.ranks_le_pow family))
  let g : Vertex m := finFunctionFinEquiv.symm ⟨i, bound⟩
  have index : vertexIndex g = i :=
    congrArg Fin.val (finFunctionFinEquiv.apply_symm_apply (⟨i, bound⟩ : Fin (2 ^ m)))
  have hot := (oneHot_zero_iff (.ofPlaced frame) family (placedRows frame bits)).mp checks g
  obtain ⟨x, hx, encoded⟩ := (mirror_digits_iff (bits := frame.logT)
    (placedRows frame bits family g).cycleAux).mp hot.1
  have decoded : t.records.pointer (vertexIndex g) = x :=
    read_placed_pointer frame.logT x
      (fun d => frame.readRecord (placedSheets frame bits)
        (.crossing (.cycle family (vertexIndex g) d))) hx encoded
  rw [index] at decoded
  rw [decoded]
  exact hx

private theorem trace_pairing (logT : ℕ) (registered decoded : RecordTable) (w s : Weight F128)
    (inside : ∀ i < decoded.live, decoded.pointer i < 2 ^ logT) :
    pair logT (registered.push w) s =
      (∑ i ∈ Finset.range decoded.live, ∑ b ∈ Finset.range 64, w i b * s (decoded.pointer i) b) +
        pair logT (registered.push w - decoded.push w) s := by
  rw [← RecordTable.pair_push (T := decoded) (logT := logT) inside w s, ← VirtualOperands.pair_add,
    add_comm (decoded.push w), sub_add_cancel]

private theorem entry_sample {frame : PlacedHeader} {family : Family}
    (sel : Selection frame family) (s : Sources bundle) {c : Join.CrossingGather bundle}
    (mem : c ∈ (sel.entry s).toList) :
    ∃ (f : Family) (sample : Sample frame f), c = sample.gather s := by
  unfold Selection.entry at mem
  cases h : sel.sample with
  | none => simp [h] at mem
  | some sample => exact ⟨family, sample, by simpa [h] using mem⟩

variable {bridge : BridgeView bundle} {placed : Placement (committedTable bridge)}

/-- The selected products belong to the slot list constructed after coverage. The
RAM pairings read the placed old words directly. The trace pairing reads the
placed cycle words up to the displayed routing discrepancy. Full witness agreement
still requires the fixed route to match even on ranks absent from the sums. -/
theorem selected_m_reads (front : IntegerLayout placed) (pointer : ℕ → ℕ)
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
    let gs := (register (fromM front pointer coverage) (fixed placed bridge.bytecode route)
      samples).gathers
    c.gather ∈ gs ∧ c.ram ∈ gs ∧
    (Straddle.ValueReads t c.shape.deltaView cycles old
      (registeredWitness c data (witness placed bridge.bytecode data c.family).committed) ↔
      ∀ i, route c.family i = (t.row i).cycle) ∧
    (∀ i < t.census.live, (t.row i).cycle < 2 ^ bridge.logT ∧
      c.gather.products.map (fun p => p.source data (p.table.pointer i)) =
        [Straddle.wordBits (Straddle.cycleValueWord c.family (cycles (route c.family i)))] ∧
      c.ram.products.map (fun p => p.source data i) =
        [Straddle.pairBits (old i) 0, Straddle.pairBits (old i) 1]) ∧
    c.ram.products.map (fun p => p.pairing bridge.logT data) =
      [pair t.logRecords (liveWeight t.records (c.laneWeight 0))
         (fun i => Straddle.pairBits (old i) 0),
       pair t.logRecords (liveWeight t.records (c.laneWeight 1))
         (fun i => Straddle.pairBits (old i) 1)] ∧
    c.gather.products.map (fun p => p.pairing bridge.logT data) =
      [(∑ i ∈ Finset.range t.census.live, ∑ b ∈ Finset.range 64,
         c.weight i b * Straddle.wordBits (F := F128) (Straddle.cycleValueWord c.family
           (cycles (t.row i).cycle)) b) +
       pair bridge.logT (c.table.push c.weight - t.records.push c.weight) (c.source data)] := by
  let first := fromM front pointer coverage
  let s := fixed placed bridge.bytecode route
  let host := cycleHost (oracles := cycleOracles bridge) first s samples parts
  obtain ⟨mem, kind⟩ := registered_of_selected (host := host) (after := after) selected
  change input.crossing ∈ (register first s samples).crossings at mem
  have gathers : ∀ g ∈ [input.crossing.gather, input.crossing.ram],
      g ∈ (register first s samples).gathers := by
    intro g hg
    rw [gather_order]
    exact List.mem_append.mpr (.inr (List.mem_flatMap.mpr ⟨input.crossing, mem, hg⟩))
  refine ⟨gathers input.crossing.gather (by simp), gathers input.crossing.ram (by simp), ?_⟩
  rw [← kind] at checks
  have sample : ∃ (f : Family) (x : Sample placed.frame f), input.crossing = x.gather s := by
    change input.crossing ∈ (samples.load.entry s).toList ++ (samples.store.entry s).toList at mem
    rcases List.mem_append.mp mem with h | h
    · exact entry_sample samples.load s h
    · exact entry_sample samples.store s h
  obtain ⟨f, x, hx⟩ := sample
  rw [hx] at checks ⊢
  let t := table placed data f
  have inside : ∀ i < t.records.live, t.records.pointer i < 2 ^ bridge.logT := by
    intro i hi
    have h := checked_inside placed.frame (placed.bit data) f checks i hi
    exact lt_of_lt_of_eq h (congrArg (2 ^ ·) placed.trace)
  refine ⟨fixed_reads_iff placed bridge.bytecode route data f, ?_, ?_, ?_⟩
  · intro i hi
    refine ⟨inside i hi, ?_⟩
    cases f <;> exact ⟨rfl, rfl⟩
  · cases f <;> rfl
  · let c := x.gather s
    have source : c.source data = fun j =>
        Straddle.wordBits (Straddle.cycleValueWord f (cycle placed bridge.bytecode data j)) := by
      cases f <;> rfl
    have pairing := trace_pairing bridge.logT c.table t.records c.weight (c.source data) inside
    conv at pairing =>
      rhs
      lhs
      rw [source]
    exact congrArg (fun z => [z]) pairing

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed
