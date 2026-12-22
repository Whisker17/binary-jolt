import BinaryJoltQed.Piop.Composition.Defs.Reduction.Checked
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.PlacedDecoding

/-!
# The registered crossing sources at a fixed commitment

A registration fixes its pointer before the router reads oracle data. At the commitment under
consideration, the value check relates that pointer to the placed record table. The trace product
uses the record's cycle. The two pre-state products read the same rank at offsets zero and one.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports Reduce.Ports.Epoch1
open Reduce.Cycles (TableView)
open VirtualOperands (Committed)

/-- Read the value witness from a registration at one oracle datum. Both old words use
the family's RAM provider, at the offsets used by the registered pre-state products. -/
def registeredWitness {bundle : OracleBundle} (c : Join.CrossingGather bundle)
    (data : bundle.Data) (committed : Committed F128) : Straddle.ValueWitness F128 where
  pointer := c.pointer
  sources := c.sources data
  oldWords rank lane := c.ramSources.old data (Ports.PortId.ofStraddle c.family).familyIndex lane rank
  committed := committed

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

/-- Every crossing selected after the batch comes from the original registration. -/
theorem registered_of_selected {after : host.AfterBatch} {family : StraddleFamily}
    {input : JoinHost.CrossingInput oracles.bundle}
    (selected : Crossings.fromRouter after family = some input) :
    input.crossing ∈ host.registered.crossings ∧ input.crossing.family = family := by
  unfold Crossings.fromRouter at selected
  refine ⟨?_, by simpa using List.find?_some selected⟩
  rw [← (host.crossingInputs_order after).1]
  exact List.mem_map.mpr ⟨input, List.mem_of_find?_eq_some selected, rfl⟩

namespace CycleSource

variable (source : CycleSource host placement) (data : oracles.bundle.Data)
    (c : Join.CrossingGather oracles.bundle)

/-- The value check uses the census and both table dimensions of this placement. -/
theorem registered_shape (registered : c ∈ host.registered.crossings) :
    c.shape = (source.tables data c.family).table.valueShape c.shape.deltaView := by
  obtain ⟨census, ranks, dimension⟩ := source.layout.2 c registered
  change c.shape.logRecords = (Geometry.ofPlaced placement.frame).recordBits c.family at dimension
  change Straddle.ValueShape.mk c.shape.census c.shape.logRecords c.shape.ranks c.shape.deltaView =
    Straddle.ValueShape.mk ((Geometry.ofPlaced placement.frame).census c.family)
      ((Geometry.ofPlaced placement.frame).recordBits c.family)
      ((Geometry.ofPlaced placement.frame).ports.recordCapacity c.family) c.shape.deltaView
  rw [census, ranks, dimension]

variable {committed : Committed F128} {cycles : ℕ → Straddle.LinkCycle}
    {old : ℕ → BitVec 128}

/-- At this commitment the registered table and the decoded table push weights along
exactly the same cycle pointers. -/
theorem registered_table (registered : c ∈ host.registered.crossings)
    (reads : Straddle.ValueReads (source.tables data c.family).table c.shape.deltaView
      cycles old (registeredWitness c data committed)) :
    c.table = (source.tables data c.family).table.records := by
  have pointer : c.pointer = fun g => ((source.tables data c.family).table.row g).cycle :=
    funext reads.pointer
  unfold Join.CrossingGather.table
  rw [source.registered_shape data c registered, pointer]
  rfl

/-- Evaluate the actual trace product at a live record's decoded cycle. The family selects
the result word for a load and the old destination word for a store. -/
theorem registered_trace (registered : c ∈ host.registered.crossings)
    (reads : Straddle.ValueReads (source.tables data c.family).table c.shape.deltaView
      cycles old (registeredWitness c data committed))
    (g : ℕ) (live : g < c.table.live) :
    c.gather.products.map (fun p => (p.table, p.source data (p.table.pointer g))) =
      [((source.tables data c.family).table.records,
        Straddle.wordBits (Straddle.cycleValueWord c.family
          (cycles (((source.tables data c.family).table.row g).cycle))))] := by
  have table := source.registered_table data c registered reads
  rw [table] at live
  change [(c.table, c.source data (c.table.pointer g))] = _
  rw [table]
  exact congrArg (fun word => [((source.tables data c.family).table.records, word)])
    (reads.sources g live)

/-- The two pre-state products read the low and high words in that order. Both use the
same decoded table, including when one of their coefficients vanishes. -/
theorem registered_ram (registered : c ∈ host.registered.crossings)
    (reads : Straddle.ValueReads (source.tables data c.family).table c.shape.deltaView
      cycles old (registeredWitness c data committed))
    (g : ℕ) (live : g < c.table.live) :
    c.ram.products.map (fun p => (p.table, p.source data g)) =
      [((source.tables data c.family).table.records, Straddle.pairBits (old g) 0),
       ((source.tables data c.family).table.records, Straddle.pairBits (old g) 1)] := by
  have table := source.registered_table data c registered reads
  rw [table] at live
  let w := registeredWitness c data committed
  change [(c.table, w.oldWords g 0), (c.table, w.oldWords g 1)] = _
  have words : w.oldWords g = Straddle.pairBits (old g) := reads.oldWords g live
  rw [table, words]

/-- The same witness that supplies the gathered words identifies the physical increment
bits on all reserved ranks, including the stored padding. -/
theorem registered_delta (store : c.family = .store)
    (reads : Straddle.ValueReads (source.tables data c.family).table c.shape.deltaView
      cycles old (registeredWitness c data committed)) :
    DeltaMaterialized (placedRows placement.frame (placement.bit data) .store)
      committed c.shape.deltaView := by
  generalize c.shape.deltaView = index at reads ⊢
  rw [store] at reads
  exact DeltaMaterialized.of_placed placement.frame (placement.bit data) reads

/-- A registered store with a valid value identity and valid pointer certificates decodes
to the very table used by the memory checks. -/
theorem registered_store_decode (store : c.family = .store)
    (checks : PlacedCertificates placement.frame (placement.bit data) .store)
    (reads : Straddle.ValueReads (source.tables data c.family).table c.shape.deltaView
      cycles old (registeredWitness c data committed))
    (value : Straddle.ValueHolds (source.tables data c.family).table c.shape.deltaView
      (registeredWitness c data committed)) :
    RanksDecode (.ofPlaced placement.frame) .store
      (placedRows placement.frame (placement.bit data) .store)
      (source.tables data .store).table.row := by
  generalize c.shape.deltaView = index at reads value
  rw [store] at reads value
  exact placedStore_decode placement.frame (placement.bit data) checks reads value

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
