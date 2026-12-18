import BinaryJoltQed.Piop.Memory.Read.Defs.PortTables
import BinaryJoltQed.Piop.Memory.Value.Defs.Summand
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Protocol

/-!
# Memory claims of the straddle records

Each family compares two old words. Only the store family contributes a write table.
The read and value arguments evaluate that same table at different cycle points.

## Main definitions

* `memoryPlan` and `comparisonAt` give the order and draws of the comparisons.
* `memoryHooks` reads the old words, read addresses and writes from the committed records.
* `valueConfig` supplies the same writes to the value argument.

## Main results

See `PortReadSumsEq`, `PortWriteClaimsIff` and `WriteSharesKeepProtected` in
`BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier Verifier.Transcript Memory

/-- The low-first Boolean vertex of an index. In a comparison the lane is the low bit and
the remaining bits index the record. -/
def recordVertex (bits index : ℕ) : Vertex bits :=
  fun coordinate => if index.testBit coordinate then 1 else 0

/-- Each occupied family has one compared port and no virtual reads. Only stores write.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts` -/
def memoryPlan (geometry : PortGeometry) : Read.PortPlan :=
  (occupiedFamilies geometry).map fun family =>
    ⟨some ⟨geometry.recordBits family + 1, 1⟩, false, family == .store⟩

/-- Read the point and the sole port coefficient of a comparison in family order.
The register coefficients after the last comparison do not enter any port claim.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::draw_comparisons` at `9780f8d31a` -/
def comparisonAt : (shapes : List Read.ComparisonShape) → Read.ComparisonOutcome shapes →
    ℕ → List F128 × F128
  | [], _, _ => ([], 0)
  | _ :: _, outcome, 0 => (List.ofFn outcome.1.1.1, (List.ofFn outcome.1.1.2).getD 0 0)
  | _ :: [], _, _ + 1 => ([], 0)
  | _ :: next :: rest, outcome, index + 1 => comparisonAt (next :: rest) outcome.2 index

variable {geometry : PortGeometry} {admitted : Admitted} {O : OracleBundle}
  {view : Cycles.TableView admitted O}

/-- The comparison point, port coefficient and protection fold for one accessor.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortRead` at `9780f8d31a` -/
def readParameters {addressBits : ℕ} (geometry : PortGeometry) (family : StraddleFamily)
    (draws : Read.PortDraws addressBits (memoryPlan geometry)) (position : ℕ) :
    Straddle.ComparisonDraw (geometry.recordBits family) × F128 :=
  let comparison := comparisonAt _ draws.1 position
  (⟨fun coordinate => comparison.1.getD coordinate.val 0, comparison.2⟩,
    (List.ofFn (Read.protectionFolds _ draws.2)).getD position 0)

/-- At a Boolean word and cycle, add the folded weights of the records that read that word
there. The lane factor selects the low or high word of the pair.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def accessTable (geometry : PortGeometry) (family : StraddleFamily)
    (table : PortTables geometry) (draw : Straddle.ComparisonDraw (geometry.recordBits family))
    (fold : F128) (word cycle : ℕ) : F128 :=
  let reads := pointerReads geometry family
  ∑ slot, ∑ lane : Fin 2,
    let row := table family slot
    fold * draw.coefficient * Straddle.laneWeight (draw.point 0) lane *
      equalityWeight (Fin.tail draw.point) (vertexPoint slot) * row.selectorSum *
      cycleProduct reads (indexPoint geometry.logCycles cycle) row *
      headValue reads (indexPoint geometry.logRamWords word) lane row

-- CHECK: `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access`
-- Straddle reads compare both lanes. The read batch applies the weights and folds.
/-- The three tables of the read argument. A comparison indexes lane before record. A live
row contributes its selected old word, while a row without flags contributes zero. The
write table evaluates each bit of the store increments at Boolean addresses and cycles.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def memoryHooks (placement : PortPlacement geometry view) :
    Read.PortHooks (Read.ReadConfig.native admitted) O (memoryPlan geometry) where
  oldWords position _ data index _ bit :=
    let family := (occupiedFamilies geometry).getD position .load
    let row := placement.tables data family (recordVertex _ (index.val / 2))
    let lane : Fin 2 := if index.val.testBit 0 then 1 else 0
    row.selectorSum * bitValue ((row.oldWord lane).getLsbD bit.val)
  comparedRead accessor _ data index _ word cycle :=
    let family := (occupiedFamilies geometry).getD accessor.val .load
    let row := placement.tables data family (recordVertex _ (index.val / 2))
    let lane : Fin 2 := if index.val.testBit 0 then 1 else 0
    let reads := pointerReads geometry family
    row.selectorSum * cycleProduct reads (indexPoint geometry.logCycles cycle.val) row *
      headValue reads (indexPoint geometry.logRamWords word.val) lane row
  virtualRead _ _ _ _ := 0
  writeTable _ data word bit cycle :=
    writeShare (pointerReads geometry .store) (placement.tables data .store)
      (indexPoint geometry.logRamWords word.val) (indexPoint 6 bit.val)
      (indexPoint geometry.logCycles cycle.val)

/-- The value argument uses the native columns of sheet zero and the very same writer
as the protection check.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
def valueConfig (placement : PortPlacement geometry view) : Value.ValueConfig where
  logT := admitted.logT
  widths := admitted.widths
  pub := admitted.pub
  protectedWords := admitted.protectedWords
  Oracle := O
  trace data cycle := Cycles.sheetZero (view.traceRow data cycle)
  portCount := Read.writerCount (memoryPlan geometry)
  portWrite := (memoryHooks placement).writeTable

/-- The address point indexed by the RAM width of the read and value arguments. -/
def PortPlacement.addressPoint (placement : PortPlacement geometry view)
    (input : PortInput geometry) : Fin admitted.logKRam → F128 :=
  input.shared.address ∘ Fin.cast placement.ram.symm

/-- The cycle coordinates of the record layout and of the memory stages have the same
length because both come from the admitted trace exponent. -/
def PortPlacement.cyclePoint (placement : PortPlacement geometry view)
    (point : Fin geometry.logCycles → F128) : Fin admitted.logT → F128 :=
  point ∘ Fin.cast (congrArg PortGeometry.logCycles placement.dimensions).symm

end BinaryJoltQed.Piop.Reduce.Ports
