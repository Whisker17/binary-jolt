import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Prices

/-!
# Rust's BitZ coverage rows and the schedule

Rust prices the BitZ draws and rounds through a coverage table. Each row names a site, how many
times it runs, how many field elements it draws and which subdraws it contains. This file builds
that table from the configuration as Rust does, and reads the same rows off the schedule: a draw
gives one execution of its coordinates, a Sum-check window gives one execution per round, and the
sparse prologue's phase entry gives the coordinates its nonce covers. A WHIR batching draw without
grind bits joins the query row before it on both sides, as Rust merges it. The Bigint and Keccak
rows are out of scope.

## Main definitions

* `CoverageSite`, `CoverageRow`: one row of Rust's BitZ coverage table.
* `ReplayShape.coverageRows`: the rows Rust builds for a shape.
* `ReplayShape.scheduleRows`: the rows read off the schedule.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1

open BinaryJoltQed.Spec (StraddleFamily)

/-- The site of a BitZ coverage row.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::BitzSite` -/
inductive CoverageSite
  /-- The prime projection of a sampled plan. -/
  | primeProjection
  /-- The zerocheck point and equation weights over $\mathbb{F}_q$. -/
  | fqJoint
  /-- The zerocheck rounds. -/
  | fqOuter
  /-- The claim coefficients $\lambda$. -/
  | fqLambda
  /-- The inner rounds. -/
  | fqInner
  /-- The commit samples of the auxiliary commitment. -/
  | auxiliaryCommitSamples
  /-- The column point of the exponent forest. -/
  | exponentColumn
  /-- The slot point of the exponent forest. -/
  | exponentSlot
  /-- The rounds of one forest layer. -/
  | exponentRound (layer : ℕ)
  /-- The child point of one forest layer. -/
  | exponentChild (layer : ℕ)
  /-- The combination of the claim tables. -/
  | equationCombination
  /-- The sparse prologue with the auxiliary coefficients. -/
  | sparsePrologue
  /-- The M membership point. -/
  | membership
  /-- The M gather coefficients. -/
  | gather
  /-- A binary product's gather. -/
  | binaryGather
  /-- A crossing family's value point. -/
  | straddleValue (family : StraddleFamily)
  /-- A crossing family's gather. -/
  | straddleGather (family : StraddleFamily)
  /-- The crossing weights. -/
  | straddleWeights
  /-- The pointer certificate. -/
  | pointerCertificate
  /-- The out-of-domain samples of an auxiliary level. -/
  | auxiliarySamples (level : ℕ)
  /-- The bridge draw of the auxiliary opening. -/
  | auxiliaryBridge
  /-- A fold round of an auxiliary level. -/
  | auxiliaryFold (level : ℕ)
  /-- The query positions of an auxiliary level. -/
  | auxiliaryQueries (level : ℕ)
  /-- The batching draw after an auxiliary level's queries. -/
  | auxiliaryBatch (level : ℕ)
  /-- A closing round of the auxiliary opening. -/
  | auxiliaryClosing
  deriving DecidableEq, Repr

/-- The coordinates of a coverage row: a fixed count, or the prime sampler's draws, which the
transcript decides.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::Coordinates` -/
inductive RowCoordinates
  /-- A fixed number of field elements. -/
  | fixed (count : ℕ)
  /-- The prime sampler's draws. -/
  | primeSampler
  deriving DecidableEq, Repr

/-- **One row of Rust's BitZ coverage table**: its site, its executions, its coordinates and the
subdraws it contains.
`crates/binary-jolt-verifier/src/grinding/coverage.rs::PricedRow` -/
structure CoverageRow where
  /-- The site. -/
  site : CoverageSite
  /-- The number of executions. -/
  executions : ℕ
  /-- The coordinates. -/
  coordinates : RowCoordinates
  /-- The subdraws, each with its coordinates. -/
  shared : List (Subdraw × ℕ)
  deriving DecidableEq, Repr

/-- A row that runs at least once. -/
def CoverageRow.live (row : CoverageRow) : Bool := row.executions != 0

/-- The row of one draw of `count` field elements at `site`. -/
def drawRow (site : CoverageSite) (count : ℕ) (shared : List (Subdraw × ℕ) := []) :
    CoverageRow :=
  ⟨site, 1, .fixed count, shared⟩

/-- The coverage site of a draw of the auxiliary opening. Rust labels the samples after level
`level` with level `level + 1`.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::auxiliary_rows` -/
def WhirSite.coverage : WhirSite → CoverageSite
  | .bridge => .auxiliaryBridge
  | .fold level _ => .auxiliaryFold level
  | .samples level => .auxiliarySamples (level + 1)
  | .queries level => .auxiliaryQueries level
  | .batch level => .auxiliaryBatch level
  | .closing _ => .auxiliaryClosing

/-- Join each batching row without grind bits to the query row of the same level just before it,
as a subdraw, as Rust's coverage table does. Each row comes with its grind bits.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::auxiliary_rows` -/
def mergeBatches (rows : List (CoverageRow × ℕ)) : List CoverageRow :=
  (rows.foldl (fun merged (row, bits) =>
    match row.site, row.coordinates, merged with
    | .auxiliaryBatch level, .fixed width, last :: earlier =>
      match last.coordinates with
      | .fixed count =>
        if bits = 0 ∧ last.site = .auxiliaryQueries level then
          { last with
            coordinates := .fixed (count + width)
            shared := last.shared ++ [(.auxiliaryBatch level, width)] } :: earlier
        else row :: merged
      | .primeSampler => row :: merged
    | _, _, _ => row :: merged) []).reverse

/-! ### The rows Rust builds -/

namespace FrontShape

variable (front : FrontShape)

/-- The front rows: the prime projection of a sampled plan, the four $\mathbb{F}_q$ rows (with
zero executions when empty), the auxiliary commit samples, then the forest's column and slot
points when nonempty, each layer's rounds when it has any and its child point, and the
combination of the $3(L - 1) + 2$ claim tables.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows`,
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::grind_sites_with_ticks` -/
def coverageRows : List CoverageRow :=
  let joint := front.plan.logSlots + front.equations - 1
  (match front.plan.prime with
    | .sampled _ => [⟨.primeProjection, 1, .primeSampler, []⟩]
    | .fixed => []) ++
  [⟨.fqJoint, (joint != 0).toNat, .fixed joint, []⟩,
    ⟨.fqOuter, front.plan.logSlots, .fixed front.plan.logSlots, []⟩,
    drawRow .fqLambda (3 * front.equations),
    ⟨.fqInner, front.plan.logBits, .fixed front.plan.logBits, []⟩] ++
  (if front.auxiliary ∧ front.commitSamples ≠ 0 then
    [drawRow .auxiliaryCommitSamples front.commitSamples] else []) ++
  front.plan.toExponentSchedule.toList.flatMap fun schedule =>
    (if schedule.maxColumnLog = 0 then [] else [drawRow .exponentColumn schedule.maxColumnLog]) ++
      (if schedule.slotLog = 0 then [] else [drawRow .exponentSlot schedule.slotLog]) ++
      (List.range schedule.layerCount).flatMap (fun layer =>
        (if schedule.parentVars layer = 0 then []
        else [⟨.exponentRound layer, schedule.parentVars layer,
          .fixed (schedule.parentVars layer), []⟩]) ++
          [drawRow (.exponentChild layer) 2]) ++
      [drawRow .equationCombination (3 * schedule.nonterminalCount + 2)]

/-- The rows of the auxiliary opening, in the WHIR schedule's order, with each batching draw
without grind bits joined to the query row before it.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::auxiliary_rows` -/
def openingRows : List CoverageRow :=
  if front.auxiliary then
    mergeBatches (front.opening.map fun whir => (drawRow whir.site.coverage whir.coordinates.val,
      whir.bits))
  else []

end FrontShape

namespace ReplayShape

variable (shape : ReplayShape)

/-- **The BitZ coverage rows that Rust builds** for a shape, in transcript order: the front rows;
the sparse prologue over the sparse coordinates and one auxiliary coefficient per auxiliary table
when it draws any coordinates; the membership point and the $n_{\mathrm{end}} + 2$ gather
coefficients; each product's gather, with the slot draws on the closing one; each crossing's value
point of $m + 6$ or $m + 7$ coordinates and its gather; the crossing weights; the pointer
certificate with its record and column-read coefficients as subdraws; and the auxiliary opening.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows`,
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceComposition::record_draws` -/
def coverageRows : List CoverageRow :=
  (shape.front.map FrontShape.coverageRows).getD [] ++
    (shape.front.filter (fun front => coordinates front.prologueGroups != 0)).toList.map
      (fun front => drawRow .sparsePrologue (coordinates front.sparseGroups +
        if front.auxiliary then front.plan.levels.length - 1 else 0)) ++
    shape.reserved.toList.flatMap (fun bridge =>
      [⟨.membership, (bridge.logRecords != 0).toNat, .fixed bridge.logRecords, []⟩,
        drawRow .gather (bridge.endpointCount + 2)]) ++
    shape.products.map (fun (product, dims) => drawRow .binaryGather
      (dims.recordBits + 5 + 4 * (decide (shape.finalProduct = some product)).toNat)) ++
    shape.crossings.flatMap (fun (family, records) =>
      [drawRow (.straddleValue family) (straddleValueWidth family records),
        drawRow (.straddleGather family)
          (3 + 4 * (decide (shape.finalCrossing = some family)).toNat)]) ++
    (if shape.crossings.isEmpty then [] else [drawRow .straddleWeights shape.crossings.length]) ++
    shape.reserved.toList.map (fun bridge => drawRow .pointerCertificate
      (coordinates bridge.pointerGroups + bridge.readCount)
      ((.recordCoefficients, bridge.sourceCount + 1) ::
        if bridge.readCount = 0 then [] else [(.columnReads, bridge.readCount)])) ++
    (shape.front.map FrontShape.openingRows).getD []

end ReplayShape

/-! ### The rows of the schedule -/

/-- The coverage site of a draw site, for the sites Rust's BitZ table prices. -/
def Site.coverage? : Site → Option CoverageSite
  | .primeSampler => some .primeProjection
  | .fqJoint => some .fqJoint
  | .fqLambda => some .fqLambda
  | .auxiliarySamples => some .auxiliaryCommitSamples
  | .exponentColumn => some .exponentColumn
  | .exponentSlot => some .exponentSlot
  | .exponentChild layer => some (.exponentChild layer)
  | .combination => some .equationCombination
  | .membership => some .membership
  | .gather => some .gather
  | .binaryGather _ => some .binaryGather
  | .straddleValue family => some (.straddleValue family)
  | .straddleGather family => some (.straddleGather family)
  | .straddleWeights => some .straddleWeights
  | .pointerCertificate => some .pointerCertificate
  | .auxiliaryOpening site => some site.coverage
  | _ => none

/-- The coverage row of one event with its grind bits: a priced BitZ draw gives one execution
of its coordinates (the prime sampler's draws for the projection), a front window one execution
per round, and the sparse prologue's phase entry the coordinates its nonce covers. -/
def Event.coverage? : Event → Option (CoverageRow × ℕ)
  | .squeeze drawEvent => drawEvent.site.coverage?.map fun site =>
    let bits := match drawEvent.guard with
      | .whir bits => bits
      | _ => 0
    (⟨site, 1, if site = .primeProjection then .primeSampler else .fixed drawEvent.coordinates,
      drawEvent.shared⟩, bits)
  | .phase .sparsePrologue groups => some (drawRow .sparsePrologue (coordinates groups), 0)
  | .rounds window =>
    let row := fun (site : CoverageSite) =>
      (some (⟨site, window.rounds, .fixed window.rounds, []⟩, 0) : Option (CoverageRow × ℕ))
    match window.stage with
    | .fqOuter => row .fqOuter
    | .fqInner => row .fqInner
    | .exponentLayer layer => row (.exponentRound layer)
    | _ => none
  | _ => none

/-- The coverage rows of an event list. -/
def rowsOf (events : List Event) : List CoverageRow :=
  mergeBatches (events.filterMap Event.coverage?)

/-- **The coverage rows read off the schedule.** -/
def ReplayShape.scheduleRows (shape : ReplayShape) : List CoverageRow := rowsOf shape.schedule

end BinaryJoltQed.Piop.Ledger.Epoch1
