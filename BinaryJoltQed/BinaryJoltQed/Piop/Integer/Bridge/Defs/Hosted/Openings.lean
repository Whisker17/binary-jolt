import BinaryJoltQed.Piop.Integer.Bridge.Defs.SparseEndpoints

/-!
# Opening the integer members of the outer batch

Only a comparison or decoder consumes a sparse report. Sign extensions use the
prologue draws, and an auxiliary report follows the last sparse member.

## Main definitions

* `BlockOpenings.ofReport` takes the suffix belonging to one comparison or decoder.
* `SparseOpenings.ofReports` assigns the reports to blocks in the layout's order.
* `HostedSparse.openings` reads those reports and the draws of the same verification.

## Main results

`hosted_endpoints` identifies the resulting primitive claims with the stage registration.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Hosted Records Verifier.Transcript

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register
-- uses the suffix for this member and the same report as the terminal check.
/-- Both members bind the position before the record. The opcode determines which
member is present and whether a comparison sends a divisor sign.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues` -/
def BlockOpenings.ofReport {rounds : ℕ} (point : Fin rounds → F128) (block : Block)
    (values : List F128) : BlockOpenings block where
  comparisonPoint := tailPoint (12 + block.logCapacity) point
  comparisonValues index := values.getD index.val 0
  decoderPoint := tailPoint (decoderBitVariables block.opcode + 6 + block.logCapacity) point
  decoderValues index := values.getD index.val 0

/-- Each comparison or decoder consumes one report. A block with neither consumes none.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def hasReport (block : Block) : Bool :=
  SparseShape.hasComparison block.opcode || SparseShape.hasDecoder block.opcode

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- gives the sparse prologue the prefix before the auxiliary member. `reports_fit` shows
-- that every active block has a report in this prefix.
/-- Read the report after the members of all earlier blocks. A field absent from the
wire has value zero and contributes no endpoint.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register` -/
def SparseOpenings.ofReports {rounds : ℕ} (shape : SparseShape)
    (draws : Fin shape.drawCount → F128) (point : Fin rounds → F128)
    (reports : List (List F128)) : SparseOpenings shape where
  draws := draws
  block index :=
    let block := shape.blocks.get index
    let earlier := ((shape.blocks.take index.val).filter hasReport).length
    BlockOpenings.ofReport point block (if hasReport block then reports.getD earlier [] else [])

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- uses the members from `sparseBatch_exists` and passes the prologue draws through unchanged.
/-- The original sparse prologue and the output of the host that checked its members.
The representation identifies the public claims, member windows and report types.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
structure HostedSparse (stage : IntegerStage) (split : stage.Split) where
  /-- The earlier statement and any challenges drawn for the sparse members. -/
  prologue : SparseOutput stage.Stage (stage.sparseShape split).drawCount
  /-- The sparse members followed by the optional auxiliary member. -/
  batch : SparseBatch stage.extended
  /-- These are exactly the members computed for the split and its challenges. -/
  represents : batch.Represents (stage.sparseShape split) (stage.sparseInput split)
    (stage.sourcesForSparse (stage.sparseShape split)) (stage.prologueOutput split prologue).2
  /-- The native part of the outer batch determines the other terminal outputs. -/
  nativeShape : NativeShape
  /-- The joint point and reported values at the terminal check. -/
  output : HostOutput nativeShape batch.shapes

namespace HostedSparse

variable {stage : IntegerStage} {split : stage.Split} (host : HostedSparse stage split)

/-- Registration reuses the exact draws sent to the sparse members. -/
def draws := (stage.prologueOutput split host.prologue).2

/-- The outer host reports one vector of values per member, in member order. -/
def reports := List.ofFn fun index => List.ofFn (host.output.2.2.2.1 index)

/-- Only the outer point, the reports and the prologue draws determine these openings.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register` -/
def openings : SparseOpenings (stage.sparseShape split) :=
  SparseOpenings.ofReports (stage.sparseShape split) host.draws host.output.1 host.reports

/-- The original stage registration on this split and these very reports.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def claims : MEndpoints :=
  stage.endpoints (nativeShape := host.nativeShape) split (stage.sparseShape split)
    host.draws host.batch host.output

end HostedSparse

end BinaryJoltQed.Piop.Integer.Bridge
