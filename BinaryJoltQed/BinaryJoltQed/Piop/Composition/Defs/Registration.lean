import BinaryJoltQed.Piop.Composition.Defs.SparseWindows

/-!
# Counting the claims before registration

The verifier can list the sources before it knows their weights and values.
The native list determines the coverage draw. The advice list contributes to
the family coefficients of the last cycle reduction.

## Main definitions

* `leafKinds` discards the pieces bound through the decoder.
* `sparseKinds` lists the sign, member and position sources.
* `recordWindows` combines these counts with the prepared gather and pointer sizes.

## Main results

`LivePlan.record_windows` identifies these dimensions on every outer report.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Integer.Bridge Verifier.Transcript

/-- Quotient and gap pieces pass to the decoder. The remaining original pieces
give one primitive claim apiece.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints` -/
def leafKinds (layout : MLayout) : List MSource :=
  (Integer.sourceOrder layout).filterMap fun entry =>
    match entry.2 with
    | .word field => some (.word field)
    | .flag field => some (.flag field)
    | .gap | .quotient => none

/-- Read just the sources of a block at zero values. The opcode fixes the keys
and the optional divisor sign. Each position contributes two more digits.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs::register` -/
def memberKinds (block : Block) : List MSource × List MSource :=
  let claims := memberEndpoints (0 : Fin 0 → F128) block []
  (claims.1.map MEndpoint.source, claims.2.map MEndpoint.source)

/-- The linear sign checks contribute even for blocks without a hosted report.
The normalized position digits come after all other reports.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::register` -/
def sparseKinds (shape : SparseShape) : List MSource :=
  let reports := (sparseBlocks shape).map memberKinds
  (Integer.signEndpoints shape 0).map MEndpoint.source ++ reports.flatMap Prod.fst ++
    reports.flatMap Prod.snd

/-- The gather uses the distinct prepared sources. Coverage still counts every
native claim, and the family batch counts every advice claim.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new` -/
def recordWindows (shape : Spec.Shape) (integer : Spec.IntegerPlacement)
    (sparse : SparsePlan) : RecordWindows :=
  let sources := preparedComposition sparse.layout.capacities
  let kinds := leafKinds sparse.layout ++ sparseKinds sparse.shape
  { logRecords := Nat.clog 2 integer.ranks
    sources := sources.length
    reads := (sources.flatMap SourceId.reads).length
    endpoints := (kinds.filter fun source => source.router.isSome).length
    advice := (kinds.filter fun source => source.router.isNone).length
    widths := Protocol.Layout.balancedWidths shape.logT integer.pointerChunks }

/-- The endpoints of the outer reports supply the registration and advice counts.
The digit widths and source count come from the committed bridge.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def registeredWindows {bundle : OracleBundle} (view : BridgeView bundle) (reads : List BridgeRead)
    (endpoints : MEndpoints) : RecordWindows :=
  ⟨view.logRecords, view.sourceCount, reads.length, view.registration.endpointCount,
    endpoints.advice.length, List.ofFn view.pointer.width⟩

end BinaryJoltQed.Piop.Composition
