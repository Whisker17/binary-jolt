import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Bytecode
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Family

/-!
# The bridge claims sent to the final cycle reduction

Column reads use the trace sheet at the router point. Pointer reads can use any committed
sheet. For each such read we expand the affine functional over the stored indicator cells.

## Main definitions

* `committedTable` reads the same Boolean cells as the bridge.
* `bridgeColumnClaim` combines all authenticated reads, including repeated columns.
* `pointerClaims` places each indicator weight at its packed address.

## Main results

The bridge statements equate the two families of opening obligations with the corresponding
input claims of the final cycle reduction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier.Transcript Reduce.Cycles

variable {O : OracleBundle} (view : BridgeView O)

/-- The committed sheets of the original witness. Trace columns occupy sheet zero.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorRead::lifted` -/
def committedTable : TableView view.admitted O where
  logTraceSheets := 0
  logCommittedSheets := view.pointer.committedSheetsLog
  trace_le := Nat.zero_le _
  cells data cycle column := if view.pointer.cell data cycle column then 1 else 0

/-- The support of an individual read. The increment uses all 64 word columns at the
prefix point. A flag or position entry uses just its own column.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def BridgeRead.weight (bitPoint : Fin wordBits → F128) (column : Fin 256) :
    BridgeRead → F128
  | .increment => if column.val < 2 ^ wordBits then cubeWeight bitPoint column else 0
  | .column index => if column = index then 1 else 0

/-- The optional extra column functional. Its coefficients are the suffix of the shared
certificate draw. Without reads the bridge adds no claim.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def bridgeColumnClaim {readCount : ℕ} (reads : Fin readCount → BridgeRead)
    (bitPoint : Fin wordBits → F128) (coefficients values : Fin readCount → F128) :
    Option (AddedColumnClaim 256) :=
  if readCount = 0 then none else some {
    columnWeight := fun column => ∑ read, coefficients read * (reads read).weight bitPoint column
    value := columnValue coefficients values }

/-- The pointer member's openings as linear functionals on committed cells. Each stored
indicator contributes its affine weight times the equality weight of its rank. A missing
rank contributes no cell. The public constant moves to the claimed value in characteristic two.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::claims` -/
def pointerClaims (certificate : PointerCertificateView view) (cyclePoint : Fin view.logT → F128)
    (mirror : Fin certificate.mirrorCount → F128) (recordPoint : Fin view.logRecords → F128)
    (values : Fin certificate.readCount → F128) (read : Fin certificate.readCount) :
    TensorClaim (committedTable view) where
  weight cycle column := ∑ record : Fin (2 ^ view.logRecords),
    cubeWeight recordPoint record * ∑ digit, ∑ entry,
      if view.pointer.address record digit entry = some (cycle.val, column.val) then
        certificate.readWeight cyclePoint mirror read digit entry
      else 0
  value := values read + certificate.readConstant cyclePoint mirror read

namespace BytecodeHost

open Hosted Memory.Bytecode

variable (host : BytecodeHost O)

/-- Project the prepared values into the bytecode batch. Keep the optional column claim
beside the input, since it is checked only by the final cycle reduction.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def projectInput (native : ConfiguredInput host.view.admitted host.view.bytecode host.occupancy)
    (ports : Reduce.Ports.PortInput host.schedule.geometry) {readCount : ℕ} (reads : Fin readCount → BridgeRead)
    (prepared : RecordPreparationInput host.view.sourceCount readCount ×
      RecordPreparation host.view host.certificate readCount) :
    host.batch.Input × Option (AddedColumnClaim 256) :=
  (⟨native, (prepared.1.pushed, prepared.2.contribution), ports⟩,
    bridgeColumnClaim reads (prefixHead wordBits native.base.points.x)
      prepared.2.readCoefficients prepared.1.reads)

/-- The first member reports the pointer reads at the tail of the joint point. Convert
them to tensor claims at that point, even when the tail is empty.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::claims` -/
def finish (output : host.batch.Output) :=
  let result := output.2.2.2
  pointerClaims host.view host.certificate output.1.native.base.points.r₃
    (mirrorCoefficients host.draws) (tailPoint host.view.logRecords result.1)
    (result.2.2.2.1 ⟨0, Nat.zero_lt_succ _⟩)

end BytecodeHost

end BinaryJoltQed.Piop.Integer.Bridge
