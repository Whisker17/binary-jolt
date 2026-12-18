import BinaryJoltQed.Piop.Router.Cycles.Defs.Interface
import BinaryJoltQed.Piop.Router.Slots.Defs.Gathers
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records

/-!
# Claims shared by the router batches

Registration determines both the claims and the polynomials of the six-round prefix.
The native continuation and the pending residual are distinct obligations at its exit.

## Main definitions

* `RegisteredSlots` keeps the native input beside the output of registration.
* `RegisteredSlots.updateOutput` retains the native exit and the common word-bit point.
* `ParityCoverage` compares the live pointer count to the advice selector at every cycle.

## Main results

The bridge statements show that the projections preserve and reflect the languages.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Verifier.Transcript Hosted Router

variable {O : OracleBundle} {view : BridgeView O} {shape : NativeShape}

/-- The public claims before the prefix. The native lane coefficients have already been drawn. -/
structure RegisteredSlots (view : BridgeView O) (shape : NativeShape) where
  /-- The native claim vector. -/
  nativeClaims : Fin shape.claimCount → F128
  /-- The gathers from the same sorted registration as the bridge's native sources. -/
  coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount

namespace RegisteredSlots

variable (input : RegisteredSlots view shape)

/-- The member weights determined by the draws of registration. -/
def weights :=
  gatherWeight view.registration view.live input.coverage.membershipPoint input.coverage.coefficients

/-- Native claims followed by all gather values in source order. -/
def projectInput :=
  slotsPrefixInput shape view.sourceCount input.nativeClaims input.coverage.gatherValues

/-- Carry the registration, native outputs and exit value alongside the pending cycle claim.
The native output contains the complete slot point, including the six word coordinates.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def updateOutput (output : PrefixOutput shape (gatherShapes view.sourceCount)) :=
  (input.coverage, output, pendingOfPrefix shape view.sourceCount output)

end RegisteredSlots

/-- The parity of the live pointers, plus the other advice counts, equals the advice selector
at every cycle. This does not require injectivity of the pointers.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
def ParityCoverage (view : BridgeView O) (data : O.Data) : Prop :=
  ∀ cycle, liveCountTable view data cycle + view.otherCountTable data cycle =
    view.adviceTable data cycle

/-- The configured slot member over the bridge's oracle bundle. Its summand and honest
openings read sheet zero. Its terminal still reads exactly the five native folds. -/
def slotsNativeOnTrace (view : BridgeView O)
    (routing : Slots.NativeRouting ⟨view.logT⟩ (bitsOracle view.admitted))
    (input : Slots.Input ⟨view.logT⟩) (lanes : Fin 2 → F128) :
    NativePart O Slots.slotsShape where
  summand claim data := (Slots.slotsNative routing input lanes).summand claim (view.trace data)
  degreeOf_summand_le claim data :=
    (Slots.slotsNative routing input lanes).degreeOf_summand_le claim (view.trace data)
  values data := (Slots.slotsNative routing input lanes).values (view.trace data)
  term := (Slots.slotsNative routing input lanes).term

/-- The record after the configured prefix. It keeps the native exit for replay, while
the cycle batch uses the five folds, the shared slot point and the pending residual. -/
structure SlotRecord (view : BridgeView O) where
  /-- The earlier native claims, including the outer cycle point. -/
  input : Slots.Input ⟨view.logT⟩
  /-- The coefficients of the lane factors. -/
  lanes : Fin 2 → F128
  /-- The exit, final point, batching coefficients, folds and residual. -/
  result : PrefixOutput Slots.slotsShape (gatherShapes view.sourceCount)

/-- The cycle router reads both points and the five folds of the same native run. -/
def SlotRecord.projectInput (record : SlotRecord view) : Cycles.Input view.admitted :=
  ⟨record.input.cyclePoint, record.result.1, record.result.2.2.1⟩

/-- The gather and the native cycle batch start from the same slot output. -/
def SlotRecord.pending (record : SlotRecord view) :=
  pendingOfPrefix Slots.slotsShape view.sourceCount record.result

/-- The configured slot batch over the whole commitment. Hold the output of registration
fixed, draw the two lane coefficients, and batch the resulting claim with the gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def registeredSlots (view : BridgeView O)
    (routing : Slots.NativeRouting ⟨view.logT⟩ (bitsOracle view.admitted))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount) :
    Choreo.OracleScript (Slots.Input ⟨view.logT⟩) O (SlotRecord view) O
      (Slots.prefixedProtocolSpec (gatherShapes view.sourceCount)) Unit Unit :=
  protocol
    input record
    verifier sends challenge lanes : Fin 2 → F128
    run result, oracles data : O ← fun _ =>
      let input : RegisteredSlots view Slots.slotsShape :=
        ⟨![Slots.slotClaim record lanes], coverage⟩
      slotsPrefixProtocol (slotsNativeOnTrace view routing record lanes) view input.weights
        input.projectInput
    output ⟨record, lanes, result⟩, oracles data

end BinaryJoltQed.Piop.Integer.Bridge
