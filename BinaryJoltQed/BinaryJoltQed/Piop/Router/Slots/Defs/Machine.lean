import BinaryJoltQed.Piop.Router.Cycles.Defs.Native
import BinaryJoltQed.Piop.Router.Slots.Defs.Languages
import BinaryJoltQed.Piop.Router.Slots.Defs.Tensor

/-!
# Router slots on the configured machine tables

The outer factors and the five public weights use the same route tensor. The factors and
the five folds read the same trace, public rows and live records. The trace exponent fixes
the cycle domain. The configured placement supplies the chunk widths and public rows, since
an M program can have rows that an RV64I program cannot encode.

## Main definitions

* `MachineOracles` projects the trace from the full witness bundle.
* `MachineTables` specifies the public layout and how to read the trace and straddle records.
* `MachineTables.ofAdmission` takes the configured rows and layout from public admission.
* `configuredWeight` evaluates the route tensor at the slot point.
* `NativeRouting.configured` builds the native batch for either StraddleLoad occupancy.
* `factorAt` and `MachineTables.foldAt` evaluate the tables directly.

## Main results

`Statements.lean` relates these evaluations to the two languages and states the routing
identity and the final check for both occupancies.

## References

* `crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream`
* `crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::weight`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open CPoly Interactive Sumcheck
open BinaryJoltQed.Protocol (Router EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The trace projection of the configured witness. The cycle domain is independent of the
program encoding, so the same projection works for the base and configured catalogues. -/
structure MachineOracles (domain : TraceDomain) where
  /-- The full witness, including the record sheets. -/
  bundle : OracleBundle
  /-- The 256 trace bits of each cycle. -/
  trace : bundle.Data → Fin (2 ^ domain.logT) → Fin 256 → Bool

/-- Use the cycle batch's trace projection when the two batches share its oracles. -/
def MachineOracles.ofCycles {admitted : Admitted} (oracles : Cycles.ConfiguredOracles admitted) :
    MachineOracles admitted :=
  ⟨oracles.bundle, oracles.trace⟩

variable {domain : TraceDomain} {oracles : MachineOracles domain}

/-- The Boolean trace embedded in the field, as in `Piop.fieldTable`. -/
def MachineOracles.bits (oracles : MachineOracles domain) (data : oracles.bundle.Data) :
    Fin (2 ^ domain.logT) → Fin 256 → F128 :=
  fun cycle column => Protocol.Tables.ofBool (oracles.trace data cycle column)

/-- The configured public rows and the live records decoded from the oracle data. The trace
projection supplies the cycle rows. The other sheets can affect both the record counts and
the RAM history.
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for` -/
structure MachineTables (oracles : MachineOracles domain) where
  /-- The admitted extension flags determine the catalogues and the Memory source width. -/
  configuration : Bytecode.Configuration
  /-- The trace chunks of the configured placement. -/
  widths : Protocol.Layout.ChunkWidths
  /-- The public rows encoded against the configured catalogues. -/
  pub : Protocol.Tables.PublicRows (Protocol.Tables.logKRam widths)
    (Protocol.Tables.logKBytecode widths)
  /-- The lowest RAM byte address determines the address wires. -/
  lowestAddress : BitVec 64
  /-- The protected RAM word intervals of the public memory layout. -/
  protectedWords : List (ℕ × ℕ)
  /-- The live load and store records decoded from the family sheets. -/
  records : oracles.bundle.Data → List Rv64i.StraddleRecord

/-- Read the configured layout and public rows from the same admission. The placement
can split addresses into different chunks from the initial layout. The two equalities
identify their RAM and bytecode address spaces so the public rows can be reindexed.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs` -/
def MachineTables.ofAdmission (oracles : MachineOracles domain)
    {registration : Spec.Registration} (checked : Spec.Admitted registration domain.logT)
    (ramWidth : checked.base.logKRam = Protocol.Tables.logKRam checked.widths)
    (bytecodeWidth : checked.base.logKBytecode = Protocol.Tables.logKBytecode checked.widths)
    (records : oracles.bundle.Data → List Rv64i.StraddleRecord) : MachineTables oracles where
  configuration := registration.configuration
  widths := checked.widths
  pub := cast (congrArg₂ Protocol.Tables.PublicRows ramWidth bytecodeWidth) checked.base.pub
  lowestAddress := checked.base.lowestAddress.toBitVec
  protectedWords := checked.base.protectedWords
  records := records

/-- The factor for idle slots. On the Boolean cube it selects the unique extension with
every unused slot zero, so each source and selector pair contributes once.
`crates/binary-jolt-verifier/src/public/routes.rs::idle_slots_for` -/
def idleWeight (zicclsm : Bool) (router : Router) (point : Fin slotCount → F128) : F128 :=
  ∏ slot : Fin slotCount,
    if (∃ bit, sourceSlot zicclsm router bit = slot) ∨ (∃ bit, selectSlot router bit = slot)
    then 1 else 1 + point slot

/-- The weight of a router at the slot point. Each route contributes its column weight
times the equality weights of its source and selector.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::weight` -/
def configuredWeight {configuration : Bytecode.Configuration}
    (routes : Constraints.Run.ConfiguredRoutes configuration) (rowPoint : Fin 6 → F128)
    (coefficients : Fin 2 → F128) (point : Fin slotCount → F128) (router : Router) : F128 :=
  idleWeight configuration.zicclsm router point *
    ∑ column, ∑ source, ∑ selector,
      Protocol.Tables.ofBool (routes.route router.toLane column source selector) *
        EvalContext.laneWeight rowPoint (coefficients 0) (coefficients 1)
          Protocol.Encoding.theta column.val *
        Protocol.eq (fun bit => point (sourceSlot configuration.zicclsm router bit))
          (Protocol.bits source) *
        Protocol.eq (fun bit => point (selectSlot router bit)) (Protocol.bits selector)

/-- The 448 routed columns of the outer witness, including the control correction. -/
def MachineTables.witness (tables : MachineTables oracles) (straddleLoad : Bool)
    (data : oracles.bundle.Data) : Fin 448 → Fin (2 ^ domain.logT) → F128 :=
  Constraints.Run.routedWitness tables.widths (oracles.bits data)
    (tables.records data) tables.pub
    (canonicalRoutes tables.configuration tables.widths tables.lowestAddress straddleLoad)

/-- Evaluate a lane factor after all row and cycle challenges have been fixed. This is
`SpartanOuter.restrictedFactor` with no free coordinates, on the configured cycle domain. -/
def outerFactor (fixed : OuterPoint domain)
    (factor : Fin 64 → Fin (2 ^ domain.logT) → F128) : F128 :=
  (Spartan.restrictTable (fun index => Protocol.SpartanOuter.rowCycleCube (logT := domain.logT)
    factor (finFunctionFinEquiv.symm index)) fixed.val 0 fixed.property).eval Fin.elim0

/-- The native routing with the public occupancy bit `straddleLoad`. Variant reads both record
counts. Memory reads the RAM history with record increments, and its third word supplies
`Inc` only when the load family is present. The same bit selects the crossing-load routes.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def NativeRouting.configured (tables : MachineTables oracles) (straddleLoad : Bool) :
    NativeRouting domain oracles.bundle where
  configuration := tables.configuration
  factorTriple fixed data :=
    let witness := tables.witness straddleLoad data
    (outerFactor fixed (Protocol.Tables.laneA witness),
      outerFactor fixed (Protocol.Tables.laneB Protocol.Encoding.theta witness),
      outerFactor fixed (Protocol.Tables.laneC Protocol.Encoding.theta witness))
  routeWeight := configuredWeight
    (canonicalRoutes tables.configuration tables.widths tables.lowestAddress straddleLoad)
  foldTable data cyclePoint router source selector :=
    let bits := oracles.bits data
    ∑ cycle, cycleWeight cyclePoint cycle *
      (Constraints.Run.source tables.widths bits (tables.records data) tables.pub
          tables.configuration.zicclsm straddleLoad router.toLane source cycle *
        Protocol.Tables.select tables.widths bits tables.pub router.toLane selector cycle)

/-- The value of a lane factor at the outer point, interpolating first over cycles and
then over the 64 rows. -/
def factorAt (input : Input domain)
    (factor : Fin 64 → Fin (2 ^ domain.logT) → F128) : F128 :=
  EvalContext.mleAt input.rowPoint fun row => EvalContext.mleAt input.cyclePoint (factor row)

/-- The cycle sum behind one fold claim. At each cycle interpolate the source and selector
separately at their slots of the shared point, then multiply them.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` -/
def MachineTables.foldAt (tables : MachineTables oracles) (straddleLoad : Bool)
    (data : oracles.bundle.Data) (output : Output domain) (router : Router) : F128 :=
  let bits := oracles.bits data
  let source := Constraints.Run.source tables.widths bits (tables.records data) tables.pub
    tables.configuration.zicclsm straddleLoad router.toLane
  let selector := Protocol.Tables.select tables.widths bits tables.pub router.toLane
  let sourcePoint := fun bit =>
    output.claims.slotPoint (sourceSlot tables.configuration.zicclsm router bit)
  let selectorPoint := fun bit => output.claims.slotPoint (selectSlot router bit)
  ∑ cycle, cycleWeight output.input.cyclePoint cycle *
    EvalContext.mleAt sourcePoint (fun index => source index cycle) *
    EvalContext.mleAt selectorPoint (fun index => selector index cycle)

end BinaryJoltQed.Piop.Router.Slots
