import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
import BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning

/-!
# The bytecode input from honest router and memory openings

The read and value batches open the destination register indicator at different
cycle points. Both use the high five coordinates of the read address.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Memory Reduce.Ports Protocol
open Memory.Read
open private twoPart_right from BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted bundle}

/-- Every port plan reports the seven native read values over the same history. -/
private theorem reported_read_values (config : ReadConfig) (bits : bundle.Data → ReadBits config)
    (plan : PortPlan) (hooks : PortHooks config bundle plan) (output : ConfiguredOutput config plan)
    (data : bundle.Data)
    (reported : (output, data) ∈ configuredOutputLanguage config bundle bits plan hooks) :
    let read := ConfiguredOutput.native plan output
    read.values = portTrueValues config hooks (bits data) data read.p read.γp read.aRam read.r₄ := by
  cases plan with
  | nil => exact reported
  | cons =>
    change PortOutputHolds config bits hooks output.1 output.2 data at reported
    exact reported.values

/-- The read argument selects exactly the register coordinates of the bytecode context. -/
private theorem registerPoint_eq_slice (config : ReadConfig) (address : Fin config.logKRam → F128) :
    Read.registerPoint (config := config) address =
      EvalContext.slice address (config.logKRam - 5) 5 := by
  funext i
  have bound : config.logKRam - 5 + i.val < config.logKRam := by
    have enoughBits : 5 ≤ config.logKRam := config.ramBound
    omega
  unfold EvalContext.slice EvalContext.coord
  rw [dite_eq_left bound]
  rfl

variable (native : Bytecode.NativeConfiguration admitted)
  (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
  (placement : PortPlacement geometry view) (claims : MemoryClaims native placement)
  (occupancy : Bytecode.Occupancy) (data : bundle.Data)

-- Comparing the fifteen openings unfolds both memory projections and the router slot map.
set_option maxHeartbeats 1000000 in
/-- The router supplies ten native openings, the read batch three and the value batch two. -/
private theorem reported_bytecode_openings
    (sameTrace : (valueTables native placement).trace data = fieldTable (trace data))
    (router : claims.router.values = nativeValues native (records data) claims.router.slot
      claims.router.cycle (trace data))
    (reads : (claims.read, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle
      trace (memoryPlan geometry) (readHooks native placement))
    (values : (Value.pendingOutput (valueView native placement claims.router)
      (claims.reads, claims.value), data) ∈ Value.outputLanguage (valueTables native placement)) :
    (claims.bytecode occupancy).base.claims = Bytecode.configuredOpeningsAt admitted native
      (claims.bytecode occupancy).base.points (trace data) := by
  have readValues : claims.reads.values = portTrueValues (readConfig native)
      (readHooks native placement) (trace data) data claims.reads.p claims.reads.γp
      claims.reads.aRam claims.reads.r₄ :=
    reported_read_values (readConfig native) trace (memoryPlan geometry)
      (readHooks native placement) claims.read data reads
  let input := Value.projectInput (valueView native placement claims.router) claims.reads
  have address : input.aRam = claims.reads.aRam := funext fun i => Fin.append_left ..
  have valueValues : claims.value.values = Value.nativeValuesAt (valueTables native placement)
      claims.reads.aRam input.p claims.value.r₅ data := by
    rw [← address]
    exact values.1
  have write : Value.writeAddressTable (valueTables native placement) data claims.reads.aRam =
      Router.Cycles.cycleFactor admitted (Tables.rdWa admitted.widths (fieldTable (trace data))
        native.pub) (Value.registerPoint (valueTables native placement) claims.reads.aRam) := by
    funext cycle
    unfold Value.writeAddressTable
    rw [sameTrace]
    rfl
  have store : Value.storeTable (valueTables native placement) data =
      Tables.store admitted.widths (fieldTable (trace data)) native.pub := by
    funext cycle
    unfold Value.storeTable
    rw [sameTrace]
    rfl
  simp only [MemoryClaims.bytecode, router, readValues, valueValues, Read.portTrueValues,
    Read.trueValues, registerPoint_eq_slice, twoPart_right, Value.nativeValuesAt, write, store,
    Bytecode.configuredOpeningsAt, EvalContext.factorPoint_eq_slice]
  rfl

/-- The honest openings, entry and halt equations, and mirror tests give the bytecode input. -/
theorem memory_bytecode_input
    (sameTrace : (valueTables native placement).trace data = fieldTable (trace data))
    (router : claims.router.values = nativeValues native (records data) claims.router.slot
      claims.router.cycle (trace data))
    (reads : (claims.read, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle
      trace (memoryPlan geometry) (readHooks native placement))
    (values : (Value.pendingOutput (valueView native placement claims.router)
      (claims.reads, claims.value), data) ∈ Value.outputLanguage (valueTables native placement))
    (entry : EntryPc admitted.widths (fieldTable (trace data)) native.pub)
    (halt : Constraints.Run.FinalRowHalts native.configuration admitted.widths native.pub
      admitted.statement.panic)
    (mirrors : Bytecode.BytecodeMirrorsVanish admitted (trace data) claims.router.cycle)
    (advice : native.configuration.adv = true →
      (claims.bytecode occupancy).adviceClaim.value = EvalContext.mleAt claims.router.cycle
        (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.adviceRowTable native)))
    (straddle : occupancy.straddle = true →
      (claims.bytecode occupancy).straddleValue.value = EvalContext.mleAt claims.router.cycle
        (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.straddleRowTable native))) :
    (claims.bytecode occupancy, trace data) ∈ Bytecode.configuredInputLanguage admitted native
      occupancy := by
  have checked : Bytecode.configuredHaltCheck admitted native = true := by
    obtain ⟨_, f, hf, _, selected, immediate, registers⟩ := halt
    unfold Bytecode.configuredHaltCheck
    rw [hf]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨⟨selected, immediate⟩, registers⟩
  have openings := reported_bytecode_openings native trace records placement claims occupancy data
    sameTrace router reads values
  refine ⟨checked, (Bytecode.configured_identity_iff_openings admitted native occupancy
    (claims.bytecode occupancy) (trace data) checked).mpr
      ⟨⟨openings, advice, straddle⟩, ?_⟩, mirrors⟩
  change EntryPc admitted.widths (fieldTable (trace data)) admitted.pub at entry
  unfold Bytecode.entryResidualAt
  exact Finset.sum_eq_zero fun i _ => by rw [entry i, sub_self, mul_zero]

end BinaryJoltQed.Piop.Composition
