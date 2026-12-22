import BinaryJoltQed.Constraints.Run.Defs.Routes.Epoch1
import BinaryJoltQed.Piop.Composition.Defs.Outer
import BinaryJoltQed.Piop.Composition.Defs.Reduction.Suffix

/-!
# Routing the placed rows through the outer and slot batches

The Variant router counts the committed crossing rows. The Memory router reads RAM
with the committed store increments. These are the same rows as the cycle key links.
The slot prefix sends the pending claims to the registered cycle host.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Integer.Bridge Hosted
open Router.Cycles Protocol
open Reduce.Cycles (TableView)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {view : TableView admitted oracles.bundle}
    {placement : Placement view}


section Outer

variable {logT : ℕ} {bundle : OracleBundle}
    (table : bundle.Data → Fin 448 → Fin (2 ^ logT) → F128)

/-- Interpolate the three factors before multiplying them by the equality polynomial. -/
def routedResidual (tau : Fin (6 + logT) → F128) (data : bundle.Data) :=
  let witness := table data
  let extend := fun factor : Fin 64 → Fin (2 ^ logT) → F128 =>
    MvPolynomial.MLE' ((Protocol.SpartanOuter.rowCycleCube (logT := logT) factor) ∘
      finFunctionFinEquiv.symm)
  let equality := MvPolynomial.MLE' (fun index => Protocol.eq tau (Protocol.bits index))
  equality * (extend (Tables.laneA witness) * extend (Tables.laneB Encoding.theta witness) +
    extend (Tables.laneC Encoding.theta witness))

/-- The terminal sends exactly the three factors that the slot batch consumes. -/
def routedPart (tau : Fin (6 + logT) → F128) :
    NativePart bundle (outerShape logT) where
  summand _ data := boundedPolynomial 3 (routedResidual (bundle := bundle) table tau data)
  degreeOf_summand_le _ data := degreeOf_boundedPolynomial_le 3 (routedResidual (bundle := bundle) table tau data)
  values data point :=
    let fixed : Router.Slots.OuterPoint ⟨logT⟩ :=
      ⟨List.ofFn point, by rw [List.length_ofFn, Nat.add_zero]⟩
    let witness := table data
    ![Router.Slots.outerFactor fixed (Tables.laneA witness),
      Router.Slots.outerFactor fixed (Tables.laneB Encoding.theta witness),
      Router.Slots.outerFactor fixed (Tables.laneC Encoding.theta witness)]
  term point values _ := Protocol.eq tau point * (values 0 * values 1 + values 2)

end Outer

namespace CycleSource

variable (source : CycleSource host placement)

/-- Live rows in family order, with the committed two-word increment on each store. -/
def rows (data : oracles.bundle.Data) : List Constraints.Run.Epoch1.CrossingRow :=
  (source.tables data .load).table.live ++ (source.tables data .store).table.live

/-- Memory and routing read precisely the same committed rows and in the same order. -/
theorem row_ports (data : oracles.bundle.Data) :
    (source.rows data).map Constraints.Run.Epoch1.crossingPort =
      source.records .load data ++ source.records .store data := by
  rw [rows, List.map_append]
  rfl

/-- Public routing depends on whether there is a load reservation. -/
def routes :=
  Router.Slots.canonicalRoutes source.native.configuration admitted.widths
    admitted.lowestAddress.toBitVec ((portGeometry placement.frame).occupied .load)

/-- The outer witness uses the epoch-1 record counts and RAM history. -/
def routed (data : oracles.bundle.Data) :=
  Constraints.Run.Epoch1.routedWitness admitted.widths (fieldTable (source.trace data))
    (source.rows data) source.native.pub source.routes

/-- The native slot routing evaluates the same witness at the outer point and
interpolates the same cycle sources for the five folds.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def routing : Router.Slots.NativeRouting ⟨admitted.logT⟩ oracles.bundle where
  configuration := source.native.configuration
  factorTriple fixed data :=
    let witness := source.routed data
    (Router.Slots.outerFactor fixed (Tables.laneA witness),
      Router.Slots.outerFactor fixed (Tables.laneB Encoding.theta witness),
      Router.Slots.outerFactor fixed (Tables.laneC Encoding.theta witness))
  routeWeight := Router.Slots.configuredWeight source.routes
  foldTable data point router index selector :=
    let bits := fieldTable (source.trace data)
    ∑ cycle, Router.Slots.cycleWeight point cycle *
      (Constraints.Run.Epoch1.source admitted.widths bits (source.rows data) source.native.pub
        source.native.configuration.zicclsm ((portGeometry placement.frame).occupied .load)
        router.toLane index cycle *
        Tables.select admitted.widths bits source.native.pub router.toLane selector cycle)

/-- Run the outer batch with the joint sparse and auxiliary members, when present. -/
def withOuter {shapes : List MemberShape} (members : HostedMembers oracles.bundle shapes)
    (targets : Fin shapes.length → F128)
    (rest : HostOutput (outerShape admitted.logT) shapes → Batches oracles.bundle) :
    Batches oracles.bundle :=
  Batches.step (Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
    hostProtocol (routedPart (bundle := oracles.bundle) source.routed tau) members (Fin.append ![0] targets))
    (PhaseMap.hosted .spartanOuter 2) rest

end CycleSource

/-- The cycle host may also need earlier claims. The statement must keep the exact
slot output, including any pending gather split and port fields. -/
structure SlotBinding (host : JoinHost admitted oracles) where
  /-- Supply the slot result and the earlier claims to the cycle host. -/
  statement : Router.Slots.Virtual.ConfiguredOutput ⟨admitted.logT⟩ host.exit
    host.registered.gathers → host.Statement
  /-- The cycle batch reads this very slot output. -/
  keeps : ∀ output, host.slots (statement output) = output

/-- No other cycle point, slot point or vector of folds can pass through the binding. -/
theorem SlotBinding.input (binding : SlotBinding host)
    (output : Router.Slots.Virtual.ConfiguredOutput ⟨admitted.logT⟩ host.exit
      host.registered.gathers) :
    host.native.view (binding.statement output) =
      Join.cycleInput admitted (Join.slotOutput host.registered.gathers output) := by
  rw [host.sharedInput, binding.keeps]

/-- Both slot routes draw the lane and batch coefficients. With gathers the first six
rounds also include the joint registered claim. -/
def CycleSource.withSlots (source : CycleSource host placement) (binding : SlotBinding host)
    (input : Router.Slots.Input ⟨admitted.logT⟩) (rest : host.Statement → Batches oracles.bundle) :
    Batches oracles.bundle :=
  Batches.applyBatch (Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ source.routing
      host.exit host.registered.gathers) input (PhaseMap.hosted .routerSlots 2)
    (rest ∘ binding.statement)

/-- One original commitment with no M reservation. Load and store gathers still run
whenever their families have reserved ranks. -/
def CycleSource.fromOuter (source : CycleSource host placement) (binding : SlotBinding host)
    (absent : placement.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess view) : Batches oracles.bundle :=
  source.withOuter (shapes := []) noMembers Fin.elim0 fun output =>
    source.withSlots binding (slotInput (domain := ⟨admitted.logT⟩) (shapes := []) output)
      (source.noIntegerScript absent access)

/-- After M coverage registration the crossing prefix and M gathers share the same
slot batch, with the registered cycle host consuming its result. -/
def IntegerSource.fromSlots {bundle : OracleBundle} {bridge : BridgeView bundle}
    (m : MJoin bridge) {placed : Placement (committedTable bridge)}
    (integer : IntegerSource m placed) (binding : SlotBinding m.toJoinHost)
    (certificate : PointerCertificateView bridge) (layout : IntegerLayout placed)
    (access : FrontAccess layout) :
    Batches bundle :=
  integer.checked.withSlots binding layout.front.slots
    (IntegerSource.script m integer certificate layout access)

/-- Registration fixes the coverage output used to prepare the M gather weights. -/
structure RegisteredHost {bundle : OracleBundle} {bridge : BridgeView bundle}
    (placed : Placement (committedTable bridge))
    (coverage : CoverageOutput bridge.logRecords bridge.sourceCount
      bridge.registration.endpointCount) where
  /-- The cycle registration with M first. -/
  join : MJoin bridge
  /-- Its gathers use the actual sampled coverage output. -/
  same : join.coverage = coverage
  /-- The epoch-1 cycle batch on this registration. -/
  integer : IntegerSource join placed
  /-- Transfer the full result of the slot batch into the statement. -/
  binding : SlotBinding join.toJoinHost

/-- Draw the membership point and the gather coefficients on the registered native
endpoints. All remaining stages use the resulting registration. -/
def IntegerLayout.fromCoverage {bundle : OracleBundle} {bridge : BridgeView bundle}
    {placed : Placement (committedTable bridge)} (layout : IntegerLayout placed)
    (register : ∀ coverage, RegisteredHost placed coverage)
    (certificate : PointerCertificateView bridge) (access : FrontAccess layout) :
    Batches bundle :=
  Batches.applyBatch (coverageProtocol bridge) bridge.registration.endpointValues
      (Ledger.coveragePhaseId bridge.logRecords bridge.registration.endpointCount) fun coverage =>
    let registered := register coverage
    IntegerSource.fromSlots registered.join registered.integer registered.binding
      certificate layout access

end BinaryJoltQed.Piop.Composition.Epoch1
