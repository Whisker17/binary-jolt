import BinaryJoltQed.Piop.Composition.Defs.Batches
import BinaryJoltQed.Piop.Composition.Defs.Reduction.Finish
import BinaryJoltQed.Piop.Composition.Defs.Memory.Hosted
import BinaryJoltQed.Piop.Ledger.Defs.Protocol
import BinaryJoltQed.Piop.Composition.Defs.Reduction.Physical

/-!
# From the checked cycle batch through the last opening

The M reservation selects the continuation. The branch with M prepares the shared
pointer certificate first. The branch without M still runs the joint bytecode host
and all occupied crossing members, even if only the store is present.

## Main definitions

* `withoutInteger` continues from a checked cycle output when no M ranks are reserved.
* `withInteger` checks M coverage, opens the pointer, advice and crossing claims in order.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript Router.Cycles
open Integer Integer.Bridge Reduce.Cycles
open Reduce.Ports.Epoch1 (crossingShapes)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

/-- No binary-product or Xbigint draws follow the crossing weights for masks 0–3. -/
theorem CycleSource.afterBatch_shape (source : CycleSource host placement) :
    host.productShape = [] ∧ host.registered.bigintDrawCount = none := by
  have products : host.registered.products.map Join.Provider.kind = [] :=
    host.registered.products_kind.trans (congrArg Join.Families.binaryKinds source.families)
  have big : host.registered.bigint.map Join.Provider.kind = none :=
    host.registered.bigint_kind.trans (congrArg Join.Families.bigintKind source.families)
  have noProducts : host.registered.products = [] := List.map_eq_nil_iff.mp products
  have noBig : host.registered.bigint = none := by simpa using big
  simp [JoinHost.productShape, Join.Registered.bigintDrawCount, noProducts, noBig]

/-- The only possible post-batch draw is the vector of crossing weights.
It follows the optional links and the batching coefficients.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def CycleSource.postPhases (_source : CycleSource host placement) :
    PhaseMap host.afterBatchSpec :=
  fun _ => some ⟨.routerCycles, 0, .draw (1 + host.phase.isSome.toNat)⟩

/-- Run the checked batch and pass its own output to the continuation. -/
def CycleSource.staged (source : CycleSource host placement) (statement : host.Statement)
    (rest : CycleResult host source.links placement → Batches oracles.bundle) :
    Batches oracles.bundle :=
  Batches.applyBatch source.run statement
    (PhaseMap.append _ _ (PhaseMap.hosted .routerCycles (1 + host.phase.isSome.toNat))
      (PhaseMap.append _ _ source.postPhases (fun node => node.val.elim))) rest

/-- With no M reservation the earlier checked router has already checked advice
coverage. No record claim precedes the crossing fields. -/
def withoutInteger (source : CycleSource host placement)
    (absent : placement.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess view)
    (cycle : CycleResult host source.links placement) : Batches oracles.bundle :=
  source.withMemory cycle fun claims _ =>
    source.withBytecode cycle claims [] fun output =>
      source.finish cycle claims output.address
        (fun present => False.elim (Bool.false_ne_true (absent.symm.trans present)))
        output.ports.draws output.ports.point output.ports.fields (.original access)

variable {bundle : OracleBundle} {bridge : BridgeView bundle}
    (m : MJoin bridge) {placed : Placement (committedTable bridge)}
    (integer : IntegerSource m placed)

include m integer in
/-- M is registered exactly on the branch with a reserved integer pointer. -/
theorem integer_present : placed.frame.placement.integer.isSome = true := by
  have h := m.toJoinHost.registered.integer_present.trans
    (congrArg Join.Families.integer integer.checked.families)
  rw [m.integer_eq] at h
  exact h.symm

/-- Queries for the original cells and, only for a multilevel front, the auxiliary
partial table. The presence proof refers to the actual joint outer report. -/
structure FrontAccess {placed : Placement (committedTable bridge)}
    (layout : IntegerLayout placed) where
  /-- Query the columns of the original commitment. -/
  original : Openings.ColumnAccess (committedTable bridge)
  /-- The original query reads the cells of the placed commitment. -/
  agrees : original.Agrees
  /-- A multilevel front reports all 128 partials at the auxiliary member's point. -/
  present : layout.front.stage.levels.nonterminalCount ≠ 0 →
    (layout.front.stage.pendingOpening (nativeShape := outerShape bridge.logT)
      layout.front.split layout.front.batch layout.front.output).isSome = true

/-- The pending partials and their coordinates come from the same outer report as the
slot and advice claims. A one-level front has no auxiliary opening.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def FrontAccess.opening {placed : Placement (committedTable bridge)}
    {layout : IntegerLayout placed} (access : FrontAccess layout) :
    LastOpening (committedTable bridge) :=
  if one : layout.front.stage.levels.nonterminalCount = 0 then .original access.original
  else
    let front := layout.front
    let pending := (front.stage.pendingOpening (nativeShape := outerShape bridge.logT)
      front.split front.batch front.output).get (access.present one)
    let coordinates := List.ofFn pending.columns ++ List.ofFn pending.rows
    .both (highBits := front.stage.levels.payloadVariables - 7) access.original
      ⟨fun index => coordinates.getD (7 + index.val) 0, pending.partials⟩
      ((partialMap front.stage.levels).comp (front.queries.payload one))

/-- M coverage uses the pushed weights of the same joined output. The pointer reads
precede the advice claims and then the crossing claims in the family reduction.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def withInteger (certificate : PointerCertificateView bridge)
    (layout : IntegerLayout placed)
    (access : FrontAccess layout)
    (cycle : CycleResult m.toJoinHost integer.checked.links placed) : Batches bundle :=
  let after := cycle.after
  let reads := Integer.Bridge.readPlan bridge
  let point := m.toJoinHost.cyclePoint after.output
  Batches.applyBatch (Ledger.prepareSharedRecords bridge certificate point reads.length)
      (m.mInput after.output after.outcome)
      (Ledger.recordPhaseId bridge certificate reads.length) fun prepared =>
    integer.checked.withMemory cycle fun claims _ =>
      integer.checked.withBytecode cycle claims [integerRecord m after prepared.2] fun output =>
        let pointer := integerTensors m after prepared.2
          (shapes := crossingShapes (.ofPlaced placed.frame)) output.hosted
        let advice := layout.front.endpoints.advice.map (layout.physical.adviceClaim (committedTable bridge))
        integer.checked.finish cycle claims output.address
          (fun _ => ⟨integerColumn m after prepared.2, pointer ++ advice⟩)
          output.ports.draws output.ports.point output.ports.fields access.opening

/-- The entire cycle-to-opening suffix with no integer coverage registration. -/
def CycleSource.noIntegerScript (source : CycleSource host placement)
    (absent : placement.frame.placement.integer.isSome = false)
    (access : Openings.ColumnAccess view) (statement : host.Statement) : Batches oracles.bundle :=
  source.staged statement (withoutInteger source absent access)

/-- The entire cycle-to-opening suffix of a registered M instance. -/
def IntegerSource.script (certificate : PointerCertificateView bridge)
    (layout : IntegerLayout placed) (access : FrontAccess layout)
    (statement : m.toJoinHost.Statement) : Batches bundle :=
  integer.checked.staged statement (withInteger m integer certificate layout access)

end BinaryJoltQed.Piop.Composition.Epoch1
