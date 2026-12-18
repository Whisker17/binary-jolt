import BinaryJoltQed.Piop.Composition.Defs.Recast
import BinaryJoltQed.Piop.Composition.Proofs.ScriptWindows

/-!
# The batches of the composed script

A batch of `binaryJoltScript` can use claims from earlier batches. When the specification
depends on those claims, `Choreo.recast` places the batch in the window fixed by the header.

## Main definitions

* `outerCheck`, `ramRead` and `ramValue` are the Spartan outer batch and the two RAM batches.
* `NoRecords.bytecode`, `NoRecords.reduction` and `NoRecords.lastOpening` place the closing
  batches in their windows when the header reserves no M ranks.
* `Registration.preparation`, `Registration.bytecode`, `Registration.reduction` and
  `Registration.lastOpening` do the same after registration.
* `LivePlan.singleLevelFront`, `LivePlan.multilevelFront`, `LivePlan.prologueDraw` and
  `LivePlan.jointOuter` place the front, the sparse draw and the joint outer batch.

## Main results

The windows are proved in `Proofs/ScriptWindows.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Verifier.Transcript Protocol Hosted Integer
open Integer.Bridge Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape}

section

variable {admitted : Verifier.Admitted} {bundle : OracleBundle} {view : TableView admitted bundle}
  {geometry : PortGeometry}

/-- Spartan's outer batch draws the equality point, then runs the cubic Sum-check with the
hosted members. The native claim is zero.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outerCheck {domain : Slots.TraceDomain} {oracles : Slots.MachineOracles domain}
    (tables : Slots.MachineTables oracles) (load : Bool) {shapes : List MemberShape}
    (members : HostedMembers oracles.bundle shapes) (targets : Fin shapes.length → F128) :
    Choreo .oracle (.base oracles.bundle) oracles.bundle Unit Unit
      (HostOutput (outerShape domain.logT) shapes)
      (OracleProtocolSpec.challenge (Fin (6 + domain.logT) → F128)
        (hostProtocolSpec (outerShape domain.logT) shapes)) :=
  Choreo.challenge (Fin (6 + domain.logT) → F128) fun tau =>
    hostProtocol (outerNative tables load tau) members (Fin.append ![0] targets)

/-- The RAM read batch at the router's slot and cycle points.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def ramRead (native : Memory.Bytecode.NativeConfiguration admitted)
    (placement : PortPlacement geometry view) (trace : bundle.Data → BitTable admitted)
    (router : RouterClaims admitted geometry) :
    Choreo .oracle (.base bundle) bundle Unit Unit
      (Memory.Read.ConfiguredOutput (readConfig native) (memoryPlan geometry))
      (Memory.Read.configuredProtocolSpec (memoryPlan geometry) (readConfig native).logKRam
        (readConfig native).logT) :=
  Memory.Read.configuredProtocol (readConfig native) bundle trace (memoryPlan geometry)
    (readHooks native placement)
    (Memory.Read.projectConfiguredInput (memoryPlan geometry) id (fun _ _ => 0)
      ⟨router.slot, router.cycle, router.values.rs1, router.values.rs2, router.values.rdPre,
        router.values.ramRead⟩)

/-- The RAM value batch at the read point.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def ramValue (native : Memory.Bytecode.NativeConfiguration admitted)
    (placement : PortPlacement geometry view) (router : RouterClaims admitted geometry)
    (read : Memory.Read.ConfiguredOutput (readConfig native) (memoryPlan geometry)) :
    Choreo .oracle (.base bundle) bundle Unit Unit
      (Memory.Read.ReadOutput (readConfig native) × Memory.Value.ValueClaims
        (valueTables native placement))
      (Memory.Value.valueEvaluationProtocolSpec (valueTables native placement).logT
        (valueTables native placement).portCount) :=
  Memory.Value.recordProtocol _ (valueView native placement router)
    (Memory.Read.ConfiguredOutput.native (memoryPlan geometry) read)

end

namespace NoRecords

variable (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3)

/-- Spartan's outer batch with no sparse member.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outer :
    Choreo .oracle (.base (original shape)) (original shape) Unit Unit
      (HostOutput (outerShape (nativeContext inst).logT) []) ((windows inst).outer []).spec :=
  outerCheck (tables inst) ((geometry inst).occupied .load) noMembers Fin.elim0

/-- The slot routers without a gather.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def slots (outer : HostOutput (outerShape (nativeContext inst).logT) []) :
    Choreo .oracle (.base (original shape)) (original shape) Unit Unit (SlotOutput inst)
      (Slots.configuredProtocolSpec []) :=
  Slots.configuredProtocol _
    (Slots.NativeRouting.configured (tables inst) ((geometry inst).occupied .load)) []
    noMembers (slotInput (domain := ⟨(nativeContext inst).logT⟩) (shapes := []) outer)

/-- The five native routers and the occupied links.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def cycles (slots : SlotOutput inst) :
    Choreo .oracle (.base (original shape)) (original shape) Unit Unit (CycleOutput inst)
      (windows inst).cyclesOnly.spec :=
  Cycles.configuredProtocol (nativeContext inst) _
    (withoutGather (nativeConfiguration inst) (trace inst) inst.decodeStraddle (placement inst)
      (cycleInput inst slots)) none ()

/-- The RAM read batch at the router claims. -/
def read (slots : SlotOutput inst) (cycles : CycleOutput inst) :=
  ramRead (nativeConfiguration inst) (placement inst) (trace inst) (router inst slots cycles)

/-- The RAM value batch at the router claims and the read point. -/
def value (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst) :=
  ramValue (nativeConfiguration inst) (placement inst) (router inst slots cycles) read

/-- The bytecode batch at the fifteen native claims and the port claims, with no integer
member.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def bytecode (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst)
    (value : ValueOutput inst) :
    Choreo .oracle (.base (original shape)) (original shape) Unit Unit
      (host inst mask).batch.Output ((windows inst).bytecode []).spec :=
  let claims := claims inst slots cycles read value
  ((host inst mask).batch.run
    ⟨claims.bytecode (host inst mask).occupancy, (), claims.ports⟩).recast
    (bytecode_window inst mask)

/-- The claims of the cycle reduction after the bytecode batch. -/
abbrev Reduced (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst)
    (value : ValueOutput inst) (output : (host inst mask).batch.Output) : Type :=
  let claims := claims inst slots cycles read value
  CyclesOutput (view inst) (claims.reductionShape none [] (tensors inst mask claims output))

/-- The cycle reduction of the native claims, the load increment, the shared cells and the
port claims.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def reduction (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst)
    (value : ValueOutput inst) (output : (host inst mask).batch.Output) :
    Choreo .oracle (.base (original shape)) (original shape) Unit Unit
      (Reduced inst mask slots cycles read value output)
      ((windows inst).reduction ((windows inst).added false)
        (0 + (windows inst).portCount)).spec :=
  let claims := claims inst slots cycles read value
  let tensors := tensors inst mask claims output
  (reduceCycles (view inst) _ (claims.reductionInput ((host inst mask).batch.addressOutput output)
    none [] tensors)).recast
    (claims.reduction_window none [] tensors (shared inst slots cycles read value)
      (port_size inst mask claims output))

/-- The verifier opens the original commitment directly unless the port claims
require extra sheets. In that case it runs the column sum-check first.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def lastOpening (slots : SlotOutput inst) (cycles : CycleOutput inst) (read : ReadOutput inst)
    (value : ValueOutput inst) (output : (host inst mask).batch.Output) :
    Choreo.OracleScript (Reduced inst mask slots cycles read value output) (original shape) Unit
      .empty
      (((windows inst).opening (0 + (windows inst).portCount) false).followedBy .done).spec :=
  let claims := claims inst slots cycles read value
  let tensors := tensors inst mask claims output
  fun reduced => ((opening inst).script _ reduced).recast
    (claims.opening_window none [] tensors (opening inst) (port_size inst mask claims output))

end NoRecords

namespace Registration

variable {inst : Spec.Instance shape} {bundle : OracleBundle} (reg : Registration inst bundle)
  (live : LivePlan inst) (coverage : reg.Coverage) (record : SlotRecord reg.view)
  (cycles : reg.CycleOutput coverage record) (prepared : reg.Prepared) (readClaims : reg.ReadOutput)
  (valueClaims : reg.ValueOutput)
  (output : (reg.bytecodeHost coverage record prepared).batch.Output)

/-- The verifier checks the advice coverage equation before drawing the certificate
and read coefficients, even when the live prefix is empty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def preparation :
    Choreo .oracle (.base bundle) bundle Unit Unit reg.Prepared reg.records.preparation.spec :=
  (Ledger.prepareSharedRecords reg.view reg.certificate (reg.router coverage record cycles).cycle
    reg.reads.length ((reg.host coverage record).projectInput cycles.1)).recast
    reg.preparation_window

/-- The RAM read batch at the router claims. -/
def read :=
  ramRead reg.view.bytecode reg.placement reg.view.trace (reg.router coverage record cycles)

/-- The RAM value batch at the router claims and the read point. -/
def value := ramValue reg.view.bytecode reg.placement (reg.router coverage record cycles) readClaims

/-- The record member precedes the port members even when it has zero rounds.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def bytecode :
    Choreo .oracle (.base bundle) bundle Unit Unit
      (reg.bytecodeHost coverage record prepared).batch.Output
      (reg.windows.bytecode [reg.records.member]).spec :=
  ((reg.bytecodeHost coverage record prepared).batch.run
    (reg.projected coverage record cycles prepared readClaims valueClaims).1).recast
    (reg.bytecode_window coverage record prepared)

/-- The claims of the cycle reduction after the bytecode batch. -/
abbrev Reduced : Type :=
  CyclesOutput (committedTable reg.view)
    ((reg.claims coverage record cycles readClaims valueClaims).reductionShape
      (reg.projected coverage record cycles prepared readClaims valueClaims).2
      (reg.integer live coverage record prepared output)
      (reg.tensors coverage record cycles prepared readClaims valueClaims output))

/-- The cycle reduction of the native claims, the added columns, the pointer and advice claims
and the port claims.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def reduction :
    Choreo .oracle (.base bundle) bundle Unit Unit
      (reg.Reduced live coverage record cycles prepared readClaims valueClaims output)
      (reg.windows.reduction (reg.windows.added (if reg.records.reads = 0 then false else true))
        (reg.records.mirrors + 1 + reg.records.advice + reg.windows.portCount)).spec :=
  let claims := reg.claims coverage record cycles readClaims valueClaims
  (reduceCycles (committedTable reg.view) _ (claims.reductionInput
    ((reg.bytecodeHost coverage record prepared).batch.addressOutput output)
    (reg.projected coverage record cycles prepared readClaims valueClaims).2
    (reg.integer live coverage record prepared output)
    (reg.tensors coverage record cycles prepared readClaims valueClaims output))).recast
    (reg.reduction_window live coverage record cycles prepared readClaims valueClaims output)

/-- The verifier opens the original commitment, then any pending auxiliary commitment.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def lastOpening :
    Choreo.OracleScript
      (reg.Reduced live coverage record cycles prepared readClaims valueClaims output) bundle Unit
      .empty
      ((reg.windows.opening (reg.records.mirrors + 1 + reg.records.advice + reg.windows.portCount)
        reg.opening.hasAuxiliary).followedBy .done).spec :=
  fun reduced => (reg.opening.script _ reduced).recast
    (reg.opening_window live coverage record cycles prepared readClaims valueClaims output)

end Registration

namespace LivePlan

open Integer.Records

variable {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The single-level front uses the selected prime source and no auxiliary commitment.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def singleLevelFront (single : live.front.levels.nonterminalCount = 0) :
    Choreo .oracle (.base live.front.stage.bundle) live.front.stage.bundle Unit Unit
      (Unit × live.front.stage.Split)
      (frontMoves live.plan live.sparse live.valid.bounded false).spec :=
  match prime : live.plan.prime with
  | .fixed => (live.front.stage.singleFront single (fixedSource live.plan.rank) ()).recast
    (live.single_fixed_window prime)
  | .sampled choice =>
    (live.front.stage.idealSingleFront single (idealInterval live.plan.rank choice) ()).recast
      (live.single_sampled_window prime)

/-- For either prime source, the prover commits the multilevel payload before
the exponent challenges.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` -/
def multilevelFront :
    Choreo .oracle (.base live.front.stage.bundle) live.front.stage.extended Unit Unit
      (Unit × live.front.stage.Split)
      (frontMoves live.plan live.sparse live.valid.bounded true).spec :=
  match prime : live.plan.prime with
  | .fixed => (live.front.stage.bitzFront (fixedSource live.plan.rank) ()).recast
    (live.multiple_fixed_window prime)
  | .sampled choice =>
    (live.front.stage.idealBitzFront (idealInterval live.plan.rank choice) ()).recast
      (live.multiple_sampled_window prime)

/-- The verifier draws sparse coefficients for comparisons, decoders and sign extensions,
then one coefficient per auxiliary claim on multilevel plans. It skips an empty vector.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new` -/
def prologueDraw {bundle : OracleBundle} (front : Unit × live.front.stage.Split) :
    Choreo .oracle (.base bundle) bundle Unit Unit
      (SparseOutput Unit (live.front.stage.sparseShape front.2).drawCount)
      (Moves.batch (sparseDrawProtocolSpec live.sparse.shape.drawCount)).spec :=
  (sparseDraw Unit bundle (live.front.stage.sparseShape front.2).drawCount front.1).recast
    (live.prologue_window front.2)

/-- Spartan's outer batch with the sparse members.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def jointOuter {bundle : OracleBundle} {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    Choreo .oracle (.base bundle) bundle Unit Unit
      (HostOutput (outerShape view.logT) (live.members split prologue).shapes)
      ((headerWindows shape ⟨inst⟩).outer (sparseWindows live.sparse.shape)).spec :=
  let members := live.members split prologue
  (outerCheck (machineTables (bundle := bundle) view.bytecode view.trace view.straddles)
    view.straddleLoad (projectMembers (bundle := bundle) (extended := live.front.stage.extended)
      extend members.members) members.claims).recast
    (live.outer_window view matched split prologue)

end LivePlan

end BinaryJoltQed.Piop.Composition
