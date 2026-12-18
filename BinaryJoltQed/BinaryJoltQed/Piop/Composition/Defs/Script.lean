import BinaryJoltQed.Piop.Composition.Defs.ScriptSteps

/-!
# The PIOP as one script

`binaryJolt` runs the list of batches `afterCommit` with `Batches.run`, which casts every
continuation to the header schedule. The scripts here write the same protocol as `protocol`
blocks with one `run` line per batch. A batch whose specification depends on earlier claims
runs in the window fixed by the header (`Choreo.recast`). Later batches can use the output
without changing their windows. The header determines the M reservation, the number of
exponent levels and the prime source.

## Main definitions

* `NoRecords.script` runs the batches when no M rank is reserved.
* `Registration.script` runs the batches from coverage through the last opening.
* `LivePlan.singleLevel` and `LivePlan.multipleLevels` run the front, the sparse draw, the
  joint outer batch and registration.
* `afterCommitScript` selects the script from the header.
* `binaryJoltScript` attaches the witness, then runs `afterCommitScript`.

## Main results

`binaryJoltScript_eq` in `Proofs/Script.lean` shows that `binaryJoltScript` is `binaryJolt`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Verifier.Transcript Protocol Hosted Integer Integer.Bridge
open Integer.Records Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape}

/-- **The batches without an M reservation.** The front, registration and record
preparation require no messages or draws. The verifier still runs the outer batch, both
routers, RAM read and value, bytecode and the cycle reduction. Each reserved crossing
family adds a link and port checks. If those records require extra sheets, the verifier
runs the column sum-check before opening the original commitment.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def NoRecords.script (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3) :
    Choreo.OracleScript Unit (original shape) Unit .empty (NoRecords.windows inst).empty.spec :=
  protocol
    input _
    run _ ← fun _ => Integer.emptyFront Unit (original shape) ()
    run outer ← fun _ => NoRecords.outer inst
    run _ ← fun _ => emptyCoverageProtocol 0 Fin.elim0
    run slots ← fun _ => NoRecords.slots inst outer
    run cycles ← fun _ => NoRecords.cycles inst slots
    run _ ← fun _ => emptyRecordPreparation (NoRecords.preparation inst slots cycles)
    run read ← fun _ => NoRecords.read inst slots cycles
    run value ← fun _ => NoRecords.value inst slots cycles read
    run bytecode ← fun _ => NoRecords.bytecode inst mask slots cycles read value
    run _ ← fun _ => NoRecords.reduction inst mask slots cycles read value bytecode
    run NoRecords.lastOpening inst mask slots cycles read value bytecode

/-- **The batches after the joint outer report.** The verifier registers coverage,
runs the slot routers with the gather prefix and the cycle routers with the gather,
then checks advice coverage before drawing the pointer and read coefficients.
RAM read and value precede bytecode, the cycle reduction and the final openings.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def Registration.script {inst : Spec.Instance shape} {bundle : OracleBundle}
    (live : LivePlan inst) (reg : Registration inst bundle) :
    Choreo.OracleScript Unit bundle Unit .empty
      (reg.windows.registered reg.records reg.opening.hasAuxiliary).spec :=
  protocol
    input _
    run coverage ← fun _ => coverageProtocol reg.view reg.view.registration.endpointValues
    run record ← fun _ => slotsWithGather reg.view reg.routing coverage reg.input
    run cycles ← fun _ => (reg.host coverage record).run ()
    run prepared ← fun _ => reg.preparation coverage record cycles
    run read ← fun _ => reg.read coverage record cycles
    run value ← fun _ => reg.value coverage record cycles read
    run bytecode ← fun _ => reg.bytecode coverage record cycles prepared read value
    run _ ← fun _ => reg.reduction live coverage record cycles prepared read value bytecode
    run reg.lastOpening live coverage record cycles prepared read value bytecode

namespace LivePlan

variable {inst : Spec.Instance shape} (live : LivePlan inst)

/-- Registration at the joint outer report, read in the record windows of the header. -/
def registeredScript {bundle : OracleBundle} {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (certificate : PointerCertificateView view) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (opening : ∀ view : BridgeView bundle,
      HostOutput (outerShape view.logT) (live.members split prologue).shapes →
        LastOpening (committedTable view))
    (auxiliary : Bool) (branch : ∀ result, (opening view result).hasAuxiliary = auxiliary) :
    Choreo.OracleScript (HostOutput (outerShape view.logT) (live.members split prologue).shapes)
      bundle Unit .empty
      ((headerWindows shape ⟨inst⟩).registered (recordWindows shape live.integer live.sparse)
        auxiliary).spec :=
  fun result =>
    let registration := live.registration view matched certificate split prologue opening result
    (registration.script live ()).recast
      (live.registered_window view matched certificate split prologue opening auxiliary branch
        result)

/-- **The batches after the sparse draw.** Spartan's outer batch with the sparse members,
then registration on the committed bridge.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outerAndRegistered {bundle : OracleBundle} (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (opening : ∀ prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount,
      ∀ view : BridgeView bundle,
        HostOutput (outerShape view.logT) (live.members split prologue).shapes →
          LastOpening (committedTable view))
    (auxiliary : Bool)
    (branch : ∀ prologue view result, (opening prologue view result).hasAuxiliary = auxiliary) :
    Choreo.OracleScript (SparseOutput Unit (live.front.stage.sparseShape split).drawCount) bundle
      Unit .empty (((headerWindows shape ⟨inst⟩).outer (sparseWindows live.sparse.shape)).followedBy
        ((headerWindows shape ⟨inst⟩).registered (recordWindows shape live.integer live.sparse)
          auxiliary)).spec :=
  protocol
    input prologue
    run _ ← fun _ =>
      live.jointOuter (live.bridge read) (live.bridge_matches read) extend split prologue
    run live.registeredScript (live.bridge read) (live.bridge_matches read)
      (live.bridgeCertificate read) split prologue (opening prologue) auxiliary
      (branch prologue (live.bridge read))

/-- **A single exponent level.** The prover makes no auxiliary commitment.
The verifier opens only the original commitment, with column rounds under sheet growth.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def singleLevel (single : live.front.levels.nonterminalCount = 0) :
    Choreo.OracleScript Unit (original shape) Unit .empty (live.levelMoves false).spec :=
  protocol
    input _
    run front ← fun _ => live.singleLevelFront single
    run _ ← fun _ => live.prologueDraw front
    run live.outerAndRegistered id (fun sheets => (sheets, fun _ => false)) front.2
      (live.originalOpening front.2) false fun _ _ _ => rfl

/-- **Several exponent levels.** The prover commits the auxiliary payload after
the modular check and before the exponent challenges. The verifier checks the pending
auxiliary opening after the original opening.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def multipleLevels (multiple : live.front.levels.nonterminalCount ≠ 0) :
    Choreo.OracleScript Unit (original shape) Unit .empty (live.levelMoves true).spec :=
  protocol
    input _
    run front ← fun _ => live.multilevelFront
    run _ ← fun _ => live.prologueDraw front
    run live.outerAndRegistered Prod.fst id front.2 (live.auxiliaryOpening multiple front.2) true
      fun _ _ _ => rfl

/-- The number of exponent levels selects the script. -/
def script :
    Choreo .oracle (.base (original shape)) .empty Unit Unit Unit
      (liveMoves shape ⟨inst⟩ live.plan live.integer live.sparse live.valid.bounded).spec :=
  if single : live.front.levels.nonterminalCount = 0 then
    (live.singleLevel single ()).recast (live.single_window single)
  else
    (live.multipleLevels single ()).recast (live.multiple_window single)

end LivePlan

/-- The declared M capacities determine whether `shape.bitzPlan` is present.
Without an M reservation the verifier runs `NoRecords.script`. A pinned profile can
reserve M ranks even when all M live counts are zero. In that case the verifier
still runs the arithmetic front.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
`crates/binary-jolt-verifier/src/statement/integer.rs::CheckedInputs::prepared_integer`,
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def afterCommitScript (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3) :
    Choreo .oracle (.base (original shape)) .empty Unit Unit Unit (remainingSpec shape mask) :=
  match selected : shape.bitzPlan with
  | none => (NoRecords.script inst mask ()).recast (NoRecords.script_window inst mask selected)
  | some plan =>
    (livePlan inst mask plan selected).script.recast (live_window inst mask plan selected)

/-- **The PIOP for RV64IM_Zicclsm (mask 3).** The prover commits the witness.
With any M reservation, even at zero live count, the verifier runs the following batches.

1. Use the fixed or sampled prime to check the modular argument, then check the
   exponent argument. A single level uses only the original commitment. With several
   levels the prover commits the auxiliary payload before the exponent challenges.
   `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
   `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream`
2. Draw the sparse coefficients, if any, then one coefficient per auxiliary claim
   on multilevel plans. Run Spartan's outer batch.
   `crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify`,
   `crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::new`,
   `crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`
3. Register coverage and run the slot and cycle routers with the gather.
   `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
   `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
   `crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`
4. Check advice coverage and prepare the record reduction.
   `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
   `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`
5. Run RAM read, RAM value and bytecode. Even a zero-round record member precedes
   the occupied ports.
   `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`
6. Reduce the cycle claims and open the original commitment, then any pending
   auxiliary commitment. Sheet growth defers the family check to the column sum-check.
   `crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
   `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`

Without an M reservation, `NoRecords.script` skips the arithmetic front, sparse draw,
gather and record member. The verifier still rejects native M endpoints and checks
advice coverage with a zero M contribution.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def binaryJoltScript (shape : Spec.Shape) (mask : shape.configuration.mask = 3) :
    Choreo.OracleScript (Spec.Instance shape) .empty Unit .empty (binaryJoltSpec shape mask)
      (Witness shape) Unit :=
  fun inst => (Choreo.attachWitness (In := .empty) (witnessInterface shape) inst).bind fun inst =>
    (afterCommitScript inst mask).mapBundle (OracleMap.snd .empty (original shape))

end BinaryJoltQed.Piop.Composition
