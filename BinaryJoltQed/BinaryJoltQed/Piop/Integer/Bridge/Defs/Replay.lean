import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured
import BinaryJoltQed.Piop.Integer.Defs.StageReplay
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Transcript
import BinaryJoltQed.Piop.Router.Cycles.Defs.Configured
import BinaryJoltQed.Piop.Router.Cycles.Defs.Transcript
import BinaryJoltQed.Piop.Router.Slots.Defs.Gathers
import BinaryJoltQed.Piop.Router.Slots.Defs.Transcript

/-!
# Replay of the integer bridge

The verifier reads the decoded proof and requests each challenge at its declared length. Each program
below builds the absorbs and draws of its stage. `FS.runReplay` supplies the draws from a
list and ignores absorbs. The transcript maps group consecutive draws as the corresponding
interactive challenge and pair each compressed round with its challenge.

## Main definitions

* `replayCoverage` and `replayPreparation` run the two reductions outside Sum-check.
* `replaySlots` and `replayPrefix` run the slot batch without and with gathers.
* `replayCycles` and `CycleHost.replay` run the configured cycle batch after its link draws.
* `replayBytecode` and `replayEmptyBytecode` run the bytecode batch with and without records.

## Main results

`ReplayStatements` relates the accepting replays to the interactive protocols.

The verifier absorbs fresh claims in wire order. It derives the membership values, the
slot claim, the pending gather residual and the bytecode inputs from earlier messages.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Verifier.Transcript

/-- The stream checks the nonce bound before the transcript checks its proof of work.
`crates/binary-jolt-verifier/src/grinding/phase.rs::price`,
`crates/binary-jolt-verifier/src/grinding/vector/stream.rs::Reading::phase` -/
def phaseNonce (loss : ℕ) (nonce : Option UInt64) : FS ReplayFailure Unit :=
  match Verifier.Sumcheck.roundPowBits loss with
  | none => failWith (.check "unsupported phase difficulty")
  | some bits =>
    if nonceValid bits nonce then checkGrind bits nonce else failWith (.wire .proofShape)

/-- The phase nonce consumes no field draws.
`crates/binary-jolt-verifier/src/grinding/phase.rs::price` -/
theorem nonce_draws {loss : ℕ} {nonce : Option UInt64} {xs ys : List F128}
    (ok : (phaseNonce loss nonce).runReplay xs = .ok ((), ys)) : xs = ys := by
  unfold phaseNonce at ok
  split at ok
  · cases ok
  split at ok
  case isFalse => cases ok
  simp only [checkGrind, FS.runReplay] at ok
  split at ok <;> cases ok
  rfl

end BinaryJoltQed.Piop.Integer

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Interaction PFunctor Hosted Verifier.Transcript
open BinaryJoltQed.Piop.Router
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Stages (absorbValues)
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound NonceSchedule rounds roundPowBits)

variable {O : OracleBundle} {admitted : Admitted}

/-- Draw the coordinates separately in transcript order. An empty vector takes no draw.
`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseDraws::point_scalars` -/
def drawScalars : (count : ℕ) → FS String (Fin count → F128)
  | 0 => pure Fin.elim0
  | count + 1 => do
    let first ← challenge
    let rest ← drawScalars count
    pure (Fin.cons first rest)

/-- Draw each challenge at its declared length and concatenate the answers in order.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
def drawVectors {ε : Type} : (groups : List ℕ) → FS ε (Fin (groups.foldr Nat.add 0) → F128)
  | [] => pure Fin.elim0
  | n :: ns => do
    let values ← drawF n
    let rest ← drawVectors ns
    pure (Fin.append (fun i : Fin n => values[i]) rest)

/-- The interactive challenge has one coordinate per field of the executable vectors.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::sparse_coordinates`,
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
def drawGrouped {ε : Type} (groups : List ℕ) {count : ℕ}
    (total : groups.foldr Nat.add 0 = count) : FS ε (Fin count → F128) :=
  total ▸ drawVectors groups

/-- Check the phase nonce before its first draw. Over the transcript field the phase and
round prices both use the loss rounded up to at least one.
`crates/binary-jolt-verifier/src/grinding/phase.rs::price` -/
def checkPhase (loss : ℕ) (nonce : Option UInt64) : FS String Unit :=
  match roundPowBits loss with
  | none => failWith "unsupported phase difficulty"
  | some bits => checkGrind bits nonce

/-- Draw a point over the reserved ranks. The verifier computes the membership claims on
the live prefix, then draws a coefficient for each endpoint and each membership claim.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::combine_gathers` -/
def replayCoverage (view : BridgeView O)
    (values : Fin view.registration.endpointCount → F128) (nonce : Option UInt64) :
    FS String (CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount) := do
  checkPhase view.logRecords nonce
  let point ← drawScalars view.logRecords
  let coefficients ← drawScalars (view.registration.endpointCount + 2)
  pure ⟨point, coefficients, gatherValue view.registration view.live point coefficients values⟩

/-- Registration rejects native endpoints when the placement reserves no ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def replayEmptyCoverage (endpointCount : ℕ) : FS String Unit := do
  unless endpointCount = 0 do failWith "native endpoints require a live M table"
  pure ()

/-- The membership point and the gather coefficients form the two challenges.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def coverageTranscript {logRecords sourceCount endpointCount : ℕ}
    (output : CoverageOutput logRecords sourceCount endpointCount) :
    OracleTranscript (coverageProtocolSpec logRecords endpointCount) :=
  ⟨output.membershipPoint, output.coefficients, ⟨⟩⟩

/-- Check and absorb the contribution before the pointer draws. The read coefficients follow
the mirror coefficients without another nonce or message.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def replayPreparation (view : BridgeView O) (certificate : PointerCertificateView view)
    {readCount : ℕ} (input : RecordPreparationInput view.sourceCount readCount)
    (contribution : F128) (nonce : Option UInt64) :
    FS String (RecordPreparation view certificate readCount) := do
  unless contribution + input.otherCounts = input.advice do failWith "advice coverage"
  absorbMsg (.fields #[contribution])
  checkPhase (view.logRecords + 3) nonce
  let pointerDraws ← drawScalars (pointerDrawCount view certificate)
  let readCoefficients ← drawScalars readCount
  pure ⟨contribution, pointerDraws, readCoefficients⟩

/-- The contribution and one joint challenge in pointer order followed by column read order. -/
def preparationTranscript {view : BridgeView O} {certificate : PointerCertificateView view}
    {readCount : ℕ} (output : RecordPreparation view certificate readCount) :
    OracleTranscript (recordPreparationProtocolSpec view certificate readCount) :=
  ⟨output.contribution, Fin.append output.pointerDraws output.readCoefficients, ⟨⟩⟩

/-- Without a pointer table, the verifier checks advice coverage with zero contribution.
It reads and absorbs no coverage values.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def replayEmptyPreparation (input : RecordPreparationInput 0 0) : FS String Unit := do
  unless 0 + input.otherCounts = input.advice do failWith "advice coverage"
  pure ()

/-! ### Scheduled rounds -/

/-- Compressed messages and checked nonce schedules, indexed by the number of variables left
after the round. The first round has index `count - 1`, as in `scheduledSumcheck`.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence` -/
structure RoundMessages (degreeLeft : ℕ → ℕ) (count : ℕ) where
  /-- The coefficients with the linear term omitted. -/
  polynomial : (remaining : Fin count) → CompressedRound (degreeLeft remaining)
  /-- The nonce of each round whose degree requires one. -/
  nonces : (remaining : Fin count) → NonceSchedule 1 (degreeLeft remaining)

/-- The remaining compressed messages after the first round. -/
def RoundMessages.tail {degreeLeft : ℕ → ℕ} {count : ℕ}
    (messages : RoundMessages degreeLeft (count + 1)) : RoundMessages degreeLeft count :=
  ⟨fun remaining => messages.polynomial remaining.castSucc,
    fun remaining => messages.nonces remaining.castSucc⟩

/-- Run the executable verifier for one compressed round at each scheduled degree. Return
the reduced claim and the challenges in draw order.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def replayRounds {degreeLeft : ℕ → ℕ} : (count : ℕ) → RoundMessages degreeLeft count →
    F128 → FS String (F128 × (Fin count → F128))
  | 0, _, claim => pure (claim, Fin.elim0)
  | remaining + 1, messages, claim =>
    if hZero : degreeLeft remaining = 0 then failWith "zero round degree"
    else
      letI : NeZero (degreeLeft remaining) := ⟨hZero⟩
      let first := Fin.last remaining
      do
        let reduced ← rounds 1 (degreeLeft remaining) claim
          #v[messages.polynomial first] (messages.nonces first)
        let rest ← replayRounds remaining messages.tail reduced.1
        pure (rest.1, Fin.cons reduced.2[0] rest.2)

/-- The transcript interleaves each compressed message and the following challenge. The
nonces affect only the transcript program.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def scheduledTranscript {bound : ℕ} {degreeLeft : ℕ → ℕ} : (count : ℕ) →
    RoundMessages degreeLeft count → (Fin count → F128) →
      OracleTranscript (scheduledSumcheckProtocolSpec bound degreeLeft count)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, draws =>
    Generic.Transcript.append (scheduledCodec bound (degreeLeft remaining)).roundProtocolSpec
      (fun _ => scheduledSumcheckProtocolSpec bound degreeLeft remaining)
      ⟨fun index => (messages.polynomial (Fin.last remaining)).coeffs[index], draws 0, ⟨⟩⟩
      (scheduledTranscript remaining messages.tail (Fin.tail draws))

/-! ### Slot verification -/

/-- Draw both lanes and the batching coefficient consecutively. The verifier derives
the slot claim and absorbs the five folds after the terminal check.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
def replaySlots (routing : Slots.NativeRouting ⟨admitted.logT⟩ (bitsOracle admitted))
    (input : Verifier.Stages.Router.Slots.In admitted.logT)
    (message : Verifier.Stages.Router.Slots.Msg) :
    FS String (Verifier.Stages.Router.Slots.Draws × Verifier.Stages.Router.Slots.Out) := do
  let laneA ← challenge
  let laneB ← challenge
  let statement := Slots.protocolInput admitted input
  let claim := Slots.slotClaim statement ![laneA, laneB]
  let coefficient ← challenge
  let (finalClaim, point) ← rounds Slots.slotCount 2 (coefficient * claim)
    message.rounds message.nonces
  let weights := routing.routeWeight statement.rowPoint ![laneA, laneB] (fun index => point[index])
  let folds := Verifier.Stages.Router.Slots.foldOf message.folds
  let terminal := Slots.sumRouters fun router => weights router * folds router
  unless finalClaim = coefficient * terminal do failWith "router slots"
  absorbValues message.folds.toList
  pure (⟨laneA, laneB, coefficient, point⟩, ⟨message.folds, point⟩)

/-- The messages of the slot batch with gathers. The native exit separates the six word-bit
rounds from the eleven routing rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
structure PrefixMessages (shapes : List MemberShape) where
  /-- The first six compressed rounds. -/
  head : RoundMessages (degreeLeftOf (prefixDegreeSchedule Slots.slotsShape shapes wordBits))
    wordBits
  /-- The native claim on which the remaining rounds start. -/
  exitValue : F128
  /-- The remaining native rounds. -/
  tail : RoundMessages (degreeLeftOf (prefixTailDegreeSchedule Slots.slotsShape wordBits))
    (Slots.slotCount - wordBits)
  /-- The five native folds in router order. -/
  folds : Fin 5 → F128

/-- What the slot replay records for the interactive transcript and the next batch. -/
structure PrefixReplay (shapes : List MemberShape) where
  /-- The two lane coefficients. -/
  lanes : Fin 2 → F128
  /-- The native coefficient, then one coefficient per gather. -/
  weights : Fin (1 + shapes.length) → F128
  /-- The six shared word-bit coordinates. -/
  head : Fin wordBits → F128
  /-- The remaining slot coordinates. -/
  tail : Fin (Slots.slotCount - wordBits) → F128
  /-- The prefix claim less the native exit. -/
  residual : F128

variable {shapes : List MemberShape}

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The native route and the gathered input use the same trace length.
/-- Draw the lanes and batching coefficients, then absorb the native exit after the
sixth challenge. No port fields follow the exit on this path.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def replayPrefix (routing : Slots.NativeRouting ⟨admitted.logT⟩ (bitsOracle admitted))
    (input : Slots.GatheredInput ⟨admitted.logT⟩ shapes.length) (message : PrefixMessages shapes) :
    FS String (PrefixReplay shapes) := do
  unless 0 < shapes.length do failWith "no gather"
  let lanes ← drawScalars 2
  let weights ← drawScalars (1 + shapes.length)
  let claim := ∑ index, weights index * Slots.prefixClaims input lanes index
  let (prefixClaim, head) ← replayRounds wordBits message.head claim
  absorbMsg (.fields #[message.exitValue])
  let (finalClaim, tail) ← replayRounds (Slots.slotCount - wordBits) message.tail message.exitValue
  let point := prefixPoint (rounds := Slots.slotCount) wordBits head tail
  let term := Slots.sumRouters fun router =>
    routing.routeWeight input.input.rowPoint lanes point router * message.folds (Slots.routerIndex router)
  unless finalClaim = weights (Fin.castAdd shapes.length (0 : Fin 1)) * term do
    failWith "continued native claim"
  absorbValues (List.ofFn message.folds)
  pure ⟨lanes, weights, head, tail, prefixClaim - message.exitValue⟩

/-- The transcript of the six-round prefix and its continuation, including the exit
message and the five reported folds. The two lane coefficients were drawn before this part.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix` -/
def prefixBodyTranscript (message : PrefixMessages shapes) (replay : PrefixReplay shapes) :
    OracleTranscript (prefixProtocolSpec Slots.slotsShape shapes wordBits) :=
  let continuation := OracleProtocolSpec.message F128 fun _ =>
    FreeM.append (prefixTailProtocolSpec Slots.slotsShape wordBits) fun _ =>
      OracleProtocolSpec.message (Fin 5 → F128) fun _ => OracleProtocolSpec.done
  let tail := Generic.Transcript.append (prefixTailProtocolSpec Slots.slotsShape wordBits)
    (fun _ => OracleProtocolSpec.message (Fin 5 → F128) fun _ => OracleProtocolSpec.done)
    (scheduledTranscript _ message.tail replay.tail) ⟨message.folds, ⟨⟩⟩
  let head := Generic.Transcript.append (prefixHeadProtocolSpec Slots.slotsShape shapes wordBits)
    (fun _ => continuation) (scheduledTranscript _ message.head replay.head)
    ⟨message.exitValue, tail⟩
  Generic.Transcript.append
    (Batching.combineClaimsProtocolSpec (Fin (1 + shapes.length) → F128))
    (fun _ => FreeM.append (prefixHeadProtocolSpec Slots.slotsShape shapes wordBits)
      fun _ => continuation) ⟨replay.weights, ⟨⟩⟩ head

/-- The configured slot transcript starts with both lane coefficients. The prefix then
uses the same native claim and the gather values fixed by registration. -/
def registeredTranscript (message : PrefixMessages shapes) (replay : PrefixReplay shapes) :
    OracleTranscript (Slots.prefixedProtocolSpec shapes) :=
  ⟨replay.lanes, Generic.Transcript.append (prefixProtocolSpec Slots.slotsShape shapes wordBits)
    (fun _ => OracleProtocolSpec.done) (prefixBodyTranscript message replay) ⟨⟩⟩

/-- The native terminal and point of the prefix, before the configured slot batch projects
the result to the five folds and the pending cycle claim. -/
def PrefixReplay.nativeOutput (replay : PrefixReplay shapes) (message : PrefixMessages shapes) :
    PrefixOutput Slots.slotsShape shapes :=
  (prefixPoint wordBits replay.head replay.tail, replay.weights, message.folds,
    message.exitValue, replay.residual)

/-! ### Cycle verification -/

/-- The compressed cycle rounds and the joint opening. The opening type distinguishes
a native batch from a batch with pushed weights and authenticated reads.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::new` -/
structure CycleMessages (logT : ℕ) (Opening : Type) where
  /-- The degree-five rounds. -/
  polynomials : Vector (CompressedRound 5) logT
  /-- The nonce schedule of these rounds. -/
  nonces : NonceSchedule logT 5
  /-- The native values and each member's reported outputs in order. -/
  opening : Opening

/-- Run the cycle batch after binding fresh link targets. The slot folds and the
pending gather residual are derived inputs.
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def replayCycles {Statement : Type} (batch : Cycles.MemberBatch admitted O Statement)
    (openingValues : batch.Opening → List F128) (statement : Statement)
    (message : CycleMessages admitted.logT batch.Opening) :
    FS String ((Fin batch.count → F128) × Vector F128 admitted.logT × batch.Out) := do
  let claims := batch.claim statement
  let weights ← drawScalars batch.count
  let claim := ∑ index, weights index * claims index
  let (finalClaim, draws) ← rounds admitted.logT 5 claim message.polynomials message.nonces
  let point := fun index : Fin admitted.logT => draws[index]
  let terms := batch.terminal statement point message.opening
  unless finalClaim = (∑ index, weights index * terms index) do failWith "router cycles"
  absorbValues (openingValues message.opening)
  pure (weights, draws, batch.output statement point message.opening)

/-- Absorb the native openings, port outputs, pushed weights, reads and fresh straddle
fields. The native Memory member already reports the load increment.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
def CycleHost.openingValues (host : CycleHost O) (portValues : host.ports.Opening → List F128)
    (opening : host.batch.Opening) : List F128 :=
  let native := host.values opening.1.1
  native.expanded ++ portValues opening.1.2.1 ++ List.ofFn opening.1.2.2 ++
    opening.2.wireOutputs

/-- The cycle batch absorbs the link targets in wire order before the batching draws.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def linkInputs {Statement : Type} :
    {phase : Option Cycles.LinkPhase} → Cycles.LinkedStatement Statement phase → List F128
  | none, _ => []
  | some _, linked => List.ofFn (Cycles.LinkedInput.linkClaims linked)

/-- Replay the joint batch after the link draws. The port members precede the gather.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def CycleHost.replay (host : CycleHost O) (portValues : host.ports.Opening → List F128)
    (linked : Cycles.LinkedStatement host.Statement host.phase)
    (message : CycleMessages host.view.logT host.batch.Opening) :
    FS String ((Fin host.batch.count → F128) × Vector F128 host.view.logT × host.batch.Out) := do
  absorbValues (ε := String) (linkInputs (Statement := host.Statement) (phase := host.phase) linked)
  replayCycles host.batch.toMemberBatch (host.openingValues portValues) linked message

/-- The configured cycle transcript at the shared point, with a single copy of the native
openings even when the gather terminal reads them. -/
def cycleTranscript {logT count : ℕ} {Opening : Type} (message : CycleMessages logT Opening)
    (weights : Fin count → F128) (point : Vector F128 logT) :
    OracleTranscript (Cycles.configuredCoreSpec logT count Opening) :=
  Generic.Transcript.append (Batching.combineClaimsProtocolSpec (Fin count → F128))
    (fun _ => FreeM.append (Cycles.quinticCodec.sumcheckProtocolSpec logT) fun _ =>
      OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
    ⟨weights, ⟨⟩⟩ <|
  Generic.Transcript.append (Cycles.quinticCodec.sumcheckProtocolSpec logT)
    (fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
    (Cycles.quinticRoundTranscript message.polynomials point) ⟨message.opening, ⟨⟩⟩

/-- The public link layout specifies a record height for each family. Each port link
also specifies the number of ports or registers that require coefficients.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
structure LinkDimensions (phase : Cycles.LinkPhase) where
  /-- The record height of the binary field multiplication link.
  `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
  gfBits : ℕ
  /-- The record height of the carryless multiplication link.
  `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` -/
  clBits : ℕ
  /-- The port count and record height of each flag family in key order.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks::draw_flag` -/
  flags : Fin phase.portFlags → ℕ × ℕ
  /-- The register count and record height of each port class in class order.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks::draw_class` -/
  classes : Fin phase.portClasses → ℕ × ℕ
  /-- The load record height.
  `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
  loadBits : ℕ
  /-- The store record height.
  `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
  storeBits : ℕ

/-- The verifier draws the binary, port and straddle links in that order. Each occupied
straddle family draws three coefficients and a record point. Zero lengths take no squeeze.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs::PortLinks::draw_groups`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups`,
`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseDraws::squeeze` -/
def LinkDimensions.lengths {phase : Cycles.LinkPhase} (d : LinkDimensions phase) : List ℕ :=
  let groups :=
    (if phase.gf then [8, d.gfBits] else []) ++
    (if phase.cl then [5, d.clBits] else []) ++
    ((List.ofFn d.flags).flatMap fun f => [f.1 + 3, f.2]) ++
    ((List.ofFn d.classes).flatMap fun c => [c.2, c.1 + 1]) ++
    (if phase.straddleLoad then [3, d.loadBits] else []) ++
    (if phase.straddleStore then [3, d.storeBits] else [])
  groups.filter (· != 0)

open Reduce.Ports in
/-- Only straddle links occur in the configured scope. Each occupied family has one
target and draws a triple followed by its own record point.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def configuredLinkPhase (geometry : PortGeometry) : Cycles.LinkPhase :=
  ⟨((occupiedFamilies geometry).map fun family => 3 + geometry.recordBits family).sum,
    false, false, 0, 0, geometry.occupied .load, geometry.occupied .store⟩

/-- Admission fixes the two record heights separately, even if the total is unchanged.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records` -/
def LinkDimensions.ofGeometry (geometry : Reduce.Ports.PortGeometry) :
    LinkDimensions (configuredLinkPhase geometry) :=
  ⟨0, 0, Fin.elim0, Fin.elim0, geometry.recordBits .load, geometry.recordBits .store⟩

/-- Omitting zero-length record points preserves the interactive link dimension. -/
theorem LinkDimensions.ofGeometry_total (geometry : Reduce.Ports.PortGeometry) :
    (LinkDimensions.ofGeometry geometry).lengths.foldr Nat.add 0 =
      (configuredLinkPhase geometry).draws := by
  have skip (ns : List ℕ) :
      (ns.filter (· != 0)).foldr Nat.add 0 = ns.foldr Nat.add 0 := by
    induction ns with
    | nil => rfl
    | cons n ns ih => cases n <;> simp [ih]
  simp only [LinkDimensions.lengths, skip]
  cases hl : geometry.occupied .load <;> cases hs : geometry.occupied .store <;>
    simp [LinkDimensions.ofGeometry, configuredLinkPhase, Reduce.Ports.occupiedFamilies, hl, hs,
      Nat.add_assoc]

open Reduce.Ports in
/-- Each occupied family contributes one relation of loss one plus its record height.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::push_groups`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def configuredLinkLoss (geometry : PortGeometry) : ℕ :=
  Ledger.phaseLoss (Ledger.parameterGroups
    ((occupiedFamilies geometry).map fun family => [.linear 3, .point (geometry.recordBits family)]))

-- keep: (b) swapping unequal record heights preserves the total but changes both points.
example :
    let geometry : Reduce.Ports.PortGeometry :=
      ⟨3, 5, (fun | .load => 2 | .store => 4), fun _ => true⟩
    let lengths := (LinkDimensions.ofGeometry geometry).lengths
    lengths = [3, 1, 3, 2] ∧ lengths ≠ [3, 2, 3, 1] ∧ configuredLinkLoss geometry = 3 := by
  decide

/-- Draw the links, then absorb only their targets before the batching coefficients.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin` -/
def replayLinkedCycles {Statement : Type} (phase : Cycles.LinkPhase)
    (dimensions : LinkDimensions phase) (total : dimensions.lengths.foldr Nat.add 0 = phase.draws)
    (batch : Cycles.MemberBatch admitted O (Cycles.LinkedStatement Statement (some phase)))
    (openingValues : batch.Opening → List F128) (statement : Statement)
    (loss : ℕ) (nonce : Option UInt64) (linkClaims : phase.Targets)
    (message : CycleMessages admitted.logT batch.Opening) :
    FS ReplayFailure ((Fin phase.draws → F128) × (Fin batch.count → F128) ×
      Vector F128 admitted.logT × batch.Out) := do
  phaseNonce loss nonce
  let links ← drawGrouped dimensions.lengths total
  absorbValues (List.ofFn linkClaims)
  let linked : Cycles.LinkedInput Statement phase := ⟨statement, links, linkClaims⟩
  let result ← (replayCycles batch openingValues linked message).mapError ReplayFailure.check
  pure (links, result)

set_option maxHeartbeats 800000 in
-- keep: (b) With capacities 2 and 4, nonce 512 fails on the wire before any link draw.
example {Statement : Type} (statement : Statement) (draws : List F128) :
    let geometry : Reduce.Ports.PortGeometry :=
      ⟨3, 5, (fun | .load => 2 | .store => 4), fun _ => true⟩
    let phase := configuredLinkPhase geometry
    ∀ (batch : Cycles.MemberBatch admitted O (Cycles.LinkedStatement Statement (some phase)))
      (values : batch.Opening → List F128) (claims : phase.Targets)
      (message : CycleMessages admitted.logT batch.Opening),
      (replayLinkedCycles phase (LinkDimensions.ofGeometry geometry)
        (LinkDimensions.ofGeometry_total geometry) batch values statement
        (configuredLinkLoss geometry) (some 512) claims message).runReplay draws =
          .error (.stage (.wire .proofShape)) := by
  intro geometry phase batch values claims message
  have loss : configuredLinkLoss geometry = 3 := by unfold geometry; decide
  have bad : phaseNonce 3 (some 512) = .fail (.wire .proofShape) := by rfl
  rw [loss, replayLinkedCycles, bad]
  rfl

/-- The link vector and binary input claims precede the cycle transcript. -/
def linkedCycleTranscript {logT count : ℕ} {Opening : Type} (phase : Cycles.LinkPhase)
    (links : Fin phase.draws → F128) (linkClaims : phase.Targets)
    (message : CycleMessages logT Opening) (weights : Fin count → F128)
    (point : Vector F128 logT) :
    OracleTranscript (Cycles.configuredProtocolSpec logT (some phase) count Opening) :=
  Generic.Transcript.append (Cycles.linkPhaseSpec phase)
    (fun _ => Cycles.configuredCoreSpec logT count Opening)
    ⟨links, linkClaims, ⟨⟩⟩ (cycleTranscript message weights point)

/-! ### The record member in the bytecode batch -/

/-- A decoded host proof contains the scheduled rounds, the native opening values and
the member outputs, including those of a member with an empty window.
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
structure HostMessages (shape : NativeShape) (shapes : List MemberShape) where
  /-- Compressed messages in the merged schedule. -/
  polynomials : RoundMessages (degreeLeftOf (degreeSchedule shape shapes)) (hostRounds shape shapes)
  /-- The native values on the wire. -/
  nativeValues : Fin shape.valueCount → F128
  /-- Each member's output claims in order. -/
  outputs : (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128

variable {shape : NativeShape}

/-- Replay a bytecode batch with derived input claims. After the terminal check,
absorb the native wire values and each member’s fresh outputs in order.
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs` -/
def replayHost (native : NativePart O shape) (members : HostedMembers O shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (message : HostMessages shape shapes) : FS String (HostOutput shape shapes) := do
  let weights ← drawScalars (shape.claimCount + shapes.length)
  let claim := ∑ index, weights index * claims index
  let (finalClaim, point) ← replayRounds _ message.polynomials claim
  unless deferralCount shapes ≤ 1 do failWith "more than one deferral"
  let expected := expectedFinalValue native members weights point message.nativeValues message.outputs
  unless (deferredMember shapes).isSome = true ∨ finalClaim = expected do
    failWith "hosted terminal"
  absorbValues (List.ofFn message.nativeValues)
  absorbValues ((List.finRange shapes.length).flatMap fun member => List.ofFn (message.outputs member))
  pure (point, weights, message.nativeValues, message.outputs,
    (deferredMember shapes).map fun _ => finalClaim - expected)

/-- The batching weights, scheduled rounds and wire outputs of the bytecode batch.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` -/
def hostTranscript (message : HostMessages shape shapes) (output : HostOutput shape shapes) :
    OracleTranscript (hostProtocolSpec shape shapes) :=
  Generic.Transcript.append
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128))
    (fun _ => FreeM.append (hostRoundsProtocolSpec shape shapes) fun _ =>
      hostTerminalProtocolSpec shape shapes)
    ⟨output.2.1, ⟨⟩⟩ <|
  Generic.Transcript.append (hostRoundsProtocolSpec shape shapes)
    (fun _ => hostTerminalProtocolSpec shape shapes)
    (scheduledTranscript _ message.polynomials output.1)
    ⟨message.nativeValues, message.outputs, ⟨⟩⟩

/-- Draw a family's groups separately, omitting the empty ones. The GroupFlags
folds and cycle mirrors come first. Only a store draws the protection weight.
The record point, one bound weight and the base mirrors follow.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`,
`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseDraws::linear_parts` -/
def drawPortFamily (geometry : Reduce.Ports.PortGeometry)
    (family : Reduce.Ports.StraddleFamily) : FS String (List F128) := do
  let lengths := [family.flagCount - 1, geometry.cycleDrawCount family,
    (geometry.protects family).toNat, geometry.recordBits family, 1,
    geometry.baseDrawCount family]
  let groups ← (lengths.filter (· != 0)).mapM fun length => do
    let values ← drawF length
    pure values.toList
  pure groups.flatten

/-- With occupied families, check the phase nonce before drawing the late parameters.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def replayPortPhase (schedule : PortSchedule O)
    (input : Reduce.Ports.PortInput schedule.geometry) (nonce : Option UInt64) :
    FS String (Reduce.Ports.ParameterOutput schedule.geometry) := do
  if schedule.occupied then
    checkPhase (Reduce.Ports.parameterLoss schedule.geometry) nonce
    let geometry := schedule.geometry
    let families ← (Reduce.Ports.occupiedFamilies geometry).mapM (drawPortFamily geometry)
    let values := families.flatten
    if complete : values.length = Reduce.Ports.parameterCount geometry then
      pure (input, fun index => values.get (Fin.cast complete.symm index))
    else failWith "wrong number of port parameters"
  else
    unless nonce.isNone do failWith "unexpected port nonce"
    pure (input, 0)

/-- The port transcript contains one vector when the parameter phase is present. -/
def portPhaseTranscript (geometry : Reduce.Ports.PortGeometry)
    (draws : Reduce.Ports.ParameterDraws geometry) :
    (occupied : Bool) → OracleTranscript (portPhaseSpec geometry occupied)
  | true => by
    change OracleTranscript (Reduce.Ports.parameterProtocolSpec geometry)
    unfold Reduce.Ports.parameterProtocolSpec
    split
    · exact ⟨⟩
    · exact ⟨draws, ⟨⟩⟩
  | false => ⟨⟩

/-- Check the public halt row, draw the native coefficients and then prepare the ports.
The verifier batches the resulting targets after the optional integer record target.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::verify_native_stream` -/
def replayBytecode (batch : BytecodeBatch O) (input : batch.Input)
    (nonce : Option UInt64) (message : HostMessages batch.shape batch.shapes) :
    FS String batch.Output := do
  unless Memory.Bytecode.configuredHaltCheck batch.admitted batch.bytecode do
    failWith "final row does not halt"
  let coefficients ← drawScalars batch.coefficientCount
  let parameters ← replayPortPhase batch.schedule input.ports nonce
  let output ← replayHost (batch.native input coefficients) (batch.members input parameters)
    (batch.claims input coefficients parameters) message
  pure (input, coefficients, parameters, output)

/-- The native coefficients and optional parameter vector precede the host transcript. -/
def recordTranscript (batch : BytecodeBatch O) (message : HostMessages batch.shape batch.shapes)
    (output : batch.Output) : OracleTranscript batch.protocolSpec :=
  let host := Generic.Transcript.append (hostProtocolSpec batch.shape batch.shapes)
    (fun _ => OracleProtocolSpec.done) (hostTranscript message output.2.2.2) ⟨⟩
  ⟨output.2.1, Generic.Transcript.append
    (portPhaseSpec batch.schedule.geometry batch.schedule.occupied)
    (fun _ => FreeM.append (hostProtocolSpec batch.shape batch.shapes) fun _ =>
      OracleProtocolSpec.done)
    (portPhaseTranscript batch.schedule.geometry output.2.2.1.2 batch.schedule.occupied) host⟩

/-- The public bytecode verifier absorbs only the address opening after checking
the reduced claim. It computes the 256 public columns locally.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::verify_native_stream` -/
def replayEmptyBytecode (native : Memory.Bytecode.NativeConfiguration admitted)
    (occupancy : Memory.Bytecode.Occupancy)
    (input : Memory.Bytecode.ConfiguredInput admitted native occupancy)
    (message : Verifier.Stages.Memory.Bytecode.Msg admitted.logKBytecode) :
    FS String (F128 × Memory.Bytecode.ConfiguredOutput admitted native occupancy) := do
  unless Memory.Bytecode.configuredHaltCheck admitted native do failWith "final row does not halt"
  let coefficients ← drawScalars (17 + Memory.Bytecode.addedDraws native occupancy)
  let claim := Memory.Bytecode.configuredInputClaim admitted native occupancy input coefficients
  let weight ← challenge
  let (finalClaim, draws) ← rounds admitted.logKBytecode 2 (weight * claim)
    message.rounds message.nonces
  let point := fun index : Fin admitted.logKBytecode => draws[index]
  let expected := Memory.Bytecode.configuredTerminalValue admitted native occupancy coefficients
    weight message.addressClaim point
  unless finalClaim = expected do failWith "bytecode read address"
  absorbValues [message.addressClaim]
  pure (weight, ⟨input.base.points, coefficients, point, message.addressClaim⟩)

/-- The ordinary configured bytecode transcript, with no record claim or certificate reads. -/
def emptyBytecodeTranscript {native : Memory.Bytecode.NativeConfiguration admitted}
    {occupancy : Memory.Bytecode.Occupancy}
    (message : Verifier.Stages.Memory.Bytecode.Msg admitted.logKBytecode) (weight : F128)
    (output : Memory.Bytecode.ConfiguredOutput admitted native occupancy) :
    OracleTranscript (Memory.Bytecode.configuredProtocolSpec
      (Memory.Bytecode.addedDraws native occupancy) admitted.logKBytecode) :=
  ⟨output.coefficients, weight,
    Generic.Transcript.append (Memory.Bytecode.quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
      (fun _ => Memory.Bytecode.addressClaimProtocolSpec)
      (Memory.Bytecode.quadraticRoundTranscript admitted.logKBytecode
        (fun index => message.rounds[index]) output.aBc)
      ⟨message.addressClaim, ⟨⟩⟩⟩

end BinaryJoltQed.Piop.Integer.Bridge
