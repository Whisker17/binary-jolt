import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Bytecode
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Straddle
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Composition
import BinaryJoltQed.Piop.Memory.Read.Defs.Summand
import BinaryJoltQed.Piop.Router.Cycles.Defs.Configured
import BinaryJoltQed.Piop.Router.Slots.Defs.Gathers

/-!
# The bridge in the configured router batches

The cycle gather and the straddle links read the same opening as the native routers.
The member order is native routers, port links, gather, then straddle links.

## Main definitions

* `CycleHost.batch` and `CycleHost.configured` attach the gather to the configured router.
* `CycleHost.projectInput` reads the record preparation claims at the common points.
* `emptySlots` and `pendingAfterSlots` describe the branch without integer records.

## Main results

The input and output equivalences and the terminal agreement are in `ConfiguredStatements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier Verifier.Transcript Piop.Hosted Piop.Router.Cycles

variable {O : OracleBundle}

/-- A batch of no link members, for a configuration without port or straddle links. -/
def noLinks (admitted : Admitted) (O : OracleBundle) (Statement : Type) :
    MemberBatch admitted O Statement where
  count := 0
  member _ := Fin.elim0
  claim _ := Fin.elim0
  Opening := Unit
  openingAt _ _ _ := ()
  terminal _ _ _ := Fin.elim0
  Out := Unit
  output _ _ _ := ()
  outputClaims := Set.univ

/-- The configured oracles use the bridge's own trace projection. -/
def cycleOracles (view : BridgeView O) : ConfiguredOracles view.admitted :=
  ⟨O, view.trace⟩

/-- The cycle batch before adding the gather. Each projection reads a cell already
present in the native or port output. The gather itself sends only weights and reads.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
structure CycleHost (O : OracleBundle) where
  /-- The layout, sources and committed table. -/
  view : BridgeView O
  /-- The record before this batch, including the output of the slots batch. -/
  Statement : Type
  /-- The link draws, absent when no link group is occupied. -/
  phase : Option LinkPhase
  /-- The routers and any native links. -/
  native : NativeConfiguration view.admitted (cycleOracles view) Statement phase
  /-- The port links before the gather. -/
  ports : MemberBatch view.admitted O (LinkedStatement Statement phase)
  /-- The straddle links after the gather. -/
  straddles : StraddleLinks view.admitted O (LinkedStatement Statement phase)
    view.straddleLoad view.straddleStore
  /-- The point drawn for membership before the gather coefficients. -/
  membershipPoint : Fin view.logRecords → F128
  /-- One coefficient per endpoint followed by the two membership coefficients. -/
  coefficients : Fin (view.registration.endpointCount + 2) → F128
  /-- The prefix output carried by the earlier record. -/
  slots : Statement → SlotRecord view
  /-- The native router uses the same points and folds as the pending gather. -/
  sharedInput : ∀ statement, native.view statement = (slots statement).projectInput
  /-- The number of reads after the pushed weights. -/
  readCount : ℕ
  /-- The authenticated reads in source order. -/
  reads : Fin readCount → BridgeRead
  /-- The configured router cells, including the counts of occupied families. -/
  values : native.batch.Opening → CycleValues true view.straddleLoad view.straddleStore
  /-- The native advice opening. -/
  advice : native.batch.Out → F128
  /-- The counts of the other advice families, including ports. -/
  otherCounts : native.batch.Out → ports.Out → F128

namespace CycleHost

variable (host : CycleHost O)

/-- The residual at the prefix's actual word-bit point. -/
def pending (statement : host.Statement) := (host.slots statement).pending

/-- The prefix receives the gathers computed from the registered endpoints.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def coverage : CoverageOutput host.view.logRecords host.view.sourceCount
    host.view.registration.endpointCount :=
  ⟨host.membershipPoint, host.coefficients, gatherValue host.view.registration host.view.live
    host.membershipPoint host.coefficients host.view.registration.endpointValues⟩

/-- The public weights that registration computed before the prefix. -/
def weights :=
  gatherWeight host.view.registration host.view.live host.membershipPoint host.coefficients

/-- The cycle summand as a sum of products of three tables. The three factors are the
constant coefficient, the pushed weight and the source. The leading zero lets us use
`Memory.Read.productSumSummand` for every source count. -/
def summand (statement : host.Statement) : Sumcheck.Summand F128 3 :=
  Memory.Read.productSumSummand host.view.logT O host.view.sourceCount fun data =>
    let pending := host.pending statement
    Fin.cons (fun _ _ => 0) fun source =>
      ![fun _ => pending.alphas source,
        fun vertex => atBitPoint pending.bitPoint
          (pushedWeightTable host.view (host.weights source) data) (finFunctionFinEquiv vertex),
        fun vertex => atBitPoint pending.bitPoint
          (host.view.sourceTable source data) (finFunctionFinEquiv vertex)]

/-- The gather in the router's Sum-check representation. The router permits degree five
and fixes the same cycle coordinates as the sum of products.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather` -/
def cycleMember (statement : host.Statement) : CycleMember host.view.admitted O where
  poly fixed data := ((host.summand statement).poly fixed data).val
  degreeOf_le fixed data index :=
    (((host.summand statement).poly fixed data).property index).trans (by decide : 3 ≤ 5)
  partialEvalFirst_poly fixed data challenge :=
    ((host.summand statement).poly_fix challenge fixed data).symm

/-- The same gather as a hosted member, including its output and terminal formulas. -/
def gather (statement : host.Statement) :=
  cycleGatherMember host.view host.weights (host.pending statement) host.reads

/-- The gather opens one value per pushed weight and then one per read. -/
abbrev Values := Fin (host.view.sourceCount + host.readCount) → F128

/-- The native and port claims together with the gather openings. The native output
provides both points, so the gather has no point of its own on the wire. -/
structure Output where
  /-- The output of the native routers and their link claims. -/
  native : host.native.batch.Out
  /-- The output of the port links. -/
  ports : host.ports.Out
  /-- The pushed weights and authenticated reads. -/
  values : host.Values

/-- The word-bit coordinates of the native slot point. -/
def bitPoint (output : host.Output) : Fin wordBits → F128 :=
  prefixHead wordBits (host.native.batch.outputSlotPoint output.native)

/-- The native cycle point at which every member reports its values. -/
def cyclePoint (output : host.Output) : Fin host.view.logT → F128 :=
  host.native.batch.outputCyclePoint output.native

/-- The input read by record preparation. Rust splits the gather outputs at the number
of sources, then reads advice and the other counts from the earlier openings.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def projectInput (output : host.Output) :
    RecordPreparationInput host.view.sourceCount host.readCount where
  pushed source := output.values (Fin.castAdd host.readCount source)
  reads read := output.values (Fin.natAdd host.view.sourceCount read)
  advice := host.advice output.native
  otherCounts := host.otherCounts output.native output.ports

/-- The native and port outputs authenticate the cells used by the gather terminal
and by the advice coverage check. Both the gather and the straddle links read
the same native words at the shared points. -/
def OpeningsAgree : Prop :=
  ReadPlanMatches host.view host.reads ∧
    (∀ (linked : LinkedStatement host.Statement host.phase) point opening data,
      (host.native.batch.output linked point opening, data) ∈ host.native.batch.outputClaims →
        NativeValuesAgree host.view data (host.pending linked.statement).bitPoint point
          (host.values opening).expanded ∧
        host.straddles.NativeWordsAgree linked point (host.values opening) data) ∧
    ∀ (output : host.Output) data,
      (output.native, data) ∈ host.native.batch.outputClaims →
      (output.ports, data) ∈ host.ports.outputClaims →
      host.advice output.native = multilinearAt (host.cyclePoint output)
          (host.view.adviceTable data) ∧
        host.otherCounts output.native output.ports = multilinearAt (host.cyclePoint output)
          (host.view.otherCountTable data)

/-- The native and port outputs are true and every gather opening is true at those same
points. Record preparation reduces the last two families of equalities. -/
def outputClaims : Set (host.Output × O.Data) :=
  {claim | (claim.1.native, claim.2) ∈ host.native.batch.outputClaims ∧
    (claim.1.ports, claim.2) ∈ host.ports.outputClaims ∧
    (∀ source, (host.projectInput claim.1).pushed source = multilinearAt
      (host.cyclePoint claim.1) (atBitPoint (host.bitPoint claim.1)
        (pushedWeightTable host.view (host.weights source) claim.2))) ∧
    ∀ read, (host.projectInput claim.1).reads read = readValue host.view claim.2
      (host.bitPoint claim.1) (host.cyclePoint claim.1) (host.reads read)}

/-- The native routers, port links and gather, with one shared opening message. The gather
terminal reads the expanded cells of the native terminal.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def gatherBatch : NativeBatch host.view.admitted (cycleOracles host.view) host.Statement host.phase where
  count := host.native.batch.count + (host.ports.count + 1)
  member linked := Fin.append (host.native.batch.member linked)
    (Fin.append (host.ports.member linked) ![host.cycleMember linked.statement])
  claim linked := Fin.append (host.native.batch.claim linked)
    (Fin.append (host.ports.claim linked) ![(host.pending linked.statement).residual])
  Opening := host.native.batch.Opening × host.ports.Opening × host.Values
  openingAt linked point data :=
    (host.native.batch.openingAt linked point data, host.ports.openingAt linked point data,
      (host.gather linked.statement).outputs data point)
  terminal linked point opening := Fin.append (host.native.batch.terminal linked point opening.1)
    (Fin.append (host.ports.terminal linked point opening.2.1)
      ![(host.gather linked.statement).expectedFinalClaim
        ⟨point, opening.2.2, List.ofFn point, (host.values opening.1).expanded, []⟩])
  Out := host.Output
  output linked point opening := ⟨host.native.batch.output linked point opening.1,
    host.ports.output linked point opening.2.1, opening.2.2⟩
  outputClaims := host.outputClaims
  routers_le := host.native.batch.routers_le.trans (Nat.le_add_right _ _)
  outputSlotPoint output := host.native.batch.outputSlotPoint output.native
  outputCyclePoint output := host.cyclePoint output
  outputLinks output := host.native.batch.outputLinks output.native

/-- The complete cycle batch. The straddle links use the native openings of the routers
that precede the ports and gather.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def batch :=
  attachStraddles host.gatherBatch (fun opening => host.values opening.1) host.straddles

/-- Replace the native batch by the batch with shared openings. The family conditions,
link draws and record-side link obligations stay unchanged. -/
def configured : NativeConfiguration host.view.admitted (cycleOracles host.view)
    host.Statement host.phase :=
  { host.native with batch := host.batch }

/-- The configured protocol with the gather between the port and straddle links. -/
def run := configuredProtocol host.view.admitted host.phase host.configured none

/-- The native batch with the port links, before inserting the gather or straddles. -/
def portBatch : NativeBatch host.view.admitted (cycleOracles host.view)
    host.Statement host.phase where
  toMemberBatch := host.native.batch.toMemberBatch.append
    { toMemberData := host.ports.toMemberData
      terminal := fun linked point _ => host.ports.terminal linked point }
  routers_le := host.native.batch.routers_le.trans (Nat.le_add_right _ _)
  outputSlotPoint output := host.native.batch.outputSlotPoint output.1
  outputCyclePoint output := host.native.batch.outputCyclePoint output.1
  outputLinks output := host.native.batch.outputLinks output.1

/-- Omit just the integer gather. The straddle terminals still read the same native words. -/
def withoutGather : NativeConfiguration host.view.admitted (cycleOracles host.view)
    host.Statement host.phase :=
  let batch := attachStraddles host.portBatch (fun opening => host.values opening.1) host.straddles
  { host.native with batch := batch }

/-- The record after the cycle batch keeps the earlier statement and all other outputs.
Its last component is exactly the statement projected for preparation. -/
def updateOutput (statement : host.Statement) (output : host.batch.Out) :=
  (statement, ((output.1.native, output.1.ports), output.2), host.projectInput output.1)

/-- The residuals carried to the native cycle point. These are additional obligations
on top of the configured opening claims. A successful terminal check alone does not
establish either one. -/
def residualsAt (certificate : PointerCertificateView host.view)
    (output : host.Output) (data : O.Data) : Prop :=
  PointerCertified certificate data (host.cyclePoint output) ∧
    multilinearAt (host.cyclePoint output) (liveCountTable host.view data) +
      multilinearAt (host.cyclePoint output) (host.view.otherCountTable data) =
      multilinearAt (host.cyclePoint output) (host.view.adviceTable data)

end CycleHost

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The ordinary slot batch uses the admitted trace length and native oracle.
/-- Without a reservation the slots batch uses the ordinary router protocol.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def emptySlots (admitted : Admitted)
    (routing : Router.Slots.NativeRouting ⟨admitted.logT⟩ (bitsOracle admitted)) :=
  Router.Slots.configuredProtocol ⟨admitted.logT⟩ routing [] noMembers

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The pending claim uses the slot output for the admitted trace length.
/-- Only a prefixed slot output supplies a pending claim to the cycle router. -/
def pendingAfterSlots {admitted : Admitted} :
    (shapes : List MemberShape) → Router.Slots.ConfiguredOutput ⟨admitted.logT⟩ shapes →
      Option (PendingCycleClaim shapes.length)
  | [], _ => none
  | _ :: _, output => some output.pending

/-- The integer windows inserted before the ports. The presence of a pointer, not
the length of its window, selects the record member.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def recordWindows (placement : Option (BytecodeHost O)) (ports : List MemberShape) :
    List MemberShape :=
  placement.toList.map (fun host => recordShape host.view host.certificate) ++ ports

end BinaryJoltQed.Piop.Integer.Bridge
