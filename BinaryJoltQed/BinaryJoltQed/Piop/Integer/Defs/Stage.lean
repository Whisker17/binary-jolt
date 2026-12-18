import BinaryJoltQed.Piop.Integer.Defs.Configured
import BinaryJoltQed.Piop.Integer.Defs.Payload

/-!
# The integer front on the configured witness

The prime-field prefix leaves a query on the logical bits of the M records. The prover
computes the partial sums from this query before the verifier draws the first challenge
of the exponent argument. The next stage receives the decoder pieces, the normalized
endpoints and the original oracles together with the auxiliary tables.

## Main definitions

* `IntegerStage` fixes the records, their placement and the exponent levels.
* `IntegerStage.queryLanguage` is the common boundary of the prefix and the auxiliary send.
* `IntegerStage.bitzFront` and `IntegerStage.idealBitzFront` run through the split check.
* `PrimeSchedule.runFront` checks the fixed charges before the first sampler squeeze.

## Main results

The security statements are in `Piop/Integer/StageStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp Verifier.Transcript Verifier.Stages.Arithmetic

/-- Keep the earlier oracles when a subprotocol uses only a projection of them.
Each new oracle extends the scope on the right. The verifier's checks, messages and
challenges stay unchanged. -/
def keepOracles {bundle : OracleBundle} :
    {mode : Choreo.Mode} → {scope : Choreo.OracleScope} → {out : OracleBundle} → {initial final result : Type} →
    {spec : mode.Tree} →
    Choreo mode scope out initial final result spec → OracleMap scope.bundle bundle →
    Choreo mode scope bundle initial final result spec
  | _, _, _, _, _, _, _, .finish _ decision, earlier => .finish earlier decision
  | _, _, _, _, _, _, _, .send message compute next, earlier =>
      .send message compute fun value => keepOracles (next value) earlier
  | .oracle, scope, _, _, _, _, _, .sendOracle table interface compute next, earlier =>
      .sendOracle table interface compute fun handle =>
        keepOracles (next handle)
          (earlier.comp (OracleMap.fst scope.bundle (OracleBundle.of table interface)))
  | _, _, _, _, _, _, _, .challenge field next, earlier =>
      .challenge field fun draw => keepOracles (next draw) earlier
  | _, _, _, _, _, _, _, .proverUpdate update next, earlier =>
      .proverUpdate update (keepOracles next earlier)
  | _, _, _, _, _, _, _, .verifierRun check next, earlier =>
      .verifierRun check fun value => keepOracles (next value) earlier

/-- The public data and oracle access of a live front. The map to the logical bits must
answer every query from the configured bundle and give exactly the placed record bits.
The carried identities are those that later stages still need. -/
structure IntegerStage where
  /-- The admitted census and placement. -/
  plan : ConfiguredLayout
  /-- The levels over the resulting bit vector. -/
  levels : ExponentSchedule plan.system.logBits
  /-- The source classes of the leaf split. -/
  sources : LogicalSources plan.system.logBits
  /-- The primitive sources and wire order of the configured classes. -/
  catalogue : SourceCatalogue plan sources
  /-- The data already public before the prime choice. -/
  Stage : Type
  /-- All oracles present at the start of the front. -/
  bundle : OracleBundle
  /-- The trace and advice that determine the records. -/
  witness : bundle.Data → plan.Witness
  /-- Query access to the logical vector. -/
  projection : OracleMap bundle (integerBitsOracle plan.system)
  /-- The projection uses the census and the words of this witness. -/
  projection_eq : ∀ data, projection.f data = plan.witnessBits (witness data)
  /-- Identities that do not close in this stage. -/
  carried : Set (Stage × bundle.Data)

namespace IntegerStage

variable (stage : IntegerStage)

/-- The configured oracles and the complete auxiliary payload. The one-level
transport removes the empty payload and returns the original bundle.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_session` -/
@[reducible] def extended : OracleBundle :=
  stage.bundle.sum (OracleBundle.of stage.levels.Payload stage.levels.payloadInterface)

/-- The bits of the placed records, including the public padding. -/
def bits (data : stage.bundle.Data) : stage.plan.system.Bits :=
  stage.plan.witnessBits (stage.witness data)

/-- The earlier identities and all integer equations of the admitted layout. -/
def inputLanguage : Set (stage.Stage × stage.bundle.Data) :=
  {input | input ∈ stage.carried ∧ IntegerEquationsHold stage.plan.system (stage.bits input.2)}

/-- A true pending query with a positive modulus that leaves room for every row sum.
The point has one coordinate per bit variable by construction.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::PublicInput::level_tensors` -/
def queryLanguage : Set ((stage.Stage × BitQuery stage.plan.system) × stage.bundle.Data) :=
  {input | (input.1.1, input.2) ∈ stage.carried ∧ 0 < input.1.2.prime ∧
    stage.levels.AdmitsModulus input.1.2.prime ∧
    (input.1.2, stage.bits input.2) ∈ bitQueryLanguage stage.plan.system}

/-- A soundness claim after the send does not require honest partial sums. The exponent
argument must work on whatever table the prover supplied. -/
def sentLanguage : Set ((stage.Stage × BitQuery stage.plan.system) × stage.extended.Data) :=
  {output | (output.1, output.2.1) ∈ stage.queryLanguage}

/-- The honest auxiliary oracle contains every bit of every nonterminal partial sum. -/
def honestLanguage : Set ((stage.Stage × BitQuery stage.plan.system) × stage.extended.Data) :=
  {output | output ∈ stage.sentLanguage ∧ output.2.2 =
    stage.levels.packTables (stage.levels.honestAuxiliaryTables output.1.2.point (stage.bits output.2.1))}

/-- The output records the actual split, including its public weight coordinates. -/
abbrev Split := BoundSplit stage.plan.system stage.levels stage.sources

/-- The combined weight of the original bits before decomposition into sources. -/
def originalWeight (split : stage.Split) (index : Fin (2 ^ stage.plan.system.logBits)) : F128 :=
  stage.levels.tableWeight split.query.point split.leaf split.coefficients 0 index

/-- Reconstruct every pending claim in catalogue order from the same split. -/
def claims (split : stage.Split) : LogicalClaims stage.levels :=
  stage.catalogue.binding.claims stage.levels split.query.point split.leaf split.coefficients
    split.values

/-- The earlier identities, decoder pieces and normalized claims on the original and
auxiliary tables are all true. -/
def outputLanguage : Set ((stage.Stage × stage.Split) × stage.extended.Data) :=
  {output | (output.1.1, output.2.1) ∈ stage.carried ∧
    (stage.claims output.1.2).Holds (stage.bits output.2.1) (stage.levels.tablesOf output.2.2)}

/-- The partial tables depend on the pending query as well as on the original bits.
`crates/binary-jolt-prover/src/bitz/front/arithmetic.rs::IntegerRun::prove_arithmetic` -/
def sendPartials :
    Choreo.OracleScript (stage.Stage × BitQuery stage.plan.system) stage.bundle
      (stage.Stage × BitQuery stage.plan.system) stage.extended
      (auxiliaryProtocolSpec stage.levels.Payload stage.levels.payloadInterface) :=
  fun input => auxiliarySend _ stage.bundle _ stage.levels.payloadInterface
    (fun data => stage.levels.packTables
      (stage.levels.honestAuxiliaryTables input.2.point (stage.bits data))) input

/-- One arity-four layer on the logical bits and the live intervals of the
payload. The shared Sum-check consumes the same four coefficients per round.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
def logicalLayer (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    {prime : ℕ} (point : Fin system.logBits → ZMod prime) (layer : ℕ) :
    Choreo.OracleScript (LayerState schedule layer) (logicalOracles system schedule)
      (LayerState schedule (layer + 1)) (logicalOracles system schedule)
      (layerProtocolSpec schedule layer) :=
  protocol
    input state
    run finalRound, oracles tables ← layerRounds schedule (logicalOracles system schedule)
      (fun data => schedule.logicalBits data.1 data.2) point layer
    prover sends children : Fin 4 → F128 := fun child =>
      multilinearAt finalRound.point
        (schedule.childTable point (schedule.logicalBits tables.1 tables.2) layer child)
    verifier checks "layer product" : finalRound.claim = ∏ child, children child
    verifier sends challenge selector : Fin 2 → F128
    output ⟨schedule.childPoint layer finalRound.point selector,
        ∑ child : Fin 4, cubeWeight selector child * children child⟩, oracles tables

/-- Bind the source values and the partial tables to the same target. A single
piece takes the target without a message.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def recordSplits (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    {sources : LogicalSources system.logBits} (binding : LeafBinding sources)
    (query : BitQuery system) (leaf : Fin (schedule.parentVars schedule.layerCount) → F128)
    (coefficients : Fin schedule.equationCount → F128) (target : F128) :
    Choreo.OracleScript (LayerState schedule schedule.layerCount) (logicalOracles system schedule)
      (BoundSplit system schedule sources) (logicalOracles system schedule)
      (logicalSplitProtocolSpec schedule sources) :=
  protocol
    input _
    run sent, oracles tables ← sendFieldValues _ (logicalOracles system schedule)
      (logicalSplitArity schedule sources) fun data =>
        splitVector schedule sources
          (binding.splits schedule query.point leaf coefficients data.1 data.2)
    verifier checks "split sum" :
      (∑ piece, (valuesOfVector schedule sources target sent).1 piece) +
        (∑ level, (valuesOfVector schedule sources target sent).2 level) = target
    output (⟨query, leaf, coefficients, valuesOfVector schedule sources target sent⟩ :
      BoundSplit system schedule sources), oracles tables

/-- Check the terminal partials of the projected tables before drawing the column point.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::PublicInput::check_target` -/
def logicalTerminalCheck (system : IntegerSystem) (schedule : ExponentSchedule system.logBits) :
    Choreo.OracleScript (BitQuery system) (logicalOracles system schedule)
      (Fin (2 ^ schedule.columnLog schedule.terminal) → Word) (logicalOracles system schedule)
      (terminalPartialsProtocolSpec schedule) :=
  protocol
    input query, oracles tables
    prover sends partials : Fin (2 ^ schedule.columnLog schedule.terminal) → Word :=
      schedule.honestTerminalPartials query.point (schedule.logicalBits tables.1 tables.2)
    verifier checks "modulus admitted" : schedule.AdmitsModulus query.prime
    verifier checks "terminal target" : schedule.terminalTarget query.point partials = query.value
    output partials, oracles tables

-- CHECK: crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::draw_point and
-- crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::bind_roots skip empty vectors.
/-- The configured exponent argument uses the same layers as the standalone protocol.
At the final send it binds primitive sources, with the public padding removed.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def bindRecordLeaves (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    {sources : LogicalSources system.logBits} (binding : LeafBinding sources) :
    Choreo.OracleScript (BitQuery system) (logicalOracles system schedule)
      (BoundSplit system schedule sources) (logicalOracles system schedule)
      (logicalArgumentProtocolSpec schedule sources) :=
  protocol
    input query
    run partials ← logicalTerminalCheck system schedule
    run columnPoint ← drawPoint _ (logicalOracles system schedule) schedule.maxColumnLog
    run roots ← sendFieldValues _ (logicalOracles system schedule) schedule.nonterminalCount
      fun data level => schedule.honestRoot query.point (schedule.logicalBits data.1 data.2)
        columnPoint level
    run slotPoint ← drawPoint _ (logicalOracles system schedule) schedule.slotLog
    repeat layer < schedule.layerCount from
        (⟨schedule.rootPoint columnPoint slotPoint,
          schedule.rootClaim columnPoint slotPoint roots partials⟩ : LayerState schedule 0),
        statement (LayerState schedule layer), oracles (logicalOracles system schedule),
        protocol (layerProtocolSpec schedule layer)
      run logicalLayer system schedule query.point layer
    input leafState, oracles leafTables
    prover sends leaves : Fin schedule.slotCount → F128 := fun slot =>
      schedule.honestLeafValue query.point (schedule.logicalBits leafTables.1 leafTables.2)
        leafState.point slot
    verifier checks "leaf claim" : schedule.leafClaim leafState.point leaves = leafState.claim
    verifier sends challenge coefficients : Fin schedule.equationCount → F128
    run recordSplits system schedule binding query leafState.point coefficients
      (binding.target schedule query.point leafState.point coefficients
        (schedule.combinedValue leafState.point coefficients leaves partials))

/-- The terminal check, product layers, leaf equations and source binding on the
projected oracles. Return the original bundle for later stages.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
def openPartials :
    Choreo.OracleScript (stage.Stage × BitQuery stage.plan.system) stage.extended
      (stage.Stage × stage.Split) stage.extended
      (logicalArgumentProtocolSpec stage.levels stage.sources) :=
  fun input =>
    let argument := bindRecordLeaves stage.plan.system stage.levels stage.catalogue.binding input.2
    let route := stage.projection.par stage.levels.tableProjection
    Choreo.check "positive modulus" (decide (0 < input.2.prime)) <|
    keepOracles ((argument.mapBundle (c' := .base stage.extended) route).mapStmt
      (fun claims => (input.1, claims))) (OracleMap.id stage.extended)

/-- The exponent ledger is independent of the contents of the commitment. -/
def openingError := checksError stage.levels stage.sources

/-- The exponent argument begins with the oracle message. The one-level case uses
the unique empty family, which replay represents by absence of the commitment. -/
def finishFront :
    Choreo.OracleScript (stage.Stage × BitQuery stage.plan.system) stage.bundle
      (stage.Stage × stage.Split) stage.extended
      (configuredPayloadProtocolSpec stage.levels stage.sources) :=
  protocol
    input statement
    run pending ← stage.sendPartials
    run stage.openPartials

/-- Save the data from before the prime choice alongside the pending query. -/
def prefixLift : Choreo.ContextLift stage.Stage Unit (stage.Stage × BitQuery stage.plan.system)
    (BitQuery stage.plan.system) stage.bundle stage.bundle Unit Unit Unit Unit where
  proj _ := ()
  lift := Prod.mk
  get _ _ := ()
  put _ _ _ := ()

/-- Rust's prime choice and both modular reductions on the configured records. -/
def modularPrefix (source : PrimeSource) :=
  Choreo.liftContext (bitzFrontOn stage.plan.system stage.bundle stage.bits source) stage.prefixLift

/-- The live front with the planner's prime source, through the normalized claims.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def bitzFront (source : PrimeSource) :
    Choreo.OracleScript stage.Stage stage.bundle (stage.Stage × stage.Split)
      stage.extended (configuredProtocolSpec stage.levels stage.sources
        (bitzFrontProtocolSpec source stage.plan.system)) :=
  protocol
    input statement
    run pending ← stage.modularPrefix source
    run stage.finishFront

/-- The same front with a uniform prime from the admitted interval. -/
def idealBitzFront (interval : SamplingInterval) :
    Choreo.OracleScript stage.Stage stage.bundle (stage.Stage × stage.Split)
      stage.extended
      (configuredProtocolSpec stage.levels stage.sources
        (idealBitzFrontProtocolSpec interval stage.plan.system)) :=
  protocol
    input statement
    run pending ← Choreo.liftContext
      (idealBitzFrontOn stage.plan.system stage.bundle stage.bits interval) stage.prefixLift
    run stage.finishFront

/-- The planner prices the reserved capacities. The stage checks the system obtained
by binding the live counts, with the selected levels and the incoming transcript cursor.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare`,
`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select` -/
def Planned (schedule : PrimeSchedule) (cursor : LaneCursor) : Prop :=
  schedule.system = stage.plan.system ∧
    ({schedule with system := stage.plan.system} : PrimeSchedule).MatchesPlanner
      stage.levels stage.plan.layout cursor stage.plan.logT

/-- Recover the typed split from the recorded draws and decoded messages. -/
def splitOf (result : ArithmeticReplay stage.plan.system stage.levels stage.sources) : stage.Split :=
  ⟨result.modular.output, result.leaf, result.exponent.coefficients, result.splits⟩

/-- The configured transcript retains the entire supplied commitment. Only the projected
intervals are used by the exponent argument. -/
def configuredTranscript (source : PrimeSource)
    (messages : ArithmeticMessages stage.plan.system stage.levels stage.sources)
    (result : ArithmeticReplay stage.plan.system stage.levels stage.sources) (padding : RawDraws)
    (payload : stage.levels.Payload) :
    OracleTranscript (configuredProtocolSpec stage.levels stage.sources
      (bitzFrontProtocolSpec source stage.plan.system)) :=
  Generic.Transcript.append (bitzFrontProtocolSpec source stage.plan.system)
    (fun _ => configuredPayloadProtocolSpec stage.levels stage.sources)
    (bitzFrontTranscript stage.plan.system source (padRawDraws result.modular.primeDraws padding)
      messages.modular result.modular.draws)
    ⟨payload, (exponentTranscript stage.plan.system stage.levels stage.sources messages
      result.exponent result.splits (stage.levels.tablesOf payload)).2⟩

end IntegerStage

section

variable (system : IntegerSystem) (levels : ExponentSchedule system.logBits)
  (sources : LogicalSources system.logBits)

/-- The split on the logical partition returns claims on the input bits and the
live tables. The configured front changes the binding at the last check. -/
def logicalArgument :
    Choreo.OracleScript (BitQuery system) (logicalOracles system levels)
      (LogicalClaims levels) (logicalOracles system levels)
      (logicalArgumentProtocolSpec levels sources) :=
  fun query =>
    (IntegerStage.bindRecordLeaves system levels (logicalBinding sources) query).mapStmt fun split =>
      levels.logicalClaims sources query.point split.leaf split.coefficients split.values

/-- The live tables and the exponent argument in logical coordinates. The one-level
front has a unique empty family of partial tables. -/
def logicalFront :
    Choreo.OracleScript (BitQuery system) (integerBitsOracle system) (LogicalClaims levels)
      (logicalOracles system levels) (logicalFrontProtocolSpec levels sources) :=
  protocol
    input query, oracles bits
    prover sends oracle partialTables : levels.AuxiliaryTables using levels.tableInterface :=
      levels.honestAuxiliaryTables query.point bits
    run logicalArgument system levels sources using (bits, partialTables)

/-- The complete logical front with the sampled or fixed prime source.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def fullLogicalFront (source : PrimeSource) :
    Choreo.OracleScript Unit (integerBitsOracle system) (LogicalClaims levels)
      (logicalOracles system levels) (fullLogicalFrontProtocolSpec source system levels sources) :=
  protocol
    input statement
    run query ← bitzFront system source
    run logicalFront system levels sources

/-- The same logical exponent checks after ideal prime sampling. -/
def idealFullLogicalFront (interval : SamplingInterval) :
    Choreo.OracleScript Unit (integerBitsOracle system) (LogicalClaims levels)
      (logicalOracles system levels)
      (PFunctor.FreeM.append (idealBitzFrontProtocolSpec interval system) fun _ =>
        logicalFrontProtocolSpec levels sources) :=
  protocol
    input statement
    run query ← idealBitzFront system interval
    run logicalFront system levels sources

end

/-- Charge the projection grind before requesting any sampler bytes.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay` -/
def PrimeSchedule.runFront (schedule : PrimeSchedule) (levels : ExponentSchedule schedule.system.logBits)
    {sources : LogicalSources schedule.system.logBits} (binding : LeafBinding sources)
    (hProth : ProthPrimesPrime)
    (hCount : PublishedPrimeCountBound) {reserved : ℕ} (front : ReservedFront reserved)
    (messages : ArithmeticMessages schedule.system levels sources) (bytes : List (Fin 256)) :
    FS ReplayFailure (ArithmeticReplay schedule.system levels sources) :=
  if schedule.preSamplingFails then failWith (.sampler .work)
  else runBoundFront schedule.system levels sources binding (schedule.source hProth hCount)
    front messages bytes

end BinaryJoltQed.Piop.Integer
