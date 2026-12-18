import BinaryJoltQed.Piop.Integer.Defs.Leaves
import BinaryJoltQed.Piop.Integer.Defs.Replay
import BinaryJoltQed.Verifier.Stages.Arithmetic
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# Replay of the arithmetic front through the pending claims

The reserved M capacity determines whether the verifier reads a front. The plan
determines whether the verifier reads an auxiliary commitment. Replay takes the
decoded words separately. It reads the prime and modular challenges from a byte stream, then draws the exponent challenges through the verifier's
transcript program. Both streams retain their unused suffixes. As in the interactive protocol,
replay checks nonce bounds and leaves hash verification to the sponge.

## Main definitions

* `ArithmeticMessages`, `ArithmeticReplay` give the messages, draws and pending claims.
* `runArithmeticFront` checks the reserved front. `runAbsentFront` checks absence.
* `arithmeticTranscript` places those messages and draws in protocol order.

## Main results

The refinement statements are in `Piop/Integer/ReplayStatements.lean`.

-- CHECK: `Verifier/Stages/Arithmetic.lean` still needs decoded messages and a stage program.
-- `Verifier/Transcript/Program.lean` needs byte squeezes to replay the modular draws in that
-- same program. `Defs/Execution.lean` specifies their order and the decoder interface.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction PFunctor
open BinaryJoltQed.Bytecode BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Arithmetic

variable {logBits : ℕ} (schedule : ExponentSchedule logBits)

/-- The four nonconstant coefficients of each round and the four children of one layer.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
structure LayerMessages (layer : ℕ) where
  /-- Coefficients in increasing degree, starting at one. -/
  coefficients : Fin (schedule.parentVars layer) → Fin 4 → F128
  /-- Each quartic round requires a nonce.
  `crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_round` -/
  roundNonces : Fin (schedule.parentVars layer) → Option UInt64
  /-- The selector has loss two.
  `crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::draw_child` -/
  selectorNonce : Option UInt64
  /-- Values whose product must equal the reduced claim. -/
  children : Fin 4 → F128

/-- The point of a layer's Sum-check and the selector drawn after the children. -/
structure LayerDraws (layer : ℕ) where
  /-- One challenge per parent variable. -/
  rounds : Fin (schedule.parentVars layer) → F128
  /-- The two coordinates that select among the four children. -/
  selector : Fin 2 → F128

/-- The binary field challenges of the exponent argument in draw order.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
structure ExponentDraws where
  /-- The shared point of the columns. -/
  columns : Fin schedule.maxColumnLog → F128
  /-- The point that combines the roots. -/
  slots : Fin schedule.slotLog → F128
  /-- Round challenges and selector for each layer. -/
  layers : (layer : Fin schedule.layerCount) → LayerDraws schedule layer
  /-- The coefficient of each leaf or parity equation. -/
  coefficients : Fin schedule.equationCount → F128

/-- The prefix of the field challenge list consumed by the exponent argument. -/
def ExponentDraws.toList {schedule : ExponentSchedule logBits}
    (draws : ExponentDraws schedule) : List F128 :=
  List.ofFn draws.columns ++ List.ofFn draws.slots ++
    (List.finRange schedule.layerCount).flatMap (fun layer =>
      List.ofFn (draws.layers layer).rounds ++ List.ofFn (draws.layers layer).selector) ++
    List.ofFn draws.coefficients

/-- Draw the coordinates of a point, one field element per round. -/
def drawRoundPoint : (count : ℕ) → FS ReplayFailure (Fin count → F128)
  | 0 => pure Fin.elim0
  | count + 1 => do
    let first ← challenge
    let rest ← drawRoundPoint count
    pure (Fin.cons first rest)

/-- A nonempty point uses one vector squeeze. A zero-dimensional point needs
no transcript instruction.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::draw_point` -/
def drawVectorPoint : (count : ℕ) → FS ReplayFailure (Fin count → F128)
  | 0 => pure Fin.elim0
  | count + 1 => do
    let values ← drawF (count + 1)
    pure fun index => values[index]

/-- A nonce must fit the site bound and the 32-bit challenge input.
`crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce` -/
def nonceValid (bits : ℕ) (nonce : Option UInt64) : Bool :=
  decide (bits ≤ Verifier.Decode.maxGrindBits) && grindShape bits nonce

/-- Empty column and slot points require no transcript instruction. For a positive
dimension the stream checks the nonce before the transcript checks the proof of work.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::draw_point`,
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::grind_sites_with_ticks` -/
def drawExponentPoint (count : ℕ) (nonce : Option UInt64) :
    FS ReplayFailure (Fin count → F128) := do
  let bits := Nat.clog 2 count
  unless nonceValid bits nonce do failWith (.wire .proofShape)
  if 0 < count then checkGrind bits nonce
  drawVectorPoint count

-- keep: (b) a single level leaves the entire continuation unchanged at the slot site.
example (single : schedule.nonterminalCount = 0) {α : Type} (next : FS ReplayFailure α) :
    (drawExponentPoint schedule.slotLog none >>= fun _ => next) = next := by
  have empty : schedule.slotLog = 0 := by
    rw [ExponentSchedule.slotLog, ExponentSchedule.slotCount, single]
    rfl
  rw [empty]
  rfl

/-- Check the inline nonce before absorbing the round's four coefficients. The proof
of work covers those coefficients and precedes the challenge.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_round` -/
def drawLayerRounds : (count : ℕ) → (Fin count → Fin 4 → F128) →
    (Fin count → Option UInt64) → FS ReplayFailure (Fin count → F128)
  | 0, _, _ => pure Fin.elim0
  | count + 1, coefficients, nonces => do
    unless nonceValid 2 (nonces 0) do failWith (.wire .proofShape)
    absorbMsg (.fields (Array.ofFn (coefficients 0)))
    checkGrind 2 (nonces 0)
    let first ← challenge
    let rest ← drawLayerRounds count (fun round => coefficients round.succ)
      (fun round => nonces round.succ)
    pure (Fin.cons first rest)

-- keep: (b) an invalid layer nonce fails before the coefficients enter the transcript.
example : drawLayerRounds 1 (fun _ _ => 0) (fun _ => some 512) =
    .fail (.wire .proofShape) := by rfl

/-- The verifier recovers the constant coefficient from the current claim and the
parent coordinate, then evaluates the quartic at the round challenge.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify_rounds` -/
def nextLayerClaim (claim parentCoordinate : F128) (coefficients : Fin 4 → F128)
    (draw : F128) : F128 :=
  claim - parentCoordinate * ∑ degree, coefficients degree +
    ∑ degree : Fin 4, coefficients degree * draw ^ (degree.val + 1)

/-- Replay the first `count` layers. Each layer checks the product before drawing its
selector. A layer with no parent variables checks the incoming claim directly.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
def replayLayers (initial : LayerState schedule 0) : (count : ℕ) →
    ((layer : Fin count) → LayerMessages schedule layer) →
    FS ReplayFailure (((layer : Fin count) → LayerDraws schedule layer) × LayerState schedule count)
  | 0, _ => pure (fun index => index.elim0, initial)
  | count + 1, messages => do
    let (previous, state) ← replayLayers initial count (fun layer => messages layer.castSucc)
    let current := messages (Fin.last count)
    let rounds ← drawLayerRounds (schedule.parentVars count) current.coefficients current.roundNonces
    let claim := (List.finRange (schedule.parentVars count)).foldl (fun value round =>
      nextLayerClaim value (state.point round) (current.coefficients round) (rounds round))
      state.claim
    absorbMsg (.fields (Array.ofFn current.children))
    unless claim = ∏ child, current.children child do
      failWith (.check "layer product")
    unless nonceValid 1 current.selectorNonce do failWith (.wire .proofShape)
    checkGrind 1 current.selectorNonce
    let selector ← drawF 2
    let draws : LayerDraws schedule count := ⟨rounds, fun index => selector[index]⟩
    pure (Fin.snoc (α := fun layer : Fin (count + 1) => LayerDraws schedule layer) previous draws,
      ⟨schedule.childPoint count rounds draws.selector,
        ∑ child : Fin 4, cubeWeight draws.selector child * current.children child⟩)

variable (system : IntegerSystem) (levels : ExponentSchedule system.logBits)
  (sources : LogicalSources system.logBits)

/-- The verifier reads the modular words, exponent messages and inline nonces.
The verifier never reads the contents of the auxiliary table in this stage.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
structure ArithmeticMessages where
  /-- The words of the two modular Sum-checks. -/
  modular : FrontMessages system
  /-- The disclosed partials of the terminal level. -/
  partials : Fin (2 ^ levels.columnLog levels.terminal) → Word
  /-- The nonce before the column point when the difficulty is positive.
  `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::root_grind_bits` -/
  columnsNonce : Option UInt64
  /-- The nonce before the slot point when the difficulty is positive.
  `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::slot_grind_bits` -/
  slotsNonce : Option UInt64
  /-- One shared root per nonterminal level. -/
  roots : Fin levels.nonterminalCount → F128
  /-- The coefficients and children of each layer. -/
  layers : (layer : Fin levels.layerCount) → LayerMessages levels layer
  /-- The unpadded leaves of the product trees. -/
  leaves : Fin levels.slotCount → F128
  /-- Only a claim with more than one piece has a split payload. -/
  splits : Option (SplitValues levels sources)

/-- The arithmetic stage returns the actual draws, the unused bytes, the decoded splits
and the pending claims. The transcript interpreter returns the unused field elements. -/
structure ArithmeticReplay where
  /-- The consumed prime draws, wide challenges and query. -/
  modular : FrontReplay system
  /-- Bytes after the final wide challenge. -/
  unusedBytes : List (Fin 256)
  /-- The field elements drawn after the modular checks. -/
  exponent : ExponentDraws levels
  /-- The leaf point used to form every source weight. -/
  leaf : Fin (levels.parentVars levels.layerCount) → F128
  /-- The values assigned to the pieces, including an implicit single value. -/
  splits : SplitValues levels sources
  /-- The decoder pieces and normalized claims. -/
  output : LogicalClaims levels

/-- Recover an omitted single split from the target. Reject a missing multi-piece payload,
an extra payload or a split sum different from the target.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def decodeSplits (payload : Option (SplitValues levels sources)) (target : F128) :
    FS ReplayFailure (SplitValues levels sources) := do
  let multiple := decide (1 < sources.pieceCount + levels.nonterminalCount)
  unless payload.isSome = multiple do failWith (.check "split count")
  if let some sent := payload then
    absorbMsg (.fields ((Array.ofFn sent.1) ++ (Array.ofFn sent.2)))
  let values := payload.getD (fun _ => target, fun _ => target)
  unless (∑ piece, values.1 piece) + (∑ level, values.2 level) = target do
    failWith (.check "split sum")
  pure values

/-- The verifier reads the M front exactly when some class reserves space.
`crates/binary-jolt-verifier/src/bitz/front.rs::plan` -/
structure ReservedFront (reserved : ℕ) where
  /-- The optional auxiliary commitment belongs to the selected front.
  `crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
  value : When (decide (0 < reserved)) ArithmeticFrontPlaceholder

variable {reserved : ℕ}

/-- Expose the front selected by the reserved capacity.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
def ReservedFront.toOption (front : ReservedFront reserved) : Option ArithmeticFrontPlaceholder :=
  front.value.toOption

/-- Continue with the partials once the prime-field checks have produced a query.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
def runExponent (binding : LeafBinding sources)
    (messages : ArithmeticMessages system levels sources) (modular : FrontReplay system)
    (unused : List (Fin 256)) : FS ReplayFailure (ArithmeticReplay system levels sources) := do
  let query := modular.output
  unless levels.AdmitsModulus query.prime do failWith (.check "modulus admitted")
  unless levels.terminalTarget query.point messages.partials = query.value do
    failWith (.check "terminal target")
  absorbMsg (.fields (Array.ofFn fun index => Bridge.rawField (messages.partials index)))
  let columnPoint ← drawExponentPoint levels.maxColumnLog messages.columnsNonce
  if 0 < levels.nonterminalCount then absorbMsg (.fields (Array.ofFn messages.roots))
  let slotPoint ← drawExponentPoint levels.slotLog messages.slotsNonce
  let root : LayerState levels 0 := ⟨levels.rootPoint columnPoint slotPoint,
    levels.rootClaim columnPoint slotPoint messages.roots messages.partials⟩
  let (layers, leaf) ← replayLayers levels root levels.layerCount messages.layers
  absorbMsg (.fields (Array.ofFn messages.leaves))
  unless levels.leafClaim leaf.point messages.leaves = leaf.claim do
    failWith (.check "leaf claim")
  let coefficients ← drawVectorPoint levels.equationCount
  let target := levels.combinedValue leaf.point coefficients messages.leaves messages.partials
  let splits ← decodeSplits system levels sources messages.splits
    (binding.target levels query.point leaf.point coefficients target)
  pure ⟨modular, unused, ⟨columnPoint, slotPoint, layers, coefficients⟩, leaf.point, splits,
    binding.claims levels query.point leaf.point coefficients splits⟩

/-- Check a reserved arithmetic front. The prefix needs the explicit byte stream because
`FS.draw` can request only multiples of 16 bytes. All later challenges use `FS.draw`.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def runBoundFront (binding : LeafBinding sources) (source : PrimeSource)
    (front : ReservedFront reserved)
    (messages : ArithmeticMessages system levels sources) (bytes : List (Fin 256)) :
    FS ReplayFailure (ArithmeticReplay system levels sources) := do
  let some record := front.toOption | failWith (.check "absent arithmetic")
  unless record.commitsAuxiliaryTable = decide (0 < levels.nonterminalCount) do
    failWith (.check "auxiliary commitment")
  let (modular, unused) ← match (replayBitzFront system source messages.modular).run bytes with
    | .error failure => failWith failure
    | .ok result => pure result
  runExponent system levels sources binding messages modular unused

/-- The standalone exponent protocol splits logical bits directly. The configured
front instead uses the catalogue and public padding in `runBoundFront`.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def runArithmeticFront :=
  runBoundFront system levels sources (reserved := reserved)
    (logicalBinding sources)

/-- The verifier skips the M front when all capacities are zero.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
def runAbsentFront (front : ReservedFront reserved) : FS ReplayFailure Unit :=
  if front.toOption.isSome then failWith (.check "unexpected arithmetic") else pure ()

section

open FreeM

variable (classes : LogicalSources logBits)

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind
-- assigns a single piece its adjusted target without reading a field element.
/-- The number of values sent for one combined claim, before separating the
source classes from the auxiliary tables.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::split_arity` -/
def logicalSplitArity : ℕ :=
  let count := classes.pieceCount + schedule.nonterminalCount
  if 1 < count then count else 0

/-- In proof order, the original sources precede the auxiliary intervals. -/
def splitVector (values : SplitValues schedule classes) :
    Fin (logicalSplitArity schedule classes) → F128 :=
  fun index => pointAt (Fin.append values.1 values.2) index

/-- A single piece takes the target. Otherwise the verifier reads each source
in catalogue order followed by the partial tables in level order.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
def valuesOfVector (target : F128) (sent : Fin (logicalSplitArity schedule classes) → F128) :
    SplitValues schedule classes :=
  let value := fun index : ℕ =>
    if 1 < classes.pieceCount + schedule.nonterminalCount then pointAt sent index else target
  (fun piece => value piece, fun level => value (classes.pieceCount + level.val))

/-- The split message is empty when the verifier can recover every value. -/
abbrev logicalSplitProtocolSpec : OracleProtocolSpec :=
  FreeM.append (fieldValuesProtocolSpec (logicalSplitArity schedule classes)) fun _ =>
    OracleProtocolSpec.done

/-- The leaf values, the equation coefficients and the split message. -/
abbrev logicalLeafProtocolSpec : OracleProtocolSpec :=
  FreeM.append (leafValuesProtocolSpec schedule) fun _ =>
    FreeM.append (combinationProtocolSpec schedule) fun _ =>
      logicalSplitProtocolSpec schedule classes

/-- The exponent checks on the projected tables use the same rounds and
challenges as the checks on the committed payload.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
abbrev logicalArgumentProtocolSpec : OracleProtocolSpec :=
  FreeM.append (terminalPartialsProtocolSpec schedule) fun _ =>
    FreeM.append (columnPointProtocolSpec schedule) fun _ =>
      FreeM.append (assertedRootsProtocolSpec schedule) fun _ =>
        FreeM.append (slotPointProtocolSpec schedule) fun _ =>
          Choreo.repeatProtocolSpec (layerProtocolSpec schedule) schedule.layerCount
            (logicalLeafProtocolSpec schedule classes)

/-- The projected partial tables followed by the exponent checks. The unique
empty family represents the absence of a commitment in the one-level case. -/
abbrev logicalFrontProtocolSpec : OracleProtocolSpec :=
  FreeM.append (auxiliaryProtocolSpec schedule.AuxiliaryTables schedule.tableInterface) fun _ =>
    logicalArgumentProtocolSpec schedule classes

/-- The sampled prime and modular checks followed by the logical exponent front. -/
abbrev fullLogicalFrontProtocolSpec (source : PrimeSource) (system : IntegerSystem)
    (levels : ExponentSchedule system.logBits) (classes : LogicalSources system.logBits) :
    OracleProtocolSpec :=
  FreeM.append (bitzFrontProtocolSpec source system) fun _ => logicalFrontProtocolSpec levels classes

/-- The equality-factored rounds in draw order. Each message omits the constant
coefficient, which the verifier recovers using the parent point. -/
def layerRoundTranscript : (count : ℕ) → (Fin count → Fin 4 → F128) → (Fin count → F128) →
    OracleTranscript (layerCodec.sumcheckProtocolSpec count)
  | 0, _, _ => ⟨⟩
  | count + 1, coefficients, draws =>
    ⟨coefficients 0, draws 0, layerRoundTranscript count (Fin.tail coefficients) (Fin.tail draws)⟩

/-- The layer transcript pairs each round's four coefficients with its challenge and ends
with the children and their selector. -/
def layerTranscript (layer : ℕ) (messages : LayerMessages schedule layer)
    (draws : LayerDraws schedule layer) : OracleTranscript (layerProtocolSpec schedule layer) :=
  Generic.Transcript.append (layerCodec.sumcheckProtocolSpec (schedule.parentVars layer))
    (fun _ => FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec)
    (layerRoundTranscript (schedule.parentVars layer) messages.coefficients draws.rounds)
    ⟨messages.children, draws.selector, ⟨⟩⟩

/-- A point of dimension zero costs no challenge. -/
def pointTranscript : (dimension : ℕ) → (Fin dimension → F128) →
    OracleTranscript (pointProtocolSpec dimension)
  | 0, _ => ⟨⟩
  | _ + 1, point => ⟨point, ⟨⟩⟩

/-- An empty vector costs no message. -/
def fieldValuesTranscript : (count : ℕ) → (Fin count → F128) →
    OracleTranscript (fieldValuesProtocolSpec count)
  | 0, _ => ⟨⟩
  | _ + 1, values => ⟨values, ⟨⟩⟩

/-- The exponent transcript uses the attached auxiliary oracle and the split values after
decoding. With one level, there is just one possible auxiliary oracle, the empty family. -/
def exponentTranscript (messages : ArithmeticMessages system levels sources)
    (draws : ExponentDraws levels) (splits : SplitValues levels sources)
    (tables : levels.AuxiliaryTables) : OracleTranscript (logicalFrontProtocolSpec levels sources) :=
  ⟨tables, messages.partials,
    Generic.Transcript.append (columnPointProtocolSpec levels)
      (fun _ => FreeM.append (assertedRootsProtocolSpec levels) fun _ =>
        FreeM.append (slotPointProtocolSpec levels) fun _ =>
          Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
            (logicalLeafProtocolSpec levels sources))
      (pointTranscript levels.maxColumnLog draws.columns) <|
    Generic.Transcript.append (assertedRootsProtocolSpec levels)
      (fun _ => FreeM.append (slotPointProtocolSpec levels) fun _ =>
        Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
          (logicalLeafProtocolSpec levels sources))
      (fieldValuesTranscript levels.nonterminalCount messages.roots) <|
    Generic.Transcript.append (slotPointProtocolSpec levels)
      (fun _ => Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
        (logicalLeafProtocolSpec levels sources))
      (pointTranscript levels.slotLog draws.slots) <|
    repeatTranscript (layerProtocolSpec levels) levels.layerCount
      (tail := logicalLeafProtocolSpec levels sources)
      (fun layer => layerTranscript levels layer (messages.layers layer) (draws.layers layer))
      ⟨messages.leaves, draws.coefficients,
        Generic.Transcript.append (fieldValuesProtocolSpec (logicalSplitArity levels sources))
          (fun _ => OracleProtocolSpec.done)
          (fieldValuesTranscript _ (splitVector levels sources splits)) ⟨⟩⟩⟩

end

/-- The complete transcript from the recorded draws. Padding fills only raw draws that
the sampler never requested. -/
def arithmeticTranscript (source : PrimeSource) (messages : ArithmeticMessages system levels sources)
    (result : ArithmeticReplay system levels sources) (padding : RawDraws)
    (tables : levels.AuxiliaryTables) :
    OracleTranscript (fullLogicalFrontProtocolSpec source system levels sources) :=
  Generic.Transcript.append (bitzFrontProtocolSpec source system)
    (fun _ => logicalFrontProtocolSpec levels sources)
    (bitzFrontTranscript system source (padRawDraws result.modular.primeDraws padding)
      messages.modular result.modular.draws)
    (exponentTranscript system levels sources messages result.exponent result.splits tables)

end BinaryJoltQed.Piop.Integer
