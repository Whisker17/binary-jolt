import BinaryJoltQed.Piop.Composition.Defs.Phases
import BinaryJoltQed.Piop.Integer.Defs.Single

/-!
# The phases of the integer front

The arithmetic and exponent arguments each restart their round numbers. A sampled
prime adds one draw to the outer arithmetic layer. A fixed prime adds none.

## Main definitions

* `modular` names the joint draw, the two Sum-checks and the claim weights.
* `exponent` names each layer's parent rounds and child selector.
* `single` and `multiple` attach these names to the two forms of the front.

## Main results

`phase_correspondence` compares these names with the phases of the selected plan.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.PhaseMap

open Interactive Interaction PFunctor FreeM Integer Ledger

/-- The record rounds belong to layer zero and the bit rounds to layer one.
The joint challenge follows the prime draw exactly when the prime is sampled.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
def modular (system : IntegerSystem) (sampled : Bool) : PhaseMap (modularFrontProtocolSpec system) :=
  append (jointDrawProtocolSpec system)
    (Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) system.logRecords
      (queryProtocolSpec system))
    (fun _ => some ⟨.bitzArithmetic, 0, .draw sampled.toNat⟩) <|
  Choreo.repeatNodes (M := fun _ => Option PhaseId) (roles := oracleRoles)
    (p := fun _ => outerRoundProtocolSpec) system.logRecords (queryProtocolSpec system)
    (fun round _ => some ⟨.bitzArithmetic, 0, .round round.val⟩) <|
  append (claimValuesProtocolSpec system)
    (FreeM.append (claimWeightsProtocolSpec system) fun _ =>
      Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits bitValueProtocolSpec)
    (fun _ => none) <|
  append (claimWeightsProtocolSpec system)
    (Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits bitValueProtocolSpec)
    (fun _ => some ⟨.bitzArithmetic, 1, .draw 0⟩) <|
  Choreo.repeatNodes (M := fun _ => Option PhaseId) (roles := oracleRoles)
    (p := fun _ => innerRoundProtocolSpec) system.logBits bitValueProtocolSpec
    (fun round _ => some ⟨.bitzArithmetic, 1, .round round.val⟩) (fun _ => none)

/-- The ideal sampler has the same projection site as the bounded sampler.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::arithmetic_rows` -/
def sampled (system : IntegerSystem) (interval : SamplingInterval) :
    PhaseMap (idealBitzFrontProtocolSpec interval system) :=
  append (idealPrimeProtocolSpec interval) (modularFrontProtocolSpec system)
    (fun _ => some ⟨.bitzArithmetic, 0, .draw 0⟩) (modular system true)

variable {logBits : ℕ} (levels : ExponentSchedule logBits)

/-- The selector comes after the child values. Its position is draw zero of the
layer even when the parent has no free coordinates.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
def layer (index : ℕ) : PhaseMap (layerProtocolSpec levels index) :=
  append (layerCodec.sumcheckProtocolSpec (levels.parentVars index))
    (FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec)
    (fun node => some ⟨.bitzExponentLayer, index, .round (localIndex node)⟩)
    (fun _ => some ⟨.bitzExponentLayer, index, .draw 0⟩)

/-- A zero-dimensional point makes no move. The combination of the leaf equations
keeps draw number two even if either of the initial point draws is absent.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
def exponent (sources : LogicalSources logBits) :
    PhaseMap (logicalArgumentProtocolSpec levels sources) :=
  let layers := Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
    (logicalLeafProtocolSpec levels sources)
  let slots := FreeM.append (slotPointProtocolSpec levels) fun _ => layers
  let roots := FreeM.append (assertedRootsProtocolSpec levels) fun _ => slots
  append (terminalPartialsProtocolSpec levels)
    (FreeM.append (columnPointProtocolSpec levels) fun _ => roots) (fun _ => none) <|
  append (columnPointProtocolSpec levels) roots (fun _ => some ⟨.bitzExponent, 0, .draw 0⟩) <|
  append (assertedRootsProtocolSpec levels) slots (fun _ => none) <|
  append (slotPointProtocolSpec levels) layers
    (fun _ => some ⟨.bitzExponent, 0, .draw (if levels.maxColumnLog = 0 then 0 else 1)⟩) <|
  Choreo.repeatNodes (M := fun _ => Option PhaseId) (roles := oracleRoles)
    (p := layerProtocolSpec levels) levels.layerCount (logicalLeafProtocolSpec levels sources)
    (fun index => layer levels index) (fun _ => some ⟨.bitzExponent, 0, .draw 2⟩)

variable (stage : IntegerStage) {start : OracleProtocolSpec}

/-- A single level runs the exponent checks immediately after the modular argument. -/
def single (initial : PhaseMap start) : PhaseMap (stage.singleProtocolSpec start) :=
  append start (logicalArgumentProtocolSpec stage.levels stage.sources)
    initial (exponent stage.levels stage.sources)

/-- The auxiliary commitment of a multilevel plan contributes no draw of its own. -/
def multiple (initial : PhaseMap start) :
    PhaseMap (configuredProtocolSpec stage.levels stage.sources start) :=
  append start (configuredPayloadProtocolSpec stage.levels stage.sources) initial <|
  append (auxiliaryProtocolSpec stage.levels.Payload stage.levels.payloadInterface)
    (logicalArgumentProtocolSpec stage.levels stage.sources) (fun _ => none)
    (exponent stage.levels stage.sources)

end BinaryJoltQed.Piop.Composition.PhaseMap
