import BinaryJoltQed.Piop.Integer.Defs.Planner
import BinaryJoltQed.Piop.Integer.Defs.StageReplay

/-!
# The auxiliary commitment and its projected tables

The exponent checks read only live tables. The opening and its 128 partials read the
entire payload, including every bit beyond the last table. Only the honest prover
sets that tail to zero.

## Main definitions

* `ExponentSchedule.payloadVariables` counts the physical coordinates.
* `ExponentSchedule.tablesOf` reads each live table from its interval.
* `ExponentSchedule.packTables` places the partial sums and fills the tail.
* `ExponentSchedule.payloadInterface` supplies level queries and full opening queries.

## Main results

The capacity, projection and opening identities are in `PayloadStatements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Verifier.Transcript

variable {logBits : ℕ} (levels : ExponentSchedule logBits)

/-- The tables occupy consecutive intervals, largest first.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::layout` -/
def tableOffset (level : ℕ) : ℕ :=
  ((List.range level).map fun index => 2 ^ levels.logBits (index + 1)).sum

namespace ExponentSchedule

/-- The commitment has eight column coordinates and at least one row coordinate.
The planner prices the logical capacity before this rounding.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def payloadVariables : ℕ := 8 + max 1 (Planner.auxiliaryLog levels - 8)

/-- The size of the full payload, zero when there is no auxiliary commitment. -/
def payloadSize : ℕ :=
  if levels.nonterminalCount = 0 then 0 else 2 ^ levels.payloadVariables

/-- All committed bits, with no condition on the unused tail.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxMember` -/
abbrev Payload := Fin levels.payloadSize → Bool

/-- A bit of the commitment. Positions outside the physical domain have no value
in the opening and are extended by zero. -/
def payloadBit (payload : levels.Payload) (position : ℕ) : Bool :=
  if hPosition : position < levels.payloadSize then payload ⟨position, hPosition⟩ else false

/-- Project each live interval back to its original level coordinates. -/
def tablesOf (payload : levels.Payload) : levels.AuxiliaryTables :=
  fun level index => levels.payloadBit payload (tableOffset levels level + index.val)

/-- The honest prover writes the partial bits consecutively and zeroes the remaining bits.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource` -/
def packTables (tables : levels.AuxiliaryTables) : levels.Payload :=
  fun position => (List.finRange levels.nonterminalCount).any fun level =>
    decide (tableOffset levels level ≤ position.val) &&
      boundedBits (tables level) (position.val - tableOffset levels level)

/-- The live queries and the full opening are views of one Boolean payload. -/
abbrev PayloadQuery :=
  levels.tableInterface.Query ⊕ (Fin levels.payloadVariables → F128)

/-- A query to a live level uses its projected bits. A full opening uses every
physical coordinate, with no truncation at the end of the last table. -/
@[reducible] def payloadInterface : OracleInterface levels.Payload where
  Query := levels.PayloadQuery
  spec := levels.PayloadQuery →ₒ F128
  answer payload
    | .inl query => levels.tableInterface.answer (levels.tablesOf payload) query
    | .inr point => multilinearAt point fun position =>
        bitValue (levels.payloadBit payload position.val)

/-- Forward a level query to its interval of the same commitment. -/
def tableProjection :
    OracleMap (OracleBundle.of levels.Payload levels.payloadInterface)
      (OracleBundle.of levels.AuxiliaryTables levels.tableInterface) where
  f := levels.tablesOf
  impl := ⟨fun query => liftM (levels.payloadInterface.spec.query (.inl query))⟩
  law _ _ := rfl

/-- The low seven coordinates index the partials. All remaining coordinates,
including the eighth column coordinate, enter their evaluation.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::terminal` -/
def openingPartials (payload : levels.Payload) (point : Fin levels.payloadVariables → F128)
    (low : Fin 128) : F128 :=
  multilinearAt (Records.subPoint point 7 (levels.payloadVariables - 7)) fun high =>
    bitValue (levels.payloadBit payload (low.val + 128 * high.val))

end ExponentSchedule

/-- The point and partials passed to the separate auxiliary opening.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxPending` -/
structure PendingAuxiliary where
  /-- The column point, low coordinates first. -/
  columns : Fin 8 → F128
  /-- The remaining coordinates of the physical payload. -/
  rows : Fin (levels.payloadVariables - 8) → F128
  /-- One partial per low seven-bit index. -/
  partials : Fin 128 → F128

/-- The host splits the point after its eight column coordinates. -/
def pendingAuxiliary (point : Fin levels.payloadVariables → F128) (partials : Fin 128 → F128) :
    PendingAuxiliary levels :=
  ⟨Records.subPoint point 0 8, Records.subPoint point 8 (levels.payloadVariables - 8), partials⟩

/-- An opening authenticates the partials of the whole payload, tail included. -/
def PendingAuxiliary.Holds {levels : ExponentSchedule logBits} (pending : PendingAuxiliary levels)
    (payload : levels.Payload) : Prop :=
  pending.partials = levels.openingPartials payload fun index =>
    if hColumn : index.val < 8 then pending.columns ⟨index.val, hColumn⟩
    else if hRow : index.val - 8 < levels.payloadVariables - 8 then
      pending.rows ⟨index.val - 8, hRow⟩ else 0


/-- The public data from which the verifier reconstructs the pending claims.
Split indices have the catalogue's size, so no outside piece can be named.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind` -/
structure BoundSplit (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    (sources : LogicalSources system.logBits) where
  /-- The modular query fixes the first table's tensor. -/
  query : BitQuery system
  /-- The shared point of all leaves. -/
  leaf : Fin (schedule.parentVars schedule.layerCount) → F128
  /-- The coefficients of the leaf and parity equations. -/
  coefficients : Fin schedule.equationCount → F128
  /-- The original and auxiliary split values, in proof order. -/
  values : SplitValues schedule sources

open PFunctor FreeM

variable (sources : LogicalSources logBits)

/-- The full payload followed by the exponent argument. The one-level transport
in `Defs/Single.lean` removes the empty oracle from this uniform presentation. -/
abbrev configuredPayloadProtocolSpec : OracleProtocolSpec :=
  FreeM.append (auxiliaryProtocolSpec levels.Payload levels.payloadInterface) fun _ =>
    logicalArgumentProtocolSpec levels sources

/-- The configured front with a given prime-field prefix. -/
abbrev configuredProtocolSpec (start : OracleProtocolSpec) : OracleProtocolSpec :=
  FreeM.append start fun _ => configuredPayloadProtocolSpec levels sources

/-- Every challenge after the layers is uniform. -/
noncomputable instance logicalLeafUniformChallenges :
    Choreo.HasUniformChallenges (logicalLeafProtocolSpec levels sources) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- Every challenge of the exponent argument after the auxiliary oracle is uniform. -/
noncomputable instance logicalArgumentUniformChallenges :
    Choreo.HasUniformChallenges (logicalArgumentProtocolSpec levels sources) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
          @Choreo.HasUniformChallenges.repeatProtocolSpec _ _ _
            (fun layer => layerUniformChallenges levels layer)
            (logicalLeafUniformChallenges levels sources)

/-- The full payload adds no challenge. -/
noncomputable instance configuredPayloadUniformChallenges :
    Choreo.HasUniformChallenges (configuredPayloadProtocolSpec levels sources) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    logicalArgumentUniformChallenges levels sources

/-- The configured front uses uniform draws in both parts. -/
noncomputable instance configuredUniformChallenges (start : OracleProtocolSpec)
    [uniform : Choreo.HasUniformChallenges start] :
    Choreo.HasUniformChallenges (configuredProtocolSpec levels sources start) :=
  @Choreo.HasUniformChallenges.append _ _ uniform fun _ =>
    configuredPayloadUniformChallenges levels sources

/-- The error of each challenge after the layers: $1/2^{128}$ for the equation coefficients, whose
discrepancy is linear in them. -/
noncomputable def logicalLeafError :
    ChallengeNode oracleRoles (logicalLeafProtocolSpec levels sources) → ENNReal :=
  combineDraw (m := fun _ => ENNReal) oracleRoles (leafValuesProtocolSpec levels)
    (fun _ => FreeM.append (combinationProtocolSpec levels) fun _ =>
      logicalSplitProtocolSpec levels sources) (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ENNReal) oracleRoles (combinationProtocolSpec levels)
    (fun _ => logicalSplitProtocolSpec levels sources) (fun _ => fieldAtom) fun _ _ => 0

/-- The exponent checks charge the two point draws, each equality-factored
round and its selector, and the final combination challenge.
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::Batch::bind_leaves` -/
noncomputable def checksError :
    ChallengeNode oracleRoles (logicalArgumentProtocolSpec levels sources) → ENNReal :=
  combineDraw (m := fun _ => ENNReal) oracleRoles (terminalPartialsProtocolSpec levels)
    (fun _ => FreeM.append (columnPointProtocolSpec levels) fun _ =>
      FreeM.append (assertedRootsProtocolSpec levels) fun _ =>
        FreeM.append (slotPointProtocolSpec levels) fun _ =>
          Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
            (logicalLeafProtocolSpec levels sources))
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ENNReal) oracleRoles (columnPointProtocolSpec levels)
    (fun _ => FreeM.append (assertedRootsProtocolSpec levels) fun _ =>
      FreeM.append (slotPointProtocolSpec levels) fun _ =>
        Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
          (logicalLeafProtocolSpec levels sources))
    (fun _ => (levels.maxColumnLog : ENNReal) * fieldAtom) fun _ =>
  combineDraw (m := fun _ => ENNReal) oracleRoles (assertedRootsProtocolSpec levels)
    (fun _ => FreeM.append (slotPointProtocolSpec levels) fun _ =>
      Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
        (logicalLeafProtocolSpec levels sources))
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ENNReal) oracleRoles (slotPointProtocolSpec levels)
    (fun _ => Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
      (logicalLeafProtocolSpec levels sources))
    (fun _ => (levels.slotLog : ENNReal) * fieldAtom) fun _ =>
  Choreo.repeatNodes (M := fun _ => ENNReal) (roles := oracleRoles)
    (p := layerProtocolSpec levels) levels.layerCount (logicalLeafProtocolSpec levels sources)
    (fun layer => layerRoundError levels layer) (logicalLeafError levels sources)

/-- Charge the prime-field prefix and the exponent draws in order. -/
noncomputable def configuredError (start : OracleProtocolSpec)
    (initialError : ChallengeNode oracleRoles start → ENNReal) :
    ChallengeNode oracleRoles (configuredProtocolSpec levels sources start) → ENNReal :=
  combineDraw (m := fun _ => ENNReal) oracleRoles start
    (fun _ => configuredPayloadProtocolSpec levels sources) initialError fun _ =>
      combineDraw (m := fun _ => ENNReal) oracleRoles
        (auxiliaryProtocolSpec levels.Payload levels.payloadInterface)
        (fun _ => logicalArgumentProtocolSpec levels sources)
        (fun _ => 0) fun _ => checksError levels sources

end BinaryJoltQed.Piop.Integer
