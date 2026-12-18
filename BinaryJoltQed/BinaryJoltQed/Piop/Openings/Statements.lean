import BinaryJoltQed.Piop.Openings.Defs

/-!
# Statements about the ideal opening

This file states, without proof, what the ideal opening (`idealOpening`) must satisfy. The
proofs are in `Proofs/`.

The ideal opening draws no challenge. Its security statements are ArkLib's completeness with
error 0 and round-by-round soundness and knowledge soundness with error 0, from the true column
claims (`inputLanguage`) to nothing pending (`Set.univ`). Soundness with output `Set.univ` says
that the verifier rejects every false column claim. It also rejects any unexpected family endpoint.

The configured opening starts from the same output language as the configured final cycle
reduction. Only a deferred family endpoint requires challenges. The configured opening
returns the bundle unchanged. On a multilevel schedule the verifier then checks the pending
auxiliary partials against that bundle.

The compiler that replaces the ideal oracle by the WHIR commitment and its opening proof is
outside this model.

## Main definitions

None.

## Main results

* `IdealOpeningAnswer`: the query for column $y$ at the cycle point $r$ answers
  $\mathrm{Bits}(y, r)$.
* `IdealOpeningComplete`: completeness with error 0.
* `IdealOpeningRoundByRoundSound`, `IdealOpeningKnowledgeSound`: round-by-round soundness and
  knowledge soundness with error 0.
* `ConfiguredOpeningPreservesOracles`: the main opening returns the input oracle data.
* `ConfiguredOpeningComplete`: both openings are complete with error 0.
* `ConfiguredOpeningRoundByRoundSound`, `ConfiguredOpeningKnowledgeSound`: soundness and
  knowledge soundness with the error of `openingRoundError`.
* `OpeningWithAuxiliaryComplete`, `OpeningWithAuxiliaryRoundByRoundSound`,
  `OpeningWithAuxiliaryKnowledgeSound`: the two openings together, with the same errors.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open scoped ENNReal
open Interactive Interaction OracleComp
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Piop.Reduce.Cycles
  (columnValuesAt baseView TableView BatchShape CyclesOutput familyDeferred outputLanguage)

/-- **The query answers the column value.** For every witness table `bits`, column $y$ and cycle
point $r$, the witness oracle queried at the column point of $y$ and the cycle point $r$ answers
the value of column $y$ at $r$,
$\mathrm{Bits}(y, r) = \sum_j \mathrm{eq}(r, j)\, \mathrm{Bits}(y, j)$ (`columnValuesAt`). It
holds because the multilinear extension at a Boolean column point is the extension of that
column alone. -/
def IdealOpeningAnswer : Prop :=
  ∀ (admitted : Admitted) (bits : BitTable admitted) (y : Fin 256)
      (r : Fin admitted.logT → F128),
    (bitsInterface admitted).answer bits (columnPoint y, r) = columnValuesAt (baseView admitted) r bits (baseColumn y)

/-- **Completeness with error 0.** For every admitted configuration and challenge oracle, ArkLib's
oracle reduction of `idealOpening` (the honest prover with the protocol's verifier) is complete
with error 0 from the true column claims (`inputLanguage`) to nothing pending (`Set.univ`). The
witness is empty (`Unit`), since the claims carry the witness table as oracle data. -/
def IdealOpeningComplete : Prop :=
  ∀ (admitted : Admitted)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles OracleProtocolSpec.done)),
    (Choreo.oracleReduction (idealOpening admitted)).completeness oracle
      {claim | claim.1 ∈ inputLanguage admitted} Set.univ 0

/-- **Round-by-round soundness with error 0.** For every admitted configuration, the verifier of
`idealOpening` is round-by-round sound from the true column claims (`inputLanguage`) to nothing
pending (`Set.univ`), with error 0. The protocol has no challenge, so the statement says that the
verifier rejects whenever the family endpoint is present or some column claim differs from
the true value at the final cycle point. -/
def IdealOpeningRoundByRoundSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier (idealOpening admitted)).rbrSoundness
      (inputLanguage admitted) Set.univ
      (fun _ => 0)

/-- **Round-by-round knowledge soundness with error 0**, with the relations of
`IdealOpeningRoundByRoundSound` and an empty auxiliary witness (`Unit`). The witness table is
attached to every claim as oracle data, so nothing is left to extract, and the statement is no
stronger than `IdealOpeningRoundByRoundSound`. -/
def IdealOpeningKnowledgeSound : Prop :=
  ∀ admitted : Admitted,
    (Choreo.oracleVerifier (idealOpening admitted)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ inputLanguage admitted)
      (fun _ _ _ (_ : Unit) => True)
      (fun _ => 0)

/-- **The main opening preserves every oracle.** On every transcript, even one on which a
check fails, the output data equals the input data. In particular, the auxiliary opening
reads the table that the prover sent before the outer Sum-check.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def ConfiguredOpeningPreservesOracles : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (access : ColumnAccess view) (claim : CyclesOutput view shape)
      (data : O.Data) (transcript : OracleTranscript (openingProtocolSpec view
        (familyDeferred view shape))),
    ((configuredOpening view shape access claim).eval data transcript).2.2 = data

/-- **Completeness of the configured opening.** Suppose the oracle answers with the extension
of the committed cells. For every challenge oracle, true trace columns and, when the family
defers, a true weighted residual suffice for the honest prover to finish with error zero. -/
def ConfiguredOpeningComplete : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (access : ColumnAccess view),
    access.Agrees →
    ∀ oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (openingProtocolSpec view (familyDeferred view shape))),
      (Choreo.oracleReduction (configuredOpening view shape access)).completeness oracle
        {claim | claim.1 ∈ outputLanguage view shape} Set.univ 0

/-- **Round-by-round soundness of the configured opening.** When queries read the committed
table, the direct opening rejects every false input. For a deferred endpoint, the verifier
checks the trace columns and the weighted residual together. The error is $1/|F|$ for each
of the two mixing draws and $2/|F|$ for each column or sheet round. -/
def ConfiguredOpeningRoundByRoundSound : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (access : ColumnAccess view),
    access.Agrees →
    (Choreo.oracleVerifier (configuredOpening view shape access)).rbrSoundness
      (outputLanguage view shape) Set.univ
      (openingRoundError view (familyDeferred view shape))

/-- **Round-by-round knowledge soundness of the configured opening.** The oracle must read
the same committed cells as the final cycle reduction. They remain attached to the input,
so the auxiliary witness is empty. The errors are those of `ConfiguredOpeningRoundByRoundSound`. -/
def ConfiguredOpeningKnowledgeSound : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
      (shape : BatchShape admitted) (access : ColumnAccess view),
    access.Agrees →
    (Choreo.oracleVerifier (configuredOpening view shape access)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ outputLanguage view shape)
      (fun _ _ _ (_ : Unit) => True)
      (openingRoundError view (familyDeferred view shape))

/-- **Completeness of both openings.** When the main queries read the committed cells and
all claims hold, including the partials from the earlier record, the honest prover finishes
with error zero for every challenge oracle. The auxiliary oracle map selects the payload
against which those partials are claimed. -/
def OpeningWithAuxiliaryComplete : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} {Record : Type} {highBits : ℕ}
      (view : TableView admitted O) (shape : BatchShape admitted) (access : ColumnAccess view)
      (pending : Record → AuxiliaryClaim highBits)
      (auxiliary : OracleMap O (auxiliarySlot highBits).bundle),
    access.Agrees →
    ∀ oracle : StatefulOracle unifSpec
        (challengeSpec oracleRoles (withAuxiliaryProtocolSpec view (familyDeferred view shape))),
      (Choreo.oracleReduction (openingWithAuxiliary view shape access pending auxiliary)).completeness
        oracle {claim | claim.1 ∈ withAuxiliaryLanguage view shape pending auxiliary} Set.univ 0

/-- **Round-by-round soundness of both openings.** The main queries must read the committed
cells. A false auxiliary partial from the earlier record fails the final check against the
selected payload for every transcript, so only the main opening contributes error. -/
def OpeningWithAuxiliaryRoundByRoundSound : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} {Record : Type} {highBits : ℕ}
      (view : TableView admitted O) (shape : BatchShape admitted) (access : ColumnAccess view)
      (pending : Record → AuxiliaryClaim highBits)
      (auxiliary : OracleMap O (auxiliarySlot highBits).bundle),
    access.Agrees →
    (Choreo.oracleVerifier (openingWithAuxiliary view shape access pending auxiliary)).rbrSoundness
      (withAuxiliaryLanguage view shape pending auxiliary) Set.univ
      (withAuxiliaryRoundError view (familyDeferred view shape))

/-- **Round-by-round knowledge soundness of both openings.** The main oracle must agree
with the table view. Both tables are already attached to the input, so the witness is empty
and the errors are the same as in `OpeningWithAuxiliaryRoundByRoundSound`. -/
def OpeningWithAuxiliaryKnowledgeSound : Prop :=
  ∀ {admitted : Admitted} {O : OracleBundle} {Record : Type} {highBits : ℕ}
      (view : TableView admitted O) (shape : BatchShape admitted) (access : ColumnAccess view)
      (pending : Record → AuxiliaryClaim highBits)
      (auxiliary : OracleMap O (auxiliarySlot highBits).bundle),
    access.Agrees →
    (Choreo.oracleVerifier (openingWithAuxiliary view shape access pending auxiliary)
      ).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ withAuxiliaryLanguage view shape pending auxiliary)
      (fun _ _ _ (_ : Unit) => True)
      (withAuxiliaryRoundError view (familyDeferred view shape))

end BinaryJoltQed.Piop.Openings
