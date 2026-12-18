import BinaryJoltQed.Piop.Integer.Defs.Stage

/-!
# The one-level front without an auxiliary oracle

One level discloses the terminal partials immediately. The exponent argument cannot
query any nonterminal table. Its only input oracle is the original bundle.

## Main definitions

* `singleChecks` runs the exponent argument over the original bundle.
* `singleFront` and `idealSingleFront` omit the oracle move from both protocols.
* `singleTranscript` replays the decoded proof with no commitment or payload.

## Main results

The erasure, security and replay statements are in `SingleStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.IntegerStage

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp Verifier.Transcript PFunctor FreeM

variable (stage : IntegerStage)

/-- With no nonterminal level the only possible queries are queries to the original
bits. The unique empty family here is internal to the exponent computation. -/
def terminalProjection (single : stage.levels.nonterminalCount = 0) :
    OracleMap (integerBitsOracle stage.plan.system) (logicalOracles stage.plan.system stage.levels) where
  f bits := (bits, fun level => Fin.elim0 (Fin.cast single level))
  impl := ⟨fun
    | .inl query => liftM ((integerBitsOracle stage.plan.system).spec.query query)
    | .inr query => Fin.elim0 (Fin.cast single query.1)⟩
  law _ query := match query with
    | .inl _ => rfl
    | .inr request => Fin.elim0 (Fin.cast single request.1)

/-- The same exponent checks, with no oracle send and no change of output bundle.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def singleChecks (single : stage.levels.nonterminalCount = 0) :
    Choreo.OracleScript (stage.Stage × BitQuery stage.plan.system) stage.bundle
      (stage.Stage × stage.Split) stage.bundle
      (logicalArgumentProtocolSpec stage.levels stage.sources) :=
  fun input =>
    let argument := bindRecordLeaves stage.plan.system stage.levels stage.catalogue.binding input.2
    let route := (stage.terminalProjection single).comp stage.projection
    Choreo.check "positive modulus" (decide (0 < input.2.prime)) <|
    keepOracles ((argument.mapBundle (c' := .base stage.bundle) route).mapStmt
      (fun split => (input.1, split))) (OracleMap.id stage.bundle)

/-- The original prefix followed immediately by the terminal partials. -/
abbrev singleProtocolSpec (start : OracleProtocolSpec) :=
  FreeM.append start fun _ => logicalArgumentProtocolSpec stage.levels stage.sources

/-- The omission of an oracle message changes no challenge distribution. -/
instance singleUniform (start : OracleProtocolSpec) [uniform : Choreo.HasUniformChallenges start] :
    Choreo.HasUniformChallenges (stage.singleProtocolSpec start) :=
  @Choreo.HasUniformChallenges.append _ _ uniform fun _ =>
    logicalArgumentUniformChallenges stage.levels stage.sources

/-- The ledger charges the prefix and every exponent draw. -/
def singleError (start : OracleProtocolSpec) (cost : ChallengeNode oracleRoles start → ENNReal) :
    ChallengeNode oracleRoles (stage.singleProtocolSpec start) → ENNReal :=
  combineDraw (m := fun _ => ENNReal) oracleRoles start
    (fun _ => logicalArgumentProtocolSpec stage.levels stage.sources) cost fun _ =>
      stage.openingError

/-- The planned one-level front returns the unchanged data. -/
def singleFront (single : stage.levels.nonterminalCount = 0) (source : PrimeSource) :
    Choreo.OracleScript stage.Stage stage.bundle (stage.Stage × stage.Split) stage.bundle
      (stage.singleProtocolSpec (bitzFrontProtocolSpec source stage.plan.system)) :=
  protocol
    input statement
    run pending ← stage.modularPrefix source
    run stage.singleChecks single

/-- Ideal sampling changes only the prefix. There is still no auxiliary message. -/
def idealSingleFront (single : stage.levels.nonterminalCount = 0) (interval : SamplingInterval) :
    Choreo.OracleScript stage.Stage stage.bundle (stage.Stage × stage.Split) stage.bundle
      (stage.singleProtocolSpec (idealBitzFrontProtocolSpec interval stage.plan.system)) :=
  protocol
    input statement
    run pending ← Choreo.liftContext
      (idealBitzFrontOn stage.plan.system stage.bundle stage.bits interval) stage.prefixLift
    run stage.singleChecks single

/-- The output concerns only the earlier identities and the original bits. -/
def singleLanguage : Set ((stage.Stage × stage.Split) × stage.bundle.Data) :=
  {output | (output.1.1, output.2) ∈ stage.carried ∧
    let claims := stage.claims output.1.2
    (∀ claim ∈ claims.decoder, claim.Holds (stage.bits output.2)) ∧
    (∀ claim ∈ claims.normalized.native, claim.Holds (stage.bits output.2)) ∧
    (∀ claim ∈ claims.normalized.advice, claim.Holds (stage.bits output.2))}

/-- The replay transcript omits the oracle message. It starts the exponent checks
with the terminal partials that follow the modular query.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
def singleTranscript (source : PrimeSource)
    (messages : ArithmeticMessages stage.plan.system stage.levels stage.sources)
    (result : ArithmeticReplay stage.plan.system stage.levels stage.sources) (padding : RawDraws) :
    OracleTranscript (stage.singleProtocolSpec (bitzFrontProtocolSpec source stage.plan.system)) :=
  Generic.Transcript.append (bitzFrontProtocolSpec source stage.plan.system)
    (fun _ => logicalArgumentProtocolSpec stage.levels stage.sources)
    (bitzFrontTranscript stage.plan.system source (padRawDraws result.modular.primeDraws padding)
      messages.modular result.modular.draws)
    (exponentTranscript stage.plan.system stage.levels stage.sources messages
      result.exponent result.splits (fun _ _ => false)).2

end BinaryJoltQed.Piop.Integer.IntegerStage
