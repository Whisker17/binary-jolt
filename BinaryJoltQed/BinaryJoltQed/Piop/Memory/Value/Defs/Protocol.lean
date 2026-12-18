import ArkLib.Interactive.Choreo.Lift
import BinaryJoltQed.Piop.Memory.Value.Defs.Summand

/-!
# The value evaluation as a protocol

`Value.protocol` is the protocol of the value evaluation, the batch `memory.value`.
It has ArkLib's type `Choreo.OracleScript` and uses the message and challenge types in
`valueEvaluationProtocolSpec`. It reduces the three value claims of `memory.read` at the cycle
point $r_4$ to claims about the write address, store flag, increment and RAM address of each
cycle, and about each port write table, at a fresh cycle point $r_5$, on the same oracle data.

The batch binds only the fresh cycle coordinates $r_5$. It binds no coordinate of a deferred
residual (the chunk mirror, the entry and output conditions, and the protected-write residual),
so those residuals pass through unchanged. `Value.recordProtocol` runs the protocol on a whole
interface record and returns that record with the batch's claims appended.

## Main definitions

* `Value.protocol`: the protocol, one line per move.
* `Value.recordLift`, `Value.recordProtocol`: the protocol on any preceding interface record, by
  ArkLib's `Choreo.liftContext`.

## Main statements

The statements about `Value.protocol` and `Value.recordProtocol` are in `Statements.lean`.

## References

* `sections/04_piop.tex`, "value evaluation" (`figures/piop_stages`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck CoreDefinitions
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- **The value evaluation** for the configuration `config`, with $t$ = `config.logT` cycle
variables. The input is the record of the three value claims with the points $a_{\rm ram}$, $p$,
$r_4$ and the draw $\gamma_p$, and the configured oracle data is attached.

1. `Batching.combineClaims` with independent weights draws $(\gamma_v, \gamma_f)$ and combines the
   two RAM claims (`ramClaims`) into the RAM member's claim.
2. `Batching.combineClaims` with independent weights draws $(\beta_R, \beta_M)$ and combines the
   register claim and the RAM member's claim (`memberClaims`) into a claim about `valueSummand`.
3. Sum-check runs for $t$ rounds over `valueSummand`. Each round polynomial has degree at most
   four, and the prover sends its coefficients $p_0, p_2, p_3, p_4$ and omits $p_1$
   (`quarticCodec`). The rounds end at the cycle point $r_5$ with claimed sum $e$.
4. The prover sends the four native values `RdWa`, `Store`, `Inc`, `RamRa` at $r_5$
   (`nativeValuesAt`) and then the port write values (`portValuesAt`).
5. The verifier checks $e$ = `terminalValue` of the values.

The output claims are that the values are the true openings at $(a_{\rm ram}, p, r_5)$, with the
oracle data still attached. The RV64I value evaluation is `Value.protocol (ValueConfig.native
admitted)`, where the port write message is the empty vector.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_with_advice` -/
def «protocol» (config : ValueConfig) :
    Choreo.OracleScript (ValueInput config) config.Oracle (ValueOutput config) config.Oracle
      (valueEvaluationProtocolSpec config.logT config.portCount) Unit Unit :=
  protocol
    input claims
    run (ramTarget, γ, _) ← fun _ =>
      Batching.combineClaims (B := config.Oracle) (independentGenerator (Fin 2) F128) Unit
        (ramClaims config claims)
    run (target, β, statements) ← fun _ =>
      Batching.combineClaims (B := config.Oracle) (independentGenerator (Fin 2) F128) Unit
        (memberClaims config claims γ ramTarget)
    -- t rounds of degree 4, ending at r₅ with claimed sum e
    run (e, (_, final)), oracles witness ← fun _ =>
      (valueSummand config).sumcheckWith ![0, 1] quarticCodec config.logT Unit
        (target, (β, statements))
    prover sends rdWa : F128 :=
      (nativeValuesAt config claims.aRam claims.p (final 0).2.point witness).rdWa
    prover sends store : F128 :=
      (nativeValuesAt config claims.aRam claims.p (final 0).2.point witness).store
    prover sends inc : F128 :=
      (nativeValuesAt config claims.aRam claims.p (final 0).2.point witness).inc
    prover sends ramRa : F128 :=
      (nativeValuesAt config claims.aRam claims.p (final 0).2.point witness).ramRa
    prover sends wa : Fin config.portCount → F128 :=
      portValuesAt config claims.aRam claims.p (final 0).2.point witness
    verifier checks "memory value" :
      e = terminalValue config claims γ β (final 0).2.point ⟨rdWa, store, inc, ramRa⟩ wa
    output ⟨claims.aRam, claims.p, (final 0).2.point, ⟨rdWa, store, inc, ramRa⟩, wa⟩,
      oracles witness

/-- The lift of the value evaluation to an interface record of type `R`: it projects the record
to the input (`projectInput`), answers the oracles with the same data, and appends the output's
claims to the whole record (`updateOutput`). The prover state is trivial. -/
def recordLift (config : ValueConfig) {R : Type} (view : UpstreamView config R) :
    Choreo.ContextLift R (ValueInput config) (R × ValueClaims config) (ValueOutput config)
      config.Oracle config.Oracle Unit Unit Unit Unit where
  proj := projectInput view
  lift := updateOutput
  get _ _ := ()
  put _ _ _ := ()

/-- **The value evaluation on an interface record**: `Value.protocol` lifted by ArkLib's
`Choreo.liftContext` along `recordLift`. It has the same messages, challenges and checks, reads
its input from the record through `view`, and returns the record with the batch's claims appended.
The composer binds it after the preceding batch. -/
def recordProtocol (config : ValueConfig) {R : Type} (view : UpstreamView config R) :
    Choreo.OracleScript R config.Oracle (R × ValueClaims config) config.Oracle
      (valueEvaluationProtocolSpec config.logT config.portCount) Unit Unit :=
  Choreo.OracleScript.liftContext (Value.protocol config) (recordLift config view)

end BinaryJoltQed.Piop.Memory.Value
