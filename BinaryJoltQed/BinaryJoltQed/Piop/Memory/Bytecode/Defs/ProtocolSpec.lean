import ArkLib.ProofSystem.Sumcheck.CodecLoop
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.ScaleClaim
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# Message and challenge types and soundness error of the bytecode read-address batch

`bytecodeProtocolSpec` specifies the types and order of the messages and challenges of batch
`memory.bytecode`, the bytecode lookup over the $b$ bytecode address variables. The verifier
draws the 17 bytecode coefficients (16 coefficients $\gamma$, then $\kappa$) as one challenge and
the batching coefficient $\beta$, then runs $b$ rounds of Sum-check with quadratic round
polynomials. Last, the prover sends the address claim $z_{\mathrm{bc}}$.

The halt check at the final PC comes before every draw. It is a check on public data, with no
message and no challenge, so it adds nothing to the specification and its error is 0.

## Main definitions

* `quadraticCodec`: the coefficients of each quadratic round polynomial that the prover sends.
* `configuredCoefficientProtocolSpec`: the draw of the 17 bytecode coefficients and `extra`
  more (the `Advice` consumer and straddle coefficients of mask 3).
* `addressClaimProtocolSpec`: the prover's address claim.
* `configuredProtocolSpec`: the types and order of the messages and challenges.
* `configuredRoundError`: the soundness error charged to each verifier challenge.
* `coefficientProtocolSpec`, `bytecodeProtocolSpec`, `bytecodeRoundError`: the same for RV64I,
  the specializations at `extra = 0`.

## Main statements

* `BytecodePathErrorLe` (in `Statements.lean`): the errors along any execution sum to at most
  $(2 + 2b)/2^{128}$.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript

/-- The message format of a quadratic Sum-check round: the prover sends the coefficients
$p_0, p_2$ of the round polynomial $p(X) = p_0 + p_1 X + p_2 X^2$ and omits $p_1$. The verifier
recovers $p_1$ from the current claimed sum $c$: the round check
$c = p(0) + p(1) = 2 p_0 + p_1 + p_2$ has coefficient one on $p_1$, so over
$\mathbb{F}_{2^{128}}$ it gives $p_1 = c + p_2$.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
abbrev quadraticCodec : Codec F128 2 := Codec.omitCoeff 1

/-- The draw of the 17 bytecode coefficients and `extra` more as one challenge: the 14 claim
coefficients, the entry and next coefficients and $\kappa$ (`BytecodeChallenge` order), then the
consumer coefficients in tag order, then the straddle coefficient. Rust draws them one at a time
with no message in between, which is one uniform draw from $\mathbb{F}_{2^{128}}^{17+e}$.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::draw_challenges` -/
abbrev configuredCoefficientProtocolSpec (extra : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin (17 + extra) → F128) OracleProtocolSpec.done

/-- The draw of the 17 bytecode coefficients of RV64I, `configuredCoefficientProtocolSpec 0`. -/
abbrev coefficientProtocolSpec : OracleProtocolSpec :=
  configuredCoefficientProtocolSpec 0

/-- The prover's last message: the address claim $z_{\mathrm{bc}}$, one field element.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::wire_output_openings` -/
abbrev addressClaimProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done

/-- The messages and challenges of batch `memory.bytecode` for a native configuration that draws
`extra` coefficients after the 17 native ones, and $b$ = `logKBytecode` bytecode address
variables, in order:
1. the verifier draws the coefficients (`configuredCoefficientProtocolSpec`);
2. the verifier draws the batching coefficient $\beta$. The native member is the only member
   here, so there is one coefficient;
3. $b$ Sum-check rounds, each a compressed quadratic round polynomial (`quadraticCodec`)
   followed by a verifier challenge;
4. the prover sends the address claim (`addressClaimProtocolSpec`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream` -/
abbrev configuredProtocolSpec (extra logKBytecode : ℕ) : OracleProtocolSpec :=
  FreeM.append (configuredCoefficientProtocolSpec extra) fun _ =>
    OracleProtocolSpec.challenge F128 <|
      FreeM.append (quadraticCodec.sumcheckProtocolSpec logKBytecode) fun _ =>
        addressClaimProtocolSpec

/-- The messages and challenges of the RV64I batch, `configuredProtocolSpec 0`. -/
abbrev bytecodeProtocolSpec (logKBytecode : ℕ) : OracleProtocolSpec :=
  configuredProtocolSpec 0 logKBytecode

/-- `configuredProtocolSpec` with the draw of $\beta$ written as `scaleProtocolSpec`, the form
that `combineDraw` splits. It equals `configuredProtocolSpec` by definition. -/
abbrev configuredProtocolSpecParts (extra logKBytecode : ℕ) : OracleProtocolSpec :=
  FreeM.append (configuredCoefficientProtocolSpec extra) fun _ =>
    FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (quadraticCodec.sumcheckProtocolSpec logKBytecode) fun _ =>
        addressClaimProtocolSpec

/-- `configuredProtocolSpecParts 0`, the split form of `bytecodeProtocolSpec`. -/
abbrev bytecodeProtocolSpecParts (logKBytecode : ℕ) : OracleProtocolSpec :=
  configuredProtocolSpecParts 0 logKBytecode

/-- The two forms of the specification give the same message and challenge sequence. -/
theorem bytecodeProtocolSpec_eq_parts (logKBytecode : ℕ) :
    bytecodeProtocolSpec logKBytecode = bytecodeProtocolSpecParts logKBytecode :=
  rfl

/-- With no extra coefficient, the configured specification is `bytecodeProtocolSpec`. -/
theorem configuredProtocolSpec_zero (logKBytecode : ℕ) :
    configuredProtocolSpec 0 logKBytecode = bytecodeProtocolSpec logKBytecode :=
  rfl

/-- The round-by-round soundness error of each verifier challenge of batch `memory.bytecode`, for
`extra` added coefficients, $b$ = `logKBytecode` and $q = |\mathbb{F}_{2^{128}}|$
(`docs/arklib-model/ledger.md`, row `memory.bytecode`):
* $1/q$ for the coefficients: a false input claim makes the difference between the claimed and
  the true combined sum a nonzero affine function of the coefficients, which vanishes with
  probability $1/q$. The added coefficients enter affinely as the native ones do;
* $1/q$ for the batching coefficient, which loses a false claim only when it is zero;
* $2/q$ for the challenge of each Sum-check round, since the round polynomial has degree at most
  two.

The halt check comes before every draw and the address claim after the last one, so neither
adds error. -/
noncomputable def configuredRoundError (extra logKBytecode : ℕ) :
    ChallengeNode oracleRoles (configuredProtocolSpec extra logKBytecode) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (configuredCoefficientProtocolSpec extra)
    (fun _ => FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (quadraticCodec.sumcheckProtocolSpec logKBytecode) fun _ =>
        addressClaimProtocolSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scaleProtocolSpec F128)
    (fun _ => FreeM.append (quadraticCodec.sumcheckProtocolSpec logKBytecode) fun _ =>
      addressClaimProtocolSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (quadraticCodec.sumcheckProtocolSpec logKBytecode) (fun _ => addressClaimProtocolSpec)
    (quadraticCodec.sumcheckRbrError logKBytecode) fun _ _ => 0

/-- The round-by-round soundness error of the RV64I batch, `configuredRoundError 0`: $1/q$ for
the 17 coefficients, $1/q$ for $\beta$ and $2/q$ for each round. -/
noncomputable def bytecodeRoundError (logKBytecode : ℕ) :
    ChallengeNode oracleRoles (bytecodeProtocolSpec logKBytecode) → ℝ≥0∞ :=
  configuredRoundError 0 logKBytecode

/-- With no extra coefficient, the configured error is `bytecodeRoundError`. -/
theorem configuredRoundError_zero (logKBytecode : ℕ) :
    configuredRoundError 0 logKBytecode = bytecodeRoundError logKBytecode :=
  rfl

end BinaryJoltQed.Piop.Memory.Bytecode
