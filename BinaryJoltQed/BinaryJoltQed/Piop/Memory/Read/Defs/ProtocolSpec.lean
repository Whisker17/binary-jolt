import BinaryJoltQed.Piop.CubicCodec
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Memory.Read.Defs.Ports
import BinaryJoltQed.Piop.ScaleClaim

/-!
# Message and challenge types and soundness error of the memory read batch

`memoryReadProtocolSpec` specifies the types and order of the messages and challenges of the
memory read batch (paper batch 3: register and RAM reads plus the output check). With
$a = \log K_{\rm ram}$ address variables and $t = \log T$ cycle variables, the verifier draws the
output-check point $\tau$ with the three register coefficients $\gamma$, the protection
coefficient $\gamma_p$ and the three batching coefficients $\beta$. Then $a + t$ Sum-check rounds
with cubic round polynomials follow, and last the prover sends the seven opening values.

`configuredProtocolSpec` is the same batch for a port plan (`Defs/Ports.lean`). It adds the comparison
phases between $\tau$ and $\gamma$, the writer address and the folds to the protection draw, and
the port endpoint values after the seven values. At the empty plan it is `memoryReadProtocolSpec`
(`configuredProtocolSpec_nil`), and `configuredRoundError` is `memoryReadRoundError`.

## Main definitions

* `valuesProtocolSpec`: the seven value messages.
* `memoryReadProtocolSpec`: the types and order of the messages and challenges.
* `memoryReadRoundError`: the soundness error charged to each verifier challenge.
* `valuesUniformChallenges`, `memoryReadUniformChallenges`: every challenge is drawn uniformly.
* `comparisonPhasesProtocolSpec`, `comparisonsProtocolSpec`, `messagesProtocolSpec`,
  `readValuesProtocolSpec`, `configuredProtocolSpec`: the messages and challenges for a port plan.
* `configuredRoundError`, `configuredUniformChallenges`: the error of each challenge and the
  uniform draws for a port plan.

## Main results

* `configuredProtocolSpec_nil`, `configuredRoundError_nil`: the empty plan gives
  `memoryReadProtocolSpec` and `memoryReadRoundError`.

## References

* `docs/arklib-model/ledger.md`, the `memory.read` row: the nodes
  $(\tau_{\rm out}, \gamma)$ with error $a/|F|$, $\gamma_p$ with $1/|F|$, $\beta$ with $1/|F|$,
  and $a + t$ rounds of degree 3.
* `docs/book/src/07-soundness.md`, the grinding losses of the `Comparison`, `RegisterRead` and
  `RamProtect` phases.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript

/-- The seven opening values that the prover sends after the last round, in wire order:
`rs1Ra`, `rs2Ra`, `rdWa`, `registersVal`, `ramRa`, `ramVal`, `ramFinal`
(`crates/binary-jolt-verifier/src/proof/values.rs::ReadCheckingValues`). The verifier draws no
challenge among them. -/
abbrev valuesProtocolSpec : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
      OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
        OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done

/-- The messages and challenges after the draw of $\tau$ and $\gamma$: the protection
coefficient, the batching coefficients, the rounds and the values. -/
abbrev afterRegisterProtocolSpec (variableCount : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge F128 <|
    OracleProtocolSpec.challenge (Fin 3 → F128) <|
      FreeM.append (cubicCodec.sumcheckProtocolSpec variableCount) fun _ => valuesProtocolSpec

-- NOTE: the note says $(\tau_{\rm out}, \gamma)$ is one challenge node and $\beta$ another
-- (`docs/arklib-model/ledger.md`); Rust draws $\tau$ at the `Output` site of the vector schedule,
-- $\gamma$ in the `RegisterRead` phase and $\beta$ as three scalar challenges.
/-- The messages and challenges of the memory read batch for $a$ = `addressBits` address
variables and $t$ = `cycleBits` cycle variables, in order:
1. the verifier draws the output-check point $\tau \in \mathbb{F}_{2^{128}}^a$ and the register
   coefficients $\gamma \in \mathbb{F}_{2^{128}}^3$ as one challenge;
2. the verifier draws the protection coefficient $\gamma_p$;
3. the verifier draws the batching coefficients $\beta \in \mathbb{F}_{2^{128}}^3$ as one
   challenge;
4. $a + t$ Sum-check rounds, each a compressed cubic round polynomial (`cubicCodec`) followed by
   a verifier challenge;
5. the prover sends the seven values (`valuesProtocolSpec`).

The executable verifier draws $\tau$ through the vector schedule and $\gamma$ in the
`RegisterRead` phase, and $\beta$ as three scalar draws; the ledger merges each group into one
node.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
abbrev memoryReadProtocolSpec (addressBits cycleBits : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge ((Fin addressBits → F128) × (Fin 3 → F128)) <|
    afterRegisterProtocolSpec (addressBits + cycleBits)

/-- The round-by-round soundness error of each verifier challenge of the memory read batch, for
$q = |\mathbb{F}_{2^{128}}|$:
* $a/q$ for $(\tau, \gamma)$: the output-check residual is a nonzero multilinear polynomial in
  $\tau$ of $a$ variables when some masked word disagrees, and a false register claim leaves a
  nonzero linear form in $\gamma$. One node that serves separate claims costs the larger bound,
  and $a \ge 5$;
* $1/q$ for $\gamma_p$, which hides a nonzero protected-write residual only at one value;
* $1/q$ for $\beta$, a nonzero linear form in the batching coefficients;
* $3/q$ for the challenge of each Sum-check round, since the round polynomial has degree at most
  three.

The prover sends the seven values after the last round challenge, which adds no error. -/
def memoryReadRoundError (addressBits cycleBits : ℕ) :
    ChallengeNode oracleRoles (memoryReadProtocolSpec addressBits cycleBits) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.challenge ((Fin addressBits → F128) × (Fin 3 → F128))
      OracleProtocolSpec.done)
    (fun _ => afterRegisterProtocolSpec (addressBits + cycleBits))
    (fun _ => (addressBits : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scaleProtocolSpec F128)
    (fun _ => OracleProtocolSpec.challenge (Fin 3 → F128) <|
      FreeM.append (cubicCodec.sumcheckProtocolSpec (addressBits + cycleBits)) fun _ =>
        valuesProtocolSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.challenge (Fin 3 → F128) OracleProtocolSpec.done)
    (fun _ => FreeM.append (cubicCodec.sumcheckProtocolSpec (addressBits + cycleBits)) fun _ =>
      valuesProtocolSpec)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (cubicCodec.sumcheckProtocolSpec (addressBits + cycleBits)) (fun _ => valuesProtocolSpec)
    (cubicCodec.sumcheckRbrError (addressBits + cycleBits)) fun _ _ => 0

/-- The seven value messages contain no challenge. -/
@[reducible] instance valuesUniformChallenges : Choreo.HasUniformChallenges valuesProtocolSpec :=
  @Choreo.HasUniformChallenges.message F128 _ fun _ =>
    @Choreo.HasUniformChallenges.message F128 _ fun _ =>
      @Choreo.HasUniformChallenges.message F128 _ fun _ =>
        @Choreo.HasUniformChallenges.message F128 _ fun _ =>
          @Choreo.HasUniformChallenges.message F128 _ fun _ =>
            @Choreo.HasUniformChallenges.message F128 _ fun _ =>
              @Choreo.HasUniformChallenges.message F128 _ fun _ => Choreo.HasUniformChallenges.done

/-- Uniform sampling of every verifier challenge of the memory read batch: $(\tau, \gamma)$
uniformly from $\mathbb{F}_{2^{128}}^a \times \mathbb{F}_{2^{128}}^3$ as one draw, $\gamma_p$,
$\beta$ uniformly from $\mathbb{F}_{2^{128}}^3$ as one draw, and each round challenge
independently and uniformly. -/
@[reducible] instance memoryReadUniformChallenges (addressBits cycleBits : ℕ) :
    Choreo.HasUniformChallenges (memoryReadProtocolSpec addressBits cycleBits) :=
  @Choreo.HasUniformChallenges.challenge _ inferInstance _ <|
    @Choreo.HasUniformChallenges.challenge _ inferInstance _ <|
      @Choreo.HasUniformChallenges.challenge _ inferInstance _ <|
        @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => valuesUniformChallenges

/-! ## The batch for a port plan -/

/-- The comparison phases of the families `shapes`, then the `RegisterRead` phase. In each
comparison phase the verifier draws $\rho_{0,P}$ and the $\beta_\pi$ as one challenge and the
prover answers with the target $z_{0,P}$, which the transcript absorbs before the next draw. The
`RegisterRead` phase draws $\gamma$.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
def comparisonPhasesProtocolSpec : List ComparisonShape → OracleProtocolSpec
  | [] => OracleProtocolSpec.challenge (Fin 3 → F128) OracleProtocolSpec.done
  | shape :: rest => OracleProtocolSpec.challenge (ComparisonDraw shape) <|
    OracleProtocolSpec.message F128 fun _ =>
      FreeM.append (comparisonPhasesProtocolSpec rest) fun _ => OracleProtocolSpec.done

/-- The moves between the draw of $\tau$ and the protection draw: none without a comparison,
since $\gamma$ is then drawn with $\tau$, and `comparisonPhasesProtocolSpec` otherwise. -/
def comparisonsProtocolSpec : List ComparisonShape → OracleProtocolSpec
  | [] => OracleProtocolSpec.done
  | shape :: rest => comparisonPhasesProtocolSpec (shape :: rest)

/-- `count` prover messages in $\mathbb{F}_{2^{128}}$ with no challenge among them. -/
def messagesProtocolSpec : ℕ → OracleProtocolSpec
  | 0 => OracleProtocolSpec.done
  | count + 1 => OracleProtocolSpec.message F128 fun _ =>
    FreeM.append (messagesProtocolSpec count) fun _ => OracleProtocolSpec.done

/-- The seven values in wire order, then the port endpoint values: one read-address opening per
accessor family and one write-address opening per writing family (`endpointCount`). -/
abbrev readValuesProtocolSpec (plan : PortPlan) : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
      OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.message F128 fun _ =>
        OracleProtocolSpec.message F128 fun _ =>
          FreeM.append (messagesProtocolSpec (endpointCount plan)) fun _ => OracleProtocolSpec.done

/-- The moves after the protection draw for a port plan: $\beta$, the rounds and the values. -/
abbrev afterProtectionProtocolSpec (plan : PortPlan) (variableCount : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin 3 → F128) <|
    FreeM.append (cubicCodec.sumcheckProtocolSpec variableCount) fun _ => readValuesProtocolSpec plan

/-- The moves after the comparison phases for a port plan: the protection draw, then
`afterProtectionProtocolSpec`. -/
abbrev afterComparisonsProtocolSpec (plan : PortPlan) (addressBits cycleBits : ℕ) :
    OracleProtocolSpec :=
  OracleProtocolSpec.challenge (ProtectionDraw addressBits plan) <|
    afterProtectionProtocolSpec plan (addressBits + cycleBits)

-- CHECK: two native variations are not parameters yet: the pair register reads of the
-- `Xgf128` link (six register coefficients and a reflected member), and a continuation chunk
-- with an output snapshot, which draws no $\tau$
-- (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::finish_read`).
/-- The messages and challenges of the memory read batch for the port plan `plan`, in order:
1. the verifier draws $\tau$, with $\gamma$ when no family compares (`OutputDraw`);
2. the comparison phases and the `RegisterRead` phase, when some family compares
   (`comparisonsProtocolSpec`);
3. the verifier draws the address $q$ if any family writes, then $\gamma_p$ and one fold
   per read target (`ProtectionDraw`);
4. the verifier draws $\beta$;
5. $a + t$ Sum-check rounds of degree 3;
6. the prover sends the seven values and the port endpoint values (`readValuesProtocolSpec`).
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
abbrev configuredProtocolSpec (plan : PortPlan) (addressBits cycleBits : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (OutputDraw addressBits (portComparisons plan)) <|
    FreeM.append (comparisonsProtocolSpec (portComparisons plan)) fun _ =>
      afterComparisonsProtocolSpec plan addressBits cycleBits

/-- The empty plan gives the RV64I batch. -/
theorem configuredProtocolSpec_nil (addressBits cycleBits : ℕ) :
    configuredProtocolSpec [] addressBits cycleBits = memoryReadProtocolSpec addressBits cycleBits :=
  rfl

/-- The error of each comparison challenge, for $q = |\mathbb{F}_{2^{128}}|$:
$(\nu_P + n_P + 1)/q$ for the comparison draw of a family, the grinding loss of its
`Comparison` phase, and $1/q$ for $\gamma$, the loss of the `RegisterRead` phase after the
comparisons. -/
def phasesError : (shapes : List ComparisonShape) →
    ChallengeNode oracleRoles (comparisonPhasesProtocolSpec shapes) → ℝ≥0∞
  | [] => fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹
  | shape :: rest =>
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
      (OracleProtocolSpec.challenge (ComparisonDraw shape) OracleProtocolSpec.done)
      (fun _ => OracleProtocolSpec.message F128 fun _ =>
        FreeM.append (comparisonPhasesProtocolSpec rest) fun _ => OracleProtocolSpec.done)
      (fun _ => ((shape.pointBits + 1 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)) fun _ =>
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
      (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done)
      (fun _ => FreeM.append (comparisonPhasesProtocolSpec rest) fun _ => OracleProtocolSpec.done)
      (fun _ => 0) fun _ =>
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (comparisonPhasesProtocolSpec rest)
      (fun _ => OracleProtocolSpec.done) (phasesError rest) fun _ _ => 0

/-- The error of each challenge of `comparisonsProtocolSpec shapes`: none without a comparison, and
`phasesError` otherwise. -/
def comparisonsError : (shapes : List ComparisonShape) →
    ChallengeNode oracleRoles (comparisonsProtocolSpec shapes) → ℝ≥0∞
  | [] => fun _ => 0
  | shape :: rest => phasesError (shape :: rest)

/-- **The extra loss of the protection draw beyond the native coefficient.** With a
writer, the address costs $a$ and the read folds cost one if present. Without a writer
the read folds test a separate relation and share the native coefficient's bound.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups`,
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::push` -/
def extraProtectionLoss (plan : PortPlan) (addressBits : ℕ) : ℕ :=
  if plan.any PortFamily.writes then addressBits + (if foldCount plan = 0 then 0 else 1)
  else 0

/-- The protection draw costs $1/q$ without a writer. With a writer it costs $(a+1)/q$
without read folds and $(a+2)/q$ with them, for $q$ the field size. -/
def protectionError (addressBits : ℕ) : PortPlan → ℝ≥0∞
  | [] => (Fintype.card F128 : ℝ≥0∞)⁻¹
  | family :: families =>
    ((extraProtectionLoss (family :: families) addressBits + 1 : ℕ) : ℝ≥0∞) /
      (Fintype.card F128 : ℝ≥0∞)

/-- The round-by-round soundness error of each verifier challenge of the memory read batch for
the port plan `plan`: $a/q$ for the first draw, `comparisonsError` for the comparison phases,
`protectionError` for the protection draw, $1/q$ for $\beta$, $3/q$ for each Sum-check challenge,
and nothing for the values. At the empty plan it is `memoryReadRoundError`. -/
def configuredRoundError (plan : PortPlan) (addressBits cycleBits : ℕ) :
    ChallengeNode oracleRoles (configuredProtocolSpec plan addressBits cycleBits) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.challenge (OutputDraw addressBits (portComparisons plan))
      OracleProtocolSpec.done)
    (fun _ => FreeM.append (comparisonsProtocolSpec (portComparisons plan)) fun _ =>
      afterComparisonsProtocolSpec plan addressBits cycleBits)
    (fun _ => (addressBits : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (comparisonsProtocolSpec (portComparisons plan))
    (fun _ => afterComparisonsProtocolSpec plan addressBits cycleBits)
    (comparisonsError (portComparisons plan)) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.challenge (ProtectionDraw addressBits plan) OracleProtocolSpec.done)
    (fun _ => afterProtectionProtocolSpec plan (addressBits + cycleBits))
    (fun _ => protectionError addressBits plan) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.challenge (Fin 3 → F128) OracleProtocolSpec.done)
    (fun _ => FreeM.append (cubicCodec.sumcheckProtocolSpec (addressBits + cycleBits)) fun _ =>
      readValuesProtocolSpec plan)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (cubicCodec.sumcheckProtocolSpec (addressBits + cycleBits)) (fun _ => readValuesProtocolSpec plan)
    (cubicCodec.sumcheckRbrError (addressBits + cycleBits)) fun _ _ => 0

/-- The empty plan charges the errors of the RV64I batch. -/
theorem configuredRoundError_nil (addressBits cycleBits : ℕ) :
    configuredRoundError [] addressBits cycleBits = memoryReadRoundError addressBits cycleBits :=
  rfl

/-- The port endpoint messages contain no challenge. -/
@[reducible] def messagesUniformChallenges :
    (count : ℕ) → Choreo.HasUniformChallenges (messagesProtocolSpec count)
  | 0 => Choreo.HasUniformChallenges.done
  | count + 1 => @Choreo.HasUniformChallenges.message F128 _ fun _ =>
    @Choreo.HasUniformChallenges.append _ _ (messagesUniformChallenges count) fun _ =>
      Choreo.HasUniformChallenges.done

/-- Uniform sampling of the comparison draws and of $\gamma$. -/
@[reducible] def phasesUniformChallenges :
    (shapes : List ComparisonShape) → Choreo.HasUniformChallenges (comparisonPhasesProtocolSpec shapes)
  | [] => @Choreo.HasUniformChallenges.challenge (Fin 3 → F128) inferInstance _
    Choreo.HasUniformChallenges.done
  | shape :: rest => @Choreo.HasUniformChallenges.challenge (ComparisonDraw shape) inferInstance _ <|
    @Choreo.HasUniformChallenges.message F128 _ fun _ =>
      @Choreo.HasUniformChallenges.append _ _ (phasesUniformChallenges rest) fun _ =>
        Choreo.HasUniformChallenges.done

/-- Uniform sampling of the challenges of the comparison phases. -/
@[reducible] def comparisonsUniformChallenges :
    (shapes : List ComparisonShape) → Choreo.HasUniformChallenges (comparisonsProtocolSpec shapes)
  | [] => Choreo.HasUniformChallenges.done
  | shape :: rest => phasesUniformChallenges (shape :: rest)

/-- Uniform sampling of the first draw. -/
@[reducible] def outputDrawSampleable (addressBits : ℕ) :
    (shapes : List ComparisonShape) → SampleableType (OutputDraw addressBits shapes)
  | [] => (inferInstance : SampleableType ((Fin addressBits → F128) × (Fin 3 → F128)))
  | _ :: _ => (inferInstance : SampleableType (Fin addressBits → F128))

/-- Uniform sampling of the protection draw. -/
@[reducible] def protectionDrawSampleable (addressBits : ℕ) :
    (plan : PortPlan) → SampleableType (ProtectionDraw addressBits plan)
  | [] => (inferInstance : SampleableType F128)
  | family :: families => (inferInstance : SampleableType
      ((Fin (writerBits (family :: families) addressBits) → F128) × F128 ×
        (Fin (foldCount (family :: families)) → F128)))

/-- Uniform sampling of every verifier challenge of the memory read batch for a port plan. -/
@[reducible] instance configuredUniformChallenges (plan : PortPlan) (addressBits cycleBits : ℕ) :
    Choreo.HasUniformChallenges (configuredProtocolSpec plan addressBits cycleBits) :=
  @Choreo.HasUniformChallenges.challenge _
    (outputDrawSampleable addressBits (portComparisons plan)) _ <|
    @Choreo.HasUniformChallenges.append _ _ (comparisonsUniformChallenges (portComparisons plan))
      fun _ => @Choreo.HasUniformChallenges.challenge _ (protectionDrawSampleable addressBits plan)
        _ <| @Choreo.HasUniformChallenges.challenge _ inferInstance _ <|
          @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
            @Choreo.HasUniformChallenges.message F128 _ fun _ =>
              @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                  @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                    @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                      @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                        @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                          @Choreo.HasUniformChallenges.append _ _
                            (messagesUniformChallenges (endpointCount plan)) fun _ =>
                              Choreo.HasUniformChallenges.done

end BinaryJoltQed.Piop.Memory.Read
