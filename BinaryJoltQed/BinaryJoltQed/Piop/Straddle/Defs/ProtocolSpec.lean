import ArkLib.ProofSystem.Sumcheck.ZeroCheck
import BinaryJoltQed.Piop.Memory.Value.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Straddle.Defs.Interface

/-!
# Message and challenge types and soundness errors of the Zicclsm port protocols

Each vector phase has one challenge node. The address draw alone is a lemma for the protection
phase. Only the whole phase contributes to the ledger.

## Main definitions

* `linkDrawProtocolSpec`, `comparisonProtocolSpec`, `protectionPhaseProtocolSpec`: one challenge
  for all links, one per comparison, and one for protection and the read folds.
* `linkLoss`, `protectionLoss`, `fieldShare`: the degrees and their shares of the field size.
* `valueCoefficientRoundError`: the cost of the native RAM coefficient pair.
* `straddleLinkProtocolSpec`, `protectionAddressProtocolSpec`, `portAwareReadProtocolSpec`,
  `portAwareValueProtocolSpec`: the message and challenge sequences.
* `straddleLinkRoundError`, `protectionAddressRoundError`, `portAwareReadRoundError`,
  `portAwareValueRoundError`: the error charged to each challenge.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript

/-- One prover message carrying the openings of type `Openings`, and no challenge. -/
abbrev openingsProtocolSpec (Openings : Type) : OracleProtocolSpec :=
  OracleProtocolSpec.message Openings fun _ => OracleProtocolSpec.done

/-- The messages and challenges of the straddle link over $t$ = `logT` cycle variables: $t$
Sum-check rounds of degree two (`quadraticCodec`), then the values its final check reads.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleCycleMember` -/
abbrev straddleLinkProtocolSpec (logT : ℕ) (family : Family) : OracleProtocolSpec :=
  FreeM.append (quadraticCodec.sumcheckProtocolSpec logT) fun _ =>
    openingsProtocolSpec (LinkWire family)

/-- The messages and challenges of the protection address draw: one challenge, the address
point $q \in \mathbb{F}_{2^{128}}^a$.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_address` -/
abbrev protectionAddressProtocolSpec (logK : ℕ) : OracleProtocolSpec :=
  eqPointProtocolSpec F128 logK

/-- The messages and challenges of the port-aware read check: $a + t$ Sum-check rounds of degree
three (`cubicCodec`), then the read openings.
`crates/binary-jolt-verifier/src/stages/memory/read/ram_read_checking.rs::RamReadChecking` -/
abbrev portAwareReadProtocolSpec (shape : ReadShape) : OracleProtocolSpec :=
  FreeM.append (cubicCodec.sumcheckProtocolSpec (shape.addressBits + shape.cycleBits)) fun _ =>
    openingsProtocolSpec (ReadOpenings shape.ports shape.writers)

/-- The messages and challenges of the port-aware value check: $t$ Sum-check rounds of degree
four (`quarticCodec`), then the value openings.
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RamValEvaluation` -/
abbrev portAwareValueProtocolSpec (logT writers : ℕ) : OracleProtocolSpec :=
  FreeM.append (quarticCodec.sumcheckProtocolSpec logT) fun _ =>
    openingsProtocolSpec (ValueOpenings writers)

/-- The error of the straddle link: $2/q$ for each Sum-check round challenge, since each round
polynomial has degree at most two, and nothing for the openings. -/
def straddleLinkRoundError (logT : ℕ) (family : Family) :
    ChallengeNode oracleRoles (straddleLinkProtocolSpec logT family) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (quadraticCodec.sumcheckProtocolSpec logT)
    (fun _ => openingsProtocolSpec (LinkWire family)) (quadraticCodec.sumcheckRbrError logT)
    fun _ _ => 0

/-- The error of the protection address draw: $a/q$ for the point $q$. A nonzero residual
$N+C\cdot\mathrm{WA}_{b,r_3}$ on the cube has a nonzero multilinear extension, whose weighted sum
$\sum_k \mathrm{eq}(q,k)(N+C(k)\mathrm{WA}_{b,r_3}(k))$ is a nonzero polynomial of total degree at most
$a$ in $q$ (`drawEqPoint_rbrSoundnessUsing`). -/
def protectionAddressRoundError (logK : ℕ) :
    ChallengeNode oracleRoles (protectionAddressProtocolSpec logK) → ℝ≥0∞ :=
  fun _ => (((logK : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

/-- The error of the port-aware read check: $3/q$ for each Sum-check round challenge and nothing
for the openings. -/
def portAwareReadRoundError (shape : ReadShape) :
    ChallengeNode oracleRoles (portAwareReadProtocolSpec shape) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (cubicCodec.sumcheckProtocolSpec (shape.addressBits + shape.cycleBits))
    (fun _ => openingsProtocolSpec (ReadOpenings shape.ports shape.writers))
    (cubicCodec.sumcheckRbrError (shape.addressBits + shape.cycleBits)) fun _ _ => 0

/-- The error of the port-aware value check: $4/q$ for each Sum-check round challenge and
nothing for the openings. -/
def portAwareValueRoundError (logT writers : ℕ) :
    ChallengeNode oracleRoles (portAwareValueProtocolSpec logT writers) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (quarticCodec.sumcheckProtocolSpec logT)
    (fun _ => openingsProtocolSpec (ValueOpenings writers)) (quarticCodec.sumcheckRbrError logT)
    fun _ _ => 0

/-- One verifier challenge of type `Challenge`, and no message. -/
abbrev challengeProtocolSpec (Challenge : Type) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge Challenge OracleProtocolSpec.done

/-- The verifier draws all occupied families' coefficients and points in one vector.
The prover then sends one target per occupied family, loads first.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::push_groups`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read` -/
abbrev linkDrawProtocolSpec (config : PortConfig) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (LinkVector config) (openingsProtocolSpec (config.Port → F128))

/-- A comparison draws one vector $(\rho,\beta)$ and receives the prover's target before the
next family draws.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
abbrev comparisonProtocolSpec (recordBits : ℕ) : OracleProtocolSpec :=
  FreeM.append (challengeProtocolSpec (ComparisonVector recordBits)) fun _ =>
    openingsProtocolSpec F128

/-- The protection phase draws the optional address, the protection coefficient and the read
folds together.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
abbrev protectionPhaseProtocolSpec (plan : Occupancy) (logK : ℕ) : OracleProtocolSpec :=
  challengeProtocolSpec (ProtectionVector plan logK)

/-- The Schwartz–Zippel error for total degree `degree` over the binary field. -/
def fieldShare (degree : ℕ) : ℝ≥0∞ :=
  (((degree : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

/-- The contribution of all straddle links to the host's maximum. Each family has its own
relation of degree at most $m+1$ in its record point and coefficients.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def linkLoss (config : PortConfig) : ℕ :=
  Finset.univ.sup fun port : config.Port => config.width port + 1

/-- The error at the single link node. -/
def linkDrawRoundError (config : PortConfig) :
    ChallengeNode oracleRoles (linkDrawProtocolSpec config) → ℝ≥0∞ :=
  fun _ => fieldShare (linkLoss config)

/-- The comparison has degree at most $m+1$ in the lane and record point and one in $\beta$. -/
def comparisonRoundError (recordBits : ℕ) :
    ChallengeNode oracleRoles (comparisonProtocolSpec recordBits) → ℝ≥0∞ :=
  fun _ => fieldShare (recordBits + 2)

/-- Without a writer the native protection term and the read folds are linear. With a writer
the address, coefficient and folds share one relation of loss $a+2$.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::groups` -/
def protectionLoss (plan : Occupancy) (logK : ℕ) : ℕ :=
  if plan.writers = 0 then 1 else logK + 2

/-- The error of the entire protection phase, including all read folds. -/
def protectionPhaseRoundError (plan : Occupancy) (logK : ℕ) :
    ChallengeNode oracleRoles (protectionPhaseProtocolSpec plan logK) → ℝ≥0∞ :=
  fun _ => fieldShare (protectionLoss plan logK)

/-- The native value check combines two RAM discrepancies with one uniform coefficient pair. -/
def valueCoefficientRoundError :
    ChallengeNode oracleRoles Memory.Value.coefficientPairProtocolSpec → ℝ≥0∞ :=
  fun _ => fieldShare 1

/-- Sample the joint link vector uniformly. The point dimension depends on the family. -/
@[reducible] instance linkDrawUniformChallenges (config : PortConfig) :
    Choreo.HasUniformChallenges (linkDrawProtocolSpec config) :=
  @Choreo.HasUniformChallenges.challenge (LinkVector config)
    (SampleableType.piOfFintype fun port : config.Port =>
      (Fin 3 → F128) × (Fin (config.width port) → F128)) _ inferInstance

/-- A comparison samples a uniform vector before the target message. -/
@[reducible] instance comparisonUniformChallenges (recordBits : ℕ) :
    Choreo.HasUniformChallenges (comparisonProtocolSpec recordBits) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- The straddle link draws uniform field challenges: the Sum-check rounds, then a message. -/
@[reducible] instance straddleLinkUniformChallenges (logT : ℕ) (family : Family) :
    Choreo.HasUniformChallenges (straddleLinkProtocolSpec logT family) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- The port-aware read check draws uniform field challenges. -/
@[reducible] instance portAwareReadUniformChallenges (shape : ReadShape) :
    Choreo.HasUniformChallenges (portAwareReadProtocolSpec shape) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- The port-aware value check draws uniform field challenges. -/
@[reducible] instance portAwareValueUniformChallenges (logT writers : ℕ) :
    Choreo.HasUniformChallenges (portAwareValueProtocolSpec logT writers) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

end BinaryJoltQed.Piop.Straddle
