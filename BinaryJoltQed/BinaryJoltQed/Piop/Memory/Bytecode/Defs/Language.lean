import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Protocol

/-!
# Input and output languages of the bytecode read-address batch

The input language of batch `memory.bytecode` holds three facts: the final row is a halt row
(`haltCheck`), the 15 fetched-field claims are true on the attached witness table
(`ClaimsHold`), and the entry residual vanishes at the word-bit point $p = x_{0:6}$
(`entryResidualAt`). The entry residual is a deferred residual: `EntryPc` quantifies over all 64
bits, and this batch tests it at the point $p$ that batch `router.slots` drew
(`docs/arklib-model/obligations.md`, "Deferred residuals"). The output language says that the
address claim is the true address claim at $a_{\mathrm{bc}}$.

## Main definitions

* `claimedOpenings`: the 15 input openings with their claimed values.
* `ClaimsHold`: every claimed value is the catalogue's value of its opening.
* `entryResidualAt`: the entry residual $\sum_i \mathrm{eq}(p, i) (\mathrm{PC}[i, 0] -
  \mathrm{entry}_i)$ at a word-bit point.
* `ReadAddressIdentity`: the identity that the protocol tests, for every choice of coefficients.
* `inputLanguage`, `outputLanguage`: the languages of the protocol.
* `inputRelation`, `outputRelation`: the same with an empty witness, for completeness.
* `configuredUniformChallenges`, `bytecodeUniformChallenges`: every challenge is drawn uniformly.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck Claims)

/-- The 15 input openings of batch `memory.bytecode` with their claimed values, in the order of
`Batches.bytecodeReadAddressMember`: the router cycle claims at $(p, r_3)$ or
$(\mathrm{factorPoint}, r_3)$, the register reads at $(a_{\mathrm{reg}}, r_4)$, and the register
write and store at $(a_{\mathrm{reg}}, r_5)$ (`Exec.openingPoint`). The opening ids are those of
`Verifier.Stages.Memory.Bytecode.resolve`.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressInputClaims` -/
def claimedOpenings (claims : Claims) : List (OpeningId × F128) :=
  [(⟨.virtual .imm, .routerCycleVariant⟩, claims.imm),
    (⟨.virtual .fallThroughPC, .routerCycleVariant⟩, claims.fallThroughPC),
    (⟨.virtual .pcPlusImm, .routerCycleVariant⟩, claims.pcPlusImm),
    (⟨.virtual .pc, .routerCycleVariant⟩, claims.pc),
    (⟨.virtual .variant, .routerCycleVariant⟩, claims.variant),
    (⟨.virtual .shiftKind, .routerCycleShift⟩, claims.shiftKind),
    (⟨.virtual .accessKind, .routerCycleMemory⟩, claims.accessKind),
    (⟨.virtual .keyKind, .routerCycleCompare⟩, claims.keyKind),
    (⟨.virtual .branch, .routerCycleBranch⟩, claims.branch),
    (⟨.virtual .rs1Ra, .registersReadChecking⟩, claims.rs1Ra),
    (⟨.virtual .rs2Ra, .registersReadChecking⟩, claims.rs2Ra),
    (⟨.virtual .rdWa, .registersReadChecking⟩, claims.rdWaRead),
    (⟨.virtual .rdWa, .registersValEvaluation⟩, claims.rdWaWrite),
    (⟨.virtual .store, .registersValEvaluation⟩, claims.store),
    (⟨.virtual .nextPC, .routerCycleVariant⟩, claims.nextPC)]

/-- The 15 fetched-field claims of `record` are true on the witness table `bits`: for each
opening of `claimedOpenings`, the catalogue gives it a point (`Exec.openingPoint`), and the
multilinear extension of its table (`PolynomialId.table`) at that point is the claimed value
(`Exec.specOpening`). The context reads the points of `record`; the coefficients and the address
point do not enter these tables. -/
def ClaimsHold (admitted : Admitted) (record : InputStatement admitted)
    (bits : BitTable admitted) : Prop :=
  let context := bytecodeContext admitted record.points (fun _ => 0) (fun _ => 0)
  ∀ claim ∈ claimedOpenings record.claims, ∃ point : Array F128,
    Exec.openingPoint context claim.1 = some point ∧
      Exec.specOpening (PolynomialId.table context (fieldTable bits) claim.1.polynomial) point =
        some claim.2

/-- The entry residual at the word-bit point `p`:
$\sum_{i < 64} \mathrm{eq}(p, i) (\mathrm{PC}[i, 0] - \mathrm{entry}_i)$, where
$\mathrm{PC}[i, 0]$ is bit `i` of the PC fetched at cycle zero (`Tables.pc`). `EntryPc` holds
exactly when it vanishes at every Boolean point. The input claim's entry term
$\gamma_{\mathrm{entry}} \mathrm{lift}(\mathrm{entry}, p)$ and the entry group of the summand,
$\gamma_{\mathrm{entry}} \sum_k \mathrm{lift}(\mathrm{pc}_k, p) \mathrm{BcRa}[k, 0]$, differ by
$\gamma_{\mathrm{entry}}$ times this residual. -/
def entryResidualAt (admitted : Admitted) (bits : BitTable admitted) (p : Fin 6 → F128) : F128 :=
  ∑ i : Fin (2 ^ 6), Protocol.eq p (Protocol.bits i) *
    (Tables.pc admitted.widths (fieldTable bits) admitted.pub i ⟨0, Nat.two_pow_pos _⟩ -
      Tables.wordBit admitted.pub.entry i)

/-- The identity that the protocol tests: for every choice of the 17 coefficients, the input
claim $c_{\mathrm{in}}$ equals the sum over the bytecode rows of the summand $g$ with
$\beta = 1$. Each side is an affine function of the coefficients. -/
def ReadAddressIdentity (admitted : Admitted) (record : InputStatement admitted)
    (bits : BitTable admitted) : Prop :=
  ∀ coefficients : Fin 17 → F128, inputClaim admitted record coefficients =
    ∑ k, ∑ term, (summandFactors admitted record.points coefficients 1 bits term).1 k *
      (summandFactors admitted record.points coefficients 1 bits term).2 k

/-- The input language of batch `memory.bytecode`: the final row is a halt row, the 15 claims
are true, and the entry residual vanishes at $p = x_{0:6}$. -/
def inputLanguage (admitted : Admitted) :
    Set (InputStatement admitted × (bitsOracle admitted).Data) :=
  {input | haltCheck admitted = true ∧ ClaimsHold admitted input.1 input.2 ∧
    entryResidualAt admitted input.2 (EvalContext.slice input.1.points.x 0 6) = 0}

/-- The output language of batch `memory.bytecode`: the address claim is the true address claim
$\sum_e h_e R_e(a_{\mathrm{bc}})$ at the output's address point (`addressClaimAt`). -/
def outputLanguage (admitted : Admitted) :
    Set (OutputStatement admitted × (bitsOracle admitted).Data) :=
  {output | output.1.addressClaim =
    addressClaimAt admitted output.1.points output.1.coefficients output.1.aBc output.2}

/-- `inputLanguage` as a relation with an empty witness: the witness table is attached to the
statement as oracle data. -/
def inputRelation (admitted : Admitted) :
    Set ((InputStatement admitted × (bitsOracle admitted).Data) × Unit) :=
  {input | input.1 ∈ inputLanguage admitted}

/-- `outputLanguage` as a relation with an empty witness. -/
def outputRelation (admitted : Admitted) :
    Set (OracleVerifier.Output (OutputStatement admitted) (bitsOracle admitted) × Unit) :=
  {output | output.1 ∈ outputLanguage admitted}

/-- Uniform sampling of every verifier challenge of batch `memory.bytecode` with `added`
coefficients after the 17 native ones: the coefficients uniformly from
$\mathbb{F}_{2^{128}}^{17+e}$ as one draw, then the batching coefficient and each round challenge
independently and uniformly from $\mathbb{F}_{2^{128}}$. -/
@[reducible] instance configuredUniformChallenges (added logKBytecode : ℕ) :
    Choreo.HasUniformChallenges (configuredProtocolSpec added logKBytecode) :=
  show Choreo.HasUniformChallenges (configuredProtocolSpecParts added logKBytecode) from
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
    @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

/-- Uniform sampling of every verifier challenge of the RV64I batch,
`configuredUniformChallenges 0`. -/
@[reducible] instance bytecodeUniformChallenges (logKBytecode : ℕ) :
    Choreo.HasUniformChallenges (bytecodeProtocolSpec logKBytecode) :=
  configuredUniformChallenges 0 logKBytecode

end BinaryJoltQed.Piop.Memory.Bytecode
