import BinaryJoltQed.Piop.Straddle.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Straddle.Defs.Records

/-!
# The Zicclsm port protocols

This file writes the port protocols in ArkLib's `protocol` notation. Each is a standalone member:
the mask-3 composition later attaches the link draw and the link to the cycle router, the
comparisons, the address draw, the read folds and the read check to `memory.read`, and the value
check to `memory.value` (`docs/executable-layer/mask3-events.md`). Each challenge phase binds its targets
before the next phase draws.

## Main definitions

* `straddleLinkDraw`: the draws and reported targets of all occupied families.
* `straddleLink`: the straddle link of one family, hosted in the cycle router.
* `comparison`: one family's comparison point, port coefficient and target.
* `readFoldDraw`: the joint protection phase.
* `valueCoefficientDraw`: the two coefficients of the RAM value check.
* `protectionAddress`: the draw of the protection address point $q$ when a port writer is
  occupied.
* `portAwareRead`: the port-aware RAM read check.
* `portAwareValue`: the port-aware RAM value check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck Verifier.Transcript

/-- The verifier draws one link vector. The honest prover reports each family's weighted
record sum. The verifier retains the reported targets for both the cycle router and the
record reduction. The host absorbs the targets with the other member inputs before batching.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def straddleLinkDraw (config : PortConfig) :
    Choreo.OracleScript (Fin 6 → F128) config.Oracle (LinkInput config) config.Oracle
      (linkDrawProtocolSpec config) Unit Unit :=
  protocol
    input bitPoint, oracles witness
    verifier sends challenge links : LinkVector config
    prover sends targets : config.Port → F128 := linkTargets config bitPoint links witness
    output ⟨bitPoint, links, targets⟩, oracles witness

/-- **The straddle link** of family `family` with link coefficients `α`, over $t$ = `logT` cycle
variables. The input is the claimed link value $z_P$ (which the record side computes as
$\sum_g E(g)U_P(g)$) with no coordinate fixed, and the link columns are attached as an oracle.

1. Sum-check runs for $t$ rounds of degree two over `linkSummand`, ending at the cycle point $r$
   with claimed sum $s$.
2. The prover sends the values at $r$ that the final check reads (`LinkWire`): the shared code and
   address cells, the family's weight, the native $\mathrm{RdPre}$ and, for a load, $\mathrm{Inc}$.
3. The verifier checks $s = \mathit{weight}\cdot(\alpha_K\,\mathit{code}+\alpha_A\,\mathit{address}
   +\alpha_V(\mathit{rdPre}+[\text{load}]\,\mathit{inc}))$, reading a store's increment as zero
   (`LinkWire.memberOpenings`).

The output claims are that the values are the columns' values at $r$. Rust reports the shared
cells once for both families and takes $\mathrm{RdPre}$ and $\mathrm{Inc}$ from other members;
`straddleMembers` projects its wire onto each family's member.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def straddleLink (logT : ℕ) (family : Family) (α : LinkCoefficients) :
    Choreo.OracleScript (F128 × (linkSummand logT family α).Stmt logT)
      (columnOracle LinkColumn logT) (FixedPoint logT 0 × LinkWire family)
      (columnOracle LinkColumn logT) (straddleLinkProtocolSpec logT family) Unit Unit :=
  protocol
    input statement
    run (s, r), oracles tables ← fun _ =>
      (linkSummand logT family α).sumcheckWith ![0, 1] quadraticCodec logT Unit statement
    prover sends wire : LinkWire family := linkWireAt family r tables
    verifier checks "straddle link" : s = linkTerminal family α wire.memberOpenings
    output (r, wire), oracles tables

/-- The verifier draws one family's comparison vector. The honest prover computes the target
from the committed old words. The verifier retains the reported target for the record check.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
def comparison (config : PortConfig) (port : config.Port) :
    Choreo.OracleScript (ComparisonPrefix config port.val) config.Oracle
      (ComparisonPrefix config (port.val + 1)) config.Oracle
      (comparisonProtocolSpec (config.width port)) Unit Unit :=
  protocol
    input previous, oracles witness
    verifier sends challenge vector : ComparisonVector (config.width port)
    prover sends target : F128 := portReadTarget ((config.trace witness).records port)
      ⟨vector.1, vector.2⟩ previous.router.bitPoint
    output ComparisonPrefix.append port previous vector target, oracles witness

/-- The verifier draws the protection point when a writer is occupied, then the coefficient
and the folds. One vector represents the whole phase. The prover sends no discrepancies.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
def readFoldDraw (config : PortConfig) :
    Choreo.OracleScript (Comparisons config) config.Oracle (ReadInput config) config.Oracle
      (protectionPhaseProtocolSpec config.plan config.logK) Unit Unit :=
  protocol
    input claims, oracles witness
    verifier sends challenge vector : ProtectionVector config.plan config.logK
    output ⟨claims, vector⟩, oracles witness

/-- The first draw of the native value evaluation combines the reported protected value and
final RAM value. The subsequent register and RAM batching coefficients belong to the host.
`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::MemoryValueBatchSumchecks::draw_ordered_challenges` -/
def valueCoefficientDraw (config : PortConfig) :
    Choreo.OracleScript (ValueInput config) config.Oracle (ValueInput config × (Fin 2 → F128))
      config.Oracle Memory.Value.coefficientPairProtocolSpec Unit Unit :=
  protocol
    input claims, oracles witness
    verifier sends challenge coefficients : Fin 2 → F128
    output (claims, coefficients), oracles witness

/-- **The protection address draw** over the $a$ = `logK` address variables, when a port writer
is occupied. The input claim is the zero-check that the joint protection residual
$N(b,r_3)+C(k)\,\mathrm{WA}_{b,r_3}(k)$ vanishes at every address $k$. The verifier draws the
address point $q \in \mathbb{F}_{2^{128}}^a$, which turns it into the weighted claim
$\sum_k \mathrm{eq}(q,k)(N+C(k)\,\mathrm{WA}_{b,r_3}(k)) = 0$. The read check's coefficient of
$\gamma$ carries this claim (`ReadComponents.protection`). The protocol is ArkLib's
`Summand.drawEqPoint` for `protectionSummand`.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_address` -/
def protectionAddress (logK : ℕ) (protectedWords : List (ℕ × ℕ)) :
    Choreo.OracleScript ((protectionSummand logK protectedWords).Stmt logK)
      ((protectionSummand logK protectedWords).Oracle logK)
      (F128 × (protectionSummand logK protectedWords).eqWeighted.Stmt logK)
      ((protectionSummand logK protectedWords).eqWeighted.Oracle logK)
      (protectionAddressProtocolSpec logK) Unit Unit :=
  protocol
    input statement, oracles writes
    verifier sends challenge q : Fin logK → F128
    output ((0 : F128), (statement, (1 : F128), q)), oracles writes

/-- **The port-aware read check** with shape `shape`, protected words `protectedWords` and public
challenges `challenges`. The input is the claimed sum $\mathrm{RamRead}(b,r_3)+z_{\rm port}$ with
no coordinate fixed, and the read columns are attached as an oracle.

1. Sum-check runs for $a+t$ rounds of degree three over `readSummand`, address variables first,
   ending at $(a_{\rm ram}, r_4)$ with claimed sum $s$.
2. The prover sends the openings: $\mathrm{RamRa}$, $Z$, each $\mathrm{RA}_P$ and each
   $\mathrm{WA}_P$.
3. The verifier checks $s = \mathrm{eq}(r_3,r_4)\mathrm{RamRa}\,Z+(\sum_P\mathrm{RA}_P)Z
   +\gamma\,\mathrm{eq}(q,a_{\rm ram})\mathrm{eq}(r_3,r_4)\tilde C(a_{\rm ram})\sum_P\mathrm{WA}_P$.

`crates/binary-jolt-verifier/src/stages/memory/read/ram_read_checking.rs::RamReadChecking` -/
def portAwareRead (shape : ReadShape) (protectedWords : List (ℕ × ℕ))
    (challenges : ReadChallenges shape) :
    Choreo.OracleScript
      (F128 × (readSummand shape protectedWords challenges).Stmt
        (shape.addressBits + shape.cycleBits))
      (columnOracle (ReadColumn shape.ports shape.writers) (shape.addressBits + shape.cycleBits))
      (FixedPoint (shape.addressBits + shape.cycleBits) 0 ×
        ReadOpenings shape.ports shape.writers)
      (columnOracle (ReadColumn shape.ports shape.writers) (shape.addressBits + shape.cycleBits))
      (portAwareReadProtocolSpec shape) Unit Unit :=
  protocol
    input statement
    run (s, r), oracles tables ← fun _ =>
      (readSummand shape protectedWords challenges).sumcheckWith ![0, 1] cubicCodec
        (shape.addressBits + shape.cycleBits) Unit statement
    prover sends openings : ReadOpenings shape.ports shape.writers :=
      readOpeningsAt shape r tables
    verifier checks "port-aware read" :
      s = readTerminal shape protectedWords challenges r.point openings
    output (r, openings), oracles tables

/-- **The port-aware value check** over $t$ = `logT` cycle variables with `writers` port writers
and public challenges `challenges`. The input is the claimed sum
$\gamma_V Z+\gamma_F\mathrm{RamFinal}+(\gamma_V+\gamma_F)\tilde M_0$ with no coordinate fixed, and
the value columns are attached as an oracle.

1. Sum-check runs for $t$ rounds of degree four over `valueSummand`, ending at $r_5$ with claimed
   sum $s$.
2. The prover sends the openings: $\mathrm{RamRa}$, $\mathrm{Store}$, $\mathrm{Inc}$ and each
   $\mathrm{WA}_P$.
3. The verifier checks $s = h(\mathrm{RamRa}\,\mathrm{Store}\,\mathrm{Inc}+\sum_P\mathrm{WA}_P)
   +\gamma_V w\,\mathrm{eq}(r_4,r_5)\mathrm{Store}\,\mathrm{Inc}$ with
   $h=\gamma_V\mathrm{lt}(r_5,r_4)+\gamma_F$.

`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RamValEvaluation` -/
def portAwareValue (logT writers : ℕ) (challenges : ValueChallenges logT) :
    Choreo.OracleScript (F128 × (valueSummand logT writers challenges).Stmt logT)
      (columnOracle (ValueColumn writers) logT) (FixedPoint logT 0 × ValueOpenings writers)
      (columnOracle (ValueColumn writers) logT) (portAwareValueProtocolSpec logT writers)
      Unit Unit :=
  protocol
    input statement
    run (s, r), oracles tables ← fun _ =>
      (valueSummand logT writers challenges).sumcheckWith ![0, 1] quarticCodec logT Unit
        statement
    prover sends openings : ValueOpenings writers := valueOpeningsAt r tables
    verifier checks "port-aware value" : s = valueTerminal challenges r.point openings
    output (r, openings), oracles tables

end BinaryJoltQed.Piop.Straddle
