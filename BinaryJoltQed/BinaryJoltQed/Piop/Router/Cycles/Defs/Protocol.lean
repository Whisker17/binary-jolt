import BinaryJoltQed.Piop.Router.Cycles.Defs.Summand

/-!
# The router cycle Sum-check as a protocol

`protocol` is the router cycle Sum-check, batch `router.cycles`, as an ArkLib
`Choreo.OracleScript` with the message and challenge types of `routerCyclesProtocolSpec`. It
reduces the five router fold claims at the slot point $x$ to 18 opening values at $x$ and one
cycle point $r_3$, on the same witness table.

## Main definitions

* `protocol`: the protocol, one line per move.

## Main statements

None. The statements are in `Statements.lean`.

## Implementation notes

The protocol uses the two components of ArkLib's batched Sum-check
(`Sumcheck.Summand.batchedSumcheck`): `Batching.combineClaims` with the independent generator,
then the Sum-check loop over `Summand.sumOf` of the five members. It differs from
`batchedSumcheck` in two ways. The loop is `sumcheckWith quinticCodec`, because Rust omits the
linear coefficient of each round polynomial, where `batchedSumcheck` sends every coefficient. The
oracles also differ: `combineClaims` runs on the one witness table `bitsOracle`, and the loop runs
on `(Summand.sumOf …).Oracle`, which gives each member its own copy of the table. The protocol
maps the table to the five copies with the explicit diagonal map `OracleMap.tuple` and outputs the
first copy, where `batchedSumcheck` takes the five copies as its input oracles. So the protocol is
not `batchedSumcheck` by definition, even with the plain codec.

`protocol` is the configured batch `configuredProtocol` on the witness table alone, at the RV64I
configuration with no link phase and no hosted member (`ConfiguredBaseIsProtocol`).

## References

* `sections/04_piop.tex`, "router cycles" (`figures/piop_stages`).
* `docs/arklib-model/ledger.md`, row `router/cycles`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck CoreDefinitions
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

-- Rust sends compressed rounds (`RoundEvidence::reduce`). The protocol implements the
-- two steps of `batchedSumcheck`
-- with the loop `sumcheckWith quinticCodec` in place of the plain loop.
-- NOTE: Rust's `verify_hosting_with_rounds` also runs family link members, port links and the
-- Zicclsm straddle members in this batch. Like `Verifier.Stages.Router.Cycles.run`, this protocol
-- covers RV64I with no family, where none of them is present. `configuredProtocol` covers the
-- native configurations and takes the hosted members as a parameter.
-- NOTE: Rust draws the five coefficients one at a time; the protocol draws them as one vector,
-- the single ledger node of `docs/arklib-model/ledger.md`.
/-- **The router cycle Sum-check** for the admitted configuration `admitted`, with
$t$ = `admitted.logT` cycle coordinates. The input is the cycle point $r_1$, the slot point $x$
and the five fold claims, and the witness table is attached as an oracle. The input claim is that
each fold is the sum of its member over the cycles (`memberCubeSum`).

1. The verifier draws the batching coefficients $\beta \in \mathbb{F}_{2^{128}}^5$ and combines
   the five claims into $\sum_k \beta_k \mathrm{Fold}_k = \sum_j \sum_k \beta_k \,
   \mathrm{member}_k[j]$ (`Batching.combineClaims`).
2. Sum-check runs for $t$ rounds over $\sum_k \beta_k \, \mathrm{member}_k$. Each round
   polynomial has degree at most five, and the prover sends its coefficients without the linear
   one (`quinticCodec`). The rounds end at the point $r_3$ of the round challenges, with claimed
   sum $s$.
3. The prover sends the 18 opening values at $x$ and $r_3$ (`openingsAt`).
4. The verifier checks
   $s = \sum_k \beta_k \, \mathrm{eq}(r_1, r_3) \, \mathrm{out}_k(x, \mathrm{values})$
   (`memberOutput`).

The output claims are that the 18 values are the openings of their tables at $x$ and $r_3$, with
the witness table still attached.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::verify_drawn` -/
def «protocol» (admitted : Admitted) :
    Choreo.OracleScript (Input admitted) (bitsOracle admitted) (Output admitted)
      (bitsOracle admitted) (routerCyclesProtocolSpec admitted.logT) Unit Unit :=
  protocol
    input statement
    -- draw β ∈ F⁵ and combine the five fold claims into Σ_k β_k fold_k
    run claim, oracles table : bitsOracle admitted ← fun _ =>
      Batching.combineClaims (B := bitsOracle admitted)
        (Stmt := fun k => (memberSummand admitted statement k).Stmt admitted.logT)
        (independentGenerator (Fin 5) F128) Unit (initialClaims admitted statement)
    -- t rounds of degree 5 over Σ_k β_k member_k, ending at r₃ with claimed sum s
    run (s, (β, fixed)), oracles tables ← fun _ =>
      (Summand.sumOf (memberSummand admitted statement)).sumcheckWith ![0, 1] quinticCodec
        admitted.logT Unit claim
      using OracleMap.tuple fun _ => table
    prover sends values : Values :=
      openingsAt admitted statement.slotPoint (cyclePointOf fixed) (tables 0)
    verifier checks "router cycles" :
      s = ∑ k, β k * (Protocol.eq statement.outerCyclePoint (cyclePointOf fixed) *
        memberOutput statement.slotPoint values k)
    output ⟨statement.slotPoint, cyclePointOf fixed, values⟩,
      oracles (OracleMap.component _ 0).comp tables

end BinaryJoltQed.Piop.Router.Cycles
