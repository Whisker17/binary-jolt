import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Summand

/-!
# The bytecode read-address batch as a protocol

`protocol` is batch `memory.bytecode` as an ArkLib protocol, written in ArkLib's
`protocol` notation with the message and challenge types of `bytecodeProtocolSpec`. It
checks that the final row is a halt row, then reduces the 15 fetched-field claims of the earlier
batches to one address claim $z_{\mathrm{bc}}$ at the bytecode address point
$a_{\mathrm{bc}}$, on the same witness table. Batch `reduce.cycles` checks $z_{\mathrm{bc}}$.

## Main definitions

* `OutputStatement`: the output statement, the carried points with the coefficients, the address
  point and the address claim.
* `terminalValue`: the value that the last round claim must take.
* `protocol`: the protocol, one line per move.

## Implementation notes

`protocol` is the RV64I batch. `configuredProtocol` (`Defs/Configured.lean`) adds the native
claims and coefficients of mask 3, the `Advice` consumer and the straddle, and is this protocol at
the base configuration (`ConfiguredBaseAgrees`). The constructor in `Defs/Hosted.lean` adds
the ordered record and port reductions to the configured batch.

## References

* `docs/arklib-model/ledger.md`, row
  `memory.bytecode`.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream` and
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck)

/-- The output statement of batch `memory.bytecode`: the points of the input, carried unchanged,
the 17 bytecode coefficients, the address point $a_{\mathrm{bc}}$ and the address claim
$z_{\mathrm{bc}}$. The five folds and the 256 static columns at $a_{\mathrm{bc}}$ are not stored:
they are computed from `admitted`, the points, the coefficients and $a_{\mathrm{bc}}$
(`EvalContext.bytecodeFolds`, `columnAt`). The 15 input claims are consumed.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream` -/
structure OutputStatement (admitted : Admitted) where
  /-- The points of the earlier batches. -/
  points : Points admitted
  /-- The 17 bytecode coefficients, 16 coefficients $\gamma$ and then $\kappa$. -/
  coefficients : Fin 17 → F128
  /-- The bytecode address point $a_{\mathrm{bc}}$, the round challenges in draw order. -/
  aBc : Fin admitted.logKBytecode → F128
  /-- The address claim $z_{\mathrm{bc}}$. -/
  addressClaim : F128

/-- The value that the last round claim must take, given the value `eqFinal` of
$\mathrm{eq}(a, f)$ and the value `laneSum` of the variant lane sum at the address point:
$\beta (z + \kappa \cdot \mathrm{eqFinal} \cdot \mathrm{laneSum})$.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value` -/
def terminalValueOf (coefficients : Fin 17 → F128) (β addressClaim eqFinal laneSum : F128) :
    F128 :=
  β * (addressClaim + bytecodeCoefficient coefficients .kappa * eqFinal * laneSum)

/-- The value that the last round claim must take, for the batching coefficient $\beta$, the
coefficients $\gamma$ (with $\kappa$ last), the address claim $z$ and the address point $a$:
$$\beta \Big(z + \kappa \, \mathrm{eq}(a, f) \sum_{y < 45} \mathrm{col}_y(a)\Big),$$
the value of the summand $g$ at $a$ when $z$ is the true address claim.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::expected_output` -/
def terminalValue (admitted : Admitted) (coefficients : Fin 17 → F128) (β addressClaim : F128)
    (aBc : Fin admitted.logKBytecode → F128) : F128 :=
  terminalValueOf coefficients β addressClaim (eqFinalAt admitted aBc)
    (∑ y : Fin Batches.variantLanes, columnAt admitted aBc (Fin.castLE (by decide) y))

/-- **Batch `memory.bytecode`** for the admitted configuration `admitted`, with
$b$ = `admitted.logKBytecode` bytecode address variables. The input is the record of the 15
fetched-field claims and their points, and the witness table is attached as an oracle.

1. The verifier checks that the final row is a halt row of the kind the panic bit selects
   (`haltCheck`), a check on public data with error 0.
2. The verifier draws the 17 bytecode coefficients $\gamma$, with $\kappa$ last, as one challenge.
3. The verifier draws the batching coefficient $\beta$.
4. Sum-check runs for $b$ rounds over the summand $g$ (`addressSummand`) from the claim
   $\beta c_{\mathrm{in}}$ (`inputClaim`). Each round polynomial has degree at most 2, and the
   prover sends $p_0, p_2$ and omits $p_1$ (`quadraticCodec`). The rounds end at the point
   $a_{\mathrm{bc}}$ with the claim $c$.
5. The prover sends the address claim $z_{\mathrm{bc}}$ (`addressClaimAt`).
6. The verifier checks
   $c = \beta (z_{\mathrm{bc}} + \kappa \, \mathrm{eq}(a_{\mathrm{bc}}, f)
   \sum_{y < 45} \mathrm{col}_y(a_{\mathrm{bc}}))$ (`terminalValue`).

The output claim is that $z_{\mathrm{bc}}$ is the true address claim at $a_{\mathrm{bc}}$, with
the witness table still attached.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def «protocol» (admitted : Admitted) :
    Choreo.OracleScript (InputStatement admitted) (bitsOracle admitted)
      (OutputStatement admitted) (bitsOracle admitted)
      (bytecodeProtocolSpec admitted.logKBytecode) Unit Unit :=
  protocol
    input record
    verifier checks "final row halts" : haltCheck admitted = true
    verifier sends challenge γ : Fin 17 → F128
    verifier sends challenge β : F128
    -- b rounds of degree 2, ending at a_bc with claim c
    run (c, a_bc), oracles bits ← fun _ =>
      (addressSummand admitted record.points γ β).sumcheckWith ![0, 1] quadraticCodec
        admitted.logKBytecode Unit (β * inputClaim admitted record γ, initialCoordinates admitted)
    prover sends z_bc : F128 := addressClaimAt admitted record.points γ (addressPoint a_bc) bits
    verifier checks "bytecode read address" :
      c = terminalValue admitted γ β z_bc (addressPoint a_bc)
    output ⟨record.points, γ, addressPoint a_bc, z_bc⟩, oracles bits

end BinaryJoltQed.Piop.Memory.Bytecode
