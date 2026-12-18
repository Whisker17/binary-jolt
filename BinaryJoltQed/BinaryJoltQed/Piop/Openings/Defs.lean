import BinaryJoltQed.Piop.Openings.Defs.Protocol

/-!
# The ideal opening of the column claims

The RV64I final cycle reduction (`Reduce.Cycles.reduceCycles` at `baseView` and
`BatchShape.base`) ends with 256 pending claims: the column values $C$ that the prover sends are
the values $\mathrm{Bits}(y, r_6)$ of the witness table at the final cycle point $r_6$. It has no
family endpoint, which only a growing mask-3 table produces and `open.columns` closes.
The ideal opening checks them against the witness oracle: the verifier queries the multilinear
extension of the witness table at the column point of each column $y$ and the cycle point $r_6$,
and checks that the answer is $C_y$. It draws no challenge, so its soundness error is $0$.

The protocol stands for the commitment opening. The compiler that replaces the ideal oracle by
the WHIR commitment and its opening proof is outside this model
(`docs/executable-layer/mask3-events.md`).

## Main definitions

* `columnPoint`: the point in the eight column variables that selects one column.
* `baseColumn`: a column of the RV64I row as a trace column.
* `bitsSlot`: the witness oracle as one oracle slot.
* `idealOpening`: the protocol, one line per move.
* `inputLanguage`: the true column claims.

## Main results

None. `Statements.lean` states completeness and soundness.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Piop.Reduce.Cycles (CyclesOutput baseView BatchShape)

/-- The point in the eight column variables of the witness oracle that selects column `y`: its
binary digits, least significant first. -/
def columnPoint (y : Fin 256) : Fin 8 → F128 :=
  Protocol.bits (n := 8) y

/-- Column `y` of the RV64I row as a trace column of `baseView`, which has one sheet of 256
columns. -/
def baseColumn {admitted : Admitted} (y : Fin 256) : Fin (baseView admitted).traceColumns :=
  Fin.cast (by simp [Reduce.Cycles.TableView.traceColumns, baseView]) y

/-- The witness oracle as one oracle slot. Its bundle is `bitsOracle admitted`. The protocol
notation reads the answer type of a query from the slot. -/
abbrev bitsSlot (admitted : Admitted) : Choreo.OracleSlot :=
  ⟨BitTable admitted, bitsInterface admitted⟩

/-- **The ideal opening** of the column claims at the final cycle point. The input is the output
of the RV64I final cycle reduction, the final point $r_6$ and the column values $C$, with the
witness table attached as an oracle.

1. The verifier rejects any family endpoint. The base shape never defers.
2. For each column $y < 256$, the verifier queries the witness oracle at the column point of $y$
   and the cycle point $r_6$. The answer is $\mathrm{Bits}(y, r_6)$.
3. The verifier checks that every answer equals the claimed value $C_y$.

RV64I has no auxiliary opening, so the verifier discards the bundle after these checks.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def idealOpening (admitted : Admitted) :
    Choreo.OracleScript (CyclesOutput (baseView admitted) (BatchShape.base admitted))
      (bitsSlot admitted).bundle Unit .empty OracleProtocolSpec.done Unit Unit :=
  protocol
    input claim
    run directOpening (baseView admitted) (BatchShape.base admitted) (baseAccess admitted)
    output ()

/-- The input language of the ideal opening: the column values are the true values of the
witness table at the final cycle point and the family endpoint is absent. It is the output
language of the final cycle reduction
(`Reduce.Cycles.outputLanguage`). -/
def inputLanguage (admitted : Admitted) :
    Set (CyclesOutput (baseView admitted) (BatchShape.base admitted) × BitTable admitted) :=
  Reduce.Cycles.outputLanguage (baseView admitted) (BatchShape.base admitted)

end BinaryJoltQed.Piop.Openings
