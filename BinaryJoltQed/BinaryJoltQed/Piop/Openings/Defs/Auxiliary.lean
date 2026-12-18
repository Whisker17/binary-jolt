import BinaryJoltQed.Piop.Integer.Records.Defs.Sparse
import BinaryJoltQed.Piop.Openings.Defs.Oracle

/-!
# The pending opening of the auxiliary bit table

On a multilevel schedule the auxiliary member of the outer Sum-check leaves 128 partial
values to check after the main opening. The earlier record supplies those values and the
point. An oracle map selects the auxiliary payload from the same bundle as the trace.

## Main definitions

* `AuxiliaryClaim`: the coordinates and partials that the opening reads.
* `auxiliarySlot`: oracle access to the partial values of the auxiliary payload.
* `withAuxiliaryLanguage`: the obligations before the two openings.

## Main results

None. The security statements are in `Statements.lean`.

## References

* `docs/executable-layer/mask3-events.md`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open Interactive OracleComp
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Integer.Records (auxiliaryPartialBits boolField)
open Reduce.Cycles (TableView BatchShape CyclesOutput outputLanguage)

/-- The part of the auxiliary member's endpoint that the opening checks. The outer Sum-check
already used the low seven coordinates to combine the partials. The opening fixes those bits
to each Boolean vertex in turn and uses the remaining `highBits` coordinates.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
structure AuxiliaryClaim (highBits : ℕ) where
  /-- The auxiliary member's point after its first seven coordinates. -/
  highPoint : Fin highBits → F128
  /-- The partial values reported by the prover in the outer Sum-check, in column order. -/
  partials : Fin (2 ^ auxiliaryPartialBits) → F128

/-- The auxiliary payload as a bit table indexed by its low seven bits and then its high
bits. At low index $b$ and high point $u$ the query returns
$\sum_z \mathrm{eq}(u,z) A(b + 128z)$, the partial of `Integer.Records.auxiliaryMember`.
The oracle map to this slot must answer from the bundle already in scope.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::terminal` -/
@[reducible]
def auxiliarySlot (highBits : ℕ) : Choreo.OracleSlot where
  X := Fin (2 ^ auxiliaryPartialBits) → Fin (2 ^ highBits) → Bool
  I :=
    { Query := Fin (2 ^ auxiliaryPartialBits) × (Fin highBits → F128)
      spec := (Fin (2 ^ auxiliaryPartialBits) × (Fin highBits → F128)) →ₒ F128
      answer payload query := Integer.multilinearAt query.2 fun high =>
        boolField (payload query.1 high) }

variable {admitted : Admitted} {O : OracleBundle} {Record : Type} {highBits : ℕ}

/-- **The claims before the main and auxiliary openings.** The input is the record paired
with the cycle output by `Reduce.Cycles.updateOutput`. The cycle claims must hold and each
partial from the earlier record must agree with the auxiliary oracle at its high point.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def withAuxiliaryLanguage (view : TableView admitted O) (shape : BatchShape admitted)
    (pending : Record → AuxiliaryClaim highBits)
    (auxiliary : OracleMap O (auxiliarySlot highBits).bundle) :
    Set ((Record × CyclesOutput view shape) × O.Data) :=
  {input | (input.1.2, input.2) ∈ outputLanguage view shape ∧
    let claim := pending input.1.1
    ∀ low, (auxiliarySlot highBits).I.answer (auxiliary.f input.2) (low, claim.highPoint) =
      claim.partials low}

end BinaryJoltQed.Piop.Openings
