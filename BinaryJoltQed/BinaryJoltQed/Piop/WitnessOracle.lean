import ArkLib.ProofSystem.Spartan.SecondSumcheck
import BinaryJoltQed.Protocol.Correspondence.SpartanOuter
import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# The witness table as an oracle

The witness is a table of 256 bits per cycle over $T = 2^t$ cycles. The prover commits to it once,
and every later step of the protocol reads it only through queries to its multilinear extension
in $8 + t$ variables: eight column coordinates, then $t$ cycle coordinates, each group least
significant bit first. This file defines the table, its oracle interface, and the answer of the
oracle at any point and at a Boolean point.

## Main definitions

* `BitTable`: the witness table for an admitted configuration.
* `fieldTable`: the table with each bit read as $0$ or $1$ in $\mathbb{F}_{2^{128}}$.
* `bitsInterface`, `bitsOracle`: oracle access to the multilinear extension of the table.

## Main results

* `bits_answer`: the oracle answers with the multilinear extension of the table.
* `bits_answer_boolean`: at a Boolean point the oracle answers with the selected bit.
-/

noncomputable section

namespace BinaryJoltQed.Piop

open Interactive OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The witness table: 256 bits for each of the $2^t$ cycles, where $t$ = `admitted.logT` is
the base-two logarithm of the trace length. `Admitted` is the public configuration that the
verifier's admission accepted: the statement, the trace length, the chunk widths of the witness
layout, the lowest memory address and the public program rows. -/
abbrev BitTable (admitted : Admitted) := Fin (2 ^ admitted.logT) → Fin 256 → Bool

/-- The witness table with each bit read as a field element, false as $0$ and true as $1$. -/
def fieldTable {admitted : Admitted} (bits : BitTable admitted) :
    Fin (2 ^ admitted.logT) → Fin 256 → F128 :=
  fun cycle column => Tables.ofBool (bits cycle column)

/-- Oracle access to the witness table. A query is a column point in $\mathbb{F}_{2^{128}}^8$
(the 256 columns) and a cycle point in $\mathbb{F}_{2^{128}}^t$. The answer is the multilinear
extension of the table at the concatenated point, column coordinates first. -/
@[reducible]
def bitsInterface (admitted : Admitted) : OracleInterface (BitTable admitted) where
  Query := (Fin 8 → F128) × (Fin admitted.logT → F128)
  spec := ((Fin 8 → F128) × (Fin admitted.logT → F128)) →ₒ F128
  answer bits query := CompPoly.CMlPolynomialEval.eval
    (Vector.ofFn fun index : Fin (2 ^ (8 + admitted.logT)) =>
      let vertex := finFunctionFinEquiv.symm index
      fieldTable bits (BooleanTable.index (BooleanTable.high (m := 8) vertex))
        (BooleanTable.index (BooleanTable.low (m := 8) (n := admitted.logT) vertex)))
    (Vector.ofFn (Fin.append query.1 query.2))

/-- **The Bits oracle answers with the multilinear extension of the witness table.** The answer
to the query `(columnPoint, cyclePoint)` is the multilinear extension of `fieldTable bits` at the
point `Fin.append columnPoint cyclePoint`. Its first eight coordinates index the column and its
last $t$ coordinates index the cycle, each least significant bit first. -/
theorem bits_answer (admitted : Admitted) (bits : BitTable admitted) (columnPoint : Fin 8 → F128)
    (cyclePoint : Fin admitted.logT → F128) :
    (bitsInterface admitted).answer bits (columnPoint, cyclePoint) =
      MvPolynomial.eval (Fin.append columnPoint cyclePoint)
        (MvPolynomial.MLE (BooleanTable.ofTwo 8 admitted.logT
          (fun column cycle => fieldTable bits cycle column)).eval) :=
  CompPoly.CMlPolynomialEval.eval_eq_MvPolynomial_MLE
    (BooleanTable.ofTwo 8 admitted.logT (fun column cycle => fieldTable bits cycle column)).eval
    (Fin.append columnPoint cyclePoint)

/-- **The Bits oracle at a Boolean vertex.** Query the oracle at a vertex $v$ of the Boolean cube
in $8 + t$ variables, read as field elements. The answer is the bit of `bits` read as a field
element, at the column with index given by the first eight coordinates of $v$ and the cycle with
index given by the last $t$ coordinates, each least significant bit first. -/
theorem bits_answer_boolean (admitted : Admitted) (bits : BitTable admitted)
    (vertex : Fin (8 + admitted.logT) → Fin 2) :
    (bitsInterface admitted).answer bits
        ((fun j => ((vertex (Fin.castAdd admitted.logT j) : ℕ) : F128)),
         (fun i => ((vertex (Fin.natAdd 8 i) : ℕ) : F128))) =
      fieldTable bits (BooleanTable.index (BooleanTable.high (m := 8) vertex))
        (BooleanTable.index (BooleanTable.low (m := 8) (n := admitted.logT) vertex)) := by
  erw [bits_answer, Fin.append_castAdd_natAdd (f := fun i => ((vertex i : ℕ) : F128)),
    MvPolynomial.MLE_eval_zeroOne]
  rfl

/-- The witness table as an oracle: the prover attaches the table, and the verifier may query
its multilinear extension through `bitsInterface`. -/
@[reducible]
def bitsOracle (admitted : Admitted) : OracleBundle :=
  OracleBundle.of (BitTable admitted) (bitsInterface admitted)

end BinaryJoltQed.Piop
