import BinaryJoltQed.Machine
import BinaryJoltQed.Piop.Integer.Defs.Carriers
import BinaryJoltQed.Piop.Integer.Defs.Multilinear

/-!
# Integer equations of the M records and their claims modulo a prime

The integer argument proves that every M record satisfies the integer equations of its opcode
class. A record's equations have the form $A \cdot B = C$, where $A$, $B$, $C$ are affine forms in
the committed bits with integer coefficients (`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape`).
The protocol checks the equations modulo a prime $q$; the bound $|A B - C| < 2^D$ on every residual
turns a check modulo $q$ into an integer fact, either because $2^D \le q$ (a fixed prime) or because
a random prime of the interval divides a nonzero residual only rarely (a sampled prime).

## Main definitions

* `FormSide`, `AffineForm`, `IntegerSystem`: the left, right and output forms of each equation of
  each record slot.
* `IntegerSystem.residual`, `IntegerEquationsHold`, `ModularEquationsHold`: the residual
  $A B - C$ and the two languages, over $\mathbb{Z}$ and modulo $q$.
* `primeFactorCap`: the largest $k$ with $L^k < 2^D$, the most prime factors at least $L$ that a
  nonzero residual can have.
* `IntegerSystem.formAt`, `constraintAt`, `formConstantAt`, `queryWeight`, `bitTable`: the
  multilinear extensions modulo $q$ that the verifier's checks use.

## Main statements

This file states no theorems. The statements about these definitions are in
`Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators

/-- The three sides of an integer equation $A \cdot B = C$, in the order of the claim words
(`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::Side`, `Left = 0`, `Right = 1`,
`Output = 2`). -/
inductive FormSide
  | left
  | right
  | output
  deriving DecidableEq

/-- The three sides, listed. -/
instance : Fintype FormSide :=
  ⟨{.left, .right, .output}, fun side => by cases side <;> simp⟩

/-- The position of a side among the three claim words of an equation slot. -/
def FormSide.index : FormSide → Fin 3
  | .left => 0
  | .right => 1
  | .output => 2

/-- An affine form in bits indexed by `Bit`: an integer constant plus an integer coefficient for
each bit. -/
structure AffineForm (Bit : Type) where
  /-- The constant term. -/
  constant : ℤ
  /-- The coefficient of each bit. -/
  coefficient : Bit → ℤ

/-- The value of an affine form on a bit assignment, each bit read as $0$ or $1$. -/
def AffineForm.eval {Bit : Type} [Fintype Bit] (form : AffineForm Bit) (bits : Bit → Bool) : ℤ :=
  form.constant + ∑ bit, form.coefficient bit * (if bits bit then 1 else 0)

/-- **The integer equations of the M records.** There are $2^m$ record slots (`logRecords`
$= m$) and $2^n$ committed bits (`logBits` $= n$). Each slot has `equationCount` $= E$ equation
slots, $E \in \{1, 2, 4\}$, and equation $e$ of slot $i$ is
$A_{e,i} \cdot B_{e,i} = C_{e,i}$ for the affine forms `form e left i`, `form e right i` and
`form e output i` in the bits. Unused equation slots and unused record slots have zero forms.
Every residual is below $2^D$ in absolute value (`logBound` $= D$) for every bit assignment.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::verify`,
`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::class` -/
structure IntegerSystem where
  /-- The base-two logarithm $m$ of the number of record slots. -/
  logRecords : ℕ
  /-- The base-two logarithm $n$ of the number of committed bits. -/
  logBits : ℕ
  /-- The number $E$ of equation slots per record. -/
  equationCount : ℕ
  equationCount_pos : 0 < equationCount
  /-- The affine forms of each side of each equation of each record slot. -/
  form : Fin equationCount → FormSide → Fin (2 ^ logRecords) → AffineForm (Fin (2 ^ logBits))
  /-- The integer bound $D$ on every residual. -/
  logBound : ℕ
  /-- Every Boolean vector satisfies the bound, including one with inconsistent views. -/
  residual_lt : ∀ (bits : Fin (2 ^ logBits) → Bool) (equation : Fin equationCount)
    (record : Fin (2 ^ logRecords)),
    |(form equation .left record).eval bits * (form equation .right record).eval bits -
      (form equation .output record).eval bits| < 2 ^ logBound

namespace IntegerSystem

variable (system : IntegerSystem)

/-- An assignment of the committed bits. -/
abbrev Bits := Fin (2 ^ system.logBits) → Bool

/-- The residual $A_{e,i} B_{e,i} - C_{e,i}$ of equation `equation` of record slot `record`. -/
def residual (bits : system.Bits) (equation : Fin system.equationCount)
    (record : Fin (2 ^ system.logRecords)) : ℤ :=
  (system.form equation .left record).eval bits * (system.form equation .right record).eval bits -
    (system.form equation .output record).eval bits

/-- The bits as residues modulo `prime`, false as $0$ and true as $1$. -/
def bitTable (prime : ℕ) (bits : system.Bits) : Fin (2 ^ system.logBits) → ZMod prime :=
  fun bit => if bits bit then 1 else 0

/-- The multilinear extension over the record slots of one side of one equation, modulo
`prime`, at the record point $\rho$: $\tilde A_e(\rho) = \sum_i \mathrm{eq}(\rho, i) A_{e,i}$. -/
def formAt (prime : ℕ) (bits : system.Bits) (equation : Fin system.equationCount)
    (side : FormSide) (point : Fin system.logRecords → ZMod prime) : ZMod prime :=
  multilinearAt point fun record => ((system.form equation side record).eval bits : ZMod prime)

/-- The batched constraint at the record point $\rho$ with the equation weights $\eta$:
$G(\rho) = \sum_e \eta_e (\tilde A_e(\rho) \tilde B_e(\rho) - \tilde C_e(\rho))$. It vanishes on
the Boolean cube when the equations hold modulo `prime`. -/
def constraintAt (prime : ℕ) (bits : system.Bits)
    (equationWeight : Fin system.equationCount → ZMod prime)
    (point : Fin system.logRecords → ZMod prime) : ZMod prime :=
  ∑ equation, equationWeight equation *
    (system.formAt prime bits equation .left point * system.formAt prime bits equation .right point
      - system.formAt prime bits equation .output point)

/-- The multilinear extension over the record slots of the constant of one side of one equation,
modulo `prime`, at the record point $\rho$.
-- NOTE: the note and Rust subtract the constants per block of record slots
-- (`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::block_constant`); this
-- definition is the same sum over slots, with one constant per slot. -/
def formConstantAt (prime : ℕ) (equation : Fin system.equationCount) (side : FormSide)
    (point : Fin system.logRecords → ZMod prime) : ZMod prime :=
  multilinearAt point fun record => ((system.form equation side record).constant : ZMod prime)

/-- The position of the claim word of side `side` of equation `equation` among the $3E$ claim
words: $3e + \text{side}$. -/
def claimIndex (equation : Fin system.equationCount) (side : FormSide) :
    Fin (3 * system.equationCount) :=
  ⟨3 * equation + side.index, by
    have hEquation := equation.isLt
    have hSide := side.index.isLt
    omega⟩

/-- The weight of bit $s$ in the batched bit query, modulo `prime`: with the record point $\rho$
and the claim weights $\lambda$,
$W(s) = \sum_{e, \text{side}} \lambda_{3e+\text{side}} \sum_i \mathrm{eq}(\rho, i) \,
\mathrm{coeff}_{e,\text{side},i}(s)$, so that
$\sum_{e,\text{side}} \lambda (\tilde A - \mathrm{const}) = \sum_s W(s) x_s$.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::coefficient_at` -/
def queryWeight (prime : ℕ) (point : Fin system.logRecords → ZMod prime)
    (claimWeight : Fin (3 * system.equationCount) → ZMod prime) (bit : Fin (2 ^ system.logBits)) :
    ZMod prime :=
  ∑ equation, ∑ side, claimWeight (system.claimIndex equation side) *
    multilinearAt point fun record => ((system.form equation side record).coefficient bit : ZMod prime)

end IntegerSystem

/-- **The integer language.** Every equation of every record slot holds over $\mathbb{Z}$. -/
def IntegerEquationsHold (system : IntegerSystem) (bits : system.Bits) : Prop :=
  ∀ equation record, system.residual bits equation record = 0

/-- **The modular language.** Every equation of every record slot holds modulo `prime`. -/
def ModularEquationsHold (system : IntegerSystem) (prime : ℕ) (bits : system.Bits) : Prop :=
  ∀ equation record, (system.residual bits equation record : ZMod prime) = 0

/-- The largest $k \le D$ with $L^k < 2^D$. A nonzero integer below $2^D$ in absolute value has at
most $k$ prime factors at least $L$, counted with multiplicity (spec section 9.1). -/
def primeFactorCap (low logBound : ℕ) : ℕ :=
  Nat.findGreatest (fun k => low ^ k < 2 ^ logBound) logBound

end BinaryJoltQed.Piop.Integer
