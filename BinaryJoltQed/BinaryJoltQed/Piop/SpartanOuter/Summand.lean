import BinaryJoltQed.Piop.WitnessOracle
import BinaryJoltQed.Verifier.Stages.SpartanOuter

/-!
# The summand of Spartan's outer Sum-check

Each machine cycle has 64 constraint rows. Routing computes 448 inputs per cycle from
the witness bits and public program rows. For row $i$ at cycle $j$, the zero-check tests
whether the routed residual $A[i,j] B[i,j] + C[i,j]$ vanishes in $\mathbb{F}_{2^{128}}$.
The connection to the machine predicate `Lane.Holds` is proved in `Relation.lean`.

This file builds the Sum-check summand $\tilde A \tilde B + \tilde C$, where $\tilde A$,
$\tilde B$, $\tilde C$ are the multilinear extensions of the three factor tables in $6+t$
variables: six row coordinates, then $t$ cycle coordinates, each group least significant bit
first. Sum-check fixes the variables in this order.

## Main definitions

* `routedInputs`: the 448 routed inputs of the constraint rows at every cycle.
* `FixedCoordinates`: the Sum-check challenges drawn so far.
* `constraintResidual`: the summand $\tilde A \tilde B + \tilde C$ with the first coordinates
  fixed.
* `constraintSummand`: the summand as an ArkLib Sum-check summand of degree two.
* `initialStatement`: the summand's statement before any coordinate is fixed.
* `factorValuesAt`, `factorTripleAt`: the three factor values at a point.
* `TerminalClaimIff`: the final weighted claim in terms of the three factor values.

## Main results

* `terminal_claim_iff`: with every coordinate fixed, the weighted Sum-check claim holds exactly
  when the claimed sum is the weight times $A B + C$ of the three factor values.

## References

* `docs/book/src/protocol/piop.md`, section "Constraint rows": the zero-check
  $0 = \sum_{i < 64,\, j < T} \mathrm{eq}(\tau, (i, j)) (A[i, j] B'[i, j] + C''[i, j])$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.SpartanOuter

open CPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The 448 inputs of the constraint rows at each cycle, routed from the witness table.
The chunk widths, the lowest memory address and the public program rows of `admitted` fix the
routing.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` -/
def routedInputs (admitted : Admitted) (bits : BitTable admitted) :
    Fin 448 → Fin (2 ^ admitted.logT) → F128 :=
  Tables.routedWitness admitted.widths (fieldTable bits) admitted.pub
    (Routes.laneRoute admitted.widths admitted.lowestAddress.toBitVec.toNat)

/-- The Sum-check challenges drawn so far, in draw order, when `remaining` variables are still
free. Fixed and free variables together number $6+t$. -/
abbrev FixedCoordinates (admitted : Admitted) (remaining : ℕ) :=
  {challenges : List F128 // challenges.length + remaining = 6 + admitted.logT}

/-- The equality test on field elements derived from decidable equality. Polynomial arithmetic
uses an equality test on coefficients. ArkLib's Sum-check laws, such as the one for fixing a
variable, use the test derived from decidable equality, while CompPoly also gives
`ConcreteBF128Ghash` its own test. `constraintResidual` uses the former, so that its arithmetic is
the arithmetic of ArkLib's summand laws. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- The multilinear extension of one factor table (64 rows by $2^t$ cycles) with its first
coordinates fixed to the challenges in `fixed`, as a polynomial in the `remaining` free
variables. -/
def restrictedFactor {admitted : Admitted} {remaining : ℕ}
    (fixed : FixedCoordinates admitted remaining)
    (factor : Fin 64 → Fin (2 ^ admitted.logT) → F128) : CMvPolynomial remaining F128 :=
  Spartan.restrictTable (fun index => SpartanOuter.rowCycleCube (logT := admitted.logT)
    factor (finFunctionFinEquiv.symm index)) fixed.val remaining fixed.property

/-- The summand $\tilde A \tilde B + \tilde C$ of the constraint rows with its first coordinates
fixed to the challenges in `fixed`. We interpolate each factor separately and form
$\tilde A\tilde B+\tilde C$. Its degree in each free variable is at most two. It can differ
away from the cube from the multilinear extension of the residual. The factors $B$ and $C$
combine several constraint terms into one field element with powers of the encoding parameter
$\theta = X$, the class of the polynomial variable in the GHASH field (`Encoding.theta`).

This is the part $A B' + C''$ of the zero-check in `docs/book/src/protocol/piop.md`,
section "Constraint rows", without the equality factor. Here $B$ and $C$ denote
the paper's packed factors $B'$ and $C''$.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic::output_expression` -/
def constraintResidual (admitted : Admitted) (bits : BitTable admitted) {remaining : ℕ}
    (fixed : FixedCoordinates admitted remaining) : CMvPolynomial remaining F128 :=
  let witness := routedInputs admitted bits
  restrictedFactor fixed (Tables.laneA witness) *
    restrictedFactor fixed (Tables.laneB Encoding.theta witness) +
    restrictedFactor fixed (Tables.laneC Encoding.theta witness)

/-- Each remaining variable has degree at most two because each factor is multilinear.
The index selects one of the remaining row or cycle variables. -/
private theorem constraintResidual_degreeOf_le (admitted : Admitted) (bits : BitTable admitted)
    {remaining : ℕ} (fixed : FixedCoordinates admitted remaining) (index : Fin remaining) :
    (constraintResidual admitted bits fixed).degreeOf index ≤ 2 := by
  dsimp only [constraintResidual, restrictedFactor]
  refine (degreeOf_add_le index _ _).trans (max_le ?_ ?_)
  · exact (degreeOf_mul_le index _ _).trans
      (Nat.add_le_add (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index)
        (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index))
  · exact (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index).trans one_le_two

/-- Substituting the next challenge into the first free variable appends that challenge
to the fixed coordinates. A free variable is required for this substitution. -/
private theorem partialEvalFirst_constraintResidual (admitted : Admitted) (bits : BitTable admitted)
    {remaining : ℕ} (fixed : FixedCoordinates admitted (remaining + 1)) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (constraintResidual admitted bits fixed) =
      constraintResidual admitted bits (remaining := remaining)
        ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩ := by
  simp only [constraintResidual, restrictedFactor, CMvPolynomial.partialEvalFirst_add,
    CMvPolynomial.partialEvalFirst_mul, Spartan.partialEvalFirst_restrictTable]

/-- `constraintResidual` as an ArkLib Sum-check summand of degree two. Its statement with $k$
variables left is the list of challenges fixed so far (`FixedCoordinates`), and fixing a variable
appends the challenge. Its oracle is the witness table at every round, unchanged.

The verifier runs Sum-check on the identity in `docs/book/src/protocol/piop.md`, section
"Constraint rows". The target is
the zero-check $0 = \sum_{i < 64,\, j < T} \mathrm{eq}(\tau, (i, j)) (A[i, j] B'[i, j] + C''[i, j])$.
In it, this summand is the part $A B' + C''$, and `eqWeighted` supplies the equality factor
$\mathrm{eq}(\tau, (i, j))$. The Rust verifier also draws a batching coefficient $\beta$, which the
paper omits because the batch has one member. Sum-check ends at a point $r$, the concatenation
$(\rho_1, r_1)$ of the paper's row point $\rho_1$ and cycle point $r_1$. -/
def constraintSummand (admitted : Admitted) : Summand F128 2 where
  Stmt := FixedCoordinates admitted
  Oracle _ := bitsOracle admitted
  poly fixed bits := ⟨constraintResidual admitted bits fixed,
    constraintResidual_degreeOf_le admitted bits fixed⟩
  fixStmt challenge fixed := ⟨fixed.val ++ [challenge],
    Spartan.length_append_singleton_add _ _ fixed.property⟩
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed bits :=
    (partialEvalFirst_constraintResidual admitted bits fixed challenge).symm

/-- The statement of `constraintSummand` before the first round: no coordinate is fixed, and all
$6+t$ row and cycle variables are free. -/
def initialStatement (admitted : Admitted) :
    (constraintSummand admitted).Stmt (6 + admitted.logT) :=
  ⟨[], Nat.zero_add _⟩

/-- The true values of the factors $\tilde A$, $\tilde B$, $\tilde C$ at a point with every
coordinate fixed, computed from the witness table.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterOutputClaims` -/
def factorValuesAt (admitted : Admitted) (point : (constraintSummand admitted).Stmt 0)
    (bits : (bitsOracle admitted).Data) : Verifier.Stages.SpartanOuter.Values :=
  let witness := routedInputs admitted bits
  ⟨(restrictedFactor point (Tables.laneA witness)).eval Fin.elim0,
    (restrictedFactor point (Tables.laneB Encoding.theta witness)).eval Fin.elim0,
    (restrictedFactor point (Tables.laneC Encoding.theta witness)).eval Fin.elim0⟩

/-- The three factor values $(A, B, C)$ as a triple, in the order the prover sends them.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterOutputClaims` -/
def factorTriple (values : Verifier.Stages.SpartanOuter.Values) : F128 × F128 × F128 :=
  (values.az, values.bz, values.cz)

/-- The true values of $\tilde A$, $\tilde B$, $\tilde C$ at a point with every coordinate
fixed, computed from the witness table, as a triple (`factorValuesAt`). These are the honest
prover's last messages. -/
def factorTripleAt (admitted : Admitted) (point : FixedCoordinates admitted 0)
    (bits : BitTable admitted) : F128 × F128 × F128 :=
  factorTriple (factorValuesAt admitted point bits)

/-- With every coordinate fixed, the weighted claim about `constraintSummand` holds exactly when
the claimed sum $s$ equals $w (A B + C)$ for the weight $w$ and the true factor values $A$, $B$, $C$
at the point (`factorValuesAt`). The weight $w$ collects the batching coefficient and the equality
polynomial at the challenges. `emptyPoint` is the equality point with no coordinates left. -/
def TerminalClaimIff (admitted : Admitted) : Prop :=
  ∀ (claimedSum : F128) (point : (constraintSummand admitted).Stmt 0) (weight : F128)
      (emptyPoint : Fin 0 → F128) (bits : (bitsOracle admitted).Data),
    ((claimedSum, (point, weight, emptyPoint)), bits) ∈
      (constraintSummand admitted).eqWeighted.language ![0, 1] 0 ↔
    weight * ((factorValuesAt admitted point bits).az * (factorValuesAt admitted point bits).bz +
      (factorValuesAt admitted point bits).cz) = claimedSum

/-- With every coordinate fixed, the weighted claim about `constraintSummand` holds exactly when
the claimed sum is the weight times $A B + C$ of the three true factor values. -/
theorem terminal_claim_iff (admitted : Admitted) : TerminalClaimIff admitted := by
  intro claimedSum point weight empty bits
  refine ((constraintSummand admitted).mem_eqWeighted_language ![0, 1]
    claimedSum point weight empty bits).trans ?_
  rw [Fintype.sum_unique, Finset.univ_eq_empty, Finset.prod_empty, one_mul]
  have hEmptyPoint : (![0, 1] : Fin 2 → F128) ∘ (default : Fin 0 → Fin 2) = Fin.elim0 :=
    Subsingleton.elim _ _
  change weight * (constraintResidual admitted bits point).eval
    ((![0, 1] : Fin 2 → F128) ∘ (default : Fin 0 → Fin 2)) = claimedSum ↔ _
  rw [hEmptyPoint]
  dsimp only [constraintResidual]
  rw [CMvPolynomial.eval_add, CMvPolynomial.eval_mul]
  rfl

end BinaryJoltQed.Piop.SpartanOuter
