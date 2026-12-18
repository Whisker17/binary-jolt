import BinaryJoltQed.Piop.SpartanOuter.Summand
import BinaryJoltQed.Protocol.Correspondence.SpartanRouting

/-!
# From the zero-check of Spartan's outer Sum-check to the machine constraints

The input claim of Spartan's outer Sum-check is a zero-check: the residual $A B + C$ vanishes at
every Boolean point of the $6+t$ row and cycle coordinates. This file relates that claim to the
machine model of the constraint rows in `BinaryJoltQed.Protocol`.

When the public data agree, the input language is exactly vanishing of the routed residual.
To derive the machine constraints and routing, the protocol fixes $\theta=X$, the Boolean
oracle table gives bit-valued entries, and admission supplies stored source rows.
The remaining obligation is to establish that each restored indicator chunk selects
exactly one digit at every cycle.

## Main definitions

* `ResidualVanishes`: the machine model's residual of the constraint rows is zero at every
  Boolean point.
* `ZeroCheckIffResidualVanishes`: the input language of `spartanOuter` is `ResidualVanishes`.
* `ConstraintRowsAndRoutingOfResidualVanishes`: vanishing of the residual gives the constraint
  rows and the routing.

## Main results

* `zero_check_iff_residual_vanishes`: the input language of `spartanOuter` is the vanishing of
  the machine model's residual for the same witness and public data.
* `constraint_rows_and_routing_of_residual_vanishes`: given the four routing premises,
  a vanishing residual implies that every constraint row holds and every routed input matches
  the witness.
-/

namespace BinaryJoltQed.Piop.SpartanOuter

open CPoly BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.SpartanOuter

attribute [local instance] fieldComparison lawfulFieldComparison

/-- In the machine model, the residual $A B + C$ of the witness table `table` is zero for each of
the 64 constraint rows at every cycle, that is, at every Boolean point of the six row and $t$
cycle coordinates. The evaluation context `context` supplies the trace length, the routing data
and the encoding parameter $\theta$. -/
def ResidualVanishes (context : EvalContext F128)
    (table : Fin (2 ^ context.logT) → Fin 256 → F128) : Prop :=
  ∀ vertex, laneResidualCube context table vertex = 0

/-- At a Boolean vertex, an unrestricted factor evaluates to the corresponding table entry.
The first six bits select a row and the remaining bits select a cycle. -/
private theorem factor_at_vertex (admitted : Admitted)
    (factor : Fin 64 → Fin (2 ^ admitted.logT) → F128)
    (vertex : Fin (6 + admitted.logT) → Fin 2) :
    (restrictedFactor (admitted := admitted) (remaining := 6 + admitted.logT)
      ⟨[], Nat.zero_add _⟩ factor).eval (fun index => ((vertex index : ℕ) : F128)) =
      rowCycleCube (logT := admitted.logT) factor vertex := by
  rw [restrictedFactor, Spartan.eval_restrictTable_boolean, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean, Equiv.symm_apply_apply]

/-- The initial zero-check tests the unweighted residual at exactly the Boolean vertices.
The witness oracle determines the three factor tables before any challenges are chosen. -/
private theorem zero_check_iff_cube (admitted : Admitted) (bits : BitTable admitted) :
    (initialStatement admitted, bits) ∈
        (constraintSummand admitted).zeroCheckLanguage (6 + admitted.logT) ↔
      ∀ vertex, rowCycleCube (logT := admitted.logT)
        (Tables.laneResidual Encoding.theta (routedInputs admitted bits)) vertex = 0 := by
  refine forall_congr' fun vertex => ?_
  have hGrid : (![0, 1] : Fin 2 → F128) ∘ vertex =
      fun index => ((vertex index : ℕ) : F128) := by
    funext index
    change (![0, 1] : Fin 2 → F128) (vertex index) = _
    generalize vertex index = bit
    fin_cases bit <;> simp
  change (constraintResidual admitted bits (remaining := 6 + admitted.logT)
    ⟨[], Nat.zero_add _⟩).eval ((![0, 1] : Fin 2 → F128) ∘ vertex) = 0 ↔ _
  rw [hGrid]
  dsimp only [constraintResidual]
  rw [CMvPolynomial.eval_add, CMvPolynomial.eval_mul, factor_at_vertex,
    factor_at_vertex, factor_at_vertex]
  rfl

/-- A witness table is in the input language of `spartanOuter` (the zero-check of
`constraintSummand`) exactly when the machine model's residual of the same table vanishes
(`ResidualVanishes`). The premises say that the evaluation context `context` and the admitted
configuration `admitted` agree on the public data, and each is needed:
* the trace lengths agree (`hLength`), which identifies the cycle indices of the two tables;
* the chunk widths, the lowest memory address and the public program rows agree, so both sides
  route the same witness bits to the constraint inputs. The rows are compared with `HEq` because
  their type depends on the widths;
* the context's encoding parameter is $\theta = X$, the value that `constraintSummand` uses. -/
def ZeroCheckIffResidualVanishes : Prop :=
  ∀ (admitted : Admitted) (context : EvalContext F128)
      (hLength : context.logT = admitted.logT), context.widths = admitted.widths →
    context.lowestAddress = admitted.lowestAddress.toBitVec → HEq context.pub admitted.pub →
    context.θ = Encoding.theta →
    ∀ bits : BitTable admitted,
      (initialStatement admitted, bits) ∈
          (constraintSummand admitted).zeroCheckLanguage (6 + admitted.logT) ↔
        ResidualVanishes context (fun cycle =>
          fieldTable bits (Fin.cast (congrArg (2 ^ ·) hLength) cycle))

/-- When the public data agree, the input language of `spartanOuter` is the vanishing of the machine
model's residual for the same witness table. -/
theorem zero_check_iff_residual_vanishes : ZeroCheckIffResidualVanishes := by
  intro admitted context hLength hWidths hAddress hRows hEncoding bits
  rw [zero_check_iff_cube]
  cases context
  dsimp only at hLength hWidths hAddress hRows hEncoding ⊢
  subst hLength
  subst hWidths
  subst hAddress
  subst hEncoding
  cases eq_of_heq hRows
  rfl

/-- If the residual of a witness table vanishes, every constraint row holds at every cycle
(`LaneRowsHold`) and every routed input equals the witness input it should
(`RoutedWitnessMatches`). Each premise is needed, and none is checked by `spartanOuter` itself:
* $\theta = X$: the factors $B$ and $C$ pack several constraint terms with powers of $\theta$,
  and this value of $\theta$ separates the terms again;
* every table entry is $0$ or $1$ (`BitsBoolean`), as it is for `fieldTable bits` because
  each entry of `bits` has type `Bool`,
* each chunk of indicator columns selects exactly one digit at every cycle (`ChunksOneHot`),
  which a later stage checks;
* the public program has a stored source row at each valid bytecode index
  (`Run.SourceRows`), so the routing reads the right row. -/
def ConstraintRowsAndRoutingOfResidualVanishes : Prop :=
  ∀ (context : EvalContext F128) (table : Fin (2 ^ context.logT) → Fin 256 → F128),
    context.θ = Encoding.theta → BitsBoolean table →
    ChunksOneHot context.widths table → Run.SourceRows context.lowestAddress context.pub →
    ResidualVanishes context table →
    LaneRowsHold context.widths table context.pub context.lowestAddress ∧
      RoutedWitnessMatches context.widths table context.pub context.lowestAddress

/-- If the residual vanishes, the constraint rows hold and the routing matches the witness, given
$\theta = X$, a bit-valued table, one-hot chunks and stored source rows. -/
theorem constraint_rows_and_routing_of_residual_vanishes :
    ConstraintRowsAndRoutingOfResidualVanishes := by
  intro context table hEncoding hBoolean hSelections hSourceRows hResidual
  apply laneRowsHold_and_routedWitnessMatches_of_sum_eq_zero context table hEncoding
    hBoolean hSelections hSourceRows
  intro equalityPoint
  rw [sum_summand_eq_eval_MLE, (MvPolynomial.MLE_eq_zero_iff _).mpr hResidual,
    _root_.map_zero]

end BinaryJoltQed.Piop.SpartanOuter
