import BinaryJoltQed.Piop.Integer.Bridge.Defs.Gather
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Members

/-!
# The joint family member of the final cycle reduction

Under mask 3, when some family record is live, the final cycle reduction hosts one more member:
the *joint family member*. It batches the tensor claims that the families, the port straddles,
Keccak and the big-integer records leave over the committed table (`TensorClaim`), in the global
order of `FamilyClaims::ordered`. After the native coefficients, the verifier draws one
coefficient $\gamma_i$ per tensor claim, in claim order. The member's claim is
$\sum_i \gamma_i v_i$, and its summand is
$$\sum_z \Omega(x, z)\, \mathrm{Bits}(x, z), \qquad \Omega = \sum_i \gamma_i\, \hat\omega_i,$$
over the committed columns $z$, of degree 2 in each of the $t$ cycle variables.

Its terminal has two forms (`Closure`):
* without growth, $\Omega$ vanishes off the trace sheets and the terminal is
  $\sum_y \Omega(r_6, y)\, C_y$ over the trace columns (`familyTerm`); the host checks it with the
  native terms;
* under growth, the verifier cannot evaluate the growth sheets from $C$; the member defers, and
  the host's residual, with the member's weight and the point $r_6$, goes to `open.columns`.

Under growth the batch attaches the tensor claims and their coefficients as public data
(`FamilyContext`) for the deferring member. Without growth the batch places the checked member
after the four native claims. In both cases the family coefficient follows the four native
coefficients and the rounds have the same degrees.

## Main definitions

* `TensorClaim`: one tensor claim over the committed table.
* `familyInput`, `familyPolynomial`, `familyTerm`, `familyGrowthValue`: the member's claim,
  summand, trace terminal and value under growth.
* `FamilyContext`, `familyShape`, `familyMember`: the member as a hosted member that defers.

## Main statements

None.

## References

* `docs/executable-layer/mask3-events.md`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Hosted
open Integer.Bridge (boundedPolynomial degreeOf_boundedPolynomial_le)
open BinaryJoltQed.Protocol (EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- **A tensor claim** over the committed table: the cell weights $\hat\omega(j, z)$ at every
cycle $j$ and committed column $z$, and the claimed value
$\sum_j \sum_z \hat\omega(j, z)\, \mathrm{Bits}(j, z)$. The weight of a claim is the sum of its
linear reads, each zero off its placement rectangle and on omitted columns.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorClaim`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorClaim::lifted_at_cell` -/
structure TensorClaim (view : TableView admitted O) where
  /-- The cell weight $\hat\omega(j, z)$. -/
  weight : Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128
  /-- The claimed value $v$. -/
  value : F128

/-- The member's input claim $\sum_i \gamma_i v_i$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::input_claim` -/
def familyInput {view : TableView admitted O} {count : ℕ} (claims : Fin count → TensorClaim view)
    (γ : Fin count → F128) : F128 :=
  ∑ i, γ i * (claims i).value

/-- **The member's summand** over the committed table read from `data`:
$\sum_i \gamma_i \sum_z \hat\omega_i(x, z)\, \mathrm{Bits}(x, z)$, with both factors the
multilinear extensions in the cycle variables $x$. -/
def familyPolynomial (view : TableView admitted O) {count : ℕ}
    (claims : Fin count → TensorClaim view) (γ : Fin count → F128) (data : O.Data) :
    MvPolynomial (Fin admitted.logT) F128 :=
  ∑ i, MvPolynomial.C (γ i) * ∑ z : Fin (256 * 2 ^ view.logCommittedSheets),
    cycleMle (fun j => (claims i).weight j z) * cycleMle (fun j => view.cells data j z)

/-- **The member's trace terminal** at the final point $r_6$ from the trace column values $C$:
$\sum_y \Omega(r_6, y)\, C_y$ over the trace columns. It is the member's summand at $r_6$ when the
table does not grow.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::trace_terminal` -/
def familyTerm (view : TableView admitted O) {count : ℕ} (claims : Fin count → TensorClaim view)
    (γ : Fin count → F128) (r : Fin admitted.logT → F128) (C : Fin view.traceColumns → F128) :
    F128 :=
  ∑ i, γ i * ∑ y : Fin view.traceColumns,
    EvalContext.mleAt r (fun j => (claims i).weight j (view.traceColumn y)) * C y

/-- **The member's value under growth** at the final point $r_6$:
$\sum_z \Omega(r_6, z)\, \mathrm{Bits}(r_6, z)$ over all committed columns, growth sheets included.
The residual of the host is the member's weight times this value; `open.columns` proves it.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::Closure` -/
def familyGrowthValue (view : TableView admitted O) {count : ℕ}
    (claims : Fin count → TensorClaim view) (γ : Fin count → F128) (r : Fin admitted.logT → F128)
    (data : O.Data) : F128 :=
  ∑ i, γ i * ∑ z : Fin (256 * 2 ^ view.logCommittedSheets),
    EvalContext.mleAt r (fun j => (claims i).weight j z) * committedValuesAt view r data z

/-- The public data that the joint member reads: its `count` tensor claims and their
coefficients $\gamma$. -/
abbrev FamilyContext (view : TableView admitted O) (count : ℕ) : Type :=
  (Fin count → TensorClaim view) × (Fin count → F128)

/-- The oracles of the host: the batch's oracles `O` with the family context attached. -/
abbrev HostOracle (view : TableView admitted O) (count : ℕ) : OracleBundle :=
  O.sum (contextBundle (FamilyContext view count))

/-- The deferring family member runs on all cycle rounds at degree two and sends no outputs.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::HostedFamily` -/
def familyShape (admitted : Admitted) : MemberShape where
  windowLength := admitted.logT
  degrees _ := 2
  degrees_pos _ := by decide
  outputCount := 0
  defers := true

/-- **The joint family member under growth**, as a hosted member of the batch. Its window is
all $t$ cycle rounds, each of degree 2 (`FAMILY_DEGREE`). Its summand is `familyPolynomial`, read
from the committed table and the family context. It sends no output claims, and it defers: the
host's residual carries its claim to `open.columns`, so the host never reads its expected final
claim, which is therefore zero here.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::HostedFamily`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::defers_columns` -/
def familyMember (view : TableView admitted O) (count : ℕ) :
    HostedMember (HostOracle view count) (familyShape admitted) where
  summand data := boundedPolynomial 2 (familyPolynomial view data.2.1 data.2.2 data.1)
  degreeOf_summand_le _ round := degreeOf_boundedPolynomial_le 2 _ round
  outputs _ _ := Fin.elim0
  expectedFinalClaim _ := 0

end BinaryJoltQed.Piop.Reduce.Cycles
