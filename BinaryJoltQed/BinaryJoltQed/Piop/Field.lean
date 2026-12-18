import CompPoly.Fields.Binary.BF128Ghash.Impl
import Mathlib.Data.BitVec
import VCVio.OracleComp.Constructions.SampleableType.Basic

/-!
# Uniform challenges in the GHASH field

The verifier draws its challenges from the *GHASH field*
$\mathbb{F}_{2^{128}} = \mathbb{F}_2[X]/(X^{128} + X^7 + X^2 + X + 1)$, the field of the
GHASH hash in AES-GCM. CompPoly implements it as `ConcreteBF128Ghash`, and the verifier calls it
`F128`. This file makes the field finite, gives it a uniform sampler, and computes its size, the
$q$ in the denominator of every soundness error.

## Main definitions

* `fieldEnumeration`: the GHASH field is finite.
* `uniformFieldChallenge`: the uniform distribution on the GHASH field.
* `FieldCardEqTwoPow128`: the statement that the GHASH field has $2^{128}$ elements.

## Main results

* `field_card_eq_two_pow_128`: the GHASH field has $2^{128}$ elements.
-/

namespace BinaryJoltQed.Piop

open BF128Ghash

/-- The GHASH field is finite. The instance comes from CompPoly's proof that the field is finite
and fixes no particular order on the elements. Only the number of elements enters the soundness
errors, and `field_card_eq_two_pow_128` computes it. -/
noncomputable instance fieldEnumeration : Fintype ConcreteBF128Ghash :=
  Fintype.ofFinite _

/-- The uniform distribution on the GHASH field, used for every scalar verifier challenge.
Every `SampleableType` instance carries a proof that its sampler outputs the uniform distribution,
so the soundness errors below are computed for uniform challenges. -/
noncomputable instance uniformFieldChallenge : SampleableType ConcreteBF128Ghash :=
  SampleableType.ofFintype _

/-- The GHASH field has exactly $2^{128}$ elements. -/
def FieldCardEqTwoPow128 : Prop :=
  Fintype.card ConcreteBF128Ghash = 2 ^ 128

/-- The GHASH field has exactly $2^{128}$ elements, one for each 128-bit string of
polynomial-basis coordinates. -/
theorem field_card_eq_two_pow_128 : FieldCardEqTwoPow128 :=
  (Fintype.card_congr (equivBitVec.trans BitVec.equivFin.toEquiv)).trans (Fintype.card_fin _)

end BinaryJoltQed.Piop
