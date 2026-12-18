import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Tables
import CompPoly.Fields.Binary.BF128Ghash.Impl

/-!
# Normalized subspace polynomials

The WHIR code over the 128-bit binary field uses the additive NTT basis. Its building blocks
are the normalized subspace polynomials $\hat W_l$, given by the recurrence
$\hat W_0(z) = z$ and $\hat W_{l+1}(z) = \kappa_l (\hat W_l(z)^2 + \hat W_l(z))$. The constants
$\kappa_l$ are the generated table `steps`. The raw basis vector $\beta_l$ is the field element
whose 128-bit word is $2^l$.

## Main definitions

* `ofRaw`: the field element with a given 128-bit word.
* `rawBasis`: the raw basis vector $\beta_l$.
* `wHat`: the polynomial $\hat W_l$, evaluated by the recurrence.

## Main results

This module states no theorems. `Commitment/Whir/WHat.lean` proves $\hat W_l(\beta_l) = 1$.

## References

* S.-J. Lin, W.-H. Chung and Y. S. Han, *Novel Polynomial Basis and Its Application to
  Reed–Solomon Erasure Codes*.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The field element whose 128-bit word is `word` modulo $2^{128}$. Bit $j$ of the word is the
coefficient of $x^j$ in the polynomial basis. A domain position $x$ maps to `ofRaw x`.
`crates/binary-jolt-verifier/src/whir/fold.rs::position_point` -/
def ofRaw (word : Nat) : F128 := BF128Ghash.ofBitVec (BitVec.ofNat 128 word)

/-- The raw basis vector $\beta_l$: the field element whose word is $2^l$. -/
def rawBasis (l : Nat) : F128 := ofRaw (2 ^ l)

/-- The normalized subspace polynomial $\hat W_l$ at `z`, by the recurrence
$\hat W_{l+1}(z) = \kappa_l (\hat W_l(z)^2 + \hat W_l(z))$. Only $l \le 32$ is meaningful. The
table `steps` has 32 constants, and past it `steps[l]!` reads the default 0.
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_coordinates` -/
def wHat : Nat → F128 → F128
  | 0, z => z
  | l + 1, z =>
    let previous := wHat l z
    steps[l]! * (previous * previous + previous)

end BinaryJoltQed.Verifier.Whir
