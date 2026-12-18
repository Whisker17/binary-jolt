import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Basis

/-!
# Overflow, final code and the final evaluation

At a Johnson level the affine fold gives a polynomial with up to $k$ coefficients beyond the
code's $2^c$. The next message, or the final message at the last level, keeps the projection to
$2^c$ coefficients. The prover sends the extra coefficients separately as the overflow. They add
a correction to each folded leaf value. At the last level the verifier compares
each folded value with the code of the final message at its position. After the closing rounds
it evaluates the multilinear extension of the final message at the closing point. This module
gives the three computations as executable code.

## Main definitions

* `overflowAt`: the overflow correction at a position, from the position's coordinates.
* `finalCode`: the code of the final message at each opened position, in input order.
* `evalFinal`: the multilinear extension of the final message at a point.

## Main results

This module states no theorems. `Commitment/Whir/Code.lean` proves that the three kernels agree
with `overflowSpec`, `encode` and `mleSpec`.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The overflow correction $\hat W_c(z) \sum_j h_j X_j(z)$ for code dimension $2^c$
(`vars` $= c$) and overflow coefficients $h$. The argument `coords` holds the coordinates
$\hat W_0(z), \ldots, \hat W_c(z)$, as `coordinates z (vars + 1)` gives them. The sum uses the
coordinates below `vars`. Empty overflow gives 0 for every $c$, as at an exact level, and Rust
returns 0 before any check. The default of `getD` never applies because the caller passes
`vars + 1` coordinates. For nonempty overflow Rust reports `Shape` on `Overflow` when $c \ge 32$
or $|h| > \min(64, 2^c)$. Lean agrees with the formula only on Rust's checked domain
(`overflowAt_eq`). Outside it the value has no specified relation to the formula. For example,
$c = 0$, $h = (0, 1)$ and $z = 1$ give 0 here and 1 in `overflowSpec`.
`crates/binary-jolt-verifier/src/whir/projection.rs::OverflowScratch::evaluate` -/
def overflowAt (vars : Nat) (overflow coords : Array F128) : F128 :=
  if overflow.isEmpty then
    0
  else
    coords.getD vars 0 * novelSum (coords.toList.take vars) overflow.toList

/-- The code of the final message `values` at each position of `positions`, in input order.
The code has dimension $2^c$ (`vars` $= c$) on a domain of $2^d$ positions (the second argument
is $d$). Lean evaluates $\sum_j v_j X_j(\beta(x))$ at each position $x$ directly. Rust computes
the same values with an additive transform pruned to the opened positions. Rust also checks
that $c \le d \le 32$, that there are $2^c$ values and that every position lies below $2^d$.
The walk's schedule and positions meet these checks, and the definition does not read $d$.
`crates/binary-jolt-verifier/src/whir/code.rs::final_code` -/
def finalCode (vars _logDomain : Nat) (values : Array F128) (positions : Array Nat) :
    Array F128 :=
  positions.map fun x => novelSum (coordinates (ofRaw x) vars).toList values.toList

/-- The multilinear extension of `values` at `point`, low variable first. Level $l$ maps each
pair $(f_0, f_1)$ to $f_0 + p_l (f_1 - f_0)$. Missing values count as 0, as in Rust, which pads
the values with zeros. Rust rejects more than $2^{|\mathrm{point}|}$ values, and Lean then
returns the first value left after the fold.
`crates/binary-jolt-verifier/src/whir/verify.rs::evaluate` and
`crates/binary-jolt-verifier/src/whir/verify.rs::fold_multilinear` -/
def evalFinal (values point : Array F128) : F128 :=
  foldLevels (fun p low high => low + p * (high - low)) point.toList values.toList

end BinaryJoltQed.Verifier.Whir
