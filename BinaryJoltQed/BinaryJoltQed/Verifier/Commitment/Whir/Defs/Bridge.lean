import BinaryJoltQed.Verifier.Commitment.Whir.Defs.WHat

/-!
# The WHIR bridge kernels

The bridge turns the 256 column claims of the committed table into the first running claim of
the WHIR opening. It also computes the matching term of the final weight. This module gives the
executable forms of the three bridge computations of the Rust verifier.

The partials fold the two halves of the columns at the last column coordinate $\rho_7$. The
claim $\tau$ transposes the bit matrix of the 128 partials and combines the transposed elements
with powers of the challenge $\alpha$. The bridge weight is a tensor product over the
coordinate pairs $(r_l, q_l)$ of the table point and the final point. `BridgeWeight` keeps it
as a shared factor and 128 components, one per conjugate $\theta_i = x^{2^i}$ of the field
generator $x$. The shared factor collects the pairs whose $r_l$ is 0 or 1. At the end, Lagrange
interpolation over the conjugates evaluates the components at $\alpha$, and the shared factor
multiplies the result.

## Main definitions

* `partials`: the 128 partials $s_b = v_b + \rho_7 (v_b + v_{b+128})$.
* `transpose`: the transposed elements $t_j$ of the bit matrix of the partials.
* `tau`: the bridge claim $\sum_j \alpha^j t_j$ by Horner's rule.
* `BridgeWeight`, `BridgeWeight.absorb`, `BridgeWeight.finish`: the tensor product and its
  evaluation at $\alpha$.
* `bridgeWeight`: the bridge term of the final weight.

## Main results

This module states no theorems. `Commitment/Whir/Bridge.lean` relates each kernel to its
formula in `Commitment/Whir/Spec/Formulas.lean`.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The 128 partials $s_b = v_b + \rho_7 (v_b + v_{b+128})$ of the column values $v$ at the
last column coordinate $\rho_7$. Like Rust, it pairs the first 128 columns with the columns from
index 128 on. Missing pairs leave a partial at 0. The caller has checked that there are 256
columns, and then every partial is defined.
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims` -/
def partials (columns : Array F128) (ρ₇ : F128) : Vector F128 128 :=
  let low := columns.extract 0 128
  let high := columns.extract 128 columns.size
  let folded := Array.zipWith (fun lowValue highValue => lowValue + ρ₇ * (lowValue + highValue))
    low high
  Vector.ofFn fun b => folded.getD b.val 0

/-- The mask with every even bit of a 128-bit word set. -/
def evenBits : Nat := 0x55555555555555555555555555555555

/-- The transpose of the bit matrix whose row $b$ is the word of partial $s_b$. Bit $b$ of the
word of entry $j$ is bit $j$ of the word of $s_b$. Rust transposes four 64 by 64 blocks with a
swap network. This form reads the bits one at a time and gives the same matrix.
`crates/binary-jolt-verifier/src/whir/bridge.rs::tau` -/
def transpose (slices : Vector F128 128) : Vector F128 128 :=
  let words := slices.map fun slice => slice.toBitVec.toNat
  Vector.ofFn fun j =>
    ofRaw (Fin.foldl 128 (fun word b => word ||| (words[b] >>> j.val % 2) <<< b.val) 0)

/-- The bridge claim $\tau(s, \alpha) = \sum_{j < 128} \alpha^j t_j$ over the transposed
elements $t_j$. Horner's rule starts at $t_{127}$ and uses 127 products.
`crates/binary-jolt-verifier/src/whir/bridge.rs::tau` -/
def tau (slices : Vector F128 128) (α : F128) : F128 :=
  let columns := transpose slices
  Fin.foldl 127 (fun value j => value * α + columns[126 - j.val]) columns[127]

/-- The bridge weight during the absorption of the coordinate pairs $(r_l, q_l)$. It is an
element of $F \otimes_{\mathbb F_2} F$ stored in the basis that maps $a \otimes b$ to the 128
values $a \cdot b^{2^i}$. In that basis each update acts on every component separately.
`crates/binary-jolt-verifier/src/whir/bridge.rs::BridgeWeight` -/
structure BridgeWeight where
  /-- Component $i$ is $\prod_l (1 + q_l + r_l^{2^i})$ over the absorbed pairs whose $r_l$ is
  neither 0 nor 1. -/
  components : Vector F128 128
  /-- The product $\prod_l (1 + q_l + r_l)$ over the absorbed pairs whose $r_l$ is 0 or 1. It is
  a factor of every component. -/
  shared : F128

/-- The bridge weight before any coordinate pair: every component and the shared factor are 1.
`crates/binary-jolt-verifier/src/whir/bridge.rs::BridgeWeight::new` -/
def BridgeWeight.init : BridgeWeight where
  components := Vector.replicate 128 1
  shared := 1

instance : Inhabited BridgeWeight := ⟨BridgeWeight.init⟩

/-- Absorbs the coordinate pair $(r_l, q_l)$. Component $i$ gains the factor
$1 + q_l + r_l^{2^i}$. When $r_l$ is 0 or 1, all its conjugates equal $r_l$, and the update
multiplies only the shared factor.
`crates/binary-jolt-verifier/src/whir/bridge.rs::BridgeWeight::absorb` -/
def BridgeWeight.absorb (weight : BridgeWeight) (r q : F128) : BridgeWeight :=
  let scale := 1 + q
  if r == 0 || r == 1 then
    { weight with shared := weight.shared * (scale + r) }
  else
    let step := fun (state : Vector F128 128 × F128) (i : Fin 128) =>
      let (components, conjugate) := state
      (components.set i (components[i] * (scale + conjugate)), conjugate * conjugate)
    { weight with components := (Fin.foldl 128 step (weight.components, r)).1 }

/-- Absorbs the pairs $(r_l, q_l)$ in order of $l$, starting from `BridgeWeight.init`. Like
Rust's zip, it stops at the end of the shorter point.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
def BridgeWeight.absorbAll (tablePoint finalPoint : Array F128) : BridgeWeight :=
  (tablePoint.zip finalPoint).foldl (fun weight (r, q) => weight.absorb r q) BridgeWeight.init

/-- The value at $\alpha$ of the polynomial of degree below 128 whose value at the conjugate
$\theta_i = x^{2^i}$ is component $i$, times the shared factor. Lagrange interpolation gives
$\sum_i P_i \prod_{k \ne i} e_k$ with $e_k = (\alpha + \theta_k)\, m'(\theta_k)$. Here $m$ is
the field modulus, and $m'(x) = x^6 + 1$ is its derivative. Horner's rule in the factors $e_k$
computes the sum. Squaring $x$ seven times gives the low part of $m$. Its odd terms, each
lowered by one degree, give $m'$.
`crates/binary-jolt-verifier/src/whir/bridge.rs::BridgeWeight::finish` -/
def BridgeWeight.finish (weight : BridgeWeight) (α : F128) : F128 :=
  let low := Fin.foldl 7 (fun value _ => value * value) (ofRaw 2)
  let derivative := ofRaw (low.toBitVec.toNat >>> 1 &&& evenBits)
  let step := fun (state : F128 × F128 × F128 × F128) (i : Fin 128) =>
    let (root, derivative, earlier, sum) := state
    let factor := (α + root) * derivative
    (root * root, derivative * derivative, earlier * factor,
      sum * factor + weight.components[i] * earlier)
  let (_, _, _, sum) := Fin.foldl 128 step (ofRaw 2, derivative, 1, 0)
  weight.shared * sum

/-- The bridge term of the final weight at the final point $q$, for the table point $r$. The
verifier passes $r = (\rho_7, \text{row point})$. Both points have $\mu$ coordinates there.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
def bridgeWeight (tablePoint finalPoint : Array F128) (α : F128) : F128 :=
  (BridgeWeight.absorbAll tablePoint finalPoint).finish α

end BinaryJoltQed.Verifier.Whir
