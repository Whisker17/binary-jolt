import BinaryJoltQed.Verifier.Commitment.Whir.Defs.WHat
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.State
import BinaryJoltQed.Verifier.Commitment.Transparent
import CompPoly.Fields.Binary.AdditiveNTT.Coset

/-!
# WHIR reference formulas

This module states each formula of the WHIR verifier in its plain mathematical form. Later
modules prove that the verifier's fast computations agree with these forms. The formulas cover
the novel polynomial basis, the Reed–Solomon encoding and the Sum-check round update. They also
cover the leaf fold, the overflow correction and the position rule. The bridge turns column
claims into a claim about the committed polynomial. The batch weights complete the list.

Points and indices are low bit first. For a point $q$ and an index $j$, $\mathrm{eq}(q, j)$ is
$\prod_l (1 + q_l + \mathrm{bit}_l(j))$, the multilinear equality polynomial in characteristic 2.
The novel basis polynomial $X_j$ is the product of $\hat W_l$ over the set bits $l$ of $j$.
The position $x$ of a domain stands for the field element $\beta(x)$ whose word is $x$.

## Main definitions

* `powerSpec`, `Batch.claimSpec`, `Batch.weight`: batching with powers of a challenge.
* `normalized`, `novel`, `encode`, `weightAt`: the basis, the encoding and the query weight.
* `claimSpec`, `foldSpec`, `overflowSpec`: the round update, the leaf fold and the overflow.
* `mleSpec`: the multilinear extension of the final values.
* `partialsSpec`, `column`, `tauSpec`, `phi`, `bridgeSpec`: the bridge.
* `wordSpec`, `positionsSpec`, `Level.positionsSpec`: the position rule.

## Main results

This module states no theorems.

## References

* G. Arnon, A. Chiesa, G. Fenzi and E. Yogev, *WHIR: Reed–Solomon Proximity Testing with
  Super-Fast Verification*.
* S.-J. Lin, W.-H. Chung and Y. S. Han, *Novel Polynomial Basis and Its Application to
  Reed–Solomon Erasure Codes*.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The combination $\sum_j \gamma^{j+1} x_j$ of `values` with powers of the challenge
$\gamma$. Powers start at exponent one.
`crates/binary-jolt-verifier/src/whir/challenge.rs::ClaimCoefficients::weighted_sum` -/
def powerSpec (γ : F128) (values : List F128) : F128 :=
  (values.zipIdx.map fun (value, j) => γ ^ (j + 1) * value).sum

/-- The claim a batch adds to the running claim. It combines the folded values with powers of
$\lambda$ and the sample values with powers of $\gamma$.
`crates/binary-jolt-verifier/src/whir/claim_batch.rs::combination` -/
def Batch.claimSpec (batch : Batch) : F128 :=
  powerSpec batch.lam batch.values.toList + powerSpec batch.gam (batch.samples.toList.map (·.2))

/-- The normalized subspace polynomial $\hat W_l(z) = W_l(z) / W_l(\beta_l)$, by CompPoly's
definition. Here $W_l$ vanishes exactly on the span of the first $l$ basis vectors.
`Commitment/Whir/Defs/WHat.lean` computes it by a recurrence instead. -/
noncomputable def normalized (l : Nat) (z : F128) : F128 :=
  AdditiveNTT.Coset.normalized rawBasis l z

/-- The novel basis polynomial $X_j(z) = \prod_{l < \mathrm{vars},\ \mathrm{bit}_l(j) = 1}
\hat W_l(z)$ over the first `vars` normalized polynomials. -/
noncomputable def novel (vars j : Nat) (z : F128) : F128 :=
  AdditiveNTT.Coset.novel rawBasis vars j z

/-- The Reed–Solomon codeword of `message` at `z`: $\sum_{j < 2^{\mathrm{vars}}} m_j X_j(z)$.
`crates/binary-jolt-verifier/src/whir/code.rs::final_code` -/
noncomputable def encode (vars : Nat) (message : Nat → F128) (z : F128) : F128 :=
  ∑ j ∈ Finset.range (2 ^ vars), message j * novel vars j z

/-- The query weight $\omega(z, q) = \sum_{j < 2^{|q|}} \mathrm{eq}(q, j)\, X_j(z)$. It is the
codeword value at `z` of the equality polynomial at `point`.
`crates/binary-jolt-verifier/src/whir/sample.rs::sample_weight` -/
noncomputable def weightAt (z : F128) (point : Array F128) : F128 :=
  ∑ j ∈ Finset.range (2 ^ point.size), Exec.eqPrefix point point.size j * novel point.size j z

/-- The running claim after one round, from the claim $\sigma$, the round message and the
challenges: $\sigma' = u_0 + (\sigma + u_2) a + u_2 a^2 + b ((1 + a) e_0 + a e_1)$. A scalar
round has no correction term. The quadratic's linear coefficient is $\sigma + u_2$ because its
values at 0 and 1 sum to $\sigma$.
`crates/binary-jolt-verifier/src/whir/fold.rs::FoldChallenges::next_claim` -/
def claimSpec (σ : F128) : Round → Challenge → F128
  | .scalar u₀ u₂, challenge =>
    u₀ + (σ + u₂) * challenge.a + u₂ * challenge.a ^ 2
  | .affine u₀ u₂ e₀ e₁, challenge =>
    u₀ + (σ + u₂) * challenge.a + u₂ * challenge.a ^ 2 +
      challenge.b * ((1 + challenge.a) * e₀ + challenge.a * e₁)

/-- The fold of a leaf at the position element $y$ by the challenges of each round. The leaf
is a function from element index to value. One round maps each pair $(f_{2j}, f_{2j+1})$ to
$(1 + a) f_{2j} + (a + b y) f_{2j+1}$. The low index bit therefore folds first. After all
rounds the result is entry 0.
`crates/binary-jolt-verifier/src/whir/fold.rs::fold_leaf` -/
def foldSpec : List Challenge → (Nat → F128) → F128 → F128
  | [], leaf, _ => leaf 0
  | challenge :: rest, leaf, y =>
    let folded := fun j =>
      (1 + challenge.a) * leaf (2 * j) + (challenge.a + challenge.b * y) * leaf (2 * j + 1)
    foldSpec rest folded y

/-- The overflow correction at `z`: $\hat W_{\mathrm{vars}}(z) \sum_j h_j X_j(z)$ for the
overflow coefficients $h$. An exact level sends none, and then the correction is 0.
`crates/binary-jolt-verifier/src/whir/projection.rs::overflow_correction` -/
noncomputable def overflowSpec (vars : Nat) (overflow : Array F128) (z : F128) : F128 :=
  normalized vars z * ∑ j : Fin overflow.size, overflow[j] * novel vars j z

/-- The multilinear extension of `values` at `point`: $\sum_{j < 2^{|q|}} \mathrm{eq}(q, j)\,
v_j$. Entries past the end of `values` count as 0. Where acceptance uses it, the shape checks
give `values` exactly $2^{|q|}$ entries. -/
def mleSpec (values point : Array F128) : F128 :=
  ∑ j ∈ Finset.range (2 ^ point.size), Exec.eqPrefix point point.size j * values[j]!

/-- The 128 claimed partials $s_b = v_b + \rho_7 (v_b + v_{b+128})$ of the 256 column values
$v$ at the last column coordinate $\rho_7$.
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims` -/
def partialsSpec (columns : Array F128) (ρ₇ : F128) : Vector F128 128 :=
  Vector.ofFn fun b => Transparent.claimedPartial columns ρ₇ b.val

/-- The transposed element $t_j$: bit $b$ of its word is bit $j$ of the word of $s_b$. -/
def column (partials : Vector F128 128) (j : Nat) : F128 :=
  ofRaw (∑ b : Fin 128, if (partials[b.val]).toBitVec.getLsbD j then 2 ^ b.val else 0)

/-- The bridge claim $\tau(s, \alpha) = \sum_{j < 128} \alpha^j t_j$, where $t_j$ is the
transposed element `column`. It is the opening's first running claim.
`crates/binary-jolt-verifier/src/whir/bridge.rs::tau` -/
def tauSpec (partials : Vector F128 128) (α : F128) : F128 :=
  ∑ j ∈ Finset.range 128, α ^ j * column partials j

/-- The map $\varphi_\alpha(v) = \sum_h \mathrm{bit}_h(v)\, \alpha^h$ over the 128 bits of the
word of $v$. -/
def phi (α v : F128) : F128 :=
  ∑ h ∈ Finset.range 128, if v.toBitVec.getLsbD h then α ^ h else 0

/-- The bridge weight $\sum_{z \in \{0,1\}^{|q|}} \mathrm{eq}(q, z)\,
\varphi_\alpha(\mathrm{eq}(r, z))$ at the final point $q$. Here $r$ is the opening point of the
table, $\rho_7$ followed by the row point. Both have $\mu$ coordinates under the shape checks.
`crates/binary-jolt-verifier/src/whir/bridge.rs::BridgeWeight` -/
def bridgeSpec (tablePoint finalPoint : Array F128) (α : F128) : F128 :=
  ∑ z ∈ Finset.range (2 ^ finalPoint.size),
    Exec.eqPrefix finalPoint finalPoint.size z * phi α (Exec.eqPrefix tablePoint finalPoint.size z)

/-- The 32-bit word number `j` of the word of `x`, little-endian. -/
def wordSpec (x : F128) (j : Nat) : Nat := x.toBitVec.toNat / 2 ^ (32 * j) % 2 ^ 32

/-- The opened positions of a Johnson level with $2^{\mathrm{logDomain}}$ positions and
`queries` queries. Word $i$ is word $i \bmod 4$ of draw $\lfloor i / 4 \rfloor$. The rule takes
the first `queries` words, keeps the low `logDomain` bits of each, sorts and removes repeats.
The shape checks give $\lceil \mathrm{queries} / 4 \rceil$ draws, which covers every word read.
A missing draw would read as 0.
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_positions` -/
def positionsSpec (logDomain queries : Nat) (draws : Array F128) : Array Nat :=
  let words := (List.range queries).map fun i => wordSpec draws[i / 4]! (i % 4) % 2 ^ logDomain
  (words.mergeSort (· ≤ ·)).dedup.toArray

/-- The opened positions of `level`: every position at an exact level, and `positionsSpec` of
the draws at a Johnson level.
`crates/binary-jolt-verifier/src/whir/challenge.rs::project_positions` -/
def Level.positionsSpec (level : Level) (draws : Array F128) : Array Nat :=
  match level.kind with
  | .exact => Array.range (2 ^ level.d)
  | .johnson queries _ => Whir.positionsSpec level.d queries draws

/-- The weight a batch adds to the final weight at the final point $q$. Let $q'$ be the
coordinates of $q$ from the batch's offset on. The weight is
$\sum_j \lambda^{j+1} \omega(\beta(x_j), q') + \sum_s \gamma^{s+1} \omega(z_s, q')$, over the
positions $x_j$ and the sample points $z_s$.
`crates/binary-jolt-verifier/src/whir/claim_batch.rs::weight` -/
noncomputable def Batch.weight (batch : Batch) (finalPoint : Array F128) : F128 :=
  let tail := finalPoint.extract batch.offset finalPoint.size
  powerSpec batch.lam (batch.positions.toList.map fun x => weightAt (ofRaw x) tail) +
    powerSpec batch.gam (batch.samples.toList.map fun sample => weightAt sample.1 tail)

end BinaryJoltQed.Verifier.Whir
