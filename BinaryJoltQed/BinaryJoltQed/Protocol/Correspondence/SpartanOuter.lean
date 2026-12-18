import BinaryJoltQed.Protocol.Catalogue.Semantics
import BinaryJoltQed.Protocol.Constraints.Encoding

/-!
# The `spartan.outer` member and the lane relation

Batch `spartan.outer` has one member, `Batches.spartanOuterMember`: a zero-check over the $6+t$
row and cycle variables whose output expression is
$\mathrm{eq}_\tau\cdot\mathrm{az}\cdot\mathrm{bz}+\mathrm{eq}_\tau\cdot\mathrm{cz}$ (Rust
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::output_expression`). Lean defines the
member by hand. `Tests/Protocol/Batches.lean` compares it with the expression the generator
extracts from Rust. This file evaluates the Lean member through `Semantics`.

- `openingValue` is the value an opening claims at a point: the multilinear extension of the
  table `PolynomialId.table` assigns to its polynomial, with the formula of the executable
  layer's `BooleanTable.extension` (`Exec/Bridge.lean`).
- `SpartanOuter.terminal` is the member's output expression at a context, with `DerivedId.value`,
  `ChallengeId.value` and the openings at the outer point $(\rho_1,r_1)$: the value the verifier
  compares the last round claim with when the prover supplies the honest openings
  (`stages/spartan/lane/spartan_outer.rs::expected_output`,
  `stages/spartan/lane/spartan_outer.rs::derive_output_term`,
  `stages/spartan/lane/spartan_outer.rs::derive_opening_points`).
- `SpartanOuter.summand` is the member's summand: the terminal value of the context whose batch
  point is $\tau$ and whose outer point is a free point $z\in\mathbb F^{6+t}$, split into its
  six row coordinates and $t$ cycle coordinates as Rust binds them (six low-first row bits, then
  the cycle bits, `crates/binary-jolt-arith/src/rows/lane.rs::LANE_ROW_VARIABLES`). Rust's dense
  prover binds the variables low to high in that order
  (`crates/binary-jolt-prover/src/optimized/lane.rs::SpartanOuterLanePrepare::prepare_with_plane`).

The theorems say that at a Boolean point the summand is $\mathrm{eq}(\tau,\cdot)$ times the lane
residual of that row and cycle (`summand_boolean`), that its sum over the cube is the
multilinear extension of the lane residual at $\tau$ (`sum_summand_eq_eval_MLE`), and that the
sum vanishes at every $\tau$ exactly when every lane residual vanishes
(`sum_summand_eq_zero_iff`). Over Rust's field with $\theta=X$ and under `RoutedWitnessMatches`,
that is `LaneRowsHold` (`laneRowsHold_iff_sum_summand_eq_zero`). The routing premise is needed:
the member reads the factors of the routed witness, and `RoutedWitnessMatches` ties the routed
witness to the lane witness that `LaneRowsHold` speaks about (`laneRowsHold_iff_laneResidual`).
Deriving that premise from verifier acceptance remains open. Batch `router.slots` reduces a
random linear combination of the
`az`, `bz` and `cz` openings at one outer point to five router-fold claims
(`claims/router_short_lane.rs::RouterShortLaneSymbolic`, Lean `Router.Slots.run_sound` in
`Verifier/Stages/Router/Slots.lean`). `RoutedWitnessMatches` is stronger: every committed cell is
Boolean and every routed column equals the lane witness at every cycle. The formalization proves
it over $\mathbb F_2$ for a Boolean table whose constraint chunks are one-hot and whose fetched
bytecode rows store source rows (`Routes.routedWitnessMatches_of_rows`,
`Protocol/Routes/Correct/Matches.lean`), and `Run.routedWitnessMatchesWith_embed` carries it to
every field of characteristic two. Finally the three openings of the member are the multilinear
extensions of the lane factor tables at the outer point (`openingValue_laneFactors`).

The definitions below are specification functions: no verifier or prover execution path calls
them, and their cost bounds only describe what evaluating them would take.

Paths are under `crates/binary-jolt-verifier/src/` unless they say otherwise.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open BF128Ghash (ConcreteBF128Ghash)

variable {F : Type} [Field F] [CharP F 2]

/-- The value opening `o` claims at point `u`: the multilinear extension at `u` of the table that
`PolynomialId.table` assigns to its polynomial, read with the low-first index as `mleAt` reads
it, which is the formula of the executable layer's `BooleanTable.extension`
(`Exec/Bridge.lean`). It is zero when the polynomial has no table or its table has an arity other
than the length of `u`. Cost: an opening of arity $n$ reads the $2^n$ table entries and takes
$O(n\cdot2^n)$ field operations beyond evaluating them. -/
def openingValue (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) {n : ℕ}
    (u : Fin n → F) (o : OpeningId) : F :=
  match PolynomialId.table ctx B o.polynomial with
  | some t =>
      if h : t.arity = n then
        EvalContext.mleAt (fun i => u (Fin.cast h i)) fun k => t.eval (finFunctionFinEquiv.symm k)
      else 0
  | none => 0

/-- The context `ctx` with batch `spartan.outer` point `τ` and outer point $(\rho,r)$ in place of
its own; every other field is unchanged. Cost: a record update, $O(1)$. -/
abbrev EvalContext.withOuter (ctx : EvalContext F) (τ : Fin (6 + ctx.logT) → F) (ρ : Fin 6 → F)
    (r : Fin ctx.logT → F) : EvalContext F :=
  { ctx with τ := τ, ρ₁ := ρ, r₁ := r }

/-- `eq` is symmetric. -/
private theorem eq_symm {R : Type} [CommRing R] {n : ℕ} (x y : Fin n → R) : eq x y = eq y x :=
  Finset.prod_congr rfl fun _ _ => by ring

omit [CharP F 2] in
/-- The low-first bits of the integer of a Boolean vector are the vector, cast into the ring. -/
private theorem bits_finFunctionFinEquiv {n : ℕ} (v : Fin n → Fin 2) :
    (bits (finFunctionFinEquiv v) : Fin n → F) = fun i => ((v i : ℕ) : F) := by
  funext i
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv v) i
  rw [Equiv.symm_apply_apply] at h
  unfold bits
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
  rcases Fin.exists_fin_two.mp ⟨v i, rfl⟩ with h0 | h1
  · simp [h0]
  · simp [h1]

/-- `mleAt` of a table read through `finFunctionFinEquiv` is the evaluation of ArkLib's `MLE`. -/
private theorem mleAt_eq_eval_MLE {n : ℕ} (u : Fin n → F) (G : (Fin n → Fin 2) → F) :
    EvalContext.mleAt u (fun k => G (finFunctionFinEquiv.symm k)) =
      MvPolynomial.eval u (MvPolynomial.MLE G) := by
  rw [MvPolynomial.MLE_eval, EvalContext.mleAt,
    ← Equiv.sum_comp finFunctionFinEquiv (fun k => eq u (bits k) * G (finFunctionFinEquiv.symm k))]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Equiv.symm_apply_apply, bits_finFunctionFinEquiv, eq_symm, eq_eq_eqTilde]

namespace SpartanOuter

open Batches

/-- The opening `p` that relation `spartanOuter` produces. Cost: a constant, $O(1)$. -/
abbrev outerOpening (p : VirtualPolynomial) : OpeningId := ⟨.virtual p, .spartanOuter⟩

/-- The table on the $6+t$ Boolean row and cycle variables of a row-by-cycle table `f`: the
first six coordinates are the low-first row index and the last $t$ the low-first cycle index, as
`BooleanTable.ofTwo 6 t` reads `az`, `bz` and `cz`. Cost: one entry of `f` per point, after
$O(6+t)$ operations to form the two indices. -/
def rowCycleCube {logT : ℕ} (f : Fin (2 ^ 6) → Fin (2 ^ logT) → F) :
    (Fin (6 + logT) → Fin 2) → F :=
  fun v => f (BooleanTable.index (BooleanTable.low v)) (BooleanTable.index (BooleanTable.high v))

/-- The lane residual $E[i,j]=A[i,j]B'[i,j]+C''[i,j]$ of the routed witness of `B`
(`Tables.laneResidual` at the context's $\theta$), on the $6+t$ Boolean row and cycle
variables. Cost: one lane residual entry per point, which evaluates the routed witness at one
cycle. -/
def laneResidualCube (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) :
    (Fin (6 + ctx.logT) → Fin 2) → F :=
  rowCycleCube (Tables.laneResidual ctx.θ (ctx.witness B))

/-- The terminal value of the member at `ctx`: its output expression evaluated with
`DerivedId.value ctx`, `ChallengeId.value ctx` and every opening's `openingValue` at the outer
point $(\rho_1,r_1)$. It is the right side of the verifier's final comparison when the prover
supplies the honest openings (`stages/spartan/lane/spartan_outer.rs::expected_output`). Cost:
three openings of arity $6+t$, each $2^{6+t}$ table entries and $O((6+t)\,2^{6+t})$ field
operations beyond evaluating the entries, plus $O(6+t)$ for $\mathrm{eq}$. -/
def terminal (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) : F :=
  (spartanOuterMember ctx.logT).output.eval (openingValue ctx B (Fin.append ctx.ρ₁ ctx.r₁))
    (ChallengeId.value ctx) (DerivedId.value ctx)

/-- The summand of the member at batch point `τ` and point `z` of its $6+t$ variables: the
terminal value of `ctx.withOuter τ ρ r`, where $\rho$ is the first six coordinates of `z` (the
row) and $r$ the last $t$ (the cycle). Cost: that of `terminal`. -/
def summand (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F)
    (τ : Fin (6 + ctx.logT) → F) (z : Fin (6 + ctx.logT) → F) : F :=
  terminal (ctx.withOuter τ (fun i => z (Fin.castAdd ctx.logT i)) fun i => z (Fin.natAdd 6 i)) B

/-- An opening whose table is a row-by-cycle table `f` on $6+t$ variables has value
`MLE (rowCycleCube f)` at every point. -/
private theorem openingValue_ofTwo (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F)
    {o : OpeningId} {f : Fin (2 ^ 6) → Fin (2 ^ ctx.logT) → F}
    (h : PolynomialId.table ctx B o.polynomial = some (BooleanTable.ofTwo 6 ctx.logT f))
    (u : Fin (6 + ctx.logT) → F) :
    openingValue ctx B u o = MvPolynomial.eval u (MvPolynomial.MLE (rowCycleCube f)) := by
  unfold openingValue
  rw [h]
  exact (dite_eq_left rfl).trans (mleAt_eq_eval_MLE u (rowCycleCube f))

/-- The derived value `eqTau` is $\mathrm{eq}(\tau,(\rho_1,r_1))$: it is modelled at every
layout (`DerivedId.modelled`). -/
private theorem derivedValue_eqTau (ctx : EvalContext F) :
    DerivedId.value ctx (.spartanOuter .eqTau) = eq ctx.τ (Fin.append ctx.ρ₁ ctx.r₁) := rfl

/-! ## The output expression -/

/-- The openings of the member's output expression are `az`, `bz` and `cz` of `spartanOuter`, in
that order (`claims/spartan_outer.rs::SpartanOuterOutputClaims`). -/
theorem output_openings (logT : ℕ) :
    (spartanOuterMember logT).output.openings =
      [outerOpening .az, outerOpening .bz, outerOpening .cz] := by
  rfl

/-- The member's output expression under `Semantics`, at any opening values `o`:
$\mathrm{eq}(\tau,(\rho_1,r_1))\,(o_{\rm az}\,o_{\rm bz}+o_{\rm cz})$
(`claims/spartan_outer.rs::output_expression`, with $\mathrm{eq}_\tau$ from
`stages/spartan/lane/spartan_outer.rs::derive_output_term`). -/
theorem output_eval (ctx : EvalContext F) (o : OpeningId → F) :
    (spartanOuterMember ctx.logT).output.eval o (ChallengeId.value ctx) (DerivedId.value ctx) =
      eq ctx.τ (Fin.append ctx.ρ₁ ctx.r₁) *
        (o (outerOpening .az) * o (outerOpening .bz) + o (outerOpening .cz)) := by
  simp only [spartanOuterMember, expr, virt, Expr.eval, Term.eval, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one,
    one_mul, mul_one, add_zero, derivedValue_eqTau]
  ring

/-- The values of the member's three openings at the outer point $(\rho_1,r_1)$ are the
multilinear extensions (ArkLib's `MvPolynomial.MLE`) at that point of the lane factor tables
$A$, $B'$ and $C''$ of the routed witness, `Tables.laneA`, `Tables.laneB` and `Tables.laneC` at
the context's $\theta$, the tables `Semantics` assigns to `az`, `bz` and `cz`
(`stages/spartan/lane/spartan_outer.rs::derive_opening_points`). Rust's dense prover builds the
same three tables, row $i$ of cycle $j$ at entry $64j+i$
(`crates/binary-jolt-prover/tests/rest/spartan_lane.rs::lane_tables`). -/
theorem openingValue_laneFactors (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) :
    openingValue ctx B (Fin.append ctx.ρ₁ ctx.r₁) (outerOpening .az) =
        MvPolynomial.eval (Fin.append ctx.ρ₁ ctx.r₁)
          (MvPolynomial.MLE (rowCycleCube (Tables.laneA (ctx.witness B)))) ∧
      openingValue ctx B (Fin.append ctx.ρ₁ ctx.r₁) (outerOpening .bz) =
        MvPolynomial.eval (Fin.append ctx.ρ₁ ctx.r₁)
          (MvPolynomial.MLE (rowCycleCube (Tables.laneB ctx.θ (ctx.witness B)))) ∧
      openingValue ctx B (Fin.append ctx.ρ₁ ctx.r₁) (outerOpening .cz) =
        MvPolynomial.eval (Fin.append ctx.ρ₁ ctx.r₁)
          (MvPolynomial.MLE (rowCycleCube (Tables.laneC ctx.θ (ctx.witness B)))) := by
  exact ⟨openingValue_ofTwo ctx B rfl _, openingValue_ofTwo ctx B rfl _,
    openingValue_ofTwo ctx B rfl _⟩

/-- The terminal value at `ctx` is $\mathrm{eq}(\tau,(\rho_1,r_1))$ times $AB'+C''$ of the
multilinear extensions of the three lane factor tables at $(\rho_1,r_1)$. -/
private theorem terminal_eq (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) :
    terminal ctx B = eq ctx.τ (Fin.append ctx.ρ₁ ctx.r₁) *
      (MvPolynomial.eval (Fin.append ctx.ρ₁ ctx.r₁)
          (MvPolynomial.MLE (rowCycleCube (Tables.laneA (ctx.witness B)))) *
        MvPolynomial.eval (Fin.append ctx.ρ₁ ctx.r₁)
          (MvPolynomial.MLE (rowCycleCube (Tables.laneB ctx.θ (ctx.witness B)))) +
        MvPolynomial.eval (Fin.append ctx.ρ₁ ctx.r₁)
          (MvPolynomial.MLE (rowCycleCube (Tables.laneC ctx.θ (ctx.witness B))))) := by
  obtain ⟨ha, hb, hc⟩ := openingValue_laneFactors ctx B
  rw [terminal, output_eval, ha, hb, hc]

/-- The terminal value is the summand at the context's batch point $\tau$ and outer point
$(\rho_1,r_1)$: the sum-check reduces the zero claim to one evaluation of `summand`. -/
theorem terminal_eq_summand (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) :
    terminal ctx B = summand ctx B ctx.τ (Fin.append ctx.ρ₁ ctx.r₁) := by
  have h₁ : (fun i => Fin.append ctx.ρ₁ ctx.r₁ (Fin.castAdd ctx.logT i)) = ctx.ρ₁ :=
    funext (Fin.append_left _ _)
  have h₂ : (fun i => Fin.append ctx.ρ₁ ctx.r₁ (Fin.natAdd 6 i)) = ctx.r₁ :=
    funext (Fin.append_right _ _)
  rw [summand, h₁, h₂]

/-! ## The summand on the cube and its sum -/

/-- At every Boolean point `v` of the member's $6+t$ variables, the summand is
$\mathrm{eq}(\tau,v)$ times the lane residual $A[i,j]B'[i,j]+C''[i,j]$ of row $i$ (the low-first
integer of the first six coordinates of `v`) and cycle $j$ (that of the last $t$). -/
theorem summand_boolean (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F)
    (τ : Fin (6 + ctx.logT) → F) (v : Fin (6 + ctx.logT) → Fin 2) :
    summand ctx B τ (fun i => ((v i : ℕ) : F)) =
      eq τ (fun i => ((v i : ℕ) : F)) *
        Tables.laneResidual ctx.θ (ctx.witness B) (BooleanTable.index (BooleanTable.low v))
          (BooleanTable.index (BooleanTable.high v)) := by
  have hz : Fin.append (fun i => ((v (Fin.castAdd ctx.logT i) : ℕ) : F))
      (fun i => ((v (Fin.natAdd 6 i) : ℕ) : F)) = fun i => ((v i : ℕ) : F) :=
    Fin.append_castAdd_natAdd (f := fun i => ((v i : ℕ) : F))
  rw [summand, terminal_eq]
  dsimp only
  rw [hz, MvPolynomial.MLE_eval_zeroOne, MvPolynomial.MLE_eval_zeroOne,
    MvPolynomial.MLE_eval_zeroOne]
  rfl

/-- The sum of the member's summand over the Boolean cube is the multilinear extension of the
lane residual evaluated at $\tau$:
$\sum_{i<64,\,j<T}\mathrm{eq}(\tau,(i,j))\,E[i,j]=\widetilde E(\tau)$. -/
theorem sum_summand_eq_eval_MLE (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F)
    (τ : Fin (6 + ctx.logT) → F) :
    ∑ v : Fin (6 + ctx.logT) → Fin 2, summand ctx B τ (fun i => ((v i : ℕ) : F)) =
      MvPolynomial.eval τ (MvPolynomial.MLE (laneResidualCube ctx B)) := by
  rw [MvPolynomial.MLE_eval]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [summand_boolean, eq_symm, eq_eq_eqTilde]
  rfl

/-! ## The zero claim and the lane residual -/

/-- The multilinear extension of the lane residual is the zero polynomial exactly when the lane
residual of the routed witness vanishes at every row and cycle. -/
theorem laneResidualMLE_eq_zero_iff (ctx : EvalContext F)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → F) :
    MvPolynomial.MLE (laneResidualCube ctx B) = 0 ↔
      ∀ (i : Fin 64) (j : Fin (2 ^ ctx.logT)), Tables.laneResidual ctx.θ (ctx.witness B) i j = 0 := by
  rw [MvPolynomial.MLE_eq_zero_iff]
  constructor
  · intro h i j
    set a := (finFunctionFinEquiv (m := 2) (n := 6)).symm i
    set b := (finFunctionFinEquiv (m := 2) (n := ctx.logT)).symm j
    have hl : BooleanTable.low (Fin.append a b) = a := funext fun k => Fin.append_left a b k
    have hr : BooleanTable.high (Fin.append a b) = b := funext fun k => Fin.append_right a b k
    have := h (Fin.append a b)
    rw [laneResidualCube, rowCycleCube, hl, hr, BooleanTable.index, BooleanTable.index,
      Equiv.apply_symm_apply, Equiv.apply_symm_apply] at this
    exact this
  · intro h v
    exact h _ _

/-- The member's zero claim holds at every batch point $\tau$ exactly when the lane residual of
the routed witness vanishes at every row and cycle, over any field of characteristic two. -/
theorem sum_summand_eq_zero_iff (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F) :
    (∀ τ : Fin (6 + ctx.logT) → F,
        ∑ v : Fin (6 + ctx.logT) → Fin 2, summand ctx B τ (fun i => ((v i : ℕ) : F)) = 0) ↔
      ∀ (i : Fin 64) (j : Fin (2 ^ ctx.logT)), Tables.laneResidual ctx.θ (ctx.witness B) i j = 0 := by
  simp only [sum_summand_eq_eval_MLE]
  rw [← laneResidualMLE_eq_zero_iff]
  constructor
  · intro h
    rw [MvPolynomial.MLE_eq_zero_iff]
    intro v
    have := h fun i => ((v i : ℕ) : F)
    rwa [MvPolynomial.MLE_eval_zeroOne] at this
  · intro h τ
    rw [h, map_zero]

/-! ## The zero claim and `LaneRowsHold`

Over Rust's field $\mathbb F_{2^{128}}$ (`ConcreteBF128Ghash`) with $\theta=X$
(`Encoding.theta`), and under `RoutedWitnessMatches` for the context's layout, public rows and
lowest address (whose route tensor is the context's `EvalContext.route`). -/

/-- The member's zero claim at every batch point $\tau$ is equivalent to `LaneRowsHold`. -/
theorem laneRowsHold_iff_sum_summand_eq_zero (ctx : EvalContext ConcreteBF128Ghash)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → ConcreteBF128Ghash) (hθ : ctx.θ = Encoding.theta)
    (hroute : RoutedWitnessMatches ctx.widths B ctx.pub ctx.lowestAddress) :
    LaneRowsHold ctx.widths B ctx.pub ctx.lowestAddress ↔
      ∀ τ : Fin (6 + ctx.logT) → ConcreteBF128Ghash,
        ∑ v : Fin (6 + ctx.logT) → Fin 2,
          summand ctx B τ (fun i => ((v i : ℕ) : ConcreteBF128Ghash)) = 0 := by
  rw [sum_summand_eq_zero_iff, hθ]
  obtain ⟨b, hb, -⟩ := id hroute
  obtain rfl : B = fun j y => Tables.ofBool (b j y) := funext fun j => funext fun y => hb j y
  exact laneRowsHold_iff_laneResidual b ctx.widths ctx.pub ctx.lowestAddress
    (Routes.laneRoute ctx.widths ctx.lowestAddress.toNat) hroute

/-- **Completeness.** If the lane rows hold, the member's sum over the cube is zero at every
batch point $\tau$. -/
theorem sum_summand_eq_zero_of_laneRowsHold (ctx : EvalContext ConcreteBF128Ghash)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → ConcreteBF128Ghash) (hθ : ctx.θ = Encoding.theta)
    (hroute : RoutedWitnessMatches ctx.widths B ctx.pub ctx.lowestAddress)
    (hrows : LaneRowsHold ctx.widths B ctx.pub ctx.lowestAddress)
    (τ : Fin (6 + ctx.logT) → ConcreteBF128Ghash) :
    ∑ v : Fin (6 + ctx.logT) → Fin 2,
      summand ctx B τ (fun i => ((v i : ℕ) : ConcreteBF128Ghash)) = 0 := by
  exact (laneRowsHold_iff_sum_summand_eq_zero ctx B hθ hroute).mp hrows τ

/-- **Soundness of the entry.** If the member's sum over the cube is zero at every batch point
$\tau$, the lane rows hold. -/
theorem laneRowsHold_of_sum_summand_eq_zero (ctx : EvalContext ConcreteBF128Ghash)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → ConcreteBF128Ghash) (hθ : ctx.θ = Encoding.theta)
    (hroute : RoutedWitnessMatches ctx.widths B ctx.pub ctx.lowestAddress)
    (hzero : ∀ τ : Fin (6 + ctx.logT) → ConcreteBF128Ghash,
      ∑ v : Fin (6 + ctx.logT) → Fin 2,
        summand ctx B τ (fun i => ((v i : ℕ) : ConcreteBF128Ghash)) = 0) :
    LaneRowsHold ctx.widths B ctx.pub ctx.lowestAddress := by
  exact (laneRowsHold_iff_sum_summand_eq_zero ctx B hθ hroute).mpr hzero

/-- `LaneRowsHold` is equivalent to the multilinear extension of the lane residual being the zero
polynomial. When it is not, the zero claim holds at a uniformly random $\tau$ with probability
at most $(6+t)/|\mathbb F|$ (Schwartz-Zippel). -/
theorem laneRowsHold_iff_laneResidualMLE_eq_zero (ctx : EvalContext ConcreteBF128Ghash)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → ConcreteBF128Ghash) (hθ : ctx.θ = Encoding.theta)
    (hroute : RoutedWitnessMatches ctx.widths B ctx.pub ctx.lowestAddress) :
    LaneRowsHold ctx.widths B ctx.pub ctx.lowestAddress ↔
      MvPolynomial.MLE (laneResidualCube ctx B) = 0 := by
  exact (laneRowsHold_iff_sum_summand_eq_zero ctx B hθ hroute).trans
    ((sum_summand_eq_zero_iff ctx B).trans (laneResidualMLE_eq_zero_iff ctx B).symm)

end SpartanOuter

end BinaryJoltQed.Protocol
