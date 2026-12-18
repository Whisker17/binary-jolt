module

public import Mathlib.Algebra.BigOperators.Group.List.Defs
public import Mathlib.Algebra.Ring.Defs

/-!
# Claim expressions

The symbolic sum-of-products expressions in which every sum-check member states its input
claim and its output claim. They mirror `Source`, `Term` and `Expr` in
`crates/jolt-claim-expr/src/claims.rs`: an expression is a list of terms, and a term is a
coefficient times a product of factors, each factor an opening, a challenge or a derived value.

The type parameters are the id types of openings `O`, derived values `D` and challenges `C`,
in the order of the Rust `Expr<F, O, P, C>` with `P` written `D`. Rust's coefficient field `F`
has no counterpart: a Lean coefficient is a natural number, which `Expr.eval` casts into the
ring of values. The generator checks that every coefficient Rust's base-path expressions use is
one. `Protocol/Catalogue/Batches.lean` instantiates the id types with the generated `OpeningId`,
`DerivedId` and `ChallengeId`.
-/

@[expose] public section

namespace BinaryJoltQed.Protocol

/-- One factor of a term, Rust `Source` (`crates/jolt-claim-expr/src/claims.rs::Source`): a
polynomial opening that the prover supplies, a transcript challenge, or a value that the verifier
derives from public data and known points. -/
inductive Source (O D C : Type) where
  /-- A polynomial opening, Rust `Source::Opening`. -/
  | opening (o : O)
  /-- A Fiat-Shamir challenge or a value computed from challenge points, Rust
  `Source::Challenge`. -/
  | challenge (c : C)
  /-- A value the verifier computes from public data, Rust `Source::Derived`. -/
  | derived (d : D)
  deriving DecidableEq, Repr

/-- One product term, Rust `Term` (`crates/jolt-claim-expr/src/claims.rs::Term`):
`coefficient` times the product of `factors`. -/
structure Term (O D C : Type) where
  /-- The constant coefficient, a natural number cast into the ring of values by `Term.eval`.
  Rust's coefficient is a field element; the generator checks that every base-path coefficient
  is one. -/
  coefficient : ℕ
  /-- The factors, in Rust's order. -/
  factors : List (Source O D C)
  deriving Repr

/-- A sum of product terms, Rust `Expr` (`crates/jolt-claim-expr/src/claims.rs::Expr`), whose
value is the sum over the terms of the coefficient times the factors
(`crates/jolt-claim-expr/src/claims.rs::evaluate`). -/
structure Expr (O D C : Type) where
  /-- The terms, in Rust's order. -/
  terms : List (Term O D C)
  deriving Repr

variable {R O D C : Type}

/-- The value of one factor under the given values of openings, challenges and derived ids. -/
def Source.eval (s : Source O D C) (opening : O → R) (challenge : C → R) (derived : D → R) :
    R :=
  match s with
  | .opening o => opening o
  | .challenge c => challenge c
  | .derived d => derived d

/-- The opening id of a factor that is an opening. -/
def Source.opening? : Source O D C → Option O
  | .opening o => some o
  | .challenge _ => none
  | .derived _ => none

/-- The value of a term: its coefficient, cast into `R`, times the product of its factors'
values. -/
def Term.eval [CommSemiring R] (t : Term O D C)
    (opening : O → R) (challenge : C → R) (derived : D → R) : R :=
  (t.coefficient : R) * (t.factors.map fun s => s.eval opening challenge derived).prod

/-- The value of an expression: the sum over its terms of the coefficient times the product of
the factors. It is the value of Rust's `Expr::evaluate`
(`crates/jolt-claim-expr/src/claims.rs::evaluate`), which multiplies the coefficient by the factors
left to right and adds the terms in order; in a commutative semiring the two agree. -/
def Expr.eval [CommSemiring R] (e : Expr O D C)
    (opening : O → R) (challenge : C → R) (derived : D → R) : R :=
  (e.terms.map fun t => t.eval opening challenge derived).sum

/-- The distinct openings of an expression in first-use order (term order, then factor order).
Rust's `Expr::openings` lists the same openings with repeats. -/
def Expr.openings [DecidableEq O] (e : Expr O D C) : List O :=
  (e.terms.flatMap fun t => t.factors.filterMap Source.opening?).eraseDups

/-- The number of factors of a term. -/
def Term.degree (t : Term O D C) : Nat :=
  t.factors.length

/-- The largest number of factors of a term of the expression, zero for the empty
expression. It counts factors, not the round degree of a sum-check member. -/
def Expr.degree (e : Expr O D C) : Nat :=
  e.terms.foldl (fun d t => max d t.degree) 0

/-- The empty expression evaluates to zero. -/
theorem Expr.eval_nil [CommSemiring R] (opening : O → R) (challenge : C → R)
    (derived : D → R) : (⟨[]⟩ : Expr O D C).eval opening challenge derived = 0 :=
  rfl

/-- Evaluating an expression with one more leading term adds that term's value. -/
theorem Expr.eval_cons [CommSemiring R] (t : Term O D C) (ts : List (Term O D C))
    (opening : O → R) (challenge : C → R) (derived : D → R) :
    (⟨t :: ts⟩ : Expr O D C).eval opening challenge derived =
      t.eval opening challenge derived + (⟨ts⟩ : Expr O D C).eval opening challenge derived := by
  simp [Expr.eval]

end BinaryJoltQed.Protocol
