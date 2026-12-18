import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Protocol.Correspondence.SpartanOuter

/-!
# `openingValue` is the executable layer's opening value

`Protocol/Correspondence/SpartanOuter.lean` reads the openings of a member through
`openingValue`, which the protocol layer defines without importing the executable layer. These
theorems check that it is the value every executable opening function is specified against: on a
polynomial with a table and a point of the table's arity, it is `BooleanTable.extension`, and
`specOpening` returns it. Otherwise it is zero and `specOpening` returns `none`.
-/

namespace BinaryJoltQed.Tests.Exec.OpeningValue

open BinaryJoltQed Protocol Exec

variable {F : Type} [Field F] [CharP F 2]

/-- On a polynomial whose table is `t`, `openingValue` at a point of the table's arity is the
executable layer's `BooleanTable.extension`. -/
theorem openingValue_eq_extension (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F)
    {o : OpeningId} {t : BooleanTable F} (h : PolynomialId.table ctx B o.polynomial = some t)
    (u : Fin t.arity → F) : openingValue ctx B u o = BooleanTable.extension t u := by
  unfold openingValue
  rw [h]
  exact dite_eq_left rfl

/-- On a polynomial whose table is `t`, `specOpening` at the array of a point of the table's
arity returns `openingValue`. -/
theorem specOpening_eq_openingValue (ctx : EvalContext F) (B : Fin (2 ^ ctx.logT) → Fin 256 → F)
    {o : OpeningId} {t : BooleanTable F} (h : PolynomialId.table ctx B o.polynomial = some t)
    (u : Fin t.arity → F) :
    specOpening (PolynomialId.table ctx B o.polynomial) (Array.ofFn u) =
      some (openingValue ctx B u o) := by
  rw [openingValue_eq_extension ctx B h u, h, specOpening_ofFn]

/-- When the polynomial has no table, or the point's length differs from the table's arity,
`openingValue` is zero and `specOpening` returns `none`. -/
theorem openingValue_eq_zero_of_specOpening_none (ctx : EvalContext F)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → F) {o : OpeningId} {n : ℕ} (u : Fin n → F)
    (h : ∀ t, PolynomialId.table ctx B o.polynomial = some t → t.arity ≠ n) :
    openingValue ctx B u o = 0 ∧
      specOpening (PolynomialId.table ctx B o.polynomial) (Array.ofFn u) = none := by
  unfold openingValue specOpening
  cases ht : PolynomialId.table ctx B o.polynomial with
  | none => exact ⟨rfl, rfl⟩
  | some t =>
    have hn := h t ht
    refine ⟨dite_eq_right hn, dite_eq_right ?_⟩
    rw [Array.size_ofFn]
    exact fun e => hn e.symm

end BinaryJoltQed.Tests.Exec.OpeningValue
