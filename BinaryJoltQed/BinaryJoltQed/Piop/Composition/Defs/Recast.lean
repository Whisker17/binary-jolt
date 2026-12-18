import ArkLib.Interactive.Choreo.Composition

/-!
# Running a script in a window fixed in advance

`Choreo.recast` reads a script at a provably equal specification, so that a composed protocol
can fix the specification of every move in advance while each script computes its own. This file
uses only ArkLib definitions.

When a script computes its specification from the outputs of earlier scripts, the fixed window
and the script's specification are equal by a proof, not by definition. A `run` line then binds
the recast script inside its window:

```
protocol
  input x
  run y ← fun _ => (first x).recast firstWindow
  run fun _ => (second y).recast secondWindow
```

The continuation of `Choreo.bind` has one specification for every output, so the windows after
a line never depend on what the line outputs.

## Main definitions

* `Choreo.recast` reads a script at a provably equal specification.

## Main results

* `PFunctor.FreeM.append_const_eq_of_path`: a path through the first tree recovers the tree
  grafted at its leaves.
* `Choreo.bind_recast`: recasting the first script recasts the bound script.
* `Choreo.bind_heq`: two binds of one script agree when their continuations agree wherever
  their specifications are equal. A continuation that no path reaches is never compared.
-/

namespace PFunctor.FreeM

universe uA uB v w

variable {P : PFunctor.{uA, uB}} {α : Type v} {β : Type w}

/-- A path through the first tree reaches a leaf, where both grafts show their tree. -/
theorem append_const_eq_of_path : {first : FreeM P α} → {tail tail' : FreeM P β} →
    (first.append fun _ => tail) = (first.append fun _ => tail') → Path first → tail = tail'
  | .pure _, _, _, same, _ => same
  | .liftBind _ _, _, _, same, ⟨direction, path⟩ => by
    injection same with _ children
    exact append_const_eq_of_path (congrFun children direction) path

end PFunctor.FreeM

namespace Interactive.Choreo

open Interaction PFunctor FreeM

variable {m : Mode} {c : OracleScope} {Mid Out : OracleBundle} {P Q R StmtMid StmtOut : Type}

/-- Read a script at a provably equal specification. -/
def recast {p p' : m.Tree} (same : p = p') (script : Choreo m c Out P Q StmtOut p) :
    Choreo m c Out P Q StmtOut p' :=
  same ▸ script

/-- Recasting changes only the type of a script. -/
theorem recast_heq {p p' : m.Tree} (same : p = p') (script : Choreo m c Out P Q StmtOut p) :
    HEq (script.recast same) script := by
  subst same
  rfl

/-- Recasting the first script recasts the bound script along the same equation. -/
theorem bind_recast {p₁ p₁' p₂ : m.Tree} (same : p₁ = p₁') (s₁ : Choreo m c Mid P Q StmtMid p₁)
    (s₂ : StmtMid → Choreo m (.base Mid) Out Q R StmtOut p₂) :
    (s₁.recast same).bind s₂ =
      (s₁.bind s₂).recast (congrArg (fun first => FreeM.append first fun _ => p₂) same) := by
  subst same
  rfl

/-- Continuation families with equal specifications that agree at every path and statement
give the same bound script. -/
theorem bindPath_heq {p₁ : m.Tree} {p₂ p₂' : Path p₁ → m.Tree}
    (s₁ : Choreo m c Mid P Q StmtMid p₁)
    (s₂ : (path : Path p₁) → StmtMid → Choreo m (.base Mid) Out Q R StmtOut (p₂ path))
    (s₂' : (path : Path p₁) → StmtMid → Choreo m (.base Mid) Out Q R StmtOut (p₂' path))
    (same : p₂ = p₂') (agree : ∀ path mid, HEq (s₂ path mid) (s₂' path mid)) :
    HEq (s₁.bindPath s₂) (s₁.bindPath s₂') := by
  subst same
  obtain rfl : s₂ = s₂' := funext fun path => funext fun mid => eq_of_heq (agree path mid)
  rfl

/-- Two binds of one script agree when the bound specifications are equal and the
continuations agree once their specifications are equal. If no path completes the first
script, its continuation is never reached and the two specifications need not be equal. -/
theorem bind_heq {p₁ tail tail' : m.Tree} (s₁ : Choreo m c Mid P Q StmtMid p₁)
    (s₂ : StmtMid → Choreo m (.base Mid) Out Q R StmtOut tail)
    (s₂' : StmtMid → Choreo m (.base Mid) Out Q R StmtOut tail')
    (same : (p₁.append fun _ => tail) = p₁.append fun _ => tail')
    (agree : tail = tail' → ∀ mid, HEq (s₂ mid) (s₂' mid)) :
    HEq (s₁.bind s₂) (s₁.bind s₂') :=
  bindPath_heq s₁ (fun _ => s₂) (fun _ => s₂')
    (funext fun path => FreeM.append_const_eq_of_path same path)
    fun path => agree (FreeM.append_const_eq_of_path same path)

end Interactive.Choreo
