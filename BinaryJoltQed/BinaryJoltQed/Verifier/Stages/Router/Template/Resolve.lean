import BinaryJoltQed.Verifier.Stages.Router.Template

/-!
# Resolving the symbolic toggles

In a layout context, a symbolic toggle stands for the entries of the sources its source resolves
to (`Toggle.resolve`). The builder of `Template.lean` with symbolic sources gives, after
resolution, the toggles of `Protocol.Routes.laneToggles` in the same order (`toggles_resolve`).
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Template

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open Tables (LaneRouter)

/-- The entries a symbolic toggle stands for in the layout context `ctx`: one `Template.resolve`
and one `map`. Used only in proofs. -/
def Toggle.resolve (ctx : Context) (t : Toggle) : List Entry :=
  (Template.resolve ctx t.src).map fun s => ⟨t.column, s, t.selector⟩

/-- The symbolic sources of a wire resolve to its sources. -/
theorem sources_resolve (ctx : Context) (r : LaneRouter) (v : Variant) (src : Source)
    (bit : Nat) :
    (sources r v src bit).flatMap (resolve ctx) = Routes.sources ctx r v src bit := by
  cases r with
  | variant =>
    cases src <;>
      simp [sources, variantSources, Routes.sources, Routes.variantSources, resolve,
        List.flatMap_map]
    split
    · simp [List.flatMap_map, resolve]
    · simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, resolve]
      rcases ramAddressDigit ctx.widths bit with _ | ⟨⟨s, k⟩, d⟩ <;> rfl
  | _ => simp [sources, Routes.sources, resolve, List.flatMap_map]

section Builder

variable (ctx : Context)

private theorem flatMap_ite {α β : Type} (f : α → List β) (c : Prop) [Decidable c] (l : List α) :
    (if c then l else []).flatMap f = if c then l.flatMap f else [] := by
  split <;> simp

/-- A toggle with a fixed source resolves to its entry. -/
theorem resolve_fixed (column s h : Nat) :
    Toggle.resolve ctx ⟨column, .fixed s, h⟩ = [⟨column, s, h⟩] := rfl

/-- The symbolic toggles of a wire resolve to its toggles. -/
theorem wire_resolve (r : LaneRouter) (column h : Nat) (v : Variant) (w : Wire) :
    (wire r column h v w).flatMap (Toggle.resolve ctx) = Routes.wire ctx r column h v w := by
  simp only [wire, Routes.wire, List.flatMap_map, Toggle.resolve]
  rw [← sources_resolve, List.map_flatMap]

/-- The symbolic toggles of a form resolve to its toggles. -/
theorem form_resolve (r : LaneRouter) (base h : Nat) (v : Variant) (f : Form) :
    (form r base h v f).flatMap (Toggle.resolve ctx) = Routes.form ctx r base h v f := by
  simp only [form, Routes.form, List.flatMap_assoc, wire_resolve]

/-- The symbolic toggles of a carry step resolve to its toggles. -/
theorem carryStep_resolve (base h : Nat) (v : Variant) (forms : List Form) :
    (carryStep base h v forms).flatMap (Toggle.resolve ctx) =
      Routes.carryStep ctx base h v forms := by
  simp only [carryStep, Routes.carryStep, List.flatMap_assoc, List.flatMap_append, flatMap_ite,
    wire_resolve]

/-- The symbolic toggles of a less-than form resolve to its toggles. -/
theorem lessThan_resolve (h : Nat) (v : Variant) (f : Form) :
    (lessThan h v f).flatMap (Toggle.resolve ctx) = Routes.lessThan ctx h v f := by
  simp only [lessThan, Routes.lessThan, List.flatMap_assoc, wire_resolve]

/-- The symbolic toggles of a variant's rails resolve to their toggles. -/
theorem laneRails_resolve (h : Nat) (v : Variant) (rails : Rails) :
    (laneRails h v rails).flatMap (Toggle.resolve ctx) = Routes.laneRails ctx h v rails := by
  cases rails <;>
    simp only [laneRails, Routes.laneRails, List.flatMap_append, List.flatMap_assoc,
      List.flatMap_nil, wire_resolve, form_resolve, carryStep_resolve, lessThan_resolve]

/-- The symbolic toggles of a variant resolve to its toggles. -/
theorem variantToggles_resolve (v : Variant) (h : Nat) :
    (variantToggles v h).flatMap (Toggle.resolve ctx) = Routes.variantToggles ctx v h := by
  simp only [variantToggles, Routes.variantToggles, List.cons_append, List.flatMap_cons,
    List.flatMap_append, List.flatMap_assoc, flatMap_ite, resolve_fixed, wire_resolve,
    form_resolve, laneRails_resolve, List.nil_append]

/-- The symbolic Shift toggles resolve to the Shift toggles. -/
theorem shiftToggles_resolve :
    shiftToggles.flatMap (Toggle.resolve ctx) = Routes.shiftToggles ctx := by
  simp only [shiftToggles, shiftKindToggles, Routes.shiftToggles, List.flatMap_assoc,
    form_resolve]

/-- The symbolic Memory toggles resolve to the Memory toggles. -/
theorem memoryToggles_resolve :
    memoryToggles.flatMap (Toggle.resolve ctx) = Routes.memoryToggles ctx := by
  simp only [memoryToggles, Routes.memoryToggles, List.flatMap_assoc, List.flatMap_append,
    form_resolve]

/-- The symbolic toggles of a Compare block resolve to its toggles. -/
theorem compareBlock_resolve (k : KeyKind) (pos : Nat) :
    (compareBlock k pos).flatMap (Toggle.resolve ctx) = Routes.compareBlock ctx k pos := by
  simp only [compareBlock, Routes.compareBlock, List.flatMap_append, List.flatMap_assoc,
    wire_resolve, List.flatMap_cons, List.flatMap_nil, resolve_fixed, List.append_nil]

/-- The symbolic Compare toggles resolve to the Compare toggles. -/
theorem compareToggles_resolve :
    compareToggles.flatMap (Toggle.resolve ctx) = Routes.compareToggles ctx := by
  simp only [compareToggles, compareKindToggles, Routes.compareToggles, List.flatMap_assoc,
    compareBlock_resolve]

/-- The symbolic toggles of router `r` resolve to its toggles, in order. -/
theorem toggles_resolve (r : LaneRouter) :
    (toggles r).flatMap (Toggle.resolve ctx) = laneToggles ctx r := by
  cases r with
  | variant =>
    simp only [toggles, laneToggles, List.flatMap_assoc, variantToggles_resolve]
  | shift => exact shiftToggles_resolve ctx
  | memory => exact memoryToggles_resolve ctx
  | compare => exact compareToggles_resolve ctx
  | branch => exact form_resolve ctx _ _ _ _ _

end Builder

end BinaryJoltQed.Verifier.Stages.Router.Template
