import BinaryJoltQed.Piop.VirtualOperands.Source
import Mathlib.Data.List.Range

/-!
# Facts about bridge sources

The codes enumerate the sources as $0, \ldots, 20$, so they order the gathers without ties.

## Main results

* `SourceId.all_codes`, `SourceId.mem_all`, `SourceId.code_injective`: the code order.
* `SourceId.all_sorted`: the catalogue strictly increases by code.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

/-- The catalogue lists the codes $0, \ldots, 20$ in order. -/
theorem SourceId.all_codes : SourceId.all.map SourceId.code = List.range 21 := by
  decide

/-- A digit is zero or one. -/
private theorem fin_two (d : Fin 2) : d = 0 ∨ d = 1 := by
  rcases d with ⟨_ | _ | n, h⟩
  · exact .inl rfl
  · exact .inr rfl
  · omega

/-- Every source is in the catalogue. -/
theorem SourceId.mem_all (s : SourceId) : s ∈ SourceId.all := by
  cases s with
  | position d => rcases fin_two d with rfl | rfl <;> decide
  | positionOneHot d => rcases fin_two d with rfl | rfl <;> decide
  | _ => decide

/-- Distinct sources have distinct codes. -/
theorem SourceId.code_injective : Function.Injective SourceId.code := by
  have lookup (s : SourceId) : SourceId.all[s.code]? = some s := by
    cases s with
    | position d => rcases fin_two d with rfl | rfl <;> rfl
    | positionOneHot d => rcases fin_two d with rfl | rfl <;> rfl
    | _ => rfl
  intro a b h
  have found := lookup a
  rw [h, lookup b] at found
  exact (Option.some.inj found).symm

/-- The catalogue strictly increases by code. -/
theorem SourceId.all_sorted : SourceId.all.Pairwise (fun a b => a.code < b.code) := by
  rw [← List.pairwise_map (f := SourceId.code), SourceId.all_codes]
  exact List.pairwise_lt_range

/-- The reflected high registers are word sources, as are the register words they pair with. -/
theorem SourceId.hi_shapes :
    [SourceId.rs1Hi, .rs2Hi, .rdPreHi].map SourceId.shape = [.word, .word, .word] :=
  rfl

end BinaryJoltQed.Piop.VirtualOperands
