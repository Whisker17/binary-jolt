import BinaryJoltQed.Exec.Routers
import BinaryJoltQed.Protocol.Constraints.Encoding
import BinaryJoltQed.Verifier.Stages.Router.Template.Groups
import BinaryJoltQed.Verifier.Stages.Router.Template.Patterns
import BinaryJoltQed.Verifier.Stages.Router.Weights.Sums

/-!
# The evaluator's sums over packed data

Over a commutative ring of characteristic 2, with the shared tables of `Exec.Points` `pts`
(`ptsTables`):
- `srcTable_getD`: the source `eq` table of router `r` at $s$ is $L[s \bmod 64] \cdot
  H_r[\lfloor s / 64 \rfloor]$, since every router's first six source slots are $x_0, \dots, x_5$;
- `columnWeights_block`: the column weight of $64b + a$ is $\beta_b \cdot \ell_b[a]$, from
  `Encoding.entry_eq_spec`;
- `evalPacked_eq`: `fixedSum` over packed groups is the
  sum of `entryWeight` over the entries of the decoded groups;
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Weights

open BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Exec (eqTable slotPoint laneEntry sourceSlots selectSlots columnWeights
  powNat)
open Template (Packed PackedPattern PackedPatternGroup Ref Group)

variable {R : Type} [CommRing R] [Inhabited R]

/-- The shared tables at the points of `pts`, with $\theta^k$ as `powNat pts.θ k`. Used only in
proofs. -/
def ptsTables (pts : Exec.Points R) : Tables R :=
  tables pts.x pts.ρ₁ pts.laneA pts.laneB (powNat pts.θ)

/-- The source `eq` table of router `r` at `pts`. Used only in proofs. -/
def srcTable (pts : Exec.Points R) (r : Router) : Array R :=
  eqTable (slotPoint pts.x (sourceSlots r))

/-- The table $H_r$ of router `r` at `pts`. Used only in proofs. -/
def highTable (pts : Exec.Points R) (r : Router) : Array R :=
  eqTable (slotPoint pts.x (highSlots r))

/-- The table $S_r$ of router `r` at `pts`. Used only in proofs. -/
def selTable (pts : Exec.Points R) (r : Router) : Array R :=
  eqTable (slotPoint pts.x (selectSlots r))

/-- The summand of `Exec.entrySum` at entry `e` for router `r`. Used only in proofs. -/
def entryWeight (pts : Exec.Points R) (r : Router) (e : Entry) : R :=
  (columnWeights pts).getD e.column 0 * (srcTable pts r).getD e.source 0 *
    (selTable pts r).getD e.selector 0

/-! ## The two lane facts -/

/-- Every router's source slots start with `lowSlots`. -/
theorem sourceSlots_split (r : Router) : sourceSlots r = lowSlots ++ highSlots r := by
  cases r <;> rfl

omit [CommRing R] [Inhabited R] in
theorem slotPoint_append {α : Type} [Zero α] [Inhabited α] (x : Array α) (l₁ l₂ : List Nat) :
    slotPoint x (l₁ ++ l₂) = slotPoint x l₁ ++ slotPoint x l₂ := by
  simp [slotPoint]

omit [CommRing R] [Inhabited R] in
theorem size_slotPoint {α : Type} [Zero α] [Inhabited α] (x : Array α) (l : List Nat) :
    (slotPoint x l).size = l.length := by
  simp [slotPoint]

/-- The source table of router `r` at $s$ is $L[s \bmod 64] \cdot H_r[\lfloor s / 64 \rfloor]$. -/
theorem srcTable_getD [CharP R 2] (pts : Exec.Points R) (r : Router) (k : Nat) :
    (srcTable pts r).getD k 0 =
      (ptsTables pts).low.getD (k % 64) 0 * (highTable pts r).getD (k / 64) 0 := by
  have hl : (slotPoint pts.x lowSlots).size = 6 := by simp [size_slotPoint, lowSlots]
  have hb : 2 ^ ((slotPoint pts.x lowSlots).size + (slotPoint pts.x (highSlots r)).size) <
      USize.size := by
    rw [size_slotPoint, size_slotPoint]
    exact Exec.two_pow_lt_usize (by cases r <;> decide)
  rw [srcTable, sourceSlots_split, slotPoint_append, eqTable_getD_append _ _ hb, hl,
    show (2 : Nat) ^ 6 = 64 by norm_num]
  simp only [ptsTables, tables, highTable]

/-- Column $64b + a$ of block $1 \le b < 7$ enters row $a$ of form `blockForm b` at component
`blockComponent b`. -/
theorem laneEntry_block {b a : Nat} (h1 : 1 ≤ b) (h7 : b < 7) (ha : a < 64) :
    laneEntry (64 * b + a) = some (Encoding.blockForm b, ⟨a, ha⟩,
      ⟨Encoding.blockComponent b, Encoding.blockComponent_lt b⟩) := by
  rw [Exec.laneEntry_eq, Encoding.entry_eq_spec ⟨64 * b + a, by omega⟩]
  have hd : (64 * b + a) / 64 = b := by omega
  have hm : (64 * b + a) % 64 = a := by omega
  simp [Encoding.entrySpec, hd, hm, show 64 ≤ 64 * b + a by omega,
    show 64 * b + a < 448 by omega]

omit [Inhabited R] in
theorem getD_ofFn' {n : Nat} (u : Fin n → R) (i : Nat) (hi : i < n) :
    (Array.ofFn u).getD i 0 = u ⟨i, hi⟩ := by
  rw [Exec.getD_ofFn]
  simp [Routes.extend, hi]

/-- The column weight of $64b + a$ is $\beta_b \cdot \ell_b[a]$. -/
theorem columnWeights_block (pts : Exec.Points R) (b a : Nat) (ha : a < 64) :
    (columnWeights pts).getD (64 * b + a) 0 =
      blockScale pts.laneA pts.laneB (powNat pts.θ) b * ((ptsTables pts).ell b).getD a 0 := by
  unfold columnWeights
  rw [Exec.getD_ofFn]
  unfold Routes.extend
  by_cases hb : b < 7
  · rw [dite_eq_left (by omega)]
    rcases Nat.eq_zero_or_pos b with rfl | hb1
    · simp only [Nat.mul_zero, Nat.zero_add, blockScale, one_mul, ptsTables, tables, Tables.ell,
        ↓reduceIte]
      rw [getD_ofFn' _ _ ha]
      rfl
    · have he := laneEntry_block hb1 hb ha
      simp only [Exec.columnWeight, he, ptsTables, tables, Tables.ell,
        show b ≠ 0 by omega, ↓reduceIte]
      obtain rfl | rfl | rfl | rfl | rfl | rfl :
          b = 1 ∨ b = 2 ∨ b = 3 ∨ b = 4 ∨ b = 5 ∨ b = 6 := by omega
      all_goals rfl
  · rw [dite_eq_right (by omega)]
    obtain ⟨n, rfl⟩ : ∃ n, b = n + 7 := ⟨b - 7, by omega⟩
    simp [blockScale]

/-- Entry $64a + f$ of the product table of block `b` is $\ell_b[a] \cdot L[f]$. -/
theorem prod_getD (pts : Exec.Points R) (b c : Nat) (hc : c < 4096) :
    ((ptsTables pts).prod b).getD c 0 =
      ((ptsTables pts).ell b).getD (c / 64) 0 * (ptsTables pts).low.getD (c % 64) 0 := by
  unfold Tables.prod Tables.ell
  split <;> simp only [ptsTables, tables, getD_ofFn' _ _ hc]

/-- The scale table holds `blockScale`, which is zero from block 7 on. -/
theorem scales_getD (pts : Exec.Points R) (b : Nat) :
    (ptsTables pts).scales.getD b 0 = blockScale pts.laneA pts.laneB (powNat pts.θ) b := by
  by_cases hb : b < 7
  · simp only [ptsTables, tables, getD_ofFn' _ _ hb]
  · obtain ⟨n, rfl⟩ : ∃ n, b = n + 7 := ⟨b - 7, by omega⟩
    simp [ptsTables, tables, Array.getD_eq_getD_getElem?, blockScale]

/-! ## Groups -/

variable [CharP R 2]

/-- The term of one packed group is the sum of `entryWeight` over its decoded entries. -/
theorem groupTerm_eq (pts : Exec.Points R) (r : Router) (p : Packed) :
    (ptsTables pts).scales.getD p.colBlock 0 * (highTable pts r).getD p.srcBlock 0 *
        ((selTable pts r).getD p.selector 0 *
          sumPacked (fun c => ((ptsTables pts).prod p.colBlock).getD c 0) p.count p.words 0) =
      ((Group.entries p.decode).map (entryWeight pts r)).sum := by
  rw [sumPacked_eq, zero_add, ← List.sum_map_mul_left, ← List.sum_map_mul_left]
  simp only [Group.entries, Template.Packed.decode, List.map_map]
  refine congrArg List.sum (List.map_congr_left fun c hc => ?_)
  have hc := lt_of_mem_unpackCodes hc
  have hd : c / 64 % 64 = c / 64 := Nat.mod_eq_of_lt (by omega)
  simp only [Function.comp_apply, entryWeight, Template.Cell.ofCode, hd,
    columnWeights_block pts _ _ (by omega : c / 64 < 64), srcTable_getD,
    show (64 * p.srcBlock + c % 64) % 64 = c % 64 by omega,
    show (64 * p.srcBlock + c % 64) / 64 = p.srcBlock by omega, prod_getD pts _ _ hc]
  rw [scales_getD]
  ring

/-- `fixedSum` over packed groups is the sum of `entryWeight` over the entries of the decoded
groups. -/
theorem evalPacked_eq (pts : Exec.Points R) (r : Router) (ps : List Packed) :
    fixedSum (ptsTables pts) (highTable pts r) (selTable pts r) ps =
      (((Template.decode ps).flatMap Group.entries).map (entryWeight pts r)).sum := by
  rw [fixedSum, runTotal_eq, Template.decode, List.flatMap_map, Template.sum_map_flatMap]
  exact congrArg List.sum (List.map_congr_left fun p _ => groupTerm_eq pts r p)

end BinaryJoltQed.Verifier.Stages.Router.Weights
