import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# The coefficient encoding of the lane rows

`Lane.residual` (`Lane/Relation.lean`) reads the 448 columns of a Boolean lane witness, XORs the
monomial weights $X^k$ of the set columns of each form into a 128-bit word, reads the three words
as elements of Rust's field $\mathbb{F}_{2^{128}}$ (`ConcreteBF128Ghash`) in the polynomial basis,
and forms $A\cdot B+C$. `Tables.laneResidual θ` forms the same row from a field-valued witness
table with the lane factors `Tables.laneA`, `Tables.laneB` and `Tables.laneC`. This file shows
that the two agree when $\theta=X$ (`theta`, the class of the polynomial variable, `Lane.theta 1`)
and the table holds the witness bits on every routed column (`laneResidual_eq_residual`): the
encoding sends XOR to field addition, and the monomial word $X^k$ to $\theta^k$ for $k<5$
(`ofBitVec_theta_pow`).

On the routed witness of a Boolean table this gives, under `RoutedWitnessMatchesWith` for any
route tensor (so in particular under `RoutedWitnessMatches`):

- `laneResidual_routedWitness`: the field row equals `Lane.residual` of `laneWitness` at every
  row and cycle;
- `laneRowsHold_iff_laneResidual`: `LaneRowsHold` is equivalent to the vanishing of
  `Tables.laneResidual` at every row and cycle;
- `laneRowsHold_iff_cycleRelation` (which needs no routing premise): `LaneRowsHold` is
  equivalent to `Lane.CycleRelation` of the lane words of every cycle, by
  `Lane.holds_witness_iff`.

The equality needs a table of bits. On field entries that are not bits the row can vanish for
a reason unrelated to the lane relation: with $\mathrm{LaneC}[i,j]=\theta$, $\mathrm{RdRes}[i,j]=1$
and every other lane input zero, $C[i,j]=\theta+\theta\cdot1=0$ in characteristic two, while the
Boolean witness with only the register residual bit set violates row `i`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open BF128Ghash (ConcreteBF128Ghash ofBitVec)
open Layout (ChunkWidths)
open Tables (PublicRows logKRam logKBytecode RouteTensor)

namespace Encoding

open Lane (Witness Form Entry)

/-- The field element $\theta=X$ of `ConcreteBF128Ghash`, the class of the polynomial variable:
the polynomial-basis word with only coefficient 1 set (`Lane.theta 1`). Rust's lane rows combine
their residual blocks with it (`Tables.laneB`, `Tables.laneC`). -/
def theta : ConcreteBF128Ghash := ofBitVec (Lane.theta 1)

/-- The monomial words $X^k$ of `Lane.residual` are the powers $\theta^k$ for $k<5$, the
components that the lane routes use. -/
theorem ofBitVec_theta_pow (k : Fin 5) : ofBitVec (Lane.theta k.val) = theta ^ k.val := by
  exact (by decide +kernel : ∀ i : Fin 5, ofBitVec (Lane.theta i.val) = theta ^ i.val) k

/-- The form of the 64-column witness block `b` for $1\le b\le6$: `LaneA`, `LaneB`, then
`LaneC` and the three residual blocks (`Lane.routes`). -/
def blockForm : ℕ → Form
  | 1 => .A
  | 2 => .B
  | _ => .C

/-- The monomial component of witness block `b` for $1\le b\le6$: 0 for `LaneA`, `LaneB` and
`LaneC`, then 1, 2 and 3 for the register, RAM and successor residuals (`Lane.routes`). -/
def blockComponent : ℕ → ℕ
  | 4 => 1
  | 5 => 2
  | 6 => 3
  | _ => 0

/-- Every block component is below 5. -/
theorem blockComponent_lt (b : ℕ) : blockComponent b < 5 := by
  unfold blockComponent; split <;> omega

/-- `Lane.entry` in closed form: column $64b+r$ with $1\le b\le6$ enters row $r$ of form
`blockForm b` at component `blockComponent b`. Column 12 enters row 0 of `B`; columns 0–11
enter their own row of `C`. Both small-block routes use component 4. -/
def entrySpec (c : ℕ) : Option Entry :=
  if 64 ≤ c ∧ c < 448 then
    some ⟨blockForm (c / 64), ⟨c % 64, by omega⟩, ⟨blockComponent (c / 64), blockComponent_lt _⟩⟩
  else if c = 12 then some ⟨.B, 0, 4⟩
  else if h : c < 12 then some ⟨.C, ⟨c, by omega⟩, 4⟩
  else none

/-- `Lane.entry` agrees with `entrySpec` on the 448 witness columns. -/
theorem entry_eq_spec : ∀ c : Fin 448, Lane.entry c.val = entrySpec c.val := by
  decide +kernel

/-- The contribution of column `c` to form `f` at row `i` in `Lane.value`: the monomial word of
its component when the column is routed there and set, zero otherwise. -/
private def contribution (z : Witness) (f : Form) (i : Fin 64) (c : ℕ) : BitVec 128 :=
  match Lane.entry c with
  | some e => if e.form = f ∧ e.row = i ∧ z.column c then Lane.theta e.component.val else 0
  | none => 0

/-- `Lane.value` is the XOR of the column contributions. -/
private theorem value_eq (z : Witness) (f : Form) (i : Fin 64) :
    Lane.value z f i = (List.range Lane.columns).foldl (fun acc c => acc ^^^ contribution z f i c) 0 :=
  rfl

/-- The field weight of column `c` in form `f` at row `i`: $\theta^k$ when the column enters row
`i` of `f` at component `k`, zero otherwise. -/
def weight (f : Form) (i : Fin 64) (c : ℕ) : ConcreteBF128Ghash :=
  match entrySpec c with
  | some e => if e.form = f ∧ e.row = i then theta ^ e.component.val else 0
  | none => 0

/-- The polynomial-basis reading of an XOR fold is the field sum of the readings. -/
theorem ofBitVec_foldl_xor (g : ℕ → BitVec 128) (n : ℕ) :
    ofBitVec ((List.range n).foldl (fun acc c => acc ^^^ g c) 0) =
      ∑ c ∈ Finset.range n, ofBitVec (g c) := by
  induction n with
  | zero =>
    rw [List.range_zero, List.foldl_nil, Finset.range_zero, Finset.sum_empty]
    exact BF128Ghash.ofBitVec_toBitVec 0
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, Finset.sum_range_succ, ← ih]
    simp only [List.foldl_cons, List.foldl_nil, BF128Ghash.add_eq_ofBitVec,
      BF128Ghash.toBitVec_ofBitVec]

/-- The polynomial-basis reading of `Lane.value` is the weighted sum of the witness bits:
$\sum_{c<448}\mathrm{weight}(f,i,c)\,z_c$. -/
theorem ofBitVec_value (z : Witness) (f : Form) (i : Fin 64) :
    ofBitVec (Lane.value z f i) =
      ∑ c ∈ Finset.range 448, weight f i c * Tables.ofBool (z.column c) := by
  rw [value_eq, ofBitVec_foldl_xor]
  refine Finset.sum_congr rfl fun c hc => ?_
  unfold contribution weight
  rw [entry_eq_spec ⟨c, Finset.mem_range.mp hc⟩]
  have hzero : ofBitVec 0 = 0 := BF128Ghash.ofBitVec_toBitVec 0
  rcases entrySpec c with _ | e
  · simp only [hzero, zero_mul]
  · dsimp only
    by_cases h : e.form = f ∧ e.row = i
    · cases hz : z.column c
      · have h' : ¬ (e.form = f ∧ e.row = i ∧ false = true) := by simp
        rw [ite_eq_right h', ite_eq_left h, hzero]
        simp [Tables.ofBool]
      · rw [ite_eq_left ⟨h.1, h.2, rfl⟩, ite_eq_left h, ofBitVec_theta_pow]
        simp [Tables.ofBool]
    · have h' : ¬ (e.form = f ∧ e.row = i ∧ z.column c = true) := fun h' => h ⟨h'.1, h'.2.1⟩
      rw [ite_eq_right h', ite_eq_right h, zero_mul, hzero]

/-- Column `c` with $64\le c<448$ lies in block $c/64\in\{1,\dots,6\}$. -/
private theorem block_cases (c : ℕ) (hc : c < 448) (h64 : 64 ≤ c) :
    c / 64 = 1 ∨ c / 64 = 2 ∨ c / 64 = 3 ∨ c / 64 = 4 ∨ c / 64 = 5 ∨ c / 64 = 6 := by
  omega

/-- The weight of a column $64\le c<448$: the power of its block's component in row $c\bmod64$
of its block's form. -/
theorem weight_of_ge (f : Form) (i : Fin 64) (c : ℕ) (h : 64 ≤ c) (hc : c < 448) :
    weight f i c = if blockForm (c / 64) = f ∧ c % 64 = i.val then
      theta ^ blockComponent (c / 64) else 0 := by
  unfold weight entrySpec
  rw [ite_eq_left ⟨h, hc⟩]
  simp only [Fin.ext_iff]

/-- The small block contributes $\theta^4$ at the row and form selected by its route. -/
theorem weight_of_lt (f : Form) (i : Fin 64) (c : ℕ) (h : c < 64) :
    weight f i c =
      if c = 12 then (if Form.B = f ∧ 0 = i.val then theta ^ 4 else 0)
      else if c < 12 then (if Form.C = f ∧ c = i.val then theta ^ 4 else 0)
      else 0 := by
  unfold weight entrySpec
  rw [ite_eq_right (show ¬ (64 ≤ c ∧ c < 448) by omega)]
  by_cases hb : c = 12
  · rw [ite_eq_left hb, ite_eq_left hb]
    simp only [Fin.ext_iff]
    rfl
  rw [ite_eq_right hb, ite_eq_right hb]
  by_cases hw : c < 12
  · rw [dite_eq_left hw, ite_eq_left hw]
    simp only [Fin.ext_iff]
    rfl
  · rw [dite_eq_right hw, ite_eq_right hw]

/-- The weight of a column $c\ge448$ is zero. -/
theorem weight_of_large (f : Form) (i : Fin 64) (c : ℕ) (h : 448 ≤ c) : weight f i c = 0 := by
  unfold weight entrySpec
  rw [ite_eq_right (show ¬ (64 ≤ c ∧ c < 448) by omega), ite_eq_right (show c ≠ 12 by omega),
    dite_eq_right (show ¬ c < 12 by omega)]

/-- The weights of form `A` select the `LaneA` block: $\mathrm{weight}(A,i,c)=[c=64+i]$. -/
theorem weight_A (i : Fin 64) (c : ℕ) : weight .A i c = if c = 64 + i.val then 1 else 0 := by
  rcases lt_or_ge c 64 with h | h
  · rw [weight_of_lt _ _ _ h]
    simp only [reduceCtorEq, false_and, ↓reduceIte]
    split_ifs <;> first | (exfalso; omega) | simp
  rcases lt_or_ge c 448 with hc | hc
  · rw [weight_of_ge _ _ _ h hc]
    rcases block_cases c hc h with hb | hb | hb | hb | hb | hb <;>
      simp only [hb, blockForm, blockComponent, reduceCtorEq, false_and,
        true_and, ↓reduceIte] <;>
      split_ifs <;> first | (exfalso; omega) | simp
  · rw [weight_of_large _ _ _ hc]
    split_ifs <;> first | (exfalso; omega) | simp

/-- The weights of form `B` select the `LaneB` block and, in row 0, the `RightKeyBit` column
with weight $\theta^4$. -/
theorem weight_B (i : Fin 64) (c : ℕ) :
    weight .B i c = (if c = 128 + i.val then 1 else 0) +
      theta ^ 4 * (if i.val = 0 then 1 else 0) * (if c = 12 then 1 else 0) := by
  rcases lt_or_ge c 64 with h | h
  · rw [weight_of_lt _ _ _ h, ite_eq_right (show c ≠ 128 + i.val by omega)]
    by_cases key : c = 12
    · simp [key, eq_comm]
    · simp [key, ite_self]
  rw [ite_eq_right (show c ≠ 12 by omega), mul_zero, add_zero]
  rcases lt_or_ge c 448 with hc | hc
  · rw [weight_of_ge _ _ _ h hc]
    rcases block_cases c hc h with hb | hb | hb | hb | hb | hb <;>
      simp only [hb, blockForm, blockComponent, reduceCtorEq, false_and, true_and, ↓reduceIte,
        pow_zero] <;>
      split_ifs <;> first | rfl | omega
  · rw [weight_of_large _ _ _ hc, ite_eq_right (by omega)]

/-- Form `C` selects the `LaneC` block with weight 1 and the register, RAM and successor residual
blocks with weights $\theta$, $\theta^2$, $\theta^3$. With weight $\theta^4$ it selects
`LessThan` in row 0 and control columns 1–11 in rows 1–11, respectively. -/
theorem weight_C (i : Fin 64) (c : ℕ) :
    weight .C i c = (if c = 192 + i.val then 1 else 0) + theta * (if c = 256 + i.val then 1 else 0) +
      theta ^ 2 * (if c = 320 + i.val then 1 else 0) + theta ^ 3 * (if c = 384 + i.val then 1 else 0) +
      theta ^ 4 * (if i.val < 12 ∧ c = i.val then 1 else 0) := by
  rcases lt_or_ge c 64 with h | h
  · rw [weight_of_lt _ _ _ h, ite_eq_right (show c ≠ 192 + i.val by omega),
      ite_eq_right (show c ≠ 256 + i.val by omega), ite_eq_right (show c ≠ 320 + i.val by omega),
      ite_eq_right (show c ≠ 384 + i.val by omega)]
    simp only [reduceCtorEq, false_and, true_and, ↓reduceIte]
    split_ifs <;> first | (exfalso; omega) | simp
  rcases lt_or_ge c 448 with hc | hc
  · rw [weight_of_ge _ _ _ h hc,
      ite_eq_right (show ¬ (i.val < 12 ∧ c = i.val) by omega)]
    have e1 : (c = 192 + i.val) ↔ (c / 64 = 3 ∧ c % 64 = i.val) := by omega
    have e2 : (c = 256 + i.val) ↔ (c / 64 = 4 ∧ c % 64 = i.val) := by omega
    have e3 : (c = 320 + i.val) ↔ (c / 64 = 5 ∧ c % 64 = i.val) := by omega
    have e4 : (c = 384 + i.val) ↔ (c / 64 = 6 ∧ c % 64 = i.val) := by omega
    rcases block_cases c hc h with hb | hb | hb | hb | hb | hb <;>
      by_cases hr : c % 64 = i.val <;>
      simp [hb, hr, e1, e2, e3, e4, blockForm, blockComponent]
  · rw [weight_of_large _ _ _ hc, ite_eq_right (show c ≠ 192 + i.val by omega),
      ite_eq_right (show c ≠ 256 + i.val by omega), ite_eq_right (show c ≠ 320 + i.val by omega),
      ite_eq_right (show c ≠ 384 + i.val by omega),
      ite_eq_right (show ¬ (i.val < 12 ∧ c = i.val) by omega)]
    simp

/-- The `A` form value of a witness, read in the polynomial basis, is its `LaneA` bit. -/
theorem ofBitVec_value_A (z : Witness) (i : Fin 64) :
    ofBitVec (Lane.value z .A i) = Tables.ofBool (z.column (64 + i.val)) := by
  have hi : 64 + i.val < 448 := by omega
  simp [ofBitVec_value, weight_A, hi]

/-- The `B` form value of a witness, read in the polynomial basis, is its `LaneB` bit plus, in
row 0, $\theta^4$ times its `RightKeyBit`. -/
theorem ofBitVec_value_B (z : Witness) (i : Fin 64) :
    ofBitVec (Lane.value z .B i) = Tables.ofBool (z.column (128 + i.val)) +
      theta ^ 4 * (if i.val = 0 then 1 else 0) * Tables.ofBool (z.column 12) := by
  have hi : 128 + i.val < 448 := by omega
  simp [ofBitVec_value, weight_B, hi, add_mul, Finset.sum_add_distrib]

/-- The `C` form value of a witness, read in the polynomial basis, is its `LaneC` bit plus
$\theta$, $\theta^2$, $\theta^3$ times its register, RAM and successor residual bits, and
$\theta^4$ times `LessThan` at row 0 or the control bit at rows 1–11. -/
theorem ofBitVec_value_C (z : Witness) (i : Fin 64) :
    ofBitVec (Lane.value z .C i) = Tables.ofBool (z.column (192 + i.val)) +
      theta * Tables.ofBool (z.column (256 + i.val)) +
      theta ^ 2 * Tables.ofBool (z.column (320 + i.val)) +
      theta ^ 3 * Tables.ofBool (z.column (384 + i.val)) +
      theta ^ 4 * (if i.val < 12 then Tables.ofBool (z.column i.val) else 0) := by
  have h1 : 192 + i.val < 448 := by omega
  have h2 : 256 + i.val < 448 := by omega
  have h3 : 320 + i.val < 448 := by omega
  have h4 : 384 + i.val < 448 := by omega
  by_cases hw : i.val < 12
  · have h5 : i.val < 448 := by omega
    simp [ofBitVec_value, weight_C, hw, h1, h2, h3, h4, h5, add_mul, Finset.sum_add_distrib]
  · simp [ofBitVec_value, weight_C, hw, h1, h2, h3, h4, add_mul, Finset.sum_add_distrib]

end Encoding

open Encoding

section Residual

variable {T : ℕ}

/-- **Coefficient encoding of one lane row.** If a witness table `Z` over Rust's field holds the
bits of the lane witness `z` on every routed column at cycle `j` (`routedColumn`, as
`RoutedWitnessMatches` states for the routed witness), then the field row
$A[i,j]B[i,j]+C[i,j]$ (`Tables.laneResidual` at $\theta=X$) is `Lane.residual z i` for every row
`i`. -/
theorem laneResidual_eq_residual (Z : Fin 448 → Fin T → ConcreteBF128Ghash) (z : Lane.Witness)
    (j : Fin T) (hZ : ∀ c, routedColumn c → Z c j = Tables.ofBool (z.column c.val)) (i : Fin 64) :
    Tables.laneResidual theta Z i j = Lane.residual z i := by
  have hr : ∀ (n : ℕ) (h : n < 448), (n ≤ 12 ∨ 64 ≤ n) →
      Z ⟨n, h⟩ j = Tables.ofBool (z.column n) := fun n h hc => hZ ⟨n, h⟩ hc
  have hs : Tables.laneSmallC Z i j =
      (if i.val < 12 then Tables.ofBool (z.column i.val) else 0) := by
    unfold Tables.laneSmallC
    by_cases hw : i.val < Lane.rightKeyBitColumn
    · rw [ite_eq_left hw, ite_eq_left (show i.val < 12 from hw)]
      exact hZ _ (Or.inl (Nat.le_of_lt hw))
    · rw [ite_eq_right hw, ite_eq_right (show ¬ i.val < 12 from hw)]
  unfold Tables.laneResidual Tables.laneA Tables.laneB Tables.laneC Lane.residual
  rw [hs]
  simp only [Lane.rightKeyBitColumn]
  rw [ofBitVec_value_A, ofBitVec_value_B, ofBitVec_value_C,
    hr (64 + i.val) (by omega) (by omega), hr (128 + i.val) (by omega) (by omega),
    hr 12 (by omega) (by omega), hr (192 + i.val) (by omega) (by omega),
    hr (256 + i.val) (by omega) (by omega), hr (320 + i.val) (by omega) (by omega),
    hr (384 + i.val) (by omega) (by omega)]

variable (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64)

/-- Two Boolean tables with the same embedding into a nontrivial ring are equal. -/
theorem boolBits_eq_of_embed {R : Type*} [CommRing R] [Nontrivial R]
    {b₁ b₂ : Fin T → Fin 256 → Bool}
    (h : ∀ j c, (Tables.ofBool (b₁ j c) : R) = Tables.ofBool (b₂ j c)) : b₁ = b₂ := by
  funext j c
  have := h j c
  cases h₁ : b₁ j c <;> cases h₂ : b₂ j c <;> simp_all [Tables.ofBool]

/-- Under `RoutedWitnessMatchesWith` for a route tensor `route` (`RoutedWitnessMatches` is the
case of the protocol's tensor) on the embedding of a Boolean table into Rust's field, the field
row $A[i,j]B[i,j]+C[i,j]$ of the routed witness (`Tables.laneResidual` at $\theta=X$) is
`Lane.residual` of the lane witness `laneWitness` of the table, at every row `i` and cycle
`j`. -/
theorem laneResidual_routedWitness (route : RouteTensor)
    (h : RoutedWitnessMatchesWith widths (fun j y => (Tables.ofBool (boolBits j y) : ConcreteBF128Ghash))
      pub lowestAddress route) (i : Fin 64) (j : Fin T) :
    Tables.laneResidual theta
        (Tables.routedWitness widths (fun j y => Tables.ofBool (boolBits j y)) pub route) i j =
      Lane.residual (laneWitness boolBits widths pub lowestAddress j) i := by
  obtain ⟨b, hb, hZ⟩ := h
  obtain rfl := boolBits_eq_of_embed (R := ConcreteBF128Ghash) hb
  exact laneResidual_eq_residual _ _ j (fun c hc => hZ c hc j) i

/-- `LaneRowsHold` on the embedding of a Boolean table says exactly that the lane relation
`Lane.CycleRelation` holds for the lane words `Rv64i.laneWords` of every cycle, read from the
table by `laneRow`, `laneBase` and `laneParts` (`Lane.holds_witness_iff`). This needs no routing
premise. -/
theorem laneRowsHold_iff_cycleRelation {R : Type*} [CommRing R] [Nontrivial R] :
    LaneRowsHold widths (fun j y => (Tables.ofBool (boolBits j y) : R)) pub lowestAddress ↔
      ∀ j : Fin T, Lane.CycleRelation (Rv64i.laneWords lowestAddress (laneRow boolBits widths pub j)
        (laneBase boolBits widths pub j) (laneParts boolBits widths j)) := by
  constructor
  · rintro ⟨b, hb, hrows⟩ j
    obtain rfl := boolBits_eq_of_embed (R := R) hb
    exact (Lane.holds_witness_iff _).mp (hrows j)
  · intro h
    exact ⟨boolBits, fun _ _ => rfl, fun j => (Lane.holds_witness_iff _).mpr (h j)⟩

/-- Under `RoutedWitnessMatchesWith`, `LaneRowsHold` on the embedding of a Boolean table into Rust's
field is equivalent to the vanishing of the field rows of the routed witness,
$A[i,j]B[i,j]+C[i,j]=0$ at every row `i` and cycle `j` (`Tables.laneResidual` at $\theta=X$). -/
theorem laneRowsHold_iff_laneResidual (route : RouteTensor)
    (h : RoutedWitnessMatchesWith widths (fun j y => (Tables.ofBool (boolBits j y) : ConcreteBF128Ghash))
      pub lowestAddress route) :
    LaneRowsHold widths (fun j y => (Tables.ofBool (boolBits j y) : ConcreteBF128Ghash)) pub
        lowestAddress ↔
      ∀ (i : Fin 64) (j : Fin T), Tables.laneResidual theta
        (Tables.routedWitness widths (fun j y => Tables.ofBool (boolBits j y)) pub route) i j = 0 := by
  simp only [laneResidual_routedWitness boolBits widths pub lowestAddress route h]
  constructor
  · rintro ⟨b, hb, hrows⟩ i j
    obtain rfl := boolBits_eq_of_embed (R := ConcreteBF128Ghash) hb
    exact hrows j i
  · intro hz
    exact ⟨boolBits, fun _ _ => rfl, fun j i => hz i j⟩

/-- Under `RoutedWitnessMatchesWith`, the vanishing of the field rows of the routed witness over
Rust's field at every row and cycle is equivalent to `Lane.CycleRelation` of the lane words of
every cycle. -/
theorem laneResidual_iff_cycleRelation (route : RouteTensor)
    (h : RoutedWitnessMatchesWith widths (fun j y => (Tables.ofBool (boolBits j y) : ConcreteBF128Ghash))
      pub lowestAddress route) :
    (∀ (i : Fin 64) (j : Fin T), Tables.laneResidual theta
        (Tables.routedWitness widths (fun j y => Tables.ofBool (boolBits j y)) pub route) i j = 0) ↔
      ∀ j : Fin T, Lane.CycleRelation (Rv64i.laneWords lowestAddress (laneRow boolBits widths pub j)
        (laneBase boolBits widths pub j) (laneParts boolBits widths j)) :=
  (laneRowsHold_iff_laneResidual boolBits widths pub lowestAddress route h).symm.trans
    (laneRowsHold_iff_cycleRelation boolBits widths pub lowestAddress)

end Residual

end BinaryJoltQed.Protocol
