import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Cube
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Position
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Forms

/-!
# Sums over occupied slots and logical columns

The query is a sum over occupied slots of weighted logical columns, with zero contribution from
padded columns.
-/

namespace BinaryJoltQed.Piop.Integer.Records.LayoutProof

variable {R : Type} [CommRing R] {l : MLayout}

/-- Sum the contribution of each occupied slot, with zero for unassigned slots. -/
def slotSum (l : MLayout) (f : ℕ → MOpcode → R) : R :=
  ∑ s ∈ Finset.range (2 ^ l.logSlots), ((l.slotRecord s).map fun a => f s a.1).getD 0

/-- Outside the packed prefix no interval matches the search. -/
private theorem no_match {α : Type} {xs : List α} {off lg : α → ℕ} {limit s : ℕ}
    (p : Packed xs off lg limit) (hs : (xs.map fun x => 2 ^ lg x).sum ≤ s) :
    (xs.find? fun x => decide (off x ≤ s ∧ s < off x + 2 ^ lg x)) = none := by
  apply List.find?_eq_none.mpr
  intro x hx hit
  have h : s ∈ xs.flatMap (fun a => span (off a) (2 ^ lg a)) :=
    List.mem_flatMap.mpr ⟨x, hx, mem_span.mpr (of_decide_eq_true hit)⟩
  rw [p.cover, List.mem_range] at h
  omega

/-- Sum the per-class slots block by block. -/
theorem sum_blocks {rs : List Rectangle} (hp : l.placement = .perClass rs)
    (ha : l.Admitted) (f : ℕ → MOpcode → R) :
    slotSum l f = (l.blocks.map fun b =>
      ∑ j ∈ Finset.range (2 ^ b.logCapacity), f (b.offset + j) b.opcode).sum := by
  obtain ⟨_, pack, _⟩ := per_geometry hp ha
  unfold slotSum
  rw [pack.sum]
  · congr 1
    apply List.map_congr_left
    intro b hb
    obtain ⟨i, get⟩ := List.mem_iff_getElem?.mp hb
    apply Finset.sum_congr rfl
    intro j hj
    rw [slot_block hp ha get (Finset.mem_range.mp hj)]
    rfl
  · intro s hs
    have miss := List.find?_eq_none.mp (no_match pack hs)
    have index : (l.blocks.findIdx? fun block =>
        decide (block.offset ≤ s ∧ s < block.offset + 2 ^ block.logCapacity)) = none :=
      List.findIdx?_eq_none_iff.mpr fun x hx => Bool.eq_false_iff.mpr (miss x hx)
    simp only [MLayout.slotRecord, hp, index, Option.bind_none, Option.map_none, Option.getD_none]

/-- Sum the shared slots tile by tile. -/
theorem sum_tiles {w : ℕ} {ts : List SharedTile} (hp : l.placement = .shared w ts)
    (ha : l.Admitted) (f : ℕ → MOpcode → R) :
    slotSum l f = (ts.map fun t =>
      ∑ j ∈ Finset.range (2 ^ t.logSize), f (t.offset + j) t.opcode).sum := by
  obtain ⟨_, _, pack, _⟩ := shared_geometry hp ha
  unfold slotSum
  rw [pack.sum]
  · congr 1
    apply List.map_congr_left
    intro t ht
    apply Finset.sum_congr rfl
    intro j hj
    rw [slot_tile hp ha ht (Finset.mem_range.mp hj)]
    rfl
  · intro s hs
    simp only [MLayout.slotRecord, hp, no_match pack hs, Option.map_none, Option.getD_none]

/-- Distribute a list sum over a second finite sum. -/
theorem list_sum_comm {α : Type} (xs : List α) (n : ℕ) (f : α → ℕ → R) :
    (∑ i ∈ Finset.range n, (xs.map fun x => f x i).sum) =
      (xs.map fun x => ∑ i ∈ Finset.range n, f x i).sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [Finset.sum_add_distrib, ih]

/-- A key in a list without duplicates contributes its weight exactly once. -/
private theorem key_sum (ops : List MOpcode) (nd : ops.Nodup) (op : MOpcode)
    (mem : op ∈ ops) (f : MOpcode → R) :
    (ops.map fun x => if op = x then f x else 0).sum = f op := by
  rw [← List.sum_toFinset _ nd]
  simp [mem]

/-- Regroup tile contributions by the unique block of their opcode.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
theorem group_tiles {w : ℕ} {ts : List SharedTile} (hp : l.placement = .shared w ts)
    (ha : l.Admitted) (p : Fin l.logSlots → R) (q : Option (Fin l.logSlots → R))
    (f : MOpcode → R) :
    (ts.map fun t => sharedTileMass p q t * f t.opcode).sum =
      (l.blocks.map fun b => sharedMass ts p q b.opcode * f b.opcode).sum := by
  obtain ⟨hb, ht, rest⟩ := shared_geometry hp ha
  have nd : (l.blocks.map Block.opcode).Nodup := hb ▸ class_keys _
  have mem : ∀ t ∈ ts, t.opcode ∈ l.blocks.map Block.opcode := fun _ => tile_block ha hb ht
  clear hp ht rest
  induction ts with
  | nil => simp [sharedMass]
  | cons t ts ih =>
    have step (b : Block) :
        sharedMass (t :: ts) p q b.opcode * f b.opcode =
          (if t.opcode = b.opcode then sharedTileMass p q t * f b.opcode else 0) +
            sharedMass ts p q b.opcode * f b.opcode := by
      by_cases h : t.opcode = b.opcode <;> simp [sharedMass, h, add_mul]
    simp only [List.map_cons, List.sum_cons, step, List.sum_map_add]
    rw [ih (fun x hx => mem x (by simp [hx]))]
    congr 1
    symm
    simpa only [List.map_map, Function.comp_def] using
      key_sum _ nd t.opcode (mem _ (by simp)) (fun op => sharedTileMass p q t * f op)

/-- The constant term is the slot sum of the class constants. -/
theorem constant_sum (hb : l.ResidualBounded) (prime : ℕ) (e : Fin l.equationCount)
    (side : FormSide) (p : Fin l.logSlots → ZMod prime) :
    (l.toIntegerSystem hb).formConstantAt prime e side p =
      slotSum l fun s op => cubeWeight p s * (op.integerClass.formConstant e side : ZMod prime) := by
  unfold IntegerSystem.formConstantAt multilinearAt slotSum
  rw [← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro s _
  simp only [MLayout.toIntegerSystem, MLayout.slotForm]
  cases l.slotRecord s.val <;> simp

/-- Transpose the two cube sums, leaving the claim sum inside the slot sum. -/
private theorem transpose_query {B E S : Type} [Fintype B] [Fintype E] [Fintype S]
    (x : B → R) (a : E → FormSide → R) (y : S → R) (c : E → FormSide → S → B → R) :
    (∑ b, x b * ∑ e, ∑ d, a e d * ∑ s, y s * c e d s b) =
      ∑ s, y s * ∑ e, ∑ d, a e d * ∑ b, x b * c e d s b := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_comm (f := fun s e =>
    ∑ d, ∑ b, y s * (a e d * (x b * c e d s b)))]
  apply Finset.sum_congr rfl
  intro e _
  rw [Finset.sum_comm, Finset.sum_comm (f := fun s d =>
    ∑ b, y s * (a e d * (x b * c e d s b)))]
  apply Finset.sum_congr rfl
  intro d _
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The bit-point weight of a logical column at its physical position. -/
def columnWeight (l : MLayout) (q : Fin l.logBits → R) (s t : ℕ) : R :=
  ((l.bitPosition s t).map (cubeWeight q)).getD 0

/-- Project the coefficient of one placed form onto the logical columns. -/
private theorem project_coeff (ha : l.Admitted) {op : MOpcode} {i s : ℕ}
    (hs : s < 2 ^ l.logSlots) (hrec : l.slotRecord s = some (op, i))
    (q : Fin l.logBits → R) (e : ℕ) (d : FormSide) :
    (∑ b : Fin (2 ^ l.logBits), cubeWeight q b * ((l.slotForm e d s).coefficient b : R)) =
      ∑ t ∈ Finset.range op.integerClass.logicalBits,
        columnWeight l q s t * (op.integerClass.bitCoefficient e d t : R) := by
  simp only [MLayout.slotForm, hrec, Int.cast_sum, Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro t ht
  obtain ⟨p, hp, pos⟩ := position_exists ha hs hrec (Finset.mem_range.mp ht)
  rw [Finset.sum_eq_single (⟨p, hp⟩ : Fin (2 ^ l.logBits))]
  · simp [columnWeight, pos]
  · intro b _ ne
    have neq : p ≠ b.val := fun e => ne (Fin.ext e.symm)
    simp [pos, neq]
  · simp

/-- Extend claim weights by zero after the last claim. -/
def claims {m : ℕ} (a : Fin m → R) (i : ℕ) : R := if h : i < m then a ⟨i, h⟩ else 0

/-- Collect the claims for a column, dropping the absent equations. -/
private theorem column_claims (hb : l.ResidualBounded) (op : MOpcode)
    (he : op.integerClass.equations.length ≤ l.equationCount)
    (a : Fin (3 * l.equationCount) → R) (t : ℕ) :
    (∑ e : Fin l.equationCount, ∑ d,
      a ((l.toIntegerSystem hb).claimIndex e d) * (op.integerClass.bitCoefficient e d t : R)) =
      classBitWeight op (claims a) t := by
  unfold classBitWeight
  let f := fun e : ℕ => ∑ d : FormSide,
    claims a (3 * e + d.index) * (op.integerClass.bitCoefficient e d t : R)
  calc
    _ = ∑ e : Fin l.equationCount, f e.val := by
      refine Finset.sum_congr rfl fun e _ => Finset.sum_congr rfl fun d _ => ?_
      have h : 3 * e.val + d.index.val < 3 * l.equationCount := by
        have := d.index.isLt
        omega
      rw [claims, dite_eq_left h]
      rfl
    _ = _ := by
      rw [Fin.sum_univ_eq_sum_range]
      symm
      apply Finset.sum_subset (Finset.range_mono he)
      intro e _ out
      have h := not_lt.mp (mt Finset.mem_range.mpr out)
      simp [IntegerClass.bitCoefficient, List.getElem?_eq_none h]

/-- Pull a common column weight outside the two claim sums. -/
private theorem sum_claims {E : Type} [Fintype E] (a : E → FormSide → R)
    (c : E → FormSide → ℕ → R) (x : ℕ → R) (n : ℕ) :
    (∑ e, ∑ d, a e d * ∑ t ∈ Finset.range n, x t * c e d t) =
      ∑ t ∈ Finset.range n, x t * ∑ e, ∑ d, a e d * c e d t := by
  simp only [Finset.mul_sum]
  rw [Finset.sum_comm (s := Finset.range n)]
  apply Finset.sum_congr rfl
  intro e _
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The whole query is a slot sum of weighted logical columns. -/
theorem query_sum (ha : l.Admitted) (hb : l.ResidualBounded) (prime : ℕ)
    (p : Fin l.logSlots → ZMod prime) (a : Fin (3 * l.equationCount) → ZMod prime)
    (q : Fin l.logBits → ZMod prime) :
    multilinearAt q ((l.toIntegerSystem hb).queryWeight prime p a) =
      slotSum l fun s op => cubeWeight p s * ∑ t ∈ Finset.range op.integerClass.logicalBits,
        columnWeight l q s t * classBitWeight op (claims a) t := by
  unfold IntegerSystem.queryWeight multilinearAt slotSum
  rw [transpose_query, ← Fin.sum_univ_eq_sum_range]
  apply Finset.sum_congr rfl
  intro s _
  change Fin (2 ^ l.logSlots) at s
  cases hrec : l.slotRecord s.val with
  | none => simp [MLayout.toIntegerSystem, MLayout.slotForm, hrec]
  | some pair =>
    obtain ⟨op, i⟩ := pair
    have he := (class_limits ha hrec).1
    simp only [Option.map_some, Option.getD_some]
    congr 1
    change (∑ e : Fin l.equationCount, ∑ d, a ((l.toIntegerSystem hb).claimIndex e d) *
      ∑ b : Fin (2 ^ l.logBits), cubeWeight q b *
        ((l.slotForm e d s).coefficient b : ZMod prime)) = _
    simp_rw [project_coeff ha s.isLt hrec]
    rw [sum_claims]
    simp_rw [column_claims hb op he]

/-- Extra columns of a padded class contribute zero. -/
theorem pad_columns (op : MOpcode) (a : ℕ → R) (f : ℕ → R) {n : ℕ}
    (hn : op.integerClass.logicalBits ≤ n) :
    (∑ t ∈ Finset.range op.integerClass.logicalBits, f t * classBitWeight op a t) =
      ∑ t ∈ Finset.range n, f t * classBitWeight op a t := by
  apply Finset.sum_subset (Finset.range_mono hn)
  intro t _ out
  have h := not_lt.mp (mt Finset.mem_range.mpr out)
  simp [classBitWeight, bitCoefficient_eq_zero op _ _ t h]

end BinaryJoltQed.Piop.Integer.Records.LayoutProof
