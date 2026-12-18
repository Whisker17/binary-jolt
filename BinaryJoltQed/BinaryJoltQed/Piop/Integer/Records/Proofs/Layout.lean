import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Bounds
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Forms
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Position
import BinaryJoltQed.Piop.Integer.Records.Proofs.Layout.Sums
import BinaryJoltQed.Piop.Integer.Records.Proofs.Records

/-!
# Proofs of the M-layout statements

The layout projects the logical bits of each occupied slot back to its class forms.
Summing those forms over aligned intervals gives the verifier's constants and bit weights.
The statements are in `Piop/Integer/Records/Statements.lean`.

## Main results

* `mLayout_residualBounded`: `MLayoutResidualBounded`.
* `mLayout_projectBit_logicalVector`: `MLayoutProjectLogicalVector`.
* `mLayout_equations_iff_classEquations`: `MLayoutEquationsIffClassEquations`.
* `mLayout_integerRecords`: `MLayoutIntegerRecords`.
* `mLayout_honestRecords`: `MLayoutHonestRecords`.
* `perClass_formConstantAt`: `PerClassFormConstantAt`.
* `perClass_coefficientAt`: `PerClassCoefficientAt`.
* `shared_formConstantAt`: `SharedFormConstantAt`.
* `shared_coefficientAt`: `SharedCoefficientAt`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open LayoutProof

/-- A placed coefficient samples the projected bit, or zero outside the bit cube. -/
private theorem sample_bit (l : MLayout) (s t : ℕ) (bits : Fin (2 ^ l.logBits) → Bool) (c : ℤ) :
    (∑ p : Fin (2 ^ l.logBits),
      (if l.bitPosition s t = some p.val then c else 0) * (if bits p then 1 else 0)) =
      c * (if l.projectBit bits s t then 1 else 0) := by
  unfold MLayout.projectBit
  cases h : l.bitPosition s t with
  | none => simp
  | some n =>
    by_cases hn : n < 2 ^ l.logBits
    · rw [Finset.sum_eq_single (⟨n, hn⟩ : Fin (2 ^ l.logBits))]
      · simp [hn]
      · intro p _ ne
        have neq : n ≠ p.val := fun e => ne (Fin.ext e.symm)
        simp [neq]
      · simp
    · have ne (p : Fin (2 ^ l.logBits)) : n ≠ p.val := by omega
      simp [hn, ne]

/-- On an occupied slot the placed form evaluates the decoded views. -/
private theorem slot_eval {l : MLayout} {s i e : ℕ} {op : MOpcode}
    (hs : l.slotRecord s = some (op, i)) {eqn : RankOneEquation}
    (he : op.integerClass.equations[e]? = some eqn)
    (bits : Fin (2 ^ l.logBits) → Bool) (side : FormSide) :
    (l.slotForm e side s).eval bits =
      (eqn.side side).eval (decodedViews op (l.projectBit bits s)) := by
  rw [← class_form_eval op e side _ _ he]
  simp only [MLayout.slotForm, hs, AffineForm.eval, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact congrArg (_ + ·) (Finset.sum_congr rfl fun t _ => sample_bit _ _ _ _ _)

/-- An admitted layout meets its residual bound. -/
theorem mLayout_residualBounded : MLayoutResidualBounded := by
  intro l ha bits e s
  cases hs : l.slotRecord s with
  | none => simp [MLayout.slotForm, hs, AffineForm.eval]
  | some pair =>
    obtain ⟨op, i⟩ := pair
    cases he : op.integerClass.equations[e.val]? with
    | none =>
      simp [MLayout.slotForm, hs, AffineForm.eval, IntegerClass.formConstant,
        IntegerClass.bitCoefficient, he]
    | some eqn =>
      simp only [slot_eval hs he, RankOneEquation.side]
      exact (class_residual_lt op _ eqn (List.mem_of_getElem? he)).trans_le
        (pow_le_pow_right₀ (by decide) (class_limits ha hs).2)

/-- The projection inverts the placement. -/
theorem mLayout_projectBit_logicalVector : MLayoutProjectLogicalVector := by
  classical
  intro l ha live s op i hs hrec t ht
  obtain ⟨p, hp, pos⟩ := position_exists ha hs hrec ht
  simp only [MLayout.projectBit, pos, dite_eq_left hp, MLayout.logicalVector]
  apply Bool.eq_iff_iff.mpr
  rw [decide_eq_true_eq]
  constructor
  · rintro ⟨s', _, t', pos', bit⟩
    obtain ⟨rfl, rfl⟩ := position_injective ha pos pos'
    simpa [MLayout.slotBit, hrec] using bit
  · exact fun h => ⟨s, hs, t, pos, by simpa [MLayout.slotBit, hrec] using h⟩

/-- A genuine equation reads the views of the slot's live or padding record. -/
private theorem record_residual {l : MLayout} (ha : l.Admitted) (hb : l.ResidualBounded)
    (live : MOpcode → ℕ → MRecord) {s : Fin (2 ^ l.logSlots)} {op : MOpcode} {i : ℕ}
    (hs : l.slotRecord s = some (op, i)) {e : Fin l.equationCount} {eqn : RankOneEquation}
    (he : op.integerClass.equations[e.val]? = some eqn) :
    (l.toIntegerSystem hb).residual (l.logicalVector live) e s = 0 ↔
      let v := op.integerClass.viewValues (recordAt l.counts live op i)
      eqn.left.eval v * eqn.right.eval v = eqn.output.eval v := by
  have views := decodedViews_record op (recordAt l.counts live op i) _
    (mLayout_projectBit_logicalVector l ha live s op i s.isLt hs)
  simp only [IntegerSystem.residual, MLayout.toIntegerSystem, sub_eq_zero]
  erw [slot_eval hs he, slot_eval hs he, slot_eval hs he, views]
  rfl

/-- The integer equations of an admitted layout are the live records' class equations. -/
theorem mLayout_equations_iff_classEquations : MLayoutEquationsIffClassEquations := by
  intro l ha hb live
  constructor
  · intro equations op i hi eqn mem
    obtain ⟨s, hs, hrec⟩ := live_slot ha hi
    obtain ⟨e, he⟩ := List.mem_iff_getElem?.mp mem
    have lt := (List.getElem?_eq_some_iff.mp he).choose.trans_le (class_limits ha hrec).1
    have h := (record_residual ha hb live (s := ⟨s, hs⟩) hrec (e := ⟨e, lt⟩) he).mp
      (equations _ _)
    simpa [recordAt, hi] using h
  · intro checks e s
    cases hs : l.slotRecord s.val with
    | none => simp [IntegerSystem.residual, MLayout.toIntegerSystem, MLayout.slotForm, hs, AffineForm.eval]
    | some pair =>
      obtain ⟨op, i⟩ := pair
      cases he : op.integerClass.equations[e.val]? with
      | none =>
        simp [IntegerSystem.residual, MLayout.toIntegerSystem, MLayout.slotForm, hs, AffineForm.eval,
          IntegerClass.formConstant, IntegerClass.bitCoefficient, he]
      | some eqn =>
        apply (record_residual ha hb live hs he).mpr
        have holds : ClassEquationsHold op (recordAt l.counts live op i) := by
          unfold recordAt
          split
          · exact checks _ _ (by assumption)
          · exact (dummyRecord_checks op).2.2.2.1
        exact holds eqn (List.mem_of_getElem? he)

/-- The integer and sparse checks give every active M row's integer-record obligation. -/
theorem mLayout_integerRecords : MLayoutIntegerRecords := by
  intro l ha hb cycles mode equations sparse op i hi
  have checks := (mLayout_equations_iff_classEquations l ha hb
    (fun o k => (cycles o k).record)).mp equations
  exact integerRecord_of_recordChecks _ op (mode op i hi) ⟨checks op i hi, sparse op i hi⟩

/-- Honest records pass on an admitted layout. -/
theorem mLayout_honestRecords : MLayoutHonestRecords := by
  intro l ha hb operands
  choose live spec using fun op i =>
    mRecordChecks_complete op (operands op i).1 (operands op i).2
  refine ⟨live, fun op i => ⟨(spec op i).1, (spec op i).2.1, (spec op i).2.2.1⟩,
    (mLayout_equations_iff_classEquations l ha hb live).mpr ?_, ?_⟩
  · exact fun op i _ => (spec op i).2.2.2.1
  · exact fun op i _ => (spec op i).2.2.2.2

section Weights

variable {R : Type} [CommRing R] {l : MLayout} {rs : List Rectangle}

/-- Only the high coordinates remain after summing a full aligned interval. -/
private theorem interval_constant {n k off : ℕ} (p : Fin n → R) (c : R)
    (hd : 2 ^ k ∣ off) (hf : off + 2 ^ k ≤ 2 ^ n) :
    (∑ j ∈ Finset.range (2 ^ k), cubeWeight p (off + j) * c) =
      cubeWeight (subPoint p k (n - k)) (off / 2 ^ k) * c := by
  rw [← Finset.sum_mul]
  congr 1
  conv_rhs => rw [← one_mul (cubeWeight _ _), ← sum_cubeWeight (subPoint p 0 k), Finset.sum_mul]
  exact Finset.sum_congr rfl fun j hj => aligned_weight p hd hf (Finset.mem_range.mp hj)

/-- Rust's block constants are the system's constants summed over slots. -/
theorem perClass_formConstantAt : PerClassFormConstantAt := by
  intro l rs hp ha hb prime e d p
  obtain ⟨_, pack, _⟩ := per_geometry hp ha
  rw [constant_sum, sum_blocks hp ha]
  congr 1
  exact List.map_congr_left fun b h =>
    interval_constant p _ (pack.aligned b h) (pack.bound h)

/-- Split the logical columns into the rectangles of the selected block. -/
private theorem column_partition (hp : l.placement = .perClass rs) (ha : l.Admitted)
    {i : ℕ} {b : Block} (get : l.blocks[i]? = some b) (a f : ℕ → R) :
    (∑ t ∈ Finset.range b.opcode.integerClass.logicalBits, f t * classBitWeight b.opcode a t) =
      ((rs.filter fun r => decide (r.block = i)).map fun r =>
        ∑ c ∈ Finset.range (2 ^ r.logWidth),
          f (r.firstBit + c) * classBitWeight b.opcode a (r.firstBit + c)).sum := by
  obtain ⟨n, hn, perm⟩ := rectangle_columns hp ha get
  rw [pad_columns _ _ _ hn, ← range_sum, ← (perm.map _).sum_eq, span_sum]

/-- A rectangle cell uses the column coordinates, the local row and the fixed high bits. -/
private theorem cell_weight (hp : l.placement = .perClass rs) (ha : l.Admitted)
    {i : ℕ} {b : Block} (get : l.blocks[i]? = some b) (q : Fin l.logBits → R)
    {r : Rectangle} (hr : r ∈ rs.filter fun x => decide (x.block = i))
    {j c : ℕ} (hj : j < 2 ^ b.logCapacity) (hc : c < 2 ^ r.logWidth) :
    columnWeight l q (b.offset + j) (r.firstBit + c) =
      cubeWeight (subPoint q 0 r.logWidth) c *
      cubeWeight (subPoint q r.logWidth b.logCapacity) j *
      cubeWeight (subPoint q (r.logWidth + b.logCapacity) (l.logBits - (r.logWidth + b.logCapacity)))
        (r.offset / 2 ^ (r.logWidth + b.logCapacity)) := by
  obtain ⟨_, _, pack, _⟩ := per_geometry hp ha
  obtain ⟨mem, key⟩ := List.mem_filter.mp hr
  have size : rectangleLogSize l.blocks r = r.logWidth + b.logCapacity := by
    simp [rectangleLogSize, of_decide_eq_true key, get]
  have hd := pack.aligned r mem
  have hf := pack.bound mem
  rw [size] at hd hf
  have fit : r.logWidth + b.logCapacity ≤ l.logBits :=
    (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)
  have low : c + 2 ^ r.logWidth * j < 2 ^ (r.logWidth + b.logCapacity) := by
    rw [pow_add]
    exact cell_lt hc hj
  simp only [columnWeight, rectangle_position hp ha get hj hr hc, Option.map_some, Option.getD_some]
  rw [Nat.add_assoc, aligned_weight q hd hf low, split_exact _ rfl hc,
    prefix_slice q fit (by omega), prefix_slice q fit (by omega)]

/-- Summing a rectangle over the free row bits pairs the two row selectors. -/
private theorem rectangle_sum (hp : l.placement = .perClass rs) (ha : l.Admitted)
    {i : ℕ} {b : Block} (get : l.blocks[i]? = some b)
    (p : Fin l.logSlots → R) (q : Fin l.logBits → R) (a : ℕ → R)
    {r : Rectangle} (hr : r ∈ rs.filter fun x => decide (x.block = i)) :
    (∑ j ∈ Finset.range (2 ^ b.logCapacity), cubeWeight p (b.offset + j) *
      ∑ c ∈ Finset.range (2 ^ r.logWidth),
        columnWeight l q (b.offset + j) (r.firstBit + c) *
          classBitWeight b.opcode a (r.firstBit + c)) =
      blockWeight p b * rectangleWeight l.blocks p q a r := by
  obtain ⟨_, pack, _⟩ := per_geometry hp ha
  have mem := List.mem_of_getElem? get
  have key := of_decide_eq_true (List.mem_filter.mp hr).2
  simp only [rectangleWeight, key, get, blockWeight]
  conv_rhs => rw [← sum_cubeWeight_mul,
    Finset.mul_sum (s := Finset.range (2 ^ b.logCapacity)), Finset.sum_mul, Finset.mul_sum]
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j hj
  have row := Finset.mem_range.mp hj
  rw [aligned_weight p (pack.aligned b mem) (pack.bound mem) row]
  apply Finset.sum_congr rfl
  intro c hc
  rw [cell_weight hp ha get q hr row (Finset.mem_range.mp hc)]
  ring

/-- An indexed traversal computes the same list as mapping over its entries. -/
private theorem map_by_index {α β : Type} (xs : List α) (f : α → β) (g : ℕ → β)
    (eq : ∀ i b, xs[i]? = some b → f b = g i) :
    xs.map f = (List.range xs.length).map g := by
  apply List.ext_getElem (by simp)
  intro i hi _
  have h : i < xs.length := by simpa using hi
  simp only [List.getElem_map, List.getElem_range]
  exact eq _ _ (List.getElem?_eq_getElem h)

/-- Rust's bit-weight evaluation is the multilinear extension of the query weights. -/
theorem perClass_coefficientAt : PerClassCoefficientAt := by
  intro l rs hp ha hb prime p a q
  rw [query_sum ha, sum_blocks hp ha, perClassCoefficientAt]
  congr 1
  apply map_by_index
  intro i b get
  simp only [get, column_partition hp ha get, ← List.sum_map_mul_left]
  rw [list_sum_comm]
  congr 1
  exact List.map_congr_left fun r hr => rectangle_sum hp ha get p q (claims a) hr

/-- On shared rows the class constants are weighted by the masses of their live tiles. -/
theorem shared_formConstantAt : SharedFormConstantAt := by
  intro l w ts hp ha hb prime e d p
  obtain ⟨_, _, pack, _⟩ := shared_geometry hp ha
  rw [constant_sum, sum_tiles hp ha, ← group_tiles hp ha p none
    (fun op => (op.integerClass.formConstant e d : ZMod prime))]
  congr 1
  exact List.map_congr_left fun t ht =>
    interval_constant p _ (pack.aligned t ht) (pack.bound ht)


/-- The column polynomial includes a zero selector above the class width. -/
private def sharedColumns (w : ℕ) (q : Fin l.logBits → R) (a : ℕ → R) (op : MOpcode) : R :=
  let k := Nat.clog 2 op.integerClass.logicalBits
  cubeWeight (subPoint q k (w - k)) 0 *
    ∑ c ∈ Finset.range (2 ^ k), cubeWeight (subPoint q 0 k) c * classBitWeight op a c

/-- The shared position separates into a column, zero padding and the global row. -/
private theorem shared_columns {w : ℕ} {ts : List SharedTile} (hp : l.placement = .shared w ts)
    (ha : l.Admitted) (q : Fin l.logBits → R) (a : ℕ → R) (op : MOpcode)
    (mem : op ∈ l.blocks.map Block.opcode) (s : ℕ) :
    (∑ t ∈ Finset.range op.integerClass.logicalBits, columnWeight l q s t * classBitWeight op a t) =
      cubeWeight (subPoint q w l.logSlots) s * sharedColumns (l := l) w q a op := by
  obtain ⟨_, _, _, hw, hn⟩ := shared_geometry hp ha
  let k := Nat.clog 2 op.integerClass.logicalBits
  have hk : k ≤ w := Nat.clog_le_of_le_pow (stride_le hw mem)
  have hwidth : w ≤ l.logBits := by omega
  have size : l.logBits = w + l.logSlots := by omega
  rw [pad_columns _ _ _ (Nat.le_pow_clog (b := 2) (by decide) _)]
  unfold sharedColumns
  simp only [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro t ht
  have lt : t < 2 ^ k := Finset.mem_range.mp ht
  have inWidth := lt.trans_le (Nat.pow_le_pow_right (by decide) hk)
  have low := cubeWeight_split (subPoint q 0 w) hk lt 0
  rw [Nat.mul_zero, Nat.add_zero, prefix_slice q hwidth (by omega),
    prefix_slice q hwidth (by omega)] at low
  simp only [columnWeight, MLayout.bitPosition, hp, ite_eq_left inWidth, Option.map_some,
    Option.getD_some]
  rw [split_exact q size inWidth s, low]
  ring

/-- Both query points select the tile and pair their low row coordinates. -/
private theorem tile_pair {w : ℕ} {ts : List SharedTile} (hp : l.placement = .shared w ts)
    (ha : l.Admitted) (p rows : Fin l.logSlots → R) {t : SharedTile} (ht : t ∈ ts) (x : R) :
    (∑ j ∈ Finset.range (2 ^ t.logSize), cubeWeight p (t.offset + j) *
      (cubeWeight rows (t.offset + j) * x)) = sharedTileMass p (some rows) t * x := by
  obtain ⟨_, _, pack, _⟩ := shared_geometry hp ha
  simp only [sharedTileMass]
  conv_rhs => rw [← sum_cubeWeight_mul, Finset.mul_sum, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro j hj
  have lt := Finset.mem_range.mp hj
  rw [aligned_weight p (pack.aligned t ht) (pack.bound ht) lt,
    aligned_weight rows (pack.aligned t ht) (pack.bound ht) lt]
  ring

/-- The shared bit-weight evaluation includes both row selectors and the zero padding.
`crates/binary-jolt-verifier/src/bitz/piop/weight/mod.rs::shared_coefficient` -/
theorem shared_coefficientAt : SharedCoefficientAt := by
  intro l w ts hp ha hb prime p a q
  obtain ⟨blocks, tiles, _⟩ := shared_geometry hp ha
  let rows := subPoint q w l.logSlots
  let cols := sharedColumns (l := l) w q (claims a)
  rw [query_sum ha, sum_tiles hp ha]
  refine Eq.trans ?_ ((group_tiles hp ha p (some rows) cols).trans ?_)
  · congr 1
    apply List.map_congr_left
    intro t ht
    simp only [shared_columns hp ha q (claims a) t.opcode (tile_block ha blocks tiles ht)]
    exact tile_pair hp ha p rows ht (cols t.opcode)
  · simp only [sharedCoefficientAt, rows, cols, sharedColumns, mul_assoc]
    rfl

end Weights

end BinaryJoltQed.Piop.Integer.Records
