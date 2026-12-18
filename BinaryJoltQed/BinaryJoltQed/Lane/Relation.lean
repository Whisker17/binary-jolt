import BinaryJoltQed.Lane.Table
import CompPoly.Fields.Binary.BF128Ghash.Impl

/-!
# The one-lane relation

This file proves result 2 of the package README, the lane lemma. `Lane/Table.lean`, generated from
`crates/binary-jolt-arith/src/rows/lane.rs`, lists the witness blocks and the router's runs of
columns. This file says what a run routes (`entry`), and `Tests/Lane.lean` checks the result against
Rust's `lane_entry` on every column. Each row reads the routed witness bits with monomial weights
and checks `A·B + C = 0` (`residual`) in `F_{2^128}`, CompPoly's `ConcreteBF128Ghash`, where `A`,
`B` and `C` are the three lane factors (Rust `Az`, `Bz`, `Cz`). `Holds` says that all 64 row
residuals vanish. `holds_witness_iff` says what the 64 row equations mean for one cycle: they hold
on the witness of `LaneWords` exactly when `CycleRelation` does (the rail equation, the rd, RAM,
next-PC and control residuals, and the comparison bit).
-/

namespace BinaryJoltQed.Lane

open BF128Ghash (ConcreteBF128Ghash ofBitVec)

/-- Column `c`: bit `c % 64` of block `c / 64`, `false` from 448 on. -/
def Witness.column (z : Witness) (c : Nat) : Bool :=
  (z.word (c / 64)).getLsbD (c % 64)

/-- A routed column's form, row and monomial component. -/
structure Entry where
  form : Form
  row : Fin 64
  component : Fin 5
  deriving DecidableEq, Repr

/-- The half-open column interval of a route. -/
private def Geometry.bounds : Geometry → Nat × Nat
  | .block b => (64 * b, 64 * (b + 1))
  | .flag c => (c, c + 1)
  | .window b first limit => (64 * b + first, 64 * b + limit.val)

/-- Full blocks use the in-block bit index, and flags enter at row zero. -/
private def Geometry.rowAt (g : Geometry) (c : Nat) : Option (Fin 64) :=
  if g.bounds.1 ≤ c ∧ c < g.bounds.2 then
    match g with
    | .flag _ => some 0
    | _ => some ⟨c % 64, by omega⟩
  else none

private def Geometry.columnAt (g : Geometry) (i : Fin 64) : Option Nat :=
  match g with
  | .block b => some (64 * b + i.val)
  | .flag c => if i = 0 then some c else none
  | .window b first limit => if first ≤ i.val ∧ i.val < limit.val then some (i.val + 64 * b) else none

/-- `lane_entry`: where routed column `c` enters the lane; `none` for unrouted columns. -/
def entry (c : Nat) : Option Entry :=
  routes.findSome? fun ((f, k), g) => (g.rowAt c).map fun i => ⟨f, i, k⟩

private def columnOf (e : Entry) : Option Nat :=
  (routes.findSome? fun (slot, g) => if slot = (e.form, e.component) then some g else none).bind
    fun g => g.columnAt e.row

/-- The monomial `x^k` for `k < 128`, or zero when the shift truncates it. -/
def theta (k : Nat) : BitVec 128 := 1#128 <<< k

private def contribution (z : Witness) (f : Form) (i : Fin 64) (c : Nat) : BitVec 128 :=
  match entry c with
  | some e => if e.form = f ∧ e.row = i ∧ z.column c then theta e.component.val else 0
  | none => 0

/-- XOR the monomial weights of the set witness columns routed to form `f` at row `i`. -/
def value (z : Witness) (f : Form) (i : Fin 64) : BitVec 128 :=
  (List.range columns).foldl (fun acc c => acc ^^^ contribution z f i c) 0

/-- The row equation `A·B + C` in `F_{2^128}`, with `A`, `B` and `C` the values of forms
`.A`, `.B` and `.C`. Each form value is a field element in the polynomial basis: bit `k` is
the coefficient of `x^k`. -/
def residual (z : Witness) (i : Fin 64) : ConcreteBF128Ghash :=
  ofBitVec (value z .A i) * ofBitVec (value z .B i) + ofBitVec (value z .C i)

def Holds (z : Witness) : Prop := ∀ i : Fin 64, residual z i = 0

instance : DecidablePred Holds := fun z =>
  Nat.decidableForallFin (fun i : Fin 64 => residual z i = 0)

/-- The words and bits that `LaneWitness::assemble` places in the witness. -/
structure LaneWords where
  laneA : BitVec 64
  laneB : BitVec 64
  laneC : BitVec 64
  rdResidual : BitVec 64
  ramResidual : BitVec 64
  nextPCResidual : BitVec 64
  controlResidual : BitVec 11
  rightKeyBit : Bool
  lessThan : Bool
  deriving DecidableEq, Repr

/-- `LaneWitness::assemble`. -/
def LaneWords.witness (w : LaneWords) : Witness :=
  { small := ((BitVec.ofNat 64 w.rightKeyBit.toNat) <<< rightKeyBitColumn) |||
      ((BitVec.ofNat 64 w.lessThan.toNat) <<< lessThanColumn) |||
      (w.controlResidual.zeroExtend 64 <<< controlResidualColumn)
    laneA := w.laneA, laneB := w.laneB, laneC := w.laneC
    rdResidual := w.rdResidual, ramResidual := w.ramResidual
    nextPCResidual := w.nextPCResidual }

/-- The per-cycle meaning of the lane, the right side of `holds_witness_iff`. -/
def CycleRelation (w : LaneWords) : Prop :=
  w.laneA &&& w.laneB = w.laneC ∧ w.rdResidual = 0 ∧ w.ramResidual = 0 ∧
    w.nextPCResidual = 0 ∧ w.controlResidual = 0 ∧
    (w.laneA.getLsbD 0 && w.rightKeyBit) = w.lessThan

private theorem Geometry.rowAt_iff_columnAt (g : Geometry) (c : Nat) (i : Fin 64) :
    g.rowAt c = some i ↔ g.columnAt i = some c := by
  have hi := i.isLt
  cases g with
  | block b =>
    by_cases hc : 64 * b ≤ c ∧ c < 64 * (b + 1) <;>
      simp [Geometry.rowAt, Geometry.bounds, Geometry.columnAt, hc, ← Fin.val_inj] <;> omega
  | flag bit =>
    have hc : bit ≤ c ∧ c < bit + 1 ↔ bit = c := by omega
    by_cases h : bit = c <;> by_cases hrow : i = 0 <;>
      simp [Geometry.rowAt, Geometry.bounds, Geometry.columnAt, hc, h, hrow, eq_comm] <;> omega
  | window b first limit =>
    have hlimit := limit.isLt
    by_cases hc : 64 * b + first ≤ c ∧ c < 64 * b + limit.val <;>
      by_cases hr : first ≤ i.val ∧ i.val < limit.val <;>
      simp [Geometry.rowAt, Geometry.bounds, Geometry.columnAt, hc, hr, ← Fin.val_inj] <;> omega

private theorem Geometry.rowAt_isSome (g : Geometry) (c : Nat) :
    (g.rowAt c).isSome ↔ g.bounds.1 ≤ c ∧ c < g.bounds.2 := by
  unfold Geometry.rowAt
  split
  · cases g <;> simp_all
  · simp_all

/-- If at most one member can match, a successful search is equivalent to membership. -/
private theorem findSome_iff {α β : Type} {xs : List α} {f : α → Option β} {v : β}
    (h : xs.Pairwise fun a b => (f a).isSome → (f b).isSome → False) :
    xs.findSome? f = some v ↔ ∃ a ∈ xs, f a = some v := by
  refine ⟨List.exists_of_findSome?_eq_some, ?_⟩
  induction xs with
  | nil => simp
  | cons a xs ih =>
    obtain ⟨hhead, htail⟩ := List.pairwise_cons.mp h
    rintro ⟨b, hb, hfb⟩
    rcases List.mem_cons.mp hb with rfl | hb
    · simp [hfb]
    · have ha : f a = none := by
        cases hfa : f a with
        | none => rfl
        | some u => exact False.elim (hhead b hb (by simp [hfa]) (by simp [hfb]))
      simpa only [List.findSome?_cons, ha] using ih htail ⟨b, hb, hfb⟩

theorem entry_isSome_iff (c : Nat) :
    (entry c).isSome ↔ c ≤ 12 ∨ (64 ≤ c ∧ c < 448) := by
  simp [entry, routes, Geometry.rowAt_isSome, Geometry.bounds]
  omega

/-- The column intervals are disjoint and the slots are distinct, so either lookup selects
the same route whenever its row and column agree. -/
private theorem entry_iff_columnOf {c : Nat} {e : Entry} :
    entry c = some e ↔ columnOf e = some c := by
  obtain ⟨f, i, k⟩ := e
  let byColumn (r : (Form × Fin 5) × Geometry) : Option Entry :=
    (r.2.rowAt c).map fun j => ⟨r.1.1, j, r.1.2⟩
  let bySlot (r : (Form × Fin 5) × Geometry) := if r.1 = (f, k) then some r.2 else none
  have hcols : routes.Pairwise fun a b => a.2.bounds.2 ≤ b.2.bounds.1 := by decide
  have hslots : routes.Pairwise fun a b => a.1 ≠ b.1 := by decide
  have hcolMatch : routes.Pairwise fun a b => (byColumn a).isSome → (byColumn b).isSome → False :=
    hcols.imp fun hab ha hb => by
      simp only [byColumn, Option.isSome_map, Geometry.rowAt_isSome] at ha hb
      exact (Nat.not_lt_of_ge (Nat.le_trans hab hb.1)) ha.2
  have hslotMatch : routes.Pairwise fun a b => (bySlot a).isSome → (bySlot b).isSome → False :=
    hslots.imp fun {a b} hab ha hb => by
      by_cases ha' : a.1 = (f, k) <;> by_cases hb' : b.1 = (f, k) <;>
        simp_all [bySlot]
  change routes.findSome? byColumn = some ⟨f, i, k⟩ ↔
    (routes.findSome? bySlot).bind (·.columnAt i) = some c
  rw [findSome_iff hcolMatch, Option.bind_eq_some_iff]
  constructor
  · rintro ⟨⟨⟨f', k'⟩, g⟩, hmem, hm⟩
    obtain ⟨j, hj, he⟩ := Option.map_eq_some_iff.mp hm
    injection he with hf hi hk
    change f' = f at hf
    change k' = k at hk
    subst f' j k'
    exact ⟨g, (findSome_iff hslotMatch).mpr ⟨((f, k), g), hmem, by simp [bySlot]⟩,
      (g.rowAt_iff_columnAt c i).mp hj⟩
  · rintro ⟨g, h, hc⟩
    obtain ⟨⟨slot, g'⟩, hmem, hm⟩ := List.exists_of_findSome?_eq_some h
    by_cases hslot : slot = (f, k)
    · have hg : g' = g := Option.some.inj (by simpa [bySlot, hslot] using hm)
      subst slot g'
      exact ⟨((f, k), g), hmem, Option.map_eq_some_iff.mpr
        ⟨i, (g.rowAt_iff_columnAt c i).mpr hc, rfl⟩⟩
    · simp [bySlot, hslot] at hm

/-- Distinct routed columns enter distinct form, row and component slots. -/
theorem entry_injective {c d : Nat} {e : Entry} (hc : entry c = some e) (hd : entry d = some e) :
    c = d := by
  exact Option.some.inj ((entry_iff_columnOf.mp hc).symm.trans (entry_iff_columnOf.mp hd))

private theorem contribution_bit (z : Witness) (f : Form) (i : Fin 64) (c k : Nat) :
    (contribution z f i c).getLsbD k = true ↔
      ∃ e, entry c = some e ∧ e.form = f ∧ e.row = i ∧
        e.component.val = k ∧ z.column c = true := by
  cases he : entry c with
  | none =>
    simp only [contribution, he, BitVec.ofNat_eq_ofNat, BitVec.getLsbD_zero,
      Bool.false_eq_true, reduceCtorEq, false_and, exists_false]
  | some e =>
    by_cases h : e.form = f ∧ e.row = i ∧ z.column c = true
    · have hb : (theta e.component.val).getLsbD k = decide (e.component.val = k) := by
        change (BitVec.twoPow 128 e.component.val).getLsbD k = _
        rw [BitVec.getLsbD_twoPow]
        have hwidth : e.component.val < 128 := by omega
        simp only [hwidth, decide_true, Bool.true_and]
      simp only [contribution, he, h, ite_eq_left, hb, decide_eq_true_eq, Option.some.injEq,
        exists_eq_left', and_true, true_and]
    · simp only [contribution, he, ite_eq_right h, BitVec.ofNat_eq_ofNat,
        BitVec.getLsbD_zero, Bool.false_eq_true, Option.some.injEq, exists_eq_left', false_iff]
      exact fun ⟨hf, hi, _, hz⟩ => h ⟨hf, hi, hz⟩

private theorem contribution_bit_unique (z : Witness) (f : Form) (i : Fin 64) (k c d : Nat)
    (hc : (contribution z f i c).getLsbD k = true)
    (hd : (contribution z f i d).getLsbD k = true) : c = d := by
  obtain ⟨e, he, hf, hi, hk, _⟩ := (contribution_bit z f i c k).mp hc
  obtain ⟨e', he', hf', hi', hk', _⟩ := (contribution_bit z f i d k).mp hd
  have h : e = e' := by
    cases e
    cases e'
    simp only [Entry.mk.injEq]
    exact ⟨hf.trans hf'.symm, hi.trans hi'.symm, Fin.ext (hk.trans hk'.symm)⟩
  exact entry_injective he (h ▸ he')

private theorem value_bit (z : Witness) (f : Form) (i : Fin 64) (k : Nat) :
    (value z f i).getLsbD k = true ↔
      ∃ c e, entry c = some e ∧ e.form = f ∧ e.row = i ∧
        e.component.val = k ∧ z.column c = true := by
  have aux (n : Nat) :
      ((List.range n).foldl (fun acc c => acc ^^^ contribution z f i c) 0).getLsbD k = true ↔
        ∃ c, c < n ∧ (contribution z f i c).getLsbD k = true := by
    induction n with
    | zero =>
      simp only [List.range_zero, List.foldl_nil, BitVec.ofNat_eq_ofNat,
        BitVec.getLsbD_zero, Bool.false_eq_true, Nat.not_lt_zero, false_and, exists_false]
    | succ n ih =>
      simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
        BitVec.getLsbD_xor]
      by_cases hn : (contribution z f i n).getLsbD k = true
      · have hprev : ¬ ∃ c, c < n ∧ (contribution z f i c).getLsbD k = true := by
          rintro ⟨c, hc, hb⟩
          have := contribution_bit_unique z f i k c n hb hn
          omega
        have hb :
            ((List.range n).foldl (fun acc c => acc ^^^ contribution z f i c) 0).getLsbD k =
              false :=
          Bool.eq_false_iff.mpr (fun h => hprev (ih.mp h))
        simp only [hb, hn, Bool.false_xor, true_iff]
        exact ⟨n, by omega, hn⟩
      · have hn' : (contribution z f i n).getLsbD k = false := Bool.eq_false_iff.mpr hn
        simp only [hn', Bool.xor_false, ih]
        constructor
        · rintro ⟨c, hc, hb⟩; exact ⟨c, by omega, hb⟩
        · rintro ⟨c, hc, hb⟩
          have hne : c ≠ n := by intro h; subst c; exact hn hb
          exact ⟨c, by omega, hb⟩
  rw [value, aux]
  constructor
  · rintro ⟨c, _, hc⟩
    exact ⟨c, (contribution_bit z f i c k).mp hc⟩
  · rintro ⟨c, e, he, hf, hi, hk, hz⟩
    have hr := (entry_isSome_iff c).mp (by simp only [he, Option.isSome_some])
    refine ⟨c, ?_, (contribution_bit z f i c k).mpr ⟨e, he, hf, hi, hk, hz⟩⟩
    unfold columns
    omega

private theorem value_coefficient (z : Witness) (f : Form) (i : Fin 64) (k : Nat) (hk : k < 5) :
    (value z f i).getLsbD k = (columnOf ⟨f, i, ⟨k, hk⟩⟩).elim false z.column := by
  apply Bool.eq_iff_iff.mpr
  rw [value_bit]
  constructor
  · rintro ⟨c, ⟨f', i', k'⟩, he, hf, hi, hval, hz⟩
    have hcomponent : k' = ⟨k, hk⟩ := Fin.ext hval
    change f' = f at hf
    change i' = i at hi
    subst f' i' k'
    rw [entry_iff_columnOf.mp he]
    exact hz
  · cases hc : columnOf ⟨f, i, ⟨k, hk⟩⟩ with
    | none =>
      intro hz
      contradiction
    | some c =>
      intro hz
      exact ⟨c, ⟨f, i, ⟨k, hk⟩⟩, entry_iff_columnOf.mpr hc, rfl, rfl, rfl, hz⟩

private theorem value_bit_of_ge (z : Witness) (f : Form) (i : Fin 64) (k : Nat) (hk : 5 ≤ k) :
    (value z f i).getLsbD k = false := by
  apply Bool.eq_false_iff.mpr
  intro h
  obtain ⟨_, e, _, _, _, he, _⟩ := (value_bit z f i k).mp h
  have := e.component.isLt
  omega

/-- Column `64 * b + i` reads bit `i` of block `b`. -/
private theorem column_word (z : Witness) (b : Nat) (i : Fin 64) :
    z.column (64 * b + i.val) = (z.word b).getLsbD i.val := by
  unfold Witness.column
  rw [show (64 * b + i.val) / 64 = b by omega, show (64 * b + i.val) % 64 = i.val by omega]

/-- Form `A` embeds the bit from the `laneA` block. -/
private theorem value_A (z : Witness) (i : Fin 64) :
    value z .A i = if z.laneA.getLsbD i.val then 1#128 else 0#128 := by
  apply BitVec.eq_of_getLsbD_eq
  intro k _
  match k with
  | 0 =>
    rw [value_coefficient z .A i 0 (by decide)]
    change z.column (64 * 1 + i.val) = _
    rw [column_word z 1 i]
    change z.laneA.getLsbD i.val = _
    cases z.laneA.getLsbD i.val <;> rfl
  | k + 1 =>
    have hv : (value z .A i).getLsbD (k + 1) = false := by
      by_cases hk : k + 1 < 5
      · exact value_coefficient z .A i (k + 1) hk
      · exact value_bit_of_ge z .A i (k + 1) (by omega)
    rw [hv]
    cases hb : z.laneA.getLsbD i.val
    · exact BitVec.getLsbD_zero.symm
    · change false = (1#128).getLsbD (k + 1)
      simp only [BitVec.getLsbD_one, Nat.succ_ne_zero, decide_false, Bool.and_false]

/-- Form `B` has the lane bit and, in row zero, the right key bit. -/
private theorem value_B_bit (z : Witness) (i : Fin 64) (k : Nat) :
    (value z .B i).getLsbD k =
      match k with
      | 0 => z.laneB.getLsbD i.val
      | 4 => if i = 0 then z.small.getLsbD rightKeyBitColumn else false
      | _ => false := by
  match k with
  | 0 =>
    rw [value_coefficient z .B i 0 (by decide)]
    exact column_word z 2 i
  | 1 => exact value_coefficient z .B i 1 (by decide)
  | 2 => exact value_coefficient z .B i 2 (by decide)
  | 3 => exact value_coefficient z .B i 3 (by decide)
  | 4 =>
    rw [value_coefficient z .B i 4 (by decide)]
    change (if i = 0 then some (64 * 0 + rightKeyBitColumn) else none).elim
      false z.column = _
    by_cases hi : i = 0
    · simp only [ite_eq_left hi, Option.elim_some]
      exact column_word z 0 ⟨rightKeyBitColumn, by decide⟩
    · simp only [ite_eq_right hi, Option.elim_none]
  | k + 5 => exact value_bit_of_ge z .B i (k + 5) (by omega)

/-- The coefficients of form `C` select the lane bit, residual bits, and comparison flag. -/
private theorem value_C_bit (z : Witness) (i : Fin 64) (k : Nat) :
    (value z .C i).getLsbD k =
      match k with
      | 0 => z.laneC.getLsbD i.val
      | 1 => z.rdResidual.getLsbD i.val
      | 2 => z.ramResidual.getLsbD i.val
      | 3 => z.nextPCResidual.getLsbD i.val
      | 4 => if i.val < rightKeyBitColumn then z.small.getLsbD i.val else false
      | _ => false := by
  match k with
  | 0 =>
    rw [value_coefficient z .C i 0 (by decide)]
    exact column_word z 3 i
  | 1 =>
    rw [value_coefficient z .C i 1 (by decide)]
    exact column_word z 4 i
  | 2 =>
    rw [value_coefficient z .C i 2 (by decide)]
    exact column_word z 5 i
  | 3 =>
    rw [value_coefficient z .C i 3 (by decide)]
    exact column_word z 6 i
  | 4 =>
    rw [value_coefficient z .C i 4 (by decide)]
    change (if 0 ≤ i.val ∧ i.val < rightKeyBitColumn then some (i.val + 64 * 0) else none).elim
      false z.column = _
    simp only [Nat.zero_le, true_and]
    by_cases hi : i.val < rightKeyBitColumn
    · simp only [ite_eq_left hi, Option.elim_some, Nat.add_comm i.val]
      exact column_word z 0 i
    · simp only [ite_eq_right hi, Option.elim_none]
  | k + 5 => exact value_bit_of_ge z .C i (k + 5) (by omega)

private theorem product_bit (z : Witness) (i : Fin 64) (k : Nat) :
    (ofBitVec (value z .A i) * ofBitVec (value z .B i)).toBitVec.getLsbD k =
      (z.laneA.getLsbD i.val && (value z .B i).getLsbD k) := by
  rw [value_A]
  cases z.laneA.getLsbD i.val with
  | false =>
    change ((0 : ConcreteBF128Ghash) * ofBitVec (value z .B i)).toBitVec.getLsbD k = false
    rw [zero_mul, BF128Ghash.toBitVec_zero, BitVec.getLsbD_zero]
  | true =>
    change ((1 : ConcreteBF128Ghash) * ofBitVec (value z .B i)).toBitVec.getLsbD k =
      (value z .B i).getLsbD k
    rw [_root_.one_mul, BF128Ghash.toBitVec_ofBitVec]

private theorem residual_eq_zero_iff (z : Witness) (i : Fin 64) :
    residual z i = 0 ↔
      (z.laneA.getLsbD i.val && z.laneB.getLsbD i.val) = z.laneC.getLsbD i.val ∧
      z.rdResidual.getLsbD i.val = false ∧ z.ramResidual.getLsbD i.val = false ∧
      z.nextPCResidual.getLsbD i.val = false ∧
      (controlResidualColumn ≤ i.val ∧ i.val < controlResidualColumn + controlResidualBits →
        z.small.getLsbD i.val = false) ∧
      (i = 0 →
        (z.laneA.getLsbD i.val && z.small.getLsbD rightKeyBitColumn) =
          z.small.getLsbD lessThanColumn) := by
  have hzero : residual z i = 0 ↔
      (ofBitVec (value z .A i) * ofBitVec (value z .B i)).toBitVec ^^^ value z .C i = 0#128 := by
    rw [← BF128Ghash.toBitVec_zero, ← BF128Ghash.toBitVec_injective.eq_iff]
    simp only [residual, BF128Ghash.toBitVec_add, BF128Ghash.toBitVec_ofBitVec]
  rw [hzero, BitVec.xor_eq_zero_iff]
  constructor
  · intro h
    have hb (k : Nat) := congrArg (fun x : BitVec 128 => x.getLsbD k) h
    simp only [product_bit, value_B_bit, value_C_bit] at hb
    refine ⟨hb 0, ?_, ?_, ?_, ?_, ?_⟩
    · simpa only [Bool.and_false] using (hb 1).symm
    · simpa only [Bool.and_false] using (hb 2).symm
    · simpa only [Bool.and_false] using (hb 3).symm
    · intro hr
      have hi : i ≠ 0 := by
        intro h
        subst i
        exact (by decide : ¬ controlResidualColumn ≤ (0 : Fin 64).val) hr.1
      have hw : i.val < rightKeyBitColumn := hr.2
      simpa only [hi, hw, ↓reduceIte, Bool.and_false] using (hb 4).symm
    · rintro rfl
      exact hb 4
  · rintro ⟨hrail, hrd, hram, hpc, hctrl, hcmp⟩
    apply BitVec.eq_of_getLsbD_eq
    intro k _
    simp only [product_bit, value_B_bit, value_C_bit]
    match k with
    | 0 => exact hrail
    | 1 => simpa only [Bool.and_false] using hrd.symm
    | 2 => simpa only [Bool.and_false] using hram.symm
    | 3 => simpa only [Bool.and_false] using hpc.symm
    | 4 =>
      by_cases hi : i = 0
      · subst i
        exact hcmp rfl
      · by_cases hw : i.val < rightKeyBitColumn
        · have hpos : controlResidualColumn ≤ i.val := by
            have := fun h : i.val = 0 => hi (Fin.ext h)
            unfold controlResidualColumn
            omega
          simpa only [hi, hw, ↓reduceIte, Bool.and_false] using (hctrl ⟨hpos, hw⟩).symm
        · simp only [hi, hw, ↓reduceIte, Bool.and_false]
    | _ + 5 => simp only [Bool.and_false]

private theorem witness_rightKeyBit (w : LaneWords) :
    w.witness.small.getLsbD rightKeyBitColumn = w.rightKeyBit := by
  simp [LaneWords.witness, rightKeyBitColumn, lessThanColumn, controlResidualColumn]
  cases w.rightKeyBit <;> cases w.lessThan <;> rfl

private theorem witness_lessThan (w : LaneWords) :
    w.witness.small.getLsbD lessThanColumn = w.lessThan := by
  simp only [LaneWords.witness, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft]
  cases w.rightKeyBit <;> cases w.lessThan <;> rfl

private theorem witness_control (w : LaneWords) (i : Fin 64)
    (hi : controlResidualColumn ≤ i.val) (hright : i.val < rightKeyBitColumn) :
    w.witness.small.getLsbD i.val = w.controlResidual.getLsbD (i.val - controlResidualColumn) := by
  have hless : i.val - lessThanColumn ≠ 0 := by
    unfold lessThanColumn
    unfold controlResidualColumn at hi
    omega
  have hwidth : i.val - controlResidualColumn < 64 := by omega
  have hstart : ¬ i.val < controlResidualColumn := by omega
  simp only [LaneWords.witness, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.zeroExtend_eq_setWidth,
    BitVec.getLsbD_setWidth, i.isLt, hwidth, hstart, hright, decide_true, decide_false,
    Bool.not_false, Bool.not_true, Bool.true_and, Bool.false_and, Bool.false_or]
  cases w.rightKeyBit <;> cases w.lessThan <;>
    simp only [show BitVec.ofNat 64 false.toNat = 0#64 from rfl,
      show BitVec.ofNat 64 true.toNat = 1#64 from rfl, BitVec.getLsbD_zero, BitVec.getLsbD_one,
      hless, decide_false, Bool.and_false, Bool.false_or]

private theorem word_eq_zero_iff {n : Nat} (x : BitVec n) :
    x = 0 ↔ ∀ i : Fin n, x.getLsbD i.val = false := by
  change x = 0#n ↔ _
  simp only [BitVec.eq_of_getLsbD_eq_iff, BitVec.getLsbD_zero]
  exact ⟨fun h i => h i.val i.isLt, fun h i hi => h ⟨i, hi⟩⟩

/-- The 64 lane rows hold exactly when the cycle relation does.
This is the paper's Lane lemma (`lem:piop-lane` in `sections/04_piop.tex`),
with `LaneWords` supplying the bitness premise. -/
theorem holds_witness_iff (w : LaneWords) : Holds w.witness ↔ CycleRelation w := by
  constructor
  · intro h
    have rows (i : Fin 64) := (residual_eq_zero_iff w.witness i).mp (h i)
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · apply BitVec.eq_of_getLsbD_eq
      intro j hj
      simpa only [LaneWords.witness, BitVec.getLsbD_and] using (rows ⟨j, hj⟩).1
    · exact (word_eq_zero_iff w.rdResidual).mpr fun i => (rows i).2.1
    · exact (word_eq_zero_iff w.ramResidual).mpr fun i => (rows i).2.2.1
    · exact (word_eq_zero_iff w.nextPCResidual).mpr fun i => (rows i).2.2.2.1
    · apply BitVec.eq_of_getLsbD_eq
      intro j hj
      let i : Fin 64 := ⟨controlResidualColumn + j, by unfold controlResidualColumn; omega⟩
      have hi : controlResidualColumn ≤ i.val ∧ i.val < controlResidualColumn + controlResidualBits := by
        dsimp only [i, controlResidualColumn, controlResidualBits]
        omega
      have hc := (rows i).2.2.2.2.1 hi
      rw [witness_control w i hi.1 hi.2] at hc
      simpa only [i, Nat.add_sub_cancel_left, BitVec.ofNat_eq_ofNat, BitVec.getLsbD_zero] using hc
    · have hc := (rows 0).2.2.2.2.2 rfl
      change (w.laneA.getLsbD 0 && w.witness.small.getLsbD rightKeyBitColumn) =
        w.witness.small.getLsbD lessThanColumn at hc
      rwa [witness_rightKeyBit, witness_lessThan] at hc
  · rintro ⟨hrail, hrd, hram, hpc, hctrl, hcmp⟩
    intro i
    apply (residual_eq_zero_iff w.witness i).mpr
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
    · have h := congrArg (fun x : BitVec 64 => x.getLsbD i.val) hrail
      simpa only [LaneWords.witness, BitVec.getLsbD_and] using h
    · exact (word_eq_zero_iff w.rdResidual).mp hrd i
    · exact (word_eq_zero_iff w.ramResidual).mp hram i
    · exact (word_eq_zero_iff w.nextPCResidual).mp hpc i
    · intro hi
      rw [witness_control w i hi.1 hi.2, hctrl]
      exact BitVec.getLsbD_zero
    · intro hi
      subst i
      change (w.laneA.getLsbD 0 && w.witness.small.getLsbD rightKeyBitColumn) =
        w.witness.small.getLsbD lessThanColumn
      rw [witness_rightKeyBit, witness_lessThan]
      exact hcmp

end BinaryJoltQed.Lane
