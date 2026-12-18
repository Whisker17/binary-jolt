import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DigitLayout
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs

/-!
# Port endpoints for arbitrary committed pointers

The memory tables use Boolean addresses, bit indices and cycles. Every individual digit read
is multilinear in its own block of coordinates. Since those blocks are disjoint, the products
of digit reads still interpolate, even on rows without a decoding.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier Verifier.Transcript
open Protocol.EvalContext (mleAt)

section Interpolation

variable {n m : ℕ} {f g : (Fin n → F128) → F128}

/-- A function interpolates linearly between inputs differing in one coordinate. -/
private def CubeAffine (f : (Fin n → F128) → F128) : Prop :=
  ∀ (i : Fin n) (x y z : Fin n → F128) (t : F128),
    (∀ j, j ≠ i → x j = y j) →
    (∀ j, z j = (1 - t) * x j + t * y j) →
    f z = (1 - t) * f x + t * f y

/-- Constant functions interpolate on each coordinate. -/
private theorem CubeAffine.const (c : F128) : CubeAffine (n := n) (fun _ => c) := by
  intro i x y z t _ _
  ring

/-- Sums of two interpolating functions interpolate. -/
private theorem CubeAffine.add (hf : CubeAffine f) (hg : CubeAffine g) :
    CubeAffine (fun x => f x + g x) := by
  intro i x y z t h hline
  dsimp only
  rw [hf i x y z t h hline, hg i x y z t h hline]
  ring

/-- A scalar can be included in every endpoint weight. -/
private theorem CubeAffine.scale (c : F128) (hf : CubeAffine f) :
    CubeAffine (fun x => c * f x) := by
  intro i x y z t h hline
  dsimp only
  rw [hf i x y z t h hline]
  ring

/-- A right scalar factor can be included in every endpoint weight. -/
private theorem CubeAffine.scaleRight (c : F128) (hf : CubeAffine f) :
    CubeAffine (fun x => f x * c) := by
  simpa only [mul_comm c] using hf.scale c

/-- Interpolation commutes with a finite sum. -/
private theorem CubeAffine.sum {ι : Type} [Fintype ι] {u : ι → (Fin n → F128) → F128}
    (h : ∀ k, CubeAffine (u k)) : CubeAffine (fun x => ∑ k, u k x) := by
  intro i x y z t heq hline
  simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun k _ => h k i x y z t heq hline

/-- A product interpolates if at most one factor can change along each coordinate. -/
private theorem CubeAffine.prod {ι : Type} [Fintype ι] {u : ι → (Fin n → F128) → F128}
    (h : ∀ k, CubeAffine (u k)) (owner : Fin n → ι)
    (hlocal : ∀ i k, k ≠ owner i → ∀ x y, (∀ j, j ≠ i → x j = y j) → u k x = u k y) :
    CubeAffine (fun x => ∏ k, u k x) := by
  classical
  intro i x y z t heq hline
  have hz : ∀ j, j ≠ i → z j = y j := by
    intro j hj
    rw [hline, heq j hj]
    ring
  let rest := Finset.univ.erase (owner i)
  have split (w : Fin n → F128) (hw : ∀ j, j ≠ i → w j = y j) :
      ∏ k, u k w = u (owner i) w * ∏ k ∈ rest, u k y := by
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ (owner i))]
    exact congrArg (_ * ·) (Finset.prod_congr rfl fun k hk =>
      hlocal i k (Finset.mem_erase.mp hk).1 w y hw)
  dsimp only
  rw [split z hz, split x heq, split y (fun _ _ => rfl), h _ i x y z t heq hline]
  ring

/-- Restricting a point to distinct coordinates preserves separate affinity. -/
private theorem CubeAffine.restrict (hf : CubeAffine f)
    (e : Fin n → Fin m) (hinj : Function.Injective e) :
    CubeAffine (fun x => f (x ∘ e)) := by
  intro i x y z t heq hline
  by_cases hi : ∃ j, e j = i
  · obtain ⟨j, rfl⟩ := hi
    exact hf j _ _ _ t (fun k hk => heq _ (fun hh => hk (hinj hh))) (fun k => hline _)
  · have hxy : x ∘ e = y ∘ e := funext fun j => heq _ (fun hj => hi ⟨j, hj⟩)
    have hzy : z ∘ e = y ∘ e := by
      funext j
      simp only [Function.comp_apply, hline, heq (e j) (fun hj => hi ⟨j, hj⟩)]
      ring
    dsimp only
    rw [hxy, hzy]
    ring

/-- The public equality weight uses each point coordinate exactly once. -/
private theorem affine_weight (v : Fin n → F128) :
    CubeAffine (fun x => equalityWeight x v) := by
  unfold equalityWeight Protocol.eq
  apply CubeAffine.prod _ id
  · intro i j h x y he
    rw [he j h]
  · intro k i x y z t _ h
    dsimp only
    rw [h]
    ring

/-- Holding the first coordinate fixed preserves interpolation in the remaining coordinates. -/
private theorem CubeAffine.tail {f : (Fin (n+1) → F128) → F128} (hf : CubeAffine f) (b : F128) :
    CubeAffine (fun x => f (Fin.cons b x)) := by
  intro i x y z t heq hline
  apply hf i.succ _ _ _ t
  · intro j
    refine Fin.cases (fun _ => rfl) (fun k hk => ?_) j
    simpa only [Fin.cons_succ] using heq k (fun he => hk (congrArg Fin.succ he))
  · intro j
    refine Fin.cases ?_ (fun k => ?_) j
    · simp only [Fin.cons_zero]
      ring
    · simpa only [Fin.cons_succ] using hline k

/-- Interpolating one coordinate at a time gives the Boolean vertex expansion. -/
private theorem CubeAffine.vertices (hf : CubeAffine f) (x : Fin n → F128) :
    ∑ v, equalityWeight x (vertexPoint v) * f (vertexPoint v) = f x := by
  induction n with
  | zero =>
    have he : ∀ p : Fin 0 → F128, p = x := fun p => Subsingleton.elim _ _
    simp [equalityWeight, Protocol.eq, he]
  | succ n ih =>
    have hcons (l : Fin 2) (s : Vertex n) :
        vertexPoint (Fin.cons l s) = Fin.cons (![0,1] l) (vertexPoint s) := by
      funext i
      refine Fin.cases rfl (fun _ => rfl) i
    rw [sum_slots, Finset.sum_comm, Fin.sum_univ_two]
    simp only [lane_eq]
    simp only [hcons, mul_assoc, ← Finset.mul_sum,
      Matrix.cons_val_zero, Matrix.cons_val_one, Straddle.laneWeight,
      ite_true, one_ne_zero, ite_false]
    rw [ih (hf.tail 0), ih (hf.tail 1), ← CharTwo.sub_eq_add]
    symm
    apply hf 0 _ _ _ (x 0)
    · intro i
      refine Fin.cases (fun hn => (hn rfl).elim) (fun _ _ => rfl) i
    · intro i
      refine Fin.cases ?_ (fun j => ?_) i
      · simp
      · simp only [Fin.cons_succ, Fin.tail_def]
        ring

/-- Use integer-indexed Boolean tables even if their dimension is given by a separate proof. -/
private theorem CubeAffine.interpolate (hf : CubeAffine f) (x : Fin n → F128) (h : n = m) :
    mleAt (x ∘ Fin.cast h.symm) (fun i => f (indexPoint n i.val)) = f x := by
  subst m
  rw [mleAt, ← Equiv.sum_comp finFunctionFinEquiv, ← hf.vertices x]
  refine Finset.sum_congr rfl fun v _ => ?_
  have hi : indexPoint n (finFunctionFinEquiv v).val = vertexPoint v := by
    unfold indexPoint
    simp only [Nat.mod_eq_of_lt (finFunctionFinEquiv v).isLt]
    exact vertex_bits _
  rw [hi, vertex_bits]
  rfl

end Interpolation

section Digits

variable {n : ℕ} {g : PortGeometry} {family : StraddleFamily}

/-- Affine reads only add coefficients and scale them by committed bits. -/
private theorem affine_digit (i : Fin (pointerChunks n)) (bits : Fin (pointerWidth n) → Bool)
    (c : (Fin (digitWidth n i) → F128) → ℕ → F128)
    (hc : ∀ d, CubeAffine (fun p => c p d)) :
    CubeAffine (fun p => (digitRead i (c p)).apply bits) := by
  simp only [digit_apply]
  apply CubeAffine.add (hc 0)
  apply CubeAffine.sum
  intro j
  exact ((hc _).add (hc 0)).scaleRight _

/-- Each coordinate selects a unique digit block in a product of digit functions. -/
private theorem digit_product
    (u : (i : Fin (pointerChunks n)) → (Fin (digitWidth n i) → F128) → F128)
    (h : ∀ i, CubeAffine (u i)) :
    CubeAffine (fun x => ∏ i, u i (digitPoint x i)) := by
  have hpoint (x : Fin n → F128) (i : Fin (pointerChunks n)) :
      digitPoint x i = x ∘ bitCell i := by
    funext j
    rw [digitPoint, dite_eq_left (show digitStart n i + j.val < n from (bitCell i j).isLt)]
    rfl
  simp only [hpoint]
  apply CubeAffine.prod _ (fun j => ((bitBlocks n).symm j).1)
  · intro j k hk x y he
    apply congrArg (u k)
    funext a
    apply he
    intro hj
    have hcell : bitBlocks n ⟨k, a⟩ = j := hj
    apply hk
    rw [← hcell, Equiv.symm_apply_apply]
  · intro i
    apply (h i).restrict
    intro a b he
    exact Fin.ext (Nat.add_left_cancel (congrArg Fin.val he))

/-- The cycle product interpolates for arbitrary committed cycle indicators. -/
private theorem affine_cycle (reads : PointerReads g family)
    (row : RecordRow family (g.shape family)) :
    CubeAffine (fun x => cycleProduct reads x row) := by
  exact digit_product (n := g.logCycles)
    (fun i p => (digitRead i (fun d => equalityWeight p (indexPoint _ d))).apply row.cycleAux)
    (fun i => affine_digit i _ _ (fun d => affine_weight _))

/-- Each shifted path interpolates in the RAM address, including paths with zero factors. -/
private theorem affine_head (reads : PointerReads g family) (lane : Fin 2)
    (row : RecordRow family (g.shape family)) :
    CubeAffine (fun x => headValue reads x lane row) := by
  unfold headValue
  apply CubeAffine.sum
  intro term
  let coeff := fun (i : Fin (pointerChunks g.logRamWords))
      (p : Fin (digitWidth g.logRamWords i) → F128) (digit : ℕ) =>
    let width := digitWidth g.logRamWords i
    let shift := (headIncoming term i).toNat + if reads.headUsesLane term i then lane.val else 0
    if (digit + shift) / 2 ^ width = (headOutgoing term i).toNat then
      equalityWeight p (indexPoint width (digit + shift))
    else 0
  refine digit_product (n := g.logRamWords)
    (fun i p => (digitRead i (coeff i p)).apply row.baseAux) ?_
  intro i
  apply affine_digit
  intro d
  dsimp only [coeff]
  split <;> split
  all_goals first | exact affine_weight _ | exact CubeAffine.const _

/-- The increment form interpolates over the six bit coordinates. -/
private theorem affine_delta (pair : StraddlePair) (lane : Fin 2)
    (row : RecordRow family (g.shape family)) :
    CubeAffine (fun x => deltaForm pair lane x row) := by
  unfold deltaForm
  apply CubeAffine.sum
  intro bit
  exact (affine_weight _).scaleRight _

/-- Write shares interpolate over the address, with cycle and bit point fixed. -/
private theorem write_address (table : PortTables g) (b : Fin 6 → F128) (r : Fin g.logCycles → F128) :
    CubeAffine (fun x => writeShare (pointerReads g .store) (table .store) x b r) := by
  unfold writeShare
  iterate 3 (apply CubeAffine.sum; intro)
  exact CubeAffine.scale _ (affine_head _ _ _)

/-- Write shares interpolate over the bit point, with cycle and address fixed. -/
private theorem write_bit (table : PortTables g) (a : Fin g.logRamWords → F128)
    (r : Fin g.logCycles → F128) :
    CubeAffine (fun x => writeShare (pointerReads g .store) (table .store) a x r) := by
  unfold writeShare
  iterate 3 (apply CubeAffine.sum; intro)
  exact ((CubeAffine.scale _ (affine_delta (g := g) _ _ _)).scaleRight _).scaleRight _

/-- Write shares interpolate over the cycle, with address and bit point fixed. -/
private theorem write_cycle (table : PortTables g) (a : Fin g.logRamWords → F128) (b : Fin 6 → F128) :
    CubeAffine (fun x => writeShare (pointerReads g .store) (table .store) a b x) := by
  unfold writeShare
  iterate 3 (apply CubeAffine.sum; intro)
  exact (CubeAffine.scale _ (affine_cycle _ _)).scaleRight _

/-- The read table at field points, before restricting the address and cycle to the cube. -/
private def readShare (table : PortTables g)
    (draw : Straddle.ComparisonDraw (g.recordBits family)) (fold : F128)
    (a : Fin g.logRamWords → F128) (r : Fin g.logCycles → F128) : F128 :=
  let reads := pointerReads g family
  ∑ slot, ∑ lane : Fin 2,
    let row := table family slot
    fold * draw.coefficient * Straddle.laneWeight (draw.point 0) lane *
      equalityWeight (Fin.tail draw.point) (vertexPoint slot) * row.selectorSum *
      cycleProduct reads r row * headValue reads a lane row

/-- Read shares interpolate over the address. -/
private theorem read_address (table : PortTables g)
    (draw : Straddle.ComparisonDraw (g.recordBits family)) (fold : F128) (r : Fin g.logCycles → F128) :
    CubeAffine (fun x => readShare (family := family) table draw fold x r) := by
  dsimp only [readShare]
  iterate 2 (apply CubeAffine.sum; intro)
  exact CubeAffine.scale _ (affine_head _ _ _)

/-- Read shares interpolate over the cycle. -/
private theorem read_cycle (table : PortTables g)
    (draw : Straddle.ComparisonDraw (g.recordBits family)) (fold : F128) (a : Fin g.logRamWords → F128) :
    CubeAffine (fun x => readShare (family := family) table draw fold a x) := by
  dsimp only [readShare]
  iterate 2 (apply CubeAffine.sum; intro)
  exact (CubeAffine.scale _ (affine_cycle _ _)).scaleRight _

end Digits

section Endpoints

variable {g : PortGeometry} {O : OracleBundle} {admitted : Admitted}
  {view : Cycles.TableView admitted O} (placement : PortPlacement g view)
  (data : O.Data) (input : PortInput g)

/-- Equality-weighted summation is independent of the order of the three tables. -/
private theorem endpoint_order {a c : ℕ} (address : Fin a → F128) (bits : Fin 6 → F128)
    (r : Fin c → F128) (w : Fin (2^a) → Fin 64 → Fin (2^c) → F128) :
    Memory.Read.threePartValue address bits r w =
      mleAt r (fun cycle => mleAt address fun word => mleAt bits fun bit => w word bit cycle) := by
  simp only [Memory.Read.threePartValue, mleAt, Finset.mul_sum]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun word _ => ?_
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun bit _ => Finset.sum_congr rfl fun cycle _ => by ring

/-- The memory writer interpolates to the same write share at either cycle point. -/
private theorem writer_endpoint (writer : Fin (Memory.Read.writerCount (memoryPlan g)))
    (r : Fin g.logCycles → F128) :
    Memory.Read.threePartValue (placement.addressPoint input) input.shared.wordBits
      (placement.cyclePoint r) ((memoryHooks placement).writeTable writer data) =
      writeShare (pointerReads g .store) (placement.tables data .store)
        input.shared.address input.shared.wordBits r := by
  let table := placement.tables data
  let a := input.shared.address
  let b := input.shared.wordBits
  have hcycle : g.logCycles = admitted.logT := congrArg PortGeometry.logCycles placement.dimensions
  rw [endpoint_order]
  refine Eq.trans ?_ ((write_cycle table a b).interpolate r hcycle)
  apply congrArg (mleAt (placement.cyclePoint r))
  funext cycle
  refine Eq.trans ?_ ((write_address table b (indexPoint _ cycle.val)).interpolate a placement.ram)
  apply congrArg (mleAt (placement.addressPoint input))
  funext word
  exact (write_bit table (indexPoint _ word.val) (indexPoint _ cycle.val)).interpolate b rfl

/-- The accessor interpolates to the folded share at the public address and cycle points. -/
private theorem accessor_endpoint (family : StraddleFamily)
    (draw : Straddle.ComparisonDraw (g.recordBits family)) (fold : F128) :
    Memory.Read.twoPartValue (placement.addressPoint input)
      (placement.cyclePoint input.shared.read)
      (fun word cycle => accessTable g family (placement.tables data) draw fold word.val cycle.val) =
      readShare (family := family) (placement.tables data) draw fold
        input.shared.address input.shared.read := by
  let table := placement.tables data
  have hcycle : g.logCycles = admitted.logT := congrArg PortGeometry.logCycles placement.dimensions
  refine Eq.trans ?_ ((read_address (family := family) table draw fold input.shared.read).interpolate
    input.shared.address placement.ram)
  unfold Memory.Read.twoPartValue mleAt
  refine Finset.sum_congr rfl fun word _ => ?_
  dsimp only
  rw [← (read_cycle (family := family) table draw fold (indexPoint _ word.val)).interpolate
    input.shared.read hcycle]
  simp only [mleAt, Finset.mul_sum, mul_assoc]
  rfl

/-- The port table indexes the lane with the low bit and the record with the remaining bits. -/
private theorem lane_slot_index {n : ℕ} (s : Vertex n) (l : Fin 2) :
    (finFunctionFinEquiv (Fin.cons l s : Vertex (n+1))).val =
      l.val + 2 * (finFunctionFinEquiv s).val := by
  simp only [finFunctionFinEquiv_apply, Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ,
    Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Lifting a word selected by a row flag preserves its selector. -/
private theorem selected_word (word : BitVec 64) (b : Fin 6 → F128) (s : F128) :
    mleAt b (fun i => s * bitValue (word.getLsbD i.val)) = s * wordLift b word := by
  rw [mleAt, wordLift, Protocol.lift, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by unfold bitValue; ring

/-- The bitwise comparison target is the slot sum of the selected old-word lifts. -/
private theorem old_target (family : StraddleFamily) (position : ℕ)
    (hfamily : (occupiedFamilies g)[position]? = some family)
    (draw : Straddle.ComparisonDraw (g.recordBits family)) :
    (memoryHooks placement).target position ⟨g.recordBits family + 1, 1⟩
      (draw.point, fun _ => draw.coefficient) input.shared.wordBits data =
      ∑ slot, ∑ lane : Fin 2, draw.coefficient * Straddle.laneWeight (draw.point 0) lane *
        equalityWeight (Fin.tail draw.point) (vertexPoint slot) *
        (placement.tables data family slot).selectorSum *
        oldWordForm lane input.shared.wordBits (placement.tables data family slot) := by
  have hget : (occupiedFamilies g).getD position .load = family := by simp [List.getD, hfamily]
  dsimp only [Memory.Read.PortHooks.target, Memory.Read.comparisonValue, memoryHooks]
  rw [hget, ← Equiv.sum_comp finFunctionFinEquiv, sum_slots]
  refine Finset.sum_congr rfl fun slot _ => Finset.sum_congr rfl fun lane _ => ?_
  have hidx := lane_slot_index slot lane
  have hslot : (finFunctionFinEquiv (Fin.cons lane slot : Vertex (g.recordBits family+1))).val / 2 =
      (finFunctionFinEquiv slot).val := by rw [hidx]; omega
  have hlane : (if (finFunctionFinEquiv (Fin.cons lane slot : Vertex (g.recordBits family+1))).val.testBit 0
      then (1 : Fin 2) else 0) = lane := by
    rw [hidx, Nat.testBit_eq_decide_div_mod_eq]
    fin_cases lane <;> simp
  simp only [hslot, hlane, vertex_recovered, vertex_bits, Fintype.sum_unique, oldWordForm]
  erw [selected_word ((placement.tables data family slot).oldWord lane)
    input.shared.wordBits (placement.tables data family slot).selectorSum]
  rw [← show equalityWeight draw.point (vertexPoint (Fin.cons lane slot)) =
      Protocol.eq draw.point (vertexPoint (Fin.cons lane slot)) from rfl, lane_eq]
  ring

open Memory.Read

/-- The comparison contribution before the protection fold, zero for an empty plan. -/
private def comparisonContribution (share : (shape : ComparisonShape) →
    Fin (2 ^ shape.pointBits) → Fin shape.ports → F128) (position : ℕ) :
    (shapes : List ComparisonShape) → ComparisonOutcome shapes → F128
  | [], _ => 0
  | shape :: rest, outcome => comparisonRead share (shape :: rest) outcome position

/-- A straddle comparison has one port. Its coefficient multiplies the share at each
lane and record, weighted by the comparison point. -/
private theorem comparison_contribution (share : (shape : ComparisonShape) →
    Fin (2 ^ shape.pointBits) → Fin shape.ports → F128) (bits : ℕ)
    (shapes : List ComparisonShape) (outcome : ComparisonOutcome shapes) (position : ℕ)
    (found : shapes[position]? = some ⟨bits, 1⟩) :
    let draw := comparisonAt shapes outcome position
    comparisonContribution share position shapes outcome =
      ∑ index : Fin (2 ^ bits), Protocol.eq (fun i : Fin bits => draw.1.getD i.val 0)
        (Protocol.bits index) * (draw.2 * share ⟨bits, 1⟩ index 0) := by
  induction shapes generalizing position with
  | nil => simp at found
  | cons shape rest ih =>
    cases position with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at found
      subst shape
      simp [comparisonContribution, comparisonRead, comparisonAt, List.ofFn_succ]
    | succ position =>
      cases rest with
      | nil => simp at found
      | cons next rest =>
        exact ih outcome.2 position (by simpa using found)

/-- Each occupied family contributes one comparison in the same position as its accessor. -/
private theorem accessor_plan (family : StraddleFamily)
    (accessor : Fin (accessorCount (memoryPlan g)))
    (hfamily : (occupiedFamilies g)[accessor.val]? = some family) :
    (accessorFamilies (memoryPlan g)).get accessor =
        ⟨some ⟨g.recordBits family + 1, 1⟩, false, family == .store⟩ ∧
      comparisonPosition (memoryPlan g) accessor = accessor.val ∧
      (portComparisons (memoryPlan g))[accessor.val]? = some ⟨g.recordBits family + 1, 1⟩ := by
  have all : accessorFamilies (memoryPlan g) = memoryPlan g := by
    apply List.filter_eq_self.mpr
    intro entry member
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
    rfl
  have comparisons (families : List StraddleFamily) :
      portComparisons (families.map fun f => ⟨some ⟨g.recordBits f + 1, 1⟩, false, f == .store⟩) =
        families.map fun f => (⟨g.recordBits f + 1, 1⟩ : ComparisonShape) := by
    induction families <;> simp_all only [portComparisons, List.map_cons, List.filterMap_cons,
      List.map_nil, List.filterMap_nil]
  have bound := List.getElem?_eq_some_iff.mp hfamily
  refine ⟨?_, ?_, ?_⟩
  · apply Option.some.inj
    change some (accessorFamilies (memoryPlan g))[accessor.val] = _
    rw [← List.getElem?_eq_getElem, all]
    simp only [memoryPlan, List.getElem?_map, hfamily, Option.map_some]
  · rw [comparisonPosition, all]
    simp only [memoryPlan, ← List.map_take, comparisons, List.length_map,
      List.length_take, min_eq_left bound.choose.le]
  · simp only [memoryPlan, comparisons, List.getElem?_map, hfamily, Option.map_some]

/-- Folding the compared reads gives the access table at each Boolean word and cycle. -/
private theorem access_table (family : StraddleFamily)
    (draws : PortDraws admitted.logKRam (memoryPlan g))
    (accessor : Fin (accessorCount (memoryPlan g)))
    (hfamily : (occupiedFamilies g)[accessor.val]? = some family) :
    let params := readParameters g family draws accessor.val
    (memoryHooks placement).readTable draws accessor data =
      fun word cycle => accessTable g family (placement.tables data) params.1 params.2
        word.val cycle.val := by
  intro params
  funext word cycle
  obtain ⟨entry, position, found⟩ := accessor_plan family accessor hfamily
  let share := fun shape index port =>
    (memoryHooks placement).comparedRead accessor shape data index port word cycle
  let folds := List.ofFn (protectionFolds (memoryPlan g) draws.2)
  let selected := (accessorFamilies (memoryPlan g)).get accessor
  let pos := comparisonPosition (memoryPlan g) accessor
  change (if selected.comparison.isSome then folds.getD pos 0 *
    comparisonContribution share pos (portComparisons (memoryPlan g)) draws.1 else 0) +
    (if selected.readsVirtually then folds.getD (portComparisons (memoryPlan g)).length 0 *
      (memoryHooks placement).virtualRead accessor data word cycle else 0) = _
  simp only [selected, pos, entry, position, Bool.false_eq_true, Option.isSome_some,
    ↓reduceIte, add_zero]
  rw [comparison_contribution share _ _ _ _ found]
  have hget : (occupiedFamilies g).getD accessor.val .load = family := by simp [List.getD, hfamily]
  dsimp only [share, memoryHooks, accessTable]
  rw [hget, ← Equiv.sum_comp finFunctionFinEquiv, sum_slots, Finset.mul_sum]
  refine Finset.sum_congr rfl fun slot _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun lane _ => ?_
  have hidx := lane_slot_index slot lane
  have hslot : (finFunctionFinEquiv (Fin.cons lane slot : Vertex (g.recordBits family+1))).val / 2 =
      (finFunctionFinEquiv slot).val := by rw [hidx]; omega
  have hlane : (if (finFunctionFinEquiv (Fin.cons lane slot : Vertex (g.recordBits family+1))).val.testBit 0
      then (1 : Fin 2) else 0) = lane := by
    rw [hidx, Nat.testBit_eq_decide_div_mod_eq]
    fin_cases lane <;> simp
  simp only [hslot, hlane, vertex_recovered, vertex_bits]
  change params.2 * (equalityWeight params.1.point (vertexPoint (Fin.cons lane slot)) * _) = _
  rw [lane_eq]
  dsimp only [params, readParameters, folds]
  ring

end Endpoints

/-- The two read reductions use the same comparison draws and selector as the memory hooks. -/
theorem deriveReadSums (ht : TableSum) (ha : AccessSum) : PortReadSumsEq := by
  intro O admitted g view placement input data family draws accessor hfamily
    params upstream hpoint hweight hfold hooks endpoints
  dsimp only [upstream] at hpoint hweight hfold
  constructor
  · rw [ht, old_target placement data input family accessor.val hfamily]
    simp only [hpoint, hweight]
  · dsimp only [endpoints, hooks, Memory.Read.portEndpoints]
    rw [Fin.append_left, ha]
    rw [access_table placement data family draws accessor hfamily,
      accessor_endpoint placement data input family]
    simp only [readShare, hpoint, hweight, hfold, params]

/-- The evaluations at zero and one recover the constant and slope of an affine fold. -/
private theorem fold_iff (v r x y : F128) :
    (∀ w : F128, v + w * r = x + w * y) ↔ r = y ∧ v = x := by
  constructor
  · intro h
    have hv : v = x := by simpa using h 0
    exact ⟨add_left_cancel (by simpa only [hv, one_mul] using h 1 : x + r = x + y), hv⟩
  · rintro ⟨rfl, rfl⟩ _
    rfl

/-- Both write endpoints interpolate one common table, with independent cycle points. -/
theorem deriveWriteClaims (hw : PortWriteSumEq) : PortWriteClaimsIff := by
  intro O admitted g view placement input data draws writer parameters
  dsimp only
  conv_lhs =>
    enter [weight]
    rw [hw g _ placement.tables input _ data]
  simp only [portWriteTarget, Option.map_some, Option.getD_some, fold_iff,
    Memory.Read.portEndpoints, Fin.append_right]
  have hread := writer_endpoint placement data input writer input.shared.read
  have hvalue := writer_endpoint placement data input writer input.shared.value
  rw [endpoint_order] at hvalue
  rw [hread]
  apply and_congr_right
  intro _
  exact iff_of_eq (congrArg (Eq _) hvalue.symm)

end BinaryJoltQed.Piop.Reduce.Ports
