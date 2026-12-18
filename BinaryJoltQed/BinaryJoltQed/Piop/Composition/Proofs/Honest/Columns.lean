import BinaryJoltQed.Piop.Composition.Defs.Reduction
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
import BinaryJoltQed.Protocol.Routes.Correct.Sources

/-!
# Honest added columns of the cycle reduction

The load increment reads the first word. Each relative address bit is a parity of
indicator columns, including on a row with several set indicators in one chunk.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Protocol Verifier.Transcript Integer.Bridge Reduce.Ports Reduce.Cycles
open private equality_weight from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Configured

/-- The values on singleton rows reconstruct the decoded bit on every Boolean row. -/
private def LinearBit (f : (Fin Layout.width → Bool) → Bool) : Prop :=
  ∀ row, (Tables.ofBool (f row) : F128) =
    ∑ y : Fin Layout.width, Tables.ofBool (f (fun b => b == y)) * Tables.ofBool (row y)

/-- A missing column contributes zero. -/
private theorem zero_linear : LinearBit (fun _ => false) := by
  intro row
  simp [Tables.ofBool]

/-- A column read selects its own singleton when the column exists. -/
private theorem read_linear (n : ℕ) : LinearBit (fun row => Layout.readColumn row n) := by
  intro row
  by_cases h : n < Layout.width
  · rw [Finset.sum_eq_single (⟨n, h⟩ : Fin Layout.width)]
    · simp [Layout.readColumn, h, Tables.ofBool]
    · intro y _ ne
      simp only [Layout.readColumn, dite_eq_left h, Tables.ofBool, beq_iff_eq,
        ite_eq_right (Ne.symm ne), zero_mul]
    · simp
  · simp [Layout.readColumn, h, Tables.ofBool]

/-- Bitwise parity becomes addition in the binary field. -/
private theorem xor_linear {f g : (Fin Layout.width → Bool) → Bool} (hf : LinearBit f)
    (hg : LinearBit g) : LinearBit (fun row => f row ^^ g row) := by
  intro row
  simp only [Tables.ofBool_xor, add_mul, Finset.sum_add_distrib]
  rw [hf row, hg row]

/-- The digit decoder takes a parity over the indicators selected by the index bit. -/
private theorem digitBit_linear (s k i : ℕ) :
    LinearBit (fun row => Layout.digitBit row s k i) := by
  suffices ∀ n, LinearBit (fun row => (List.range n).foldl
      (fun acc j => acc ^^ (Layout.readColumn row (s + j) && (j + 1).testBit i)) false) from
    this (Layout.indicators k)
  intro n
  induction n with
  | zero => exact zero_linear
  | succ n ih =>
    simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    refine xor_linear ih ?_
    cases h : (n + 1).testBit i
    · simp only [Bool.and_false]
      exact zero_linear
    · simp only [Bool.and_true]
      exact read_linear _

/-- The first three bits read the position digit. Each higher bit reads at most one RAM digit. -/
private theorem address_bit (widths : Layout.ChunkWidths) (i : Fin 64) :
    LinearBit (fun row => (BitVec.ofNat 64
      (8 * Layout.ramIndex widths row + Layout.digit row (Layout.posChunkStart 0) 3)).getLsbD i.val) := by
  have decode (row : Fin Layout.width → Bool) :
      (BitVec.ofNat 64 (8 * Layout.ramIndex widths row +
        Layout.digit row (Layout.posChunkStart 0) 3)).getLsbD i.val =
      if i.val < 3 then Layout.digitBit row (Layout.posChunkStart 0) 3 i.val
      else Routes.locatedBit row (Routes.ramAddressDigit.go i.val 3 (Layout.ramChunks widths)) := by
    simp only [BitVec.getLsbD_ofNat, i.isLt, decide_true, Bool.true_and]
    rw [Nat.add_comm (8 * _) _, show (8 : ℕ) = 2 ^ 3 by rfl,
      Routes.testBit_add_two_pow_mul _ _ 3 i.val (digit_lt_two_pow row _ _)]
    split
    · rename_i low
      rw [Routes.testBit_digit, decide_eq_true low, Bool.true_and]
    · rename_i high
      exact Routes.testBit_indexOf_go row i.val (Layout.ramChunks widths) 3 (le_of_not_gt high)
  simp only [decode]
  by_cases low : i.val < 3
  · simp only [low, ↓reduceIte]
    exact digitBit_linear _ _ _
  · simp only [low, ↓reduceIte]
    cases Routes.ramAddressDigit.go i.val 3 (Layout.ramChunks widths) with
    | none => exact zero_linear
    | some pair =>
      obtain ⟨⟨s, k⟩, d⟩ := pair
      exact digitBit_linear s k d

/-- Lifting the address commutes with reconstructing each bit from the trace columns. -/
theorem address_linear (widths : Layout.ChunkWidths) (point : Fin 6 → F128)
    (row : Fin 256 → Bool) :
    addressValue widths point row =
      ∑ y : Fin 256, addressValue widths point (fun b => b == y) * Tables.ofBool (row y) := by
  simp only [addressValue, wordLift, Protocol.lift, Finset.sum_mul]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [mul_assoc, ← Finset.mul_sum]
  exact congrArg (_ * ·) (address_bit widths i row)

/-- The increment functional weights the first 64 columns by the word-bit point. -/
private theorem increment_columns {T : ℕ} (bits : Fin T → Fin 256 → F128) (j : Fin T)
    (p : Fin 6 → F128) :
    EvalContext.mleAt p (fun i => Tables.incTable bits i j) =
      ∑ y, BridgeRead.weight p y .increment * bits j y := by
  have atColumn (y : Fin 256) : bits j y = Tables.column bits j y.val := by
    simp [Tables.column, y.isLt]
  simp only [EvalContext.mleAt, equality_weight, Tables.incTable, Layout.incColumn,
    BridgeRead.weight, ite_mul, zero_mul, atColumn]
  rw [Fin.sum_univ_eq_sum_range (fun y =>
      if y < 2 ^ wordBits then Integer.cubeWeight p y * Tables.column bits j y else 0),
    ← Finset.sum_filter, Fin.sum_univ_eq_sum_range
      (fun y => Integer.cubeWeight p y * Tables.column bits j y)]
  apply congrArg (fun s : Finset ℕ => ∑ y ∈ s, Integer.cubeWeight p y * Tables.column bits j y)
  ext i
  simp only [Finset.mem_filter, Finset.mem_range, wordBits]
  omega

variable {admitted : Verifier.Admitted} {geometry : PortGeometry} {bundle : OracleBundle}

/-- In both schedules the native reports and the optional bridge cover all added columns. -/
theorem router_columns (router : RouterClaims admitted geometry) (trace : BitTable admitted)
    (bridge : Option (AddedColumnClaim 256))
    (increment : geometry.occupied .load = true →
      router.increment = Router.Cycles.tableAt admitted (Tables.incTable (fieldTable trace))
        (EvalContext.slice router.slot 0 6) router.cycle)
    (address : ∀ cells ∈ router.cells, cells.address = Straddle.tableValue
      (fun j => addressValue admitted.widths (EvalContext.slice router.slot 0 6) (trace j))
        router.cycle)
    (extra : ∀ c ∈ bridge, c.value = ∑ j, Protocol.eq router.cycle (Protocol.bits j) *
      ∑ y, c.columnWeight y * fieldTable trace j y) :
    ∀ c ∈ addedColumns router bridge, c.value = ∑ j, Protocol.eq router.cycle (Protocol.bits j) *
      ∑ y, c.columnWeight y * fieldTable trace j y := by
  have member {α : Type} {x : α} {o : Option α} : x ∈ o.toList ↔ x ∈ o := by
    cases o <;> simp [eq_comm]
  intro c hc
  simp only [addedColumns, List.mem_append, List.mem_map, member] at hc
  rcases hc with (hi | hb) | ⟨cells, mem, rfl⟩
  · split at hi
    · rename_i occupied
      obtain rfl := List.mem_singleton.mp hi
      refine (increment occupied).trans ?_
      rw [Router.Cycles.tableAt, EvalContext.mleAt]
      refine Finset.sum_congr rfl fun j _ => ?_
      exact congrArg (_ * ·) (increment_columns (fieldTable trace) j (EvalContext.slice router.slot 0 6))
    · contradiction
  · exact extra c hb
  · refine (address cells mem).trans ?_
    rw [Straddle.tableValue, Router.Cycles.eval_table_eq_mleAt, EvalContext.mleAt]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact congrArg (_ * ·) (address_linear admitted.widths (EvalContext.slice router.slot 0 6) (trace j))

/-- The honest cycle messages supply the increment and the shared address whenever required. -/
theorem reported_columns (geometry : PortGeometry)
    (native : Memory.Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (tables : bundle.Data → PortTables geometry) (input : Router.Cycles.Input admitted)
    (data : bundle.Data) {advice : Bool} (cycle : Fin admitted.logT → F128)
    (values : CycleValues advice (geometry.occupied .load) (geometry.occupied .store))
    (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry))
    (opening : StraddleOpening (geometry.occupied .load) (geometry.occupied .store))
    (bridge : Option (AddedColumnClaim 256))
    (honest : values = routerValues (bundle := bundle) native trace records input
      (geometry.occupied .load) advice (geometry.occupied .store) cycle data)
    (honestLinks : opening =
      (links (bundle := bundle) geometry native trace tables input).openingAt linked cycle data)
    (extra : ∀ c ∈ bridge, c.value = ∑ j, Protocol.eq cycle (Protocol.bits j) *
      ∑ y, c.columnWeight y * fieldTable (trace data) j y) :
    ∀ c ∈ addedColumns (routerClaims geometry input cycle values linked opening) bridge,
      c.value = ∑ j, Protocol.eq cycle (Protocol.bits j) *
        ∑ y, c.columnWeight y * fieldTable (trace data) j y := by
  refine router_columns (routerClaims geometry input cycle values linked opening)
    (trace data) bridge ?_ ?_ extra
  · intro occupied
    change values.incrementValue = _
    rw [CycleValues.incrementValue, dite_eq_left occupied, honest]
    rfl
  · intro cells mem
    change cells ∈ (if (occupiedFamilies geometry).isEmpty then none else some opening.shared) at mem
    split at mem
    · simp at mem
    · rename_i nonempty
      have present : (geometry.occupied .load || geometry.occupied .store) = true := by
        cases load : geometry.occupied .load <;> cases store : geometry.occupied .store
        · simp [occupiedFamilies, load, store] at nonempty
        all_goals rfl
      have same : opening.shared = cells := Option.some.inj mem
      rw [← same, StraddleOpening.shared, dite_eq_left present, honestLinks]
      rfl

/-- A singleton bridge claim has exactly the added-column sum at the router point. -/
theorem bridge_columns (view : BridgeView bundle) (record : StageInput view.admitted)
    (data : bundle.Data) (claim : AddedColumnClaim 256)
    (checked : termsSum ((committedTable view).traceRow data)
      (addedClaimTerms record ![claim] ![1]) = claim.value) :
    claim.value = ∑ j, Protocol.eq (pointOf record.r₃) (Protocol.bits j) *
      ∑ y, claim.columnWeight y * sheetZero ((committedTable view).traceRow data j) y := by
  have unit : Pi.single (0 : Fin 1) (1 : F128) = ![1] := by
    funext i
    rw [Fin.eq_zero i]
    simp
  have sum := added_sum record ((committedTable view).traceRow data) ![claim] 0
  rw [unit] at sum
  refine checked.symm.trans (sum.trans ?_)
  refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
  refine Finset.sum_congr rfl fun y _ => congrArg (_ * ·) ?_
  have first (row : Fin 256 → F128) (column : Fin 256) :
      row column = sheetZero row column := by
    simp only [sheetZero, dite_eq_left column.isLt]
  exact first _ y

end BinaryJoltQed.Piop.Composition
