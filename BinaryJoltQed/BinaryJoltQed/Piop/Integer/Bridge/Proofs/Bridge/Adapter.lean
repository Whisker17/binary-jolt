import BinaryJoltQed.Piop.Integer.Bridge.ConfiguredStatements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Cube
import Mathlib.Data.List.GetD

/-!
# The gather and straddle links in the configured cycle batch

The cycle batch checks the integer gather at the two shared points while preserving the native,
port and straddle claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.AdapterProofs

open Interactive Verifier.Transcript Hosted Router.Cycles Protocol CPoly
open BinaryJoltQed.Verifier (Admitted)

variable {O : OracleBundle}

/-- A block of a flattened list starts after the total length of all preceding blocks. -/
private theorem block_at_offset {α : Type} {n : ℕ} (blocks : Fin n → List α) (i : Fin n) :
    ∃ left right : List α,
      (List.finRange n).flatMap blocks = left ++ blocks i ++ right ∧
      left.length = ∑ j ∈ Finset.Iio i, (blocks j).length := by
  induction n with
  | zero => exact i.elim0
  | succ n ih =>
    have hRange : List.finRange (n + 1) =
        (List.finRange n).map Fin.castSucc ++ [Fin.last n] := by
      simpa only [List.ofFn_eq_map, List.map_id, id_eq, List.concat_eq_append] using
        (List.ofFn_succ' (id : Fin (n + 1) → Fin (n + 1)))
    rw [hRange, List.flatMap_append, List.flatMap_map, List.flatMap_singleton]
    refine Fin.lastCases ?_ (fun j => ?_) i
    · refine ⟨_, [], by rw [List.append_nil], ?_⟩
      rw [List.length_flatMap, Fin.Iio_last_eq_map, Finset.sum_map,
        ← List.ofFn_eq_map, List.sum_ofFn]
      rfl
    · obtain ⟨left, right, hSplit, hLength⟩ := ih (fun a => blocks a.castSucc) j
      refine ⟨left, right ++ blocks (Fin.last n), ?_, ?_⟩
      · rw [hSplit, List.append_assoc]
      · rw [Fin.Iio_castSucc, Finset.sum_map]
        exact hLength

/-- A source reads its own columns at the offsets assigned by the flattened plan. -/
theorem read_at_offset (view : BridgeView O) {n : ℕ} (reads : Fin n → BridgeRead)
    (hPlan : ReadPlanMatches view reads) (source : Fin view.sourceCount)
    (value : BridgeRead → F128) (offset : ℕ)
    (hOffset : offset < (view.registration.source source).reads.length) :
    (List.ofFn fun i => value (reads i)).getD (readStart view source + offset) 0 =
      value (view.registration.source source).reads[offset] := by
  obtain ⟨left, right, hSplit, hLength⟩ := block_at_offset
    (fun i => (view.registration.source i).reads) source
  change List.ofFn reads = _ at hPlan
  have hValues : (List.ofFn fun i => value (reads i)) = (readPlan view).map value := by
    rw [← hPlan, List.map_ofFn]
    rfl
  rw [hValues, readPlan, hSplit, List.append_assoc, List.map_append, readStart, ← hLength,
    List.getD_append_right _ _ _ _ (by simp), List.length_map, Nat.add_sub_cancel_left,
    List.map_append, List.getD_append _ _ _ _ (by simpa using hOffset),
    List.getD_eq_getElem _ _ (by simpa using hOffset), List.getElem_map]

/-- The expanded list has the prescribed length and recovers the native sources for
each choice of occupied load and store cells. -/
theorem cycle_opening_order : CycleOpeningOrder := by
  intro load store cells
  cases load <;> cases store <;> constructor <;> rfl

/-- The seven position reads are exactly the nonzero entries of the restored digit table. -/
private theorem pos_succ {n : ℕ} (bits : Fin n → Fin 256 → F128)
    (chunk : Fin 2) (entry : Fin 7) (cycle : Fin n) :
    Tables.posTable bits chunk entry.succ cycle =
      Tables.column bits cycle (Layout.posColumn chunk entry) := by
  simp [Tables.posTable, Tables.restoredEntry, Layout.posColumn, Layout.posChunkStart,
    ← Nat.add_assoc]

/-- The restored zero entry is one plus the sum of the seven stored entries. -/
private theorem pos_zero {n : ℕ} (bits : Fin n → Fin 256 → F128)
    (chunk : Fin 2) (cycle : Fin n) :
    Tables.posTable bits chunk 0 cycle =
      1 + ∑ entry : Fin 7, Tables.column bits cycle (Layout.posColumn chunk entry) := by
  simp only [Tables.posTable, Tables.restoredEntry, Fin.val_zero, ite_true,
    Finset.sum_Ico_eq_sum_range, Finset.sum_range]
  congr 1

/-- Only the three low bits contribute to the binary position word. -/
private theorem binary_position {n : ℕ} (bits : Fin n → Fin 256 → F128)
    (p : Fin wordBits → F128) (chunk : Fin 2) (cycle : Fin n) :
    (∑ bit : Fin (2 ^ wordBits), cubeWeight p bit * ∑ digit : Fin 8,
      if digit.val.testBit bit then Tables.posTable bits chunk digit cycle else 0) =
    ∑ entry : Fin 7, Tables.column bits cycle (Layout.posColumn chunk entry) *
      ∑ bit : Fin 3, if (entry.val + 1).testBit bit then cubeWeight p bit else 0 := by
  rw [show (2 : ℕ) ^ wordBits = 3 + 61 from rfl, Fin.sum_trunc (a := 3) (b := 61)]
  · simp only [Fin.sum_univ_succ (n := 7), Fin.val_zero, Nat.zero_testBit, Bool.false_eq_true,
      ite_false, zero_add, pos_succ, Fin.val_succ, Fin.val_castAdd, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun entry _ => Finset.sum_congr rfl fun bit _ => ?_
    split <;> simp [mul_comm]
  · intro bit
    suffices h : ∀ digit : Fin 8, digit.val.testBit (3 + bit.val) = false by simp [h]
    intro digit
    apply Nat.testBit_lt_two_pow
    exact lt_of_lt_of_le (show digit.val < 2 ^ 3 from digit.isLt)
      (Nat.pow_le_pow_right (by decide) (by simp))

/-- The one-hot position word uses the restored zero entry and seven independent columns. -/
private theorem oneHot_position {n : ℕ} (bits : Fin n → Fin 256 → F128)
    (p : Fin wordBits → F128) (chunk : Fin 2) (cycle : Fin n) :
    (∑ bit : Fin (2 ^ wordBits), cubeWeight p bit *
      if h : bit.val < 8 then Tables.posTable bits chunk ⟨bit.val, h⟩ cycle else 0) =
    cubeWeight p 0 + ∑ entry : Fin 7, Tables.column bits cycle (Layout.posColumn chunk entry) *
      (cubeWeight p (entry.val + 1) + cubeWeight p 0) := by
  rw [show (2 : ℕ) ^ wordBits = 8 + 56 from rfl, Fin.sum_trunc (a := 8) (b := 56)]
  · simp only [Fin.val_castAdd, Fin.isLt, dite_true, Fin.eta]
    rw [Fin.sum_univ_succ (n := 7)]
    simp only [pos_zero, pos_succ, Fin.val_zero, Fin.val_succ, mul_add, mul_one, Finset.mul_sum,
      Finset.sum_add_distrib]
    simp only [mul_comm (cubeWeight p _) _, add_assoc, add_comm]
  · intro bit
    simp

/-- Multilinear evaluation commutes with an affine combination of columns. -/
private theorem eval_columns {n k : ℕ} (p : Fin n → F128)
    (columns : Fin k → Fin (2 ^ n) → F128) (weights : Fin k → F128) (constant : F128) :
    multilinearAt p (fun cycle => constant + ∑ i, columns i cycle * weights i) =
      constant + ∑ i, multilinearAt p (columns i) * weights i := by
  simp only [multilinearAt, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, sum_cubeWeight,
    one_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  simp only [Finset.sum_mul, mul_assoc]

/-- An increment read adds the extension of the increment word to the base opening. -/
private theorem eval_increment (view : BridgeView O) (data : O.Data)
    (p : Fin wordBits → F128) (r : Fin view.logT → F128)
    (base : Fin (2 ^ wordBits) → Fin (2 ^ view.logT) → F128) :
    multilinearAt r (atBitPoint p base) + readValue view data p r .increment =
    multilinearAt r (atBitPoint p (fun bit cycle =>
      base bit cycle + Tables.incTable (fieldTable (view.trace data)) bit cycle)) := by
  simp only [multilinearAt, atBitPoint, mul_add, Finset.sum_add_distrib, readValue,
    BridgeView.bitsColumnAt, Tables.incTable, Layout.incColumn, Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- Native openings and the reads of a source reconstruct its multilinear extension. -/
theorem eval_source (view : BridgeView O) (data : O.Data)
    (p : Fin wordBits → F128) (r : Fin view.logT → F128) (values : List F128)
    (hValues : NativeValuesAgree view data p r values)
    (source : SourceId) (read : ℕ → F128)
    (hRead : ∀ k (h : k < source.reads.length),
      read k = readValue view data p r source.reads[k]) :
    source.nativeClaim (GatherSources.ofExpanded view.straddleLoad view.straddleStore values)
      read p = multilinearAt r (atBitPoint p (view.nativeSource source data)) := by
  obtain ⟨cells, rfl, hSources⟩ := hValues
  rw [(cycle_opening_order _ _ cells).2, hSources]
  cases source
  case rdOut | ramPost =>
    rw [SourceId.nativeClaim, hRead 0 (by decide)]
    exact eval_increment view data p r _
  case jalrLowBit | keysDiffer =>
    rw [SourceId.nativeClaim, hRead 0 (by decide)]
    unfold atBitPoint
    simp only [BridgeView.nativeSource, ← Finset.sum_mul, sum_cubeWeight, one_mul]
    rfl
  case position chunk =>
    have hColumn (i : Fin 7) : read i = view.bitsColumnAt data (Layout.posColumn chunk i) r := by
      rw [hRead i.val (by simp [SourceId.reads])]
      simp [SourceId.reads, readValue]
    unfold atBitPoint
    simp only [SourceId.nativeClaim, hColumn, BridgeView.nativeSource, binary_position]
    have hEval := eval_columns r
      (fun i cycle => Tables.column (fieldTable (view.trace data)) cycle (Layout.posColumn chunk i))
      (fun i => ∑ bit : Fin 3, if (i.val + 1).testBit bit then cubeWeight p bit else 0) 0
    simpa only [zero_add, BridgeView.bitsColumnAt] using hEval.symm
  case positionOneHot chunk =>
    have hColumn (i : Fin 7) : read i = view.bitsColumnAt data (Layout.posColumn chunk i) r := by
      rw [hRead i.val (by simp [SourceId.reads])]
      simp [SourceId.reads, readValue]
    unfold atBitPoint
    simp only [SourceId.nativeClaim, hColumn, BridgeView.nativeSource, oneHot_position]
    exact (eval_columns r
      (fun i cycle => Tables.column (fieldTable (view.trace data)) cycle (Layout.posColumn chunk i))
      (fun i => cubeWeight p (i.val + 1) + cubeWeight p 0) (cubeWeight p 0)).symm
  all_goals rfl

/-- The field comparison used by the computable sum-check polynomials. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The comparison is the decidable equality test. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- With no fixed coordinates the restricted polynomial evaluates the whole table. -/
private theorem initial_table {n : ℕ} (t : Fin (2 ^ n) → F128) (x : Fin n → F128) :
    (Spartan.restrictTable t [] n (Nat.zero_add n)).eval x = multilinearAt x t := by
  simp only [Spartan.restrictTable_eq_MLE, Spartan.columnPoint_nil,
    CompPoly.CMlPolynomialEval.eval_ofFn_boolean]
  rw [eval_equiv, CMvPolynomial.fromCMvPolynomial_MLE, ← eval_tableExtension,
    tableExtension_eq_MLE]
  rfl

/-- Evaluation commutes with the cycle member's recursive sum of products. -/
private theorem product_sum {n : ℕ} (x : Fin n → F128) (terms : ℕ)
    (tables : Fin (terms + 1) → Fin 3 → (Fin n → Fin 2) → F128) :
    (Memory.Read.productSumPolynomial (count := n) (remaining := n) ⟨[], Nat.zero_add n⟩
      terms tables).eval x = ∑ i, (Memory.Read.productPolynomial (count := n) (remaining := n)
        ⟨[], Nat.zero_add n⟩ (tables i)).eval x := by
  induction terms with
  | zero => rw [Memory.Read.productSumPolynomial, Fin.sum_univ_one]
  | succ n ih =>
    rw [Memory.Read.productSumPolynomial, CMvPolynomial.eval_add, Fin.sum_univ_succ, ih]

/-- Multilinear extension preserves a constant factor. -/
private theorem multilinear_const {n : ℕ} (x : Fin n → F128) (a : F128) :
    multilinearAt x (fun _ => a) = a := by
  rw [multilinearAt, ← Finset.sum_mul, sum_cubeWeight, one_mul]

/-- The cycle member evaluates the same polynomial as the pending claim. -/
private theorem gather_eval (host : CycleHost O) (s : host.Statement) (data : O.Data)
    (x : Fin host.view.logT → F128) :
    ((host.cycleMember s).poly (FixedCycleCoordinates.initial host.view.admitted) data).eval x =
      MvPolynomial.eval x (cycleGatherSummand host.view host.weights (host.pending s) data) := by
  dsimp only [CycleHost.cycleMember, CycleHost.summand, Memory.Read.productSumSummand,
    FixedCycleCoordinates.initial]
  rw [product_sum, Fin.sum_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ, Memory.Read.productPolynomial,
    Memory.Read.restrictedTable, CMvPolynomial.eval_mul, initial_table, multilinear_const,
    Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons, Equiv.apply_symm_apply,
    zero_mul, zero_add, cycleGatherSummand, map_sum, _root_.map_mul, MvPolynomial.eval_C,
    eval_tableExtension]

/-- The straddle openings and the bridge use the same Boolean coordinates. -/
private theorem table_value {n : ℕ} (t : Fin (2 ^ n) → F128) (x : Fin n → F128) :
    Straddle.tableValue t x = multilinearAt x t := by
  rw [Straddle.tableValue, CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE',
    ← eval_tableExtension, tableExtension_eq_MLE]
  rfl

/-- The link value is linear in its four source columns. -/
private theorem link_at {n : ℕ} (x : Fin n → F128) (f : Straddle.Family)
    (a : Straddle.LinkCoefficients) (t : Straddle.LinkColumn → Fin (2 ^ n) → F128) :
    multilinearAt x (Straddle.linkTermTable f a t) =
      Straddle.linkValue f a (multilinearAt x (t .code)) (multilinearAt x (t .address))
        (multilinearAt x (t .rdPre)) (multilinearAt x (t .inc)) := by
  cases f <;> simp only [multilinearAt, Straddle.linkTermTable, Straddle.linkValue,
    Straddle.loadIncrement, add_zero, Finset.mul_sum, ← Finset.sum_add_distrib] <;>
      exact Finset.sum_congr rfl fun _ _ => by ring

/-- A straddle terminal uses the common cells and only a load uses the increment. -/
private theorem link_terminal {n : Admitted} {S : Type} {load store : Bool}
    (links : StraddleLinks n O S load store) (s : S) (x : Fin n.logT → F128)
    (values : CycleValues true load store) (data : O.Data)
    (words : links.NativeWordsAgree s x values data)
    (i : Fin (straddleFamilies load store).length) :
    links.terminal s values (links.openingAt s x data) i =
      ((links.member s i).poly (FixedCycleCoordinates.initial n) data).eval x := by
  have hmem := List.get_mem (straddleFamilies load store) i
  have present : (load || store) = true := by
    cases load <;> cases store <;> simp [straddleFamilies] at hmem ⊢
  have inc (h : (straddleFamilies load store).get i = .load) :
      values.incrementValue = Straddle.tableValue (links.shared s data .inc) x := by
    apply words.2
    rw [h] at hmem
    cases load <;> cases store <;> simp [straddleFamilies] at hmem ⊢
  dsimp only [StraddleLinks.member, Straddle.linkSummand, Straddle.linkResidual,
    Straddle.restricted, FixedCycleCoordinates.initial]
  rw [CMvPolynomial.eval_mul, initial_table, initial_table, link_at]
  dsimp only [StraddleLinks.terminal, StraddleOpening.linkValues, StraddleOpening.shared,
    StraddleLinks.openingAt, Straddle.LinkWire.memberOpenings]
  rw [dite_eq_left present, words.1 present]
  cases hf : (straddleFamilies load store).get i with
  | load =>
    rw [inc hf]
    simp [Straddle.evaluateLink, Straddle.linkTerms, Straddle.LinkOpenings.source,
      Straddle.loadIncrement, Straddle.linkValue, StraddleLinks.tables, table_value,
      mul_add, add_assoc]
  | store =>
    simp [Straddle.evaluateLink, Straddle.linkTerms, Straddle.LinkOpenings.source,
      Straddle.loadIncrement, Straddle.linkValue, StraddleLinks.tables, table_value,
      add_assoc]

/-- Two appended vectors satisfy a pointwise predicate exactly on their two parts. -/
private theorem forall_append {α β : Type} {m n : ℕ} (P : α → β → Prop)
    (a : Fin m → α) (b : Fin n → α) (c : Fin m → β) (d : Fin n → β) :
    (∀ i, P (Fin.append a b i) (Fin.append c d i)) ↔
      (∀ i, P (a i) (c i)) ∧ (∀ i, P (b i) (d i)) := by
  constructor
  · intro h
    exact ⟨fun i => by simpa using h (Fin.castAdd n i),
      fun i => by simpa using h (Fin.natAdd m i)⟩
  rintro ⟨h₁, h₂⟩ i
  refine Fin.addCases ?_ ?_ i
  · intro j
    simpa using h₁ j
  · intro j
    simpa using h₂ j

/-- The gather terminal reads each source at the offset fixed by the read plan. -/
private theorem gather_terminal (host : CycleHost O) (s : host.Statement) (data : O.Data)
    (x : Fin host.view.logT → F128) (values : host.Values) (expanded : List F128)
    (plan : ReadPlanMatches host.view host.reads)
    (native : NativeValuesAgree host.view data (host.pending s).bitPoint x expanded)
    (pushed : ∀ i, values (Fin.castAdd host.readCount i) = multilinearAt x
      (atBitPoint (host.pending s).bitPoint (pushedWeightTable host.view (host.weights i) data)))
    (reads : ∀ i, values (Fin.natAdd host.view.sourceCount i) =
      readValue host.view data (host.pending s).bitPoint x (host.reads i)) :
    (host.gather s).expectedFinalClaim ⟨x, values, List.ofFn x, expanded, []⟩ =
      ((host.cycleMember s).poly (FixedCycleCoordinates.initial host.view.admitted) data).eval x := by
  rw [gather_eval]
  simp only [CycleHost.gather, cycleGatherMember, pushed, reads, cycleGatherSummand,
    map_sum, _root_.map_mul, MvPolynomial.eval_C, eval_tableExtension]
  refine Finset.sum_congr rfl fun source _ => ?_
  exact congrArg (_ * ·) (eval_source host.view data _ _ _ native _ _
    (read_at_offset host.view host.reads plan source
      (readValue host.view data (host.pending s).bitPoint x)))

/-- The gather and the two router batches report the same word-bit and cycle points. -/
private theorem common_points (host : CycleHost O) (contract : host.native.OutputContract)
    (s : LinkedStatement host.Statement host.phase) (x : Fin host.view.logT → F128)
    (opening : host.gatherBatch.Opening) :
    let out := host.gatherBatch.output s x opening
    host.bitPoint out = (host.pending s.statement).bitPoint ∧ host.cyclePoint out = x := by
  have h := contract s x opening.1
  refine ⟨?_, h.2.1⟩
  dsimp only [CycleHost.bitPoint, CycleHost.gatherBatch]
  rw [h.1, host.sharedInput]
  rfl

/-- The three old groups of terminals stay unchanged when the gather is inserted. -/
private theorem batch_terminal (host : CycleHost O) (agree : host.OpeningsAgree)
    (contract : host.native.OutputContract) (native : host.native.batch.TerminalAgrees)
    (ports : host.ports.TerminalAgrees) : host.batch.TerminalAgrees := by
  intro s x op data h
  obtain ⟨⟨hn, hp, hw, hr⟩, hs⟩ := h
  obtain ⟨hv, hwords⟩ := agree.2.1 s x op.1.1 data hn
  obtain ⟨hbit, hcycle⟩ := common_points host contract s x op.1
  erw [hbit, hcycle] at hw hr
  let P (a : F128) (m : CycleMember host.view.admitted O) :=
    a = (m.poly (FixedCycleCoordinates.initial host.view.admitted) data).eval x
  dsimp only [CycleHost.batch, attachStraddles, CycleHost.gatherBatch]
  apply (forall_append P _ _ _ _).mpr
  constructor
  · apply (forall_append P _ _ _ _).mpr
    refine ⟨native s x op.1.1 data hn, (forall_append P _ _ _ _).mpr
      ⟨ports s x op.1.2.1 data hp, ?_⟩⟩
    intro i
    rw [Fin.eq_zero i]
    exact gather_terminal host s.statement data x op.1.2.2 _ agree.1 hv hw hr
  · change op.2 = host.straddles.openingAt s x data at hs
    rw [hs]
    exact link_terminal host.straddles s x _ data hwords

/-- Honest gather values split into the pushed weights and reads in source order. -/
private theorem batch_honest (host : CycleHost O) (contract : host.native.OutputContract)
    (native : host.native.batch.HonestOpenings) (ports : host.ports.HonestOpenings) :
    host.batch.HonestOpenings := by
  intro s x data
  obtain ⟨hbit, hcycle⟩ := common_points host contract s x (host.gatherBatch.openingAt s x data)
  refine ⟨⟨native s x data, ports s x data, ?_, ?_⟩, rfl⟩
  · intro i
    erw [hbit, hcycle]
    simp only [CycleHost.projectInput, CycleHost.batch, attachStraddles, CycleHost.gatherBatch,
      CycleHost.gather, cycleGatherMember, Fin.append_left]
    rfl
  · intro i
    erw [hbit, hcycle]
    simp only [CycleHost.projectInput, CycleHost.batch, attachStraddles, CycleHost.gatherBatch,
      CycleHost.gather, cycleGatherMember, Fin.append_right]

/-- The new member's input claim is the pending sum over the Boolean cycle cube. -/
private theorem pending_iff (host : CycleHost O) (s : host.Statement) (data : O.Data) :
    (((host.pending s).residual, FixedCycleCoordinates.initial host.view.admitted), data) ∈
      (host.cycleMember s).toSummand.language ![0, 1] host.view.logT ↔
      (host.pending s, data) ∈ pendingLanguage host.view host.weights := by
  erw [Sumcheck.Summand.mem_language]
  simp only [CycleMember.toSummand, gather_eval, pendingLanguage, Set.mem_ofPred_eq, cubeSum]
  exact eq_comm

/-- Inserting the singleton gather leaves the native, port and straddle obligations intact. -/
private theorem core_iff (host : CycleHost O)
    (s : LinkedStatement host.Statement host.phase) (data : O.Data) :
    (s, data) ∈ configuredCoreInputLanguage host.configured none ↔
      (s, data) ∈ configuredCoreInputLanguage host.withoutGather none ∧
      (host.pending s.statement, data) ∈ pendingLanguage host.view host.weights := by
  let P (a : F128) (m : CycleMember host.view.admitted O) :=
    ((a, FixedCycleCoordinates.initial host.view.admitted), data) ∈
      m.toSummand.language ![0, 1] host.view.admitted.logT
  change ((∀ i, P (host.batch.claim s i) (host.batch.member s i)) ∧
    host.native.pendingLinks (host.native.view s.statement).slotPoint s.links data) ↔
    ((∀ i, P (host.withoutGather.batch.claim s i) (host.withoutGather.batch.member s i)) ∧
      host.native.pendingLinks (host.native.view s.statement).slotPoint s.links data) ∧ _
  simp only [CycleHost.withoutGather, CycleHost.batch, attachStraddles, CycleHost.gatherBatch,
    CycleHost.portBatch, MemberBatch.append]
  erw [forall_append P, forall_append P, forall_append P, forall_append P, forall_append P]
  have hs : (∀ i : Fin 1, P (![(host.pending s.statement).residual] i)
      (![host.cycleMember s.statement] i)) ↔
      (host.pending s.statement, data) ∈ pendingLanguage host.view host.weights := by
    rw [Fin.forall_fin_one]
    exact pending_iff host s.statement data
  erw [hs]
  tauto

/-- An extra obligation independent of link draws passes through either link phase. -/
private theorem pass_phase {adm : Admitted} {oracles : ConfiguredOracles adm}
    {S : Type} {phase : Option LinkPhase} (full base : NativeConfiguration adm oracles S phase)
    (family : full.familyHolds = base.familyHolds)
    (claims : full.linkClaimsAt = base.linkClaimsAt) (extra : S → Prop) (data : oracles.bundle.Data)
    (h : ∀ s, (s, data) ∈ configuredCoreInputLanguage full none ↔
      (s, data) ∈ configuredCoreInputLanguage base none ∧ extra s.statement) (s : S) :
    (s, data) ∈ configuredInputLanguage phase full none ↔
      (s, data) ∈ configuredInputLanguage phase base none ∧ extra s := by
  cases phase with
  | none => exact h s
  | some phase =>
    simp only [configuredInputLanguage, Set.mem_ofPred_eq, family, claims, and_assoc]
    apply and_congr_right
    intro _
    let linked (d : Fin phase.draws → F128) : LinkedStatement S (some phase) :=
      LinkedInput.mk s d (base.linkClaimsAt s d data)
    exact ⟨fun all => ⟨fun d => ((h (linked d)).mp (all d)).1,
      ((h (linked 0)).mp (all 0)).2⟩,
      fun pair d => (h (linked d)).mpr ⟨pair.1 d, pair.2⟩⟩

/-- The cycle adapter adds precisely the pending gather at the two shared points. -/
theorem configured_cycle_adapter : ConfiguredCycleAdapter := by
  intro O host agree contract native nativeHonest ports portsHonest
  refine ⟨fun s x op => contract s x op.1.1, batch_terminal host agree contract native ports,
    batch_honest host contract nativeHonest portsHonest, ?_⟩
  intro s data
  exact pass_phase host.configured host.withoutGather rfl rfl
    (fun t => (host.pending t, data) ∈ pendingLanguage host.view host.weights)
    data (fun linked => core_iff host linked data) s

end BinaryJoltQed.Piop.Integer.Bridge.AdapterProofs
