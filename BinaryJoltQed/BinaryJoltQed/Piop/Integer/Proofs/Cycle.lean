import BinaryJoltQed.Piop.Integer.CycleStatements

/-!
# Proofs of the cycle gather statements

The gather shares the router's cycle point and reconstructs its sources from the existing
native values and the authenticated reads.

## Main definitions

The propositions are in `Piop/Integer/CycleStatements.lean`.

## Main results

* `cycleMember_termsAgree` gives the member's terminal identity.
* `cycle_input_of_pending` and `record_input_of_cycle_output` connect the two boundaries.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Bridge Verifier.Transcript

variable {bundle : OracleBundle} {view : BridgeView bundle}

section Interpolation

variable {R : Type} [CommRing R] {n : ℕ} (point : Fin n → R)

/-- The Boolean equality weights preserve constants under interpolation. -/
private theorem interpolate_const (value : R) :
    multilinearAt point (fun _ => value) = value := by
  let factor (j : Fin n) (b : Fin 2) := if b.val = 1 then point j else 1 - point j
  have mass : (∑ i : Fin (2 ^ n), cubeWeight point i) = 1 := by
    calc
      _ = ∑ i : Fin (2 ^ n), ∏ j, factor j (finFunctionFinEquiv.symm i j) := by
        simp only [cubeWeight, Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq,
          factor, finFunctionFinEquiv_symm_apply_val]
      _ = ∏ j, ∑ b, factor j b := by
        rw [Fintype.prod_sum]
        exact finFunctionFinEquiv.symm.sum_comp (fun b => ∏ j, factor j (b j))
      _ = 1 := by simp [Fin.sum_univ_two, factor]
  rw [multilinearAt, ← Finset.sum_mul, mass, one_mul]

/-- Interpolation commutes with finite sums of tables. -/
private theorem interpolate_sum {ι : Type} [Fintype ι] (f : Fin (2 ^ n) → ι → R) :
    multilinearAt point (fun i => ∑ j, f i j) = ∑ j, multilinearAt point (fun i => f i j) := by
  simp only [multilinearAt, Finset.mul_sum]
  rw [Finset.sum_comm]

/-- Interpolation preserves addition of tables. -/
private theorem interpolate_add (f g : Fin (2 ^ n) → R) :
    multilinearAt point (fun i => f i + g i) = multilinearAt point f + multilinearAt point g := by
  simp only [multilinearAt, mul_add, Finset.sum_add_distrib]

/-- A scalar on the left factors out of interpolation. -/
private theorem interpolate_const_mul (a : R) (f : Fin (2 ^ n) → R) :
    multilinearAt point (fun i => a * f i) = a * multilinearAt point f := by
  simp only [multilinearAt, Finset.mul_sum, mul_left_comm a]

/-- A scalar on the right factors out of interpolation. -/
private theorem interpolate_mul_const (f : Fin (2 ^ n) → R) (a : R) :
    multilinearAt point (fun i => f i * a) = multilinearAt point f * a := by
  simp only [multilinearAt, Finset.sum_mul, mul_assoc]

/-- The extension of a single vertex indicator is its equality weight. -/
private theorem interpolate_indicator (k : ℕ) (hk : k < 2 ^ n) :
    multilinearAt point (fun i => if k = i.val then 1 else 0) = cubeWeight point k := by
  rw [multilinearAt, Finset.sum_eq_single_of_mem (⟨k, hk⟩ : Fin (2 ^ n)) (Finset.mem_univ _)]
  · simp
  · intro i _ hne
    have h : k ≠ i.val := fun he => hne (Fin.ext he.symm)
    simp [h]

/-- The two blocks of a multilinear table can be interpolated in either order. -/
private theorem interpolate_swap {m : ℕ} (other : Fin m → R)
    (f : Fin (2 ^ n) → Fin (2 ^ m) → R) :
    multilinearAt point (fun i => multilinearAt other (f i)) =
      multilinearAt other (fun j => multilinearAt point (fun i => f i j)) := by
  simp only [multilinearAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- A mask independent of the interpolation variable can be applied after evaluation. -/
private theorem interpolate_mask (p : Prop) [Decidable p] (f : Fin (2 ^ n) → R) :
    multilinearAt point (fun i => if p then f i else 0) =
      if p then multilinearAt point f else 0 := by
  by_cases hp : p <;> simp [hp, interpolate_const]

end Interpolation

/-- Restriction at the word-bit point is interpolation in the first block. -/
private theorem atBitPoint_eq {logT : ℕ} (bitPoint : Fin wordBits → F128)
    (table : Fin (2 ^ wordBits) → Fin (2 ^ logT) → F128) :
    atBitPoint bitPoint table = fun cycle => multilinearAt bitPoint (fun bit => table bit cycle) :=
  rfl

/-- Equal window lengths select the same tail of the host challenges. -/
private theorem tailPoint_cast {m n total : ℕ} (h : m = n) (point : Fin total → F128) :
    tailPoint m point = tailPoint n point ∘ Fin.cast h := by
  subst n
  rfl

open MvPolynomial in
/-- Each basis polynomial is ArkLib's equality polynomial at a Boolean point. -/
private theorem table_degree {n : ℕ} (table : Fin (2 ^ n) → F128) (j : Fin n) :
    (tableExtension table).degreeOf j ≤ 1 := by
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun index _ => ?_)
  refine (degreeOf_C_mul_le _ _ _).trans ?_
  have basis : cubeWeightPolynomial n index =
      eqPolynomial (fun k : Fin n => bitValue index k) := by
    refine Finset.prod_congr rfl fun k _ => ?_
    unfold bitValue
    split <;> rename_i hbit <;> simp [hbit]
  rw [basis]
  exact eqPolynomial_degreeOf _ _

open MvPolynomial in
/-- Evaluating a table polynomial gives its low-bit-first interpolation. -/
private theorem eval_table {n : ℕ} (point : Fin n → F128) (table : Fin (2 ^ n) → F128) :
    eval point (tableExtension table) = multilinearAt point table := by
  simp only [tableExtension, map_sum, map_mul, eval_C, multilinearAt]
  refine Finset.sum_congr rfl fun index _ => ?_
  rw [mul_comm, cubeWeightPolynomial, map_prod]
  congr 1
  refine Finset.prod_congr rfl fun k _ => ?_
  split <;> simp

open MvPolynomial in
/-- Each gather term is a constant times two multilinear factors, so the degree cut is idle. -/
private theorem bounded_cycleGather
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (data : bundle.Data) :
    boundedPolynomial 2 (cycleGatherSummand view weights pending data) =
      cycleGatherSummand view weights pending data := by
  refine ite_eq_left fun j => ?_
  unfold cycleGatherSummand
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun index _ => ?_)
  exact (degreeOf_mul_le j _ _).trans (Nat.add_le_add
    ((degreeOf_C_mul_le _ _ _).trans (table_degree _ j)) (table_degree _ j))

/-- A read at a source-local offset occurs at the corresponding offset in the full plan. -/
private theorem plan_read (plan : CyclePlan view) (index : Fin view.sourceCount)
    {offset : ℕ} {read : BridgeRead} (h : (plan.source index).reads[offset]? = some read) :
    plan.reads[plan.start index + offset]? = some read := by
  let indices := List.finRange view.sourceCount
  have hi : index.val < indices.length := by simp [indices]
  have entry : indices[index.val] = index := by simp [indices]
  have split : indices = indices.take index.val ++ index :: indices.drop (index.val + 1) := by
    have hd := List.drop_eq_getElem_cons hi
    rw [entry] at hd
    rw [← hd, List.take_append_drop]
  obtain ⟨ho, _⟩ := List.getElem?_eq_some_iff.mp h
  unfold CyclePlan.reads
  rw [show List.finRange view.sourceCount = _ from split, List.flatMap_append,
    List.flatMap_cons, List.getElem?_append_right (Nat.le_add_right (plan.start index) offset)]
  change (_ ++ _)[plan.start index + offset - plan.start index]? = _
  rw [Nat.add_sub_cancel_left, List.getElem?_append_left ho, h]

open Protocol.Layout (posColumn)

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads`
-- uses the seven stored columns of the same trace chunk for both encodings.
/-- Each stored position digit selects the same column in either encoding. -/
private theorem position_read (chunk : Fin 2) (digit : Fin 7) :
    (List.ofFn fun d : Fin 7 =>
      BridgeRead.column ⟨posColumn chunk d, by unfold posColumn; omega⟩)[digit.val]? =
      some (.column ⟨posColumn chunk digit, by unfold posColumn; omega⟩) := by
  rw [List.getElem?_eq_getElem (by simp), List.getElem_ofFn]

/-- Interpolating the Boolean source formula recovers its value from native words and reads.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_claim` -/
private theorem reconstruct_source (source : CycleSource) (extraCells : ℕ)
    (data : bundle.Data) (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (words : ℕ → Fin (2 ^ wordBits) → Fin (2 ^ view.logT) → F128)
    (columns : ℕ → Fin (2 ^ view.logT) → F128)
    (table : Fin (2 ^ wordBits) → Fin (2 ^ view.logT) → F128) (native read : ℕ → F128)
    (hTable : ∀ bit cycle, table bit cycle =
      source.value extraCells (fun position => if position = bit.val then 1 else 0)
        (fun cell => words cell bit cycle) (fun offset =>
          match source.reads[offset]? with
          | some .increment => columns bit.val cycle
          | some (.column column) => columns column cycle
          | none => 0))
    (hColumns : ∀ column, view.bitsColumnAt data column cyclePoint =
      multilinearAt cyclePoint (columns column))
    (hNative : ∀ cell ∈ [0, 1, 2, 3, 10, 17 + extraCells, 18 + extraCells],
      native cell = multilinearAt cyclePoint (atBitPoint bitPoint (words cell)))
    (hRead : ∀ offset r, source.reads[offset]? = some r →
      read offset = readValue view data bitPoint cyclePoint r) :
    source.value extraCells (cubeWeight bitPoint) native read =
      multilinearAt cyclePoint (atBitPoint bitPoint table) := by
  cases source with
  | rs1 | rs2 | rdPre | immediate | advice | branch | shouldBranch =>
    simp only [atBitPoint_eq, hTable, CycleSource.value]
    exact hNative _ (by simp)
  | rdOut =>
    have increment : read 0 =
        multilinearAt bitPoint (fun bit => multilinearAt cyclePoint (columns bit.val)) := by
      rw [hRead 0 .increment rfl]
      simp only [readValue, hColumns, multilinearAt]
    rw [CycleSource.value, increment, interpolate_swap]
    simp only [atBitPoint_eq, hTable, CycleSource.value, CycleSource.reads, List.getElem?_cons_zero,
      interpolate_add, hNative 2 (by simp)]
  | jalrLowBit | keysDiffer =>
    simp only [atBitPoint_eq, hTable, CycleSource.value, CycleSource.reads, List.getElem?_cons_zero,
      interpolate_const]
    rw [hRead 0 _ rfl, readValue, hColumns]
  | position chunk | positionOneHot chunk =>
    have digits (d : Fin 7) : read d = multilinearAt cyclePoint (columns (posColumn chunk d)) := by
      rw [hRead _ _ (position_read chunk d), readValue, hColumns]
    have bitBound (b : Fin 3) : b.val < 2 ^ wordBits := by unfold wordBits; omega
    have digitBound (d : Fin 7) : d.val + 1 < 2 ^ wordBits := by unfold wordBits; omega
    simp only [atBitPoint_eq, hTable, CycleSource.value, CycleSource.reads, position_read, digits,
      interpolate_add, interpolate_sum, interpolate_const_mul, interpolate_mask,
      interpolate_indicator bitPoint 0 (by decide),
      fun b : Fin 3 => interpolate_indicator bitPoint _ (bitBound b),
      fun d : Fin 7 => interpolate_indicator bitPoint _ (digitBound d),
      interpolate_mul_const, interpolate_const]

/-- Honest native values and reads reconstruct every term in the gather.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
theorem cycleMember_termsAgree : CycleMemberTermsAgree := by
  intro bundle shape native view plan weights pending hTables member _ data point
  have hm : member = (0 : Fin 1) := Fin.eq_zero member
  subst member
  obtain ⟨hRounds, _, tables⟩ := hTables
  obtain ⟨words, columns, hTable, hColumns, _, hCells⟩ := tables data
  let cyclePoint := tailPoint view.logT point
  let outputs := (plan.member weights pending).outputs data cyclePoint
  let cells := List.ofFn (native.values data (tailPoint shape.rounds point))
  let read (index : Fin view.sourceCount) (offset : ℕ) :=
    if h : plan.start index + offset < plan.reads.length then
      outputs (Fin.natAdd view.sourceCount (⟨plan.start index + offset, h⟩ : Fin plan.reads.length))
    else 0
  have hRead (index : Fin view.sourceCount) (offset : ℕ) (r : BridgeRead)
      (h : (plan.source index).reads[offset]? = some r) :
      read index offset = readValue view data pending.bitPoint cyclePoint r := by
    obtain ⟨hlt, entry⟩ := List.getElem?_eq_some_iff.mp (plan_read plan index h)
    simp only [read, dite_eq_left hlt, outputs, CyclePlan.member, Fin.append_right,
      List.get_eq_getElem, entry]
  change (∑ index, pending.alphas index * outputs (Fin.castAdd plan.reads.length index) *
      (plan.source index).value plan.extraCells (cubeWeight pending.bitPoint)
        (fun cell => cells.getD cell 0) (read index)) =
    MvPolynomial.eval cyclePoint
      (boundedPolynomial 2 (cycleGatherSummand view weights pending data))
  rw [bounded_cycleGather]
  simp only [cycleGatherSummand, map_sum, map_mul, MvPolynomial.eval_C, eval_table]
  refine Finset.sum_congr rfl fun index _ => ?_
  have source := reconstruct_source (view := view) (plan.source index) plan.extraCells data
    pending.bitPoint cyclePoint words columns (view.sourceTable index data)
    (fun cell => cells.getD cell 0) (read index) (hTable index) (fun c => hColumns c cyclePoint)
    (by unfold cells; rw [tailPoint_cast hRounds]; exact hCells cyclePoint) (hRead index)
  have pushed : outputs (Fin.castAdd plan.reads.length index) = multilinearAt cyclePoint
      (atBitPoint pending.bitPoint (pushedWeightTable view (weights index) data)) := by
    simp only [outputs, CyclePlan.member, Fin.append_left]
    rfl
  rw [source, pushed]

/-- The prefix residual is the cycle member's claimed sum. -/
theorem cycle_input_of_pending : CycleInputOfPending := by
  intro bundle shape native view plan weights pending data nativeClaims hPending hNative
  constructor
  · intro claim
    exact (Fin.append_left nativeClaims ![pending.residual] claim).trans (hNative claim)
  · intro member
    have hm : member = (0 : Fin 1) := Fin.eq_zero member
    subst member
    refine (Fin.append_right nativeClaims ![pending.residual] 0).trans ?_
    change pending.residual =
      cubeSum (boundedPolynomial 2 (cycleGatherSummand view weights pending data))
    rw [bounded_cycleGather]
    exact hPending

/-- Interpolating pushed weights gives a sum of live record weights times pointer products. -/
private theorem pushed_eq_records (certificate : PointerCertificateView view) (data : bundle.Data)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (weight : Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (hLive : WeightsOnLive view.live weight)
    (hDigits : DigitsMatchPointer certificate data cyclePoint) :
    multilinearAt cyclePoint (atBitPoint bitPoint (pushedWeightTable view weight data)) =
      ∑ record, weightAtBit weight bitPoint record *
        digitProduct certificate data cyclePoint record := by
  simp only [atBitPoint_eq, pushedWeightTable, interpolate_sum, interpolate_mask,
    interpolate_mul_const, interpolate_const_mul]
  refine Finset.sum_congr rfl fun record _ => ?_
  by_cases live : record.val < view.live
  · rw [ite_eq_left live, hDigits record live]
    rfl
  · have zero : weightAtBit weight bitPoint record = 0 := by
      simp [weightAtBit, fun bit => hLive record bit (Nat.le_of_not_lt live)]
    rw [ite_eq_right live, zero, zero_mul]

/-- The cycle outputs supply the record inputs when the pointers satisfy coverage. -/
theorem record_input_of_cycle_output : RecordInputOfCycleOutput := by
  intro bundle shape native view plan weights pending certificate output data hTables hOutput
    hCoverage hLive cyclePoint hDigits hCertified
  obtain ⟨hRounds, _, tables⟩ := hTables
  obtain ⟨words, _, _, _, hAdvice, hCells⟩ := tables data
  obtain ⟨hNative, hMembers, _⟩ := hOutput
  have hOutputs : output.2.2.2.1 0 = (plan.member weights pending).outputs data cyclePoint :=
    hMembers 0
  have advice : (plan.recordInput output).advice =
      multilinearAt cyclePoint (view.adviceTable data) := by
    change (List.ofFn output.2.2.1).getD 10 0 = _
    change output.2.2.1 = native.values data (tailPoint shape.rounds output.1) at hNative
    rw [hNative, tailPoint_cast hRounds, hCells cyclePoint 10 (by simp)]
    simp only [atBitPoint_eq, hAdvice, interpolate_const]
  refine ⟨?_, ?_, ?_, hCertified⟩
  · intro index
    change output.2.2.2.1 0 (Fin.castAdd plan.reads.length index) = _
    rw [hOutputs]
    simp only [CyclePlan.member, Fin.append_left]
    exact pushed_eq_records certificate data pending.bitPoint cyclePoint (weights index)
      (hLive index) hDigits
  · change (∑ record : Fin (2 ^ view.logRecords),
      if record.val < view.live then digitProduct certificate data cyclePoint record else 0) +
        0 = (plan.recordInput output).advice
    rw [add_zero, advice, ← funext hCoverage]
    unfold liveCountTable
    simp only [interpolate_sum, interpolate_mask]
    refine Finset.sum_congr rfl fun record _ => ?_
    split
    · exact hDigits record ‹_›
    · rfl
  · intro read
    change output.2.2.2.1 0 (Fin.natAdd view.sourceCount read) = _
    rw [hOutputs]
    simp only [CyclePlan.member, Fin.append_right]

end BinaryJoltQed.Piop.Integer
