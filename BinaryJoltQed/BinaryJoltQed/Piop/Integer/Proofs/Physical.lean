import BinaryJoltQed.Piop.Integer.PhysicalStatements
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Ranks

/-!
# Proofs for the M claims on the original sheets

## Main definitions

The propositions are in `Piop/Integer/PhysicalStatements.lean`.

## Main results

* `integer_claims_exact` identifies the record and advice claims in the joint member.
* `bridge_column_claim_exact` identifies the bridge claim in the bits member.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript
open Reduce.Cycles (TableView)
open MPlacement (ranks)

variable {admitted : Verifier.Admitted} {bundle : OracleBundle} {view : BridgeView bundle}
  {layout : ConfiguredLayout}

variable (table : TableView admitted bundle) (data : bundle.Data)

/-- Pair a weight function with all the committed cells. -/
private noncomputable def pairCells
    (weight : Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ table.logCommittedSheets) → F128) :
    F128 :=
  ∑ t, ∑ c, weight t c * table.cells data t c

/-- A sum of weights can be evaluated one summand at a time. -/
private theorem pairSum {ι : Type} (s : Finset ι)
    (w : ι → Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ table.logCommittedSheets) → F128) :
    pairCells table data (fun t c => ∑ i ∈ s, w i t c) =
      ∑ i ∈ s, pairCells table data (w i) := by
  unfold pairCells
  simp only [Finset.sum_mul]
  conv_rhs => rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

/-- Two addresses in a single weight contribute independently. -/
private theorem pairAdd
    (w v : Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ table.logCommittedSheets) → F128) :
    pairCells table data (fun t c => w t c + v t c) =
      pairCells table data w + pairCells table data v := by
  simp only [pairCells, add_mul, Finset.sum_add_distrib]

/-- Scaling every cell weight scales the pairing. -/
private theorem pairScale (a : F128)
    (w : Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ table.logCommittedSheets) → F128) :
    pairCells table data (fun t c => a * w t c) = a * pairCells table data w := by
  simp only [pairCells, Finset.mul_sum, mul_assoc]

/-- A single address contributes zero when absent and its weighted cell otherwise. -/
private theorem pairCell (cell : Option (ℕ × ℕ)) (a : F128) :
    pairCells table data (fun t c => if cell = some (t.val, c.val) then a else 0) =
      a * cellAt table data cell := by
  simp only [pairCells, cellAt, Finset.mul_sum, mul_ite, ite_mul, zero_mul, mul_zero]

/-- The equality weights preserve a constant, including on the zero-dimensional cube. -/
private theorem cubeMass {R : Type} [CommRing R] {n : ℕ} (point : Fin n → R) :
    (∑ i : Fin (2 ^ n), cubeWeight point i) = 1 := by
  let f (j : Fin n) (b : Fin 2) := if b.val = 1 then point j else 1 - point j
  calc
    _ = ∑ i : Fin (2 ^ n), ∏ j, f j (finFunctionFinEquiv.symm i j) := by
      simp [cubeWeight, f, Nat.testBit_eq_decide_div_mod_eq, finFunctionFinEquiv_symm_apply_val]
    _ = ∏ j, ∑ b, f j b := by
      rw [Fintype.prod_sum]
      exact finFunctionFinEquiv.symm.sum_comp (fun b => ∏ j, f j (b j))
    _ = 1 := by simp [Fin.sum_univ_two, f]

variable {table : TableView admitted bundle} {data : bundle.Data}
  {placement : MPlacement layout} {columns : PointerColumns view}
  {certificate : PointerCertificateView view} {cyclePoint : Fin view.logT → F128}

/-- Preparation uses the certificate's affine reads at the sampled coefficients. -/
private theorem preparedRead (reads : placement.ReadsPointers table columns certificate cyclePoint data)
    (coefficients : Fin certificate.mirrorCount → F128) (read : Fin certificate.readCount)
    (rank : Fin (2 ^ view.logRecords)) :
    let kind := columns.readOrder.getD read.val .padding
    certificate.readTable data cyclePoint coefficients read rank =
      columns.readConstant cyclePoint kind + ∑ chunk, ∑ index,
        columns.readWeight cyclePoint (List.ofFn coefficients) kind chunk index *
          boolField (columns.stored data rank chunk index) := by
  exact reads.2.2.2.2 coefficients read rank

/-- The pointer pairing interpolates all allocated ranks after removing the affine constant. -/
private theorem pointerEvaluation
    (reads : placement.ReadsPointers table columns certificate cyclePoint data)
    (draws : Fin (pointerDrawCount view certificate) → F128)
    (point : Fin view.logRecords → F128) (values : Fin certificate.readCount → F128)
    (read : Fin certificate.readCount) :
    tensorAt table data (placement.pointerClaim table columns certificate cyclePoint draws point
      values read) =
    multilinearAt point (certificate.readTable data cyclePoint (mirrorCoefficients draws) read) +
      columns.readConstant cyclePoint (columns.readOrder.getD read.val .padding) := by
  change pairCells table data _ = _
  have stored := fun rank chunk index => (reads.2.2.2.1 rank chunk index).2
  simp only [MPlacement.pointerClaim, pairSum, pairScale, pairCell, stored, multilinearAt,
    preparedRead reads, mul_add, Finset.sum_add_distrib]
  rw [← Finset.sum_mul, cubeMass, one_mul, add_comm, ← add_assoc, CharTwo.add_self_eq_zero, zero_add]

/-- The front cannot assign weight to a bit beyond the opcode's word. -/
private theorem frontWeightBound (plan : ConfiguredLayout)
    (weight : Fin (2 ^ plan.system.logBits) → F128) (entry : MOpcode × RecordSource)
    (index : ℕ) (bit : Fin (2 ^ wordBits)) (outside : ¬bit.val < entry.1.width) :
    sourceSum plan weight entry (fun _ i b => if i = index ∧ b = bit.val then 1 else 0) = 0 := by
  have bound (column : List (RecordSource × ℕ)) (mem : column ∈ columnReads entry.1)
      (term : RecordSource × ℕ) (read : term ∈ column) : term.2 < entry.1.width := by
    have pos : 0 < entry.1.width := by cases entry.1 <;> simp [MOpcode.width]
    obtain ⟨view, _, mapped⟩ := List.mem_flatMap.mp mem
    obtain ⟨b, hb, rfl⟩ := List.mem_map.mp mapped
    rw [List.mem_range] at hb
    cases view <;> simp [ViewKind.bitWidth] at hb <;>
      simp [RecordSource.viewReads] at read <;> grind
  refine Finset.sum_eq_zero fun slot _ => ?_
  cases plan.layout.slotRecord slot with
  | none => rfl
  | some pair =>
    obtain ⟨op, i⟩ := pair
    dsimp only
    split
    · rename_i active
      obtain ⟨rfl, _⟩ := active
      apply List.sum_eq_zero
      rw [List.forall_mem_map]
      intro col present
      apply mul_eq_zero_of_right
      apply List.sum_eq_zero
      rw [List.forall_mem_map]
      intro term read
      have mem : col.1 ∈ columnReads entry.1 := by
        rw [(List.mem_zipIdx present).2.2]
        exact List.getElem_mem _
      have different : term.2 ≠ bit.val := (lt_of_lt_of_le (bound _ mem term read)
        (Nat.le_of_not_lt outside)).ne
      simp [different]
    · rfl

/-- Support needed to replace a physical advice cell by its logical bit. -/
private def LowWeights (claim : MEndpoint) : Prop :=
  ∀ index bit, claim.weight index bit ≠ 0 → bit.val < claim.opcode.width

/-- Both ordinary and complemented comparison keys use only the low word. -/
private theorem keyLow (block : Block) (record : Fin block.logCapacity → F128)
    (point : Fin wordBits → F128) (key : ComparisonKey) (value : F128) :
    LowWeights (keyEndpoint block record point key value) := by
  have pos : 0 < block.opcode.width := by cases block.opcode <;> simp [MOpcode.width]
  cases key <;> intro index bit nonzero <;> by_contra outside
  all_goals
    change ¬bit.val < block.opcode.width at outside
    have ne : bit.val ≠ block.opcode.width - 1 := by omega
    simp [keyEndpoint, liveEndpoint, outside, ne] at nonzero

/-- Sparse member outputs, including the position digits, are supported on low bits. -/
private theorem memberLow {rounds : ℕ} (point : Fin rounds → F128) (block : Block)
    (values : List F128) :
    let pair := memberEndpoints point block values
    ∀ claim ∈ pair.1 ++ pair.2, LowWeights claim := by
  have width : 8 ≤ block.opcode.width := by cases block.opcode <;> simp [MOpcode.width]
  unfold memberEndpoints
  dsimp only
  split <;>
    simp only [List.forall_mem_append, List.forall_mem_cons, List.not_mem_nil,
      false_implies, implies_true, and_true, List.ofFn_succ, List.ofFn_zero, keyLow, true_and]
  case' isFalse =>
    by_cases signed : (comparisonOf block.opcode).target = .signedDivisor <;>
      simp only [signed, ↓reduceIte, List.forall_mem_cons, List.not_mem_nil, false_implies,
        implies_true, and_true]
  all_goals
    repeat' apply And.intro
    all_goals
      intro index bit nonzero
      by_contra outside
      change ¬bit.val < block.opcode.width at outside
      have noDigit : ¬bit.val < 8 := by omega
      have noSign : bit.val ≠ block.opcode.width - 1 := by omega
      have noFlag : bit ≠ 0 := by rintro rfl; exact noDigit (by decide)
      simp [liveEndpoint, outside, noDigit, noSign, noFlag] at nonzero

/-- Filtering the two endpoint lists leaves only low advice-word reads. -/
private theorem adviceSupport (stage : IntegerStage) (split : stage.Split)
    (shape : SparseShape) (prologue : Fin shape.drawCount → F128)
    (batch : SparseBatch stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes)
    (claim : MEndpoint)
    (mem : claim ∈ (stage.endpoints (nativeShape := nativeShape) split shape prologue batch
      output).advice) :
    claim.source = .word .advice ∧ LowWeights claim := by
  have source (h : claim.source.router.isNone = true) : claim.source = .word .advice := by
    revert h
    cases claim.source with
    | digit => simp [MSource.router]
    | word field => cases field <;> simp [MSource.router, RecordSource.router]
    | flag field => cases field <;> simp [MSource.router, RecordSource.router]
  simp only [IntegerStage.endpoints, MEndpoints.append, frontEndpoints, sparseEndpoints,
    MEndpoints.ofList, List.mem_append, List.mem_filter] at mem
  rcases mem with ⟨front, h⟩ | ⟨sparse, h⟩
  · refine ⟨source h, ?_⟩
    obtain ⟨piece, _, found⟩ := List.mem_filterMap.mp front
    generalize stage.catalogue.entry piece = entry at found
    obtain ⟨op, src⟩ := entry
    cases src <;> simp only [Option.some.injEq, reduceCtorEq] at found
    all_goals
      subst claim
      intro index bit nonzero
      exact of_not_not fun outside => nonzero (frontWeightBound _ _ _ index bit outside)
  · refine ⟨source h, ?_⟩
    rcases sparse with (sign | words) | digits
    · obtain ⟨⟨block, i⟩, _, found⟩ := List.mem_filterMap.mp sign
      cases hs : block.opcode.integerClass.signExtension <;> simp [hs] at found
      subst claim
      contradiction
    · obtain ⟨pair, present, used⟩ := List.mem_flatMap.mp words
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp present
      rw [List.getElem_zipWith] at used
      exact memberLow _ _ _ _ (List.mem_append_left _ used)
    · obtain ⟨pair, present, used⟩ := List.mem_flatMap.mp digits
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp present
      rw [List.getElem_zipWith] at used
      exact memberLow _ _ _ _ (List.mem_append_right _ used)

/-- Extend just the active advice cells by zero to use the tile reindexing identity. -/
private theorem liveAdvice {records : MOpcode → ℕ → MRecord}
    (reads : placement.ReadsAdvice table data records) (claim : MEndpoint)
    (source : claim.source = .word .advice) (low : LowWeights claim) :
    (∑ rank ∈ Finset.range (ranks layout), ∑ bit : Fin (2 ^ wordBits),
      if bit.val < claim.opcode.width then
        claim.onTiles layout rank bit * cellAt table data (placement.adviceCell rank bit)
      else 0) = claim.evaluate layout records := by
  let logRecords := Nat.clog 2 (ranks layout)
  have capacity : ranks layout ≤ 2 ^ logRecords := Nat.le_pow_clog (by decide : 1 < 2) _
  let cells (rank : ℕ) (bit : Fin (2 ^ wordBits)) :=
    if rank < ranks layout ∧ bit.val < claim.opcode.width then
      cellAt table data (placement.adviceCell rank bit)
    else 0
  have agree (rank : Fin (2 ^ logRecords)) (live : rank.val < ranks layout)
      (index : ℕ) (found : layout.rankRecord rank.val = some (claim.opcode, index))
      (bit : Fin (2 ^ wordBits)) (used : claim.weight index bit ≠ 0) :
      cells rank bit = claim.source.read (records claim.opcode index) bit := by
    have bound := low index bit used
    rw [source, show cells rank bit = _ from ite_eq_left (And.intro live bound)]
    exact (reads _ live _ _ found _ bound).2
  rw [← Endpoints.virtualEvaluationOfSize logRecords (ranks layout) capacity layout claim records
    (fun rank => cells rank) rfl agree]
  unfold virtualClaim
  rw [Fin.sum_univ_eq_sum_range (fun rank => ∑ bit,
    claim.onTiles layout rank bit * cells rank bit)]
  rw [← Finset.sum_subset (Finset.range_mono capacity)]
  · refine Finset.sum_congr rfl fun rank hr => ?_
    have live : rank < ranks layout := Finset.mem_range.mp hr
    simp [cells, live, mul_ite]
  · intro rank _ outside
    have dead : ¬rank < ranks layout := fun h => outside (Finset.mem_range.mpr h)
    simp [cells, dead]

/-- Each advice claim pairs the committed cells exactly with the logical endpoint. -/
private theorem adviceEvaluation {records : MOpcode → ℕ → MRecord}
    (reads : placement.ReadsAdvice table data records) (claim : MEndpoint)
    (support : claim.source = .word .advice ∧ LowWeights claim) :
    tensorAt table data (placement.adviceClaim table claim) =
      claim.evaluate layout records := by
  change pairCells table data _ = _
  rw [← liveAdvice reads claim support.1 support.2]
  simp only [MPlacement.adviceClaim, pairSum]
  refine Finset.sum_congr rfl fun rank _ => Finset.sum_congr rfl fun bit _ => ?_
  by_cases bound : bit.val < claim.opcode.width
  · simp only [bound, ↓reduceIte, pairScale, pairCell, one_mul]
  · simp [bound, pairCells]

/-- The certificate and advice claims read the original commitment. -/
theorem integer_claims_exact : IntegerClaimsExact := by
  intro admitted stage bundle placement table original data view columns certificate weights
    bitPoint cyclePoint draws point values split shape prologue batch nativeShape output
    records endpoints claims member advice pointers
  have pointer (read : Fin certificate.readCount) :
      tensorAt table data (placement.pointerClaim table columns certificate cyclePoint draws
        point values read) = member.outputs data point read +
          columns.readConstant cyclePoint (columns.readOrder.getD read.val .padding) :=
    pointerEvaluation pointers draws point values read
  have physical (claim : MEndpoint) (mem : claim ∈ endpoints.advice) :
      tensorAt table data (placement.adviceClaim table claim) =
        claim.evaluate stage.plan records :=
    adviceEvaluation advice claim
      (adviceSupport stage split shape prologue batch (nativeShape := nativeShape) output claim mem)
  refine ⟨by simp only [claims, MPlacement.integerClaims, List.length_append,
    List.length_map, List.length_ofFn], pointer, physical, ?_⟩
  simp only [claims, MPlacement.integerClaims, List.forall_mem_append, List.forall_mem_map]
  apply and_congr
  · simp only [List.mem_ofFn, forall_exists_index]
    constructor
    · intro holds
      funext read
      have eq := holds _ read rfl
      rw [pointer] at eq
      exact add_right_cancel eq
    · rintro rfl _ read rfl
      exact (pointer read).symm
  · refine forall_congr' fun claim => forall_congr' fun mem => ?_
    rw [physical claim mem]
    rfl

/-- A single read selects its column or interpolates the low increment columns. -/
private theorem readColumns (table : TableView admitted bundle)
    (data : bundle.Data) (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (columns : Fin table.traceColumns → F128)
    (agree : ∀ c : Fin table.traceColumns, c.val < 256 →
      view.bitsColumnAt data c.val cyclePoint = columns c)
    (read : BridgeRead) :
    (∑ c, bridgeColumnWeight bitPoint c.val read * columns c) =
      readValue view data bitPoint cyclePoint read := by
  have fits : 256 ≤ table.traceColumns :=
    Nat.le_mul_of_pos_right 256 (Nat.two_pow_pos _)
  cases read with
  | column index =>
    have bound := index.isLt
    let c : Fin table.traceColumns := ⟨index, bound.trans_le fits⟩
    rw [Finset.sum_eq_single c]
    · simpa [bridgeColumnWeight, readValue, c] using (agree c bound).symm
    · intro j _ different
      have ne : j.val ≠ index := fun h => different (Fin.ext h)
      simp [bridgeColumnWeight, ne]
    · simp
  | increment =>
    have low : 2 ^ wordBits ≤ 256 := by decide
    simp only [readValue, bridgeColumnWeight, ite_mul, zero_mul, ← Finset.sum_filter]
    symm
    refine Finset.sum_bij (fun i _ => Fin.castLE (low.trans fits) i) ?_ ?_ ?_ ?_
    · intro i _
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩
    · intro i _ j _ h
      exact Fin.ext (congrArg (@Fin.val table.traceColumns) h)
    · intro c hc
      exact ⟨⟨c.val, (Finset.mem_filter.mp hc).2⟩, Finset.mem_univ _, rfl⟩
    · intro i _
      rw [← agree _ (i.isLt.trans_le low)]
      rfl

/-- The bits member checks the folded bridge read. -/
theorem bridge_column_claim_exact : BridgeColumnClaimExact := by
  intro admitted bundle view plan table data sameTrace bitPoint cyclePoint coefficients reads
    columns claim agree
  suffices folded : (∑ c, claim.columnWeight c * columns c) =
      ∑ i, coefficients i * readValue view data bitPoint cyclePoint (plan.reads.get i) by
    rw [folded]
    rfl
  simp only [claim, CyclePlan.columnClaim, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.mul_sum, readColumns table data bitPoint cyclePoint columns agree]

end BinaryJoltQed.Piop.Integer
