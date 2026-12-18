import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Replay
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Mirror

/-!
# Native claims and terminal terms of the RV64I batch

For RV64I, the cycle reduction preserves the bit table and checks the same final claim as the
executable verifier.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce BinaryJoltQed.Verifier.Stages.Reduce.Cycles
open BinaryJoltQed.Exec hiding columnWeight mirrorInput bitsColumnWeight
open private digitPointsOf_get projection_of_row from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Mirror

variable {adm : Admitted} {n : ℕ}

/-- The executable array lists the coordinates of its point. -/
theorem point_array (v : Vector F128 n) : v.toArray = Array.ofFn (pointOf v) :=
  toArray_eq_ofFn (ofFn_getElem_eq_toList v)

/-- Reading a vector with a default at a valid index gives the corresponding coordinate. -/
theorem vector_read (v : Vector F128 n) :
    (fun i : Fin n => v.toArray.getD i.val 0) = pointOf v := by
  funext i
  simp [pointOf, Array.getD_eq_getD_getElem?, i.isLt]

/-- Mapping a range by natural indices agrees with mapping its finite indices. -/
private theorem map_range_fin {α : Type} (f : ℕ → α) (g : Fin n → α)
    (h : ∀ i, f i.val = g i) : (List.range n).map f = (List.finRange n).map g := by
  apply List.ext_getElem
  · simp
  · intro i hi _
    simp only [List.length_map, List.length_range] at hi
    simpa using h ⟨i, hi⟩

/-- Flattening a list of summands adds the sums of the individual lists. -/
theorem sum_flatMap_fin (f : Fin n → List F128) :
    ((List.finRange n).flatMap f).sum = ∑ i, (f i).sum := by
  rw [List.flatMap_def, List.sum_flatten, List.map_map, ← Fin.sum_univ_def]
  rfl

/-- The two cycle weights in a column functional enter linearly. -/
private theorem column_linear (x : Array F128) (stop : ℕ) (δ : Vector F128 5)
    (a b z : F128) (y : ℕ) :
    columnWeight x stop δ 1 0 y * (a * z) + columnWeight x stop δ 0 1 y * (b * z) =
      columnWeight x stop δ a b y * z := by
  unfold columnWeight
  simp only [mul_one, mul_zero, zero_mul, ite_self, add_zero, ite_mul, add_mul]
  simp only [mul_assoc, mul_left_comm a, mul_left_comm b, zero_add]

/-- Evaluating the two terms of each column recovers the executable column weight. -/
theorem bits_value (record : StageInput adm) (δ : Fin 5 → F128) (r : Fin adm.logT → F128)
    (C : Fin n → F128) :
    termsValueAt r C (bitsReductionTerms record δ) =
      ∑ y : Fin n, bitsColumnWeight record δ (Protocol.eq (pointOf record.r₃) r)
        (Protocol.eq (pointOf record.r₅) r) y * C y := by
  rw [termsValueAt, bitsReductionTerms, List.map_flatMap, sum_flatMap_fin]
  refine Finset.sum_congr rfl fun y _ => ?_
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
    FactorTerm.valueAt, CycleFactor.valueAt, List.prod_cons, List.prod_nil, mul_one]
  exact column_linear _ _ _ _ _ _ _

/-- The certified digit lists and the protocol targets have the same dense order. -/
private theorem mirror_input (record : StageInput adm) (μ : Array F128) :
    mirrorInput (certifiedPoints (Layout.constraintChunks adm.widths) (digitPointsOf record)) μ =
      ∑ k, μ.getD k.val 0 * mirrorTarget
        (digitPoint record (mirrorIndex (certifiedMirrorSet adm.widths) k)) := by
  unfold mirrorInput certifiedPoints
  rw [← certifiedMirrorIndex_eq, Fin.sum_univ_def]
  apply congrArg List.sum
  apply List.ext_getElem
  · simp
  · intro k hk _
    simp only [List.length_map, List.length_zipIdx, List.length_ofFn] at hk
    simp [List.getD_eq_getElem?_getD, digitPointsOf_get, List.map_ofFn, mirrorTarget,
      List.prod_ofFn, Function.comp_def, Finset.prod_mul_distrib, List.getElem_finRange]
    left
    rw [List.getElem_finRange]
    rfl

/-- The four claims batched by the host are the four claims absorbed by replay. -/
theorem native_target (record : StageInput adm) (d : Draws adm) :
    (pointOf d.β ⬝ᵥ hostClaims (baseView adm) (BatchShape.base adm)
      (ConfiguredInput.ofBase (baseView adm) record) (coefficientsOf d)) =
      batched d.β (inputClaims record d.δ d.γ d.μ) := by
  change ∑ k : Fin 4, pointOf d.β k * hostClaims (baseView adm) (BatchShape.base adm)
    (ConfiguredInput.ofBase (baseView adm) record) (coefficientsOf d) k = _
  rw [Fin.sum_univ_four]
  have hempty : ∑ i : Fin (BatchShape.base adm).addedCount,
      (coefficientsOf d).2.1 i *
        ((ConfiguredInput.ofBase (baseView adm) record).added i).value = 0 := by
    have : IsEmpty (Fin (BatchShape.base adm).addedCount) := inferInstanceAs (IsEmpty (Fin 0))
    exact Finset.sum_of_isEmpty _
  change d.β[0] * record.claims.addressClaim +
    d.β[1] * (d.γ[0] * record.claims.ramRaRead + d.γ[1] * record.claims.ramRaVal) +
    d.β[2] * (bitsReductionInput record (pointOf d.δ) + ∑ i : Fin (BatchShape.base adm).addedCount,
      (coefficientsOf d).2.1 i * ((ConfiguredInput.ofBase (baseView adm) record).added i).value) +
    d.β[3] * (∑ k, d.μ.toArray.getD k.val 0 * mirrorTarget
        (digitPoint record (mirrorIndex (certifiedMirrorSet adm.widths) k))) = _
  rw [hempty, add_zero, ← mirror_input]
  rfl

/-- The reported columns are already the first sheet. -/
theorem sheet_self (row : Fin 256 → F128) : sheetZero row = row := by
  funext y
  simp [sheetZero, y.isLt]

/-- A chunk projection of arbitrary reported columns gives its two terminal factors. -/
private theorem chunk_pair (i : StageInput adm) (m : Msg adm) (r : Vector F128 adm.logT)
    (c : Fin (Layout.constraintChunks adm.widths).length) :
    (output i m r).chunk c.val =
      (chunkValueAt adm.widths (pointOf m.columns) c (digitPoint i c),
        flippedChunkValueAt adm.widths (pointOf m.columns) c (digitPoint i c)) := by
  exact Prod.ext
    (projection_of_row i m.columns c false
      (Tables.mirrorChunk adm.widths (fun _ => pointOf m.columns) c) (fun _ _ => rfl))
    (projection_of_row i m.columns c true
      (Tables.mirrorFlip adm.widths (fun _ => pointOf m.columns) c) (fun _ _ => rfl))

/-- The executable sum reads the two factors of each certified mirror term. -/
private theorem mirror_value (i : StageInput adm) (m : Msg adm) (d : Draws adm) :
    let o := output i m d.rounds
    let e := Protocol.eq (pointOf i.r₃) (pointOf d.rounds)
    ((List.range (chunkCount adm)).map fun k =>
      e * d.μ.toArray.getD k 0 * o.openings ⟨.virtual (.mirrorChunk k), .chunkMirror⟩ *
        o.openings ⟨.virtual (.mirrorFlip k), .chunkMirror⟩).sum =
    termsValueAt (pointOf d.rounds) (pointOf m.columns)
      (chunkMirrorTerms (certifiedMirrorSet adm.widths) i (fun k => d.μ.toArray.getD k.val 0)) := by
  dsimp only [termsValueAt, chunkMirrorTerms]
  have hindices := certifiedMirrorIndex_eq adm.widths
  have hcount : chunkCount adm = (certifiedMirrorSet adm.widths).chunks.card := by
    rw [chunkCount, Batches.chunkCount, ← hindices, List.length_ofFn]
  rw [congrArg List.range hcount, List.map_map]
  apply congrArg List.sum
  apply map_range_fin
  intro k
  have hk : k.val < chunkCount adm := by rw [hcount]; exact k.isLt
  have hindex : (certifiedIndices (Layout.constraintChunks adm.widths))[k.val]'hk =
      mirrorIndex (certifiedMirrorSet adm.widths) k := by
    have hget := congrArg (fun l => l[k.val]?) hindices.symm
    unfold chunkCount Batches.chunkCount at hk
    simpa [List.getElem?_eq_getElem hk, List.getElem?_ofFn, k.isLt] using hget
  simp only [Out.openings, hk, ↓reduceDIte, hindex, chunk_pair, Function.comp_apply,
    FactorTerm.valueAt, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
    CycleFactor.valueAt, sheet_self]
  rw [mul_comm (Protocol.eq _ _) _, mul_assoc, mul_assoc]

/-- At the zero index the equality kernel is symmetric. -/
private theorem zero_weight (r : Vector F128 n) :
    eqIndex r.toArray 0 = Protocol.eq (fun _ => 0) (pointOf r) := by
  rw [point_array, eqIndex_ofFn, EvalContext.eqAt]
  simp [Protocol.eq, Protocol.bits]

/-- Expanding the four native terms gives the executable terminal, even for false columns. -/
theorem native_expected (i : StageInput adm) (m : Msg adm) (d : Draws adm) :
    let input := ConfiguredInput.ofBase (baseView adm) i
    expected i d.δ d.γ d.μ d.β (output i m d.rounds) =
      ∑ k : Fin 4, pointOf d.β k * termsValueAt (pointOf d.rounds) (pointOf m.columns)
        (nativeTerms input (coefficientsOf d) k) := by
  let o := output i m d.rounds
  let factor := CycleFactor.valueAt (admitted := adm) (pointOf d.rounds) (pointOf m.columns)
  have chunks {count : ℕ} (select : Fin count → Fin (Layout.constraintChunks adm.widths).length)
      (opening : ℕ → OpeningId) (read : ∀ index, o.openings (opening index.val) =
        (o.chunk (select index).val).1) :
      ((List.range count).map fun index => o.openings (opening index)) =
        ((List.finRange count).map fun index =>
          CycleFactor.chunk (select index) (digitPoint i (select index))).map factor := by
    rw [List.map_map]
    apply map_range_fin
    intro index
    simp only [read, factor, Function.comp_apply, CycleFactor.valueAt, sheet_self]
    exact congrArg Prod.fst (chunk_pair i m d.rounds (select index))
  have hbc : ((List.range adm.widths.bytecode.length).map fun c =>
      o.openings ⟨.virtual (.bytecodeRaChunk c), .bytecodeReadCycle⟩) =
      (bytecodeChunkFactors i).map factor := by
    exact chunks (bytecodeChunk adm.widths)
      (fun index => ⟨.virtual (.bytecodeRaChunk index), .bytecodeReadCycle⟩)
      (fun index => by simp only [Out.openings, index.isLt, ↓reduceIte]; rfl)
  have hram : ((List.range adm.widths.ram.length).map fun c =>
      o.openings ⟨.virtual (.ramRaChunk c), .ramRaProduct⟩) =
      (ramChunkFactors i).map factor := by
    exact chunks (ramChunk adm.widths)
      (fun index => ⟨.virtual (.ramRaChunk index), .ramRaProduct⟩)
      (fun index => by simp only [Out.openings, index.isLt, ↓reduceIte]; rfl)
  have hbits : ((List.range Layout.width).map fun y =>
      columnWeight i.x.toArray (variantEnd adm) d.δ
        (Protocol.eq (pointOf i.r₃) (pointOf d.rounds))
        (Protocol.eq (pointOf i.r₅) (pointOf d.rounds)) y *
      o.openings ⟨.committed (.column y), .bitsReduction⟩).sum =
      termsValueAt (pointOf d.rounds) (pointOf m.columns) (bitsReductionTerms i (pointOf d.δ)) := by
    rw [bits_value, Fin.sum_univ_def]
    apply congrArg List.sum
    apply map_range_fin
    intro y
    simp only [bitsColumnWeight, pointOf]
    exact congrArg (_ * ·) (congrFun (vector_read m.columns) y)
  have heq (v : Vector F128 adm.logT) :
      eqPts v.toArray d.rounds.toArray = Protocol.eq (pointOf v) (pointOf d.rounds) := by
    rw [point_array, point_array, eqPts_ofFn]
  have hn : nextFast i.r₃.toList d.rounds.toList =
      Protocol.next (pointOf i.r₃) (pointOf d.rounds) := by
    rw [← ofFn_getElem_eq_toList, ← ofFn_getElem_eq_toList d.rounds, nextFast_eq]
    rfl
  dsimp only
  rw [Fin.sum_univ_four]
  unfold expected
  dsimp only [output_r₆]
  rw [heq, heq, heq, zero_weight, hn, hbc, hram]
  unfold variantEnd at hbits
  rw [hbits]
  rw [mirror_value i m d]
  let term := termsValueAt (admitted := adm) (pointOf d.rounds) (pointOf m.columns)
  change _ = d.β[0] * term (bytecodeReadCycleTerms i) +
      d.β[1] * term (ramRaProductTerms i (pointOf d.γ)) +
      d.β[2] * term (bitsReductionTerms i (pointOf d.δ) ++ []) +
      d.β[3] * term (chunkMirrorTerms (certifiedMirrorSet adm.widths) i
        (fun k => d.μ.toArray.getD k.val 0))
  rw [List.append_nil]
  simp only [term, termsValueAt, bytecodeReadCycleTerms, ramRaProductTerms,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, FactorTerm.valueAt,
    List.prod_cons, CycleFactor.valueAt, factor, add_mul, mul_assoc, add_assoc]
  rfl

open Interactive Interaction Hosted

/-- A challenge selects the continuation at the head of the transcript. -/
private theorem eval_challenge {X : Type} {scope : Choreo.OracleScope} {B : OracleBundle}
    {P Q Y : Type} {p : OracleProtocolSpec}
    (k : X → Choreo .oracle scope B P Q Y p) (data : scope.bundle.Data)
    (x : X) (tr : OracleTranscript p) :
    (Choreo.challenge X k).eval data ⟨x, tr⟩ = (k x).eval data tr := rfl

/-- At the base shape both finite sums are indexed by the same four native claims. -/
private theorem base_terms (i : StageInput adm) (m : Msg adm) (d : Draws adm) :
    let view := baseView adm
    let shape := BatchShape.base adm
    let input := ConfiguredInput.ofBase view i
    let native := nativePart view shape input (coefficientsOf d)
    (∑ k : Fin (nativeShape view shape).claimCount,
      nativeWeight (shape := nativeShape view shape) (shapes := []) (pointOf d.β) k *
        native.term (pointOf d.rounds) (pointOf m.columns) k) =
      expected i d.δ d.γ d.μ d.β (output i m d.rounds) := by
  dsimp only
  rw [native_expected]
  refine Finset.sum_congr (rfl : (Finset.univ : Finset (Fin 4)) = _) fun k _ => ?_
  congr 1
  dsimp only [nativePart]
  exact Fin.addCases_left (n := 0) (motive := fun _ => F128) k

/-- The protocol leaves the table alone and tests exactly the executable final claim. -/
theorem protocol_evaluation (i : StageInput adm) (m : Msg adm) (d : Draws adm)
    (B : BitTable adm) :
    let result := (reduceCycles (baseView adm) (BatchShape.base adm)
      (ConfiguredInput.ofBase (baseView adm) i)).eval B (reduceCyclesTranscript m d)
    ((∀ check ∈ result.1, check.holds = true) ↔
      claims i m d (Fin.last _) = expected i d.δ d.γ d.μ d.β (output i m d.rounds)) ∧
      result.2 = (protocolOutput (output i m d.rounds), B) := by
  let view := baseView adm
  let shape := BatchShape.base adm
  let input := ConfiguredInput.ofBase view i
  let coeff := coefficientsOf d
  let native := nativePart view shape input coeff
  let targets := hostClaims view shape input coeff
  let data : (HostOracle view (familySize shape)).Data := (B, input.family, coeff.2.2.2.2)
  have hhost := replay_host (D := degree adm) native (familyMembers view shape)
    (fun _ => rfl) targets (pointOf d.β) data m.rounds d.rounds (pointOf m.columns)
  dsimp only at hhost
  obtain ⟨hchecks, hresult⟩ := hhost
  have pair {X Y : Type} {p : X × Y} {y : Y} (h : p.2 = y) : p = (p.1, y) := Prod.ext rfl h
  have heval := pair hresult
  dsimp only [reduceCycles, reduceCyclesTranscript]
  erw [eval_challenge, Choreo.eval_bind, Choreo.eval_mapBundle]
  erw [vector_read d.β, vector_read m.columns]
  erw [heval]
  dsimp only
  erw [tailPoint_self (pointOf d.rounds)]
  constructor
  · rw [List.forall_mem_append, and_iff_left (by exact fun _ h => nomatch h), hchecks]
    unfold claims
    erw [native_target i d, base_terms i m d]
    rfl
  · unfold protocolOutput
    erw [vector_read (output i m d.rounds).columns]
    rfl

end BinaryJoltQed.Piop.Reduce.Cycles
