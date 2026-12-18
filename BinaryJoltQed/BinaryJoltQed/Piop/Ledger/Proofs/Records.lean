import VCVio.OracleComp.Constructions.SampleableType.SchwartzZippel
import BinaryJoltQed.Piop.Ledger.Statements.Records

/-!
# Proofs for the shared challenge of record preparation

## Main definitions

The private helpers expand the record sum and express both output checks as polynomials.

## Main results

* `shared_records_complete`: `SharedRecordsComplete`.
* `shared_records_round_by_round_sound`: `SharedRecordsRoundByRoundSound`.
* `shared_records_knowledge_sound`: `SharedRecordsKnowledgeSound`.
-/

namespace BinaryJoltQed.Piop.Ledger

open scoped ENNReal
open Interactive Interaction OracleComp Verifier.Transcript Integer Integer.Bridge Hosted
open MvPolynomial

noncomputable section

variable {m : ℕ}

/-- The low bits determine a slot in a cube of size `2 ^ m`. -/
private theorem slot_ext {i j : Fin (2 ^ m)}
    (h : ∀ k : Fin m, i.val.testBit k = j.val.testBit k) : i = j := by
  apply Fin.ext
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases hk : k < m
  · exact h ⟨k, hk⟩
  · have hle := Nat.pow_le_pow_right (by decide : 0 < 2) (le_of_not_gt hk)
    rw [Nat.testBit_lt_two_pow (i.isLt.trans_le hle), Nat.testBit_lt_two_pow (j.isLt.trans_le hle)]

/-- The field point for a slot lists its bits from low to high. -/
private def vertex (i : Fin (2 ^ m)) : Fin m → F128 := fun k => bitValue i k

/-- Reindex the hosted Boolean sum by the natural numbers encoding its vertices. -/
private theorem cubeSum_slots (p : MvPolynomial (Fin m) F128) :
    cubeSum p = ∑ i : Fin (2 ^ m), eval (vertex i) p := by
  let bits (i : Fin (2 ^ m)) (k : Fin m) : Fin 2 := if i.val.testBit k then 1 else 0
  have bij : Function.Bijective bits := by
    refine (Fintype.bijective_iff_injective_and_card _).mpr ⟨?_, by simp⟩
    intro i j h
    apply slot_ext
    intro k
    have he := congrFun h k
    cases hi : i.val.testBit k <;> cases hj : j.val.testBit k <;> simp [bits, hi, hj] at he ⊢
  symm
  refine Fintype.sum_equiv (Equiv.ofBijective bits bij) _ _ fun i => ?_
  have hpoint : vertex i = (![0, 1] : Fin 2 → F128) ∘ bits i := by
    funext k
    cases h : i.val.testBit k <;> simp [vertex, bitValue, bits, h]
  rw [hpoint]
  rfl

/-- The cube weight at a vertex selects just the corresponding slot. -/
private theorem cubeWeight_vertex (i j : Fin (2 ^ m)) :
    cubeWeight (vertex i) j = if j = i then 1 else 0 := by
  split_ifs with he
  · subst j
    apply Finset.prod_eq_one
    intro k _
    cases h : i.val.testBit k <;> simp [vertex, bitValue, h]
  · obtain ⟨k, hk⟩ := not_forall.mp (mt slot_ext he)
    apply Finset.prod_eq_zero (Finset.mem_univ k)
    cases hi : i.val.testBit k <;> cases hj : j.val.testBit k <;>
      simp [vertex, bitValue, hi, hj] at hk ⊢

/-- The polynomial weight evaluates to the product of coordinate weights. -/
private theorem eval_weight (x : Fin m → F128) (j : ℕ) :
    eval x (cubeWeightPolynomial m j) = cubeWeight x j := by
  simp only [cubeWeightPolynomial, cubeWeight, map_prod, apply_ite (eval x), eval_X,
    map_sub, map_one]

/-- The table extension interpolates its entries on the cube. -/
private theorem eval_table (i : Fin (2 ^ m)) (table : Fin (2 ^ m) → F128) :
    eval (vertex i) (tableExtension table) = table i := by
  simp [tableExtension, eval_weight, cubeWeight_vertex]

/-- On the cube the live mask is the indicator of the live prefix. -/
private theorem eval_live (i : Fin (2 ^ m)) {live : ℕ} (hle : live ≤ 2 ^ m) :
    eval (vertex i) (liveMask m live) = if i.val < live then 1 else 0 := by
  rw [liveMask, map_sum]
  have hterm : ∀ j ∈ Finset.range live,
      eval (vertex i) (cubeWeightPolynomial m j) = if j = i.val then 1 else 0 := by
    intro j hj
    rw [eval_weight]
    simpa only [Fin.ext_iff] using cubeWeight_vertex i ⟨j, (Finset.mem_range.mp hj).trans_le hle⟩
  rw [Finset.sum_congr rfl hterm]
  simp

variable {O : OracleBundle} {view : BridgeView O}
  (cert : PointerCertificateView view)
  (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
  (bit : Fin wordBits → F128) (cycle : Fin view.logT → F128) (data : O.Data)

-- CHECK: `crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual`
-- uses the same coefficients in the padding read and the residual.
/-- Evaluate the mirror and padding checks at a single record. -/
private def residualAt (mirror : Fin cert.mirrorCount → F128) (i : Fin (2 ^ view.logRecords)) :
    F128 :=
  pointerResidual cert data cycle mirror i

-- CHECK: `crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::new_with_tables`
-- fixes the read tables at the cycle point and the mirror draws.
/-- Substitution of the read tables commutes with evaluation at a vertex. -/
private theorem eval_residual (mirror : Fin cert.mirrorCount → F128)
    (i : Fin (2 ^ view.logRecords)) :
    eval (vertex i) (aeval
      (fun read : Option (Fin cert.readCount) => read.elim (liveMask view.logRecords view.live)
        fun k => tableExtension (cert.readTable data cycle mirror k))
      (cert.residual cycle mirror)) = residualAt cert cycle data mirror i := by
  rw [← aeval_eq_eval, comp_aeval_apply]
  unfold residualAt pointerResidual
  rw [← aeval_eq_eval]
  congr 2
  funext read
  cases read <;> simp only [Option.elim, aeval_eq_eval, eval_live _ view.live_le, eval_table]

/-- The true weight of a source is its digit-weighted sum over slots. -/
private def truePushed (source : Fin view.sourceCount) : F128 :=
  ∑ i, weightAtBit (weights source) bit i * digitProduct cert data cycle i

/-- The true contribution counts only live slots. -/
private def trueCount : F128 :=
  ∑ i : Fin (2 ^ view.logRecords), if i.val < view.live then digitProduct cert data cycle i else 0

/-- Expand the hosted sum into the gather, coverage and residual terms of the shared check. -/
private theorem record_sum (draws : Fin (pointerDrawCount view cert) → F128) :
    cubeSum (recordSummand view cert weights bit cycle draws data) =
      recordInputClaim (certificate := cert) draws (truePushed cert weights bit cycle data)
        (trueCount cert cycle data) +
      ∑ i : Fin (2 ^ view.logRecords), cubeWeight (certificatePoint draws) i *
        residualAt cert cycle data (mirrorCoefficients draws) i := by
  have direct (digit : Fin cert.digitCount) (record : Fin (2 ^ view.logRecords)) :
      cert.readTable data cycle (mirrorCoefficients draws) (cert.digit digit) record =
        cert.readTable data cycle 0 (cert.digit digit) record := by
    have separate : cert.digit digit ≠ Fin.last cert.mirrorCount := by
      intro same
      have index := congrArg Fin.val same
      simp only [PointerCertificateView.digit, Fin.val_castAdd, Fin.val_last,
        PointerCertificateView.mirrorCount] at index
      omega
    simp only [PointerCertificateView.readTable, PointerCertificateView.readConstant,
      PointerCertificateView.readWeight, PointerCertificateView.valueWeight, ite_eq_right separate]
  rw [cubeSum_slots]
  simp only [recordSummand, map_add, map_mul, map_prod, eval_C, eval_table,
    eval_live _ view.live_le, eval_residual, direct, add_mul, Finset.sum_add_distrib]
  unfold recordInputClaim
  congr 1
  congr 1
  · simp only [recordWeightTable, truePushed, digitProduct, Finset.sum_mul, Finset.mul_sum,
      mul_assoc]
    rw [Finset.sum_comm]
  · simp only [trueCount, digitProduct, Finset.mul_sum, mul_ite, ite_mul, mul_one, zero_mul,
      mul_zero]

/-- Honest record preparation succeeds for every shared vector. -/
theorem shared_records_complete : SharedRecordsComplete := by
  intro O view cert weights bit cycle n reads oracle
  apply Choreo.PerfectlyComplete.completeness
  rintro ⟨input, data⟩ w ⟨hpushed, hcount, hreads, hcert⟩ obs hobs
  simp only [Choreo.jointRun, prepareSharedRecords, Choreo.withInputOracles] at hobs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hobs
  dsimp only at hobs
  rw [Choreo.jointRunAux_check, Choreo.jointRunAux_challenge] at hobs
  simp only [Choreo.jointRunAux_finish, simulateQ_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left,
    Choreo.VerifierComp.eval_monadPure] at hobs
  obtain ⟨_, ⟨draws, -, rfl⟩, rfl⟩ := hobs
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
    Function.comp_apply]
  have hp : input.pushed = truePushed cert weights bit cycle data := funext hpushed
  have hz : ∀ mirror i, residualAt cert cycle data mirror i = 0 := hcert
  dsimp only at hcount hreads
  simp only [hcount, decide_true, List.all_nil, Bool.and_true, ite_true]
  refine ⟨trivial, ?_, ?_⟩
  · rw [record_sum, hp]
    simp only [hz, mul_zero, Finset.sum_const_zero, add_zero]
    rfl
  · simp only [columnValue, hreads]

variable {n : ℕ} (reads : Fin n → BridgeRead)
  (input : RecordPreparationInput view.sourceCount n) (contribution : F128)

/-- Split the shared draw exactly as the verifier does. -/
private def prepared (draws : Fin (pointerDrawCount view cert + n) → F128) :
    RecordPreparation view cert n :=
  ⟨contribution, fun j => draws (Fin.castAdd n j),
    fun k => draws (Fin.natAdd (pointerDrawCount view cert) k)⟩

/-- Recover the input from checks at Boolean vertices and unit vectors. -/
private theorem input_of_all_draws
    (hcoverage : contribution + input.otherCounts = input.advice)
    (hall : ∀ draws, ((input, prepared cert contribution draws), data) ∈
      recordPreparationOutputLanguage view cert weights bit cycle reads) :
    (input, data) ∈ recordPreparationInputLanguage view cert weights bit cycle reads := by
  have hrecord (c : Fin view.sourceCount → F128) (β : F128) (τ : Fin view.logRecords → F128)
      (mirror : Fin cert.mirrorCount → F128) :
      ∑ j, c j * input.pushed j + β * contribution =
        (∑ j, c j * truePushed cert weights bit cycle data j + β * trueCount cert cycle data) +
        ∑ i : Fin (2 ^ view.logRecords), cubeWeight τ i * residualAt cert cycle data mirror i := by
    let ptr := Fin.append c (Fin.append (fun _ : Fin 1 => β) (Fin.append τ mirror))
    have h := (hall (Fin.append ptr (fun _ => 0))).1
    rw [record_sum] at h
    unfold certificatePoint mirrorCoefficients at h
    simpa only [prepared, ptr, recordInputClaim, gatherCoefficients, coverageCoefficient,
      Fin.append_left, Fin.append_right] using h
  have hz (mirror) (i : Fin (2 ^ view.logRecords)) : residualAt cert cycle data mirror i = 0 := by
    simpa [cubeWeight_vertex] using (hrecord 0 0 (vertex i) mirror).symm
  have hcount : trueCount cert cycle data = contribution := by
    simpa [hz] using (hrecord 0 1 0 0).symm
  refine ⟨?_, ?_, ?_, hz⟩
  · intro j
    simpa [hz, ite_mul, truePushed] using hrecord (fun k => if k = j then 1 else 0) 0 0 0
  · exact (congrArg (· + input.otherCounts) hcount).trans hcoverage
  · intro k
    have h := (hall (Fin.append (fun _ => 0) (fun j => if j = k then 1 else 0))).2
    simpa [prepared, columnValue, ite_mul] using h

section Polynomial

variable {N s : ℕ}

/-- A linear combination of selected coordinates of the draw. -/
private def linearForm (index : Fin s → Fin N) (a : Fin s → F128) :
    MvPolynomial (Fin N) F128 := ∑ j, X (index j) * C (a j)

/-- Evaluating a linear form gives the corresponding weighted sum. -/
private theorem eval_linearForm (x : Fin N → F128) (index : Fin s → Fin N) (a : Fin s → F128) :
    eval x (linearForm index a) = ∑ j, x (index j) * a j := by
  simp [linearForm]

/-- Selecting coordinates does not increase the degree of a linear form. -/
private theorem degree_linearForm (index : Fin s → Fin N) (a : Fin s → F128) :
    (linearForm index a).totalDegree ≤ 1 := by
  apply totalDegree_finsetSum_le
  intro j _
  exact (totalDegree_mul _ _).trans (by simp)

/-- A Boolean equality weight uses at most one linear factor per coordinate. -/
private theorem degree_weight (index : Fin m → Fin N) (i : ℕ) :
    (cubeWeight (fun k => X (index k) : Fin m → MvPolynomial (Fin N) F128) i).totalDegree ≤ m := by
  refine (totalDegree_finsetProd _ _).trans ?_
  calc
    _ ≤ ∑ _ : Fin m, 1 := by
      apply Finset.sum_le_sum
      intro k _
      split
      · simp
      · exact (totalDegree_sub _ _).trans (by simp)
    _ = m := by simp

/-- Evaluation distributes over the factors of a Boolean equality weight. -/
private theorem eval_cubeWeight (x : Fin N → F128) (index : Fin m → Fin N) (i : ℕ) :
    eval x (cubeWeight (fun k => X (index k)) i) = cubeWeight (fun k => x (index k)) i := by
  simp only [cubeWeight, map_prod, apply_ite (eval x), eval_X, map_sub, map_one]

end Polynomial

/-- The affine mirror residual adds at most one degree to the equality weight. -/
private theorem record_polynomial (haffine : AffineMirrorResidual cert cycle) :
    ∃ p : MvPolynomial (Fin (pointerDrawCount view cert + n)) F128,
      p.totalDegree ≤ view.logRecords + 1 ∧
      ∀ x, let ptr := (prepared cert contribution (n := n) x).pointerDraws
           eval x p = recordInputClaim (certificate := cert) ptr input.pushed contribution -
             cubeSum (recordSummand view cert weights bit cycle ptr data) := by
  choose a b hab using haffine data
  let pos (j : Fin (pointerDrawCount view cert)) := Fin.castAdd n j
  let gather (j : Fin view.sourceCount) := pos (Fin.castAdd _ j)
  let beta := pos (Fin.natAdd view.sourceCount (Fin.castAdd _ (0 : Fin 1)))
  let point (k : Fin view.logRecords) :=
    pos (Fin.natAdd view.sourceCount (Fin.natAdd 1 (Fin.castAdd _ k)))
  let mirror (j : Fin cert.mirrorCount) :=
    pos (Fin.natAdd view.sourceCount (Fin.natAdd 1 (Fin.natAdd view.logRecords j)))
  let claim (pushed : Fin view.sourceCount → F128) (count : F128) :=
    linearForm gather pushed + X beta * C count
  let residual (i : Fin (2 ^ view.logRecords)) := C (a i) + linearForm mirror (b i)
  let correction := ∑ i : Fin (2 ^ view.logRecords),
    cubeWeight (fun k => X (point k)) i * residual i
  refine ⟨claim input.pushed contribution -
    (claim (truePushed cert weights bit cycle data) (trueCount cert cycle data) + correction), ?_, ?_⟩
  · have hclaim (pushed count) : (claim pushed count).totalDegree ≤ view.logRecords + 1 := by
      have hβ : (X beta * C count : MvPolynomial _ F128).totalDegree ≤ 1 :=
        (totalDegree_mul _ _).trans (by simp)
      exact ((totalDegree_add _ _).trans (max_le (degree_linearForm _ _) hβ)).trans
        (Nat.le_add_left _ _)
    have hcorrection : correction.totalDegree ≤ view.logRecords + 1 := by
      apply totalDegree_finsetSum_le
      intro i _
      refine (totalDegree_mul _ _).trans (Nat.add_le_add (degree_weight point i) ?_)
      exact (totalDegree_add _ _).trans (max_le (by simp) (degree_linearForm _ _))
    exact (totalDegree_sub _ _).trans (max_le (hclaim _ _)
      ((totalDegree_add _ _).trans (max_le (hclaim _ _) hcorrection)))
  · intro x
    have hres (i) : eval x (residual i) =
        residualAt cert cycle data (fun j => x (mirror j)) i := by
      unfold residual
      rw [residualAt, hab, map_add, eval_C, eval_linearForm]
      simp only [mul_comm]
    dsimp only
    rw [record_sum]
    simp only [claim, correction, map_sub, map_add, map_mul, eval_X, eval_C, map_sum,
      eval_linearForm, eval_cubeWeight, hres]
    rfl

/-- Both output equations are polynomial zero tests on the same vector. -/
private theorem output_polynomials (haffine : AffineMirrorResidual cert cycle) :
    ∃ p q : MvPolynomial (Fin (pointerDrawCount view cert + n)) F128,
      p.totalDegree ≤ view.logRecords + 3 ∧ q.totalDegree ≤ view.logRecords + 3 ∧
      ∀ x, ((input, prepared cert contribution x), data) ∈
        recordPreparationOutputLanguage view cert weights bit cycle reads ↔
          eval x p = 0 ∧ eval x q = 0 := by
  obtain ⟨p, hp, heval⟩ :=
    record_polynomial cert weights bit cycle data input contribution haffine
  let pos := fun k : Fin n => Fin.natAdd (pointerDrawCount view cert) k
  let actual := fun k => readValue view data bit cycle (reads k)
  let q := linearForm pos input.reads - linearForm pos actual
  have hq : q.totalDegree ≤ 1 :=
    (totalDegree_sub _ _).trans (max_le (degree_linearForm _ _) (degree_linearForm _ _))
  refine ⟨p, q, hp.trans (by omega), hq.trans (by omega), fun x => ?_⟩
  simp only [recordPreparationOutputLanguage, Set.mem_ofPred_eq, heval, q, map_sub,
    eval_linearForm, sub_eq_zero]
  rfl

/-- One nonzero polynomial bounds the probability that both tests pass. -/
private theorem joint_zero_bound {N d : ℕ} (p q : MvPolynomial (Fin N) F128)
    (hp : p.totalDegree ≤ d) (hq : q.totalDegree ≤ d)
    (hfalse : ¬ ∀ x, eval x p = 0 ∧ eval x q = 0) :
    Pr{let x ← $ᵗ (Fin N → F128)}[eval x p = 0 ∧ eval x q = 0] ≤
      (d : ℝ≥0∞) / Fintype.card F128 := by
  by_cases h : p = 0
  · have hne : q ≠ 0 := fun he => hfalse fun x => by simp [h, he]
    exact (prEvent_mono _ _ _ fun _ hx => hx.2).trans
      (prEvent_eval_eq_zero_univ_le_div q hne hq)
  · exact (prEvent_mono _ _ _ fun _ hx => hx.1).trans
      (prEvent_eval_eq_zero_univ_le_div p h hp)

/-- The pointer certificate's price covers both identities at a uniform shared draw. -/
theorem shared_records_round_by_round_sound : SharedRecordsRoundByRoundSound := by
  intro O view cert weights bit cycle n reads haffine
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ hfalse => ?_
  refine .messageKeep fun contribution => ?_
  let good (x : Fin (pointerDrawCount view cert + n) → F128) : Prop :=
    contribution + input.otherCounts = input.advice ∧
      ((input, prepared cert contribution x), data) ∈
        recordPreparationOutputLanguage view cert weights bit cycle reads
  refine .oracleChallenge good (fun _ => ?_) fun x => .done fun hbad hacc => hbad ?_
  · change Pr{let x ← $ᵗ (Fin (pointerDrawCount view cert + n) → F128)}[good x] ≤
      ((view.logRecords + 3 : ℕ) : ℝ≥0∞) / Fintype.card F128
    by_cases hc : contribution + input.otherCounts = input.advice
    · obtain ⟨p, q, hp, hq, hout⟩ :=
        output_polynomials cert weights bit cycle data reads input contribution haffine
      refine (prEvent_mono _ _ _ fun x hx => (hout x).mp hx.2).trans
        (joint_zero_bound p q hp hq fun hall => hfalse ?_)
      exact input_of_all_draws cert weights bit cycle data reads input contribution hc
        fun x => (hout x).mpr (hall x)
    · exact (prEvent_eq_zero_of_forall_not _ _ fun x hx => hc hx.1).trans_le bot_le
  · rw [Choreo.oracleVerifier_validAcceptance_iff] at hacc
    exact ⟨of_decide_eq_true (hacc.1 _ (.head _)), hacc.2⟩

/-- The same price suffices for round-by-round knowledge soundness. -/
theorem shared_records_knowledge_sound : SharedRecordsKnowledgeSound := by
  intro O view cert weights bit cycle n reads haffine
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (shared_records_round_by_round_sound view cert weights bit cycle reads haffine)

end

end BinaryJoltQed.Piop.Ledger
