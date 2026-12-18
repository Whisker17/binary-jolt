import BinaryJoltQed.Piop.Integer.SharedCycleStatements
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Integer.Proofs.Cycle
import BinaryJoltQed.Piop.Integer.Proofs.Shared.Digits
import BinaryJoltQed.Piop.Integer.Proofs.Shared.Draws

/-!
# Proofs for coverage and pointer validity at the shared cycle draws

## Main definitions

The propositions are in `Piop/Integer/SharedCycleStatements.lean`.

## Main results

* `cycle_residuals_at_start` and `cycle_residuals_at_exit` identify the two languages.
* `sharedCycle_complete`, `sharedCycle_round_by_round_sound` and `sharedCycle_knowledge_sound`
  give the host guarantees with the residuals included.
* `bridge_holds_of_shared_cycle` recovers the bridge facts for the configured decoder.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Hosted Bridge Verifier.Transcript SharedDigits Function

variable {bundle : OracleBundle} {view : BridgeView bundle} {shape : NativeShape}

/-- The unbound residuals test coverage and one-hot pointers. -/
theorem cycle_residuals_at_start : CycleResidualsAtStart := by
  intro bundle view columns data
  constructor
  · intro residuals
    have vanish (x) := residuals x (fun _ h => False.elim (Nat.not_lt_zero _ h))
    refine ⟨?_, ?_, ?_⟩
    · intro cycle
      simpa only [tableVertex] using (vanish (vertex cycle)).1
    · intro rank _
      choose v hv encoded using fun k =>
        selected columns data rank k (fun x => (vanish x).2.1 rank k)
      obtain ⟨bound, split⟩ := pack columns.width v hv
      rw [columns.total] at bound
      refine ⟨⟨_, bound⟩, fun k j => ?_⟩
      rw [encoded]
      exact congrArg (fun a => decide (j.val + 1 = a)) (split k).symm
    · intro rank h k
      exact dead columns data rank k (fun x => (vanish x).2.1 rank k)
        ((vanish 0).2.2 rank h k)
  · rintro ⟨coverage, live, pad⟩ x _
    refine ⟨congrArg (multilinearAt x) (funext coverage), ?_, ?_⟩
    · intro rank k _
      obtain ⟨v, hv, enc⟩ : ∃ v < 2 ^ columns.width k,
          ∀ j, columns.stored data rank k j = decide (j.val + 1 = v) := by
        by_cases h : rank.val < view.live
        · obtain ⟨a, ha⟩ := live rank h
          exact ⟨_, Nat.mod_lt _ (Nat.two_pow_pos _), ha k⟩
        · exact ⟨0, Nat.two_pow_pos _, by simp [pad rank (Nat.le_of_not_lt h)]⟩
      simp only [PointerColumns.mirrorAt, digitWeight columns data rank k v hv enc, reflected,
        CharTwo.add_self_eq_zero]
    · intro rank h k
      simp [PointerColumns.paddingAt, pad rank h]

/-- A false residual vanishes on at most two next challenges. -/
theorem cycle_residual_roots_le : CycleResidualRootsLe := by
  intro bundle view columns data bound lt draws fail
  unfold PointerColumns.ResidualsVanish at fail
  obtain ⟨x, bad⟩ := not_forall.mp fail
  obtain ⟨prev, bad⟩ := not_imp.mp bad
  let i : Fin view.logT := ⟨bound, lt⟩
  have next (z : F128) (pass : columns.ResidualsVanish data
      (Fin.snoc (α := fun _ : Fin (bound + 1) => F128) draws z)) :
      columns.VanishAt data (update x i z) := by
    apply pass
    intro j hj
    by_cases h : j = i
    · subst j
      rw [update_self]
      exact (Fin.snoc_last (α := fun _ : Fin (bound + 1) => F128) z draws).symm
    have earlier : j.val < bound := by
      have : j.val ≠ bound := fun e => h (Fin.ext e)
      omega
    rw [update_of_ne h, prev j earlier]
    exact (Fin.snoc_castSucc (α := fun _ : Fin (bound + 1) => F128) z draws ⟨j.val, earlier⟩).symm
  by_cases coverage : multilinearAt x (liveCountTable view data) =
      multilinearAt x (view.adviceTable data)
  swap
  · have line := (tableLine x i (liveCountTable view data)).sub
      (tableLine x i (view.adviceTable data))
    obtain ⟨s, card, roots⟩ := line.roots (t := x i) (by simpa [sub_eq_zero] using coverage)
    exact ⟨s, card.trans (by decide), fun z pass => roots z (sub_eq_zero.mpr (next z pass).1)⟩
  by_cases padding : ∀ rank : Fin (2 ^ view.logRecords), view.live ≤ rank.val →
      ∀ k, columns.paddingAt data rank k = 0
  swap
  · exact ⟨∅, by simp, fun z pass => (padding (next z pass).2.2).elim⟩
  have mirror : ¬ ∀ rank k, 1 < columns.width k → columns.mirrorAt data rank x k = 0 :=
    fun h => bad ⟨coverage, h, padding⟩
  push Not at mirror
  obtain ⟨rank, k, wide, failed⟩ := mirror
  obtain ⟨s, card, roots⟩ := (mirrorLine columns data rank k x i).roots
    (t := x i) (by simpa using failed)
  exact ⟨s, card, fun z pass => roots z ((next z pass).2.1 rank k wide)⟩

/-- Every cycle round has scheduled degree at least two. -/
theorem sharedCycle_degrees : SharedCycleDegrees := by
  intro bundle view plan shape rounds round
  have length : hostRounds shape [plan.shape] = view.logT := by
    simp [hostRounds, CyclePlan.shape, rounds]
  have active : hostRounds shape [plan.shape] - view.logT ≤ round.val ∧
      round.val < hostRounds shape [plan.shape] := ⟨by omega, round.isLt⟩
  apply le_max_of_le_left
  change 2 ≤ paddedDegree _ view.logT (fun _ => 2) _
  rw [paddedDegree, dite_eq_left active]

/-- The direct digit reads multiply to the pointer evaluation. -/
theorem shared_digits_match_pointer : SharedDigitsMatchPointer := by
  intro bundle view batch data point rank live
  have reads : digitProduct (batch.certificateAt point) data point rank =
      batch.columns.pointerAt data rank point := by
    let e := finCongr (batch.reads.digitCount point)
    exact Fintype.prod_equiv e _ _ (batch.reads.direct point data rank)
  rw [reads, interpolate _ (pointerLine batch.columns data rank)]
  exact congrArg (multilinearAt point) (funext fun cycle =>
    (batch.reads.indicators data rank live cycle).symm)

/-- Each chunk occupies at least one coefficient in the draw vector. -/
private theorem offsets (columns : PointerColumns view) :
    StrictMono (fun i : Fin (columns.digits + 1) => columns.drawOffset i.val) := by
  let size (w : ℕ) := if 1 < w then 2 else 1
  have eq : (fun i : Fin (columns.digits + 1) => columns.drawOffset i.val) =
      Fin.partialSum (size ∘ columns.width) := by
    funext i
    simp only [PointerColumns.drawOffset, Fin.partialSum, List.map_take, List.map_ofFn,
      size, Function.comp_def]
  rw [eq]
  apply increasing
  intro i
  simp only [Function.comp_apply, size]
  split <;> decide

/-- Unit coefficients read out a single summand at injectively assigned positions. -/
private theorem isolate {n m : ℕ} (pos : Fin n → ℕ) (inj : Injective pos)
    (inside : ∀ i, pos i < m) (a : Fin n → F128)
    (k : Fin n) (zero : ∀ c : Fin m → F128, (∀ i, i.val ≠ pos k → c i = 0) →
      (∑ i, (List.ofFn c).getD (pos i) 0 * a i) = 0) : a k = 0 := by
  have h := zero (fun j => if j.val = pos k then 1 else 0) (fun _ ne => if_neg ne)
  have atPos (i : Fin n) (c : Fin m → F128) :
      (List.ofFn c).getD (pos i) 0 = c ⟨_, inside i⟩ := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using inside i),
      List.getElem_ofFn]
    rfl
  simp only [atPos] at h
  simpa [inj.eq_iff, ite_mul] using h

/-- Each wide chunk uses its first draw for the mirror and its second for padding. -/
private theorem wideOffset (columns : PointerColumns view) (k : Fin columns.digits)
    (wide : 1 < columns.width k) :
    columns.drawOffset (k.val + 1) = columns.drawOffset k.val + 2 := by
  let size (width : ℕ) := if 1 < width then 2 else 1
  have offset (i : Fin (columns.digits + 1)) :
      columns.drawOffset i.val = Fin.partialSum (size ∘ columns.width) i := by
    simp only [PointerColumns.drawOffset, Fin.partialSum, List.map_take, List.map_ofFn,
      size, Function.comp_def]
  rw [show k.val + 1 = k.succ.val from rfl, offset k.succ, Fin.partialSum_succ,
    ← offset k.castSucc]
  simp [size, wide]

/-- Testing the joint draw vector recovers every mirror and padding check. -/
private theorem certificates (batch : SharedCycle view) (data : bundle.Data)
    (point : Fin view.logT → F128) :
    PointerCertified (batch.certificateAt point) data point ↔
    (∀ rank k, 1 < batch.columns.width k → batch.columns.mirrorAt data rank point k = 0) ∧
    ∀ rank : Fin (2 ^ view.logRecords), view.live ≤ rank.val →
      ∀ k, batch.columns.paddingAt data rank k = 0 := by
  let c := batch.columns
  let m := (batch.certificateAt point).mirrorCount
  have count : m = c.drawOffset c.digits := batch.reads.mirrorCount point
  have off := offsets c
  have start (k : Fin c.digits) : c.drawOffset k.val < c.drawOffset (k.val + 1) :=
    off (show k.castSucc < k.succ from Fin.castSucc_lt_succ)
  have last (k : Fin c.digits) : c.drawOffset (k.val + 1) ≤ m := by
    rw [count]
    exact off.monotone (Fin.le_last k.succ)
  have padBound (k : Fin c.digits) : c.drawOffset (k.val + 1) - 1 < m := by
    have := start k
    have := last k
    omega
  constructor
  · intro certified
    have eq (coeff : Fin m → F128) (rank) :=
      (batch.reads.residual point data rank coeff coeff).symm.trans (certified coeff rank)
    have mirror : ∀ rank k, 1 < c.width k → c.mirrorAt data rank point k = 0 := by
      intro rank k wide
      have single := isolate (m := m) (fun j : Fin c.digits => c.drawOffset j.val)
        (fun i j h => Fin.ext (congrArg (@Fin.val (c.digits+1)) (off.injective
          (show c.drawOffset i.castSucc.val = c.drawOffset j.castSucc.val from h))))
        (fun j => (start j).trans_le (last j))
        (fun j => if 1 < c.width j then c.mirrorAt data rank point j else 0) k (by
          intro coeff supported
          have pad : c.paddingRead data rank (List.ofFn coeff) = 0 := by
            refine Finset.sum_eq_zero fun j _ => ?_
            have distinct : c.drawOffset (j.val + 1) - 1 ≠ c.drawOffset k.val := by
              have := start j
              by_cases before : j.val < k.val
              · have bound : c.drawOffset (j.val + 1) ≤ c.drawOffset k.val :=
                  off.monotone (show j.succ ≤ k.castSucc from before)
                omega
              · have bound : c.drawOffset (k.val + 1) ≤ c.drawOffset (j.val + 1) :=
                  off.monotone (show k.succ ≤ j.succ by simpa using Nat.le_of_not_lt before)
                rw [wideOffset c k wide] at bound
                omega
            rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by simpa using padBound j),
              List.getElem_ofFn]
            exact mul_eq_zero_of_left (supported ⟨_, padBound j⟩ distinct) _
          have residual := eq coeff rank
          rw [pad] at residual
          simpa only [c, ite_self, zero_add, mul_ite, mul_zero] using residual)
      exact (ite_eq_left wide).symm.trans single
    refine ⟨mirror, ?_⟩
    intro rank dead chunk
    refine isolate (m := m) (fun k : Fin c.digits => c.drawOffset (k.val + 1) - 1)
      ?_ padBound (c.paddingAt data rank) chunk ?_
    · intro i j e
      dsimp only at e
      have hi := start i
      have hj := start j
      have same : c.drawOffset i.succ.val = c.drawOffset j.succ.val := by
        simp only [Fin.val_succ]; omega
      exact Fin.succ_injective _ (off.injective same)
    · intro coeff _
      have mirrors : (∑ k : Fin c.digits, if 1 < c.width k then
          (List.ofFn coeff).getD (c.drawOffset k.val) 0 * c.mirrorAt data rank point k else 0) = 0 := by
        refine Finset.sum_eq_zero fun k _ => ?_
        split
        · rw [mirror rank k ‹_›, mul_zero]
        · rfl
      have residual := eq coeff rank
      rw [mirrors, add_zero, if_neg (Nat.not_lt.mpr dead)] at residual
      exact residual
  · rintro ⟨mirror, padding⟩ coeff rank
    refine (batch.reads.residual point data rank coeff coeff).trans ?_
    refine (congrArg₂ (· + ·) ?_ ?_).trans (zero_add (0 : F128))
    · split
      · rfl
      · rename_i h
        simp [PointerColumns.paddingRead, padding rank (Nat.le_of_not_lt h)]
    · refine Finset.sum_eq_zero fun k _ => ?_
      split
      · rw [mirror rank k ‹_›, mul_zero]
      · rfl

/-- Interpolating a sum over live records gives the sum of their interpolants. -/
private theorem liveSum (point : Fin view.logT → F128)
    (a : Fin (2 ^ view.logRecords) → Fin (2 ^ view.logT) → F128) :
    multilinearAt point (fun t => ∑ r, if r.val < view.live then a r t else 0) =
      ∑ r, if r.val < view.live then multilinearAt point (a r) else 0 := by
  simp only [multilinearAt, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun r _ => ?_
  split <;> simp [*]

/-- The gather's first output block interpolates each supported weight over live pointers. -/
private theorem pushedAt (batch : SharedCycle view) (data : bundle.Data)
    (point : Fin view.logT → F128) (cert : PointerCertificateView view)
    (matchDigits : DigitsMatchPointer cert data point) (index : Fin view.sourceCount) :
    multilinearAt point (atBitPoint batch.pending.bitPoint
      (pushedWeightTable view (batch.weights index) data)) =
    ∑ rank, weightAtBit (batch.weights index) batch.pending.bitPoint rank *
      digitProduct cert data point rank := by
  let w := weightAtBit (batch.weights index) batch.pending.bitPoint
  have table (t) : atBitPoint batch.pending.bitPoint
      (pushedWeightTable view (batch.weights index) data) t =
      ∑ r, if r.val < view.live then w r * view.pointerIndicator data r t else 0 := by
    simp only [atBitPoint, pushedWeightTable, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    split <;> simp [*, w, weightAtBit, Finset.sum_mul, mul_assoc]
  rw [funext table, liveSum (view := view) point (fun r t => w r * view.pointerIndicator data r t)]
  refine Finset.sum_congr rfl fun r _ => ?_
  split
  · rename_i live
    rw [matchDigits r live]
    simp only [multilinearAt, Finset.mul_sum, w, mul_left_comm]
  · rename_i dead
    simp [weightAtBit, fun bit => batch.supported index r bit (Nat.le_of_not_lt dead)]

/-- The final residuals specialize to the record preparation language. -/
theorem cycle_residuals_at_exit : CycleResidualsAtExit := by
  intro bundle view shape batch native output data tables host point
  have full : batch.columns.ResidualsVanish data point ↔ batch.columns.VanishAt data point := by
    constructor
    · exact fun h => h point (fun _ _ => rfl)
    · intro h x hx
      rwa [show x = point from funext fun i => hx i i.isLt]
  rw [full]
  obtain ⟨rounds, _, agree⟩ := tables
  obtain ⟨words, _, _, _, advice, cells⟩ := agree data
  have adviceValue : (batch.plan.recordInput output).advice =
      multilinearAt point (view.adviceTable data) := by
    have tail : tailPoint shape.rounds output.1 = point ∘ Fin.cast rounds := by
      exact (show ∀ (m n : ℕ) (e : m = n), tailPoint m output.1 =
        tailPoint n output.1 ∘ Fin.cast e by intro m n e; subst n; rfl) _ _ rounds
    have values : output.2.2.1 = native.values data (tailPoint shape.rounds output.1) := host.1
    change (List.ofFn output.2.2.1).getD 10 0 = _
    rw [values, tail, cells point 10 (by simp)]
    apply congrArg (multilinearAt point)
    funext t
    simp only [atBitPoint, advice]
    exact (interpolate (fun _ => view.adviceTable data t) (fun _ _ => Line.const _ _)
      batch.pending.bitPoint).symm
  have outputs : output.2.2.2.1 0 =
      (batch.plan.member batch.weights batch.pending).outputs data point := host.2.1 0
  have coverage :
      (∑ r : Fin (2 ^ view.logRecords), if r.val < view.live then
        digitProduct (batch.certificateAt point) data point r else 0) +
        0 = multilinearAt point (liveCountTable view data) := by
    unfold liveCountTable
    rw [add_zero, liveSum (view := view) point (view.pointerIndicator data)]
    refine Finset.sum_congr rfl fun r _ => ?_
    split
    · exact shared_digits_match_pointer batch data point r ‹_›
    · rfl
  constructor
  · rintro ⟨counts, checks⟩
    refine ⟨?_, coverage.trans (counts.trans adviceValue.symm), ?_,
      (certificates batch data point).mpr checks⟩
    · intro index
      change output.2.2.2.1 0 (Fin.castAdd batch.plan.reads.length index) = _
      rw [outputs]
      simp only [CyclePlan.member, Fin.append_left]
      exact pushedAt batch data point _ (shared_digits_match_pointer batch data point) index
    · intro read
      change output.2.2.2.1 0 (Fin.natAdd view.sourceCount read) = _
      rw [outputs]
      simp only [CyclePlan.member, Fin.append_right]
  · intro prep
    exact ⟨coverage.symm.trans (prep.2.1.trans adviceValue),
      (certificates batch data point).mp prep.2.2.2⟩

/-- The honest cycle batch preserves the residuals at every point. -/
theorem sharedCycle_complete : SharedCycleComplete := by
  intro bundle view shape batch native terms tables oracle
  let members := singleMember (batch.plan.member batch.weights batch.pending)
  have agree : TermsAgree native members :=
    ⟨terms, cycleMember_termsAgree native view batch.plan batch.weights batch.pending tables⟩
  have complete := host_complete native members agree
    (by simp [deferralCount, CyclePlan.shape]) oracle
  refine SharedDraws.strengthen _ oracle complete (fun _ h => h.1) ?_
  rintro ⟨claims, data⟩ input ⟨weights, tr⟩ ⟨output, data'⟩ decision host
  have same : data' = data := by
    change (Choreo.oracleVerifier (hostProtocol native members)).decisionOn
      (claims, data) ⟨weights, tr⟩ = some (output, data') at decision
    rw [Choreo.oracleVerifier_decisionOn_eq] at decision
    split at decision
    · exact (congrArg Prod.snd (Option.some.inj decision)).symm.trans
        (SharedDraws.hostEval native members claims data weights tr).1
    · contradiction
  subst data'
  have global := (cycle_residuals_at_start batch.columns data).mpr input.2
  refine ⟨host, (cycle_residuals_at_exit batch native output data tables host).mp ?_⟩
  exact fun x _ => global x (fun _ h => False.elim (Nat.not_lt_zero _ h))

/-- The cycle batch tests the residuals within the host's round errors. -/
theorem sharedCycle_round_by_round_sound : SharedCycleRoundByRoundSound := by
  intro bundle view shape batch native terms tables
  let members := singleMember (batch.plan.member batch.weights batch.pending)
  have agree : TermsAgree native members :=
    ⟨terms, cycleMember_termsAgree native view batch.plan batch.weights batch.pending tables⟩
  have rounds := tables.choose
  have length : hostRounds shape [batch.plan.shape] = view.logT := by
    simp [hostRounds, CyclePlan.shape, rounds]
  have side := SharedDraws.residualSound cycle_residual_roots_le batch.columns native members
    length (sharedCycle_degrees batch.plan shape rounds)
  refine SharedDraws.joint _ (host_round_by_round_sound native members agree) side
    ?_ (fun _ h => h.1) ?_
  · intro x host residual
    refine ⟨host, (cycle_residuals_at_start batch.columns x.2).mp ?_⟩
    have empty : (Fin.elim0 : Fin 0 → F128) = pointOfChallenges 0 [] :=
      funext fun i => Fin.elim0 i
    rw [empty]
    exact residual
  · rintro ⟨output, data⟩ h
    exact (cycle_residuals_at_exit batch native output data tables h.1).mpr h.2

/-- Knowledge soundness of the same reduction with the original oracles. -/
theorem sharedCycle_knowledge_sound : SharedCycleKnowledgeSound := by
  intro bundle view shape batch native terms tables
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (sharedCycle_round_by_round_sound batch native terms tables)

/-- The decoded records use the unique pointers established by the cycle checks. -/
theorem bridge_holds_of_shared_cycle : BridgeHoldsOfSharedCycle := by
  intro bundle view shape batch native layout witness claims data placement
    agreement membership input
  have valid := input.2.2
  refine ⟨placement.traceLength, placement.live, placement.counts valid, ?_,
    placement.nativeSources, agreement, membership, input.2.1⟩
  intro rank live
  obtain ⟨op, index, record, hRank, hIndex, hRecord, code, cycle⟩ := placement.decode valid rank live
  obtain ⟨a, enc⟩ := valid.1 rank live
  have value := cycle.trans (decode batch.columns data rank enc)
  refine ⟨op, index, record, hRank, hIndex, hRecord, code, ?_, fun b => ?_⟩
  · rw [value, ← placement.traceLength]
    exact a.isLt
  · rw [value, batch.reads.indicators data rank live b]
    exact pointerVertex batch.columns data rank enc b

end BinaryJoltQed.Piop.Integer
