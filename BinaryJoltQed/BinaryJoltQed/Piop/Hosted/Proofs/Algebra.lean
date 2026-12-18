import BinaryJoltQed.Piop.Hosted.Statements

/-!
# Polynomial identities and degree bounds for the hosted and prefix rounds

The idle selector restricts a cube sum to the zero extension of the shorter window. The
prefix instead sums the native polynomial over every extension of its first coordinates.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}

/-- A maximum folded from a starting value bounds each entry and equals one of them. -/
private theorem foldMax (start : ℕ) (f : MemberShape → ℕ) (entries : List MemberShape) :
    let result := entries.foldr (fun entry n => max (f entry) n) start
    (start ≤ result ∧ ∀ entry ∈ entries, f entry ≤ result) ∧
    (result = start ∨ ∃ entry ∈ entries, result = f entry) := by
  induction entries with
  | nil => simp
  | cons first rest ih =>
    let previous := rest.foldr (fun entry n => max (f entry) n) start
    have le : previous ≤ max (f first) previous := le_max_right _ _
    refine ⟨⟨ih.1.1.trans le, ?_⟩, ?_⟩
    · intro entry hEntry
      rcases List.mem_cons.mp hEntry with rfl | hRest
      · exact le_max_left _ _
      · exact (ih.1.2 entry hRest).trans le
    · change max (f first) previous = start ∨
        ∃ entry ∈ first :: rest, max (f first) previous = f entry
      rcases le_total previous (f first) with h | h
      · exact .inr ⟨first, List.mem_cons_self, max_eq_left h⟩
      rw [max_eq_right h]
      exact ih.2.imp_right fun ⟨entry, hEntry, he⟩ => ⟨entry, List.mem_cons_of_mem _ hEntry, he⟩

/-- Every part fits inside the host window. -/
private theorem windowsFit (shape : NativeShape) (shapes : List MemberShape) :
    shape.rounds ≤ hostRounds shape shapes ∧
      ∀ i : Fin shapes.length, (shapes.get i).windowLength ≤ hostRounds shape shapes :=
  let bounds := (foldMax shape.rounds MemberShape.windowLength shapes).1
  ⟨bounds.1, fun i => bounds.2 _ (List.get_mem shapes i)⟩

/-- The coordinate injection of a window ending at the final host round. -/
private def tailIndex {window total : ℕ} (fits : window ≤ total) (i : Fin window) :
    Fin total := ⟨total - window + i, by omega⟩

/-- The tail embedding places the window's variables in its final coordinates. -/
private theorem tailEvaluation {window total : ℕ} (fits : window ≤ total)
    (point : Fin total → F128) (p : MvPolynomial (Fin window) F128) :
    eval point (tailEmbed total window p) = eval (tailPoint window point) p := by
  rw [tailEmbed, dite_eq_left fits, eval_rename]
  have hPoint : tailPoint window point = point ∘ tailIndex fits := by
    funext i
    rw [tailPoint, dite_eq_left (show total - window + i.val < total by omega)]
    rfl
  rw [hPoint]
  rfl

/-- Evaluating each idle selector gives the scale used by the terminal check. -/
theorem hostTerminal : HostTerminalIdentity := by
  intro O shape shapes native members weights data point
  obtain ⟨hNative, hMembers⟩ := windowsFit shape shapes
  simp only [hostPolynomial, idleSelector, idleScale, map_add, map_sum, map_mul, map_prod,
    map_sub, map_one, eval_C, eval_X, tailEvaluation hNative, tailEvaluation (hMembers _)]

/-- Splitting the members by their deferral flags restores their full sum. -/
theorem hostTerminalValue : HostTerminalValueEq := by
  intro O shape shapes native members agree weights data point
  rw [hostTerminal native members, expectedFinalValue, add_assoc, ← Finset.sum_add_distrib]
  refine congrArg₂ (· + ·) ?_ ?_
  · exact Finset.sum_congr rfl fun claim _ => congrArg (_ * ·) (agree.1 data _ claim)
  · refine Finset.sum_congr rfl fun member _ => ?_
    by_cases hDefers : (shapes.get member).defers = true
    · rw [ite_eq_left hDefers, ite_eq_left hDefers, zero_add]
    rw [ite_eq_right hDefers, ite_eq_right hDefers, add_zero]
    exact congrArg (_ * ·) (agree.2 member (Bool.eq_false_iff.mpr hDefers) data point)

/-- On the cube, only the vertices padded by zeros contribute to a padded summand. -/
private theorem paddedSum {window total : ℕ} (fits : window ≤ total)
    (w : F128) (p : MvPolynomial (Fin window) F128) :
    (∑ v : Fin total → Fin 2, w * idleScale (total - window) ((![0, 1] : Fin 2 → F128) ∘ v) *
      eval (tailPoint window ((![0, 1] : Fin 2 → F128) ∘ v)) p) = w * cubeSum p := by
  let pad (v : Fin window → Fin 2) (i : Fin total) : Fin 2 :=
    if h : i.val < total - window then 0 else v ⟨i - (total - window), by omega⟩
  have recover (v : Fin window → Fin 2) (i : Fin window) : pad v (tailIndex fits i) = v i := by
    simp [pad, tailIndex]
  have inj : Function.Injective pad := by
    intro u v h
    funext i
    rw [← recover u i, h, recover]
  unfold cubeSum
  rw [Finset.mul_sum]
  symm
  refine Fintype.sum_of_injective pad inj _ _ ?_ ?_
  · intro v outside
    have existsOne : ∃ i : Fin total, i.val < total - window ∧ v i = 1 := by
      by_contra! noOne
      apply outside
      refine ⟨v ∘ tailIndex fits, ?_⟩
      funext i
      unfold pad
      split
      · rename_i hi
        have hv := noOne i hi
        omega
      · simp only [Function.comp_apply, tailIndex]
        congr 1
        exact Fin.ext (by simp only; omega)
    obtain ⟨i, hi, hv⟩ := existsOne
    have zero : idleScale (total - window) ((![0, 1] : Fin 2 → F128) ∘ v) = 0 :=
      Finset.prod_eq_zero (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩) (by simp [hv])
    rw [zero, mul_zero, zero_mul]
  · intro v
    have one : idleScale (total - window) ((![0, 1] : Fin 2 → F128) ∘ pad v) = 1 := by
      refine Finset.prod_eq_one fun i hi => ?_
      simp [pad, (Finset.mem_filter.mp hi).2]
    have tail : tailPoint window ((![0, 1] : Fin 2 → F128) ∘ pad v) = ![0, 1] ∘ v := by
      funext i
      rw [tailPoint, dite_eq_left (show total - window + i.val < total by omega)]
      exact congrArg (![0, 1] : Fin 2 → F128) (recover v i)
    rw [one, mul_one, tail]

/-- Exchange the sums over vertices and parts, then remove the idle coordinates. -/
theorem hostSum : HostSumIdentity := by
  intro O shape shapes native members weights data
  obtain ⟨hNative, hMembers⟩ := windowsFit shape shapes
  unfold cubeSum
  simp only [hostTerminal native members, Finset.sum_add_distrib]
  congr 1
  · rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => paddedSum hNative _ _
  · rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun member _ => paddedSum (hMembers member) _ _

/-- Each selected coordinate contributes at most one to its own degree and zero elsewhere. -/
private theorem idleDegree {total : ℕ} (offset : ℕ) (i : Fin total) :
    (idleSelector total offset).degreeOf i ≤ if i.val < offset then 1 else 0 := by
  unfold idleSelector
  refine (degreeOf_prod_le ..).trans ?_
  refine (Finset.sum_le_sum fun j _ => degreeOf_sub_le i (1 : MvPolynomial (Fin total) F128)
    (X j)).trans ?_
  simp [degreeOf_X]

/-- A padded summand has degree at most one before its window and its own bound inside. -/
private theorem paddedDegreeBound {window total : ℕ} (fits : window ≤ total)
    (w : F128) (p : MvPolynomial (Fin window) F128) (degrees : Fin window → ℕ)
    (hDegree : ∀ j, p.degreeOf j ≤ degrees j) (i : Fin total) :
    (C w * idleSelector total (total - window) * tailEmbed total window p).degreeOf i ≤
      paddedDegree total window degrees i := by
  rw [mul_assoc, tailEmbed, dite_eq_left fits]
  refine (degreeOf_C_mul_le ..).trans ((degreeOf_mul_le ..).trans ?_)
  change _ + (rename (tailIndex fits) p).degreeOf i ≤ _
  refine (Nat.add_le_add_right (idleDegree (total - window) i) _).trans ?_
  unfold paddedDegree
  by_cases idle : i.val < total - window
  · have outside : (rename (tailIndex fits) p).degreeOf i = 0 := by
      by_contra hNonzero
      obtain ⟨j, _, h⟩ := mem_vars_rename _ _ (mem_vars_iff_degreeOf_ne_zero.mpr hNonzero)
      have hj := congrArg Fin.val h
      simp only [tailIndex] at hj
      omega
    simp [idle, outside, Nat.not_le.mpr idle]
  · let j : Fin window := ⟨i - (total - window), by omega⟩
    have image : i = tailIndex fits j := Fin.ext (by simp only [tailIndex, j]; omega)
    have inj : Function.Injective (tailIndex fits) := by
      intro a b hab
      exact Fin.ext (Nat.add_left_cancel (congrArg Fin.val hab))
    rw [ite_eq_right idle, zero_add, dite_eq_left ⟨Nat.le_of_not_lt idle, i.isLt⟩]
    exact (congrArg (fun k => (rename (tailIndex fits) p).degreeOf k) image).le.trans
      ((degreeOf_rename_of_injective inj j).le.trans (hDegree j))

/-- The pointwise maximum bounds each part and is attained by a part. -/
theorem hostDegree : HostDegreeScheduleEq := by
  intro O shape shapes native members round
  let n := hostRounds shape shapes
  have maxDegree := foldMax (paddedDegree n shape.rounds shape.degrees round)
    (fun member => paddedDegree n member.windowLength member.degrees round) shapes
  refine ⟨maxDegree.1, maxDegree.2, ?_⟩
  intro weights data
  obtain ⟨hNative, hMembers⟩ := windowsFit shape shapes
  unfold hostPolynomial
  refine (degreeOf_add_le ..).trans (max_le ?_ ?_)
  · refine (degreeOf_sum_le ..).trans (Finset.sup_le fun claim _ => ?_)
    exact (paddedDegreeBound hNative _ _ _ (native.degreeOf_summand_le claim data) round).trans
      maxDegree.1.1
  · refine (degreeOf_sum_le ..).trans (Finset.sup_le fun member _ => ?_)
    exact (paddedDegreeBound (hMembers member) _ _ _
      ((members member).degreeOf_summand_le data) round).trans
        (maxDegree.1.2 _ (List.get_mem shapes member))

/-- The native part alone supplies a positive degree even on idle rounds. -/
theorem hostDegreePos (shape : NativeShape) (shapes : List MemberShape)
    (round : Fin (hostRounds shape shapes)) : 0 < degreeSchedule shape shapes round := by
  let n := hostRounds shape shapes
  refine lt_of_lt_of_le ?_ (foldMax (paddedDegree n shape.rounds shape.degrees round)
    (fun member => paddedDegree n member.windowLength member.degrees round) shapes).1.1
  unfold paddedDegree
  split
  · exact shape.degrees_pos _
  · exact Nat.zero_lt_one

/-- The maximum of the native degrees bounds each native round. -/
private theorem degreeLeNativeMax (shape : NativeShape) (i : Fin shape.rounds) :
    shape.degrees i ≤ nativeMaxDegree shape :=
  Finset.le_sup (f := shape.degrees) (Finset.mem_univ i)

/-- The nonempty native window has positive maximum degree. -/
theorem nativeMaxDegreePos (shape : NativeShape) : 0 < nativeMaxDegree shape :=
  lt_of_lt_of_le (shape.degrees_pos ⟨0, shape.rounds_pos⟩) (degreeLeNativeMax shape _)

/-- The prefix starts its maximum at the positive native bound. -/
theorem prefixHeadDegreePos (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ)
    (round : Fin exit) : 0 < prefixDegreeSchedule shape shapes exit round :=
  lt_of_lt_of_le (nativeMaxDegreePos shape) (foldMax (nativeMaxDegree shape)
    (fun member => if hi : round.val < member.windowLength then member.degrees ⟨round, hi⟩
      else 1) shapes).1.1

/-- Specialization cannot raise a coordinate's degree if only one variable depends on it,
and that dependence is linear. -/
private theorem specializationDegree {n m : ℕ} (p : MvPolynomial (Fin n) F128)
    (f : Fin n → MvPolynomial (Fin m) F128) (i : Fin m) (j : Fin n)
    (h : ∀ k, (f k).degreeOf i ≤ if k = j then 1 else 0) :
    (aeval f p).degreeOf i ≤ p.degreeOf j := by
  conv_lhs => rw [p.as_sum, map_sum]
  refine (degreeOf_sum_le ..).trans (Finset.sup_le fun d hd => ?_)
  rw [aeval_monomial, Finsupp.prod]
  refine (degreeOf_C_mul_le ..).trans ((degreeOf_prod_le ..).trans ?_)
  refine (Finset.sum_le_sum fun k _ =>
    (degreeOf_pow_le i (f k) (d k)).trans (Nat.mul_le_mul_left _ (h k))).trans ?_
  refine le_trans ?_ (degreeOf_le_iff.mp (le_refl (p.degreeOf j)) d hd)
  simp only [mul_ite, mul_one, mul_zero, Finset.sum_ite_eq']
  split <;> simp

/-- A member in a valid prefix retains its original cube sum. -/
theorem prefixMemberSum {memberShape : MemberShape} (exit : ℕ)
    (member : HostedMember O memberShape) (data : O.Data)
    (hWindow : memberShape.windowLength = exit) :
    cubeSum (prefixMemberPolynomial exit member data) = cubeSum (member.summand data) := by
  subst exit
  rw [prefixMemberPolynomial, dite_eq_left rfl]
  exact congrArg cubeSum (rename_id_apply _)

/-- Each member contributes at most the degree recorded for its prefix round. -/
private theorem prefixMemberDegree {memberShape : MemberShape} (exit : ℕ)
    (member : HostedMember O memberShape) (data : O.Data)
    (hWindow : memberShape.windowLength = exit) (round : Fin exit) :
    (prefixMemberPolynomial exit member data).degreeOf round ≤
      if h : round.val < memberShape.windowLength then memberShape.degrees ⟨round, h⟩ else 1 := by
  subst exit
  rw [prefixMemberPolynomial, dite_eq_left rfl, dite_eq_left round.isLt]
  change (rename id (member.summand data)).degreeOf round ≤ _
  rw [rename_id_apply]
  exact member.degreeOf_summand_le data round

/-- The native part and all members fit the prefix schedule after fixing the tail. -/
theorem prefixHeadDegree (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (hShape : PrefixShape shape shapes exit)
    (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data) (round : Fin exit) :
    (prefixHeadPolynomial native members exit weights data).degreeOf round ≤
      prefixDegreeSchedule shape shapes exit round := by
  have bounds := (foldMax (nativeMaxDegree shape)
    (fun member => if hi : round.val < member.windowLength then member.degrees ⟨round, hi⟩
      else 1) shapes).1
  unfold prefixHeadPolynomial
  refine (degreeOf_add_le ..).trans (max_le ?_ ?_)
  · refine (degreeOf_sum_le ..).trans (Finset.sup_le fun claim _ => ?_)
    refine (degreeOf_C_mul_le ..).trans ((degreeOf_sum_le ..).trans
      (Finset.sup_le fun vertex _ => ?_))
    let j : Fin shape.rounds := ⟨round, round.isLt.trans hShape.2.2.2⟩
    refine (specializationDegree _ _ round j ?_).trans
      ((native.degreeOf_summand_le claim data j).trans ((degreeLeNativeMax shape j).trans bounds.1))
    intro k
    split
    · rw [degreeOf_X]
      simp only [Fin.ext_iff, j]
      split_ifs <;> omega
    · simp
  · refine (degreeOf_sum_le ..).trans (Finset.sup_le fun member _ => ?_)
    have hMem := List.get_mem shapes member
    exact (degreeOf_C_mul_le ..).trans
      ((prefixMemberDegree exit (members member) data (hShape.2.1 _ hMem) round).trans
        (bounds.2 _ hMem))

/-- Substituting the head point preserves the maximum degree bound on native variables. -/
theorem prefixTailDegree (native : NativePart O shape) (shapes : List MemberShape) (exit : ℕ)
    (weights : Fin (shape.claimCount + shapes.length) → F128) (head : Fin exit → F128)
    (data : O.Data) (round : Fin (shape.rounds - exit)) :
    (prefixTailPolynomial native shapes exit weights head data).degreeOf round ≤
      nativeMaxDegree shape := by
  unfold prefixTailPolynomial
  refine (degreeOf_sum_le ..).trans (Finset.sup_le fun claim _ => ?_)
  let j : Fin shape.rounds := ⟨exit + round, by omega⟩
  refine (degreeOf_C_mul_le ..).trans ((specializationDegree _ _ round j ?_).trans
    ((native.degreeOf_summand_le claim data j).trans (degreeLeNativeMax shape j)))
  intro k
  split
  · simp
  · rw [degreeOf_X]
    simp only [Fin.ext_iff, j]
    split_ifs <;> omega

/-- Projecting a concatenated point recovers its prefix. -/
theorem prefixHeadPoint {rounds exit : ℕ} (fits : exit ≤ rounds) (head : Fin exit → F128)
    (tail : Fin (rounds - exit) → F128) :
    prefixHead exit (prefixPoint (rounds := rounds) exit head tail) = head := by
  funext i
  rw [prefixHead, dite_eq_left (i.isLt.trans_le fits), prefixPoint, dite_eq_left i.isLt]

/-- Evaluation commutes with substituting polynomials for variables. -/
private theorem evalSubstitution {n m : ℕ} (p : MvPolynomial (Fin n) F128)
    (f : Fin n → MvPolynomial (Fin m) F128) (x : Fin m → F128)
    (y : Fin n → F128) (hy : ∀ i, eval x (f i) = y i) :
    eval x (aeval f p) = eval y p := by
  change aeval x (aeval f p) = aeval y p
  rw [comp_aeval_apply, show (fun i => aeval x (f i)) = y from funext hy]

/-- The continuation evaluates the native sum at the concatenated point. -/
private theorem evalTail (native : NativePart O shape) (shapes : List MemberShape)
    (exit : ℕ) (weights : Fin (shape.claimCount + shapes.length) → F128)
    (data : O.Data) (head : Fin exit → F128) (tail : Fin (shape.rounds - exit) → F128) :
    eval tail (prefixTailPolynomial native shapes exit weights head data) =
      ∑ claim : Fin shape.claimCount, nativeWeight weights claim *
        eval (prefixPoint exit head tail) (native.summand claim data) := by
  simp only [prefixTailPolynomial, map_sum, map_mul, eval_C]
  refine Finset.sum_congr rfl fun claim _ => congrArg (_ * ·) (evalSubstitution _ _ _ _ ?_)
  intro i
  unfold prefixPoint
  split <;> simp

/-- The native contribution at the prefix is the cube sum of the continuation. -/
private theorem evalHead (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (weights : Fin (shape.claimCount + shapes.length) → F128)
    (data : O.Data) (head : Fin exit → F128) :
    eval head (prefixHeadPolynomial native members exit weights data) =
      cubeSum (prefixTailPolynomial native shapes exit weights head data) +
        ∑ member : Fin shapes.length, memberWeight weights member *
          eval head (prefixMemberPolynomial exit (members member) data) := by
  simp only [prefixHeadPolynomial, map_add, map_sum, map_mul, eval_C, cubeSum, evalTail]
  refine congrArg (· + _) ?_
  rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin (shape.rounds - exit) → Fin 2)))]
  refine Finset.sum_congr rfl fun claim _ => ?_
  rw [← Finset.mul_sum]
  refine congrArg (_ * ·) (Finset.sum_congr rfl fun vertex _ => evalSubstitution _ _ _ _ ?_)
  intro i
  unfold prefixPoint
  split <;> simp

/-- A pair of cube vertices determines one vertex by concatenation at the cut. -/
private def splitCube {n exit : ℕ} (fits : exit ≤ n) :
    (Fin exit → Fin 2) × (Fin (n - exit) → Fin 2) ≃ (Fin n → Fin 2) where
  toFun v i := if h : i.val < exit then v.1 ⟨i, h⟩ else v.2 ⟨i - exit, by omega⟩
  invFun v := (fun i => v ⟨i, by omega⟩, fun j => v ⟨exit + j, by omega⟩)
  left_inv v := by
    apply Prod.ext
    · funext i
      exact dite_eq_left i.isLt
    · funext j
      simp
  right_inv v := by
    funext i
    dsimp only
    split
    · rfl
    · congr 1
      exact Fin.ext (by simp only; omega)

/-- Summing over the prefix and then the tail enumerates the whole Boolean cube. -/
private theorem cubeSumSplit {n exit : ℕ} (fits : exit ≤ n) (p : MvPolynomial (Fin n) F128) :
    (∑ h : Fin exit → Fin 2, ∑ t : Fin (n - exit) → Fin 2,
      eval (prefixPoint exit (![0, 1] ∘ h) (![0, 1] ∘ t)) p) = cubeSum p := by
  rw [cubeSum, ← (splitCube fits).sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun h _ => Finset.sum_congr rfl fun t _ => ?_
  refine congrArg (fun point => eval point p) ?_
  funext i
  simp only [prefixPoint, splitCube, Equiv.coe_fn_mk, Function.comp_apply]
  split <;> rfl

/-- Sum the native continuation and the member values separately over all prefix vertices. -/
theorem prefixSum : PrefixSumIdentity := by
  intro O shape shapes native members exit fits weights data
  refine ⟨?_, fun head => ⟨evalHead native members exit weights data head,
    evalTail native shapes exit weights data head⟩⟩
  unfold cubeSum
  simp only [evalHead, cubeSum, evalTail, Finset.sum_add_distrib]
  refine congrArg₂ (· + ·) ?_ ?_
  · simp_rw [Finset.sum_comm (s := (Finset.univ : Finset (Fin (shape.rounds - exit) → Fin 2)))
      (t := (Finset.univ : Finset (Fin shape.claimCount)))]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun claim _ => ?_
    simp_rw [← Finset.mul_sum]
    exact congrArg (_ * ·) (cubeSumSplit fits _)
  · rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => (Finset.mul_sum ..).symm

end BinaryJoltQed.Piop.Hosted
