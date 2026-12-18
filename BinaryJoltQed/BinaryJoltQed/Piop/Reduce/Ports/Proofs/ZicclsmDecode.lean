import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements

/-!
# Recovering record checks from parameter draws

Each occupied family has an independent interval of draws. The intervals of its
mirror and padding weights are disjoint even when single-bit chunks omit the
mirror. The resulting choice of coefficients lets the parameter language test
the four decoding equations at the actual upstream points. A table with no
decoding then supplies a nonzero polynomial in the address or router draws.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript Hosted

section Digits

variable {n : ℕ} (m : Fin n → Bool)

/-- The last coefficient of each digit is the padding weight. -/
private theorem padding_lt (i : Fin n) :
    chunkStart m i + (m i).toNat < mirrorDrawCount m := by
  let s := Finset.univ.filter fun j : Fin n => j < i
  have h := Finset.sum_le_sum_of_subset (f := fun j => 1 + (m j).toNat)
    (Finset.subset_univ (insert i s))
  rw [Finset.sum_insert (by simp [s])] at h
  change 1 + (m i).toNat + chunkStart m i ≤ mirrorDrawCount m at h
  omega

private theorem padding_before {i j : Fin n} (lt : i < j) :
    chunkStart m i + (m i).toNat < chunkStart m j := by
  let s := fun k => Finset.univ.filter fun l : Fin n => l < k
  have sub : insert i (s i) ⊆ s j := by
    intro k hk
    rcases Finset.mem_insert.mp hk with rfl | hk
    · simp [s, lt]
    · exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, lt_trans (Finset.mem_filter.mp hk).2 lt⟩
  have h := Finset.sum_le_sum_of_subset (f := fun k => 1 + (m k).toNat) sub
  rw [Finset.sum_insert (by simp [s])] at h
  change 1 + (m i).toNat + chunkStart m i ≤ chunkStart m j at h
  omega

private def digitIndex : {i // m i = true} ⊕ Fin n → ℕ
  | .inl i => chunkStart m i
  | .inr i => chunkStart m i + (m i).toNat

private theorem digitIndex_injective : Function.Injective (digitIndex m) := by
  have same (i j : Fin n) (a b : ℕ) (ha : a ≤ (m i).toNat) (hb : b ≤ (m j).toNat)
      (eq : chunkStart m i + a = chunkStart m j + b) : i = j := by
    rcases lt_trichotomy i j with lt | rfl | gt
    · have := padding_before m lt
      omega
    · rfl
    · have := padding_before m gt
      omega
  have ne (i : {k // m k = true}) (j : Fin n) :
      chunkStart m i.val ≠ chunkStart m j + (m j).toNat := by
    intro eq
    have id := same i.val j 0 _ (Nat.zero_le _) le_rfl eq
    rw [← id, i.property, Bool.toNat_true] at eq
    omega
  rintro (i | i) (j | j) eq
  · exact congrArg Sum.inl (Subtype.ext (same i j 0 0 (Nat.zero_le _) (Nat.zero_le _) eq))
  · exact (ne i j eq).elim
  · exact (ne j i eq.symm).elim
  · exact congrArg Sum.inr (same i j _ _ le_rfl le_rfl eq)

private theorem digit_weights (mirror : {i // m i = true} → F128) (padding : Fin n → F128) :
    ∃ v : ℕ → F128, (∀ i, v (chunkStart m i.val) = mirror i) ∧
      ∀ i, v (chunkStart m i + (m i).toNat) = padding i := by
  let values := Sum.elim mirror padding
  exact ⟨Function.extend (digitIndex m) values 0,
    fun i => (digitIndex_injective m).extend_apply values 0 (.inl i),
    fun i => (digitIndex_injective m).extend_apply values 0 (.inr i)⟩

end Digits

variable {g : PortGeometry} {f : StraddleFamily}

private theorem family_span (occ : f ∈ occupiedFamilies g) :
    g.familyOffset f + g.familyDrawCount f ≤ parameterCount g := by
  cases f <;> cases h : g.occupied .load <;> cases k : g.occupied .store <;>
    simp [PortGeometry.familyOffset, parameterCount, occupiedFamilies, h, k,
      StraddleFamily.load, StraddleFamily.store] at occ ⊢

private theorem family_slice (occ : f ∈ occupiedFamilies g) (v : ℕ → F128) :
    ∃ d : ParameterDraws g, ∀ i < g.familyDrawCount f, drawAt d (g.familyOffset f + i) = v i := by
  refine ⟨fun j => v (j.val - g.familyOffset f), fun i hi => ?_⟩
  have inside := Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi _) (family_span occ)
  simp [drawAt, inside]

private def put (n : ℕ) (front : ℕ → F128) (rest : ℕ → F128) (i : ℕ) : F128 :=
  if i < n then front i else rest (i - n)

private theorem put_left {n i : ℕ} (front rest : ℕ → F128) (lt : i < n) :
    put n front rest i = front i := ite_eq_left lt

private theorem put_right (n : ℕ) (front rest : ℕ → F128) (i : ℕ) :
    put n front rest (n + i) = rest i := by simp [put]

private theorem put_last (n : ℕ) (front rest : ℕ → F128) :
    put n front rest n = rest 0 := by simp [put]

private def expand {n : ℕ} (v : Fin n → F128) (i : ℕ) : F128 :=
  if h : i < n then v ⟨i, h⟩ else 0

/-- A family can choose every coefficient and point independently. Only a
writer has a protection coefficient. -/
theorem exists_familyParameters (occ : f ∈ occupiedFamilies g) (p : FamilyParameters g f)
    (μ : F128) : ∃ d : ParameterDraws g, familyParameters g d f =
      {p with protectionWeight := if g.protects f then some μ else none} := by
  obtain ⟨c, cm, cp⟩ := digit_weights _ p.cycleMirror p.cyclePadding
  obtain ⟨b, bm, bp⟩ := digit_weights _ p.baseMirror p.basePadding
  let v := put (f.flagCount - 1) (expand p.groupFold) <|
    put (g.cycleDrawCount f) c <|
    put (g.protects f).toNat (fun _ => μ) <|
    put (g.recordBits f) (expand p.recordPoint) <|
    put 1 (fun _ => p.boundWeight) b
  obtain ⟨d, hd⟩ := family_slice occ v
  refine ⟨d, ?_⟩
  unfold familyParameters
  congr 1
  · funext i
    rw [hd]
    · simp [v, put_left _ _ i.isLt, expand]
    · unfold PortGeometry.familyDrawCount PortGeometry.baseMirrorStart
        PortGeometry.recordPointStart PortGeometry.protectionStart
      omega
  · funext i
    have lt : chunkStart (g.shape f).cycleMirrored i.val < g.cycleDrawCount f :=
      lt_of_le_of_lt (Nat.le_add_right _ _) (padding_lt _ _)
    rw [Nat.add_assoc, hd]
    · simp only [v, put_right, put_left _ _ lt, cm]
    unfold PortGeometry.familyDrawCount PortGeometry.baseMirrorStart
      PortGeometry.recordPointStart PortGeometry.protectionStart
    omega
  · funext i
    have lt := padding_lt (g.shape f).cycleMirrored i
    change _ < g.cycleDrawCount f at lt
    rw [Nat.add_assoc, Nat.add_assoc, hd]
    · simp only [v, put_right, put_left _ _ lt, cp]
    unfold PortGeometry.familyDrawCount PortGeometry.baseMirrorStart
      PortGeometry.recordPointStart PortGeometry.protectionStart
    omega
  · split
    · rename_i enabled
      rw [hd]
      · simp [v, PortGeometry.protectionStart, put_right, enabled, put]
      · unfold PortGeometry.familyDrawCount PortGeometry.baseMirrorStart
          PortGeometry.recordPointStart
        omega
    · rfl
  · funext i
    rw [Nat.add_assoc, hd]
    · simp only [v, PortGeometry.recordPointStart, PortGeometry.protectionStart,
        Nat.add_assoc, put_right, put_left _ _ i.isLt]
      simp [expand]
    · unfold PortGeometry.familyDrawCount PortGeometry.baseMirrorStart
      omega
  · rw [Nat.add_assoc, hd]
    · simp only [v, PortGeometry.recordPointStart, PortGeometry.protectionStart,
        Nat.add_assoc, put_right, put_last]
      rfl
    · unfold PortGeometry.familyDrawCount PortGeometry.baseMirrorStart
      omega
  · funext i
    have lt : chunkStart (g.shape f).baseMirrored i.val < g.baseDrawCount f :=
      lt_of_le_of_lt (Nat.le_add_right _ _) (padding_lt _ _)
    rw [Nat.add_assoc, hd]
    · simp only [v, PortGeometry.baseMirrorStart, PortGeometry.recordPointStart,
        PortGeometry.protectionStart, Nat.add_assoc, put_right, bm]
    · unfold PortGeometry.familyDrawCount
      omega
  · funext i
    have lt := padding_lt (g.shape f).baseMirrored i
    change _ < g.baseDrawCount f at lt
    rw [Nat.add_assoc, Nat.add_assoc, hd]
    · simp only [v, PortGeometry.baseMirrorStart, PortGeometry.recordPointStart,
        PortGeometry.protectionStart, Nat.add_assoc, put_right, bp]
    · unfold PortGeometry.familyDrawCount
      omega

variable {O : OracleBundle} {view : O.Data → PortTables g} {data : O.Data} {u : PortInput g}

open private Parameters.unnumber from BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

/-- Each target in the family list equals its cube sum for all choices of its
own parameters, independently of the other families' draws. -/
theorem parameter_family_checks (occ : f ∈ occupiedFamilies g)
    (valid : (u, data) ∈ parameterInputLanguage g (pointerReads g) view)
    (p : FamilyParameters g f) (μ : F128) :
    ∀ c ∈ familyMemberClaims g f (pointerReads g f) view u
        {p with protectionWeight := if g.protects f then some μ else none},
      c.2 = cubeSum (c.1.summand data) := by
  obtain ⟨d, hd⟩ := exists_familyParameters occ p μ
  rw [← hd]
  have out : ∀ c ∈ portMemberClaims g (pointerReads g) view u d,
      c.target = cubeSum (c.member.summand data) := valid d
  simp only [portMemberClaims, List.forall_mem_flatMap, List.forall_mem_map] at out
  exact (Parameters.unnumber _ (fun c : PortMember O g f × F128 =>
    c.2 = cubeSum (c.1.summand data))).mp (out f occ)

/-- The router and memory targets do not depend on the late parameters. -/
theorem parameter_upstream_checks (occ : f ∈ occupiedFamilies g)
    (valid : (u, data) ∈ parameterInputLanguage g (pointerReads g) view) :
    let r := pointerReads g f
    let a := u.family f
    a.linkWeight = cubeSum ((linkWeightsMember g f r view u).summand data) ∧
    a.linkCount = cubeSum ((linkCountMember g f r view u).summand data) ∧
    a.linkValue = cubeSum ((linkTableMember g f r view u).summand data) ∧
    a.readTarget = cubeSum ((portTableMember g f view u).summand data) ∧
    a.accessClaim = cubeSum ((portAccessMember g f r view u).summand data) := by
  have h := parameter_family_checks occ valid (familyParameters g 0 f) 0
  simp only [familyMemberClaims, List.forall_mem_append, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at h
  obtain ⟨⟨⟨w, c, v, _, _, t, a⟩, _⟩, _⟩ := h
  exact ⟨w, c, v, t, a⟩

/-- The store's protection coefficient is independent of its other parameters. -/
theorem parameter_store_checks (occ : StraddleFamily.store ∈ occupiedFamilies g)
    (valid : (u, data) ∈ parameterInputLanguage g (pointerReads g) view)
    (p : FamilyParameters g .store) :
    ∀ μ, portWriteTarget (u.family .store).writeClaims (some μ) =
      cubeSum ((portWriteMember g (pointerReads g .store) view u
        {p with protectionWeight := some μ}).summand data) := by
  intro μ
  have h := parameter_family_checks occ valid p μ
  simp only [familyMemberClaims, writeMemberClaims, List.forall_mem_append, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at h
  exact h.1.2

/-- These four equations use just the family record point and the two
shared pointer points from upstream. -/
def DecodingChecks (view : O.Data → PortTables g) (data : O.Data) (f : StraddleFamily)
    (u : PortInput g) : Prop :=
  ∀ p : FamilyParameters g f,
    cubeSum ((groupFlagsMember g f view u p).summand data) = 0 ∧
    cubeSum ((oneHotMember g f (pointerReads g f) view u p).summand data) = 0 ∧
    cubeSum ((portOneHotMember g f (pointerReads g f) view u p).summand data) = 0 ∧
    cubeSum ((portBoundsMember g f (pointerReads g f) view p).summand data) = 0

/-- At the sampled upstream points the verifier can recover all coefficient
identities of the decoding checks. -/
theorem parameter_decoding_checks (occ : f ∈ occupiedFamilies g)
    (valid : (u, data) ∈ parameterInputLanguage g (pointerReads g) view) :
    DecodingChecks view data f u := by
  intro p
  have h := parameter_family_checks occ valid p 0
  simp only [familyMemberClaims, List.forall_mem_append, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true] at h
  obtain ⟨⟨⟨_, _, _, cycle, group, _, _⟩, _⟩, bounds, base⟩ := h
  exact ⟨group.symm, cycle.symm, base.symm, bounds.symm⟩

open private sum_group sum_cycle sum_base from BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks

/-- All other upstream claims can vary freely between the individual tests. -/
theorem DecodingChecks.congr {v : PortInput g} (checks : DecodingChecks view data f u)
    (point : (u.family f).linkPoint = (v.family f).linkPoint)
    (link : u.shared.link = v.shared.link) (address : u.shared.address = v.shared.address) :
    DecodingChecks view data f v := by
  simpa only [DecodingChecks, sum_group, sum_cycle, sum_base, point, link, address] using checks

/-- Varying the three upstream points suffices to obtain a decoding. -/
theorem table_decodes_of_parameterInputs (occ : f ∈ occupiedFamilies g)
    (valid : ∀ point link address, ∃ u : PortInput g,
      (u.family f).linkPoint = point ∧ u.shared.link = link ∧ u.shared.address = address ∧
        (u, data) ∈ parameterInputLanguage g (pointerReads g) view) :
    ∃ d, TableDecodes (pointerReads g f) (view data f) d := by
  apply (records_decode_iff g f view data).mp
  intro v
  obtain ⟨u, point, link, address, valid⟩ :=
    valid (v.family f).linkPoint v.shared.link v.shared.address
  exact (parameter_decoding_checks occ valid).congr point link address

open MvPolynomial Protocol
open private certificate needsMirror groupTerm from BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks
open private chunkPoly chunk_degree direct_eval digit_point_eq from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.MirrorDigits

private theorem renamed_degree {σ τ : Type} {k : σ → τ} (inj : Function.Injective k)
    (q : MvPolynomial σ F128) (d : τ → ℕ)
    (h : ∀ i, q.degreeOf i ≤ d (k i)) (j : τ) :
    (rename k q).degreeOf j ≤ d j := by
  classical
  by_cases hz : (rename k q).degreeOf j = 0
  · exact hz.le.trans (Nat.zero_le _)
  obtain ⟨i, _, rfl⟩ := mem_vars_rename k q (mem_vars_iff_degreeOf_ne_zero.mpr hz)
  rw [degreeOf_rename_of_injective inj]
  exact h i

private theorem certificate_poly {n : ℕ} (a : Fin (pointerWidth n) → Bool) (selector : F128)
    (w : {i // needsMirror n i = true} → F128) (b : Fin (pointerChunks n) → F128) :
    ∃ q : MvPolynomial (Fin n) F128, (∀ i, q.degreeOf i ≤ 2) ∧
      ∀ x, eval x q = certificate a selector x w b := by
  let e := fun i : Fin (pointerChunks n) => (chunkPoly (a ∘ digitCell i)).toEvalsZeroOne
  let pad := (∑ i, b i * (paddingRead i).apply a) * (1 + selector)
  refine ⟨(∑ i ∈ certifiedChunks (needsMirror n), C (certifiedWeight w i) *
    rename (bitCell i) (OneHotMirror.mirrorResidual (e i))) + C pad, ?_, ?_⟩
  · intro j
    refine (degreeOf_add_le _ _ _).trans (max_le
      ((degreeOf_sum_le _ _ _).trans (Finset.sup_le fun i _ =>
        (degreeOf_C_mul_le _ _ _).trans ?_)) (by simp))
    have inj : Function.Injective (bitCell i) := fun _ _ he =>
      Fin.ext (Nat.add_left_cancel (congrArg Fin.val he))
    exact renamed_degree inj _ (fun _ => 2) (OneHotMirror.degreeOf_mirrorResidual_le _) j
  intro x
  simp only [certificate, map_add, map_sum, map_mul, eval_C, eval_rename]
  refine congrArg (· + pad) (Finset.sum_congr rfl fun i _ => congrArg (_ * ·) ?_)
  let r := chunkPoly (a ∘ digitCell i)
  have hMLE : r = MLE (e i) :=
    eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq (e i) _ (chunk_degree _) (fun _ => rfl)
  have flip (y : Fin (digitWidth n i) → F128) :
      eval y (OneHotMirror.flip r) = eval (fun j => 1 + y j) r := by
    change aeval y (bind₁ (fun j => 1 + X j) r) = _
    rw [aeval_bind₁]
    simp only [map_add, map_one, aeval_X, aeval_eq_eval]
  rw [OneHotMirror.mirrorResidual, ← hMLE, map_sub, map_mul, flip, CharTwo.sub_eq_add,
    direct_eval, direct_eval, Protocol.mirrorTarget_eq_eval_target, digit_point_eq,
    digit_point_eq]
  rfl


private theorem weighted_poly {n k l : ℕ} (index : Fin k ↪ Fin n)
    (val : Vertex k → (Fin l → F128) → F128)
    (rep : ∀ s, ∃ q : MvPolynomial (Fin l) F128,
      (∀ i, q.degreeOf i ≤ 2) ∧ ∀ x, eval x q = val s x) :
    ∃ p : MvPolynomial (Fin n ⊕ Fin l) F128,
      (∀ i, p.degreeOf (.inr i) ≤ 2) ∧
      (∑ i, p.degreeOf (.inl i)) ≤ k ∧
      ∀ r x, eval (Sum.elim r x) p =
        ∑ s, equalityWeight (r ∘ index) (vertexPoint s) * val s x := by
  classical
  choose q deg hq using rep
  let slots := Finset.univ.image index
  let left : Fin n ⊕ Fin l → ℕ := Sum.elim (fun i => if i ∈ slots then 1 else 0) (fun _ => 0)
  let right : Fin n ⊕ Fin l → ℕ := Sum.elim (fun _ => 0) (fun _ => 2)
  let p := ∑ s : Vertex k,
    rename (Sum.inl ∘ index) (equalityPolynomial (vertexPoint s)) * rename Sum.inr (q s)
  have degp (j : Fin n ⊕ Fin l) : p.degreeOf j ≤ left j + right j := by
    refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun s _ =>
      (degreeOf_mul_le _ _ _).trans (Nat.add_le_add ?_ ?_))
    · refine renamed_degree (Sum.inl_injective.comp index.injective) _ left (fun i => ?_) _
      simp only [Function.comp_apply, left, Sum.elim_inl, equality_eq]
      rw [ite_eq_left (Finset.mem_image_of_mem _ (Finset.mem_univ i))]
      exact eqPolynomial_degreeOf _ _
    · exact renamed_degree Sum.inr_injective _ right (deg s) _
  refine ⟨p, fun i => degp (.inr i), ?_, ?_⟩
  · apply (Finset.sum_le_sum fun i _ => degp (.inl i)).trans
    simpa [left, right, ← Finset.sum_filter] using
      (show slots.card ≤ k from Finset.card_image_le.trans (by simp))
  intro r x
  simp only [p, map_sum, map_mul, eval_rename, eval_equality]
  refine Finset.sum_congr rfl fun s _ => congrArg₂ (· * ·) ?_ (hq s x)
  change equalityWeight _ (r ∘ index) = _
  simp [equalityWeight, Protocol.eq, add_right_comm]


/-- If the table has no decoding, one nonzero residual already witnesses the
failure upstream of the parameters. The address check is quadratic. The joint
link check is quadratic in each cycle variable and multilinear in just this
family's record coordinates. -/
theorem failed_decoding_residual {n : ℕ} (index : Fin (g.recordBits f) ↪ Fin n)
    (bad : ¬ ∃ d, TableDecodes (pointerReads g f) (view data f) d) :
    (∃ p : MvPolynomial (Fin g.logRamWords) F128, p ≠ 0 ∧ (∀ i, p.degreeOf i ≤ 2) ∧
      ∀ u, DecodingChecks view data f u → eval u.shared.address p = 0) ∨
    (∃ p : MvPolynomial (Fin n ⊕ Fin g.logCycles) F128, p ≠ 0 ∧
      (∀ i, p.degreeOf (.inr i) ≤ 2) ∧ (∑ i, p.degreeOf (.inl i)) ≤ g.recordBits f ∧
      ∀ u r, (u.family f).linkPoint = r ∘ index → DecodingChecks view data f u →
        eval (Sum.elim r u.shared.link) p = 0) := by
  classical
  by_contra fail
  apply bad
  apply (records_decode_iff g f view data).mp
  intro u a
  have addr (p : MvPolynomial (Fin g.logRamWords) F128) (deg : ∀ i, p.degreeOf i ≤ 2)
      (van : ∀ v, DecodingChecks view data f v → eval v.shared.address p = 0) :
      p = 0 := by
    by_contra ne
    exact fail (.inl ⟨p, ne, deg, van⟩)
  have joint (val : Vertex (g.recordBits f) → (Fin g.logCycles → F128) → F128)
      (rep : ∀ s, ∃ q : MvPolynomial (Fin g.logCycles) F128,
        (∀ i, q.degreeOf i ≤ 2) ∧ ∀ x, eval x q = val s x)
      (van : ∀ v, DecodingChecks view data f v →
        ∑ s, equalityWeight (v.family f).linkPoint (vertexPoint s) * val s v.shared.link = 0) :
      ∑ s, equalityWeight (u.family f).linkPoint (vertexPoint s) * val s u.shared.link = 0 := by
    obtain ⟨p, deg, total, hp⟩ := weighted_poly index val rep
    have hz : p = 0 := by
      by_contra ne
      refine fail (.inr ⟨p, ne, deg, total, fun v r hr hv => ?_⟩)
      rw [hp, ← hr]
      exact van v hv
    have he := hp (Function.extend index (u.family f).linkPoint 0) u.shared.link
    rw [Function.extend_comp index.injective, hz, map_zero] at he
    exact he.symm
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [sum_group]
    exact joint (fun s _ => ∑ j, groupWeight g f a j * groupTerm (g := g) (view data f s) j)
      (fun s => ⟨C _, fun _ => by rw [degreeOf_C]; decide, fun _ => eval_C _⟩)
      (fun v hv => by simpa only [sum_group] using (hv a).1)
  · rw [sum_cycle]
    exact joint (fun s x => certificate (view data f s).cycleAux (view data f s).selectorSum
        x a.cycleMirror a.cyclePadding)
      (fun _ => certificate_poly _ _ _ _)
      (fun v hv => by simpa only [sum_cycle] using (hv a).2.1)
  · rw [sum_base]
    choose q deg hq using fun s => certificate_poly (view data f s).baseAux
      (view data f s).selectorSum a.baseMirror a.basePadding
    let p := ∑ s, C (equalityWeight a.recordPoint (vertexPoint s)) * q s
    have hp (x) : eval x p = ∑ s, equalityWeight a.recordPoint (vertexPoint s) *
        certificate (view data f s).baseAux (view data f s).selectorSum
          x a.baseMirror a.basePadding := by
      simp only [p, map_sum, map_mul, eval_C, hq]
    have hz : p = 0 := by
      refine addr p (fun i => (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun s _ =>
        (degreeOf_C_mul_le _ _ _).trans (deg s i))) ?_
      intro v hv
      rw [hp]
      simpa only [sum_base] using (hv a).2.2.1
    rw [← hp, hz, map_zero]
  · let b := cubeSum ((portBoundsMember g f (pointerReads g f) view a).summand data)
    have hz : C b = (0 : MvPolynomial (Fin g.logRamWords) F128) :=
      addr (C b) (fun _ => by simp) (fun v hv => by rw [eval_C]; exact (hv a).2.2.2)
    exact C_injective (R := F128) (σ := Fin g.logRamWords) (hz.trans (map_zero _).symm)

end BinaryJoltQed.Piop.Reduce.Ports
