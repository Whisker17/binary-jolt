import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns
import VCVio.OracleComp.Constructions.SampleableType.SchwartzZippel
import ArkLib.Interactive.Choreo.Knowledge
import ArkLib.Interactive.Choreo.Completeness

/-!
# The parameter draw

For a false input, choose a member that fails at some draw. Its discrepancy is a
nonzero polynomial of degree at most the number of record coordinates plus one. The
ledger charges at least this much for the family, even with empty mirror groups.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Interaction OracleComp Verifier.Transcript MvPolynomial
open scoped ENNReal

/-- Transport completeness along the branch chosen for a protocol specification. -/
private lemma completeCast {A B : Type} {O : OracleBundle} {p q : OracleProtocolSpec}
    (hp : p = q) {s : Choreo.OracleScript A O B O q Unit Unit}
    {i : Set ((A × O.Data) × Unit)} {o : Set ((B × O.Data) × Unit)}
    (hs : Choreo.PerfectlyComplete s i o) :
    Choreo.PerfectlyComplete
      (Eq.mpr (congrArg (fun r => Choreo.OracleScript A O B O r Unit Unit) hp) s) i o := by
  subst q
  exact hs

/-- Honest draws specialize the universally quantified input claims. -/
theorem deriveComplete : ParameterComplete := by
  intro O geometry reads view oracle
  apply Choreo.PerfectlyComplete.completeness _ oracle
  unfold parameterProtocol
  split
  · rename_i h
    apply completeCast (p := parameterProtocolSpec geometry) (q := OracleProtocolSpec.done)
      (by simp [parameterProtocolSpec, h])
    rintro ⟨input, data⟩ w hInput obs hObs
    simp only [Choreo.jointRun, Choreo.withInputOracles, Choreo.jointRunAux_finish,
      support_pure, Set.mem_singleton_iff] at hObs
    subst obs
    exact ⟨rfl, hInput _⟩
  · rename_i h
    apply completeCast (p := parameterProtocolSpec geometry)
      (q := OracleProtocolSpec.challenge (ParameterDraws geometry) OracleProtocolSpec.done)
      (by simp [parameterProtocolSpec, h])
    rintro ⟨input, data⟩ w hInput obs hObs
    simp only [Choreo.jointRun, Choreo.withInputOracles, Choreo.jointRunAux_challenge,
      Choreo.jointRunAux_finish, pure_bind, simulateQ_pure, support_bind, support_pure,
      Set.mem_iUnion, Set.mem_singleton_iff, exists_prop,
      Choreo.VerifierComp.eval_monadPure] at hObs
    obtain ⟨draw, -, rfl⟩ := hObs
    exact ⟨rfl, hInput draw⟩

/-- With the tables attached as oracles the auxiliary witness is trivial. -/
theorem deriveKnowledge (hs : ParameterRoundByRoundSound) : ParameterKnowledgeSound :=
  fun geometry reads view => Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing (hs geometry reads view)

namespace Parameters

variable {g : PortGeometry} {f : StraddleFamily} {O : OracleBundle}

/-- A field-valued function of the draws represented by a polynomial of bounded degree. -/
private def Bounded (d : ℕ) (v : ParameterDraws g → F128) : Prop :=
  ∃ p : MvPolynomial (Fin (parameterCount g)) F128, p.totalDegree ≤ d ∧ ∀ x, eval x p = v x

variable {d e : ℕ} {u v : ParameterDraws g → F128}

/-- A fixed value costs no degree. -/
private lemma fixed (c : F128) : Bounded (g := g) d (fun _ => c) :=
  ⟨C c, by simp, fun _ => eval_C _⟩

/-- Increasing the degree budget preserves the representation. -/
private lemma Bounded.weaken (hu : Bounded d u) (h : d ≤ e) : Bounded e u := by
  obtain ⟨p, hp, he⟩ := hu
  exact ⟨p, hp.trans h, he⟩

/-- Sums preserve a common degree bound. -/
private lemma Bounded.add (hu : Bounded d u) (hv : Bounded d v) :
    Bounded d (fun x => u x + v x) := by
  obtain ⟨p, hp, he⟩ := hu
  obtain ⟨q, hq, hf⟩ := hv
  exact ⟨p + q, (totalDegree_add ..).trans (max_le hp hq), fun x => by simp [he, hf]⟩

/-- Products add the budgets of their factors. -/
private lemma Bounded.mul (hu : Bounded d u) (hv : Bounded e v) :
    Bounded (d + e) (fun x => u x * v x) := by
  obtain ⟨p, hp, he⟩ := hu
  obtain ⟨q, hq, hf⟩ := hv
  exact ⟨p * q, (totalDegree_mul ..).trans (Nat.add_le_add hp hq), fun x => by simp [he, hf]⟩

/-- A constant factor leaves the degree budget unchanged. -/
private lemma Bounded.scale (c : F128) (hv : Bounded d v) :
    Bounded d (fun x => c * v x) := by
  simpa using (fixed (d := 0) c).mul hv

/-- A constant right factor leaves the degree budget unchanged. -/
private lemma Bounded.scaleRight (hu : Bounded d u) (c : F128) :
    Bounded d (fun x => u x * c) :=
  hu.mul (fixed (d := 0) c)

/-- Summing any number of equations preserves their common degree budget. -/
private lemma sum {ι : Type} {s : Finset ι} {a : ParameterDraws g → ι → F128}
    (h : ∀ i, Bounded d (fun x => a x i)) :
    Bounded d (fun x => ∑ i ∈ s, a x i) := by
  choose p hp he using h
  exact ⟨∑ i ∈ s, p i, totalDegree_finsetSum_le fun i _ => hp i, fun x => by simp [he]⟩

/-- Every draw coordinate is linear, including the zero fallback outside the schedule. -/
private lemma coord (i : ℕ) : Bounded (g := g) 1 (fun x => drawAt x i) := by
  unfold drawAt
  split
  · rename_i hi
    exact ⟨X ⟨i, hi⟩, by simp, fun _ => eval_X _⟩
  · exact fixed 0

/-- One linear factor for each coordinate gives degree at most the dimension. -/
private lemma prod {n : ℕ} {a : ParameterDraws g → Fin n → F128}
    (h : ∀ i, Bounded 1 (fun x => a x i)) :
    Bounded n (fun x => ∏ i, a x i) := by
  choose p hp he using h
  refine ⟨∏ i, p i, (totalDegree_finsetProd ..).trans ?_, fun x => by simp [he]⟩
  simpa using Finset.sum_le_sum (s := Finset.univ) (fun i _ => hp i)

/-- A group coefficient is a fixed projection of the challenge vector. -/
private lemma group (flag : Fin f.flagCount) :
    Bounded (g := g) 1
      (fun x => groupWeight g f (familyParameters g x f) flag) := by
  unfold groupWeight
  split
  · exact coord _
  · exact fixed 0

/-- Extending mirror coefficients by zero preserves linearity. -/
private lemma certified {n : ℕ} {m : Fin n → Bool}
    {a : ParameterDraws g → {i // m i = true} → F128}
    (h : ∀ i, Bounded 1 (fun x => a x i)) (i : Fin n) :
    Bounded 1 (fun x => certifiedWeight (a x) i) := by
  unfold certifiedWeight
  split
  · exact h _
  · exact fixed 0

/-- The sampled equality polynomial uses each record coordinate once. -/
private lemma recordPoint (y : Fin (g.recordBits f) → F128) :
    Bounded (g := g) (g.recordBits f) (fun x =>
      eval y (equalityPolynomial (familyParameters g x f).recordPoint)) := by
  simp only [equalityPolynomial, Protocol.eq, map_prod, map_add, map_one, eval_C, eval_X]
  exact prod fun _ => ((fixed 1).add (coord _)).add (fixed _)

variable (g f) (reads : PointerReads g f) (view : O.Data → PortTables g)
  (input : PortInput g) (data : O.Data)

/-- The group-flags check is linear in the late folds. -/
private lemma flags :
    Bounded (g := g) 1 (fun x =>
      Hosted.cubeSum ((groupFlagsMember g f view input (familyParameters g x f)).raw data)) := by
  dsimp only [groupFlagsMember, columnMember, Hosted.cubeSum]
  simp only [formulaPolynomial, map_sum,
    map_mul, aeval_C, algebraMap_eq, public_subst, readVariable, aeval_X, Sum.elim_inl]
  simp only [eval_C]
  iterate 3 (apply sum; intro)
  exact (((group _).scaleRight _).scaleRight _).scaleRight _

/-- The bound check multiplies one linear coefficient by the sampled record equality. -/
private lemma bounds :
    Bounded (g := g) (g.recordBits f + 1) (fun x =>
      Hosted.cubeSum ((portBoundsMember g f reads view (familyParameters g x f)).raw data)) := by
  dsimp only [portBoundsMember, columnMember, Hosted.cubeSum]
  simp only [formulaPolynomial, map_sum,
    map_mul, aeval_C, algebraMap_eq, public_subst, readVariable, aeval_X, Sum.elim_inl]
  simp only [eval_C]
  rw [Nat.add_comm]
  iterate 3 (apply sum; intro)
  exact (((coord _).mul (recordPoint _)).scaleRight _).scaleRight _

/-- Interpolating records preserves the degree in parameters of each slot. -/
private lemma interpolate {n : ℕ} (y : Fin n → F128)
    {a : ParameterDraws g → Vertex n → F128} (ha : ∀ i, Bounded d (fun x => a x i)) :
    Bounded d (fun x => eval y (recordColumn (a x))) := by
  simp only [recordColumn, tableExtension, map_sum, map_mul, eval_C]
  apply sum
  intro i
  exact (ha i).scaleRight _

/-- The cycle mirror and padding weights enter jointly linearly. -/
private lemma oneHot :
    Bounded (g := g) 1 (fun x =>
      Hosted.cubeSum ((oneHotMember g f reads view input (familyParameters g x f)).raw data)) := by
  dsimp only [oneHotMember, columnMember, Hosted.cubeSum]
  simp only [formulaPolynomial, mirrorFormula, map_sum, map_mul, map_add, aeval_C,
    algebraMap_eq, public_subst, readVariable, aeval_X, Sum.elim_inl, eval_C]
  apply sum
  intro vertex
  apply Bounded.scale
  refine Bounded.add (Bounded.add (Bounded.add ?_ ?_) ?_) ?_
  · apply sum
    intro i
    apply Bounded.scaleRight
    apply Bounded.scaleRight
    apply certified
    exact fun _ => coord _
  · apply sum
    intro i
    apply Bounded.scaleRight
    apply certified
    exact fun _ => coord _
  · apply interpolate
    intro slot
    apply sum
    exact fun _ => (coord _).scaleRight _
  · apply sum
    intro flag
    apply Bounded.scaleRight
    apply interpolate
    intro slot
    apply sum
    exact fun _ => (coord _).scaleRight _

/-- The base certificate multiplies its linear folds by the sampled equality. -/
private lemma baseOneHot :
    Bounded (g := g) (g.recordBits f + 1) (fun x =>
      Hosted.cubeSum ((portOneHotMember g f reads view input (familyParameters g x f)).raw data)) := by
  dsimp only [portOneHotMember, columnMember, Hosted.cubeSum]
  simp only [formulaPolynomial, mirrorFormula, map_sum, map_mul, map_add, aeval_C,
    algebraMap_eq, public_subst, readVariable, aeval_X, Sum.elim_inl, eval_C]
  apply sum
  intro vertex
  refine Bounded.mul (recordPoint _) ?_
  refine Bounded.add (Bounded.add (Bounded.add ?_ ?_) ?_) ?_
  · apply sum
    intro i
    apply Bounded.scaleRight
    apply Bounded.scaleRight
    apply certified
    exact fun _ => coord _
  · apply sum
    intro i
    apply Bounded.scaleRight
    apply certified
    exact fun _ => coord _
  · apply interpolate
    intro slot
    apply sum
    exact fun _ => (coord _).scaleRight _
  · apply sum
    intro flag
    apply Bounded.scaleRight
    apply interpolate
    intro slot
    apply sum
    exact fun _ => (coord _).scaleRight _

/-- Only the protection weight depends on the late draw in the write summand. -/
private lemma write (r : PointerReads g .store) :
    Bounded (g := g) 1 (fun x =>
      Hosted.cubeSum ((portWriteMember g r view input (familyParameters g x .store)).raw data)) := by
  dsimp only [portWriteMember, columnMember, Hosted.cubeSum, familyParameters,
    PortGeometry.protects, StraddleFamily.store, beq_self_eq_true, ↓reduceIte, Option.map_some,
    Option.getD_some]
  simp only [show (Straddle.Family.store == Straddle.Family.store) = true from rfl,
    ↓reduceIte, Option.map_some, Option.getD_some, formulaPolynomial, map_sum, map_mul,
    map_add, aeval_C, algebraMap_eq, eval_C]
  iterate 3 (apply sum; intro)
  apply Bounded.scaleRight
  apply Bounded.scale
  exact (fixed _).add ((coord _).scaleRight _)

/-- The claimed write endpoint uses the same linear protection weight. -/
private lemma writeTarget :
    Bounded (g := g) 1 (fun x => portWriteTarget (input.family .store).writeClaims
      (familyParameters g x .store).protectionWeight) := by
  dsimp only [portWriteTarget, familyParameters, PortGeometry.protects, StraddleFamily.store,
    beq_self_eq_true, ↓reduceIte, Option.map_some, Option.getD_some]
  exact (fixed _).add ((coord _).scaleRight _)

variable {g f}

/-- A failed predicate has a nonzero polynomial vanishing on every successful draw. -/
private def Separates (d : ℕ) (P : ParameterDraws g → Prop) : Prop :=
  ∀ y, ¬P y → ∃ p : MvPolynomial (Fin (parameterCount g)) F128,
    p ≠ 0 ∧ p.totalDegree ≤ d ∧ ∀ x, P x → eval x p = 0

/-- Subtracting the two sides of a failed equation gives a separating polynomial. -/
private lemma equation (hu : Bounded d u) (hv : Bounded d v) :
    Separates d (fun x => u x = v x) := by
  obtain ⟨p, hp, he⟩ := hu
  obtain ⟨q, hq, hf⟩ := hv
  intro y hy
  refine ⟨p - q, ?_, (totalDegree_sub ..).trans (max_le hp hq), ?_⟩
  · intro h
    apply hy
    rw [← he, ← hf, sub_eq_zero.mp h]
  · intro x hx
    rw [map_sub, he, hf, hx, sub_self]

/-- A failing conjunct suffices, irrespective of the number of other checks. -/
private lemma both {P Q : ParameterDraws g → Prop} (hP : Separates d P) (hQ : Separates d Q) :
    Separates d (fun x => P x ∧ Q x) := by
  intro y hy
  by_cases h : P y
  · obtain ⟨p, hp, hd, he⟩ := hQ y (fun h' => hy ⟨h, h'⟩)
    exact ⟨p, hp, hd, fun x hx => he x hx.2⟩
  · obtain ⟨p, hp, hd, he⟩ := hP y h
    exact ⟨p, hp, hd, fun x hx => he x hx.1⟩

/-- Draw-independent checks have constant separating polynomials. -/
private lemma static (P : Prop) : Separates (g := g) d (fun _ => P) :=
  fun _ h => ⟨1, one_ne_zero, by simp, fun _ h' => (h h').elim⟩

/-- Erasing the indices from a list of numbered claims recovers the original claims. -/
private lemma unnumber {α : Type} (l : List α) (P : α → Prop) :
    (∀ e ∈ l.zipIdx, P e.1) ↔ ∀ v ∈ l, P v := by
  have h : (∀ v ∈ l.zipIdx.map Prod.fst, P v) ↔ ∀ v ∈ l, P v := by
    rw [List.zipIdx_map_fst]
  simpa only [List.forall_mem_map] using h

/-- The guard is redundant on every polynomial in this family. -/
private lemma familyChecks (hd : PortMemberDegreesRespected)
    (r : ∀ k, PointerReads g k) (x : ParameterDraws g) :
    ((input, x), data) ∈ parameterOutputLanguage g r view ↔
    ∀ k ∈ occupiedFamilies g, ∀ c ∈ familyMemberClaims g k (r k) view input (familyParameters g x k),
      c.2 = Hosted.cubeSum (c.1.raw data) := by
  change (∀ c ∈ portMemberClaims g r view input x, _) ↔ _
  simp only [portMemberClaims, List.forall_mem_flatMap, List.forall_mem_map]
  refine forall_congr' fun k => forall_congr' fun _ => ?_
  change (∀ e ∈ (familyMemberClaims g k (r k) view input (familyParameters g x k)).zipIdx,
    e.1.2 = Hosted.cubeSum (e.1.1.summand data)) ↔ _
  rw [unnumber (familyMemberClaims g k (r k) view input (familyParameters g x k))
    (fun c => c.2 = Hosted.cubeSum (c.1.summand data))]
  refine forall_congr' fun c => forall_congr' fun hc => ?_
  simp only [PortMember.summand, withinDegrees, ite_eq_left (hd g k (r k) view input _ data c hc)]

/-- The store writer is the only optional member of the family. -/
private lemma writeChecks :
    Separates (g.recordBits f + 1) (fun x =>
      ∀ c ∈ writeMemberClaims g view input f reads (familyParameters g x f),
        c.2 = Hosted.cubeSum (c.1.raw data)) := by
  cases f
  · simp only [writeMemberClaims, List.not_mem_nil, false_implies, implies_true]
    exact static _
  · simp only [writeMemberClaims, List.forall_mem_cons, List.not_mem_nil, false_implies,
      implies_true, and_true]
    exact equation ((writeTarget g input).weaken (by omega))
      ((write g view input data reads).weaken (by omega))

/-- Each member has a discrepancy of degree at most the record dimension plus one. -/
private lemma family :
    Separates (g.recordBits f + 1) (fun x =>
      ∀ c ∈ familyMemberClaims g f reads view input (familyParameters g x f),
        c.2 = Hosted.cubeSum (c.1.raw data)) := by
  simp only [familyMemberClaims, List.forall_mem_append, List.forall_mem_cons, List.not_mem_nil,
    false_implies, implies_true, and_true]
  refine both (both ?_ (writeChecks reads view input data)) ?_
  · refine both (static _) (both (static _) (both (static _) ?_))
    refine both (equation (fixed _) ((oneHot g f reads view input data).weaken (by omega))) ?_
    refine both (equation (fixed _) ((flags g f view input data).weaken (by omega))) ?_
    exact static _
  · exact both (equation (fixed _) (bounds g f reads view data))
      (equation (fixed _) (baseOneHot g f reads view input data))

open Ledger

/-- A right fold by maximum bounds every entry of the list. -/
private lemma le_fold_max {a : ℕ} {l : List ℕ} (ha : a ∈ l) : a ≤ l.foldr max 0 := by
  induction l with
  | nil => simp at ha
  | cons b l ih =>
    rcases List.mem_cons.mp ha with rfl | h
    · exact le_max_left ..
    · exact le_trans (ih h) (le_max_right ..)

/-- Total loss charged by the ledger to a particular relation. -/
private def charged (r : ℕ) (gs : List ChallengeGroup) : ℕ :=
  ((gs.filter fun g => relationBit r ∈ g.relations.map relationBit).map (·.kind.loss)).sum

/-- Charges add across consecutive parts of the same schedule. -/
private lemma charged_append (r : ℕ) (a b : List ChallengeGroup) :
    charged r (a ++ b) = charged r a + charged r b := by
  simp [charged]

/-- The phase loss bounds the charge of any relation that appears in the schedule. -/
private lemma charged_le {r : ℕ} {gs : List ChallengeGroup}
    (h : ⟨.linear 1, [r]⟩ ∈ gs) : charged r gs ≤ phaseLoss gs := by
  let bits := (gs.flatMap fun g => g.relations.map relationBit).dedup
  have hb : relationBit r ∈ bits :=
    List.mem_dedup.mpr (List.mem_flatMap.mpr ⟨_, h, by simp⟩)
  have hn : bits.isEmpty ≠ true := by
    intro he
    have : bits = [] := List.isEmpty_iff.mp he
    simp [this] at hb
  unfold phaseLoss
  rw [ite_eq_right hn]
  exact le_fold_max (List.mem_map.mpr ⟨_, hb, rfl⟩)

/-- The point alone charges its dimension, including an omitted empty point. -/
private lemma point_charge (r m : ℕ) : charged r (Ledger.group (.point m) r) = m := by
  by_cases h : m = 0 <;> simp [charged, Ledger.group, GroupKind.len, GroupKind.loss, h]

/-- The record point and the bound weight suffice even when mirror groups are empty. -/
private lemma loss (hf : f ∈ occupiedFamilies g) : g.recordBits f + 1 ≤ parameterLoss g := by
  let groups := (occupiedFamilies g).map (familyParameterGroups g)
  have h : familyParameterGroups g f ∈ groups.zipIdx.map Prod.fst := by
    rw [List.zipIdx_map_fst]
    exact List.mem_map_of_mem hf
  obtain ⟨⟨l,r⟩, hm, he⟩ := List.mem_map.mp h
  change l = _ at he
  subst l
  obtain ⟨s,t,hst⟩ := List.mem_iff_append.mp hm
  have hn : (occupiedFamilies g).isEmpty ≠ true :=
    fun he => by simp [List.isEmpty_iff.mp he] at hf
  unfold parameterLoss
  rw [ite_eq_right hn]
  change _ ≤ phaseLoss (parameterGroups groups)
  unfold parameterGroups
  rw [hst, List.flatMap_append, List.flatMap_cons]
  refine le_trans ?_ (charged_le (r := r) ?_)
  · simp only [familyParameterGroups, List.flatMap_cons, charged_append, point_charge]
    have hw : charged r (Ledger.group (.linear 1) r) = 1 := by
      simp [charged, Ledger.group, GroupKind.len, GroupKind.loss]
    omega
  · simp [familyParameterGroups, Ledger.group, GroupKind.len]

/-- From any false input select a failed family and a polynomial separating it. -/
private lemma separator (hd : PortMemberDegreesRespected)
    (r : ∀ k, PointerReads g k) (h : (input, data) ∉ parameterInputLanguage g r view) :
    ∃ p : MvPolynomial (Fin (parameterCount g)) F128,
      p ≠ 0 ∧ p.totalDegree ≤ parameterLoss g ∧
        ∀ x, ((input, x), data) ∈ parameterOutputLanguage g r view → eval x p = 0 := by
  change ¬ ∀ x, ((input, x), data) ∈ parameterOutputLanguage g r view at h
  obtain ⟨x, hx⟩ := not_forall.mp h
  rw [familyChecks view input data hd r x] at hx
  obtain ⟨k, hk⟩ := not_forall.mp hx
  obtain ⟨hmem, hfail⟩ := not_imp.mp hk
  obtain ⟨p, hp, hdeg, he⟩ := family (r k) view input data x hfail
  exact ⟨p, hp, hdeg.trans (loss hmem),
    fun y hy => he y ((familyChecks view input data hd r y).mp hy k hmem)⟩

/-- Transport a challenge bound and its uniform sampler along a protocol equality. -/
private lemma soundCast {A B : Type} {O : OracleBundle} {p q : OracleProtocolSpec}
    (hp : p = q) {s : Choreo.OracleScript A O B O q Unit Unit}
    {u : Choreo.HasUniformChallenges q} {i : Set (A × O.Data)} {o : Set (B × O.Data)}
    {error : ℝ≥0∞}
    (v : Choreo.HasUniformChallenges p)
    (heq : v = Eq.mpr (congrArg Choreo.HasUniformChallenges hp) u)
    (hs : (Choreo.oracleVerifier s).rbrSoundnessUsing i o ⟨@Choreo.uniformDraw q u⟩ (fun _ => error)) :
    (Choreo.oracleVerifier
      (Eq.mpr (congrArg (fun r => Choreo.OracleScript A O B O r Unit Unit) hp) s)).rbrSoundnessUsing i o
      ⟨@Choreo.uniformDraw p v⟩
      (fun _ => error) := by
  subst q
  subst v
  exact hs

end Parameters

open Parameters

/-- One separating polynomial bounds the probability that every member passes. -/
theorem deriveSound (hd : PortMemberDegreesRespected) : ParameterRoundByRoundSound := by
  intro O g r v
  unfold parameterProtocol parameterRbrError
  split
  · rename_i h
    apply soundCast (A := PortInput g) (B := ParameterOutput g) (O := O)
      (i := parameterInputLanguage g r v) (o := parameterOutputLanguage g r v)
      (error := Ledger.nodeError (parameterLoss g)) (p := parameterProtocolSpec g)
      (q := OracleProtocolSpec.done)
      (u := inferInstance) (by simp [parameterProtocolSpec, h]) (parameterUniform g)
      (by unfold parameterUniform; split <;> rfl)
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ hf => ?_
    apply False.elim
    apply hf
    intro x c hc
    simp [portMemberClaims, List.isEmpty_iff.mp h] at hc
  · rename_i h
    apply soundCast (A := PortInput g) (B := ParameterOutput g) (O := O)
      (i := parameterInputLanguage g r v) (o := parameterOutputLanguage g r v)
      (error := Ledger.nodeError (parameterLoss g)) (p := parameterProtocolSpec g)
      (q := OracleProtocolSpec.challenge (ParameterDraws g) OracleProtocolSpec.done)
      (u := inferInstance) (by simp [parameterProtocolSpec, h]) (parameterUniform g)
      (by unfold parameterUniform; split <;> first | rfl | contradiction)
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨input, data⟩ hf => ?_
    let failure := separator v input data hd r hf
    let p := Classical.choose failure
    have hp := Classical.choose_spec failure
    refine .oracleChallenge (fun x => eval x p = 0)
      (fun _ => prEvent_eval_eq_zero_univ_le_div p hp.1 hp.2.1)
      fun x => .done fun hn ha => hn ?_
    erw [Choreo.oracleVerifier_validAcceptance_iff] at ha
    exact hp.2.2 x ha.2

end BinaryJoltQed.Piop.Reduce.Ports
