import BinaryJoltQed.Piop.Router.Slots.Statements
import BinaryJoltQed.Piop.Hosted.Proofs.Statements

/-!
# The two polynomials of the gather prefix

Each remaining variable comes from a unique slot, so partial evaluation preserves
the quadratic bound. Independent weights test the native and gather sums together.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive OracleComp MvPolynomial
open BinaryJoltQed.Verifier.Transcript
open Integer.Bridge (wordBits)
open scoped ENNReal

variable {bundle : OracleBundle}

/-- A substitution preserves the degree bound when only one variable contributes, linearly. -/
private theorem degree_after_substitution {σ τ F : Type} [DecidableEq σ] [CommSemiring F]
    (p : MvPolynomial σ F) (f : σ → MvPolynomial τ F) (i : τ) (k : σ)
    (degree : ∀ j, (f j).degreeOf i ≤ if j = k then 1 else 0) :
    (aeval f p).degreeOf i ≤ p.degreeOf k := by
  rw [aeval_def, eval₂_eq]
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun s hs => ?_)
  refine (degreeOf_mul_le _ _ _).trans ?_
  rw [algebraMap_eq, degreeOf_C, zero_add]
  refine (degreeOf_prod_le _ _ _).trans ?_
  calc
    ∑ j ∈ s.support, degreeOf i (f j ^ s j)
        ≤ ∑ j ∈ s.support, if j = k then s j else 0 := by
      refine Finset.sum_le_sum fun j _ => (degreeOf_pow_le _ _ _).trans ?_
      simpa only [mul_ite, mul_one, mul_zero] using Nat.mul_le_mul_left (s j) (degree j)
    _ ≤ s k := by rw [Finset.sum_ite_eq']; split <;> simp
    _ ≤ p.degreeOf k := monomial_le_degreeOf k hs

/-- A gather of the prescribed length keeps its cube sum and its degree at the prefix. -/
private theorem member_in_prefix {m : Hosted.MemberShape} (member : Hosted.HostedMember bundle m)
    (data : bundle.Data) (n : ℕ) (length : m.windowLength = n) (degree : ∀ j, m.degrees j = 2) :
    Hosted.cubeSum (Hosted.prefixMemberPolynomial n member data) =
        Hosted.cubeSum (member.summand data) ∧
      ∀ i, (Hosted.prefixMemberPolynomial n member data).degreeOf i ≤ 2 := by
  subst n
  have same : Hosted.prefixMemberPolynomial m.windowLength member data = member.summand data := by
    rw [Hosted.prefixMemberPolynomial, dite_eq_left rfl]
    exact rename_id_apply _
  rw [same]
  exact ⟨rfl, fun i => (member.degreeOf_summand_le data i).trans_eq (degree i)⟩

/-- Summing over the native tail and adding the gathers preserves the quadratic bound. -/
theorem head_degree_le (native : Hosted.NativePart bundle slotsShape)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes)
    (shape : GatherShape shapes) (w : Fin (1 + shapes.length) → F128)
    (d : bundle.Data) (i : Fin wordBits) :
    (Hosted.prefixHeadPolynomial native gathers wordBits w d).degreeOf i ≤ 2 := by
  unfold Hosted.prefixHeadPolynomial
  refine (degreeOf_add_le _ _ _).trans (max_le ?_ ?_)
  · refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun claim _ => ?_)
    refine (degreeOf_mul_le _ _ _).trans ?_
    rw [degreeOf_C, zero_add]
    refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun vertex _ => ?_)
    let k : Fin slotsShape.rounds := ⟨i.val, i.isLt.trans_le (by decide)⟩
    refine (degree_after_substitution _ _ i k ?_).trans (native.degreeOf_summand_le claim d k)
    intro j
    by_cases hj : j.val < wordBits
    · simp only [dite_eq_left hj, degreeOf_X, Fin.ext_iff, k]
      split_ifs <;> omega
    · simp [hj]
  · refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun j _ => ?_)
    refine (degreeOf_mul_le _ _ _).trans ?_
    rw [degreeOf_C, zero_add]
    obtain ⟨length, degree⟩ := shape _ (List.get_mem shapes j)
    exact (member_in_prefix (gathers j) d wordBits length degree).2 i

/-- Fixing the word bits leaves degree at most two in each remaining native slot. -/
theorem tail_degree_le (native : Hosted.NativePart bundle slotsShape)
    (shapes : List Hosted.MemberShape) (w : Fin (1 + shapes.length) → F128)
    (x : Fin wordBits → F128) (d : bundle.Data) (i : Fin (slotsShape.rounds - wordBits)) :
    (Hosted.prefixTailPolynomial native shapes wordBits w x d).degreeOf i ≤ 2 := by
  unfold Hosted.prefixTailPolynomial
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun claim _ => ?_)
  refine (degreeOf_mul_le _ _ _).trans ?_
  rw [degreeOf_C, zero_add]
  let k : Fin slotsShape.rounds := ⟨wordBits + i.val, by omega⟩
  refine (degree_after_substitution _ _ i k ?_).trans (native.degreeOf_summand_le claim d k)
  intro j
  by_cases hj : j.val < wordBits
  · simp [hj]
  · simp only [dite_eq_right hj, degreeOf_X, Fin.ext_iff, k]
    split_ifs <;> omega

/-- A false vector of cube sums passes the independent weight test with probability at most $1/q$. -/
theorem prefix_weight_error (native : Hosted.NativePart bundle slotsShape)
    {shapes : List Hosted.MemberShape} (gathers : Gathers bundle shapes)
    (shape : GatherShape shapes) (claims : Fin (1 + shapes.length) → F128) (data : bundle.Data)
    (wrong : (claims, data) ∉ Hosted.hostInputLanguage native gathers) :
    Pr{let w ← $ᵗ (Fin (1 + shapes.length) → F128)}[dotProduct w claims =
      Hosted.cubeSum (Hosted.prefixHeadPolynomial native gathers wordBits w data)] ≤
        (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let sums : Fin (1 + shapes.length) → F128 := Fin.append
    (fun j : Fin 1 => Hosted.cubeSum (native.summand j data))
    (fun j : Fin shapes.length => Hosted.cubeSum ((gathers j).summand data))
  have different : claims ≠ sums := by
    intro eq
    apply wrong
    rw [eq]
    constructor
    · intro j
      change Fin 1 at j
      change sums (Fin.castAdd shapes.length j) = _
      simp only [sums, Fin.append_left]
    · intro j
      change sums (Fin.natAdd 1 j) = _
      simp only [sums, Fin.append_right]
  have weighted (w : Fin (1 + shapes.length) → F128) :
      Hosted.cubeSum (Hosted.prefixHeadPolynomial native gathers wordBits w data) =
        dotProduct w sums := by
    rw [(Hosted.prefix_sum_identity native gathers wordBits (by decide) w data).1,
      dotProduct, Fin.sum_univ_add]
    simp only [sums, Fin.append_left, Fin.append_right]
    refine congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun j _ => ?_)
    obtain ⟨length, degree⟩ := shape _ (List.get_mem shapes j)
    exact congrArg (w (Fin.natAdd 1 j) * ·)
      (member_in_prefix (gathers j) data wordBits length degree).1
  have event (w : Fin (1 + shapes.length) → F128) :
      dotProduct w claims =
        Hosted.cubeSum (Hosted.prefixHeadPolynomial native gathers wordBits w data) ↔
        dotProduct w (claims - sums) = 0 := by
    rw [weighted, dotProduct_sub, sub_eq_zero]
  simp_rw [event]
  rw [← one_div]
  exact (CoreDefinitions.prob_dotProduct_independentGenerator_eq_zero
    (claims - sums) (sub_ne_zero.mpr different)).le

end BinaryJoltQed.Piop.Router.Slots
