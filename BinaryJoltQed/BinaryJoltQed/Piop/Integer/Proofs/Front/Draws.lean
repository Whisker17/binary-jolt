import BinaryJoltQed.Piop.Integer.Proofs.Front.Rounds
import BinaryJoltQed.Piop.Integer.Proofs.Sampler
import VCVio.OracleComp.QueryTracking.RandomOracle.FreshQuery

/-! # Loss of a quadratic round and of a random multilinear projection

The decoded wide draw has bounded atoms. This bounds quadratic collisions and the loss
from replacing a fixed Boolean vertex by independent decoded coordinates.
-/

namespace BinaryJoltQed.Piop.Integer.Front

open Finset OracleComp Polynomial
open scoped ENNReal

set_option exponentiation.threshold 320

variable {q low n : ℕ} [Fact q.Prime]

/-- The ledger uses a common upper bound on the mass of every decoded value. -/
theorem atom (lo : low ≤ q) (a : ZMod q) :
    Pr{let d ← $ᵗ WideDraw}[decodeWide q d = a] ≤ wideDrawAtom low := by
  refine (decodeWide_atom_le q a (Fact.out : q.Prime).pos).trans ?_
  exact add_le_add (ENNReal.inv_le_inv.mpr (Nat.cast_le.mpr lo)) le_rfl

/-- Resample one coordinate. If all bad draws agree there after decoding, pay one atom. -/
theorem one_coordinate (lo : low ≤ q) (i : Fin n) (bad : (Fin n → WideDraw) → Prop)
    (unique : ∀ g u v, bad (Function.update g i u) → bad (Function.update g i v) →
      decodeWide q u = decodeWide q v) :
    Pr{let g ← $ᵗ (Fin n → WideDraw)}[bad g] ≤ wideDrawAtom low := by
  have cell (g : Fin n → WideDraw) :
      Pr{let u ← $ᵗ WideDraw}[bad (Function.update g i u)] ≤ wideDrawAtom low := by
    by_cases h : ∃ v, bad (Function.update g i v)
    · obtain ⟨v, hv⟩ := h
      exact (prEvent_mono _ _ _ fun u hu => unique g u v hu hv).trans (atom lo _)
    · exact (prEvent_eq_zero_of_forall_not _ _ (not_exists.mp h)).trans_le zero_le
  rw [prEvent_uniformTable_update (R := fun _ => WideDraw) i bad, prEvent_bind_map_swap]
  simpa only [prEvent_norm, id_eq] using
    (prEvent_bind_le_of_forall_le ($ᵗ (Fin n → WideDraw))
      (fun g => (fun u => bad (Function.update g i u)) <$> ($ᵗ WideDraw))
      id (ε := wideDrawAtom low) (fun g => by simpa only [prEvent_norm, id_eq] using cell g))

/-- Two quadratics that disagree at an endpoint collide on at most two decoded values. -/
private theorem quadratic (lo : low ≤ q) (a b c a' b' c' : ZMod q)
    (different : a = a' → a + b + c = a' + b' + c' → False) :
    Pr{let d ← $ᵗ WideDraw}[a + b * decodeWide q d + c * decodeWide q d ^ 2 =
      a' + b' * decodeWide q d + c' * decodeWide q d ^ 2] ≤ 2 * wideDrawAtom low := by
  let p : (ZMod q)[X] := C (a - a') + C (b - b') * X + C (c - c') * X ^ 2
  have value (t : ZMod q) :
      p.eval t = (a + b * t + c * t ^ 2) - (a' + b' * t + c' * t ^ 2) := by
    simp only [p, eval_add, eval_C, eval_mul, eval_X, eval_pow]
    ring
  have nz : p ≠ 0 := by
    intro h
    apply different
    · simpa [h, sub_eq_zero, eq_comm] using value 0
    · simpa [h, sub_eq_zero, eq_comm] using value 1
  have deg : p.natDegree ≤ 2 := by
    refine natDegree_add_le_of_degree_le (natDegree_add_le_of_degree_le (by simp)
      ((natDegree_C_mul_le _ _).trans (by simp))) ((natDegree_C_mul_le _ _).trans (by simp))
  have size := (Multiset.toFinset_card_le p.roots).trans ((card_roots' p).trans deg)
  refine (prEvent_mono _ _ (fun d => ∃ t ∈ p.roots.toFinset, decodeWide q d = t) ?_).trans
    ((prEvent_exists_finset_le_card_mul _ _ (fun t d => decodeWide q d = t)
      (fun t _ => atom lo t)).trans ?_)
  · intro d hd
    exact ⟨_, Multiset.mem_toFinset.mpr ((mem_roots nz).mpr
      (show p.eval (decodeWide q d) = 0 by rw [value, hd, sub_self])), rfl⟩
  · exact mul_le_mul_left (by exact_mod_cast size) _

variable {s : IntegerSystem}

/-- A false record claim can become true only at a collision of two cofactors. -/
theorem record_loss (lo : low ≤ q) (b : s.Bits) (i : Fin s.logRecords)
    (x : RecordRoundState s q i) (wrong : x.claim ≠ recordSum b x) (l h : Word) :
    Pr{let d ← $ᵗ WideDraw}[(nextRecordState s i x l h d).claim =
      recordSum b (nextRecordState s i x l h d)] ≤ 2 * wideDrawAtom low := by
  let u := decodeWordOrZero q l
  let v := decodeWordOrZero q h
  let c := recordRoundCoefficients s b x
  refine (prEvent_mono _ _ _ ?_).trans (quadratic lo (x.claim - x.recordPoint i * (u + v)) u v
    (recordSum b x - x.recordPoint i * (c.1 + c.2)) c.1 c.2 ?_)
  · intro d hd
    rw [← show recordAt b x (decodeWide q d) = _ from record_poly b i x _]
    exact hd
  · intro hzero hone
    apply wrong
    linear_combination (1 - x.recordPoint i) * hzero + x.recordPoint i * hone

/-- A false bit claim can become true only at a collision of two compressed rounds. -/
theorem bit_loss (lo : low ≤ q) (b : s.Bits) (i : Fin s.logBits)
    (x : BitRoundState s q i) (wrong : x.claim ≠ bitSum b x) (l h : Word) :
    Pr{let d ← $ᵗ WideDraw}[(nextBitState s i x l h d).claim =
      bitSum b (nextBitState s i x l h d)] ≤ 2 * wideDrawAtom low := by
  let u := decodeWordOrZero q l
  let v := decodeWordOrZero q h
  let c := bitRoundCoefficients s b x
  refine (prEvent_mono _ _ _ ?_).trans (quadratic lo u (x.claim - 2 * u - v) v
    c.1 (bitSum b x - 2 * c.1 - c.2) c.2 ?_)
  · intro d hd
    rw [← show bitAt b x (decodeWide q d) = _ from bit_poly b i x _]
    exact hd
  · intro hzero hone
    apply wrong
    linear_combination hzero + hone

/-- Replace the first `j` coordinates by the corresponding bits of a fixed witness. -/
private def hybrid {m : ℕ} (q : ℕ) (embed : Fin m → Fin n) (a : Fin (2 ^ m))
    (j : ℕ) (g : Fin n → WideDraw) (k : Fin m) : ZMod q :=
  if k.val < j then vertex a k else decodeWide q (g (embed k))

/-- Each replaced coordinate costs at most one atom, even when the table depends on the
other draws. At the witness vertex the remaining event is a single table entry. -/
theorem projection {m : ℕ} (lo : low ≤ q) (embed : Fin m → Fin n)
    (inj : Function.Injective embed) (a : Fin (2 ^ m))
    (f : (Fin n → WideDraw) → Fin (2 ^ m) → ZMod q)
    (stable : ∀ g k u, f (Function.update g (embed k) u) = f g) :
    Pr{let g ← $ᵗ (Fin n → WideDraw)}[multilinearAt (fun k => decodeWide q (g (embed k))) (f g) = 0] ≤
      Pr{let g ← $ᵗ (Fin n → WideDraw)}[f g a = 0] + m * wideDrawAtom low := by
  let bad (j : ℕ) (g : Fin n → WideDraw) := multilinearAt (hybrid q embed a j g) (f g) = 0
  have stepLoss (i : Fin m) :
      Pr{let g ← $ᵗ (Fin n → WideDraw)}[bad i g ∧ ¬ bad (i.val + 1) g] ≤ wideDrawAtom low := by
    apply one_coordinate lo (embed i)
    intro g u v hu hv
    let x (t : ZMod q) := Function.update (hybrid q embed a i g) i t
    have val (t : ZMod q) := at_affine x i (fun _ => Function.update_self ..)
      (fun _ l h => by simp [x, h]) (f g) t
    have before (d : WideDraw) : hybrid q embed a i (Function.update g (embed i) d) =
        x (decodeWide q d) := by
      funext k
      by_cases h : k = i
      · subst k; simp [x, hybrid]
      simp [x, hybrid, h, inj.ne h]
    have after : hybrid q embed a (i.val + 1) (Function.update g (embed i) u) =
        x (vertex a i) := by
      funext k
      by_cases h : k = i
      · subst k; simp [x, hybrid]
      have ne : k.val ≠ i.val := fun e => h (Fin.ext e)
      simp only [x, hybrid, Function.update_of_ne h, Function.update_of_ne (inj.ne h)]
      split_ifs <;> first | rfl | omega
    have h₁ := hu.1
    have h₂ := hv.1
    have h₃ := hu.2
    simp only [bad, stable, before, after] at h₁ h₂ h₃
    rw [val] at h₁ h₂ h₃
    by_contra hne
    have prod : (multilinearAt (x 1) (f g) - multilinearAt (x 0) (f g)) *
        (decodeWide q u - decodeWide q v) = 0 := by
      linear_combination h₁ - h₂
    have zero := (mul_eq_zero.mp prod).resolve_right (sub_ne_zero.mpr hne)
    apply h₃
    rw [zero, zero_mul] at h₁ ⊢
    exact h₁
  have bound (j : ℕ) (hj : j ≤ m) :
      Pr{let g ← $ᵗ (Fin n → WideDraw)}[bad 0 g] ≤
      Pr{let g ← $ᵗ (Fin n → WideDraw)}[bad j g] + j * wideDrawAtom low := by
    induction j with
    | zero => rw [Nat.cast_zero, zero_mul, add_zero]
    | succ j ih =>
      have next := (prEvent_or_le ($ᵗ (Fin n → WideDraw)) (bad (j + 1))
        (fun g => bad j g ∧ ¬bad (j + 1) g)).trans (add_le_add le_rfl (stepLoss ⟨j, hj⟩))
      refine (ih (by omega)).trans ?_
      rw [Nat.cast_succ, add_mul, one_mul, add_comm (_ * _), ← add_assoc]
      exact add_le_add ((prEvent_mono _ _ _ (fun g h => or_iff_not_imp_left.mpr
        (fun hn => ⟨h, hn⟩))).trans next) le_rfl
  have endPoint (g : Fin n → WideDraw) : hybrid q embed a m g = vertex a :=
    funext fun k => ite_eq_left k.isLt
  simpa only [bad, endPoint, at_vertex, show ∀ g, hybrid q embed a 0 g =
    (fun k => decodeWide q (g (embed k))) from fun _ => rfl] using bound m le_rfl

end BinaryJoltQed.Piop.Integer.Front
