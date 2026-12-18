import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Roots
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Cube

/-!
# Column and slot collision bounds for the exponent forest

At each of the column and slot draws, the collision probability is at most the number of
coordinates divided by the field size.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
open OracleComp
open scoped ENNReal

local notation "F" => ConcreteBF128Ghash

/-- Tables on natural indices need only disagree inside the interpolation domain. -/
private theorem ev_collision {m : ℕ} (a b : ℕ → F)
    (h : ¬ ∀ i < 2 ^ m, a i = b i) :
    Pr{let x ← $ᵗ (Fin m → F)}[ev x a = ev x b] ≤ (m : ℝ≥0∞) * fieldAtom := by
  have hne : (fun i : Fin (2 ^ m) => a i) ≠ (fun i : Fin (2 ^ m) => b i) :=
    fun he => h fun i hi => congrFun he ⟨i, hi⟩
  simpa only [multilinear_range, ev] using LayerProof.mle_collision _ _ hne

variable {n q : ℕ} (s : ExponentSchedule n) (p : Fin n → ZMod q) (t : ℕ → ℕ → F)
  (v : Fin (2 ^ s.columnLog s.terminal) → Word)

/-- Fix one false product identity before the common column challenge. -/
theorem column_bad (h : ¬ RootsHold s p t v) :
    Pr{let x ← $ᵗ (Fin s.maxColumnLog → F)}[ColumnHolds s p t v x] ≤
      (s.maxColumnLog : ℝ≥0∞) * fieldAtom := by
  by_cases he : ∀ l < s.nonterminalCount, ∀ j < 2 ^ s.maxColumnLog,
      root s p t (2*l) j = root s p t (2*l+1) j
  · have hf := ev_collision (m := s.maxColumnLog) (root s p t (2*s.nonterminalCount))
      (terminalPower s v) (fun ht => h ⟨he, ht⟩)
    refine le_trans ?_ hf
    exact prEvent_mono _ _ _ fun x hx => hx.2.trans (terminal_eval s v x).symm
  · obtain ⟨l, hl⟩ := not_forall.mp he
    obtain ⟨hlt, hf⟩ := not_forall.mp hl
    refine le_trans ?_ (ev_collision _ _ hf)
    exact prEvent_mono _ _ _ fun _ hx => hx.1 l hlt

/-- For every root message a false column claim forces distinct slot tables. -/
theorem slot_bad (x : Fin s.maxColumnLog → F) (u : Fin s.nonterminalCount → F)
    (h : ¬ ColumnHolds s p t v x) :
    Pr{let y ← $ᵗ (Fin s.slotLog → F)}[
      s.rootClaim x y u v = multilinearAt (s.rootPoint x y) (nodeTable s p t 0)] ≤
      (s.slotLog : ℝ≥0∞) * fieldAtom := by
  have hf := ev_collision (m := s.slotLog) (actual s p t x) (asserted s v x u)
    (fun he => h (column_of_slots s p t v x u he))
  refine le_trans ?_ hf
  exact prEvent_mono _ _ _ fun y hy =>
    (actual_eval s p t x y).symm.trans (hy.symm.trans (asserted_eval s v x u y).symm)

end BinaryJoltQed.Piop.Integer.ExponentModel
