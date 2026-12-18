import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Model

/-!
# Splitting the batched functional over configured sources and partial tables

The sum of the claims on the original sources and the auxiliary tables equals the weighted sum
over all levels for an honest split.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash

local notation "F" => ConcreteBF128Ghash

/-- The weighted sum on all level tables before compilation into source classes. -/
def weightedTotal {n : ℕ} (sch : ExponentSchedule n) (t w : ℕ → ℕ → F) : F :=
  ∑ l ∈ Finset.range sch.levelCount,
    ∑ i ∈ Finset.range (2 ^ sch.logBits l), w l i * t l i

variable (s : LeafSources) (sch : ExponentSchedule s.system.logBits)
  (a : Option (AdvicePlacement s)) (d : (exponentOracles s sch).Data) (w : ℕ → ℕ → F)

/-- Both readings of the configured sources give the same adjustment for dummy records. -/
private theorem original_total (z : Fin (pieceCount sch s) → F)
    (h : (exponentClaims s sch w z, d) ∈ outputLanguage s sch a) :
    ∑ i : Fin s.classes.length, z (i.castAdd sch.nonterminalCount) =
      (∑ i : Fin (2 ^ sch.logBits 0), w 0 i * entries s sch a d 0 i) +
        s.constant (fun i => w 0 i) := by
  let data := configuredData s sch sch.hasAuxiliary d
  cases a with
  | none =>
    have horig : ∀ i : Fin s.classes.length, z (i.castAdd sch.nonterminalCount) =
        s.honestSplit data (fun i => w 0 i) i := h.1
    rw [Finset.sum_congr rfl (fun i _ => horig i),
      compiledSourceSum_eq s data (fun i => w 0 i)]
    refine congrArg (· + s.constant (fun i => w 0 i)) ?_
    change (∑ i : Fin (2 ^ s.system.logBits), w 0 i * bitValue (s.bitsOf data i)) =
      ∑ i : Fin (2 ^ s.system.logBits), w 0 i * entries s sch none d 0 i
    refine Finset.sum_congr rfl fun i _ => ?_
    change _ = w 0 i * bitValue (boundedBits (s.bitsOf data) i.val)
    simp [boundedBits, i.isLt]
  | some placement =>
    have horig : ∀ i : Fin s.classes.length, z (i.castAdd sch.nonterminalCount) =
        placement.sourceValue ((exponentClaims s sch w z).boundPiece i) data := h.1
    rw [Finset.sum_congr rfl (fun i _ => horig i)]
    exact physicalCompiledSourceSum_eq s sch placement (exponentClaims s sch w z) data

/-- Evaluating a successor table reads only the corresponding auxiliary slice. -/
private theorem auxiliary_total (z : Fin (pieceCount sch s) → F)
    (h : (exponentClaims s sch w z, d) ∈ outputLanguage s sch a)
    (l : Fin sch.nonterminalCount) :
    z (Fin.natAdd s.classes.length l) =
      ∑ i ∈ Finset.range (2 ^ sch.logBits (l.val + 1)),
        w (l.val + 1) i * entries s sch a d (l.val + 1) i := by
  let payload := auxiliaryData s sch sch.hasAuxiliary d
  have haux : ((exponentClaims s sch w z).auxiliary l).Holds payload := by
    cases a <;> exact h.2 l
  rw [← Fin.sum_univ_eq_sum_range]
  refine haux.trans (Finset.sum_congr rfl fun i _ => ?_)
  have he : entries s sch a d (l.val + 1) i =
      bitValue (sch.auxiliaryBit payload l i) := by
    cases a <;> simp [entries, frontTables, ExponentSchedule.levelBits, l.isLt,
      boundedBits, i.isLt, payload]
  rw [he]
  rfl

/-- Correct split claims sum to the weighted total plus the public constant. -/
theorem splits_total (z : Fin (pieceCount sch s) → F)
    (h : (exponentClaims s sch w z, d) ∈ outputLanguage s sch a) :
    ∑ i, z i = splitTarget s w (weightedTotal sch (entries s sch a d) w) := by
  unfold splitTarget weightedTotal ExponentSchedule.levelCount
  erw [Finset.sum_range_succ', Fin.sum_univ_add (a := s.classes.length) (b := sch.nonterminalCount) z]
  rw [original_total s sch a d w z h,
    Finset.sum_congr rfl (fun l _ => auxiliary_total s sch a d w z h l),
    Fin.sum_univ_eq_sum_range (n := 2 ^ sch.logBits 0) (fun i => w 0 i * entries s sch a d 0 i),
    ← Fin.sum_univ_eq_sum_range (n := sch.nonterminalCount) (fun l =>
      ∑ i ∈ Finset.range (2 ^ sch.logBits (l + 1)), w (l + 1) i * entries s sch a d (l + 1) i)]
  abel

/-- The honest split vector gives true local claims before the sum check. -/
theorem honestSplits_hold :
    (exponentClaims s sch w (honestSplits s sch w
      (configuredData s sch sch.hasAuxiliary d) (auxiliaryData s sch sch.hasAuxiliary d)), d)
      ∈ outputLanguage s sch none := by
  constructor
  · intro i
    simp only [OriginalClaim.Holds, ExponentClaims.boundPiece, exponentClaims, honestSplits,
      Fin.append_left]
    rfl
  · intro l
    simp only [AuxiliaryClaim.Holds, exponentClaims, honestSplits, Fin.append_right]

/-- With zero or one source the verifier reconstructs every split from the sum alone. -/
theorem boundValues_eq (target : F) (values : Fin (pieceCount sch s) → F)
    (ht : ∑ i, values i = target) :
    boundValues s sch target (fun i => pointAt values i) = values := by
  funext i
  unfold boundValues
  by_cases h : 1 < pieceCount sch s
  · have hi : i.val < splitArity sch s := by simp [splitArity, h]
    simp [h, pointAt, hi, i.isLt]
  · rw [ite_eq_right h, ← ht, Finset.sum_eq_single i]
    · intro j _ hj
      exact (hj (Fin.ext (by omega))).elim
    · simp

end BinaryJoltQed.Piop.Integer.ExponentModel
