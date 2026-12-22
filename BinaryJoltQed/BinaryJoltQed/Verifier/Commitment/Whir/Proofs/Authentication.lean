import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Levels
import BinaryJoltQed.Verifier.Commitment.Whir.Merkle
import BinaryJoltQed.Verifier.Commitment.Whir.Fold
import BinaryJoltQed.Verifier.Commitment.Whir.Code
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Accepts

/-!
# Checks after the position draws

Authentication fixes the width and count of the leaves. The schedule bounds the overflow
correction, so the fold has no further failure case. The last comparison tests the entire
array of folded values.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- A successful authentication returns exactly the folded leaves with overflow correction.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::authenticate` -/
theorem authenticate_ok_iff {suite : HashSuite} {root : Digest} {i : Nat} {l : Level}
    {ps : Array Nat} {leaves : Leaves} {ds : Array Digest} {lane : Array Challenge}
    {overflow out : Array F128} (hl : l.Limits) (hw : lane.size = l.k)
    (ho : overflow.size = l.overflowLen) :
    authenticate suite root i l ps leaves ds lane overflow = .ok out ↔
      Opens suite root l.d l.leafBytes ps leaves ds ∧
      out = ps.mapIdx fun j x =>
        foldSpec lane.toList (leaves.elem j) (ofRaw x) + overflowSpec l.c overflow (ofRaw x) := by
  cases hv : verifyMultiproof suite root l.d l.leafBytes ps leaves ds i with
  | error e =>
    rw [← verifyMultiproof_ok (level := i), hv]
    simp [authenticate, hv, Bind.bind, Except.bind]
  | ok u =>
    cases u
    have op := verifyMultiproof_ok.mp hv
    have width : leaves.width = 16 * 2 ^ lane.size := by rw [hw]; exact op.width
    have check : checkLength .laneValues (2 ^ lane.size) (leaves.width / 16) = .ok () := by
      simp [checkLength, width, pure, Except.pure]
    have hc := lt_of_lt_of_le hl.dimensions hl.domain
    have bound : overflow.size ≤ min 64 (2 ^ l.c) := by rw [ho]; exact hl.overflow
    have lim : ¬(32 ≤ l.c ∨ min 64 (2 ^ min l.c 31) < overflow.size) := by
      rw [min_eq_left (by omega : l.c ≤ 31)]
      omega
    have eq : (ps.mapIdx fun j x =>
        foldLeaf lane leaves j (ofRaw x) +
          overflowAt l.c overflow (coordinates (ofRaw x) (l.c + 1))) =
        ps.mapIdx fun j x =>
          foldSpec lane.toList (leaves.elem j) (ofRaw x) + overflowSpec l.c overflow (ofRaw x) := by
      apply Array.ext (by simp)
      intro j hj _
      have hj' : j < leaves.count := by rw [op.count]; simpa using hj
      simp only [Array.getElem_mapIdx, foldLeaf_eq _ _ _ _ width hj',
        overflowAt_eq _ _ _ hc bound]
    simp only [min_lt_iff] at lim
    cases he : overflow.isEmpty <;>
      simp [authenticate, hv, check, he, lim, Bind.bind, Except.bind, pure, Except.pure, op,
        eq, eq_comm]

private theorem compare_code {ps : Array Nat} {vs code : Array F128}
    (hv : vs.size = ps.size) (hc : code.size = ps.size) :
    ((ps.zip vs).zip code).find? (fun ((_, v), c) => v != c) = none ↔ vs = code := by
  rw [Array.find?_eq_none]
  constructor
  · intro h
    apply Array.ext (hv.trans hc.symm)
    intro i hi _
    have hidx : i < ((ps.zip vs).zip code).size := by simpa [hv, hc] using hi
    have test := h _ (Array.getElem_mem hidx)
    simpa [Array.getElem_zip] using test
  · rintro rfl x hx
    obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hx
    simp [Array.getElem_zip]

/-- On a valid final level, the comparison succeeds exactly when every value agrees with
the final codeword at its opened position.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::complete` -/
theorem checkFinal_ok_iff {l : Level} {ps : Array Nat} {values folded : Array F128}
    (hl : l.Limits) (hp : ∀ x ∈ ps, x < 2 ^ l.d) (hv : values.size = 2^l.c)
    (hf : folded.size = ps.size) :
    checkFinal l ps values folded = .ok () ↔
      folded = ps.map fun x => encode l.c (fun j => values[j]!) (ofRaw x) := by
  have dim : checkDimensions l.c l.d = .ok () := by
    have hd : ¬ maxDomainVariables < l.d := Nat.not_lt.mpr hl.domain
    have hc := Nat.not_lt.mpr hl.dimensions.le
    simp [checkDimensions, hd, hc, pure, Except.pure]
  have size : checkLength .finalValues (2 ^ l.c) values.size = .ok () := by
    simp [checkLength, hv, pure, Except.pure]
  have all : ps.find? (fun x => decide (2 ^ l.d ≤ x)) = none := by
    rw [Array.find?_eq_none]
    intro x hx
    simp [hp x hx]
  rw [← finalCode_eq _ _ _ _ hl.dimensions.le hl.domain hv hp,
    ← compare_code (ps := ps) hf (by
      rw [finalCode_eq _ _ _ _ hl.dimensions.le hl.domain hv hp, Array.size_map])]
  simp only [checkFinal, dim, size, all, Bind.bind, Except.bind, pure, Except.pure]
  split <;> simp_all only [reduceCtorEq, throw, throwThe, MonadExceptOf.throw]

/-- The last code has one variable per closing round. -/
theorem Schedule.last_dimension {s : Schedule} (hv : s.valid) {i : Nat}
    (hi : i < s.levels.size) (last : i + 1 = s.levels.size) :
    s.levels[i].c = s.res := by
  have h := Schedule.valid_offset hv hi
  rw [last] at h
  exact Nat.add_left_cancel (h.trans (Schedule.valid_total hv).symm)

end BinaryJoltQed.Verifier.Whir
