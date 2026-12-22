import BinaryJoltQed.Verifier.Commitment.Whir.Draws
import BinaryJoltQed.Verifier.Commitment.Whir.Series

/-!
# Completing a partial list of challenges

At an early failure the verifier has drawn only a prefix of the scheduled challenges.
Completing that prefix lets the same event description cover both successful and failed runs.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript Codec

variable {α β γ : Type}

private def Fills (valid : α → Prop) (fields : α → List F128) :=
  ∀ input : List F128, ∃ x pad rest, valid x ∧ input ++ pad = fields x ++ rest

private theorem Fills.pair {P : α → Prop} {Q : β → Prop} {R : γ → Prop}
    {f : α → List F128} {g : β → List F128} {h : γ → List F128}
    (a : Fills P f) (b : Fills Q g) (join : α → β → γ)
    (build : ∀ x y, P x → Q y → R (join x y) ∧ h (join x y) = f x ++ g y) :
    Fills R h := by
  intro input
  obtain ⟨x, left, mid, hx, ex⟩ := a input
  obtain ⟨y, right, rest, hy, ey⟩ := b mid
  obtain ⟨ok, eq⟩ := build x y hx hy
  exact ⟨join x y, left ++ right, rest, ok, by
    rw [← List.append_assoc, ex, List.append_assoc, ey, eq, List.append_assoc]⟩

private theorem Fills.map {P : α → Prop} {Q : β → Prop} {f : α → List F128}
    {g : β → List F128} (a : Fills P f) (build : α → β)
    (h : ∀ x, P x → Q (build x) ∧ g (build x) = f x) : Fills Q g := by
  intro input
  obtain ⟨x, pad, rest, hx, eq⟩ := a input
  exact ⟨build x, pad, rest, (h x hx).1, by rw [(h x hx).2, eq]⟩

private theorem Fills.empty {P : α → Prop} {f : α → List F128} (x : α) (hx : P x)
    (he : f x = []) : Fills P f :=
  fun input => ⟨x, [], input, hx, by simp [he]⟩

private theorem Fills.list {P : α → β → Prop} {f : β → List F128}
    (step : ∀ x, Fills (P x) f) (xs : List α) :
    Fills (Aligned P xs) (List.flatMap f) := by
  induction xs with
  | nil => exact Fills.empty [] ⟨rfl, by simp⟩ rfl
  | cons x xs ih =>
    exact (step x).pair ih List.cons (fun _ _ hx hs => ⟨aligned_cons.mpr ⟨hx,hs⟩, rfl⟩)

private theorem fields (n : Nat) : Fills (fun xs : Array F128 => xs.size = n) Array.toList := by
  intro input
  let full := input ++ List.replicate n (0 : F128)
  have len : n ≤ full.length := by simp [full]
  exact ⟨(full.take n).toArray, List.replicate n 0, full.drop n,
    by simp [Nat.min_eq_left len], by rw [List.toList_toArray, List.take_append_drop]⟩

private theorem one : Fills (fun _ : F128 => True) (fun x => [x]) := by
  intro input
  cases input with
  | nil => exact ⟨0, [0], [], trivial, rfl⟩
  | cons x xs => exact ⟨x, [], xs, trivial, by simp⟩

private theorem optional (b : Bool) :
    Fills (fun x : Option F128 => x.isSome = b) Option.toList := by
  cases b with
  | false => exact Fills.empty none rfl rfl
  | true => exact one.map some (fun _ _ => ⟨rfl, rfl⟩)

private theorem challengeFields (b : Bool) :
    Fills (fun x : Challenge => x.isAffine = b) Challenge.toList := by
  cases b with
  | false => exact one.map Challenge.scalar (fun _ _ => ⟨rfl, rfl⟩)
  | true => exact one.pair one Challenge.affine (fun _ _ _ _ => ⟨rfl, rfl⟩)

private theorem rounds (l : Level) :
    Fills (fun xs : Array Challenge => xs.size = l.k ∧ ∀ c ∈ xs, c.isAffine = l.isJohnson)
      (fun xs => xs.toList.flatMap Challenge.toList) := by
  apply (Fills.list (P := fun (_ : Nat) c => c.isAffine = l.isJohnson)
    (fun _ => challengeFields l.isJohnson) (List.range l.k)).map List.toArray
  intro xs h
  refine ⟨⟨by simpa using h.length, ?_⟩, by simp⟩
  intro c hc
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem (List.mem_toArray.mp hc)
  exact h.atIndex i (by rw [← h.length]; exact hi)

private def seedList : Option (F128 × Option F128) → List F128
  | none => []
  | some (a, b) => a :: b.toList

private theorem seeds (i : Nat) (l : Level) :
    Fills (fun x : Option (F128 × Option F128) => (x.isSome ↔ 0 < i) ∧
      ∀ pair ∈ x, pair.2.isSome = l.isJohnson) seedList := by
  by_cases hi : 0 < i
  · apply one.pair (optional l.isJohnson) (fun a b => some (a,b))
    intro a b _ hb
    exact ⟨by simp [hi, hb], rfl⟩
  · exact Fills.empty none (by simp [hi]) rfl

private theorem levelFields (s : Schedule) (z : Level × Nat) :
    Fills (LevelDraws.Shaped s z.2 z.1) LevelDraws.flatten := by
  have left : Fills (fun p : Option (F128 × Option F128) × Array Challenge =>
      (p.1.isSome ↔ 0 < z.2) ∧ (∀ pair ∈ p.1, pair.2.isSome = z.1.isJohnson) ∧
      p.2.size = z.1.k ∧ ∀ c ∈ p.2, c.isAffine = z.1.isJohnson)
      (fun p => seedList p.1 ++ p.2.toList.flatMap Challenge.toList) :=
    (seeds z.2 z.1).pair (rounds z.1) Prod.mk
      (fun _ _ hx hy => ⟨⟨hx.1, hx.2, hy⟩, rfl⟩)
  have right : Fills (fun p : Array F128 × Array F128 =>
      p.1.size = s.samplesBefore (z.2+1) ∧ p.2.size = z.1.wordDraws)
      (fun p => p.1.toList ++ p.2.toList) :=
    (fields _).pair (fields _) Prod.mk (fun _ _ hx hy => ⟨⟨hx, hy⟩, rfl⟩)
  apply left.pair right (fun x y => ⟨x.1, x.2, y.1, y.2⟩)
  rintro ⟨se, rs⟩ ⟨ps, ws⟩ ⟨hl, hg, hr, hf⟩ ⟨hp, hw⟩
  refine ⟨⟨hl, hg, hr, hf, hp, hw⟩, ?_⟩
  rcases se with _ | ⟨a, b⟩ <;> simp [LevelDraws.flatten, seedList]

/-- Any list of draws and some shaped opening draws agree until one of them runs out. -/
theorem Draws.complete (s : Schedule) (input : List F128) :
    ∃ d pad rest, Draws.Shaped s d ∧ input ++ pad = d.flatten ++ rest := by
  have head : Fills (fun p : F128 × Option F128 => p.2.isSome ↔ 0 < s.commitSamples)
      (fun p => p.1 :: p.2.toList) :=
    one.pair (optional (decide (0 < s.commitSamples))) Prod.mk
      (fun _ _ _ h => ⟨by simp [h], rfl⟩)
  have body := Fills.list (P := fun z d => LevelDraws.Shaped s z.2 z.1 d)
    (levelFields s) s.levels.toList.zipIdx
  have tail : Fills (fun p : List LevelDraws × Array F128 =>
      Aligned (fun z d => LevelDraws.Shaped s z.2 z.1 d) s.levels.toList.zipIdx p.1 ∧
      p.2.size = s.res) (fun p => p.1.flatMap LevelDraws.flatten ++ p.2.toList) :=
    body.pair (fields _) Prod.mk (fun _ _ h k => ⟨⟨h,k⟩,rfl⟩)
  suffices Fills (Draws.Shaped s) Draws.flatten from this input
  apply head.pair tail (fun x y => ⟨x.1, x.2, y.1.toArray, y.2⟩)
  rintro ⟨a, g⟩ ⟨ls, cs⟩ h ⟨hs, hc⟩
  refine ⟨⟨h, by simpa using hs.length, ?_, hc⟩, by simp [Draws.flatten]⟩
  intro i hi
  have he := hs.atIndex i (by simpa using hi)
  rw [List.getElem_zipIdx, Nat.zero_add] at he
  simpa using he

end BinaryJoltQed.Verifier.Whir
