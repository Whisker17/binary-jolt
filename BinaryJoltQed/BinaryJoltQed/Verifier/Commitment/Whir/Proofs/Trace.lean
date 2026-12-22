import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Run
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Events

/-!
# WHIR transcript paths

A path fixes the answer to every draw. The duplex follows that path when it supplies those
answers and passes every active proof of work. Replay consumes the answers in the same order.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

variable {ε α β : Type}

/-- A successful branch of a transcript program with the indicated events, draws and output.
The checks at disabled sites have no event. -/
inductive Path : FS ε α → List Event → List F128 → α → Prop
  | pure (x : α) : Path (.pure x) [] [] x
  | absorb {m p es xs x} (tail : Path p es xs x) :
    Path (.absorb m p) (.absorb m :: es) xs x
  | draw {k : Vector F128 1 → FS ε α} {es xs x} (a : F128)
      (tail : Path (k ⟨#[a], rfl⟩) es xs x) :
    Path (.draw 1 k) (.draw [a] :: es) (a :: xs) x
  | disabled {p es xs x} (tail : Path p es xs x) : Path (.grind 0 none p) es xs x
  | grind {p es xs x bits n} (pos : 0 < bits) (ok : grindShape bits (some n))
      (tail : Path p es xs x) :
    Path (.grind bits (some n) p) (.grind bits n :: es) xs x

namespace Path

variable {p : FS ε α} {es : List Event} {xs : List F128} {x : α}

/-- Sequencing two successful paths concatenates both records. -/
theorem bind {k : α → FS ε β} {fs : List Event} {ys : List F128} {y : β}
    (h : Path p es xs x) (t : Path (k x) fs ys y) :
    Path (p >>= k) (es ++ fs) (xs ++ ys) y := by
  induction h with
  | pure => exact t
  | absorb _ ih => exact .absorb (ih t)
  | draw a _ ih => exact .draw a (ih t)
  | disabled _ ih => exact .disabled (ih t)
  | grind pos ok _ ih => exact .grind pos ok (ih t)

/-- The result of replay on a path is independent of all later draws. -/
theorem replay (h : Path p es xs x) (rest : List F128) :
    p.runReplay (xs ++ rest) = .ok (x, rest) := by
  induction h with
  | pure => rfl
  | absorb _ ih => exact ih
  | draw a _ ih =>
    rw [List.cons_append, FS.runReplay, ite_eq_left (by decide : drawFits 1)]
    simpa only [List.take_succ_cons, List.take_zero, List.length_cons, List.length_nil,
      List.drop_succ_cons, List.drop_zero, ↓reduceDIte] using ih
  | disabled _ ih => exact ih
  | grind _ ok _ ih => rw [FS.runReplay, ite_eq_left ok]; exact ih

private theorem follows_single {d f : Duplex} {a : F128} {events : List Event}
    (h : Follows d (.draw [a] :: events) f) :
    ∃ t, drawDuplex 1 d = .ok (⟨#[a], rfl⟩, t) ∧ Follows t events f := by
  suffices ∀ l, [a] = l → Follows d (.draw l :: events) f →
      ∃ t, drawDuplex 1 d = .ok (⟨#[a], rfl⟩, t) ∧ Follows t events f from this _ rfl h
  intro l hl h
  cases h with
  | @draw _ count v next _ _ hd ht =>
    have hc : count = 1 := by simpa using congrArg List.length hl.symm
    subst count
    have hv : v = ⟨#[a], rfl⟩ := Vector.toList_inj.mp hl.symm
    exact ⟨next, hv ▸ hd, ht⟩

private theorem array_cons (a : F128) (l : List F128) :
    (a :: l).toArray = #[a] ++ l.toArray := by
  apply Array.toList_inj.mp
  simp

private theorem complete (h : Path p es xs x) {d f : Duplex} (acc : Array F128)
    (hf : Follows d es f) :
    p.runDuplexFrom d acc = .ok (x, f, acc ++ xs.toArray) ∧ observed p d = es := by
  induction h generalizing d acc with
  | pure => cases hf; simp [FS.runDuplexFrom, observed]
  | absorb _ ih =>
    cases hf with
    | absorb ht =>
      obtain ⟨hr, he⟩ := ih acc ht
      exact ⟨hr, congrArg (List.cons _) he⟩
  | @draw k events tail out a _ ih =>
    obtain ⟨t, hd, ht⟩ := follows_single hf
    obtain ⟨hr, he⟩ := ih (acc ++ #[a]) ht
    simp only [FS.runDuplexFrom, observed, hd, he, hr]
    rw [array_cons a tail, Array.append_assoc]
    exact ⟨rfl, rfl⟩
  | disabled _ ih => exact ih acc hf
  | grind pos ok _ ih =>
    cases hf with
    | grind _ hg ht =>
      obtain ⟨hr, he⟩ := ih acc ht
      simp [FS.runDuplexFrom, observed, hg, hr, he]

private theorem sound (h : Path p es xs x) {d f : Duplex} (acc : Array F128)
    (hr : p.runDuplexFrom d acc = .ok (x, f, acc ++ xs.toArray)) :
    Follows d es f ∧ observed p d = es := by
  induction h generalizing d acc with
  | pure =>
    simp only [FS.runDuplexFrom, Except.ok.injEq, Prod.mk.injEq] at hr
    rw [hr.2.1]
    exact ⟨.nil, rfl⟩
  | absorb _ ih =>
    obtain ⟨hf, he⟩ := ih acc hr
    exact ⟨.absorb hf, congrArg (List.cons _) he⟩
  | @draw k events tail out a _ ih =>
    rw [FS.runDuplexFrom] at hr
    cases hd : drawDuplex 1 d with
    | error => rw [hd] at hr; contradiction
    | ok pair =>
      obtain ⟨v, next⟩ := pair
      rw [hd] at hr
      change (k v).runDuplexFrom next (acc ++ v.toArray) =
        .ok (out, f, acc ++ (a :: tail).toArray) at hr
      obtain ⟨ys, hy, _⟩ := FS.runReplay_of_runDuplexFrom _ [] hr
      have hv : v = ⟨#[a], rfl⟩ := by
        have eq := congrArg Array.toList hy
        simp only [Array.toList_append, List.append_assoc,
          List.append_cancel_left_eq] at eq
        apply Vector.toList_inj.mp
        exact (List.append_inj (show [a] ++ tail = v.toList ++ ys.toList from eq)
          (by simp)).1.symm
      subst v
      have htail := ih (d := next) (acc ++ #[a]) (by
        rw [array_cons a tail, ← Array.append_assoc] at hr
        exact hr)
      refine ⟨.draw hd htail.1, ?_⟩
      simp [observed, hd, htail.2]
  | disabled _ ih => exact ih acc hr
  | @grind _ _ _ _ bits n pos ok _ ih =>
    rw [FS.runDuplexFrom] at hr
    cases hg : grindDuplex bits (some n) d with
    | error => rw [hg] at hr; contradiction
    | ok next =>
      rw [hg] at hr
      obtain ⟨hf, he⟩ := ih (d := next) acc hr
      exact ⟨.grind pos hg hf, by simp [observed, hg, he]⟩

/-- A duplex run with the given result and draws follows exactly the path's events. -/
theorem duplex (h : Path p es xs x) {d f : Duplex} {cs : Array F128} (hc : cs.toList = xs) :
    p.runDuplex d = .ok (x, f, cs) ↔ Follows d es f ∧ observed p d = es := by
  subst xs
  constructor
  · intro hr
    exact h.sound #[] (by simpa [FS.runDuplex] using hr)
  · rintro ⟨hf, _⟩
    simpa [FS.runDuplex] using (h.complete #[] hf).1

/-- If the duplex supplies the prescribed draws and passes the checks, the program succeeds. -/
theorem run (h : Path p es xs x) {d f : Duplex} {cs : Array F128} (hc : cs.toList = xs)
    (hf : Follows d es f) : p.runDuplex d = .ok (x, f, cs) := by
  subst xs
  simpa [FS.runDuplex] using (h.complete #[] hf).1

/-- An empty field block makes no transcript call. -/
theorem fields (vs : Array F128) : Path (absorbFields vs) (fieldsEvent vs) [] () := by
  unfold absorbFields fieldsEvent
  split
  · exact .pure ()
  · exact .absorb (.pure ())

/-- The program draws one field element at a time. -/
theorem elements (xs : Array F128) : Path (drawElements xs.size) (drawEvents xs.toList)
    xs.toList xs := by
  suffices ∀ l : List F128, Path (drawElements l.length) (drawEvents l) l l.toArray by
    simpa using this xs.toList
  intro l
  induction l with
  | nil => exact .pure #[]
  | cons a l ih =>
    rw [List.length_cons, drawElements, array_cons]
    have ht := ih.bind (k := fun zs => FS.pure (#[a] ++ zs)) (Path.pure (#[a] ++ l.toArray))
    rw [List.append_nil, List.append_nil] at ht
    exact .draw a ht

end Path

end BinaryJoltQed.Verifier.Whir
