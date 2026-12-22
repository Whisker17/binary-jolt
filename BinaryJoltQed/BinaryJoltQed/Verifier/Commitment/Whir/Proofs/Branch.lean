import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Trace

/-!
# Branches that can fail a local check

A branch records the events and draws for a proposed opening. Its proposition describes
success. A local rejection may stop it before all of the scheduled events. The remaining
draws can then take arbitrary values.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

variable {ε α β : Type}

/-- An execution with fixed answers to the draws. A failed local check prevents the rest of
the branch from running. -/
inductive Branch : FS ε α → List Event → List F128 → Prop → α → Prop
  | pure {x C} (h : C) : Branch (.pure x) [] [] C x
  | fail {e es xs C x} (h : ¬C) : Branch (.fail e) es xs C x
  | absorb {m p es xs C x} (tail : Branch p es xs C x) :
    Branch (.absorb m p) (.absorb m :: es) xs C x
  | draw {k : Vector F128 1 → FS ε α} {es xs C x} (a : F128)
      (tail : Branch (k ⟨#[a], rfl⟩) es xs C x) :
    Branch (.draw 1 k) (.draw [a] :: es) (a :: xs) C x
  | disabled {p es xs C x} (tail : Branch p es xs C x) : Branch (.grind 0 none p) es xs C x
  | grind {p es xs C x bits n} (pos : 0 < bits) (ok : grindShape bits (some n))
      (tail : Branch p es xs C x) :
    Branch (.grind bits (some n) p) (.grind bits n :: es) xs C x

variable {p : FS ε α} {es : List Event} {xs : List F128} {x : α} {C D : Prop}

/-- A path has no failed local check. -/
theorem Path.branch (h : Path p es xs x) (hc : C) : Branch p es xs C x := by
  induction h with
  | pure => exact .pure hc
  | absorb _ ih => exact .absorb ih
  | draw a _ ih => exact .draw a ih
  | disabled _ ih => exact .disabled ih
  | grind pos ok _ ih => exact .grind pos ok ih

/-- An accepted branch gives a successful path. -/
theorem Branch.path (h : Branch p es xs C x) (hc : C) : Path p es xs x := by
  induction h with
  | pure => exact .pure _
  | fail no => exact (no hc).elim
  | absorb _ ih => exact .absorb (ih hc)
  | draw a _ ih => exact .draw a (ih hc)
  | disabled _ ih => exact .disabled (ih hc)
  | grind pos ok _ ih => exact .grind pos ok (ih hc)

/-- A branch needs its continuation only if its own checks pass. -/
theorem Branch.bind {k : α → FS ε β} {fs : List Event} {ys : List F128} {y : β}
    (h : Branch p es xs C x) (t : C → Branch (k x) fs ys D y) :
    Branch (p >>= k) (es ++ fs) (xs ++ ys) (C ∧ D) y := by
  induction h with
  | pure hc => rw [and_iff_right hc]; exact t hc
  | fail no => exact .fail (fun h => no h.1)
  | absorb _ ih => exact .absorb (ih t)
  | draw a _ ih => exact .draw a (ih t)
  | disabled _ ih => exact .disabled (ih t)
  | grind pos ok _ ih => exact .grind pos ok (ih t)

/-- Prepending a successful path leaves the continuation's checks unchanged. -/
theorem Path.thenBranch {k : α → FS ε β} {fs : List Event} {ys : List F128} {y : β}
    (h : Path p es xs x) (t : Branch (k x) fs ys D y) :
    Branch (p >>= k) (es ++ fs) (xs ++ ys) D y := by
  simpa only [true_and] using (h.branch trivial).bind (k := k) (fun _ => t)

/-- Appending a local check contributes no events or answers. -/
theorem Path.thenCheck {k : α → FS ε β} {y : β} (h : Path p es xs x)
    (t : Branch (k x) [] [] D y) : Branch (p >>= k) es xs D y := by
  simpa only [List.append_nil] using h.thenBranch (k := k) t

/-- A check determines its branch once its success condition and unique result are known. -/
theorem Branch.check {q : Except Error α} (ok : ∀ y, q = .ok y ↔ C ∧ y = x) :
    Branch (liftCheck q) [] [] C x := by
  cases h : q with
  | error e =>
    exact .fail fun hc => by have he := (ok x).mpr ⟨hc, rfl⟩; rw [h] at he; contradiction
  | ok y =>
    obtain ⟨hc, rfl⟩ := (ok y).mp h
    exact .pure hc

/-- If the supplied answers agree up to the end of either list, successful replay reaches
the end of the branch, passes all its checks and consumes its entire draw list. -/
theorem Branch.replay {input rest pad extra : List F128} {y : α} (h : Branch p es xs C x)
    (agree : input ++ pad = xs ++ extra) (run : p.runReplay input = .ok (y, rest)) :
    C ∧ y = x ∧ input = xs ++ rest := by
  induction h generalizing input with
  | pure hc =>
    simp only [FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at run
    exact ⟨hc, run.1.symm, run.2⟩
  | fail => contradiction
  | absorb _ ih | disabled _ ih => exact ih agree run
  | grind _ ok _ ih =>
    rw [FS.runReplay, ite_eq_left ok] at run
    exact ih agree run
  | draw a _ ih =>
    cases input with
    | nil => contradiction
    | cons b bs =>
      obtain ⟨rfl, he⟩ := List.cons.inj agree
      obtain ⟨hc, hy, eq⟩ := ih he run
      exact ⟨hc, hy, congrArg (List.cons _) eq⟩

/-- The answers in the draw events of a run so far. -/
def answers (events : List Event) : List F128 :=
  events.flatMap fun event => match event with
    | .draw values => values
    | _ => []

private theorem prepend {es fs : List Event} (a : Event) (h : es <+: fs) :
    a :: es <+: a :: fs := by
  obtain ⟨tail, rfl⟩ := h
  exact ⟨tail, rfl⟩

/-- Matching the observed draws suffices to identify the events, even at a rejection.
The only possible transcript error is a failed active proof of work. -/
theorem Branch.observe {start : Duplex} {pad extra : List F128} (h : Branch p es xs C x)
    (agree : answers (observed p start) ++ pad = xs ++ extra) :
    observed p start <+: es ∧
      ∀ (acc : Array F128) (e : TranscriptError),
        p.runDuplexFrom start acc = .error (.transcript e) →
          e = .grindRejected ∧ active (observed p start) ≠ [] := by
  induction h generalizing start with
  | pure | fail => exact ⟨List.nil_prefix, fun _ _ h => by simp [FS.runDuplexFrom] at h⟩
  | @absorb m _ _ _ _ _ _ ih =>
    obtain ⟨pre, err⟩ := ih (start := start.absorb m.encode) agree
    exact ⟨prepend _ pre, err⟩
  | disabled _ ih => exact ih agree
  | @draw k events tail cond out a _ ih =>
    obtain ⟨v, t, hd⟩ : ∃ v t, drawDuplex 1 start = .ok (v, t) := by
      unfold drawDuplex
      rw [ite_eq_left (by decide : drawFits 1)]
      exact ⟨_, _, rfl⟩
    rw [observed, hd] at agree ⊢
    change v.toList ++ answers (observed (k v) t) ++ pad = [a] ++ (tail ++ extra) at agree
    rw [List.append_assoc] at agree
    obtain ⟨hv, ha⟩ := List.append_inj agree (by simp)
    have eq : v = ⟨#[a], rfl⟩ := Vector.toList_inj.mp hv
    subst v
    obtain ⟨pre, err⟩ := ih (start := t) ha
    refine ⟨prepend _ pre, fun acc e hr => ?_⟩
    rw [FS.runDuplexFrom, hd] at hr
    exact err _ e hr
  | @grind prog events tail cond out bits n pos ok _ ih =>
    rw [observed] at agree ⊢
    cases hg : grindDuplex bits (some n) start with
    | error err =>
      have reject : err = .grindRejected := by
        simp only [grindDuplex, ok, ite_true] at hg
        split at hg <;> cases hg
        rfl
      subst err
      refine ⟨⟨events, rfl⟩, fun acc e hr => ?_⟩
      rw [FS.runDuplexFrom, hg] at hr
      cases hr
      exact ⟨rfl, by simp [active]⟩
    | ok next =>
      rw [hg] at agree
      obtain ⟨pre, err⟩ := ih (start := next) agree
      refine ⟨prepend _ pre, fun acc e hr => ?_⟩
      rw [FS.runDuplexFrom, hg] at hr
      exact ⟨(err _ e hr).1, by simp [active]⟩

end BinaryJoltQed.Verifier.Whir
