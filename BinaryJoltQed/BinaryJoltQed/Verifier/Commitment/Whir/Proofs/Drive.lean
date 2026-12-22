import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Branch

/-!
# Running two programs up to the same transcript event

Between reads the two walks perform the same transcript operations. If the observed
answers agree with the proposed challenges, the programs reach the next read together
or reject the same proof of work.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript

variable {ε δ α β γ η : Type}

/-- A common path up to two continuations. The programs may have different result and
error types. -/
inductive Drive : FS ε α → FS δ β → List Event → List F128 → FS ε α → FS δ β → Prop
  | stop (p q) : Drive p q [] [] p q
  | absorb {m p q es xs u v} (tail : Drive p q es xs u v) :
    Drive (.absorb m p) (.absorb m q) (.absorb m :: es) xs u v
  | draw {k : Vector F128 1 → FS ε α} {l : Vector F128 1 → FS δ β} {es xs u v} (a : F128)
      (tail : Drive (k ⟨#[a],rfl⟩) (l ⟨#[a],rfl⟩) es xs u v) :
    Drive (.draw 1 k) (.draw 1 l) (.draw [a] :: es) (a :: xs) u v
  | disabled {p q es xs u v} (tail : Drive p q es xs u v) :
    Drive (.grind 0 none p) (.grind 0 none q) es xs u v
  | grind {p q es xs u v bits n} (pos : 0 < bits) (ok : grindShape bits (some n))
      (tail : Drive p q es xs u v) :
    Drive (.grind bits (some n) p) (.grind bits (some n) q) (.grind bits n :: es) xs u v

namespace Drive

variable {p u : FS ε α} {q v : FS δ β} {es fs : List Event} {xs ys : List F128}

/-- Either program can supply the observed answers. -/
theorem flip (h : Drive p q es xs u v) : Drive q p es xs v u := by
  induction h with
  | stop => exact .stop _ _
  | absorb _ ih => exact .absorb ih
  | draw a _ ih => exact .draw a ih
  | disabled _ ih => exact .disabled ih
  | grind pos ok _ ih => exact .grind pos ok ih

/-- Changing the continuations at the end leaves all preceding operations unchanged. -/
theorem bind (h : Drive p q es xs u v) (k : α → FS ε γ) (l : β → FS δ η) :
    Drive (p >>= k) (q >>= l) es xs (u >>= k) (v >>= l) := by
  induction h with
  | stop => exact .stop _ _
  | absorb _ ih => exact .absorb ih
  | draw a _ ih => exact .draw a ih
  | disabled _ ih => exact .disabled ih
  | grind pos ok _ ih => exact .grind pos ok ih

/-- Common paths compose by concatenating their event and answer lists. -/
theorem append {a : FS ε α} {b : FS δ β} (h : Drive p q es xs u v)
    (t : Drive u v fs ys a b) : Drive p q (es ++ fs) (xs ++ ys) a b := by
  induction h with
  | stop => exact t
  | absorb _ ih => exact .absorb (ih t)
  | draw a _ ih => exact .draw a (ih t)
  | disabled _ ih => exact .disabled (ih t)
  | grind pos ok _ ih => exact .grind pos ok (ih t)

/-- Lifting a successful transcript path into the stream leaves the cursor fixed. -/
theorem lift {p : FS Error α} {x : α} (h : Path p es xs x) (c : Stream.Cursor) :
    Drive ((StateT.lift (p.mapError WalkError.check) : Streaming α).run c) p es xs
      (.pure (x,c)) (.pure x) := by
  induction h with
  | pure => exact .stop _ _
  | absorb _ ih => exact .absorb ih
  | draw a _ ih => exact .draw a ih
  | disabled _ ih => exact .disabled ih
  | grind pos ok _ ih => exact .grind pos ok ih

/-- The path fixes all the answers in its event list. -/
theorem fields (h : Drive p q es xs u v) : answers es = xs := by
  induction h with
  | stop => rfl
  | absorb _ ih | disabled _ ih | grind _ _ _ ih => exact ih
  | draw a _ ih => exact congrArg (List.cons a) ih

/-- Either both programs reach their continuations at the same state, or their common
event prefix ends with the rejected nonce. -/
def Outcome (p : FS ε α) (q : FS δ β) (es : List Event) (u : FS ε α) (v : FS δ β)
    (d : Duplex) (acc : Array F128) : Prop :=
  (∃ t cs,
    p.runDuplexFrom d acc = u.runDuplexFrom t cs ∧
    q.runDuplexFrom d acc = v.runDuplexFrom t cs ∧
    observed p d = es ++ observed u t ∧ observed q d = es ++ observed v t) ∨
  (p.runDuplexFrom d acc = .error (.transcript .grindRejected) ∧
    q.runDuplexFrom d acc = .error (.transcript .grindRejected) ∧
    observed q d = observed p d ∧
    ∃ before bits n after, es = before ++ .grind bits n :: after ∧
      observed p d = before ++ [.grind bits n])

private theorem cons {d t : Duplex} {acc cs : Array F128} {a : Event}
    {p' : FS ε α} {q' : FS δ β} (h : Outcome p' q' es u v t cs)
    (ep : p.runDuplexFrom d acc = p'.runDuplexFrom t cs)
    (eq : q.runDuplexFrom d acc = q'.runDuplexFrom t cs)
    (op : observed p d = a :: observed p' t)
    (oq : observed q d = a :: observed q' t) :
    Outcome p q (a :: es) u v d acc := by
  unfold Outcome
  rw [ep,eq,op,oq]
  rcases h with ⟨f,ds,hp,hq,sp,sq⟩ | ⟨hp,hq,same,pre,b,n,post,he,ho⟩
  · exact .inl ⟨f,ds,hp,hq,congrArg (List.cons a) sp,congrArg (List.cons a) sq⟩
  · exact .inr ⟨hp,hq,congrArg (List.cons a) same,a::pre,b,n,post,
      congrArg (List.cons a) he,congrArg (List.cons a) ho⟩

/-- If either the path or the observed answers end first, the available answers suffice. -/
theorem run (h : Drive p q es xs u v) {d : Duplex} (acc : Array F128)
    {pad extra : List F128} (agree : answers (observed p d) ++ pad = xs ++ extra) :
    Outcome p q es u v d acc := by
  induction h generalizing d acc with
  | stop => exact .inl ⟨d,acc,rfl,rfl,rfl,rfl⟩
  | @absorb m _ _ _ _ _ _ _ ih =>
    exact cons (ih (d := d.absorb m.encode) acc agree) rfl rfl rfl rfl
  | disabled _ ih => exact ih acc agree
  | @draw k l events tail out other a _ ih =>
    obtain ⟨z,t,hd⟩ : ∃ z t, drawDuplex 1 d = .ok (z,t) := by
      unfold drawDuplex
      rw [ite_eq_left (by decide : drawFits 1)]
      exact ⟨_,_,rfl⟩
    rw [observed,hd] at agree
    change z.toList ++ answers (observed (k z) t) ++ pad = [a] ++ (tail ++ extra) at agree
    rw [List.append_assoc] at agree
    obtain ⟨hz,ha⟩ := List.append_inj agree (by simp)
    have eq : z = ⟨#[a],rfl⟩ := Vector.toList_inj.mp hz
    subst z
    refine cons (ih (d := t) (acc ++ #[a]) ha) ?_ ?_ ?_ ?_
    · rw [FS.runDuplexFrom,hd]
    · rw [FS.runDuplexFrom,hd]
    · rw [observed,hd]; rfl
    · rw [observed,hd]; rfl
  | @grind p q events tail out other bits n pos ok _ ih =>
    cases hg : grindDuplex bits (some n) d with
    | error e =>
      have reject : e = .grindRejected := by
        simp only [grindDuplex,ok,ite_true] at hg
        split at hg <;> cases hg
        rfl
      subst e
      exact .inr ⟨by rw [FS.runDuplexFrom,hg], by rw [FS.runDuplexFrom,hg],
        by simp [observed,hg],[],bits,n,events,rfl,by simp [observed,hg]⟩
    | ok t =>
      rw [observed,hg] at agree
      refine cons (ih (d := t) acc agree) ?_ ?_ ?_ ?_
      · rw [FS.runDuplexFrom,hg]
      · rw [FS.runDuplexFrom,hg]
      · rw [observed,hg]; rfl
      · rw [observed,hg]; rfl

end Drive

end BinaryJoltQed.Verifier.Whir.OrderedProof
