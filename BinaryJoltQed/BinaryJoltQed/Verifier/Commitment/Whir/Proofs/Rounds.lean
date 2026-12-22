import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Levels
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Trace
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Accepts
import BinaryJoltQed.Verifier.Commitment.Whir.Fold

/-!
# Fold and closing rounds

Both runs draw the first coordinate of each challenge into the final point. A fold also
records the full challenges for the leaf fold.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

variable {α β : Type}

/-- A final pure operation changes just the result. -/
theorem Path.ret {p : FS Error α} {es xs x} (h : Path p es xs x) (f : α → β) :
    Path (p >>= fun z => FS.pure (f z)) es xs (f x) := by
  simpa only [List.append_nil] using
    h.bind (k := fun z => FS.pure (f z)) (Path.pure (f x))

/-- A scheduled check consumes no draws and contributes its nonce at positive difficulty. -/
theorem Path.site {bits : Nat} {nonce : Option UInt32} (site : Site)
    (bound : bits ≤ maxScheduleBits) (shape : NonceOk bits nonce) :
    Path (checkSite bits nonce site) (grindEvent bits nonce) [] () := by
  have ok : checkNonce bits nonce site = .ok () := by
    simp [checkNonce, nonceOk_iff.mpr shape, Pure.pure, Except.pure]
  rw [checkSite, ok]
  cases nonce with
  | none =>
    change bits = 0 at shape
    subst bits
    exact .disabled (.pure ())
  | some n =>
    obtain ⟨pos, small⟩ := (show 0 < bits ∧ n.toNat < 2^(bits+7) from shape)
    rw [grindEvent, ite_eq_right (Nat.ne_of_gt pos)]
    have hg : grindShape bits (some n.toUInt64) := by
      simp only [grindShape, Bool.and_eq_true, decide_eq_true_eq, maxPowBits]
      unfold maxScheduleBits at bound
      have eq : n.toUInt64.toNat = n.toNat := by simp
      rw [eq]
      refine ⟨⟨pos, Nat.ble_eq_true_of_le (Nat.le_trans bound (by decide : 20 ≤ 57))⟩, ?_⟩
      exact Nat.le_sub_one_of_lt small
    exact .grind pos hg (.pure ())

/-- The two possible round forms draw exactly the fields of their challenge. -/
theorem Path.round {bits : Nat} {n : Option UInt32} {r : Round} {c : Challenge}
    (σ : F128) (site : Site) (hb : bits ≤ maxScheduleBits) (hn : NonceOk bits n)
    (form : r.isAffine = c.isAffine) :
    Path (roundStep σ r n bits site)
      (fieldsEvent r.fields ++ grindEvent bits n ++ drawEvents c.toList)
      c.toList (claimSpec σ r c, c) := by
  have step := Path.site site hb hn
  have ev : fieldsEvent r.fields = [.absorb (.fields r.fields)] := by cases r <;> rfl
  rw [ev, List.append_assoc, List.cons_append, List.nil_append, roundStep]
  refine .absorb ?_
  refine step.bind (fs := drawEvents c.toList) (ys := c.toList) ?_
  have eq := nextClaim_eq σ r c
  rw [ite_eq_left form] at eq
  have done : Path (match nextClaim σ r c with
      | some next => FS.pure (next, c)
      | none => failWith (.shape .rounds (slots c.isAffine) r.fields.size : Error))
      [] [] (claimSpec σ r c, c) := by rw [eq]; exact .pure _
  cases r <;> cases c <;> try contradiction
  · rename_i a
    exact .draw a done
  · rename_i a b
    exact .draw a (.draw b done)

namespace RoundRun

local instance : Inhabited Round := ⟨.scalar 0 0⟩
local instance : Inhabited Challenge := ⟨.scalar 0⟩

private theorem map_array (cs : Array Challenge) :
    (cs.toList.map Challenge.a).toArray = cs.map Challenge.a := by
  apply Array.toList_inj.mp
  simp

/-- The state update after a list of rounds. -/
def result (fold : Bool) (w : Walk) (rs : List Round) (cs : List Challenge) : Walk :=
  { w with
    sigma := (rs.zip cs).foldl (fun σ p => claimSpec σ p.1 p.2) w.sigma
    q := w.q ++ (cs.map Challenge.a).toArray
    lane := if fold then w.lane ++ cs.toArray else w.lane }

private def update (fold : Bool) (w : Walk) (p : F128 × Challenge) : Walk :=
  { w with sigma := p.1, q := w.q.push p.2.a
           lane := if fold then w.lane.push p.2 else w.lane }

private theorem cons (fold : Bool) (w : Walk) (r : Round) (c : Challenge)
    (rs : List Round) (cs : List Challenge) :
    result fold w (r :: rs) (c :: cs) =
      result fold (update fold w (claimSpec w.sigma r c, c)) rs cs := by
  have arr {α : Type} (a : Array α) (b : α) (bs : List α) :
      a ++ (b :: bs).toArray = a.push b ++ bs.toArray := by
    apply Array.toList_inj.mp
    simp
  cases fold <;> simp only [result, update, List.zip_cons_cons, List.foldl_cons,
    List.map_cons, Bool.false_eq_true, ↓reduceIte, arr]

private def action (fold : Bool) (site : Nat → Site) (rs : Array Round)
    (ns : Array (Option UInt32)) (w : Walk) (z : Nat × Nat) : FS Error Walk := do
  let pair ← roundStep w.sigma (rs.getD z.2 (.scalar 0 0)) (ns.getD z.2 none) z.1 (site z.2)
  pure (update fold w pair)

private def events (bs : Array Nat) (rs : Array Round) (ns : Array (Option UInt32))
    (cs : Array Challenge) (i : Nat) : List Event :=
  fieldsEvent ((rs[i]?.map Round.fields).getD #[]) ++ grindEvent bs[i]! ns[i]! ++
    drawEvents ((cs[i]?.map Challenge.toList).getD [])

private theorem traverse (fold : Bool) (site : Nat → Site) (rs : Array Round)
    (ns : Array (Option UInt32)) (cs : Array Challenge) (bs : Array Nat) (w : Walk)
    (zs : List (Nat × Nat)) (ok : ∀ z ∈ zs, ∀ w,
      Path (action fold site rs ns w z) (events bs rs ns cs z.2) cs[z.2]!.toList
        (update fold w (claimSpec w.sigma rs[z.2]! cs[z.2]!, cs[z.2]!))) :
    Path (zs.foldlM (action fold site rs ns) w)
      (zs.flatMap fun z => events bs rs ns cs z.2)
      ((zs.map fun z => cs[z.2]!).flatMap Challenge.toList)
      (result fold w (zs.map fun z => rs[z.2]!) (zs.map fun z => cs[z.2]!)) := by
  induction zs generalizing w with
  | nil =>
    have eq : result fold w [] [] = w := by simp [result]
    simp only [List.map_nil, eq]
    exact .pure _
  | cons z zs ih =>
    rw [List.foldlM_cons, List.flatMap_cons, List.map_cons, List.flatMap_cons,
      List.map_cons, cons]
    exact (ok z List.mem_cons_self w).bind (ih _ (fun a ha => ok a (List.mem_cons_of_mem _ ha)))

private theorem entries {α : Type} [Inhabited α] (a : Array α) (bs : Array Nat)
    (h : a.size = bs.size) :
    (bs.toList.zipIdx.map fun z => a[z.2]!) = a.toList := by
  apply List.ext_getElem (by simp [h])
  intro i hi hj
  simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add, Array.getElem_toList]
  rw [getElem!_pos a i (by simpa using hj)]

private theorem run (fold : Bool) (site : Nat → Site) (rs : Array Round)
    (ns : Array (Option UInt32)) (cs : Array Challenge) (bs : Array Nat) (w : Walk)
    (hr : rs.size = bs.size) (hn : ns.size = bs.size) (hc : cs.size = bs.size)
    (ok : ∀ i (hi : i < bs.size), bs[i] ≤ maxScheduleBits ∧
      NonceOk bs[i] (ns[i]'(by omega)) ∧ (rs[i]'(by omega)).isAffine = (cs[i]'(by omega)).isAffine) :
    Path (bs.toList.zipIdx.foldlM (action fold site rs ns) w)
      (roundEvents bs rs ns cs) (cs.toList.flatMap Challenge.toList)
      (result fold w rs.toList cs.toList) := by
  have path := traverse fold site rs ns cs bs w bs.toList.zipIdx (by
    intro z hz v
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hz
    have h : i < bs.size := by simpa using hi
    have ir : i < rs.size := by omega
    have inonce : i < ns.size := by omega
    have ic : i < cs.size := by omega
    obtain ⟨hb, hnonce, form⟩ := ok i h
    have one := (Path.round v.sigma (site i) hb hnonce form).ret (update fold v)
    simp only [List.getElem_zipIdx, Nat.zero_add, Array.getElem_toList, action, events,
      getElem!_pos bs i h, getElem!_pos rs i ir, getElem!_pos ns i inonce, getElem!_pos cs i ic,
      Array.getD, Array.getElem?_eq_getElem ir,
      Array.getElem?_eq_getElem ic, Option.map_some, Option.getD_some, ir, inonce, ↓reduceDIte]
    exact one)
  have indices : bs.toList.zipIdx.map Prod.snd = List.range rs.size := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range', Array.length_toList, hr]
  rw [entries _ _ hr, entries _ _ hc] at path
  rw [roundEvents, ← indices, List.flatMap_map]
  exact path

/-- The fold records the entering claim, then appends the lane and the point coordinates. -/
theorem fold {s : Schedule} (t : TypedOpening) (d : Draws)
    (hv : s.valid) (hp : t.proof.Shaped s) (hd : d.Shaped s)
    (i : Nat) (hi : i < s.levels.size) (w : Walk) :
    let p := t.proof.levels[i]!
    let a := d.levels[i]!
    Path (foldLevel (typedSource t) i s.levels[i] w)
      (roundEvents s.levels[i].foldBits p.rounds p.roundNonces a.rounds)
      (a.rounds.toList.flatMap Challenge.toList)
      { w with sigma := claimRounds w.sigma p.rounds a.rounds
               batched := w.batched.push w.sigma, lane := a.rounds
               q := w.q ++ a.rounds.map Challenge.a } := by
  have pi : i < t.proof.levels.size := by rw [hp.levels]; exact hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have p := hp.level i hi
  have a := hd.level i hi
  have hk := Schedule.fold_count hv (l := s.levels[i]) (by simp [Array.getElem_mem])
  let v := {w with batched := w.batched.push w.sigma, lane := #[]}
  have path := run true (fun j => ⟨.fold,i,j⟩) _ _ _ _ v (p.rounds.trans hk.symm)
    (p.nonces.trans hk.symm) (a.rounds.trans hk.symm) (by
      intro j hj
      have hn := p.roundNonce j (by omega)
      rw [getElem!_pos s.levels[i].foldBits j hj] at hn
      refine ⟨?_, hn, (p.forms _ (Array.getElem_mem _)).trans (a.forms _ (Array.getElem_mem _)).symm⟩
      exact (Schedule.limits hv i hi).folds j hj)
  dsimp only
  rw [getElem!_pos d.levels i di]
  simp only [result, v, ↓reduceIte, Array.empty_append, Array.toArray_toList,
    map_array] at path
  unfold foldLevel
  simp only [typedSource, getElem!_pos t.proof.levels i pi, bind, FS.bind, pure]
  exact path

/-- Scalar closing rounds append their draws without changing the last fold lane. -/
theorem closing {s : Schedule} (t : TypedOpening) (d : Draws)
    (hv : s.valid) (hp : t.proof.Shaped s) (hd : d.Shaped s) (w : Walk) :
    Path (closingRounds (typedSource t) s w)
      (roundEvents s.closingBits t.proof.closingRounds t.proof.closingNonces (d.closing.map .scalar))
      d.closing.toList
      {w with sigma := claimRounds w.sigma t.proof.closingRounds (d.closing.map .scalar)
              q := w.q ++ d.closing} := by
  have path := run false (fun j => ⟨.closing,s.levels.size,j⟩) t.proof.closingRounds
    t.proof.closingNonces (d.closing.map .scalar) s.closingBits w hp.closing hp.closingNonces
    (by rw [Array.size_map, hd.closing]; rfl) (by
      intro j hj
      refine ⟨?_, hp.closingNonce j hj, ?_⟩
      · simp only [Schedule.valid, Bool.and_eq_true] at hv
        have all : ∀ j (hj : j < s.closingBits.size), s.closingBits[j] ≤ maxScheduleBits := by
          simpa using hv.1.2
        exact all j hj
      · rw [Array.getElem_map, hp.closingForms _ (Array.getElem_mem _)]
        rfl)
  have flat : (d.closing.map Challenge.scalar).toList.flatMap Challenge.toList = d.closing.toList := by
    simp [List.flatMap_map, Challenge.toList]
  have coord : (d.closing.map Challenge.scalar).map Challenge.a = d.closing := by
    simp [Array.map_map, Function.comp_def, Challenge.a]
  rw [flat] at path
  simp only [result, Bool.false_eq_true, ↓reduceIte, map_array,
    coord] at path
  exact path

end RoundRun

end BinaryJoltQed.Verifier.Whir
