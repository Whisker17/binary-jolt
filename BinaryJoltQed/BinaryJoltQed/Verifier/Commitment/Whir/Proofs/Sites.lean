import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout
import BinaryJoltQed.Verifier.Commitment.Whir.Schedule

/-!
# Active sites in the opening transcript

A zero difficulty contributes no event. Filtering the schedule by positive difficulty
therefore commutes with taking the active events of the walk.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

namespace Sites

private def enabled (ss : List (Site × Nat)) := ss.filter fun s => s.2 ≠ 0

private def Tracks (p : Opening) (es : List Event) (ss : List (Site × Nat)) : Prop :=
  (∀ s ∈ enabled ss, (p.nonceAt s.1).isSome) ∧
    active es = (enabled ss).map fun s => (s.2, ((p.nonceAt s.1).getD 0).toUInt64)

private theorem append {p es fs ss ts} (h : Tracks p es ss) (k : Tracks p fs ts) :
    Tracks p (es ++ fs) (ss ++ ts) := by
  have eq : enabled (ss ++ ts) = enabled ss ++ enabled ts := List.filter_append _ _
  rw [Tracks, eq, List.forall_mem_append, List.map_append, ← h.2, ← k.2]
  exact ⟨⟨h.1, k.1⟩, List.filterMap_append⟩

private theorem one {p : Opening} (s : Site) {b : Nat} (h : NonceOk b (p.nonceAt s)) :
    Tracks p (grindEvent b (p.nonceAt s)) [(s,b)] := by
  cases hn : p.nonceAt s with
  | none =>
    rw [hn] at h
    change b = 0 at h
    simp [Tracks, enabled, grindEvent, active, h]
  | some n =>
    rw [hn] at h
    have hb : b ≠ 0 := Nat.ne_of_gt (show 0 < b ∧ _ from h).1
    simp [Tracks, enabled, grindEvent, active, hb, hn]

private theorem silent {p : Opening} {es : List Event} (h : active es = []) :
    Tracks p es [] := by simp [Tracks, h, enabled]

private theorem fields (p : Opening) (vs : Array F128) : Tracks p (fieldsEvent vs) [] := by
  apply silent
  unfold fieldsEvent
  split <;> rfl

private theorem draws (p : Opening) (xs : List F128) : Tracks p (drawEvents xs) [] := by
  apply silent
  induction xs with
  | nil => rfl
  | cons _ _ ih => exact ih

private theorem many {p : Opening} {α : Type} {xs : List α}
    {f : α → List Event} {g : α → List (Site × Nat)}
    (h : ∀ a ∈ xs, Tracks p (f a) (g a)) :
    Tracks p (xs.flatMap f) (xs.flatMap g) := by
  induction xs with
  | nil => exact silent rfl
  | cons a xs ih =>
    exact append (h a List.mem_cons_self) (ih fun x hx => h x (List.mem_cons_of_mem _ hx))

private theorem indexed {p : Opening} {α : Type} {xs : Array α}
    {f : Nat → List Event} {g : α × Nat → List (Site × Nat)}
    (h : ∀ i (hi : i < xs.size), Tracks p (f i) (g (xs[i],i))) :
    Tracks p ((List.range xs.size).flatMap f) (xs.toList.zipIdx.flatMap g) := by
  have eq : xs.toList.zipIdx.map Prod.snd = List.range xs.size := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range', Array.length_toList]
  rw [← eq, List.flatMap_map]
  apply many
  intro z hz
  obtain ⟨i,hi,rfl⟩ := List.getElem_of_mem hz
  rw [List.getElem_zipIdx, Nat.zero_add]
  exact h i (by simpa using hi)

private theorem rounds (p : Opening) (phase : Phase) (i : Nat)
    (bs : Array Nat) (rs : Array Round) (ns : Array (Option UInt32)) (cs : Array Challenge)
    (size : rs.size = bs.size)
    (ok : ∀ j (hj : j < bs.size),
      NonceOk bs[j] ns[j]! ∧ p.nonceAt ⟨phase,i,j⟩ = ns[j]!) :
    Tracks p (roundEvents bs rs ns cs)
      (bs.toList.zipIdx.map fun (b,j) => (⟨phase,i,j⟩,b)) := by
  have expand {α β : Type} (xs : List α) (f : α → β) :
      xs.map f = xs.flatMap fun x => [f x] := by
    induction xs <;> simp_all
  rw [roundEvents, size, expand]
  apply indexed
  intro j hj
  obtain ⟨hn, eq⟩ := ok j hj
  have event := one (p := p) ⟨phase,i,j⟩ (b := bs[j]) (by rw [eq]; exact hn)
  rw [eq] at event
  rw [getElem!_pos bs j hj]
  simpa only [List.nil_append, List.append_nil] using
    append (append (fields p ((rs[j]?.map Round.fields).getD #[])) event)
      (draws p ((cs[j]?.map Challenge.toList).getD []))

private theorem levels {s : Schedule} {p : Opening} (hv : s.valid) (hp : p.Shaped s) (d : Draws) :
    Tracks p ((List.range s.levels.size).flatMap fun i =>
      levelEvents s i p.levels[i]! d.levels[i]!)
      (s.levels.toList.zipIdx.flatMap fun (l,i) =>
        (⟨.batch,i,0⟩,s.batchBits i) ::
          (l.foldBits.toList.zipIdx.map fun (b,j) => (⟨.fold,i,j⟩,b)) ++
            [(⟨.positions,i,0⟩,l.positionBits)]) := by
  apply indexed
  intro i hi
  have pi : i < p.levels.size := by rw [hp.levels]; exact hi
  have shape : LevelProof.Shaped s i s.levels[i] p.levels[i]! := by
    rw [getElem!_pos p.levels i pi]; exact hp.level i hi
  have hk := Schedule.fold_count hv (l := s.levels[i]) (by simp [Array.getElem_mem])
  have fold := rounds p .fold i s.levels[i].foldBits p.levels[i]!.rounds
    p.levels[i]!.roundNonces d.levels[i]!.rounds (shape.rounds.trans hk.symm) (by
      intro j hj
      have k := shape.roundNonce j (by omega)
      rw [getElem!_pos s.levels[i].foldBits j hj] at k
      exact ⟨by rw [getElem!_pos _ _ (by rw [shape.nonces]; omega)]; exact k, rfl⟩)
  have batch := one (p := p) ⟨.batch,i,0⟩ shape.batchNonce
  have pos := one (p := p) ⟨.positions,i,0⟩ shape.positionNonce
  unfold levelEvents
  rw [getElem!_pos s.levels i hi]
  let a := d.levels[i]!
  let seeds := match a.seeds with
    | none => []
    | some (lam,gam) => lam :: gam.toList
  let msg : List Event := match p.levels[i]!.message with
    | .next r o v => .absorb (.digest r) :: fieldsEvent o ++ drawEvents a.points.toList ++ fieldsEvent v
    | .final v o => fieldsEvent v ++ fieldsEvent o
  suffices hm : Tracks p msg [] by
    have all := append (append (append (append (append batch (draws p seeds)) fold) hm) pos)
      (draws p a.words.toList)
    simp only [List.append_nil, List.cons_append, List.nil_append] at all
    exact all
  unfold msg
  cases p.levels[i]!.message with
  | next r o v =>
    exact append (append (append (silent (es := [.absorb (.digest r)]) rfl)
      (fields p o)) (draws p _)) (fields p v)
  | final v o => exact append (fields p v) (fields p o)

private theorem all_sites {s : Schedule} {p : Opening} (hv : s.valid) (hp : p.Shaped s)
    (d : Draws) :
    (∀ site ∈ s.grindSites, (p.nonceAt site.1).isSome) ∧
      active (openingEvents s p d) =
        s.grindSites.map fun site => (site.2, ((p.nonceAt site.1).getD 0).toUInt64) := by
  have closing := rounds p .closing s.levels.size s.closingBits p.closingRounds p.closingNonces
    (d.closing.map .scalar) hp.closing (by
      intro j hj
      exact ⟨by rw [getElem!_pos _ _ (by rw [hp.closingNonces]; exact hj)]
                exact hp.closingNonce j hj, rfl⟩)
  have bridge := one (p := p) ⟨.bridge,0,0⟩ hp.bridgeNonce
  exact append (append (append (append bridge (draws p [d.alpha])) (draws p d.gamma₀.toList))
    (levels hv hp d)) closing

/-- Every nonempty prefix of active events identifies a positive number of scheduled sites. -/
theorem active_prefix {s : Schedule} {p : Opening} {d : Draws} {es : List Event}
    (hv : s.valid) (hp : p.Shaped s) (pre : es <+: openingEvents s p d) (ne : active es ≠ []) :
    ∃ n, 0 < n ∧ n ≤ s.grindSites.length ∧
      (∀ site ∈ s.grindSites.take n, (p.nonceAt site.1).isSome) ∧
      active es = (s.grindSites.take n).map fun site =>
        (site.2, ((p.nonceAt site.1).getD 0).toUInt64) := by
  obtain ⟨present, events⟩ := all_sites hv hp d
  obtain ⟨tail, eq⟩ := pre
  rw [← eq, active, List.filterMap_append] at events
  refine ⟨(active es).length, List.length_pos_of_ne_nil ne, ?_,
    fun site h => present site (List.mem_of_mem_take h), ?_⟩
  · have len := congrArg List.length events
    rw [List.length_append, List.length_map] at len
    unfold active
    omega
  · rw [List.map_take, ← events]
    exact (List.take_left ..).symm

end Sites

end BinaryJoltQed.Verifier.Whir
