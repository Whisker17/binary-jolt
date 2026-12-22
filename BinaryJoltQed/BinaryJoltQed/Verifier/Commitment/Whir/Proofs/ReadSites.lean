import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Prepare
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sync
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sites

/-!
# Scheduled sites of the ordered reads

Each read contributes at most one active event. Dropping disabled sites and reads
without nonces gives the schedule's list of proofs of work.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript
open private read_default from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout

/-- Sites contributed by one read. -/
def mark (m : Message) : List (Site × Nat) :=
  if m.nonce then [(siteOf m,m.bits)] else []

/-- Difficulty and nonce of an active site. -/
def work (p : Opening) (s : Site × Nat) := (s.2,((p.nonceAt s.1).getD 0).toUInt64)

variable {z : Inputs} {st : State} {d : Draws} {t : TypedOpening} {ms ns : List Message}

private def Matches (z : Inputs) (ms : List Message) (ss : List (Site × Nat)) : Prop :=
  ms.flatMap mark = ss.filter (fun s => s.2 ≠ 0) ∧
    ∀ m ∈ ms, active (z.events m) = (mark m).map (work z.typed.proof)

private theorem Matches.join {ss ts} (h : Matches z ms ss) (k : Matches z ns ts) :
    Matches z (ms ++ ns) (ss ++ ts) := by
  rw [Matches,List.flatMap_append,List.filter_append,List.forall_mem_append]
  exact ⟨congrArg₂ List.append h.1 k.1,h.2,k.2⟩

private theorem many {α : Type} {xs : List α}
    {f : α → List Message} {g : α → List (Site × Nat)}
    (h : ∀ x ∈ xs, Matches z (f x) (g x)) : Matches z (xs.flatMap f) (xs.flatMap g) := by
  induction xs with
  | nil => exact ⟨rfl,by simp⟩
  | cons x xs ih =>
    exact (h _ List.mem_cons_self).join (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

private theorem active_append (es fs : List Event) :
    active (es ++ fs) = active es ++ active fs := List.filterMap_append

private theorem fields (vs : Array F128) : active (fieldsEvent vs) = [] := by
  unfold fieldsEvent
  split <;> rfl

private theorem draws (xs : List F128) : active (drawEvents xs) = [] := by
  induction xs with
  | nil => rfl
  | cons _ _ ih => exact ih

private theorem grind (b : Nat) (n : Option UInt32) :
    active (grindEvent b n) = if b = 0 then [] else [(b,(n.getD 0).toUInt64)] := by
  unfold grindEvent
  split <;> rfl

private theorem singleton {m : Message} (kind : m.kind.hasNonce)
    (ev : active (z.events m) = active (grindEvent m.bits (z.typed.proof.nonceAt (siteOf m)))) :
    Matches z [m] [(siteOf m,m.bits)] := by
  by_cases hb : m.bits = 0 <;> simp [Matches,mark,Message.nonce,kind,ev,grind,hb,work]

private theorem rounds (k : MessageKind) (i : Nat) (a : Bool) (bs : Array Nat) (phase : Phase)
    (hk : (k = .fold ∧ phase = .fold) ∨ (k = .closing ∧ phase = .closing))
    (ev : ∀ j (hj : j < bs.size),
      active (z.events (roundMsg k i a (bs[j],j))) =
        active (grindEvent bs[j] (z.typed.proof.nonceAt ⟨phase,i,j⟩))) :
    Matches z (bs.toList.zipIdx.map (roundMsg k i a))
      (bs.toList.zipIdx.map fun (b,j) => (⟨phase,i,j⟩,b)) := by
  have eq {α β : Type} (xs : List α) (f : α → β) :
      xs.map f = xs.flatMap fun x => [f x] := by induction xs <;> simp_all
  rw [eq,eq]
  apply many
  intro pair hp
  obtain ⟨j,hj,rfl⟩ := List.getElem_of_mem hp
  rw [List.getElem_zipIdx,Nat.zero_add]
  have lt : j < bs.size := by simpa using hj
  rcases hk with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ <;>
    exact singleton (m := roundMsg _ i a (bs[j],j)) rfl (ev j lt)

private theorem absorb (msg : Msg) (es : List Event) :
    active (.absorb msg :: es) = active es := rfl

private theorem plain (i : Nat) (l : Level) (z : Inputs) :
    Matches z (contents z.state.schedule i l) [] := by
  by_cases h : i+1 = z.state.schedule.levels.size <;>
    cases hm : (z.typed.proof.levels[i]?.getD default).message <;>
    simp [contents,h,Matches,mark,Message.nonce,MessageKind.hasNonce,Inputs.events,
      Message.events,hm,active_append,fields,draws,absorb,show active [] = [] from rfl]

private theorem level (hp : t.proof.Shaped st.schedule)
    (i : Nat) (hi : i < st.schedule.levels.size) :
    let s := st.schedule
    let l := s.levels[i]
    Matches ⟨st,t,d⟩ (levelMessages st d (l,i))
      ((⟨.batch,i,0⟩,s.batchBits i) ::
        (l.foldBits.toList.zipIdx.map fun (b,j) => (⟨.fold,i,j⟩,b)) ++
        [(⟨.positions,i,0⟩,l.positionBits)]) := by
  let s := st.schedule
  let l := s.levels[i]
  let z : Inputs := ⟨st,t,d⟩
  have pi : i < t.proof.levels.size := by rw [hp.levels]; exact hi
  have batch : Matches z (batchMessages s i) [(⟨.batch,i,0⟩,s.batchBits i)] := by
    by_cases h : i = 0
    · simp [Matches,batchMessages,h,Schedule.batchBits]
    · rw [batchMessages,ite_eq_right h]
      apply singleton (m := ⟨.batch,i,0,0,0,s.batchBits i⟩) rfl
      simp only [z,Inputs.events,Message.events,active_append,draws,List.append_nil,
        read_default t.proof.levels i pi]
      rfl
  have fold := rounds (z := z) .fold i l.isJohnson l.foldBits .fold (.inl ⟨rfl,rfl⟩) (by
    intro j hj
    simp only [z,Inputs.events,Message.events,roundMsg,active_append,fields,draws,List.nil_append,
      List.append_nil,read_default t.proof.levels i pi,getElem!_pos st.schedule.levels i hi]
    rw [getElem!_pos l.foldBits j hj]
    rfl)
  have pos : Matches z (nonceMessages .positions i l.positionBits)
      [(⟨.positions,i,0⟩,l.positionBits)] := by
    apply singleton (m := ⟨.positions,i,0,0,0,l.positionBits⟩) rfl
    simp only [z,Inputs.events,Message.events,active_append,draws,List.append_nil,
      read_default t.proof.levels i pi,getElem!_pos st.schedule.levels i hi]
    rfl
  have hints : Matches z (hintMessages i l (positionsAt st d i)) [] :=
    ⟨rfl,by simp only [hintMessages,List.forall_mem_cons]; exact ⟨rfl,rfl,by simp⟩⟩
  have all := batch.join (fold.join ((plain i l z).join (pos.join hints)))
  simp only [List.append_nil,List.nil_append,List.cons_append] at all
  dsimp only
  simp only [levelMessages,levelLayout,List.append_assoc]
  exact all

/-- Marked messages are the scheduled active sites. Every such message has exactly
one active event, with its own difficulty and nonce.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites` -/
theorem read_sites (hp : t.proof.Shaped st.schedule) (d : Draws) :
    (drawnLayout st d).flatMap mark = st.schedule.grindSites ∧
      ∀ m ∈ drawnLayout st d,
        active (m.events st.schedule t.proof d) = (mark m).map (work t.proof) := by
  let s := st.schedule
  let z : Inputs := ⟨st,t,d⟩
  have bridge : Matches z (nonceMessages .bridge 0 s.bridgeBits) [(⟨.bridge,0,0⟩,s.bridgeBits)] := by
    apply singleton (m := ⟨.bridge,0,0,0,0,s.bridgeBits⟩) rfl
    simp only [z,Inputs.events,Message.events,active_append,draws,List.append_nil]
    rfl
  have levels : Matches z (s.levels.toList.zipIdx.flatMap (levelMessages st d))
      (s.levels.toList.zipIdx.flatMap fun (l,i) =>
        (⟨.batch,i,0⟩,s.batchBits i) ::
          (l.foldBits.toList.zipIdx.map fun (b,j) => (⟨.fold,i,j⟩,b)) ++
          [(⟨.positions,i,0⟩,l.positionBits)]) := by
    apply many
    rintro ⟨l,i⟩ h
    obtain ⟨hi,he⟩ := getElem?_eq_some_iff.mp (List.mk_mem_zipIdx_iff_getElem?.mp h)
    subst l
    exact level hp i hi
  have closing := rounds (z := z) .closing s.levels.size false s.closingBits .closing
    (.inr ⟨rfl,rfl⟩) (by
      intro j hj
      simp only [z,Inputs.events,Message.events,roundMsg,active_append,fields,draws,List.nil_append,
        List.append_nil,getElem!_pos st.schedule.closingBits j hj]
      rfl)
  rw [layout_eq]
  exact bridge.join (levels.join closing)

end BinaryJoltQed.Verifier.Whir.OrderedProof
