import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Prefix
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.ReadSites

/-!
# Locating a rejected proof of work

Split the observed event list inside the read containing the rejection. The active
events of earlier reads determine the index in the schedule. The last word recorded
for this read gives the nonce in the input.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript
open BinaryJoltQed.Verifier.Stream (Cursor)
open private Sites.all_sites from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sites

variable {st : State} {r : BitsOpening} {t : TypedOpening} {d : Draws}
  {start : Duplex} {c : Cursor} {ms ns : List Message} {a b : ByteArray}

private theorem locate {es fs pre post : List Event} {e : Event}
    (h : es ++ fs = pre ++ e :: post) :
    (∃ tail, es = pre ++ e :: tail) ∨
      ∃ left, pre = es ++ left ∧ fs = left ++ e :: post := by
  induction es generalizing pre with
  | nil => exact .inr ⟨pre,rfl,h⟩
  | cons x xs ih =>
    cases pre with
    | nil =>
      obtain ⟨rfl,_⟩ := List.cons.inj h
      exact .inl ⟨xs,rfl⟩
    | cons y ys =>
      obtain ⟨rfl,eq⟩ := List.cons.inj h
      rcases ih eq with ⟨tail,he⟩ | ⟨left,hp,hf⟩
      · exact .inl ⟨tail,congrArg (List.cons _) he⟩
      · exact .inr ⟨left,congrArg (List.cons _) hp,hf⟩

private theorem locate_read {f : Message → List Event} {pre post : List Event} {e : Event}
    (h : ms.flatMap f = pre ++ e :: post) :
    ∃ left m right before after, ms = left ++ m :: right ∧
      pre = left.flatMap f ++ before ∧ f m = before ++ e :: after := by
  induction ms generalizing pre with
  | nil => simp at h
  | cons m ms ih =>
    rw [List.flatMap_cons] at h
    rcases locate h with ⟨tail,he⟩ | ⟨rest,rfl,hf⟩
    · exact ⟨[],m,ms,pre,tail,rfl,rfl,he⟩
    · obtain ⟨left,n,right,before,after,rfl,eq,em⟩ := ih hf
      exact ⟨m::left,n,right,before,after,rfl,by rw [List.flatMap_cons,List.append_assoc,eq],em⟩

private theorem word {m : Message} {p : Opening} (h : Stamped p c (ms ++ m :: ns))
    (active : m.nonce) : ∃ n, p.nonceAt (siteOf m) = some n ∧
      n.toNat = readLE c.bytes ((advance c (ms ++ [m])).offset - 8) 8 := by
  induction ms generalizing c with
  | nil =>
    cases h with
    | cons first _ => exact first active
  | cons a ms ih =>
    cases h with
    | cons _ tail =>
      have eq : advance c ((a::ms) ++ [m]) = advance (advance c [a]) (ms ++ [m]) :=
        advance_append c [a] _
      rw [eq]
      exact ih tail

private theorem active_join (es fs : List Event) :
    active (es ++ fs) = active es ++ active fs := List.filterMap_append

private theorem earlier {p : Opening} {f : Message → List Event}
    (h : ∀ m ∈ ms, active (f m) = (mark m).map (work p)) :
    active (ms.flatMap f) = (ms.flatMap mark).map (work p) := by
  induction ms with
  | nil => rfl
  | cons m ms ih =>
    rw [List.flatMap_cons,List.flatMap_cons,active_join,List.map_append,
      h m List.mem_cons_self,ih (fun n mem => h n (List.mem_cons_of_mem _ mem))]

private theorem one_event {m : Message} {p : Opening} {before after : List Event}
    {bits : Nat} {n : UInt64}
    (he : active (before ++ .grind bits n :: after) = (mark m).map (work p)) :
    m.nonce ∧ active before = [] ∧ bits = m.bits ∧ n = ((p.nonceAt (siteOf m)).getD 0).toUInt64 := by
  rw [active_join] at he
  change active before ++ (bits,n) :: active after = _ at he
  cases hb : m.nonce with
  | false => simp [mark,hb] at he
  | true =>
    simp only [mark,hb,ite_true,List.map_singleton,work] at he
    have len := congrArg List.length he
    simp only [List.length_append,List.length_cons,List.length_nil] at len
    have none := List.eq_nil_of_length_eq_zero (show (active before).length = 0 by omega)
    rw [none,List.nil_append] at he
    exact ⟨rfl,none,Prod.mk.inj (List.cons.inj he).1⟩

/-- The rejected event selects the last completed read, its site and its input word.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_site`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce` -/
theorem rejected (hs : st.WellFormed) (param : t.proof.parameters = st.parameters)
    (shape : t.proof.StreamShaped st.schedule d)
    (layout : drawnLayout st d = ms ++ ns)
    (bytes : writeBody st.schedule false t.proof = a ++ b)
    (log : Log ⟨st,t,d⟩ c ms a)
    (stop : ∃ pre bits n post,
      ms.flatMap (Message.events st.schedule t.proof d) = pre ++ .grind bits n :: post ∧
      observed ((openingStream st r).run c) start = pre ++ [.grind bits n]) :
    ∃ (reads : Nat) (message : Message) (n : Nat) (site : Site) (nonce : UInt32),
      ExecutionPrefix st r c start t d reads ∧ 0 < reads ∧
      (drawnLayout st d)[reads - 1]? = some message ∧ message.nonce = true ∧
      0 < n ∧ st.schedule.grindSites[n - 1]? = some (site,message.bits) ∧
      site.level = message.level ∧ site.round = message.round ∧
      t.proof.nonceAt site = some nonce ∧
      nonce.toNat = readLE c.bytes (c.offset + totalLength ((drawnLayout st d).take reads) - 8) 8 ∧
      (∀ s ∈ st.schedule.grindSites.take n, (t.proof.nonceAt s.1).isSome) ∧
      active (observed ((openingStream st r).run c) start) =
        (st.schedule.grindSites.take n).map (work t.proof) ∧
      ∃ before : List Event, observed ((openingStream st r).run c) start =
          ((drawnLayout st d).take (reads-1)).flatMap (Message.events st.schedule t.proof d) ++
            before ++ [.grind message.bits nonce.toUInt64] ∧
        before ++ [.grind message.bits nonce.toUInt64] <+:
          message.events st.schedule t.proof d := by
  obtain ⟨pre,bits,n,post,split,seen⟩ := stop
  obtain ⟨left,m,right,before,after,rfl,rfl,ev⟩ := locate_read split
  obtain ⟨sites,activeRead⟩ := read_sites shape.shape d
  rw [layout,List.append_assoc] at activeRead sites
  have single := activeRead m (by simp)
  rw [ev] at single
  obtain ⟨enabled,silent,rfl,rfl⟩ := one_event single
  obtain ⟨nonce,hn,value⟩ := word log.stamped enabled
  simp only [hn,Option.getD_some] at ev seen
  have pos : 0 < totalLength (left ++ m :: right) := by
    rw [OpeningWireBound.total_append]
    simp [totalLength,Message.length,enabled]
  have all : drawnLayout st d = ((left ++ [m]) ++ right) ++ ns := by simp [layout]
  have take : (drawnLayout st d).take (left.length+1) = left ++ [m] := by
    rw [all,List.append_assoc (left ++ [m]),← show (left ++ [m]).length = left.length+1 by simp,
      List.take_left]
  have prev : (drawnLayout st d).take left.length = left := by
    rw [layout,List.append_assoc,List.take_left]
  have ep : ExecutionPrefix st r c start t d (left ++ [m]).length := by
    apply prefix_of_log param shape all bytes (by simpa using log.done) (log.done.initial pos)
    · rw [List.length_append,List.length_singleton,Nat.add_sub_cancel,List.take_left,seen]
      exact ⟨_,(List.append_assoc ..).symm⟩
    · rw [seen,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,List.append_nil,ev]
      exact ⟨after,by simp [List.append_assoc]⟩
  let ss := left.flatMap mark
  have list : st.schedule.grindSites =
      ss ++ (siteOf m,m.bits) :: (right ++ ns).flatMap mark := by
    rw [← sites,List.flatMap_append,List.cons_append,List.flatMap_cons,mark,ite_eq_left enabled]
    rfl
  have selected : st.schedule.grindSites.take (ss.length+1) = ss ++ [(siteOf m,m.bits)] := by
    have whole : st.schedule.grindSites =
        (ss ++ [(siteOf m,m.bits)]) ++ (right ++ ns).flatMap mark := by simp [list]
    rw [whole,← show (ss ++ [(siteOf m,m.bits)]).length = ss.length+1 by simp,List.take_left]
  have prior := earlier (p := t.proof) (ms := left)
    (f := Message.events st.schedule t.proof d) (fun x hx => activeRead _ (by simp [hx]))
  refine ⟨left.length+1,m,ss.length+1,siteOf m,nonce,by simpa using ep,by omega,?_,
    enabled,by omega,?_,rfl,rfl,hn,?_,?_,?_,before,?_,?_⟩
  · rw [Nat.add_sub_cancel,layout,List.append_assoc,List.getElem?_append_right le_rfl,Nat.sub_self]
    rfl
  · rw [Nat.add_sub_cancel,list,List.getElem?_append_right le_rfl,Nat.sub_self]
    rfl
  · rw [take]
    exact value
  · exact fun x hx => (Sites.all_sites hs.valid shape.shape d).1 x (List.mem_of_mem_take hx)
  · rw [seen,selected,active_join,active_join,silent,prior,List.append_nil,List.map_append]
    simp [ss,active,work,hn]
  · rw [Nat.add_sub_cancel,prev,seen]
  · exact ⟨after,by simp [ev]⟩

end BinaryJoltQed.Verifier.Whir.OrderedProof
