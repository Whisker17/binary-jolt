import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Actions
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Plans
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Rounds

/-!
# Ordered fold and closing records

The coefficient array and nonce array come from the same sequence of records. Each
step reads one record, checks its nonce and draws its challenges before the next read.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec
open BinaryJoltQed.Verifier.Stream (Cursor)
open private RoundRun.update RoundRun.cons RoundRun.action RoundRun.events RoundRun.entries
  RoundRun.map_array from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Rounds
open private read_default from BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout

namespace Records

local instance : Inhabited Round := ⟨.scalar 0 0⟩
local instance : Inhabited Challenge := ⟨.scalar 0⟩

variable {z : Inputs} {full : Bool} {c : Cursor}

private def action (s : Schedule) (fold a : Bool) (site : Nat → Site) (w : Walk)
    (d : Nat × Nat) : Streaming Walk := do
  let pair ← liftRead (Ordered.round a d.1)
  let value ← (streamSource s).run (roundStep w.sigma pair.1 pair.2 d.1 (site d.2))
  pure (RoundRun.update fold w value)

private def pair (rs : Array Round) (ns : Array (Option UInt32)) (d : Nat × Nat) : RoundPair :=
  (rs[d.2]!,ns[d.2]!)

private theorem pairs {rs : Array Round} {ns : Array (Option UInt32)} {ps : List RoundPair}
    {bs : Array Nat} (hr : rs.size = bs.size) (hn : ns.size = bs.size)
    (eq : unzipRounds ps = (rs,ns)) : ps = bs.toList.zipIdx.map (pair rs ns) := by
  have fst : ps.map Prod.fst = rs.toList := by
    simpa [unzipRounds] using congrArg (fun x => x.1.toList) eq
  have snd : ps.map Prod.snd = ns.toList := by
    simpa [unzipRounds] using congrArg (fun x => x.2.toList) eq
  have len : ps.length = bs.size := by simpa [hr] using congrArg List.length fst
  apply List.ext_getElem (by simp [len])
  intro i hi hj
  have ir : i < rs.size := by omega
  have ino : i < ns.size := by omega
  simp only [List.getElem_map, pair, List.getElem_zipIdx, Nat.zero_add,
    getElem!_pos rs i ir,getElem!_pos ns i ino]
  apply Prod.ext
  · simpa [hi,ir] using congrArg (fun l => l[i]?) fst
  · simpa [hi,ino] using congrArg (fun l => l[i]?) snd

private theorem traverse (fold a : Bool) (site : Nat → Site) (rs : Array Round)
    (ns : Array (Option UInt32)) (cs : Array Challenge) (w : Walk)
    (m : Nat × Nat → Message) (ds : List (Nat × Nat))
    (blocks : Chain (fun d => [m d])
      (fun d => Block (Ordered.round a d.1) [m d] (pairBytes d))
      full ds c (ds.map (pair rs ns)))
    (one : ∀ d ∈ ds, ∀ (v : Walk) (cur : Cursor),
      Block (Ordered.round a d.1) [m d] (pairBytes d) full cur (pair rs ns d) →
      Sync z full false (action z.state.schedule fold a site v d)
        (RoundRun.action fold site rs ns v d) cur [m d] (pairBytes d (pair rs ns d))
        cs[d.2]!.toList (RoundRun.update fold v (claimSpec v.sigma rs[d.2]! cs[d.2]!,cs[d.2]!))) :
    Sync z full false (ds.foldlM (action z.state.schedule fold a site) w)
      (ds.foldlM (RoundRun.action fold site rs ns) w) c (ds.map m)
      (series pairBytes ds (ds.map (pair rs ns)))
      ((ds.map fun d => cs[d.2]!).flatMap Challenge.toList)
      (RoundRun.result fold w (ds.map fun d => rs[d.2]!) (ds.map fun d => cs[d.2]!)) := by
  induction ds generalizing w c with
  | nil =>
    have eq : RoundRun.result fold w [] [] = w := by simp [RoundRun.result]
    simp only [List.map_nil,eq]
    exact .ret _ _ _ _ _
  | cons d ds ih =>
    cases blocks with
    | cons head tail =>
      rw [List.foldlM_cons,List.foldlM_cons,List.map_cons,List.map_cons,series_cons,
        List.map_cons,List.flatMap_cons,List.map_cons,RoundRun.cons]
      exact (one d List.mem_cons_self w c head).bind
        (ih _ tail (fun x hx => one x (List.mem_cons_of_mem _ hx)))

private theorem run (fold a : Bool) (site : Nat → Site) (rs : Array Round)
    (ns : Array (Option UInt32)) (cs : Array Challenge) (bs : Array Nat) (w : Walk)
    (k : MessageKind) (i : Nat) (blocks : RoundBlocks k i a bs full c (rs,ns))
    (hr : rs.size = bs.size) (hn : ns.size = bs.size) (hc : cs.size = bs.size)
    (ok : ∀ j (hj : j < bs.size), bs[j] ≤ maxScheduleBits ∧
      NonceOk bs[j] (ns[j]'(by omega)) ∧ (rs[j]'(by omega)).isAffine = (cs[j]'(by omega)).isAffine)
    (nonce : ∀ d, z.typed.proof.nonceAt (siteOf (roundMsg k i a d)) = ns[d.2]!)
    (events : ∀ d, z.events (roundMsg k i a d) = RoundRun.events bs rs ns cs d.2) :
    Sync z full false
      (bs.toList.zipIdx.foldlM (action z.state.schedule fold a site) w)
      (bs.toList.zipIdx.foldlM (RoundRun.action fold site rs ns) w) c
      (bs.toList.zipIdx.map (roundMsg k i a)) (Wire.roundBytes rs bs ns)
      (cs.toList.flatMap Challenge.toList) (RoundRun.result fold w rs.toList cs.toList) := by
  obtain ⟨ps,eq,chain⟩ := blocks
  have enc := round_encoding bs ps
  rw [eq] at enc
  rw [pairs hr hn eq] at enc chain
  rw [enc]
  have all := traverse (z := z) fold a site rs ns cs w (roundMsg k i a) _ chain (by
    intro d hd v cur block
    obtain ⟨j,hj,rfl⟩ := List.getElem_of_mem hd
    have hb : j < bs.size := by simpa using hj
    have ir : j < rs.size := by omega
    have ino : j < ns.size := by omega
    have ic : j < cs.size := by omega
    obtain ⟨bound,shape,form⟩ := ok j hb
    simp only [List.getElem_zipIdx, Nat.zero_add, Array.getElem_toList, pair,
      getElem!_pos rs j ir, getElem!_pos ns j ino, getElem!_pos cs j ic] at block ⊢
    have word := nonce (bs[j],j)
    rw [getElem!_pos ns j ino] at word
    have path := Path.round v.sigma (site j) bound shape form
    have msg : [roundMsg k i a (bs[j],j)].flatMap z.events =
        fieldsEvent rs[j].fields ++ grindEvent bs[j] ns[j] ++ drawEvents cs[j].toList := by
      simp only [List.flatMap_cons,List.flatMap_nil,List.append_nil,events,RoundRun.events,
        getElem!_pos bs j hb,getElem!_pos ns j ino,Array.getElem?_eq_getElem ir,
        Array.getElem?_eq_getElem ic,Option.map_some,Option.getD_some]
    rw [← msg] at path
    have step := Sync.readStep (z := z) (op := fun p : RoundPair =>
        roundStep v.sigma p.1 p.2 bs[j] (site j))
      (k := fun _ y => pure (RoundRun.update fold v y))
      (l := fun _ y => pure (RoundRun.update fold v y)) block (.single _ _)
      (Stamped.single word shape (Wire.fieldBytes rs[j].fields)) path
      (Sync.ret z full false _ _)
    simp only [RoundRun.action, Array.getD, ir, ino, ↓reduceDIte]
    simp only [List.append_nil,ByteArray.append_empty] at step
    exact step)
  rw [RoundRun.entries _ _ hr, RoundRun.entries _ _ hc] at all
  exact all

/-- Folding reads each record before drawing its lane challenges. -/
theorem fold {st : State} {t : TypedOpening} {d : Draws}
    (hv : st.schedule.valid) (hp : t.proof.Shaped st.schedule) (hd : d.Shaped st.schedule)
    (i : Nat) (hi : i < st.schedule.levels.size) (w : Walk)
    (blocks : RoundBlocks .fold i st.schedule.levels[i].isJohnson st.schedule.levels[i].foldBits
      full c (t.proof.levels[i]!.rounds,t.proof.levels[i]!.roundNonces)) :
    let p := t.proof.levels[i]!
    let a := d.levels[i]!
    let l := st.schedule.levels[i]
    Sync ⟨st,t,d⟩ full false (foldLevel (streamSource st.schedule) i l w)
      (foldLevel (typedSource t) i l w) c
      (l.foldBits.toList.zipIdx.map (roundMsg .fold i l.isJohnson))
      (Wire.roundBytes p.rounds l.foldBits p.roundNonces)
      (a.rounds.toList.flatMap Challenge.toList)
      { w with sigma := claimRounds w.sigma p.rounds a.rounds
               batched := w.batched.push w.sigma, lane := a.rounds
               q := w.q ++ a.rounds.map Challenge.a } := by
  have pi : i < t.proof.levels.size := by rw [hp.levels]; exact hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have p := hp.level i hi
  have a := hd.level i hi
  have hk := Schedule.fold_count hv (l := st.schedule.levels[i]) (by simp [Array.getElem_mem])
  let v := {w with batched := w.batched.push w.sigma, lane := #[]}
  rw [getElem!_pos t.proof.levels i pi] at blocks
  have path := run (z := ⟨st,t,d⟩) true st.schedule.levels[i].isJohnson
    (fun j => ⟨.fold,i,j⟩) _ _ d.levels[i].rounds _ v .fold i blocks
    (p.rounds.trans hk.symm) (p.nonces.trans hk.symm) (a.rounds.trans hk.symm) (by
      intro j hj
      have hn := p.roundNonce j (by omega)
      rw [getElem!_pos st.schedule.levels[i].foldBits j hj] at hn
      exact ⟨(Schedule.limits hv i hi).folds j hj,hn,
        (p.forms _ (Array.getElem_mem _)).trans (a.forms _ (Array.getElem_mem _)).symm⟩)
    (by intro u; simp only [Opening.nonceAt,siteOf,roundMsg,getElem!_pos t.proof.levels i pi])
    (by
      intro u
      simp only [Inputs.events,Message.events,roundMsg,RoundRun.events,
        read_default t.proof.levels i pi,read_default d.levels i di,
        getElem!_pos t.proof.levels i pi,getElem!_pos d.levels i di,
        getElem!_pos st.schedule.levels i hi])
  dsimp only
  rw [getElem!_pos d.levels i di]
  simp only [RoundRun.result, v, ↓reduceIte, Array.empty_append, Array.toArray_toList,
    RoundRun.map_array] at path
  unfold foldLevel
  simp only [typedSource, getElem!_pos t.proof.levels i pi]
  exact path

/-- Closing records are scalar and extend only the point and the running claim. -/
theorem closing {st : State} {t : TypedOpening} {d : Draws}
    (hv : st.schedule.valid) (hp : t.proof.Shaped st.schedule) (hd : d.Shaped st.schedule)
    (w : Walk) (blocks : RoundBlocks .closing st.schedule.levels.size false st.schedule.closingBits
      full c (t.proof.closingRounds,t.proof.closingNonces)) :
    Sync ⟨st,t,d⟩ full false (closingRounds (streamSource st.schedule) st.schedule w)
      (closingRounds (typedSource t) st.schedule w) c
      (st.schedule.closingBits.toList.zipIdx.map (roundMsg .closing st.schedule.levels.size false))
      (Wire.roundBytes t.proof.closingRounds st.schedule.closingBits t.proof.closingNonces)
      d.closing.toList
      {w with sigma := claimRounds w.sigma t.proof.closingRounds (d.closing.map .scalar)
              q := w.q ++ d.closing} := by
  have path := run (z := ⟨st,t,d⟩) false false (fun j => ⟨.closing,st.schedule.levels.size,j⟩)
    _ _ (d.closing.map .scalar) _ w _ _ blocks hp.closing hp.closingNonces
    (by rw [Array.size_map, hd.closing]; rfl) (by
      intro j hj
      refine ⟨?_, hp.closingNonce j hj, ?_⟩
      · simp only [Schedule.valid, Bool.and_eq_true] at hv
        have all : ∀ j (hj : j < st.schedule.closingBits.size),
            st.schedule.closingBits[j] ≤ maxScheduleBits := by simpa using hv.1.2
        exact all j hj
      · rw [Array.getElem_map, hp.closingForms _ (Array.getElem_mem _)]
        rfl) (fun _ => rfl) (fun _ => rfl)
  have flat : (d.closing.map Challenge.scalar).toList.flatMap Challenge.toList = d.closing.toList := by
    simp [List.flatMap_map, Challenge.toList]
  have coord : (d.closing.map Challenge.scalar).map Challenge.a = d.closing := by
    simp [Array.map_map, Function.comp_def, Challenge.a]
  rw [flat] at path
  simp only [RoundRun.result,Bool.false_eq_true,↓reduceIte,RoundRun.map_array,coord] at path
  exact path

end Records

end BinaryJoltQed.Verifier.Whir.OrderedProof
