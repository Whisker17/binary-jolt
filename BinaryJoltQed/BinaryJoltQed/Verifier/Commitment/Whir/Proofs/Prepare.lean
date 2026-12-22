import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Plans
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Hints
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Layout

/-!
# Preparing a stream opening

Fix the challenges, hence the row and sibling counts. The read plans provide a typed
opening from any cursor, including a truncated one. Conversely, on a segment containing
a shaped opening the plans recover the opening supplied.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript Codec Ordered
open BinaryJoltQed.Verifier.Stream (Cursor)

/-- Level zero has no batch entry. Every later level has one, even at difficulty zero. -/
def batchMessages (s : Schedule) (i : Nat) : List Message :=
  if i = 0 then [] else [⟨.batch,i,0,0,0,s.batchBits i⟩]

/-- The per-round entries of the level. -/
def foldMessages (i : Nat) (l : Level) : List Message :=
  l.foldBits.toList.zipIdx.map (roundMsg .fold i l.isJohnson)

/-- A nonce site with no preceding coefficients. -/
def nonceMessages (k : MessageKind) (i b : Nat) := [Message.mk k i 0 0 0 b]

/-- A nonce and its standalone read in the stream. -/
def NonceBlock (k : MessageKind) (i b : Nat) :=
  Block (wire (Stream.nonce b)) (nonceMessages k i b) (Wire.nonceBytes b)

private theorem batch_plan (s : Schedule) (i : Nat) :
    Plan (batchMessages s i) (NonceOk (s.batchBits i)) (Wire.nonceBytes (s.batchBits i))
      (fun full c x => i ≠ 0 → NonceBlock .batch i (s.batchBits i) full c x) := by
  by_cases h : i = 0
  · subst i
    refine ⟨?_,fun _ => ⟨none,rfl,fun no => (no rfl).elim⟩,fun _ _ _ _ _ _ no => (no rfl).elim⟩
    intro x hx
    rw [(nonce_encoding hx).1]
    rfl
  · simpa [batchMessages,h,NonceBlock,nonceMessages] using
      nonce_plan .batch i (s.batchBits i) (Or.inr (Or.inl rfl))

/-- The read facts for each block of a single level. -/
def LevelBlocks (s : Schedule) (i : Nat) (l : Level) (ps : Array Nat)
    (full : Bool) (c : Cursor) (p : LevelProof) : Prop :=
  let c₁ := advance c (batchMessages s i)
  let c₂ := advance c₁ (foldMessages i l)
  let c₃ := advance c₂ (contents s i l)
  let c₄ := advance c₃ (nonceMessages .positions i l.positionBits)
  (i ≠ 0 → NonceBlock .batch i (s.batchBits i) full c p.batchNonce) ∧
    RoundBlocks .fold i l.isJohnson l.foldBits full c₁ (p.rounds,p.roundNonces) ∧
    Block (Ordered.message s i l) (contents s i l) Wire.messageEncoding full c₂ p.message ∧
    NonceBlock .positions i l.positionBits full c₃ p.positionNonce ∧
    Block (readHints i l ps) (hintMessages i l ps) hintBytes full c₄ (p.leaves,p.digests)

/-- The five blocks of a level consume its uncounted encoding. -/
theorem level_plan (s : Schedule) (i : Nat) (l : Level) (ps : Array Nat)
    (hi : i < s.levels.size) (hh : (hintSiblings l ps).isSome) :
    Plan (levelLayout s i l ps) (FromHints s i l ps) (Wire.levelBytes s i l false)
      (LevelBlocks s i l ps) := by
  have plan := (batch_plan s i).product
    ((rounds_plan .fold i l.isJohnson l.foldBits (Or.inl rfl)).product
      ((message_plan s i l hi).product
        ((nonce_plan .positions i l.positionBits (Or.inr (Or.inr rfl))).product
          (hints_plan i l ps hh))))
  have layoutEq : levelLayout s i l ps = batchMessages s i ++
      (foldMessages i l ++ (contents s i l ++
        (nonceMessages .positions i l.positionBits ++ hintMessages i l ps))) := by
    simp only [levelLayout, batchMessages, foldMessages, contents, nonceMessages,
      hintMessages, List.append_assoc, List.cons_append, List.nil_append]
    rfl
  rw [layoutEq]
  refine plan.repack (fun (b,rs,m,pos,ls,ds) => ⟨b,rs.1,rs.2,m,pos,ls,ds⟩) ?_ ?_ ?_
  · rintro ⟨b,rs,m,pos,ls,ds⟩ ⟨hb,hr,hm,hp,hw,hc,hd⟩
    exact ⟨⟨⟨hb,hr,hm,hp,hw⟩,hc,hd⟩,by simp [Wire.levelBytes,hintBytes,ByteArray.append_assoc]⟩
  · rintro ⟨b,rs,ns,m,pos,ls,ds⟩ ⟨h,hc,hd⟩
    exact ⟨(b,(rs,ns),m,pos,ls,ds),⟨h.batch,h.folds,h.message,h.position,h.width,hc,hd⟩,rfl⟩
  · rintro full c ⟨b,rs,m,pos,ls,ds⟩ _ hr
    exact hr

/-- The full list of stream reads, with indices carried alongside the levels. -/
def levelMessages (st : State) (d : Draws) (z : Level × Nat) :=
  levelLayout st.schedule z.2 z.1 (positionsAt st d z.2)

/-- Layout of the consecutive closing rounds. -/
def closingMessages (s : Schedule) : List Message :=
  s.closingBits.toList.zipIdx.map (roundMsg .closing s.levels.size false)

/-- The drawn layout is the bridge, the sequence of levels, and the closing rounds. -/
theorem layout_eq (st : State) (d : Draws) :
    drawnLayout st d = nonceMessages .bridge 0 st.schedule.bridgeBits ++
      (st.schedule.levels.toList.zipIdx.flatMap (levelMessages st d) ++
        closingMessages st.schedule) := by
  simp only [drawnLayout,layout,nonceMessages,List.cons_append,List.nil_append]
  congr 2
  apply List.flatMap_congr
  rintro ⟨l,i⟩ h
  obtain ⟨hi,_⟩ := getElem?_eq_some_iff.mp (List.mk_mem_zipIdx_iff_getElem?.mp h)
  have valid : i < ((Array.range st.schedule.levels.size).map (positionsAt st d)).size := by
    simpa using hi
  simp [levelMessages,Array.getElem?_eq_getElem valid]

/-- The read facts for the whole opening, with the cursor at each boundary. -/
def Prepared (st : State) (d : Draws) (full : Bool) (c : Cursor) (p : Opening) : Prop :=
  let s := st.schedule
  let c₁ := advance c (nonceMessages .bridge 0 s.bridgeBits)
  let c₂ := advance c₁ (s.levels.toList.zipIdx.flatMap (levelMessages st d))
  NonceBlock .bridge 0 s.bridgeBits full c p.bridgeNonce ∧
    Chain (levelMessages st d) (fun z => LevelBlocks s z.2 z.1 (positionsAt st d z.2))
      full s.levels.toList.zipIdx c₁ p.levels.toList ∧
    RoundBlocks .closing s.levels.size false s.closingBits full c₂ (p.closingRounds,p.closingNonces)

private theorem level_iff {st : State} {d : Draws} {p : Opening} :
    Aligned (fun z => FromHints st.schedule z.2 z.1 (positionsAt st d z.2))
        st.schedule.levels.toList.zipIdx p.levels.toList ↔
      p.levels.size = st.schedule.levels.size ∧
      ∀ i (hi : i < st.schedule.levels.size),
        FromHints st.schedule i st.schedule.levels[i] (positionsAt st d i) p.levels[i]! := by
  constructor
  · intro h
    have len : p.levels.size = st.schedule.levels.size := by simpa using h.length
    refine ⟨len,fun i hi => ?_⟩
    have atI := h.atIndex i (by simpa using hi)
    rw [List.getElem_zipIdx,Nat.zero_add] at atI
    rw [getElem!_pos p.levels i (by omega)]
    exact atI
  · rintro ⟨len,h⟩
    refine ⟨by simp [len],?_⟩
    intro i hi
    have lt : i < st.schedule.levels.size := by simpa using hi
    rw [List.getElem_zipIdx,Nat.zero_add]
    have atI := h i lt
    rw [getElem!_pos p.levels i (by omega)] at atI
    exact atI

private theorem shape_iff {st : State} {d : Draws} (hs : st.WellFormed)
    (hd : d.Shaped st.schedule) (p : Opening) :
    (NonceOk st.schedule.bridgeBits p.bridgeNonce ∧
      Aligned (fun z => FromHints st.schedule z.2 z.1 (positionsAt st d z.2))
        st.schedule.levels.toList.zipIdx p.levels.toList ∧
      RoundsOk false st.schedule.closingBits (p.closingRounds,p.closingNonces)) ↔
    p.StreamShaped st.schedule d := by
  rw [level_iff (st := st) (d := d) (p := p)]
  constructor
  · rintro ⟨hb,⟨len,levels⟩,hc⟩
    have lev (i : Nat) (hi : i < st.schedule.levels.size) :
        FromHints st.schedule i st.schedule.levels[i] (positionsAt st d i)
          (p.levels[i]'(by omega)) := by
      simpa only [getElem!_pos p.levels i (by omega)] using levels i hi
    refine ⟨⟨len,hb,fun i hi => (lev i hi).1.shaped
      (Schedule.fold_count hs.valid (by simp [Array.getElem_mem])),hc.rounds,hc.forms,
      hc.nonces,hc.nonce⟩,hd,?_⟩
    intro i hi
    obtain ⟨ok,count,eq⟩ := lev i hi
    have di : i < d.levels.size := by rw [hd.levels]; exact hi
    have valid := Level.hints (Schedule.limits hs.valid i hi) (hd.level i hi).words
    have cap := st.schedule.levels[i].positions_capacity d.levels[i].words
    rw [positionsAt,getElem!_pos st.schedule.levels i hi,getElem!_pos d.levels i di] at count eq
    refine ⟨ok.width,count,?_⟩
    have pos := valid.1
    rw [hintSiblings,ite_eq_right (by omega)] at eq
    cases hk : st.schedule.levels[i].kind with
    | exact =>
      have size : (st.schedule.levels[i].positionsSpec d.levels[i].words).size =
          2 ^ st.schedule.levels[i].d := by simp [Level.positionsSpec,hk]
      refine ⟨size,Array.size_eq_zero_iff.mp ?_⟩
      simpa [hk,Wire.capacity,size] using eq.symm
    | johnson q b => exact ⟨by simpa [Wire.capacity,hk] using cap,by simpa [hk] using eq⟩
  · intro h
    have hp := h.shape
    refine ⟨hp.bridgeNonce,⟨hp.levels,?_⟩,hp.closing,hp.closingForms,hp.closingNonces,hp.closingNonce⟩
    intro i hi
    have pi : i < p.levels.size := by rw [hp.levels]; exact hi
    have di : i < d.levels.size := by rw [hd.levels]; exact hi
    rw [positionsAt,getElem!_pos st.schedule.levels i hi,getElem!_pos d.levels i di,
      getElem!_pos p.levels i pi]
    have l := hp.level i hi
    obtain ⟨width,count,kind⟩ := h.hints i hi
    have hk := Schedule.fold_count hs.valid (l := st.schedule.levels[i]) (by simp [Array.getElem_mem])
    refine ⟨⟨l.batchNonce,⟨l.rounds.trans hk.symm,l.forms,l.nonces.trans hk.symm,?_⟩,
      ⟨l.overflow,l.message⟩,l.positionNonce,width⟩,count,?_⟩
    · intro j hj
      have hn := l.roundNonce j (by omega)
      rw [getElem!_pos st.schedule.levels[i].foldBits j hj] at hn
      exact hn
    · have pos := (Level.hints (Schedule.limits hs.valid i hi) (hd.level i hi).words).1
      have cap := st.schedule.levels[i].positions_capacity d.levels[i].words
      rw [hintSiblings,ite_eq_right (by omega)]
      cases he : st.schedule.levels[i].kind with
      | exact =>
        rw [he] at kind
        simp [Wire.capacity,he,kind.1,kind.2]
      | johnson q b => rw [he] at kind; exact kind.2

/-- The plan constructs a complete shaped proof, or recovers one from its given encoding. -/
theorem opening_plan {st : State} {d : Draws} (hs : st.WellFormed) (hd : d.Shaped st.schedule) :
    Plan (drawnLayout st d) (fun p : Opening => p.parameters = st.parameters ∧ p.StreamShaped st.schedule d)
      (writeBody st.schedule false) (Prepared st d) := by
  let s := st.schedule
  have ls := list_plan s.levels.toList.zipIdx (levelMessages st d)
    (fun z => FromHints s z.2 z.1 (positionsAt st d z.2)) (levelEncoding s false)
    (fun z => LevelBlocks s z.2 z.1 (positionsAt st d z.2)) (by
      rintro ⟨l,i⟩ h
      obtain ⟨hi,he⟩ := getElem?_eq_some_iff.mp (List.mk_mem_zipIdx_iff_getElem?.mp h)
      subst l
      refine level_plan s i _ _ hi ?_
      have di : i < d.levels.size := by rw [hd.levels]; exact hi
      rw [positionsAt,getElem!_pos st.schedule.levels i hi,getElem!_pos d.levels i di]
      exact (Level.hints (Schedule.limits hs.valid i hi) (hd.level i hi).words).2.2.2)
  have plan := (nonce_plan .bridge 0 s.bridgeBits (Or.inl rfl)).product
    (ls.product (rounds_plan .closing s.levels.size false s.closingBits (Or.inr rfl)))
  rw [layout_eq]
  refine plan.repack (fun (b,ps,rs,ns) => ⟨st.parameters,b,ps.toArray,rs,ns⟩) ?_ ?_ ?_
  · rintro ⟨b,ps,rs,ns⟩ ⟨hb,levels,close⟩
    refine ⟨⟨rfl,(shape_iff hs hd _).mp ⟨hb,by simpa using levels,close⟩⟩,?_⟩
    rw [body_encoding _ _ _ (by simpa using levels.length)]
  · rintro ⟨param,b,ps,rs,ns⟩ ⟨eq,h⟩
    change param = st.parameters at eq
    subst param
    exact ⟨(b,ps.toList,rs,ns),(shape_iff hs hd _).mpr h,by simp⟩
  · rintro full c ⟨b,ps,rs,ns⟩ _ ⟨bridge,levels,close⟩
    exact ⟨bridge,by simpa [s,nonceMessages] using levels,close⟩

end BinaryJoltQed.Verifier.Whir.OrderedProof
