import BinaryJoltQed.Verifier.Commitment.Whir.Passes

/-!
# Counted opening sections

The scan checks both counts before skipping their payloads. Parsing repeats the count reads
and uses their values to construct the leaves and siblings. The final size check turns these
local agreements into a characterization of complete sections.
-/

namespace BinaryJoltQed.Verifier.Whir.Codec

open Transcript Wire

variable {b : ByteArray} {i j n : Nat}

/-- A successful count consumes the canonical encoding of an unsigned 32-bit number. -/
private theorem count_ok {span : WireSpan} :
    count b span i = .ok (n,j) ↔ n < 2^32 ∧ Segment b i j (le32 n.toUInt32) := by
  constructor
  · intro h
    unfold count at h
    split at h
    · rename_i fit
      obtain ⟨hn,hj⟩ := Prod.mk.inj (Except.ok.inj h)
      have lt : n < 2^32 := hn ▸ (read_lt b i 4 : readLE b i 4 < 2^32)
      have fits : j ≤ b.size := hj ▸ fit
      exact ⟨lt, (count_segment (b := b) (i := i) (j := j) lt).mpr ⟨hj.symm, fits, hn⟩⟩
    · contradiction
  · rintro ⟨lt, h⟩
    obtain ⟨hj, hf, hn⟩ := (count_segment lt).mp h
    have fits : i + 4 ≤ b.size := hj.symm ▸ hf
    rw [count, ite_eq_left fits]
    exact congrArg Except.ok (Prod.ext hn hj.symm)

/-- A lifted grammar check keeps the offset on success. -/
private theorem check_ok {c : Except WireError Unit} {x : Unit} :
    (StateT.lift c : WireRead Unit) i = .ok (x,j) ↔ c = .ok () ∧ i = j := by
  cases x
  cases c with
  | error e =>
    change Except.error e = (Except.ok ((),j) : Except WireError (Unit × Nat)) ↔ _
    simp
  | ok u =>
    cases u
    change Except.ok (ε := WireError) ((), i) = .ok ((), j) ↔ _
    simp

/-- A leaf payload is exactly the given number of complete rows. -/
private theorem paired_leaves (b : ByteArray) (i w n : Nat) :
    Paired b (skip b (.leaves i) (n*w)) (leaves b i w n)
      (fun x => x.width = w ∧ x.count = n) Leaves.bytes := by
  apply skipped
  · intro start hf
    rw [leaves, dite_eq_left hf]
    exact ⟨_, rfl, ⟨rfl,rfl⟩, ⟨Nat.le_add_right _ _,hf,rfl⟩⟩
  · rintro start stop ⟨width,count,bytes,size⟩ ⟨rfl,rfl⟩ h
    have he := h.size
    change start + bytes.size = stop at he
    rw [size] at he
    subst stop
    have eq : bytes = b.extract start (start+count*width) := h.bytes
    subst bytes
    exact ⟨rfl, by rw [leaves, dite_eq_left h.fits]⟩

/-- Concatenated sibling digests in authentication order. -/
def digestBytes (xs : Array Digest) :=
  xs.foldl (fun a d => a ++ (Msg.digest d).encode) ByteArray.empty

/-- On a complete span, each bounded digest read agrees with total indexing. -/
private theorem digest_read (level : Nat) (hf : i+32*n ≤ b.size) :
    digests b level n i = .ok (rootsAt b i n,i+32*n) := by
  rw [digests, dite_eq_left hf]
  refine congrArg (fun a => Except.ok (a, i+32*n)) ?_
  unfold rootsAt
  apply congrArg (Array.ofFn (n := n) (α := Digest))
  funext t
  exact root_eq b (i+32*t.val) (by omega)

/-- A digest payload is the concatenation of exactly the declared number of roots. -/
private theorem paired_digests (b : ByteArray) (i n : Nat) :
    Paired b (skip b (.digests i) (32*n)) (digests b i n)
      (fun x => x.size = n) digestBytes := by
  apply skipped
  · intro start hf
    have hs : (rootsAt b start n).size = n := by simp [rootsAt]
    refine ⟨_, digest_read i hf, hs, roots_segment.mpr ?_⟩
    rw [hs]
    exact ⟨rfl,hf,rfl⟩
  · intro start stop xs hs seg
    have h := roots_segment.mp seg
    rw [hs] at h
    obtain ⟨rfl,hf,rfl⟩ := h
    exact ⟨rfl,digest_read i hf⟩

/-- Both counts fit on the wire and pass the level's grammar checks. -/
structure CountsOk (i : Nat) (l : Level) (ls : Leaves) (ds : Array Digest) : Prop where
  fits : ls.count < 2^32 ∧ ds.size < 2^32
  leaves : checkLeafCount i l ls.count = .ok ()
  digests : checkDigestCount i l ls.count ds.size = .ok ()

/-- The two executable checks are the exact and Johnson cases of the wire predicate. -/
theorem counts_iff (i : Nat) (l : Level) (ls : Leaves) (ds : Array Digest) :
    CountsOk i l ls ds ↔ (ls.count < 2^32 ∧ ds.size < 2^32) ∧
      match l.kind with
      | .exact => ls.count = 2^l.d ∧ ds = #[]
      | .johnson q _ => 1 ≤ ls.count ∧ ls.count ≤ min q (2^l.d) ∧ ds.size ≤ ls.count*l.d := by
  have checks : CountsOk i l ls ds ↔ (ls.count < 2^32 ∧ ds.size < 2^32) ∧
      checkLeafCount i l ls.count = .ok () ∧ checkDigestCount i l ls.count ds.size = .ok () :=
    ⟨fun h => ⟨h.fits,h.leaves,h.digests⟩, fun h => ⟨h.1,h.2.1,h.2.2⟩⟩
  rw [checks]
  cases hk : l.kind <;>
    simp [checkLeafCount, checkDigestCount, capacity, hk, Array.size_eq_zero_iff,
      Nat.one_le_iff_ne_zero, and_assoc]

/-- First pass on the counted authentication data. -/
private def scanHints (b : ByteArray) (i : Nat) (l : Level) : WireRead Unit := do
  let m ← count b (.leafCount i)
  checkLeafCount i l m
  skip b (.leaves i) (m*l.leafBytes)
  let n ← count b (.digestCount i)
  checkDigestCount i l m n
  skip b (.digests i) (32*n)

/-- Second pass on the same counted authentication data. -/
private def parseHints (b : ByteArray) (i : Nat) (l : Level) :
    WireRead (Leaves × Array Digest) := do
  let m ← count b (.leafCount i)
  let ls ← leaves b i l.leafBytes m
  let n ← count b (.digestCount i)
  let ds ← digests b i n
  pure (ls,ds)

/-- The two count words delimit the leaf and digest payloads uniquely. -/
private theorem paired_hints (b : ByteArray) (i : Nat) (l : Level) :
    Paired b (scanHints b i l) (parseHints b i l)
      (fun p => p.1.width = l.leafBytes ∧ CountsOk i l p.1 p.2)
      (fun p => le32 p.1.count.toUInt32 ++ p.1.bytes ++ le32 p.2.size.toUInt32 ++
        digestBytes p.2) := by
  constructor
  · intro start stop _ h
    unfold scanHints at h
    obtain ⟨m,a,hm,h⟩ := bind_ok.mp h
    obtain ⟨_,a',cm,h⟩ := bind_ok.mp h
    obtain ⟨leafCheck,rfl⟩ := check_ok.mp cm
    obtain ⟨_,k,u,h⟩ := bind_ok.mp h
    obtain ⟨n,z,hn,h⟩ := bind_ok.mp h
    obtain ⟨_,z',cn,v⟩ := bind_ok.mp h
    obtain ⟨digestCheck,rfl⟩ := check_ok.mp cn
    obtain ⟨ml,ms⟩ := count_ok.mp hm
    obtain ⟨nl,ns⟩ := count_ok.mp hn
    obtain ⟨ls,rl,⟨hw,rfl⟩,bl⟩ := (paired_leaves b i l.leafBytes m).sound ms.fits u
    obtain ⟨ds,rd,rfl,bd⟩ := (paired_digests b i n).sound ns.fits v
    refine ⟨(ls,ds), ?_, ⟨hw,⟨⟨ml,nl⟩,leafCheck,digestCheck⟩⟩, ((ms.append bl).append ns).append bd⟩
    exact bind_ok.mpr ⟨_,_,hm,bind_ok.mpr ⟨_,_,rl,bind_ok.mpr ⟨_,_,hn,
      bind_ok.mpr ⟨_,_,rd,rfl⟩⟩⟩⟩
  · rintro start stop ⟨ls,ds⟩ ⟨hw,hc⟩ seg
    obtain ⟨z, before, bd⟩ := seg.split
    obtain ⟨k, before, ns⟩ := before.split
    obtain ⟨a, ms, bl⟩ := before.split
    have hm := (count_ok (span := .leafCount i)).mpr ⟨hc.fits.1,ms⟩
    have hn := (count_ok (span := .digestCount i)).mpr ⟨hc.fits.2,ns⟩
    obtain ⟨u,rl⟩ := (paired_leaves b i l.leafBytes ls.count).complete (x := ls) ⟨hw,rfl⟩ bl
    obtain ⟨v,rd⟩ := (paired_digests b i ds.size).complete (x := ds) rfl bd
    constructor
    · exact bind_ok.mpr ⟨_,_,hm,bind_ok.mpr ⟨(),a,check_ok.mpr ⟨hc.leaves,rfl⟩,
        bind_ok.mpr ⟨_,_,u,bind_ok.mpr ⟨_,_,hn,bind_ok.mpr ⟨(),z,
          check_ok.mpr ⟨hc.digests,rfl⟩,v⟩⟩⟩⟩⟩
    · exact bind_ok.mpr ⟨_,_,hm,bind_ok.mpr ⟨_,_,rl,bind_ok.mpr ⟨_,_,hn,
        bind_ok.mpr ⟨_,_,rd,rfl⟩⟩⟩⟩

/-- A scheduled level with explicit, checked counts. -/
def CountedLevel (s : Schedule) (d : Level × Nat) (p : LevelProof) : Prop :=
  LevelOk s d.2 d.1 p ∧ CountsOk d.2 d.1 p.leaves p.digests

/-- The two passes agree through a whole scheduled level. -/
theorem paired_level (b : ByteArray) (s : Schedule) (i : Nat) (l : Level)
    (hi : i < s.levels.size) :
    Paired b (scanLevel b s i l) (parseLevel b s i l) (CountedLevel s (l,i))
      (levelBytes s i l true) := by
  have batch := paired_nonce b ⟨.batch,i,0⟩ (s.batchBits i)
  have folds := paired_rounds b (fun j => ⟨.fold,i,j⟩) l.isJohnson l.foldBits
  have msg := paired_message b s i l hi
  have pos := paired_nonce b ⟨.positions,i,0⟩ l.positionBits
  have parts := (((batch.product folds).product msg).product pos).product (paired_hints b i l)
  have paired := parts.repack (Q := CountedLevel s (l,i)) (g := levelBytes s i l true)
    (fun ((((a,rs),m),n),ls,ds) => ⟨a,rs.1,rs.2,m,n,ls,ds⟩) (by
      rintro ⟨⟨⟨⟨a,rs⟩,m⟩,n⟩,ls,ds⟩ ⟨⟨⟨⟨ha,hr⟩,hm⟩,hn⟩,hw,hc⟩
      exact ⟨⟨⟨ha,hr,hm,hn,hw⟩,hc⟩,by simp [levelBytes,digestBytes,ByteArray.append_assoc]⟩)
    (by
      intro p h
      exact ⟨((((p.batchNonce,(p.rounds,p.roundNonces)),p.message),p.positionNonce),
        p.leaves,p.digests), ⟨⟨⟨⟨h.1.batch,h.1.folds⟩,h.1.message⟩,h.1.position⟩,
          h.1.width,h.2⟩,rfl⟩)
  simp only [scanLevel, parseLevel, scanHints, parseHints, bind_assoc, pure_bind] at paired ⊢
  exact paired

/-- The complete section before the scan reports its final offset. -/
private def scanBody (s : Schedule) (b : ByteArray) : WireRead Unit := do
  let _ ← nonce b ⟨.bridge,0,0⟩ s.bridgeBits
  s.levels.toList.zipIdx.forM fun (l,i) => scanLevel b s i l
  s.closingBits.toList.zipIdx.forM (skipPair b (fun j => ⟨.closing,s.levels.size,j⟩) false)

/-- The typed read before discarding the final offset. -/
private def parseBody (p : UInt8) (s : Schedule) (b : ByteArray) : WireRead Opening := do
  let z ← nonce b ⟨.bridge,0,0⟩ s.bridgeBits
  let ls ← s.levels.toList.zipIdx.mapM fun (l,i) => parseLevel b s i l
  let (rs,ns) ← rounds b (fun j => ⟨.closing,s.levels.size,j⟩) false s.closingBits
  pure ⟨p,z,ls.toArray,rs,ns⟩

/-- The parsed shape uses the actual arrays of difficulties, even on an invalid schedule. -/
structure Section (p : UInt8) (s : Schedule) (x : Opening) : Prop where
  parameters : x.parameters = p
  bridge : NonceOk s.bridgeBits x.bridgeNonce
  levels : Aligned (CountedLevel s) s.levels.toList.zipIdx x.levels.toList
  closing : RoundsOk false s.closingBits (x.closingRounds,x.closingNonces)

/-- Both passes consume the bridge, levels and scalar closing rounds in order. -/
private theorem paired_body (p : UInt8) (s : Schedule) (b : ByteArray) :
    Paired b (scanBody s b) (parseBody p s b) (Section p s) (writeOpening s) := by
  have bridge := paired_nonce b ⟨.bridge,0,0⟩ s.bridgeBits
  have levels := paired_list (b := b) s.levels.toList.zipIdx
    (fun d => scanLevel b s d.2 d.1) (fun d => parseLevel b s d.2 d.1)
    (CountedLevel s) (levelEncoding s true) (by
      rintro ⟨l,i⟩ h
      have hi := List.snd_lt_of_mem_zipIdx h
      exact paired_level b s i l (by simpa using hi))
  have closing := paired_rounds b (fun j => ⟨.closing,s.levels.size,j⟩) false s.closingBits
  have paired := (bridge.product (levels.product closing)).repack
    (Q := Section p s) (g := writeOpening s)
    (fun (z,ls,rs,ns) => ⟨p,z,ls.toArray,rs,ns⟩) (by
      rintro ⟨z,ls,rs,ns⟩ ⟨hz,hl,hc⟩
      have size : ls.toArray.size = s.levels.size := by simpa using hl.length
      refine ⟨⟨rfl,hz,by simpa using hl,hc⟩,?_⟩
      rw [writeOpening, body_encoding _ _ _ size]) (by
        intro x h
        refine ⟨(x.bridgeNonce,x.levels.toList,x.closingRounds,x.closingNonces),
          ⟨h.bridge,h.levels,h.closing⟩,?_⟩
        simp only [Array.toArray_toList, ← h.parameters])
  simpa only [scanBody, parseBody, bind_assoc, pure_bind] using paired

/-- The indexed level at each schedule position satisfies both counted conditions. -/
private theorem Section.level {p : UInt8} {s : Schedule} {x : Opening} (h : Section p s x)
    (i : Nat) (hi : i < s.levels.size) :
    CountedLevel s (s.levels[i], i) (x.levels[i]'(by
      have len := h.levels.length
      simp only [Array.length_toList, List.length_zipIdx] at len
      omega)) := by
  have hx := h.levels.atIndex i (by simpa using hi)
  rw [List.getElem_zipIdx, Nat.zero_add] at hx
  exact hx

/-- Valid schedules turn the parse invariant into the standalone wire shape. -/
theorem Section.shaped {p : UInt8} {s : Schedule} {x : Opening} (h : Section p s x)
    (hv : s.valid) : x.WireShaped s := by
  have len : x.levels.size = s.levels.size := by simpa using h.levels.length
  refine ⟨⟨len,h.bridge,?_,h.closing.rounds,h.closing.forms,h.closing.nonces,h.closing.nonce⟩,
    ?_, fun i hi => (h.level i hi).1.width, ?_⟩
  · intro i hi
    exact (h.level i hi).1.shaped (Schedule.fold_count hv (by simp [Array.getElem_mem]))
  · intro l hl
    obtain ⟨i,hi,rfl⟩ := Array.getElem_of_mem hl
    exact (h.level i (by omega)).2.fits
  · intro i hi
    exact ((counts_iff ..).mp (h.level i hi).2).2

/-- A shaped level satisfies all checks performed during the first pass. -/
private theorem counted_of_shape {s : Schedule} {x : Opening} (hv : s.valid)
    (hx : x.WireShaped s) (i : Nat) (hi : i < s.levels.size) :
    CountedLevel s (s.levels[i],i) (x.levels[i]'(by rw [hx.shape.levels]; exact hi)) := by
  have h := hx.shape.level i hi
  have hk := Schedule.fold_count hv (l := s.levels[i]) (by simp [Array.getElem_mem])
  refine ⟨⟨h.batchNonce,⟨h.rounds.trans hk.symm,h.forms,h.nonces.trans hk.symm,?_⟩,
    ⟨h.overflow,h.message⟩,h.positionNonce,hx.width i hi⟩,
    (counts_iff ..).mpr ⟨hx.fits _ (Array.getElem_mem _),hx.counts i hi⟩⟩
  intro j hj
  change j < s.levels[i].foldBits.size at hj
  have hn := h.roundNonce j (by omega)
  rw [getElem!_pos s.levels[i].foldBits j hj] at hn
  exact hn

/-- A wire-shaped opening determines a complete sequence of counted messages. -/
theorem section_of_shape {p : UInt8} {s : Schedule} {x : Opening} (hv : s.valid)
    (hp : x.parameters = p) (hx : x.WireShaped s) : Section p s x := by
  have h := hx.shape
  refine ⟨hp,h.bridgeNonce,⟨by simp [h.levels],?_⟩,
    ⟨h.closing,h.closingForms,h.closingNonces,h.closingNonce⟩⟩
  intro i hi
  simp only [List.getElem_zipIdx, Array.getElem_toList, Nat.zero_add]
  exact counted_of_shape hv hx i (by simpa using hi)

/-- The scan accepts precisely a successful traversal to the end of the input. -/
private theorem first_ok (s : Schedule) (b : ByteArray) :
    firstPass s b = .ok () ↔ scanBody s b 0 = .ok ((),b.size) := by
  have eq : scan s b = StateT.run' (scanBody s b >>= fun _ => get) 0 := by
    simp only [scan, scanBody, bind_assoc]
    rfl
  rw [firstPass, eq]
  have run : StateT.run' (scanBody s b >>= fun _ => get) 0 =
      Prod.snd <$> scanBody s b 0 := by
    rw [StateT.run', show (scanBody s b >>= fun _ => get) 0 =
        (scanBody s b 0 >>= fun z => Except.ok (z.2,z.2)) from rfl]
    cases scanBody s b 0 <;> rfl
  rw [run]
  cases h : scanBody s b 0 with
  | error e => simp [Bind.bind, Except.bind, Functor.map, Except.map]
  | ok z =>
    obtain ⟨_,n⟩ := z
    by_cases hn : n = b.size
    · subst n; exact iff_of_true (by simp [Bind.bind, Except.bind, Functor.map, Except.map]; rfl) rfl
    · simp [Bind.bind, Except.bind, Functor.map, Except.map, hn, throw]

/-- A successful scan gives the unique parser result and its original bytes. -/
theorem parse_of_first (p : UInt8) {s : Schedule} (h : firstPass s b = .ok ()) :
    ∃ x, parse p s b = .ok x ∧ Section p s x ∧ writeOpening s x = b := by
  obtain ⟨x,hr,hx,seg⟩ := (paired_body p s b).sound (Nat.zero_le _) ((first_ok s b).mp h)
  refine ⟨x,?_,hx,seg.bytes.trans ByteArray.extract_zero_size⟩
  change (Prod.fst <$> parseBody p s b 0) = _
  rw [hr]
  rfl

/-- A complete shaped section succeeds in both passes. -/
theorem decode_section {p : UInt8} {s : Schedule} {x : Opening} (h : Section p s x) :
    Wire.decode p s (writeOpening s x) = .ok x := by
  obtain ⟨hs,hr⟩ := (paired_body p s _).complete h (Segment.whole _)
  rw [Wire.decode, (first_ok _ _).mpr hs]
  change (Prod.fst <$> parseBody p s (writeOpening s x) 0) = _
  rw [hr]
  rfl

end BinaryJoltQed.Verifier.Whir.Codec
