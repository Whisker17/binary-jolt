import BinaryJoltQed.Piop.Reduce.Ports.Statements
import BinaryJoltQed.Cycle.Access.Decode
import Batteries.Data.BitVec.Lemmas

/-!
# Decoded words and the record link

A decoded record selects one catalogue pair. Its result and increment forms agree bit by bit
with the machine words. Boolean record and lane points then isolate the link and comparison
equations of a single record.
-/

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i Verifier.Transcript

variable {geometry : PortGeometry} {family : StraddleFamily} {reads : PointerReads geometry family}
  {row : RecordRow family (geometry.shape family)} {record : StraddleRecord}

/-- Each listed pair occurs just once in its family. -/
private theorem pairs_nodup (family : StraddleFamily) : family.pairs.Nodup := by
  cases family <;> decide

/-- A decoded row has exactly one set flag, the one for the listed pair. -/
theorem live_flag (h : Decodes reads row record) :
    ∃ flag, family.pair flag = ⟨record.kind, record.offset⟩ ∧
      ∀ other, row.flag other = decide (other = flag) := by
  obtain ⟨flag, hFlag⟩ := List.mem_iff_get.mp h.listed
  refine ⟨flag, hFlag, fun other => ?_⟩
  rw [h.flag, ← hFlag]
  have hi : family.pair other = family.pairs.get flag ↔ other = flag :=
    (pairs_nodup family).get_inj_iff
  exact decide_eq_decide.mpr hi

/-- The selector of a live row is one. -/
theorem selector_live (h : Decodes reads row record) : row.selectorSum = 1 := by
  obtain ⟨flag, _, hOnly⟩ := live_flag h
  simp [RecordRow.selectorSum, RecordRow.flagValue, hOnly, bitValue]

/-- At either lane the decoded old word is the committed word. -/
theorem old_live (h : Decodes reads row record) (lane : Fin 2) :
    row.oldWord lane = Straddle.oldWord record lane := by
  fin_cases lane
  · exact h.oldLow
  · exact h.oldHigh

/-- The catalogue determines whether the selected instruction stores a word. -/
private theorem live_kind (h : Decodes reads row record) :
    record.kind.isStore = (family == .store) := by
  have hPair := h.listed
  unfold StraddleFamily.pairs at hPair
  obtain ⟨kind, hKind, hOffset⟩ := List.mem_flatMap.mp hPair
  obtain ⟨_, _, he⟩ := List.mem_map.mp hOffset
  have hk : kind = record.kind := congrArg StraddlePair.kind he
  rw [← hk]
  cases family
  · simp [Straddle.Family.kinds] at hKind
    rcases hKind with (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl) <;> rfl
  · simp [Straddle.Family.kinds] at hKind
    rcases hKind with (rfl | rfl | rfl) <;> rfl

/-- A bit of the concatenated pair is the corresponding bit of the selected word. -/
private theorem pair_bit (h : Decodes reads row record) (lane : Fin 2) (bit : Fin 64) :
    record.oldPair.getLsbD (64 * lane.val + bit.val) = (row.oldWord lane).getLsbD bit.val := by
  rw [StraddleRecord.oldPair, BitVec.getLsbD_append]
  fin_cases lane <;> simp [bit.isLt, h.oldLow, h.oldHigh]

/-- A bit XOR is field addition. -/
private theorem bit_xor (a b : Bool) : bitValue (a ^^ b) = bitValue a + bitValue b := by
  cases a <;> cases b <;> simp [bitValue, CharTwo.add_self_eq_zero]

/-- The six coordinates of a word-bit index need no truncation. -/
private theorem bit_index (bit : Fin 64) :
    indexPoint 6 bit = Protocol.bits (n := 6) (R := F128) bit := by
  unfold indexPoint
  congr 1
  exact Fin.ext (Nat.mod_eq_of_lt bit.isLt)

/-- A selected store reads the masked XOR increment of the decoded word. -/
theorem deriveDelta : DeltaFormEqIncrement := by
  intro g r t recd h flag hSet lane point
  have hPair := of_decide_eq_true ((h.flag flag).symm.trans hSet)
  have hStore : recd.kind.isStore = true := live_kind h
  rw [hPair]
  unfold deltaForm wordLift Protocol.lift
  refine Finset.sum_congr rfl fun bit _ => ?_
  rw [bit_index, equalityWeight]
  congr 1
  have hMask : (8 * recd.offset ≤ 64 * lane.val + bit.val ∧
      64 * lane.val + bit.val - 8 * recd.offset < 8 * recd.kind.width) ↔
      (8 * recd.offset ≤ 64 * lane.val + bit.val ∧
        64 * lane.val + bit.val < 8 * recd.offset + 8 * recd.kind.width) := by omega
  simp only [deltaBit, hMask, StraddleRecord.increment, hStore, BitVec.getLsbD_ofFnLE,
    bit.isLt, ↓reduceIte, h.source rfl, pair_bit h]
  by_cases hIn : 8 * recd.offset ≤ 64 * lane.val + bit.val ∧
      64 * lane.val + bit.val < 8 * recd.offset + 8 * recd.kind.width
  · rw [ite_eq_left hIn, ite_eq_left hIn]
    exact (bit_xor _ _).symm
  · rw [ite_eq_right hIn, ite_eq_right hIn]
    rfl

/-- Word lift sends XOR to addition. -/
theorem wordLift_xor (p : Fin 6 → F128) (a b : BitVec 64) :
    wordLift p (a ^^^ b) = wordLift p a + wordLift p b := by
  unfold wordLift Protocol.lift
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun bit _ => ?_
  rw [BitVec.getLsbD_xor, ← mul_add]
  exact congrArg (_ * ·) (bit_xor _ _)

/-- A straddling byte offset fits in the three low bits. -/
private theorem offset_lt (r : StraddleRecord) : r.offset < 8 :=
  (of_decide_eq_true r.straddling).1

/-- The byte offset and the aligned address occupy disjoint bits of the link key. -/
theorem lift_address (p : Fin 6 → F128) (r : StraddleRecord) :
    wordLift p (BitVec.ofNat 64 (8 * r.baseWord + r.offset)) =
    wordLift p (BitVec.ofNat 64 (8 * r.baseWord)) + wordLift p (BitVec.ofNat 64 r.offset) := by
  rw [← wordLift_xor]
  congr 1
  have hShift : 8 * r.baseWord = r.baseWord <<< 3 := by rw [Nat.shiftLeft_eq]; omega
  have hOff : r.offset < 2 ^ 3 := offset_lt r
  rw [hShift, Nat.shiftLeft_add_eq_or_of_lt hOff]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ofNat, hi, decide_true, Bool.true_and,
    Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases hLow : i < 3
  · simp [show ¬3 ≤ i by omega]
  · have hZero := Nat.testBit_lt_two_pow (lt_of_lt_of_le hOff
      (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hLow)))
    simp [hZero]

/-- Load result bits use the same low bits, sign bits and zero bits as the machine. -/
private theorem result_live (h : Decodes reads row record) (p : Fin 6 → F128) :
    resultForm ⟨record.kind, record.offset⟩ p row = wordLift p record.loadResult := by
  unfold resultForm wordLift Protocol.lift
  refine Finset.sum_congr rfl fun bit _ => ?_
  rw [bit_index, equalityWeight]
  congr 1
  by_cases hDiscard : record.kind.discards
  · simp [resultBit, StraddleRecord.loadResult, hDiscard]
  unfold resultBit StraddleRecord.loadResult
  rw [ite_eq_right hDiscard, ite_eq_right hDiscard, BitVec.getLsbD_ofFnLE, dite_eq_left bit.isLt]
  by_cases hIn : bit.val < 8 * record.kind.width <;> cases record.kind.signExtends <;>
    simp [hIn, RecordRow.oldPairBit, h.oldLow, h.oldHigh, StraddleRecord.oldPair, bitValue]

/-- The selected value is the store source, a load result, or zero for a discard. -/
private theorem selected_value (h : Decodes reads row record) (p : Fin 6 → F128)
    (flag : Fin family.flagCount) (hFlag : family.pair flag = ⟨record.kind, record.offset⟩) :
    (if family.hasValue flag then valueForm flag p row else 0) =
      if family = StraddleFamily.store then wordLift p record.source
      else wordLift p record.loadResult := by
  cases family
  · unfold StraddleFamily.pair at hFlag
    simp only [StraddleFamily.hasValue, Straddle.Family.hasValue, valueForm, StraddleFamily.pair,
      hFlag, StraddleFamily.load, StraddleFamily.store, reduceCtorEq, false_or, ↓reduceIte]
    cases hd : record.kind.discards
    · exact result_live h p
    · simp [StraddleRecord.loadResult, hd, wordLift, Protocol.lift]
  · simp [StraddleFamily.hasValue, valueForm, h.source rfl]

/-- In a decoded row all three sums select the same pair. -/
theorem deriveKey (hp : PointerReadsOfDecodes) : RecordKeyOfDecodes := by
  intro g f r t recd p h
  obtain ⟨flag, hPair, hOnly⟩ := live_flag h
  have hBase := (hp g f r t recd h).2.1 p
  have hOff (i) (hi : i ≠ flag) : t.flagValue i = 0 := by
    simp [RecordRow.flagValue, bitValue, hOnly, hi]
  have hOn : t.flagValue flag = 1 := by simp [RecordRow.flagValue, bitValue, hOnly]
  unfold recordKey
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> dsimp only
  · rw [Finset.sum_eq_single_of_mem flag (Finset.mem_univ _) (fun i _ hi => by simp [hOff i hi])]
    rw [hOn, one_mul, hPair]
  · rw [Finset.sum_eq_single_of_mem flag (Finset.mem_univ _) (fun i _ hi => by simp [hOff i hi])]
    rw [hOn, one_mul, hPair, hBase, lift_address, add_comm]
  · rw [Finset.sum_eq_single_of_mem flag (Finset.mem_univ _) (fun i _ hi => by simp [hOff i hi])]
    simp only [hOn, one_mul]
    exact selected_value h p flag hPair

/-- Boolean word-bit points distinguish every pair of words. -/
theorem wordLift_injective {a b : BitVec 64}
    (h : ∀ p, wordLift p a = wordLift p b) : a = b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have he := h (Protocol.bits (n := 6) ⟨i, hi⟩)
  simp only [wordLift, Protocol.lift_bits] at he
  by_contra hn
  cases ha : a.getLsbD i <;> cases hb : b.getLsbD i <;> simp_all

/-- Reading the bits of the low-first integer recovers the original vertex. -/
theorem vertex_recovered {m : ℕ} (s : Vertex m) :
    recordVertex m (finFunctionFinEquiv s).val = s := by
  funext j
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv s) j
  rw [Equiv.symm_apply_apply] at h
  unfold recordVertex
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
  generalize s j = bit
  fin_cases bit <;> decide

/-- A record vertex and its integer index give the same field point. -/
theorem vertex_bits {m : ℕ} (s : Vertex m) :
    Protocol.bits (finFunctionFinEquiv s) = vertexPoint s := by
  funext j
  have h := congrFun (vertex_recovered s) j
  unfold recordVertex at h
  unfold Protocol.bits vertexPoint
  split at h <;> rename_i he
  · rw [ite_eq_left he, ← h]; rfl
  · rw [ite_eq_right he, ← h]; rfl

open Straddle

/-- A listed access has a nonzero code unique among all access kinds. -/
private theorem code_identifies (r : StraddleRecord) (kind : Option AccessKind)
    (he : (match kind with | some k => kindCodeField k | none => 0) = kindCodeField r.kind) :
    kind = some r.kind := by
  have hCode : (kind.map Straddle.kindCode).getD 0 = Straddle.kindCode r.kind := by
    have hBits := congrArg (fun x : F128 => x.toBitVec) he
    have hNum : BitVec.ofNat 128 ((kind.map Straddle.kindCode).getD 0) =
        BitVec.ofNat 128 (Straddle.kindCode r.kind) := by
      cases kind <;> simp only [kindCodeField, BF128Ghash.toBitVec_ofBitVec] at hBits <;> exact hBits
    have hL : (kind.map Straddle.kindCode).getD 0 < 2^128 := by
      cases kind with
      | none => decide
      | some k => cases k <;> decide
    have hR : Straddle.kindCode r.kind < 2^128 := by cases r.kind <;> decide
    simpa only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hL, Nat.mod_eq_of_lt hR] using
      congrArg BitVec.toNat hNum
  have hWide : 1 < r.kind.width := by
    have hc := r.straddling
    simp only [straddles, decide_eq_true_eq] at hc
    omega
  have hUnique : ∀ k : AccessKind, 1 < k.width → ∀ opt : Option AccessKind,
      (opt.map Straddle.kindCode).getD 0 = Straddle.kindCode k → opt = some k := by
    intro k hk opt
    cases k <;> try contradiction
    all_goals cases opt with
      | none => decide
      | some j => cases j <;> decide
  exact hUnique _ hWide _ hCode

/-- Three coordinate coefficients and the word-bit points recover each field of a link. -/
private theorem link_fields (f : StraddleFamily) (c : LinkCycle) (r : StraddleRecord) :
    (∀ α p, cycleLinkValue f α p c = recordLinkValue f α p r) ↔ LinkAgrees f c r := by
  have hCycle (α : LinkCoefficients) (p : Fin 6 → F128) :
      cycleLinkValue f α p c = α.kind * c.code + α.address * wordLift p c.address +
        α.value * wordLift p (cycleValueWord f c) := by
    cases f <;> simp [cycleLinkValue, linkValue, loadIncrement, cycleValueWord, wordLift_xor]
    all_goals rfl
  have hRecord (α : LinkCoefficients) (p : Fin 6 → F128) :
      recordLinkValue f α p r = α.kind * kindCodeField r.kind +
        α.address * wordLift p (BitVec.ofNat 64 (8 * r.baseWord + r.offset)) +
        α.value * wordLift p (recordValueWord f r) := by
    rw [lift_address]
    rfl
  simp only [hCycle, hRecord]
  constructor
  · intro h
    refine ⟨?_, wordLift_injective fun p => ?_, wordLift_injective fun p => ?_⟩
    · simpa using h ⟨1, 0, 0⟩ 0
    · simpa using h ⟨0, 1, 0⟩ p
    · simpa using h ⟨0, 0, 1⟩ p
  · intro h α p
    rw [h.code, h.address, h.value]

/-- Expand the record weights, then select each live record's cycle. -/
theorem sum_recordWeight {n m : ℕ} (records : Fin (2 ^ m) → Option StraddleRecord)
    (bound : ∀ i r, records i = some r → r.cycle < 2 ^ n)
    (u : Fin m → F128) (v : Fin (2 ^ n) → F128) :
    ∑ j, recordWeight records u j * v j =
      ∑ i, Protocol.eq u (Protocol.bits i) * match records i with
        | some r => v ⟨r.cycle % 2^n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩
        | none => 0 := by
  simp only [recordWeight, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases he : records i with
  | none => simp
  | some r =>
    have hc := bound i r he
    rw [Finset.sum_eq_single_of_mem (⟨r.cycle, hc⟩ : Fin (2^n)) (Finset.mem_univ _)]
    · simp [Nat.mod_eq_of_lt hc]
    · intro j _ hj
      have hne : r.cycle ≠ j.val := fun eq => hj (Fin.ext eq.symm)
      simp [hne]

/-- Link identities over the record cube are equivalent to individual record equations. -/
private theorem link_records {n m : ℕ} (f : StraddleFamily) (cycles : Fin (2^n) → LinkCycle)
    (records : Fin (2^m) → Option StraddleRecord)
    (bound : ∀ i r, records i = some r → r.cycle < 2 ^ n) :
    LinkIdentity f cycles records ↔
      ∀ i r, records i = some r →
        LinkAgrees f (cycles ⟨r.cycle % 2^n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩) r := by
  unfold LinkIdentity LinkIdentityAt recordLinkSum
  simp only [sum_recordWeight records bound]
  constructor
  · intro h i r he
    apply (link_fields _ _ _).mp
    intro α p
    simpa [Protocol.eq_bits, he] using h α p (Protocol.bits i)
  · intro h α p u
    refine Finset.sum_congr rfl fun i _ => ?_
    cases he : records i with
    | none => rfl
    | some r => exact congrArg (_ * ·) ((link_fields _ _ _).mpr (h i r he) α p)

/-- Concatenating a bounded address and cycle gives the unique matching index. -/
private theorem read_index (shape : ReadShape) (k : Fin (2 ^ shape.addressBits))
    (j : Fin (2 ^ shape.cycleBits)) (x : Fin (2 ^ (shape.addressBits + shape.cycleBits))) :
    ((cyclePart shape x).val = j.val ∧
      (addressPart shape x).val = k.val) ↔ x = Protocol.Tables.concat k j := by
  have h : x.val / 2 ^ shape.addressBits < 2 ^ shape.cycleBits := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), mul_comm, ← pow_add]
    exact x.isLt
  simp only [cyclePart, addressPart, Protocol.Tables.slice,
    Nat.mod_eq_of_lt h, pow_zero, Nat.div_one, Fin.ext_iff, Protocol.Tables.concat]
  constructor
  · rintro ⟨hJ, hK⟩
    rw [← hJ, ← hK, Nat.mod_add_div]
  · intro he
    rw [he, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt k.isLt,
      Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt k.isLt, zero_add]
    exact ⟨rfl, rfl⟩

/-- Summing the read table against a function evaluates it at each named address and cycle. -/
theorem read_table_sum {m : ℕ} (shape : ReadShape) (records : Fin (2^m) → Option StraddleRecord)
    (bound : ∀ i r, records i = some r →
      r.cycle < 2 ^ shape.cycleBits ∧ r.baseWord + 1 < 2 ^ shape.addressBits)
    (draw : ComparisonDraw m) (v : Fin (2 ^ shape.addressBits) → Fin (2 ^ shape.cycleBits) → F128) :
    ∑ x, portReadTable shape records draw x *
      v (addressPart shape x) (cyclePart shape x) =
      ∑ i, ∑ l : Fin 2, match records i with
        | none => 0
        | some r => draw.weight l i * v
            ⟨(r.baseWord + l.val) % 2 ^ shape.addressBits, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
            ⟨r.cycle % 2 ^ shape.cycleBits, Nat.mod_lt _ (Nat.two_pow_pos _)⟩ := by
  simp only [portReadTable, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun l _ => ?_
  cases he : records i with
  | none => simp
  | some r =>
    dsimp only
    obtain ⟨hc, hb⟩ := bound i r he
    have hk : r.baseWord + l.val < 2 ^ shape.addressBits := by omega
    let k : Fin (2 ^ shape.addressBits) := ⟨r.baseWord + l.val, hk⟩
    let j : Fin (2 ^ shape.cycleBits) := ⟨r.cycle, hc⟩
    have hAt := (read_index shape k j _).mpr rfl
    rw [Finset.sum_eq_single_of_mem (Protocol.Tables.concat k j) (Finset.mem_univ _)]
    · rw [ite_eq_left hAt, Fin.ext hAt.1, Fin.ext hAt.2]
      simp [k, j, Nat.mod_eq_of_lt hc, Nat.mod_eq_of_lt hk]
    · intro x _ hx
      rw [ite_eq_right (mt (read_index shape k j x).mp hx), zero_mul]

/-- The comparison accepts every draw exactly when each lane contains its old RAM word. -/
private theorem compare_records {m : ℕ} (shape : ReadShape)
    (records : Fin (2^m) → Option StraddleRecord)
    (bound : ∀ i r, records i = some r →
      r.cycle < 2 ^ shape.cycleBits ∧ r.baseWord + 1 < 2 ^ shape.addressBits)
    (memory : ℕ → Fin (2 ^ shape.addressBits) → BitVec 64) :
    (∀ p draw, (⟨memory, records, p⟩ :
      ComparisonStatement shape m).HoldsAt draw) ↔
    ∀ i r, records i = some r → ∀ l : Fin 2,
      oldWord r l = memory r.cycle
        ⟨(r.baseWord + l.val) % 2 ^ shape.addressBits, Nat.mod_lt _ (Nat.two_pow_pos _)⟩ := by
  simp only [ComparisonStatement.HoldsAt, ComparisonStatement.readSide, historyTable, portReadTarget]
  have hRead (p : Fin 6 → F128) (d : ComparisonDraw m) :=
    read_table_sum shape records bound d (fun k j => Protocol.lift (memory j.val k) p)
  simp only [hRead]
  constructor
  · intro h i r he l
    refine wordLift_injective fun p => ?_
    let d : ComparisonDraw m := ⟨Fin.cons (if l = 0 then 0 else 1) (Protocol.bits i), 1⟩
    have hw (l' : Fin 2) (i' : Fin (2^m)) :
        d.weight l' i' = if i = i' then (if l = l' then 1 else 0) else 0 := by
      fin_cases l <;> fin_cases l' <;>
        simp [d, ComparisonDraw.weight, laneWeight, Protocol.eq_bits, CharTwo.add_self_eq_zero]
    have hc := (bound i r he).1
    have hh := h p d
    rw [Finset.sum_eq_single_of_mem i (Finset.mem_univ _),
      Finset.sum_eq_single_of_mem i (Finset.mem_univ _)] at hh
    · simpa [wordLift, he, hw, Nat.mod_eq_of_lt hc] using hh.symm
    all_goals
      intro i' _ hi
      cases records i' <;> simp [hw, Ne.symm hi]
  · intro h p d
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun l _ => ?_
    cases he : records i with
    | none => rfl
    | some r => simp [Nat.mod_eq_of_lt (bound i r he).1, h i r he l]

/-- At bounded addresses the link and the old words are precisely machine agreement. -/
private theorem agrees_iff (h : Decodes reads row record) (config : Configuration)
    (state : State (2^geometry.logRamWords)) (code : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (hWidth : geometry.logRamWords ≤ 61) (hIndex : parts.ramIndex.toNat < 2^61) :
    record.Agrees config state code base parts ↔
      LinkAgrees family (linkCycleOf config code base parts) record ∧
        ∀ lane : Fin 2, oldWord record lane = state.ram
          ⟨(record.baseWord + lane.val) % 2^geometry.logRamWords,
            Nat.mod_lt _ (Nat.two_pow_pos _)⟩ := by
  have hOld := h.baseBound
  have hLow : record.baseWord < 2^geometry.logRamWords := by omega
  have hLimit : record.baseWord < 2^61 :=
    hLow.trans_le (Nat.pow_le_pow_right (by decide) hWidth)
  have hOff := offset_lt record
  have hAddress :
      (linkCycleOf config code base parts).address =
        BitVec.ofNat 64 (8 * record.baseWord + record.offset) ↔
      record.baseWord = parts.ramIndex.toNat ∧ record.offset = parts.pos.toNat % 8 := by
    rw [← BitVec.toNat_inj, BitVec.toNat_ofNat]
    have hc : (linkCycleOf config code base parts).address.toNat =
        8 * parts.ramIndex.toNat + parts.pos.toNat % 8 := ramAddress_toNat code base parts 0 hIndex
    rw [hc, Nat.mod_eq_of_lt (show 8 * record.baseWord + record.offset < 2^64 by omega)]
    omega
  have hStore := live_kind h
  constructor
  · intro ha
    refine ⟨⟨?_, hAddress.mpr ⟨ha.baseWord, ha.offset⟩, ?_⟩, ?_⟩
    · simp [linkCycleOf, ha.kind]
    · cases family
      · exact (ha.result hStore).symm
      · exact (ha.source hStore).symm
    · intro lane
      fin_cases lane
      · simpa [oldWord, Nat.mod_eq_of_lt hLow] using ha.oldLow
      · simpa [oldWord, Nat.mod_eq_of_lt hOld] using ha.oldHigh
  · rintro ⟨hl, hm⟩
    obtain ⟨hb, ho⟩ := hAddress.mp hl.address
    refine ⟨code_identifies record _ hl.code, hb, ho, hOld, ?_, ?_, ?_, ?_⟩
    · simpa [oldWord, Nat.mod_eq_of_lt hLow] using hm 0
    · simpa [oldWord, Nat.mod_eq_of_lt hOld] using hm 1
    · intro hs
      cases family
      · simp [hs] at hStore
      · exact hl.value.symm
    · intro hs
      cases family
      · exact hl.value.symm
      · simp [hs] at hStore

/-- The link, both comparisons and the store equations characterize record agreement. -/
theorem deriveLink (hd : DeltaFormEqIncrement) : LinkTableIdentityIff := by
  intro g f cfg rows bases parts states table decoded post hWidth hIndex ht cycles records comparison
  have hDecode (s) (r) (he : decoded s = some r) :
      Decodes (pointerReads g f) (table s) r := by
    simpa only [he] using ht s
  have bounds (i : Fin (2^g.recordBits f)) (r : StraddleRecord) (he : records i = some r) :
      r.cycle < 2^g.logCycles ∧ r.baseWord + 1 < 2^g.logRamWords := by
    have h := hDecode (recordVertex _ i.val) r he
    exact ⟨h.cycleBound, h.baseBound⟩
  dsimp only [comparison]
  rw [link_records f cycles records (fun i r he => (bounds i r he).1)]
  erw [compare_records g.readShape records bounds]
  constructor
  · rintro ⟨hl, hm, hs⟩ s r he
    have h := hDecode s r he
    refine ⟨h.cycleBound, ?_, ?_⟩
    · let i := finFunctionFinEquiv s
      have hh : records i = some r := by simp only [records, i, vertex_recovered, he]
      apply (agrees_iff h _ _ _ _ _ hWidth (hIndex _)).mpr
      exact ⟨by simpa only [cycles, Nat.mod_eq_of_lt h.cycleBound] using hl i r hh,
        by simpa only [PortGeometry.readShape, Nat.mod_eq_of_lt h.cycleBound] using hm i r hh⟩
    · intro hf lane
      subst f
      obtain ⟨flag, _, hOnly⟩ := live_flag h
      have hFlag : (table s).flag flag = true := by simp [hOnly]
      apply wordLift_injective
      intro p
      rw [hs rfl s flag hFlag lane p, hd _ _ _ _ h flag hFlag, oldWordForm,
        old_live h, wordLift_xor]
  · intro hAgree
    have hm (i) (r) (he : records i = some r) :=
      (agrees_iff (hDecode (recordVertex _ i.val) r he) _ _ _ _ _ hWidth
        (hIndex ⟨r.cycle, (bounds i r he).1⟩)).mp (hAgree _ _ he).choose_spec.1
    refine ⟨?_, ?_, ?_⟩
    · intro i r he
      simpa only [cycles, Nat.mod_eq_of_lt (bounds i r he).1] using (hm i r he).1
    · intro i r he
      simpa only [PortGeometry.readShape, Nat.mod_eq_of_lt (bounds i r he).1] using (hm i r he).2
    · intro hf s flag hFlag lane p
      subst f
      cases he : decoded s with
      | none =>
        have h := ht s
        rw [he] at h
        exact absurd hFlag (by simp [h.1 flag])
      | some r =>
        have h := hDecode s r he
        obtain ⟨_, _, hs⟩ := hAgree s r he
        rw [hs rfl lane, wordLift_xor, oldWordForm, old_live h, hd _ _ _ _ h flag hFlag]

end BinaryJoltQed.Piop.Reduce.Ports
