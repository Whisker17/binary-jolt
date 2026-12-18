import BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs

/-!
# Decoded records in the memory checks

After expanding the port sums over records and lanes, a live record contributes at one
cycle and one address per lane. For writes, odd multiplicity retains exactly one copy
of each increment at its cycle.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript BinaryJoltQed.Rv64i
open BinaryJoltQed.Piop.Hosted (cubeSum)

/-- The table sum after evaluating the old-word columns at Boolean lanes and slots. -/
def TableSum : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (view : O.Data → PortTables geometry) (data : O.Data) (input : PortInput geometry),
    let upstream := input.family family
    cubeSum ((portTableMember geometry family view input).summand data) =
      ∑ slot, ∑ lane : Fin 2,
        upstream.readWeight * Straddle.laneWeight (upstream.readPoint 0) lane *
          equalityWeight (Fin.tail upstream.readPoint) (vertexPoint slot) *
          (view data family slot).selectorSum * oldWordForm lane input.shared.wordBits
            (view data family slot)

/-- The access sum after evaluating the pointer columns at Boolean lanes and slots. -/
def AccessSum : Prop :=
  ∀ {O : OracleBundle} (geometry : PortGeometry) (family : StraddleFamily)
    (view : O.Data → PortTables geometry) (data : O.Data) (input : PortInput geometry),
    let upstream := input.family family
    let reads := pointerReads geometry family
    cubeSum ((portAccessMember geometry family reads view input).summand data) =
      ∑ slot, ∑ lane : Fin 2,
        upstream.readFold * upstream.readWeight * Straddle.laneWeight (upstream.readPoint 0) lane *
          equalityWeight (Fin.tail upstream.readPoint) (vertexPoint slot) *
          (view data family slot).selectorSum * cycleProduct reads input.shared.read
            (view data family slot) * headValue reads input.shared.address lane (view data family slot)

/-- The record selector of a live slot has field value one. -/
def LiveSelector : Prop :=
  ∀ {geometry : PortGeometry} {family : StraddleFamily} {reads : PointerReads geometry family}
    {row : RecordRow family (geometry.shape family)} {record : StraddleRecord},
    Decodes reads row record → row.selectorSum = 1

/-- The old word of a live slot is the corresponding word of the decoded record. -/
def LiveOldWord : Prop :=
  ∀ {geometry : PortGeometry} {family : StraddleFamily} {reads : PointerReads geometry family}
    {row : RecordRow family (geometry.shape family)} {record : StraddleRecord},
    Decodes reads row record → ∀ lane, row.oldWord lane = Straddle.oldWord record lane

/-- A combined memory index is uniquely determined by its address and cycle. -/
private theorem address_cycle_index (shape : Straddle.ReadShape)
    (word : Fin (2 ^ shape.addressBits)) (cycle : Fin (2 ^ shape.cycleBits))
    (index : Fin (2 ^ (shape.addressBits + shape.cycleBits))) :
    ((Straddle.cyclePart shape index).val = cycle.val ∧
      (Straddle.addressPart shape index).val = word.val) ↔
      index = Protocol.Tables.concat word cycle := by
  have hdiv : index.val / 2 ^ shape.addressBits < 2 ^ shape.cycleBits := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), Nat.mul_comm, ← pow_add]
    exact index.isLt
  simp only [Straddle.cyclePart, Straddle.addressPart, Protocol.Tables.slice,
    Nat.mod_eq_of_lt hdiv, pow_zero, Nat.div_one, Fin.ext_iff, Protocol.Tables.concat]
  constructor
  · rintro ⟨hc, hw⟩
    rw [← hc, ← hw, Nat.mod_add_div]
  · intro he
    rw [he, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt word.isLt,
      Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt word.isLt, zero_add]
    exact ⟨rfl, rfl⟩

/-- Summing a point mass in memory evaluates the two equality weights at its coordinates. -/
private theorem address_cycle_sum (shape : Straddle.ReadShape)
    (address : Fin shape.addressBits → F128) (point : Fin shape.cycleBits → F128)
    (word cycle : ℕ) (hword : word < 2 ^ shape.addressBits)
    (hcycle : cycle < 2 ^ shape.cycleBits) (weight : F128) :
    (∑ index, equalityWeight address (Protocol.bits (Straddle.addressPart shape index)) *
      equalityWeight point (Protocol.bits (Straddle.cyclePart shape index)) *
      (if (Straddle.cyclePart shape index).val = cycle ∧
          (Straddle.addressPart shape index).val = word then weight else 0)) =
      equalityWeight address (indexPoint shape.addressBits word) *
        equalityWeight point (indexPoint shape.cycleBits cycle) * weight := by
  let a : Fin (2 ^ shape.addressBits) := ⟨word, hword⟩
  let c : Fin (2 ^ shape.cycleBits) := ⟨cycle, hcycle⟩
  let index := Protocol.Tables.concat a c
  have hparts := (address_cycle_index shape a c index).mpr rfl
  rw [Finset.sum_eq_single index]
  · rw [ite_eq_left hparts, Fin.ext hparts.2, Fin.ext hparts.1]
    simp [indexPoint, Nat.mod_eq_of_lt hword, Nat.mod_eq_of_lt hcycle, a, c]
  · intro i _ hi
    rw [ite_eq_right (mt (address_cycle_index shape a c i).mp hi), mul_zero]
  · simp

/-- Move the memory sum inside the record and lane sums. -/
private theorem read_table_expansion {m : ℕ} (shape : Straddle.ReadShape)
    (records : Fin (2 ^ m) → Option StraddleRecord) (draw : Straddle.ComparisonDraw m)
    (address : Fin shape.addressBits → F128) (point : Fin shape.cycleBits → F128) :
    (∑ index, equalityWeight address (Protocol.bits (Straddle.addressPart shape index)) *
      equalityWeight point (Protocol.bits (Straddle.cyclePart shape index)) *
      Straddle.portReadTable shape records draw index) =
      ∑ slot, ∑ lane : Fin 2, ∑ index,
        equalityWeight address (Protocol.bits (Straddle.addressPart shape index)) *
          equalityWeight point (Protocol.bits (Straddle.cyclePart shape index)) *
          match records slot with
          | some record =>
            if (Straddle.cyclePart shape index).val = record.cycle ∧
                (Straddle.addressPart shape index).val = record.baseWord + lane.val then
              draw.weight lane slot
            else 0
          | none => 0 := by
  simp only [Straddle.portReadTable, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

/-- Decoding identifies the comparison and read-address sums with their memory claims. -/
theorem deriveReadClaims (hp : PointerReadsOfDecodes) (ht : TableSum) (ha : AccessSum)
    (hs : LiveSelector) (ho : LiveOldWord) : PortReadClaimsIff := by
  intro O geometry family view data input decoded
  dsimp only
  intro hdecode
  rw [ht geometry family view data input, ha geometry family view data input]
  refine and_congr (iff_of_eq (congrArg (Eq _) ?_)) (iff_of_eq (congrArg (Eq _) ?_))
  · unfold Straddle.portReadTarget
    rw [← Equiv.sum_comp finFunctionFinEquiv]
    refine Finset.sum_congr rfl fun slot _ => Finset.sum_congr rfl fun lane _ => ?_
    simp only [vertex_recovered]
    have h := hdecode slot
    cases he : decoded slot with
    | none =>
      rw [he] at h
      simp [RecordRow.selectorSum, RecordRow.flagValue, h.1, bitValue]
    | some record =>
      rw [he] at h
      rw [hs h, mul_one, oldWordForm, ho h, Straddle.ComparisonDraw.weight, vertex_bits]
      rfl
  · erw [read_table_expansion geometry.readShape _ _ input.shared.address input.shared.read]
    rw [← Equiv.sum_comp finFunctionFinEquiv, Finset.mul_sum]
    refine Finset.sum_congr rfl fun slot _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun lane _ => ?_
    simp only [vertex_recovered]
    have h := hdecode slot
    cases he : decoded slot with
    | none =>
      rw [he] at h
      simp [RecordRow.selectorSum, RecordRow.flagValue, h.1, bitValue]
    | some record =>
      rw [he] at h
      have hword : record.baseWord + lane.val < 2 ^ geometry.logRamWords := by
        have := h.baseBound
        omega
      simp only [address_cycle_sum geometry.readShape
          input.shared.address input.shared.read _ _ hword h.cycleBound, hs h, mul_one,
        (hp _ _ _ _ _ h).1, (hp _ _ _ _ _ h).2.2, Straddle.ComparisonDraw.weight, vertex_bits]
      dsimp only [PortGeometry.readShape, equalityWeight]
      ring
/-- Boolean index points separate all indices in range. -/
private theorem index_weight {n x y : ℕ} (hx : x < 2 ^ n) (hy : y < 2 ^ n) :
    equalityWeight (indexPoint n x) (indexPoint n y) = if x = y then 1 else 0 := by
  simp only [equalityWeight, indexPoint, Protocol.eq_bits, Fin.ext_iff,
    Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]

/-- On a decoded row the flag sum selects the record increment of the requested lane. -/
private theorem selected_delta (hd : DeltaFormEqIncrement) (hs : LiveSelector)
    {geometry : PortGeometry} {reads : PointerReads geometry .store}
    {row : RecordRow .store (geometry.shape .store)} {record : StraddleRecord}
    (h : Decodes reads row record) (lane : Fin 2) (point : Fin 6 → F128) :
    (∑ flag, row.flagValue flag * deltaForm (StraddleFamily.store.pair flag) lane point row) =
      wordLift point (record.increment lane) := by
  calc
    _ = row.selectorSum * wordLift point (record.increment lane) := by
      rw [RecordRow.selectorSum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun flag _ => ?_
      cases he : row.flag flag with
      | false => simp [RecordRow.flagValue, he, bitValue]
      | true => rw [hd _ _ _ _ h flag he]
    _ = _ := by rw [hs h, one_mul]

/-- At one cycle and word, copies of the same record contribute identical increments. -/
private theorem write_at_record (hp : PointerReadsOfDecodes) (hd : DeltaFormEqIncrement)
    (hs : LiveSelector) {geometry : PortGeometry}
    {table : Vertex (geometry.recordBits .store) → RecordRow .store (geometry.shape .store)}
    {decoded : Vertex (geometry.recordBits .store) → Option StraddleRecord}
    (hdecode : TableDecodes (pointerReads geometry .store) table decoded)
    (record : StraddleRecord) (hc : record.cycle < 2 ^ geometry.logCycles)
    (hw : record.baseWord + 1 < 2 ^ geometry.logRamWords)
    (hagree : ∀ slot other, decoded slot = some other → record.cycle = other.cycle →
      record = other) (lane : Fin 2) (point : Fin 6 → F128) :
    writeShare (pointerReads geometry .store) table
      (indexPoint geometry.logRamWords (record.baseWord + lane.val)) point
      (indexPoint geometry.logCycles record.cycle) =
      (decodedAt decoded record.cycle).card • wordLift point (record.increment lane) := by
  have hword : record.baseWord + lane.val < 2 ^ geometry.logRamWords := by omega
  rw [← Finset.sum_const, decodedAt, Finset.sum_filter, writeShare]
  refine Finset.sum_congr rfl fun slot _ => ?_
  have h := hdecode slot
  cases he : decoded slot with
  | none =>
    rw [he] at h
    simp [RecordRow.flagValue, bitValue, h.1]
  | some other =>
    rw [he] at h
    simp only [Option.some.injEq, exists_eq_left', ← Finset.sum_mul,
      selected_delta hd hs h, (hp _ _ _ _ _ h).1, index_weight hc h.cycleBound]
    by_cases hcycle : record.cycle = other.cycle
    · obtain rfl := hagree slot other he hcycle
      simp only [ite_true, mul_one, (hp _ _ _ _ _ h).2.2]
      rw [Finset.sum_eq_single lane]
      · rw [index_weight hword hword, ite_eq_left rfl, mul_one]
      · intro otherLane _ hne
        have hother : record.baseWord + otherLane.val < 2 ^ geometry.logRamWords := by omega
        have hdiff : record.baseWord + lane.val ≠ record.baseWord + otherLane.val := by omega
        rw [index_weight hword hother, ite_eq_right hdiff, mul_zero]
      · simp
    · simp [hcycle, Ne.symm hcycle]

/-- The residue of a protected word's binary mask in the proof field is one. -/
private theorem protected_mask_one {n : ℕ} {intervals : List (ℕ × ℕ)} {word : Fin (2 ^ n)}
    (h : Protocol.ProtectedWord intervals word) :
    Protocol.Tables.protectedMask (R := F128) intervals word = 1 := by
  have hmap : ∀ ws, Protocol.Tables.protectedMask (R := F128) ws word =
      Protocol.Tables.bitHom (Protocol.Tables.protectedMask (R := ZMod 2) ws word) := by
    intro ws
    induction ws with
    | nil => simp [Protocol.Tables.protectedMask]
    | cons w ws ih =>
      unfold Protocol.Tables.protectedMask at *
      simp only [List.map_cons, List.sum_cons, map_add, Protocol.Tables.map_indicator, ih]
  rw [hmap, show Protocol.Tables.protectedMask (R := ZMod 2) intervals word = 1 from h, map_one]

/-- A nonempty store family supplies the only writer in the memory plan. -/
private theorem writer_count_one {geometry : PortGeometry} (h : geometry.occupied .store = true) :
    Memory.Read.writerCount (memoryPlan geometry) = 1 := by
  cases he : geometry.occupied .load <;>
    simp [Memory.Read.writerCount, memoryPlan, occupiedFamilies, h, he,
      StraddleFamily.load, StraddleFamily.store]

/-- A vanishing residual at Boolean bit and cycle points isolates one protected write bit. -/
private theorem protected_write_zero {O : OracleBundle} {admitted : Verifier.Admitted}
    {geometry : PortGeometry} {view : Cycles.TableView admitted O}
    (placement : PortPlacement geometry view) (data : O.Data)
    (hoccupied : geometry.occupied .store = true)
    (hzero : ∀ bitPoint point index,
      Memory.Read.portWriteResidual (Memory.Read.ReadConfig.native admitted) (memoryHooks placement)
        data bitPoint point index = 0)
    {word : Fin (2 ^ admitted.logKRam)}
    (hprotected : Protocol.ProtectedWord admitted.protectedWords word)
    (bit : Fin 64) (cycle : Fin (2 ^ admitted.logT)) :
    writeShare (pointerReads geometry .store) (placement.tables data .store)
      (indexPoint geometry.logRamWords word.val) (Protocol.bits bit)
      (indexPoint geometry.logCycles cycle.val) = 0 := by
  have h := hzero (Protocol.bits bit) (Protocol.bits cycle) word
  rw [Memory.Read.portWriteResidual, protected_mask_one hprotected, one_mul] at h
  simp only [Memory.Read.twoPartValue, Protocol.eq_bits, ite_mul, mul_ite, zero_mul, mul_zero,
    one_mul, mul_one, Finset.sum_ite_eq, Finset.mem_univ, ite_true] at h
  have hbit : indexPoint 6 bit.val = Protocol.bits bit := by
    simp only [indexPoint, Nat.mod_eq_of_lt (show bit.val < 2 ^ 6 from bit.isLt)]
    rfl
  simp only [Memory.Read.portWrites, memoryHooks, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, writer_count_one hoccupied, one_smul, hbit] at h
  exact h

/-- The residual isolates the protected lane because agreeing copies have odd multiplicity. -/
theorem deriveProtected (hp : PointerReadsOfDecodes) (hd : DeltaFormEqIncrement)
    (hs : LiveSelector) : WriteSharesKeepProtected := by
  intro O admitted geometry view placement data decoded hoccupied hdecode hagree hodd hzero
    slot record hslot lane word hword hprotected
  have h := hdecode slot
  rw [hslot] at h
  have hmem : slot ∈ decodedAt decoded record.cycle :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ _, record, hslot, rfl⟩
  have hcard : ((decodedAt decoded record.cycle).card : F128) = 1 := by
    have hpos := Finset.card_pos.mpr ⟨slot, hmem⟩
    have hparity := (hodd record.cycle).resolve_left (Nat.ne_of_gt hpos)
    rw [CharP.cast_eq_mod F128 2, hparity, Nat.cast_one]
  have hcycles : geometry.logCycles = admitted.logT :=
    congrArg PortGeometry.logCycles placement.dimensions
  let cycle : Fin (2 ^ admitted.logT) := ⟨record.cycle, hcycles ▸ h.cycleBound⟩
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let bit : Fin 64 := ⟨i, hi⟩
  have hz := protected_write_zero placement data hoccupied hzero hprotected bit cycle
  rw [hword, write_at_record hp hd hs hdecode record h.cycleBound h.baseBound
    (fun other otherRecord => hagree slot other record otherRecord hslot), nsmul_eq_mul,
    hcard, one_mul, wordLift, Protocol.lift_bits] at hz
  have hbit : (record.increment lane).getLsbD bit.val = false := by simpa using hz
  rw [hbit]
  simp

end BinaryJoltQed.Piop.Reduce.Ports
