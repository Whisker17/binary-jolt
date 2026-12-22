import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured
import BinaryJoltQed.Spec.Proofs.PublicRows

/-!
# The public program of the integer bridge

The configured bytecode argument takes the dimensions and memory from `Verifier.Admitted`
and the program fields from `NativeConfiguration`. The former type requires an RV64I
encoding. A FENCE at each valid address gives such an encoding with the same aperture
and extent. The configured argument reads the actual arrays of the admitted program.

## Main definitions

`metadataRows` retains the valid addresses of the program for the RV64I encoding.

## Main results

`nativeProgram` constructs both arguments from the admitted instance and identifies
the complete public table used by the bridge.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open Protocol Verifier
open Protocol.Tables (PublicRows logKRam logKBytecode)

variable {configuration : BinaryJoltQed.Bytecode.Configuration}
  (program : Spec.ConfiguredProgram configuration)

/-- Keep the same valid addresses, with a FENCE at each one. Its dense RV64I variant
is NOOP at index 35 and all three registers are zero. -/
private def metadataRows : BytecodeRows :=
  let rows := program.rows.toRows program.pcBase program.logKBytecode
  let zero := Array.replicate (2 ^ program.logKBytecode) (0 : UInt64)
  let registers := Array.ofFn fun k => if rows.valid k then (1 : UInt64) else 0
  { imm := zero
    pcImm := Array.ofFn fun k => if rows.valid k then UInt64.ofBitVec (rows.pc k) else 0
    variant := Array.ofFn fun k =>
      if rows.valid k then UInt64.ofBitVec (BitVec.twoPow 64 35) else 0
    shiftKind := zero
    accessKind := zero
    keyKind := zero
    rs1Ra := registers
    rs2Ra := registers
    rdWa := registers
    flags := Array.ofFn fun k => if rows.valid k then 4 else 0 }

/-- The protected code interval depends only on the valid addresses. -/
private theorem metadata_extent : (metadataRows program).extent = program.rows.extent := by
  have size : program.rows.flags.size = 2 ^ program.logKBytecode :=
    program.sized.2.2.2.2.2.2.2.2.2
  have flag (index : ℕ) :
      ((metadataRows program).flags.getD index 0).toBitVec.getLsbD 2 =
        (program.rows.flags.getD index 0).toBitVec.getLsbD 2 := by
    by_cases bound : index < 2 ^ program.logKBytecode
    · let k : Fin (2 ^ program.logKBytecode) := ⟨index, bound⟩
      let rows := program.rows.toRows program.pcBase program.logKBytecode
      change _ = rows.valid k
      cases valid : rows.valid k <;> unfold rows k at valid <;>
        simp [metadataRows, Array.getD, bound, valid]
    · simp [metadataRows, Array.getD, bound, size]
  unfold BytecodeRows.extent
  have same : (metadataRows program).flags.size = program.rows.flags.size := by
    simp [metadataRows, size]
  simp only [same, flag]

/-- A PC in a table of at most $2^{28}$ entries crosses at most one high-word boundary. -/
private theorem pc_window (k : Fin (2 ^ program.logKBytecode)) :
    ∃ digit : Fin 4, highWord ((program.rows.toRows program.pcBase program.logKBytecode).pc k) =
      pcWindow program.pcBase.toBitVec digit.val := by
  let pc := (program.rows.toRows program.pcBase program.logKBytecode).pc k
  have fits : program.pcBase.toBitVec.toNat + 4 * 2 ^ program.logKBytecode ≤ 2 ^ 64 :=
    program.pcRange.fits
  have bound := Nat.pow_le_pow_right (by decide : 0 < 2) program.dimension.2
  have value : pc.toNat = program.pcBase.toBitVec.toNat + 4 * k.val := by
    change (program.pcBase.toBitVec + BitVec.ofNat 64 (4 * k.val)).toNat = _
    rw [BitVec.toNat_add, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega),
      Nat.mod_eq_of_lt (by omega)]
  have range : (highWord pc).toNat = (highWord program.pcBase.toBitVec).toNat ∨
      (highWord pc).toNat = (highWord program.pcBase.toBitVec).toNat + 1 := by
    simp only [highWord, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
    omega
  change ∃ digit : Fin 4, highWord pc = _
  rcases range with same | next
  · refine ⟨1, ?_⟩
    change highWord pc = highWord program.pcBase.toBitVec - 1 + 1
    rw [sub_add_cancel]
    exact BitVec.eq_of_toNat_eq same
  · refine ⟨2, ?_⟩
    change highWord pc = highWord program.pcBase.toBitVec - 1 + (1 + 1)
    rw [← add_assoc, sub_add_cancel]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_add, show (1 : BitVec 32).toNat = 1 by rfl]
    omega

/-- Reading a register or variant mask recovers its single set bit. -/
private theorem selector (q : Fin (2 ^ 6)) :
    (BitVec.twoPow 64 35).getLsbD q.val = decide (q = (35 : Fin (2 ^ 6))) := by
  simp [Fin.ext_iff]

/-- A nonzero register mask in the metadata selects only register zero. -/
private theorem zeroRegister (u : Fin (2 ^ 5)) :
    (1 : UInt64).toBitVec.getLsbD u.val = decide (u.val = 0) := by
  change (1 : BitVec 64).getLsbD u.val = _
  simp

/-- Each metadata array has exactly one entry per geometric PC. -/
private theorem read_array {α : Type} {n : ℕ} (f : Fin n → α) (k : Fin n) (fallback : α) :
    (Array.ofFn f).getD k.val fallback = f k := by
  simp [Array.getD]

/-- The immediate and the three kind masks are zero at every address. -/
private theorem read_zero {n : ℕ} (k : Fin n) :
    (Array.replicate n (0 : UInt64)).getD k.val 0 = 0 := by
  simp [Array.getD]

/-- Every active metadata row stores FENCE. -/
private theorem metadata_active (k : Fin (2 ^ program.logKBytecode)) :
    let rows := (metadataRows program).toRows program.pcBase program.logKBytecode
    let original := program.rows.toRows program.pcBase program.logKBytecode
    original.valid k = true → rows.valid k = true →
    StoresRow rows k (Rv64i.rowOf program.lowestAddress.toBitVec (rows.pc k) .fence) := by
  intro rows original live valid
  let masks := metadataRows program
  have variant : masks.variant.getD k.val 0 = UInt64.ofBitVec (BitVec.twoPow 64 35) := by
    unfold original at live
    simp only [masks, metadataRows, read_array, live, ite_true]
  have flags : masks.flags.getD k.val 0 = 4 := by
    unfold original at live
    simp only [masks, metadataRows, read_array, live, ite_true]
  have registers : masks.rs1Ra.getD k.val 0 = 1 := by
    unfold original at live
    simp only [masks, metadataRows, read_array, live, ite_true]
  have target : masks.pcImm.getD k.val 0 = UInt64.ofBitVec (original.pc k) := by
    unfold original at live ⊢
    simp only [masks, metadataRows, read_array, live, ite_true]
  have zero := read_zero k
  have reg (u : Fin (2 ^ 5)) :
      (masks.rs1Ra.getD k.val 0).toBitVec.getLsbD u.val = decide (u.val = 0) := by
    rw [registers]; exact zeroRegister u
  have empty (i : ℕ) : ((Array.replicate (2 ^ program.logKBytecode) (0 : UInt64)).getD
      k.val 0).toBitVec.getLsbD i = false := by
    rw [zero]
    exact BitVec.getLsbD_zero
  refine ⟨valid, ⟨35, .NOOP, rfl, rfl, ?_⟩, fun s => empty s.val, fun s => empty s.val,
    fun s => empty s.val, ?_, ?_, Nat.zero_lt_succ _, Nat.zero_lt_succ _, Nat.zero_lt_succ _,
    reg, reg, reg, congrArg UInt64.toBitVec zero, congrArg UInt64.toBitVec target⟩
  · intro q
    change (masks.variant.getD k.val 0).toBitVec.getLsbD q.val = _
    rw [variant]
    exact selector q
  · change (masks.flags.getD k.val 0).toBitVec.getLsbD 0 = false
    rw [flags]; rfl
  · change (masks.flags.getD k.val 0).toBitVec.getLsbD 1 = false
    rw [flags]; rfl

/-- The RV64I rows satisfy the packed identities and each valid row lowers from FENCE. -/
private theorem metadata_encoded :
    let rows := (metadataRows program).toRows program.pcBase program.logKBytecode
    RowsEncoded program.lowestAddress.toBitVec rows ∧
    Run.SourceRows program.lowestAddress.toBitVec rows ∧
    rows.valid ⟨0, Nat.two_pow_pos _⟩ = true := by
  intro rows
  let original := program.rows.toRows program.pcBase program.logKBytecode
  have valid (k : Fin (2 ^ program.logKBytecode)) : rows.valid k = original.valid k := by
    change ((metadataRows program).flags.getD k.val 0).toBitVec.getLsbD 2 = _
    simp only [metadataRows, read_array]
    unfold original
    split <;> simp_all
  have active (k : Fin (2 ^ program.logKBytecode)) (live : rows.valid k = true) :=
    metadata_active program k ((valid k).symm.trans live) live
  refine ⟨?_, fun k live => ⟨.fence, rfl, rfl, active k live⟩, (valid _).trans program.first⟩
  constructor
  · intro k empty
    have originalEmpty := (valid k).symm.trans empty
    unfold original at originalEmpty
    simp only [rows, BytecodeRows.toRows, BytecodeRows.withRam, Exec.PublicData.toRows] at originalEmpty ⊢
    simp only [metadataRows, BytecodeRows.toRows, BytecodeRows.withRam, Exec.PublicData.toRows,
      read_array, read_zero, originalEmpty, Bool.false_eq_true, ite_false]
    simp
  · intro k live
    have stored := active k live
    obtain ⟨q, v, dense, variant, mask⟩ := stored.variant
    change some BinaryJoltQed.Bytecode.Variant.NOOP = some v at variant
    cases variant
    refine ⟨q, .NOOP, dense, mask, stored.shiftKind, stored.accessKind, stored.keyKind,
      stored.branch, stored.store, ?_, ?_⟩
    · intro access
      contradiction
    · intro _
      rw [stored.imm]
      rfl
  · intro k live
    have stored := active k live
    refine ⟨0, 0, 0, ?_, ?_, ?_⟩
    · intro u; simp only [Fin.ext_iff]; exact stored.rs1 u
    · intro u; simp only [Fin.ext_iff]; exact stored.rs2 u
    · intro u; simp only [Fin.ext_iff]; exact stored.rd u
  · intro k _ live _
    have stored := active k live
    rw [stored.pcImm, stored.imm]
    change rows.pc k = if _ then rows.pc k + 0 else rows.pc k
    simp
  · intro k live
    rw [(active k live).pcImm]
    exact pc_window program k

-- CHECK: crates/binary-jolt-verifier/src/program.rs::PublicProgram::new hashes the rows
-- of the corresponding program. Only the address and memory fields of this RV64I view
-- enter the configured reader. The transcript uses the original configured digest.
/-- The RV64I view preserves the PC aperture, entry PC, image and code extent. -/
private def metadataProgram : TrustedProgram where
  logKBytecode := program.logKBytecode
  pcBase := program.pcBase
  entryPc := program.entryPc
  lowestAddress := program.lowestAddress
  rows := metadataRows program
  image := program.image
  digest := (metadataRows program).publicDigest program.logKBytecode program.pcBase
    program.entryPc program.lowestAddress program.image
  digest_eq := rfl
  dimension := program.dimension
  sized := by simp [BytecodeRows.Sized, metadataRows]
  imageOk := program.imageOk
  pcRange := ⟨program.pcRange.aligned, program.pcRange.fits⟩
  entryAligned := program.entryAligned
  encoded := (metadata_encoded program).1
  source := (metadata_encoded program).2.1
  first := (metadata_encoded program).2.2
  extent := program.extent
  extent_eq := (metadata_extent program).symm

variable {shape : Spec.Shape} (inst : Spec.Instance shape)

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::check_finish bounds the
-- I/O mask and the initial image. `Spec.acceptedFields` gives the successful base check.
/-- The mask and image both fit in the RAM domain of the header. -/
private theorem memory_bounds :
    inst.base.io.maskEnd ≤ 2 ^ shape.logKRam.toNat ∧
    inst.base.statement.program.imageStart + 2 ^ inst.base.statement.program.logImageWords ≤
      2 ^ shape.logKRam.toNat :=
  (Spec.admitBase_checks (Spec.acceptedFields inst).2.2).2

include inst in
/-- The admitted exponent fits in the trace byte of the native header. -/
private theorem trace_byte : shape.logT.toUInt8.toNat = shape.logT := by
  have upper := (Spec.baseFields inst).2.2.2.1
  rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
-- uses the selected widths. `Spec.selectedDimensions` identifies their two sums with the
-- admitted program and RAM exponents.
/-- The RV64I argument of the configured reader supplies the admitted dimensions and memory.
Its commitment bytes play no role in computing the public rows. -/
private def metadataContext : Verifier.Admitted :=
  let statement := inst.base.statement
  let layout := inst.admitted.placementValid.2.1
  let ram := (Spec.selectedDimensions inst).1
  let headerRam := ram.trans (Spec.baseFields inst).2.2.1
  { statement := ⟨metadataProgram statement.program, statement.memoryLayout,
      statement.inputs, statement.outputs, statement.panic⟩
    header := ⟨shape.logT.toUInt8, shape.logKRam, inst.base.finalPc, ByteArray.empty⟩
    widths := inst.admitted.widths
    ram := headerRam
    io := inst.base.io
    ioOf := inst.base.ioOf
    maskEnd_le := by rw [headerRam]; exact (memory_bounds inst).1
    dims := by
      refine ⟨?_, ?_, ?_⟩
      · change 1 ≤ shape.logT.toUInt8.toNat ∧ shape.logT.toUInt8.toNat ≤ 32
        rw [trace_byte inst, ← inst.admitted.traceExponent]
        exact inst.base.layout.1.trace
      · rw [ram]
        exact inst.base.layout.1.ram
      · rw [(Spec.selectedDimensions inst).2]
        exact ⟨statement.program.dimension.1, statement.program.dimension.2.trans (by decide)⟩
    widthsChecked := layout.1
    admissible := layout.2.1
    bytecode := layout.2.2.2
    ramAligned := inst.base.ramAligned
    ramFits := by rw [ram]; exact inst.base.ramFits
    imageInRam := by rw [headerRam]; exact (memory_bounds inst).2
    finalChecked := inst.base.finalChecked
    protectedWords := inst.base.protectedWords
    protectedOf := by
      rw [ram]
      change protectedWordsOf statement.memoryLayout statement.program.pcBase.toNat
        (metadataRows statement.program).extent _ = _
      rw [metadata_extent]
      exact inst.base.protectedOf }

/-- Reindexing the RAM and program fields to the selected chunk widths changes no data. -/
private theorem configured_rows :
    HEq (Memory.Bytecode.configuredRows (metadataContext inst) inst.base.statement.program.rows)
      inst.base.pub := by
  let base := inst.base
  let atWidths (a b : ℕ) : PublicRows a b :=
    { (base.statement.program.rows.withRam base.statement.program.pcBase #[] default
        base.statement.program.entryPc base.finalPc).toRows a b with
      initialRam := fun k => (base.imageWord k.val).toBitVec ^^^ (base.inputWord k.val).toBitVec
      ioMask := fun k => decide (base.io.maskStart ≤ k.val ∧ k.val < base.io.maskEnd)
      valIo := fun k =>
        (if base.io.inputIndex ≤ k.val ∧
            k.val < base.io.inputIndex + wordCount base.statement.inputs
          then base.inputWord k.val else base.outputWord k.val).toBitVec }
  change HEq (atWidths (logKRam inst.admitted.widths) (logKBytecode inst.admitted.widths))
    (atWidths inst.base.logKRam inst.base.logKBytecode)
  rw [(Spec.selectedDimensions inst).1, (Spec.selectedDimensions inst).2]

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
-- fixes the dimensions. crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points
-- takes the configuration and PC range from that program. `configured_rows` identifies every
-- public field including the original packed row arrays, RAM and I/O.
/-- The configured reader for the admitted instance uses exactly its public rows and widths. -/
theorem nativeProgram :
    ∃ admitted : Verifier.Admitted, ∃ bytecode : Memory.Bytecode.NativeConfiguration admitted,
      admitted.logT = shape.logT ∧ admitted.widths = inst.admitted.widths ∧
      bytecode.configuration = shape.registration.configuration ∧
      HEq bytecode.pub inst.admitted.base.pub := by
  have checked {a b : ℕ} (rows : PublicRows a b)
      (ram : a = inst.base.logKRam) (code : b = inst.base.logKBytecode)
      (same : HEq rows inst.base.pub) :
      Configured.RowsEncoded shape.configuration inst.base.lowestAddress.toBitVec rows ∧
      rows.PcRangeFits := by
    subst a b
    obtain rfl := eq_of_heq same
    have encoded := inst.base.statement.program.encoded
    exact ⟨⟨encoded.invalid, encoded.kinds, encoded.registers, encoded.target, encoded.window⟩,
      Spec.basePcRange inst⟩
  obtain ⟨encoded, fits⟩ := checked _ (Spec.selectedDimensions inst).1
    (Spec.selectedDimensions inst).2 (configured_rows inst)
  exact ⟨metadataContext inst,
    ⟨shape.configuration, inst.base.statement.program.rows, inst.base.statement.program.sized,
      encoded, fits⟩, trace_byte inst, rfl, rfl, configured_rows inst⟩

end BinaryJoltQed.Piop.Integer.Records
