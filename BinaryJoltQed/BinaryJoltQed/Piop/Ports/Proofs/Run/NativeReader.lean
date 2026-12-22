import BinaryJoltQed.Piop.Integer.Records.Proofs.NativeProgram

/-!
# The native bytecode reader of a checked epoch-1 base

The native context needs an RV64I carrier for the address and memory checks.
The reader takes its arrays from the configured program. Selection can change
the chunk partitions while preserving both address exponents.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Verifier
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration configuredRows)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)
open BinaryJoltQed.Run (pc_of_rowIndex rowIndex_pc)
open BinaryJoltQed.Rv64i (Program)
open private metadataProgram from BinaryJoltQed.Piop.Integer.Records.Proofs.NativeProgram

variable {cfg : Configuration} {b : Spec.BaseAdmitted cfg}

private theorem exponentByte {n : ℕ} (upper : n ≤ 32) : n.toUInt8.toNat = n := by
  rw [Nat.toUInt8, UInt8.toNat_ofNat', Nat.mod_eq_of_lt (by omega)]

/-- Transport the encoding and both directions of source coverage on the same table. -/
private theorem readerRows {r c : ℕ} (rows : PublicRows r c)
    (ram : r = b.logKRam) (code : c = b.logKBytecode) (same : HEq rows b.pub) :
    Protocol.Configured.RowsEncoded cfg b.lowestAddress.toBitVec rows ∧ rows.PcRangeFits ∧
    ∀ src : Program, Spec.SourceProgram cfg b src →
      ProgramRows cfg src b.lowestAddress.toBitVec rows ∧
      ListsProgram cfg src b.lowestAddress.toBitVec rows := by
  subst r c
  obtain rfl := eq_of_heq same
  have encoded := b.statement.program.encoded
  have fits : b.pub.PcRangeFits :=
    ⟨b.statement.program.pcRange.aligned, b.statement.program.pcRange.fits⟩
  refine ⟨⟨encoded.invalid, encoded.kinds, encoded.registers, encoded.target, encoded.window⟩,
    fits, ?_⟩
  intro src listed
  constructor
  · intro pc i hi
    obtain ⟨k, row, index, lower, stored⟩ := listed.lowers pc i hi
    exact ⟨k, row, pc_of_rowIndex fits index, lower, stored⟩
  · intro k valid
    have index := rowIndex_pc fits k
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (listed.listed _ k index valid)
    obtain ⟨j, row, other, lower, stored⟩ := listed.lowers _ i hi
    obtain rfl := Option.some.inj (other.symm.trans index)
    exact ⟨i, row, hi, lower, stored⟩

/-- Construct the reader at the selected widths. The base check fixes the device and
claimed final PC. A checked source listing for this base applies to this very reader.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
`crates/binary-jolt-verifier/src/statement/bigint.rs::CheckedInputs::bytecode_view` -/
theorem nativeReaderOfBase {s : Spec.ConfiguredStatement cfg} {t ram : ℕ} {pc : UInt64}
    {w : ChunkWidths} (hb : Spec.admitBase s t ram pc = .ok b) (ht : b.traceExponent = t)
    (layout : LayoutFacts b.logKBytecode b.logKRam w) :
    ∃ (a : Verifier.Admitted) (v : NativeConfiguration a),
      a.logT = t ∧ a.widths = w ∧ v.configuration = cfg ∧ HEq v.pub b.pub ∧
      a.lowestAddress = b.lowestAddress ∧ a.protectedWords = b.protectedWords ∧
      a.statement.panic = s.panic ∧ a.logKRam = ram ∧ a.logKBytecode = s.program.logKBytecode ∧
      v.rows = s.program.rows ∧ a.program.pcBase = s.program.pcBase ∧
      a.program.image = s.program.image ∧ a.statement.memoryLayout = s.memoryLayout ∧
      a.statement.inputs = s.inputs ∧ a.statement.outputs = s.outputs ∧ a.io = b.io ∧
      a.program.entryPc = s.program.entryPc ∧ v.pub.entry = s.program.entryPc.toBitVec ∧
      a.finalPc = pc ∧ v.pub.final = pc.toBitVec ∧
      ∀ src : Program, Spec.SourceProgram cfg b src →
        ProgramRows v.configuration src a.lowestAddress.toBitVec v.pub ∧
        ListsProgram v.configuration src a.lowestAddress.toBitVec v.pub := by
  obtain ⟨⟨statement, final, ramEq, upper, _⟩, mask, image⟩ := Spec.admitBase_checks hb
  subst s pc
  have time := exponentByte (upper.trans (by decide : 31 ≤ 32))
  have ramBound : ram ≤ 32 := by rw [← ramEq]; exact b.layout.1.ram.2
  have ha := layout.2.2.1
  have hc := layout.2.2.2
  have selectedRam := ha.trans ramEq
  let p := metadataProgram b.statement.program
  let a : Verifier.Admitted :=
    { statement := ⟨p, b.statement.memoryLayout, b.statement.inputs, b.statement.outputs,
        b.statement.panic⟩
      header := ⟨t.toUInt8, ram.toUInt8, b.finalPc, ByteArray.empty⟩
      widths := w
      ram := selectedRam.trans (exponentByte ramBound).symm
      io := b.io
      ioOf := b.ioOf
      maskEnd_le := by rw [selectedRam]; exact mask
      dims := by
        refine ⟨?_, ?_, ?_⟩
        · change 1 ≤ t.toUInt8.toNat ∧ t.toUInt8.toNat ≤ 32
          rw [time, ← ht]
          exact b.layout.1.trace
        · rw [ha]
          exact b.layout.1.ram
        · rw [hc]
          exact ⟨b.statement.program.dimension.1, b.statement.program.dimension.2.trans (by decide)⟩
      widthsChecked := layout.1
      admissible := layout.2.1
      bytecode := hc
      ramAligned := b.ramAligned
      ramFits := by rw [ha]; exact b.ramFits
      imageInRam := by rw [selectedRam]; exact image
      finalChecked := b.finalChecked
      protectedWords := b.protectedWords
      protectedOf := by
        rw [ha, ← p.extent_eq]
        exact b.protectedOf }
  have same : HEq (configuredRows a b.statement.program.rows) b.pub := by
    let atWidths (r c : ℕ) : PublicRows r c :=
      { (b.statement.program.rows.withRam b.statement.program.pcBase #[] default
          b.statement.program.entryPc b.finalPc).toRows r c with
        initialRam := fun k => (b.imageWord k.val).toBitVec ^^^ (b.inputWord k.val).toBitVec
        ioMask := fun k => decide (b.io.maskStart ≤ k.val ∧ k.val < b.io.maskEnd)
        valIo := fun k =>
          (if b.io.inputIndex ≤ k.val ∧ k.val < b.io.inputIndex + wordCount b.statement.inputs
            then b.inputWord k.val else b.outputWord k.val).toBitVec }
    change HEq (atWidths (logKRam w) (logKBytecode w)) (atWidths b.logKRam b.logKBytecode)
    rw [ha, hc]
  obtain ⟨encoded, fits, source⟩ :=
    readerRows (b := b) (configuredRows a b.statement.program.rows) ha hc same
  let v : NativeConfiguration a :=
    ⟨cfg, b.statement.program.rows, b.statement.program.sized, encoded, fits⟩
  exact ⟨a, v, time, rfl, rfl, same, rfl, rfl, rfl, selectedRam, hc,
    rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, source⟩

end BinaryJoltQed.Constraints.Run.Epoch1
