import BinaryJoltQed.Run.Bridge.Program
import BinaryJoltQed.Run.Sail.Offset
import BinaryJoltQed.Spec.Defs.Machine.Epoch1

/-!
# Public rows and RAM window at the selected epoch-1 widths

The initial and selected layouts agree on the two address sizes. These sizes index
the public rows and RAM window. The partition into chunks determines the committed
columns, which stay at the widths selected by placement.

`validRowsAtSelected` uses the source, trace and layout facts from `decodedFrame_of_checks`.
`selectedRowsOfFrame` supplies the valid instance and window flag for `traceRuns_of_liveTables`.
The terminal instruction and panic bit still require the final-row check.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol (ExponentRange)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam)
open BinaryJoltQed.Run (evenOffset_of_sourceDecodes pc_of_rowIndex rowIndex_aligned rowIndex_pc)
open BinaryJoltQed.Rv64i (Program Window)
open BinaryJoltQed.Spec (BaseAdmitted SourceProgram ramWindow)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Verifier (LayoutFacts)

variable {cfg : Configuration}

/-- A valid row and the instruction listed at its PC must lower to the same index.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::lower` -/
private theorem listedAtBase (b : BaseAdmitted cfg) (src : Program)
    (listed : SourceProgram cfg b src) (range : b.pub.PcRangeFits) :
    ListsProgram cfg src b.lowestAddress.toBitVec b.pub ∧
      ProgramRows cfg src b.lowestAddress.toBitVec b.pub := by
  constructor
  · intro k valid
    have index := rowIndex_pc range k
    obtain ⟨i, found⟩ := Option.isSome_iff_exists.mp (listed.listed _ k index valid)
    obtain ⟨j, row, lookup, lower, stored⟩ := listed.lowers _ i found
    obtain rfl := Option.some.inj (lookup.symm.trans index)
    exact ⟨i, row, found, lower, stored⟩
  · intro pc i found
    obtain ⟨k, row, index, lower, stored⟩ := listed.lowers pc i found
    exact ⟨k, row, pc_of_rowIndex range index, lower, stored⟩

/-- The PC grid gives address alignment. Instruction bytes give the low offset bit. -/
private theorem alignedAtBase (b : BaseAdmitted cfg) (src : Program)
    (listed : SourceProgram cfg b src) : src.Aligned := by
  intro pc i found
  obtain ⟨_, _, index, _⟩ := listed.lowers pc i found
  refine ⟨rowIndex_aligned index, ?_⟩
  obtain ⟨_, _, _, _, _, _, _, _, _, decoded, _⟩ := listed.decodes pc i found
  have even := evenOffset_of_sourceDecodes decoded
  cases i <;> first | trivial | exact (Bool.not_eq_true' _).mp even

/-- Reindex the window and rows together, including predicates that use both
the machine state and the public RAM image.
`crates/binary-jolt-arith/src/layout.rs::Layout::from_widths` -/
theorem atSelectedDimensions (b : BaseAdmitted cfg) (w : ChunkWidths)
    (layout : LayoutFacts b.logKBytecode b.logKRam w)
    (Q : ∀ {a c : ℕ}, Window (2 ^ a) → PublicRows a c → Prop) :
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) b.pub
    let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm) (ramWindow cfg b)
    Q W P ↔ Q (ramWindow cfg b) b.pub := by
  have reindex (a c : ℕ) (ha : a = b.logKRam) (hc : c = b.logKBytecode) :
      Q (cast (congrArg (fun k => Window (2 ^ k)) ha.symm) (ramWindow cfg b))
        (cast (congrArg₂ PublicRows ha.symm hc.symm) b.pub) ↔ Q (ramWindow cfg b) b.pub := by
    subst a c
    rfl
  exact reindex _ _ layout.2.2.1 layout.2.2.2

/-- The checked source and selected layout give a valid machine with the base's final PC.
`crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities` -/
theorem validRowsAtSelected (b : BaseAdmitted cfg) (src : Program) (listed : SourceProgram cfg b src)
    (t : ℕ) (ht : b.traceExponent = t) (w : ChunkWidths)
    (layout : LayoutFacts b.logKBytecode b.logKRam w) :
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) b.pub
    P.final = b.finalPc.toBitVec ∧ ValidInstance cfg t w P b.lowestAddress.toBitVec src := by
  intro P
  have dims : ExponentRange t w := by
    refine ⟨ht ▸ b.layout.1.trace, ?_, ?_⟩
    · rw [layout.2.2.1]
      exact b.layout.1.ram
    · rw [layout.2.2.2]
      exact b.statement.program.dimension
  have fits : b.lowestAddress.toNat + 8 * 2 ^ logKRam w ≤ 2 ^ 64 := by
    rw [layout.2.2.1]
    exact b.ramFits
  have range : b.pub.PcRangeFits :=
    ⟨b.statement.program.pcRange.aligned, b.statement.program.pcRange.fits⟩
  have encoding : Protocol.Configured.RowsEncoded cfg b.lowestAddress.toBitVec b.pub := by
    have h := b.statement.program.encoded
    exact ⟨h.invalid, h.kinds, h.registers, h.target, h.window⟩
  obtain ⟨final, encoded, aperture, lists, rows⟩ :=
    (atSelectedDimensions b w layout (fun _ pub =>
      pub.final = b.finalPc.toBitVec ∧
      Protocol.Configured.RowsEncoded cfg b.lowestAddress.toBitVec pub ∧ pub.PcRangeFits ∧
      ListsProgram cfg src b.lowestAddress.toBitVec pub ∧
      ProgramRows cfg src b.lowestAddress.toBitVec pub)).mpr
        ⟨rfl, encoding, range, listedAtBase b src listed range⟩
  exact ⟨final, dims, layout.1, layout.2.1, encoded, aperture, b.ramAligned, fits,
    alignedAtBase b src listed, lists, rows⟩

/-- Specialize to the frame identified by `decodedFrame_of_checks`. Its final PC is
the decoded proof's claim, and its window uses the registered misalignment policy.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish`,
`crates/binary-jolt-tracer/src/source_trace/memory.rs::SourceProgram::memory_access_with_second_word` -/
theorem selectedRowsOfFrame (f : PlacedHeader) (b : BaseAdmitted cfg) (src : Program)
    (listed : SourceProgram cfg b src) (config : f.registration.configuration = cfg)
    (time : b.traceExponent = f.logT) (layout : LayoutFacts b.logKBytecode b.logKRam f.widths)
    (finish : b.finalPc = f.header.finalPc) :
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) b.pub
    let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm) (ramWindow cfg b)
    HEq P b.pub ∧ W.lowestAddress = b.lowestAddress.toBitVec ∧
      W.zicclsm = f.registration.configuration.zicclsm ∧ P.final = f.header.finalPc.toBitVec ∧
      ValidInstance f.registration.configuration f.logT f.widths P W.lowestAddress src := by
  intro P W
  obtain ⟨final, valid⟩ := validRowsAtSelected b src listed f.logT time f.widths layout
  obtain ⟨same, low, flag⟩ := (atSelectedDimensions b f.widths layout (fun window pub =>
    HEq pub b.pub ∧ window.lowestAddress = b.lowestAddress.toBitVec ∧
      window.zicclsm = cfg.zicclsm)).mpr ⟨HEq.rfl, rfl, rfl⟩
  refine ⟨same, low, ?_, final.trans (congrArg UInt64.toBitVec finish), ?_⟩
  · rw [config]
    exact flag
  · rw [config, show W.lowestAddress = b.lowestAddress.toBitVec from low]
    exact valid

end BinaryJoltQed.Constraints.Run.Epoch1
