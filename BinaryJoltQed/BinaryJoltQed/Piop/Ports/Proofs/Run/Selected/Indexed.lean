import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.PublicRun
import BinaryJoltQed.Spec.Proofs.Instance.Admission
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

/-!
# Replay on the public epoch-1 index

Admission supplies the final row index and the dimensions of both crossing tables.
The halt check inspects that row. The M branch follows the reservation even when
there are no live M instructions.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold)
open BinaryJoltQed.Piop.Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds ParityCoverage)
open BinaryJoltQed.Piop.Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Layout (balancedWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam ofBool)
open BinaryJoltQed.Rv64i (Window)
open BinaryJoltQed.Spec (pointerIndicators ramWindow)
open BinaryJoltQed.Spec.Epoch1 (DecodedChecks DecodedExecution HaltingSailRun Instance Shape
  publicRun_of_selected)
open BinaryJoltQed.Verifier.Transcript (F128)
open private initial_eq_baseSailInit from BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.PublicRun

private theorem selectedFinalRow {s : Shape} (i : Instance s) :
    let layout := i.selectedLayout
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) i.base.pub
    P.PcRangeFits ∧ ∃ k, P.finalRow = some k := by
  intro layout P
  apply (atSelectedDimensions i.base i.frame.widths layout (fun _ pub =>
    pub.PcRangeFits ∧ ∃ k, pub.finalRow = some k)).mpr
  refine ⟨⟨i.base.statement.program.pcRange.aligned, i.base.statement.program.pcRange.fits⟩, ?_⟩
  have checked : i.base.pub.final.toNat % 4 = 0 ∧
      i.base.pub.pcBase.toNat ≤ i.base.pub.final.toNat ∧
      (i.base.pub.final.toNat - i.base.pub.pcBase.toNat) / 4 < 2 ^ i.base.logKBytecode :=
    i.base.finalChecked
  unfold PublicRows.finalRow
  rw [dite_eq_left checked]
  exact ⟨_, rfl⟩

/-- Replay the original sheets at the admitted placement. The same state sequence
witnesses every successful prefix and the capacity bounds at the extracted length.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare` -/
theorem indexedReplay {s : Shape} (i : Instance s) (sheets : s.Sheets)
    (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool) :
    let f := i.frame
    let layout := i.selectedLayout
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) i.base.pub
    let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm)
      (ramWindow s.configuration i.base)
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := f.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    Protocol.ChunksOneHot f.widths bits →
    Protocol.EntryPc f.widths bits P →
    (∀ k, P.finalRow = some k → P.valid k = true ∧
      Protocol.Configured.SelectsVariant f.registration.configuration f.widths P k
        (Protocol.haltVariant i.statement.panic) ∧
      (P.imm k).setWidth 32 = 0#32 ∧
      Protocol.registerXor (P.rs1Ra k) = Protocol.registerXor (P.rs2Ra k)) →
    OutputsAgree f.widths bits rows P →
    ProtectionHolds f.widths bits rows P i.base.protectedWords →
    LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress →
    (∀ j : Fin (2 ^ f.logT), cycles j.val =
      linkCycleOf f.registration.configuration (laneRow f.registration.configuration B f.widths P j)
        (laneBase rows B f.widths P j) (laneParts B f.widths j)) →
    (∀ family, ∀ g < (tables family).census.live,
      ((tables family).row g).baseWord + 1 < 2 ^ logKRam f.widths) →
    (∀ family α x u, TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) →
    (∀ family, ∃ view v,
      ValueReads (tables family) view cycles (scanPairs B f.widths P rows (tables family)) v ∧
      ValueHolds (tables family) view v) →
    (∀ j : Fin (2 ^ f.logT), selector j.val =
      (laneRow f.registration.configuration B f.widths P j).crossesWord
        f.registration.configuration ((laneParts B f.widths j).pos.toNat % 8)) →
    CoverageHolds F128 f.logT selector [(tables .load).records, (tables .store).records] →
    (match f.placement.integer with
    | some m =>
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data)
          (witness : ArithmeticWitness v) (input : PrologueInput witness.sparse),
        v.logT = f.logT ∧ v.admitted.widths = f.widths ∧
        v.bytecode.configuration = f.registration.configuration ∧ HEq v.bytecode.pub P ∧
        v.pointer.committedSheetsLog = f.placement.logSheets ∧
        (∀ j c, v.pointer.cell d j c = Original.cell f sheets j.val c.val) ∧
        v.registration.placement.counts = (fun op => f.header.integerCount (MOpcode.index op)) ∧
        (∀ op, witness.layout.capacities op = f.placement.integerCapacity (MOpcode.index op)) ∧
        IntegerEquationsHold (witness.layout.toIntegerSystem
          (mLayout_residualBounded _ witness.admitted))
          (witness.layout.logicalVector (witness.live d)) ∧
        witness.sparse.SparseRelationsHold input (witness.sources d) ∧
        v.registration.placement.ranks = m.ranks ∧
        List.ofFn v.pointer.width = balancedWidths f.logT m.pointerChunks ∧
        v.pointer.OneHot v.live d ∧ ParityCoverage v d ∧ MembershipHolds v d ∧
        let ws := balancedWidths f.logT m.pointerChunks
        let spans := Piop.Integer.Records.recordSpans m.ranks (pointerIndicators ws).flatten.length
        let rects := f.placement.rects.drop (f.placement.rects.length - spans.length)
        v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
          ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩)
    | none =>
      f.registration.configuration.m = true →
      ∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
          (dim : a.logT = f.logT),
        a.widths = f.widths ∧ native.configuration = f.registration.configuration ∧
        HEq native.pub P ∧
        let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
        ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable native) j = 0) →
    HaltingSailRun i (stepsOfSheets f i.source P sheets) := by
  intro f layout P W B bits tables rows chunks entry halt outputs protect laneRows decoded
    inside key values control coverage integer
  obtain ⟨same, finish, time, ram, _, memory, _⟩ := i.baseChecks
  rw [← same, ← ram] at memory
  obtain ⟨range, k, row⟩ := selectedFinalRow i
  have final : FinalRowHalts f.registration.configuration f.widths P i.base.statement.panic := by
    rw [same]
    exact ⟨range, k, row, halt k row⟩
  have valid : ∀ family, (tables family).Valid :=
    fun family => ⟨f.census_live_le_ranks family, f.ranks_le_pow family⟩
  obtain ⟨bound, states, start, run, fits, prefixes, last⟩ :=
    replayAtSelected f i.base i.source i.sourceProgram memory rfl time layout finish i.scope
      sheets F cycles selector chunks entry final outputs protect laneRows decoded valid
      inside key values control coverage integer
  rw [← initial_eq_baseSailInit i.base] at start prefixes
  exact publicRun_of_selected (h := i.header) (b := i.base) (src := i.source)
    (st := states) layout.2.2.1 layout.2.2.2 bound start run fits prefixes last

/-- The typed record block and its checked placement recover the public frame.
The pointer follows the same reservation used in the integer checks below. -/
theorem indexedReplay_ofProof {d : Verifier.Dims} {scheme : Verifier.CommitmentScheme}
    {r : Full.Epoch1.Registration} {proof : DecodedExecution r.configuration d scheme}
    {statement : Spec.ConfiguredStatement r.configuration} {base : Spec.BaseAdmitted r.configuration}
    {text : Spec.ProgramCheck.Listing} {p : Spec.Placement}
    (c : DecodedChecks r proof statement base text p) (scope : r.configuration.InScope = true)
    (sheets : (Shape.ofProof r proof p).Sheets)
    (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool) :
    let s := Shape.ofProof r proof p
    let i := Instance.ofProof c scope
    let placed := (Shape.ofProof_placed_iff r proof p).mpr ⟨c.domain.capacities, c.placement⟩
    let f := s.frame placed proof.finalPc
    f = i.frame ∧ i.dimensions = d ∧ proof.integerPointer = p.integer.isSome ∧
    let layout := i.selectedLayout
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) base.pub
    let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm)
      (ramWindow r.configuration base)
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := f.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    Protocol.ChunksOneHot f.widths bits →
    Protocol.EntryPc f.widths bits P →
    (∀ k, P.finalRow = some k → P.valid k = true ∧
      Protocol.Configured.SelectsVariant f.registration.configuration f.widths P k
        (Protocol.haltVariant statement.panic) ∧
      (P.imm k).setWidth 32 = 0#32 ∧
      Protocol.registerXor (P.rs1Ra k) = Protocol.registerXor (P.rs2Ra k)) →
    OutputsAgree f.widths bits rows P →
    ProtectionHolds f.widths bits rows P base.protectedWords →
    LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress →
    (∀ j : Fin (2 ^ f.logT), cycles j.val =
      linkCycleOf f.registration.configuration (laneRow f.registration.configuration B f.widths P j)
        (laneBase rows B f.widths P j) (laneParts B f.widths j)) →
    (∀ family, ∀ g < (tables family).census.live,
      ((tables family).row g).baseWord + 1 < 2 ^ logKRam f.widths) →
    (∀ family α x u, TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) →
    (∀ family, ∃ view v,
      ValueReads (tables family) view cycles (scanPairs B f.widths P rows (tables family)) v ∧
      ValueHolds (tables family) view v) →
    (∀ j : Fin (2 ^ f.logT), selector j.val =
      (laneRow f.registration.configuration B f.widths P j).crossesWord
        f.registration.configuration ((laneParts B f.widths j).pos.toNat % 8)) →
    CoverageHolds F128 f.logT selector [(tables .load).records, (tables .store).records] →
    (match f.placement.integer with
    | some m =>
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data)
          (witness : ArithmeticWitness v) (input : PrologueInput witness.sparse),
        v.logT = f.logT ∧ v.admitted.widths = f.widths ∧
        v.bytecode.configuration = f.registration.configuration ∧ HEq v.bytecode.pub P ∧
        v.pointer.committedSheetsLog = f.placement.logSheets ∧
        (∀ j c, v.pointer.cell d j c = Original.cell f sheets j.val c.val) ∧
        v.registration.placement.counts = (fun op => f.header.integerCount (MOpcode.index op)) ∧
        (∀ op, witness.layout.capacities op = f.placement.integerCapacity (MOpcode.index op)) ∧
        IntegerEquationsHold (witness.layout.toIntegerSystem
          (mLayout_residualBounded _ witness.admitted))
          (witness.layout.logicalVector (witness.live d)) ∧
        witness.sparse.SparseRelationsHold input (witness.sources d) ∧
        v.registration.placement.ranks = m.ranks ∧
        List.ofFn v.pointer.width = balancedWidths f.logT m.pointerChunks ∧
        v.pointer.OneHot v.live d ∧ ParityCoverage v d ∧ MembershipHolds v d ∧
        let ws := balancedWidths f.logT m.pointerChunks
        let spans := Piop.Integer.Records.recordSpans m.ranks (pointerIndicators ws).flatten.length
        let rects := f.placement.rects.drop (f.placement.rects.length - spans.length)
        v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
          ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩)
    | none =>
      f.registration.configuration.m = true →
      ∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
          (dim : a.logT = f.logT),
        a.widths = f.widths ∧ native.configuration = f.registration.configuration ∧
        HEq native.pub P ∧
        let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
        ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable native) j = 0) →
    HaltingSailRun i (stepsOfSheets f (Spec.ProgramCheck.source text) P sheets) := by
  intro s i placed f
  refine ⟨c.frame_eq scope f rfl rfl rfl rfl rfl, c.dimensions_eq scope,
    (Shape.ofProof_pointer r proof p placed).1, ?_⟩
  exact indexedReplay i sheets F cycles selector

end BinaryJoltQed.Constraints.Run.Epoch1
