import BinaryJoltQed.Piop.Ports.Proofs.Run.DecodedFrame
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Replay

/-!
# Sail replay for a checked public epoch-1 execution

The checked statement, listing and decoded proof fix one frame before the sheets
are supplied. The pointwise checks use the placement's selected widths. The run
bound, capacity and terminal PC refer to the original decoded proof.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold)
open BinaryJoltQed.Piop.Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds ParityCoverage)
open BinaryJoltQed.Piop.Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (ProtectedWord laneParts)
open BinaryJoltQed.Protocol.Layout (balancedWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam ofBool)
open BinaryJoltQed.Rv64i (Program Window)
open BinaryJoltQed.Spec (pointerIndicators ramImage ramWindow sailPc selectedPlan)
open BinaryJoltQed.Spec.Epoch1 (DecodedExecution FitsCapacity Header PlacedHeader selectedPlacement)
open BinaryJoltQed.Spec.ProgramCheck (Listing checkEpochOne epochOnePublic)
open BinaryJoltQed.Verifier (CommitmentScheme Dims FinalPcChecked LayoutFacts)
open BinaryJoltQed.Verifier.Transcript (F128)
open VCVio.Algorithms.Keccak (sha3Digest256)
open private baseSailInit from BinaryJoltQed.Piop.Ports.Proofs.Run.MachineStart

/-- Transport the live counts and selected slot plan together, keeping the states fixed. -/
private theorem fitsOfHeaderEq {a b : Configuration} {s t n : ℕ}
    {h : Header a s} {h' : Header b t} (cfg : a = b) (time : s = t)
    (same : cast (congrArg₂ Header cfg time) h = h')
    {src : Program} {states : Fin (n + 1) → SailState}
    (fits : FitsCapacity h (selectedPlan h.integerCapacity) src states) :
    FitsCapacity h' (selectedPlan h'.integerCapacity) src states := by
  cases cfg
  cases time
  change h = h' at same
  rw [← same]
  exact fits

variable {dimensions : Dims} {scheme : CommitmentScheme}

/-- One frame serves every set of sheets satisfying the replay checks. At the length
extracted from those sheets, the Sail execution fits the retained record block and
reaches the claimed PC.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem decodedReplay_of_checks (registration : Full.Epoch1.Registration)
    (proof : DecodedExecution registration.configuration dimensions scheme)
    (statement : Spec.ConfiguredStatement registration.configuration)
    (base : Spec.BaseAdmitted registration.configuration) (text : Listing)
    (placement : Spec.Placement)
    (scope : registration.configuration.InScope = true)
    (valid : registration.Valid) (mode : registration.programMode = .publicProgram)
    (publicProgram : dimensions.program = .publicProgram) (single : dimensions.role = .single)
    (traceMask : Full.maskWithin registration.sizes.traceBits (Full.exponentMask 1 28) = true)
    (ramMask : Full.maskWithin registration.sizes.ramBits (Full.exponentMask 5 31) = true)
    (ramChecked : Full.maskContains registration.sizes.ramBits dimensions.logKRam = true)
    (capacities : registration.capacitiesAdmitted dimensions.logT proof.records = true)
    (accepted : Spec.admitBase statement dimensions.logT dimensions.logKRam proof.finalPc =
      .ok base)
    (program : checkEpochOne dimensions.logKBytecode statement.program text
      (Spec.ramImage base) = true)
    (selected : selectedPlacement (Header.ofProof proof) dimensions.logKBytecode = some placement)
    (sheetCount : placement.logSheets = dimensions.logCommittedSheets) :
    ∃ (f : PlacedHeader) (cfg : f.registration.configuration = registration.configuration)
        (time : f.logT = dimensions.logT)
        (layout : LayoutFacts base.logKBytecode base.logKRam f.widths),
      f.registration = registration ∧ f.registration.configuration.InScope = true ∧
      f.registration.route = some .single ∧ dimensions.role = .single ∧ dimensions.advice = .none ∧
      cast (congrArg₂ Header cfg time) f.header = Header.ofProof proof ∧
      f.header.records = proof.records ∧ f.header.finalPc = proof.finalPc ∧
      f.logKRam = dimensions.logKRam ∧ f.logKBytecode = dimensions.logKBytecode ∧
      f.placement = placement ∧ f.placement.logSheets = dimensions.logCommittedSheets ∧
      selectedPlacement (Header.ofProof proof) statement.program.logKBytecode = some f.placement ∧
      f.placement.integerCapacity = (Header.ofProof proof).integerCapacity ∧
      f.widths = placement.widths dimensions.logKBytecode dimensions.logKRam ∧
      base.statement = statement ∧ base.traceExponent = f.logT ∧
      base.logKRam = f.logKRam ∧ base.logKBytecode = f.logKBytecode ∧
      base.finalPc = f.header.finalPc ∧ base.widths = dimensions.widths ∧
      FinalPcChecked statement.program.pcBase dimensions.logKBytecode proof.finalPc ∧
      Spec.checkMemoryBounds statement dimensions.logKRam = .ok () ∧
      Spec.SourceProgram registration.configuration base (Spec.ProgramCheck.source text) ∧
      statement.program.digest.toArray =
        (sha3Digest256 (epochOnePublic statement.program text)).data ∧
      let src := Spec.ProgramCheck.source text
      let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) base.pub
      let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm)
        (ramWindow registration.configuration base)
      ∀ (sheets : f.Sheets) (F : Type) [Field F] [CharP F 2] [DecidableEq F]
          (cycles : ℕ → LinkCycle) (selector : ℕ → Bool),
        let B := sheets ⟨0, Nat.two_pow_pos _⟩
        let bits := fun j c => (ofBool (B j c) : F)
        let tables := f.decodeTable sheets
        let rows := (tables .load).live ++ (tables .store).live
        Protocol.ChunksOneHot f.widths bits →
        Protocol.EntryPc f.widths bits P →
        FinalRowHalts f.registration.configuration f.widths P statement.panic →
        OutputsAgree f.widths bits rows P →
        ProtectionHolds f.widths bits rows P base.protectedWords →
        LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress →
        (∀ j : Fin (2 ^ f.logT), cycles j.val =
          linkCycleOf f.registration.configuration
            (laneRow f.registration.configuration B f.widths P j)
            (laneBase rows B f.widths P j) (laneParts B f.widths j)) →
        (∀ family, (tables family).Valid) →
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
            let spans := Piop.Integer.Records.recordSpans m.ranks
              (pointerIndicators ws).flatten.length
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
        let n := stepsOfSheets f src P sheets
        n ≤ 2 ^ dimensions.logT ∧
          ∃ states : Fin (n + 1) → SailState,
            states 0 = baseSailInit base ∧
            Machine.Run.AdmissibleSailRun src (ramImage base) W P statement.panic
              (ProtectedWord base.protectedWords) n states ∧
            FitsCapacity (Header.ofProof proof)
              (selectedPlan (Header.ofProof proof).integerCapacity) src states ∧
            (∀ j : Fin (n + 1), WholeRun.sailRun j.val (baseSailInit base) = .ok () (states j)) ∧
            sailPc (states (Fin.last n)) = some proof.finalPc.toBitVec := by
  obtain ⟨f, cfg, time, registered, inScope, route, role, bare, header, records, pc,
    ram, bytecode, placed, depth, chosen, capacity, widths, layout, same, trace, baseRam,
    baseCode, finish, initial, aperture, memory, listed, digest⟩ :=
    decodedFrame_of_checks registration proof statement base text placement scope valid mode
      publicProgram single traceMask ramMask ramChecked capacities accepted program selected
      sheetCount
  refine ⟨f, cfg, time, layout, registered, inScope, route, role, bare, header, records, pc,
    ram, bytecode, placed, depth, chosen, capacity, widths, same, trace, baseRam, baseCode,
    finish, initial, aperture, memory, listed, digest, ?_⟩
  have checkedMemory : Spec.checkMemoryBounds base.statement base.logKRam = .ok () := by
    rw [same, baseRam, ram]
    exact memory
  intro src P W sheets F fieldF charF decF cycles selector B bits tables rows chunks entry
    final outputs protect laneRows decoded tablesValid inside key values control coverage integer n
  rw [← same] at final
  obtain ⟨bound, states, start, run, fits, prefixes, last⟩ :=
    replayAtSelected f base src listed checkedMemory cfg trace layout finish inScope sheets F
      cycles selector chunks entry final outputs protect laneRows decoded tablesValid inside key
      values control coverage integer
  rw [same] at run
  rw [pc] at last
  exact ⟨bound.trans_eq (congrArg (2 ^ ·) time), states, start, run,
    fitsOfHeaderEq cfg time header fits, prefixes, last⟩

end BinaryJoltQed.Constraints.Run.Epoch1
