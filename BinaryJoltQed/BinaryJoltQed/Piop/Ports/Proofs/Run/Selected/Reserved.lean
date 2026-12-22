import BinaryJoltQed.Piop.Ports.Proofs.Run.PhysicalReplay
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Decoded

/-!
# Replay from the reserved epoch-1 commitment

The checked header fixes the frame before the bridge and its datum are supplied.
Sheet zero, both crossing tables and the class-local advice words are read from
that datum. The same front supplies the arithmetic layout and sparse split.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold packedAuxiliary)
open BinaryJoltQed.Piop.Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds
  ParityCoverage committedTable)
open BinaryJoltQed.Piop.Integer.Records (mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (ProtectedWord laneParts)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam ofBool)
open BinaryJoltQed.Rv64i (Window)
open BinaryJoltQed.Spec (ramImage ramWindow sailPc selectedPlan)
open BinaryJoltQed.Spec.Epoch1 (DecodedExecution FitsCapacity Header PlacedHeader selectedPlacement)
open BinaryJoltQed.Spec.ProgramCheck (Listing checkEpochOne epochOnePublic)
open BinaryJoltQed.Verifier (CommitmentScheme Dims FinalPcChecked LayoutFacts)
open BinaryJoltQed.Verifier.Transcript (F128)
open VCVio.Algorithms.Keccak (sha3Digest256)
open private baseSailInit from BinaryJoltQed.Piop.Ports.Proofs.Run.MachineStart
open private placedCells from BinaryJoltQed.Piop.Ports.Proofs.Run.PhysicalReplay
open private IntegerLayout.rankDimensions from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PointerSpans

variable {dimensions : Dims} {scheme : CommitmentScheme}

/-- A selected M reservation supplies the integer branch of the decoded replay,
including when its live prefix is empty. The decoded header bounds the same
Sail run whose length is extracted from the committed sheets.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem decodedReservedReplay_of_checks (registration : Full.Epoch1.Registration)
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
      ∀ (O : OracleBundle) (v : BridgeView O) (placed : Placement (committedTable v))
          (sameFrame : placed.frame = f) (front : IntegerLayout placed) (d : O.Data)
          (F : Type) [Field F] [CharP F 2] [DecidableEq F]
          (cycles : ℕ → LinkCycle) (selector : ℕ → Bool),
        let src := Spec.ProgramCheck.source text
        let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) base.pub
        let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm)
          (ramWindow registration.configuration base)
        let sheets := cast (congrArg PlacedHeader.Sheets sameFrame) (placed.witness d)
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
        v.bytecode.configuration = registration.configuration →
        HEq v.bytecode.pub base.pub →
        let stage := front.front.stage
        let split := front.front.split
        let witness : ArithmeticWitness v :=
          { layout := stage.plan.layout
            admitted := stage.plan.admitted
            counts := front.counts
            sparse := stage.sparseShape split
            blocks := rfl
            advice := fun data op i =>
              let records := (placed.frame.decodeInteger (placed.witness data)).filter
                fun record => decide (record.op = op)
              (records[i]?.map fun record => record.fields.advice).getD 0
            auxiliary := fun data => packedAuxiliary stage.levels (front.front.queries.extend data).2 }
        IntegerEquationsHold (witness.layout.toIntegerSystem
          (mLayout_residualBounded _ witness.admitted))
          (witness.layout.logicalVector (witness.live d)) →
        witness.sparse.SparseRelationsHold (stage.sparseInput split) (witness.sources d) →
        v.pointer.OneHot v.live d → ParityCoverage v d → MembershipHolds v d →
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
  obtain ⟨f, cfg, time, layout, registered, inScope, route, role, bare, header, records, pc,
    ram, bytecode, placedEq, depth, chosen, capacity, widths, same, trace, baseRam, baseCode,
    finish, initial, aperture, memory, listed, digest, replay⟩ :=
    decodedReplay_of_checks registration proof statement base text placement scope valid mode
      publicProgram single traceMask ramMask ramChecked capacities accepted program selected
      sheetCount
  refine ⟨f, cfg, time, layout, registered, inScope, route, role, bare, header, records, pc,
    ram, bytecode, placedEq, depth, chosen, capacity, widths, same, trace, baseRam, baseCode,
    finish, initial, aperture, memory, listed, digest, ?_⟩
  intro O v placed sameFrame
  subst f
  intro front d F fieldF charF decF cycles selector src P W sheets B bits tables rows
    chunks entry final outputs protect laneRows decoded tablesValid inside key values control
    coverage config pub stage split witness equations sparse hot parity member
  refine replay sheets F cycles selector chunks entry final outputs protect laneRows decoded
    tablesValid inside key values control coverage ?_
  rw [front.selected]
  have publicRows : HEq P base.pub :=
    cast_heq (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) base.pub
  obtain ⟨dim, height, counts, ranks, digits⟩ := IntegerLayout.rankDimensions front
  exact ⟨O, v, d, witness, stage.sparseInput split, dim, placed.widths.symm,
    config.trans cfg.symm, pub.trans publicRows.symm, height, placedCells placed d, counts,
    front.capacities, equations, sparse, ranks, digits, hot, parity, member,
    front.pointer_spans_suffix⟩

end BinaryJoltQed.Constraints.Run.Epoch1
