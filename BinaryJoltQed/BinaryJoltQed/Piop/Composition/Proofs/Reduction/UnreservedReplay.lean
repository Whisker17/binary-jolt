import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Advice
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Decoded

/-!
# Checked native transcripts and conditional replay without an M reservation

The decoded public execution fixes one frame, reader and schedule before the
sheets are supplied. Each transcript determines its own registration result.
Replay uses the same sheets and is available for every selection, including
the one returned on success. Its pointwise hypotheses and the universal
address identities are independent of any sampled verdict.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Matrix
open Hosted Router.Cycles
open Choreo (VerifierCheck)
open Memory.Bytecode (configuredInputClaim adviceRowTable)
open Reduce.Ports.Epoch1 (Draws hostMembers hostTargets placedRows)
open Straddle (LinkCycle linkCycleOf TableKeyLinkAt ValueReads ValueHolds CoverageHolds)
open Constraints.Run (FinalRowHalts laneRow)
open Constraints.Run.Epoch1 (decodedReplay_of_checks unreservedAdviceAtSelected stepsOfSheets
  OutputsAgree ProtectionHolds LaneRowsHold laneBase scanPairs)
open Protocol (ProtectedWord laneParts)
open Protocol.Tables (PublicRows logKRam ofBool)
open Rv64i (Window)
open Spec (ramImage ramWindow sailPc selectedPlan)
open Spec.Epoch1 (DecodedExecution FitsCapacity Header PlacedHeader selectedPlacement)
open Spec.ProgramCheck (Listing checkEpochOne epochOnePublic)
open Verifier (Admitted CommitmentScheme Dims FinalPcChecked LayoutFacts)
open Verifier.Transcript
open VCVio.Algorithms.Keccak (sha3Digest256)
open private Constraints.Run.Epoch1.baseSailInit from
  BinaryJoltQed.Piop.Ports.Proofs.Run.MachineStart
open private readBoth from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private tailMoves from BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private slotSpec suffixSpec suffix_runs passed cycleCut accounted from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterCycles

/-- The cycle and its memory claims precede the address coefficients. Only the port
draws may depend on those coefficients, and they must work for every host weight. -/
private def AddressIdentities {f : PlacedHeader} {a : Admitted}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (data : f.Sheets) : Prop :=
  let placed := Original.placement f a ht hr hw
  let source := plan.source
  ∀ point : Fin a.logT → F128,
    ∃ (cycle : CycleResult plan.host source.links placed)
      (claims : MemoryClaims (geometry := portGeometry f) source.native
        (Original.table f a) ((Crossings.fromRouter cycle.after).sources source.records)),
      cycle.after.output.point = point ∧
      ∀ coefficients : source.AddressCoefficients, ∃ draws : Draws (.ofPlaced f),
        let view := fun d : f.Sheets => placedRows f (placed.bit d)
        let input := cycle.ports source.records claims
        let members := hostMembers (O := Original.bundle f) (.ofPlaced f) view input draws []
        let targets := hostTargets (O := Original.bundle f) (shape := addressShape a)
          (.ofPlaced f) view input draws [] (fun _ =>
            configuredInputClaim a source.native (bytecodeOccupancy f)
              (source.bytecode cycle claims) coefficients)
        ∀ weights, weights ⬝ᵥ targets =
          cubeSum (hostPolynomial (source.addressPart cycle claims coefficients)
            members weights data)

variable {dimensions : Dims} {scheme : CommitmentScheme}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 3000000 in
/-- The selected unreserved route runs the checked outer protocol on the original
commitment. The passing prefix prices only cycle challenges. When M is enabled,
the joint address identities supply the missing Advice value at every cycle.
The remaining checks give the first halt and capacity fit for the decoded header.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::producer`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem unreserved_replay (registration : Full.Epoch1.Registration)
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
    (sheetCount : placement.logSheets = dimensions.logCommittedSheets)
    (unreserved : placement.integer = none) :
    ∃ (f : PlacedHeader) (cfg : f.registration.configuration = registration.configuration)
        (time : f.logT = dimensions.logT)
        (lay : LayoutFacts base.logKBytecode base.logKRam f.widths),
      f.registration = registration ∧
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
      let P := cast (congrArg₂ PublicRows lay.2.2.1.symm lay.2.2.2.symm) base.pub
      let W := cast (congrArg (fun a => Window (2 ^ a)) lay.2.2.1.symm)
        (ramWindow registration.configuration base)
      ∃ (inScope : f.registration.configuration.InScope = true)
          (absent : f.placement.integer.isSome = false)
          (admitted : Admitted) (reader : Memory.Bytecode.NativeConfiguration admitted)
          (ht : f.logT = admitted.logT) (hr : f.logKRam = admitted.logKRam)
          (hw : f.widths = admitted.widths)
          (hn : reader.configuration = f.registration.configuration),
        let oracles := Original.oracles f admitted ht
        let placed := Original.placement f admitted ht hr hw
        let access := Original.access f admitted
        let pointer : Straddle.Family → ℕ → ℕ := fun _ _ => 0
        let sources := Placed.fixed placed reader pointer
        let first := noM (oracles := oracles) placed absent
        let inside : reader.configuration.InScope = true :=
          (congrArg Bytecode.Configuration.InScope hn).trans inScope
        let build := (outer_registration (oracles := oracles) placed reader hn inside absent
          pointer).choose
        let schedule := uniform_schedule (oracles := oracles) placed reader hn inside absent pointer
        let tail := (tailMoves (oracles := oracles) reader placed).spec
        let plan := fun samples : Selections f =>
          ({ program := reader
             configuration := hn
             scope := inside
             absent := absent
             load := samples.load.entry sources
             store := samples.store.entry sources
             loadKind := samples.load.kind sources
             storeKind := samples.store.kind sources
             layout := layout first sources samples } : Native oracles placed)
        let initial := fun samples =>
          withoutM (oracles := oracles) placed absent reader hn access sources samples
            (build samples)
        f.logKBytecode = admitted.logKBytecode ∧ reader.rows = base.statement.program.rows ∧
        HEq reader.pub base.pub ∧ HEq reader.pub P ∧
        admitted.lowestAddress = base.lowestAddress ∧
        admitted.protectedWords = base.protectedWords ∧
        admitted.io = base.io ∧ admitted.statement.memoryLayout = base.statement.memoryLayout ∧
        admitted.statement.inputs = base.statement.inputs ∧
        admitted.statement.outputs = base.statement.outputs ∧
        admitted.program.image = base.statement.program.image ∧
        admitted.program.pcBase = base.statement.program.pcBase ∧
        admitted.program.entryPc = base.statement.program.entryPc ∧
        reader.pub.entry = base.statement.program.entryPc.toBitVec ∧
        admitted.statement.panic = base.statement.panic ∧
        admitted.header.finalPc = f.header.finalPc ∧
        reader.pub.final = f.header.finalPc.toBitVec ∧
        Constraints.Run.ValidInstance reader.configuration admitted.logT admitted.widths reader.pub
          admitted.lowestAddress.toBitVec src ∧
        access.Agrees ∧ (∀ data : f.Sheets, placed.witness data = data) ∧
        (∀ (data : f.Sheets) i j, (Original.table f admitted).cells data i j = 0 ∨
          (Original.table f admitted).cells data i j = 1) ∧
        (∀ samples : Selections f,
          let p := plan samples
          cycleHost first sources samples (build samples) = p.host ∧
          (register first sources samples).gathers =
            (p.load.toList ++ p.store.toList).flatMap (fun c => [c.gather, c.ram]) ∧
          (∀ input, initial samples input =
            p.source.withSlots p.binding input (p.source.noIntegerScript absent access)) ∧
          ∀ data : f.Sheets, p.source.trace data = oracles.trace data ∧
            p.rows data = (f.decodeTable data .load).live ++ (f.decodeTable data .store).live ∧
            p.source.routed data = outerWitness (oracles := oracles) placed reader data) ∧
        ∃ follows : (∀ samples input, (initial samples input).Follows tail),
          let reduction := fromOuter (oracles := oracles) placed absent reader hn access sources
            build tail follows
          let pre := OracleProtocolSpec.challenge (Fin (6 + admitted.logT) → F128)
            (hostProtocolSpec (outerShape admitted.logT) [])
          ∀ data : f.Sheets,
          (∀ tr : OracleTranscript (FreeM.append pre fun _ => bothSpec f tail),
            let outer : Script oracles.bundle oracles.bundle
                (HostOutput (outerShape admitted.logT) []) pre :=
              Choreo.challenge (Fin (6 + admitted.logT) → F128) fun tau =>
                hostProtocol (routedPart (bundle := oracles.bundle)
                  (outerWitness (oracles := oracles) placed reader) tau)
                  (shapes := []) noMembers ![0]
            let parts := Generic.Transcript.split pre (fun _ => bothSpec f tail) tr
            let o := outer.eval data parts.1
            let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := []) o.2.1
            let response := readBoth f tail parts.2
            let full := (reduction.eval data tr).1
            o.2.2 = data ∧
            (∀ bad, response = .error bad →
              full = o.1 ++ [⟨"misaligned value identity", false⟩] ∧
              full.all VerifierCheck.holds = false ∧
              passed full = (if o.1.all VerifierCheck.holds then o.1.length else passed o.1) ∧
              ∀ batch total, cycleCut admitted.logT (passed full) o.1.length batch total = 0) ∧
            ∀ (samples : Selections f) (rest : OracleTranscript tail),
            response = .ok (samples, rest) →
            let p := plan samples
            let later := FreeM.append p.source.checkedSpec fun _ => suffixSpec p
            cycleHost first sources samples (build samples) = p.host ∧
            initial samples input = p.source.withSlots p.binding input
              (p.source.noIntegerScript p.absent access) ∧
            (∃ e : tail = schedule.choose.spec,
              ((initial samples input).run tail (follows samples input)).eval o.2.2 rest =
                ((initial samples input).run schedule.choose.spec
                  (schedule.choose_spec access samples input)).eval o.2.2 (e ▸ rest)) ∧
            ∃ eq : tail = FreeM.append (slotSpec p) (fun _ => later),
              let a := Generic.Transcript.split (slotSpec p) (fun _ => later) (eq ▸ rest)
              let b := Generic.Transcript.split p.source.checkedSpec (fun _ => suffixSpec p) a.2
              let q := (Router.Slots.Virtual.configuredProtocol ⟨admitted.logT⟩ p.source.routing
                p.host.exit p.registered.gathers input).eval o.2.2 a.1
              let y := (p.source.run (p.binding.statement q.2.1)).eval q.2.2 b.1
              let suffix := (((withoutInteger p.source p.absent access y.2.1).run (suffixSpec p)
                (suffix_runs p access y.2.1)).eval y.2.2 b.2).1
              let start := o.1.length + q.1.length
              let ok := y.1.all VerifierCheck.holds
              let reached := o.1.all VerifierCheck.holds && q.1.all VerifierCheck.holds
              let batch := (Generic.Transcript.split (p.host.runSpec p.source.checkedBatch)
                (fun _ => FreeM.append p.host.afterBatchSpec fun _ => OracleProtocolSpec.done)
                b.1).1
              let batchCount :=
                (challengeNodesOn oracleRoles (p.host.runSpec p.source.checkedBatch)
                  batch.path).card
              let total :=
                (challengeNodesOn oracleRoles p.source.checkedSpec
                  (Generic.Transcript.path b.1)).card
              let stop := cycleCut admitted.logT (passed full) start batchCount total
              let sh := p.cycleProjection
              let paid := (if ok then checkedCycleEvents sh else cycleBatchEvents sh).flatMap
                Ledger.Epoch1.Event.nodes
              full = o.1 ++ (q.1 ++ (y.1 ++ suffix)) ∧
              p.host.slots (p.binding.statement q.2.1) = q.2.1 ∧
              y.2.1.after.output = (keyBatch p.host p.source.links).joinOutput y.2.1.result ∧
              q.2.2 = o.2.2 ∧ y.2.2 = q.2.2 ∧ y.2.2 = data ∧
              p.source.trace y.2.2 = oracles.trace data ∧
              p.rows y.2.2 = (f.decodeTable data .load).live ++ (f.decodeTable data .store).live ∧
              p.source.routed y.2.2 = outerWitness (oracles := oracles) placed reader data ∧
              p.registered.splits (domain := ⟨admitted.logT⟩) (exit := p.host.exit) q.2.1 = true ∧
              (full.all VerifierCheck.holds = true ↔ o.1.all VerifierCheck.holds = true ∧
                q.1.all VerifierCheck.holds = true ∧ ok = true ∧
                suffix.all VerifierCheck.holds = true) ∧
              passed full = (if o.1.all VerifierCheck.holds then
                if q.1.all VerifierCheck.holds then
                  if ok then start + (admitted.logT + 5) + passed suffix
                  else start + (admitted.logT + 3)
                else o.1.length + passed q.1
                else passed o.1) ∧
              full[start]? = some ⟨"ProofShape: pending split", true⟩ ∧
              full[start + (admitted.logT + 3)]? = some ⟨"router cycles", ok⟩ ∧
              stop = (if reached then (if ok then total else batchCount) else 0) ∧
              accounted p b.1 stop (if reached then paid else [])) ∧
          ∀ samples : Selections f,
            let p := plan samples
            let B := data ⟨0, Nat.two_pow_pos _⟩
            let trace : BitTable admitted := fun j => B (Fin.cast (congrArg (2 ^ ·) ht.symm) j)
            p.source.trace data = trace ∧
            ((f.registration.configuration.m = true →
              AddressIdentities (ht := ht) (hr := hr) (hw := hw) p data) →
              (f.registration.configuration.m = true → ∀ j,
                Protocol.Tables.fetch admitted.widths (fieldTable trace)
                  (adviceRowTable p.program) j = 0) ∧
              ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F]
                  (cycles : ℕ → LinkCycle) (selector : ℕ → Bool),
                let bits := fun j c => (ofBool (B j c) : F)
                let tables := f.decodeTable data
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
                (∀ family α x u,
                  TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) →
                (∀ family, ∃ view v,
                  ValueReads (tables family) view cycles
                    (scanPairs B f.widths P rows (tables family)) v ∧
                  ValueHolds (tables family) view v) →
                (∀ j : Fin (2 ^ f.logT), selector j.val =
                  (laneRow f.registration.configuration B f.widths P j).crossesWord
                    f.registration.configuration ((laneParts B f.widths j).pos.toNat % 8)) →
                CoverageHolds F128 f.logT selector
                  [(tables .load).records, (tables .store).records] →
                let n := stepsOfSheets f src P data
                n ≤ 2 ^ dimensions.logT ∧
                  ∃ states : Fin (n + 1) → SailState,
                    states 0 = Constraints.Run.Epoch1.baseSailInit base ∧
                    Machine.Run.AdmissibleSailRun src (ramImage base) W P statement.panic
                      (ProtectedWord base.protectedWords) n states ∧
                    FitsCapacity (Header.ofProof proof)
                      (selectedPlan (Header.ofProof proof).integerCapacity) src states ∧
                    (∀ j : Fin (n + 1),
                      WholeRun.sailRun j.val (Constraints.Run.Epoch1.baseSailInit base) =
                        .ok () (states j)) ∧
                    (∀ j : Fin n, ∃ pc i, sailPc (states j.castSucc) = some pc ∧
                      src pc = some i ∧ i.isHalt = false) ∧
                    sailPc (states (Fin.last n)) = some proof.finalPc.toBitVec ∧
                    src proof.finalPc.toBitVec =
                      some (BinaryJoltQed.Run.haltInstr statement.panic)) := by
  obtain ⟨f, cfg, time, lay, registered, inScope, route, role, bare, header, records, pc,
    ram, bytecode, location, depth, chosen, capacity, widths, same, traceTime, baseRam, baseCode,
    finish, originalWidths, aperture, memory, listed, digest, replay⟩ :=
    decodedReplay_of_checks registration proof statement base text placement scope valid mode
      publicProgram single traceMask ramMask ramChecked capacities accepted program selected
      sheetCount
  have empty : f.placement.integer = none := by rw [location, unreserved]
  have absent : f.placement.integer.isSome = false := by simp [empty]
  have checked : Spec.admitBase base.statement f.logT f.logKRam f.header.finalPc = .ok base := by
    rw [same, pc, time, ram]
    exact accepted
  refine ⟨f, cfg, time, lay, registered, route, role, bare, header, records, pc, ram, bytecode,
    location, depth, chosen, capacity, widths, same, traceTime, baseRam, baseCode, finish,
    originalWidths, aperture, memory, listed, digest, ?_⟩
  intro src P W
  obtain ⟨admitted, reader, ht, hr, hw, hn, code, arrays, pub, low, protectedEq, io, device,
    inputs, outputs, image, basePc, entry, publicEntry, panic, final, publicFinal, instanceOK,
    agrees, witness, binary, plans, follows, _⟩ :=
    selected_native f base src listed cfg inScope traceTime baseCode checked absent
  have castRows : HEq P base.pub :=
    cast_heq (congrArg₂ PublicRows lay.2.2.1.symm lay.2.2.2.symm) base.pub
  refine ⟨inScope, absent, admitted, reader, ht, hr, hw, hn, ?_⟩
  intro oracles placed access pointer sources first inside build schedule tail plan initial
  refine ⟨code, arrays, pub, pub.trans castRows.symm, low, protectedEq, io, device, inputs,
    outputs, image, basePc, entry, publicEntry, panic, final, publicFinal, instanceOK, agrees,
    witness, binary, plans, follows, ?_⟩
  intro reduction pre data
  refine ⟨native_checks f admitted reader ht hr hw hn inScope absent follows data, ?_⟩
  intro samples p B trace
  refine ⟨((plans samples).2.2.2 data).1, ?_⟩
  intro identities
  have advice (enabled : f.registration.configuration.m = true) :=
    unreservedAdviceAtSelected f base lay (a := admitted) (ht := ht) (hr := hr) (hw := hw)
      p pub data enabled (identities enabled)
  refine ⟨fun enabled => (advice enabled).2.2.2, ?_⟩
  intro F fieldF charF decF cycles selector bits tables rows chunks entryPc halt output
    protect lanes decoded tablesValid bounds key values control coverage n
  have ready := replay data F cycles selector chunks entryPc halt output protect lanes
    decoded tablesValid bounds key values control coverage
  rw [empty] at ready
  obtain ⟨bound, states, start, run, fits, prefixes, last⟩ :=
    ready (fun enabled => ⟨admitted, p.program, ht.symm, advice enabled⟩)
  refine ⟨bound, states, start, run, fits, prefixes, ?_, last, ?_⟩
  · intro j
    obtain ⟨addr, instruction, atPc, _, fetch, _, running, _⟩ := run.fetches j
    exact ⟨addr, instruction, atPc, fetch, running⟩
  · have atHalt : sailPc (states (Fin.last n)) = some P.final := run.halts.1
    have target : proof.finalPc.toBitVec = P.final := Option.some.inj (last.symm.trans atHalt)
    rw [target]
    exact run.halts.2.2

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
