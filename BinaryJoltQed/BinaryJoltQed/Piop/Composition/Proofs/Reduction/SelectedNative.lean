import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
import BinaryJoltQed.Piop.Ports.Proofs.Run.NativeReader
import BinaryJoltQed.Piop.Ports.Proofs.Run.SelectedRows

/-!
# Checked outer registration on the selected epoch-1 sheets

The public route is fixed before the commitment is read. The outer batch, crossing
checks, slot and cycle batches and final opening all use the original sheets.
An absent M reservation still permits reserved loads and stores with no live rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Integer.Bridge Hosted Router.Cycles
open Choreo (VerifierCheck)
open Spec.Epoch1 (PlacedHeader)
open Constraints.Run.Epoch1 (nativeReaderOfBase validRowsAtSelected)
open private readBoth from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private paired from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
open private tailMoves native_follows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

set_option maxHeartbeats 800000 in
/-- The checked base supplies the configured arrays and the selected frame supplies
the partition, reservation flags and oracle dimensions. The same builder handles
every successful selection on one schedule. On a rejected value message the check
list ends at registration, retaining the preceding outer checks.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem selected_native {cfg : BinaryJoltQed.Bytecode.Configuration}
    (f : PlacedHeader) (b : Spec.BaseAdmitted cfg) (src : Rv64i.Program)
    (listed : Spec.SourceProgram cfg b src) (config : f.registration.configuration = cfg)
    (scope : f.registration.configuration.InScope = true)
    (time : b.traceExponent = f.logT) (code : b.logKBytecode = f.logKBytecode)
    (ok : Spec.admitBase b.statement f.logT f.logKRam f.header.finalPc = .ok b)
    (absent : f.placement.integer.isSome = false) :
    ∃ (a : Verifier.Admitted) (n : Memory.Bytecode.NativeConfiguration a)
        (ht : f.logT = a.logT) (hr : f.logKRam = a.logKRam) (hw : f.widths = a.widths)
        (hn : n.configuration = f.registration.configuration),
      let o := Original.oracles f a ht
      let placed := Original.placement f a ht hr hw
      let access := Original.access f a
      let pointer : Straddle.Family → ℕ → ℕ := fun _ _ => 0
      let sources := Placed.fixed placed n pointer
      let first := noM (oracles := o) placed absent
      let inside : n.configuration.InScope = true :=
        (congrArg Bytecode.Configuration.InScope hn).trans scope
      let build := (outer_registration (oracles := o) placed n hn inside absent pointer).choose
      let tail := tailMoves (oracles := o) n placed
      let plan := fun samples : Selections f =>
        ({ program := n
           configuration := hn
           scope := inside
           absent := absent
           load := samples.load.entry sources
           store := samples.store.entry sources
           loadKind := samples.load.kind sources
           storeKind := samples.store.kind sources
           layout := layout first sources samples } : Native o placed)
      let suffix := fun samples =>
        withoutM (oracles := o) placed absent n hn access sources samples (build samples)
      f.logKBytecode = a.logKBytecode ∧ n.rows = b.statement.program.rows ∧ HEq n.pub b.pub ∧
      a.lowestAddress = b.lowestAddress ∧ a.protectedWords = b.protectedWords ∧
      a.io = b.io ∧ a.statement.memoryLayout = b.statement.memoryLayout ∧
      a.statement.inputs = b.statement.inputs ∧ a.statement.outputs = b.statement.outputs ∧
      a.program.image = b.statement.program.image ∧ a.program.pcBase = b.statement.program.pcBase ∧
      a.program.entryPc = b.statement.program.entryPc ∧
      n.pub.entry = b.statement.program.entryPc.toBitVec ∧
      a.statement.panic = b.statement.panic ∧ a.header.finalPc = f.header.finalPc ∧
      n.pub.final = f.header.finalPc.toBitVec ∧
      Constraints.Run.ValidInstance n.configuration a.logT a.widths n.pub
        a.lowestAddress.toBitVec src ∧
      access.Agrees ∧ (∀ data : f.Sheets, placed.witness data = data) ∧
      (∀ (data : f.Sheets) i j, (Original.table f a).cells data i j = 0 ∨
        (Original.table f a).cells data i j = 1) ∧
      (∀ samples : Selections f,
        let p := plan samples
        cycleHost first sources samples (build samples) = p.host ∧
        (register first sources samples).gathers =
          (p.load.toList ++ p.store.toList).flatMap (fun c => [c.gather, c.ram]) ∧
        (∀ input, suffix samples input =
          p.source.withSlots p.binding input (p.source.noIntegerScript absent access)) ∧
        ∀ data : f.Sheets, p.source.trace data = o.trace data ∧
          p.rows data = (f.decodeTable data .load).live ++ (f.decodeTable data .store).live ∧
          p.source.routed data = outerWitness (oracles := o) placed n data) ∧
      ∃ follows : (∀ samples input, (suffix samples input).Follows tail.spec),
        let reduction := fromOuter (oracles := o) placed absent n hn access sources build
          tail.spec follows
        let pre := OracleProtocolSpec.challenge (Fin (6 + a.logT) → F128)
          (hostProtocolSpec (outerShape a.logT) [])
        let outer : Script o.bundle o.bundle (HostOutput (outerShape a.logT) []) pre :=
          Choreo.challenge (Fin (6 + a.logT) → F128) fun tau =>
            hostProtocol (routedPart (bundle := o.bundle) (outerWitness (oracles := o) placed n) tau)
              (shapes := []) noMembers ![0]
        ∀ (data : f.Sheets) (tr : OracleTranscript (FreeM.append pre fun _ => bothSpec f tail.spec)),
          let parts := Generic.Transcript.split pre (fun _ => bothSpec f tail.spec) tr
          let q := outer.eval data parts.1
          let input := slotInput (domain := ⟨a.logT⟩) (shapes := []) q.2.1
          let response := readBoth f tail.spec parts.2
          (reduction.eval data tr).1 =
            q.1 ++ response.toOption.elim [(⟨"misaligned value identity", false⟩ : VerifierCheck)]
              (fun path => (((suffix path.1 input).run tail.spec (follows path.1 input)).eval
                q.2.2 path.2).1) := by
  have lay : LayoutFacts b.logKBytecode b.logKRam f.widths := by
    rw [code, (Spec.admitBase_checks ok).1.2.2.1]
    exact f.admitted.2.1
  obtain ⟨a, n, trace, widths, cfgEq, pub, low, protectedEq, panic, ram, bytecode, arrays,
    basePc, image, device, inputs, outputs, io, entry, publicEntry, final, publicFinal, coverage⟩ :=
    nativeReaderOfBase ok time lay
  obtain ⟨rows, lists⟩ := coverage src listed
  have aligned := (validRowsAtSelected b src listed f.logT time f.widths lay).2.programAligned
  refine ⟨a, n, trace.symm, ram.symm, widths.symm, cfgEq.trans config.symm, ?_⟩
  intro o placed access pointer sources first inside build tail plan suffix
  have registration := outer_registration (oracles := o) placed n (cfgEq.trans config.symm)
    inside absent pointer
  have runs (samples : Selections f) (input : Router.Slots.Input ⟨a.logT⟩) :
      suffix samples input = (plan samples).source.withSlots (plan samples).binding input
        ((plan samples).source.noIntegerScript absent access) :=
    (registration.choose_spec.1 samples).2 access input
  refine ⟨code.symm.trans bytecode.symm, arrays, pub, low, protectedEq, io, device, inputs,
    outputs, image, basePc, entry, publicEntry, panic, final, publicFinal,
    ⟨a.dims, a.widthsChecked, a.admissible, n.encoded, n.pcRange, a.ramAligned, a.ramFits,
      aligned, lists, rows⟩, Original.agrees f a trace.symm,
    Original.witness_eq f a trace.symm ram.symm widths.symm, Original.binary f a, ?_, ?_⟩
  · intro samples p
    refine ⟨(registration.choose_spec.1 samples).1, ?_, runs samples, ?_⟩
    · have gathers := (Placed.noM_slots (oracles := o) placed absent sources samples).2
      exact gathers.symm.trans (paired a.logT p.load p.store p.loadKind p.storeKind)
    · intro data
      exact ⟨Original.trace_eq f a trace.symm ram.symm widths.symm p.source data,
        Original.native_rows p data, rfl⟩
  · have follows (samples : Selections f) (input : Router.Slots.Input ⟨a.logT⟩) :
        (suffix samples input).Follows tail.spec := by
      rw [runs samples input]
      exact native_follows (plan samples) access input
    refine ⟨follows, ?_⟩
    intro reduction pre outer data tr
    exact (registration.choose_spec.2 tail.spec data tr).2 access follows

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
