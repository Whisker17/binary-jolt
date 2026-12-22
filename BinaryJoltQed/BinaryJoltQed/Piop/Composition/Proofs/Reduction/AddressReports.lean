import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Value
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SharedHost

/-!
# Native address reports on the original sheets

The final reduction authenticates a single returned address and its sampled mirrors.
Separating the fifteen input claims also needs the identity over all address coefficients.
Register contents and the RAM read remain with the read and history arguments.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor FreeM Protocol Verifier Verifier.Transcript
open Integer.Bridge Memory Reduce.Cycles
open Router.Cycles (ConfiguredOracles)
open Router.Slots (Checked)
open EvalContext (slice mleAt)
open private cycleUpstream column_sum from BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
open private increment_columns from BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
open private Composition.Configured.digit_bc from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
open private Memory.Bytecode.configured_halt folds_at from
  BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
open private family_index from BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked
open private jointWire bytecode_read from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
open private finishMoves finish_follows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

variable {a : Admitted}

/-- The part of the reduction used by the native address argument. -/
structure AddressReduction (base : StageInput a) (added : List (AddedColumnClaim 256))
    (bits : BitTable a) : Prop where
  canonical : CanonicalClaimsHold base (fieldTable bits)
  mirrors : Composition.Configured.Mirrors base (fieldTable bits)
  columns : ∀ col ∈ added, col.value =
    ∑ j, Protocol.eq (pointOf base.r₃) (Protocol.bits j) *
      ∑ k, col.columnWeight k * fieldTable bits j k

private theorem native_reduction {B : OracleBundle} (view : TableView a B)
    (width : view.traceColumns = 256) (base : StageInput a) (added : List (AddedColumnClaim 256))
    (families : List (TensorClaim view)) (d : B.Data) (bits : BitTable a)
    (rows : (fun j => sheetZero (view.traceRow d j)) = fieldTable bits) :
    let shape := reductionShape a added.length families.length
    let input : ConfiguredInput view shape :=
      { base := base
        added := fun index =>
          let claim := added.get index
          ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
            else 0, claim.value⟩
        family := fun index => families.get (Fin.cast
          (family_index a added.length families.length) index) }
    InputClaimsHold view shape input d → AddressReduction base added bits := by
  intro shape input holds
  obtain ⟨canonical, columns, _, mirrors⟩ :=
    (reduceCycles_input_claims_iff view shape cycleUpstream input d).mp holds
  constructor
  · rw [← rows]
    exact canonical
  · unfold Composition.Configured.Mirrors
    rw [← rows]
    intro c hc
    let M := certifiedMirrorSet a.widths
    have mem : c ∈ M.chunks := Finset.mem_filter.mpr ⟨Finset.mem_univ _, hc⟩
    have hit : c ∈ Set.range (mirrorIndex M) := by
      rw [mirrorIndex, Finset.range_orderEmbOfFin]
      exact mem
    obtain ⟨k, rfl⟩ := hit
    exact mirrors k
  · intro col mem
    obtain ⟨i, rfl⟩ := List.mem_iff_get.mp mem
    rw [← rows]
    refine (columns i).trans ?_
    change (∑ j, Protocol.eq (pointOf base.r₃) (Protocol.bits j) *
      ∑ k, (input.added i).columnWeight k * view.traceRow d j k) = _
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact column_sum width (added.get i) (view.traceRow d j)

private theorem unpack_point {n : ℕ} (x : Fin n → F128) : pointOf (Vector.ofFn x) = x := by
  funext i
  simp [pointOf]

section Reports

variable {o : ConfiguredOracles a} {v : TableView a o.bundle} {p : Placement v}
    {h : JoinHost a o} (s : CycleSource h p) (y : CycleResult h s.links p)
    (c : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))

private theorem returned_address (out : s.BytecodeResult []) (bits : BitTable a)
    (points : out.address.points = (s.bytecode y c).base.points)
    (canonical : CanonicalClaimsHold (s.nativeInput y c out.address) (fieldTable bits))
    (mirrors : Composition.Configured.Mirrors (s.nativeInput y c out.address) (fieldTable bits)) :
    (out.address, bits) ∈ Bytecode.configuredOutputLanguage a s.native
      (bytecodeOccupancy p.frame) := by
  constructor
  · have folds : foldOf (s.nativeInput y c out.address) = fun group =>
        mleAt out.address.aBc (Bytecode.configuredFoldTable a s.native (bytecodeOccupancy p.frame)
          out.address.points out.address.coefficients group) := by
      funext group
      cases group <;> simp only [foldOf, CycleSource.nativeInput, bytecodeFolds,
        Vector.getElem_ofFn] <;> rfl
    have addr := canonical.1
    rw [folds] at addr
    simp only [CycleSource.nativeInput, unpack_point] at addr
    let r := Read.ConfiguredOutput.native (Epoch1.readPlan (portGeometry p.frame)).toPortPlan c.read
    erw [unpack_point r.r₄, unpack_point c.value.r₅] at addr
    change out.address.addressClaim = Bytecode.configuredAddressClaimAt a s.native
      (bytecodeOccupancy p.frame) out.address.points out.address.coefficients out.address.aBc bits
    rw [Bytecode.configured_address_claim_eq_opening a s.native (bytecodeOccupancy p.frame)
      out.address.points out.address.coefficients out.address.aBc bits,
      folds_at s.native (bytecodeOccupancy p.frame) out.address.points out.address.coefficients
        out.address.aBc]
    rw [points] at addr ⊢
    exact addr
  · intro k hk
    have residual := mirrors k hk.2
    rw [Composition.Configured.digit_bc _ k hk.1] at residual
    simp only [CycleSource.nativeInput, unpack_point] at residual
    unfold Bytecode.mirrorResidualAt
    dsimp only
    rw [points]
    exact residual

/-- The four router reads are retained verbatim until the register and RAM proofs.
The load increment at the router point is separate from the value opening at r₅. -/
structure AddressReports (d : o.bundle.Data) : Prop where
  halt : Constraints.Run.FinalRowHalts s.native.configuration a.widths s.native.pub
    a.statement.panic
  entry : Bytecode.entryResidualAt a (s.trace d) (slice (s.slotPoint y) 0 6) = 0
  read : Composition.Configured.AddressValues s.native (s.trace d)
    (Read.ConfiguredOutput.native (Epoch1.readPlan (portGeometry p.frame)).toPortPlan c.read)
  value : c.value.values = Value.nativeValuesAt
    (Epoch1.valueTables (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))
    (Read.ConfiguredOutput.native (Epoch1.readPlan (portGeometry p.frame)).toPortPlan c.read).aRam
    (slice (s.slotPoint y) 0 6) c.value.r₅ d
  router : ∀ records,
    let cells := (h.cells y.after.output).base
    cells = { nativeValues s.native records (s.slotPoint y) (h.cyclePoint y.after.output)
      (s.trace d) with
        rs1 := cells.rs1
        rs2 := cells.rs2
        rdPre := cells.rdPre
        ramRead := cells.ramRead }
  advice : h.advice y.after.output = 0
  absent : (s.bytecode y c).adviceClaim.value = 0
  selector : s.native.configuration.adv = true →
    mleAt (h.cyclePoint y.after.output)
      (Tables.fetch a.widths (fieldTable (s.trace d)) (Bytecode.adviceRowTable s.native)) = 0
  increment : ∀ load : (portGeometry p.frame).occupied .load = true,
    (s.keyOpenings y).values.increment load =
      Router.Cycles.tableAt a (Tables.incTable (fieldTable (s.trace d))) (slice (s.slotPoint y) 0 6)
        (h.cyclePoint y.after.output)
  shared : ∀ on : (bytecodeOccupancy p.frame).straddle = true,
    let cells := (s.keyOpenings y).cells.cells on
    cells.code = mleAt (h.cyclePoint y.after.output)
      (Tables.fetch a.widths (fieldTable (s.trace d)) (Bytecode.straddleRowTable s.native)) ∧
    cells.address = mleAt (h.cyclePoint y.after.output) (fun j =>
      addressValue a.widths (slice (s.slotPoint y) 0 6) (s.trace d j))

private theorem register_point (native : Bytecode.NativeConfiguration a)
    (addr : Fin (readConfig native).logKRam → F128) :
    slice addr ((readConfig native).logKRam - 5) 5 =
      Read.registerPoint (config := readConfig native) addr := by
  funext i
  have bound : (readConfig native).logKRam - 5 + i.val < (readConfig native).logKRam := by
    have : 5 ≤ (readConfig native).logKRam := (readConfig native).ramBound
    omega
  change EvalContext.coord addr ((readConfig native).logKRam - 5 + i.val) = _
  rw [EvalContext.coord, dite_eq_left bound]
  rfl

private theorem no_claim (present : Bool) (x : F128) (off : present = false) :
    (addedClaim present x).value = 0 := by
  subst present
  rfl

set_option maxHeartbeats 1000000 in
/-- Separate the claims at the actual slot, read and write points. An enabled
Advice consumer with no reserved table still tests the zero target at r₃.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::column_claims` -/
theorem reports_of_address (d : o.bundle.Data) (out : s.BytecodeResult [])
    (bridge : p.frame.placement.integer.isSome = true → Option (AddedColumnClaim 256))
    (off : p.frame.placement.integer.isSome = false)
    (rows : (fun j => sheetZero (v.traceRow d j)) = fieldTable (s.trace d))
    (red : AddressReduction (s.nativeInput y c out.address) (s.addedColumns y bridge) (s.trace d))
    (halt : Bytecode.configuredHaltCheck a s.native = true)
    (identity : Bytecode.ConfiguredReadAddressIdentity a s.native (bytecodeOccupancy p.frame)
      (s.bytecode y c) (s.trace d)) :
    AddressReports s y c d := by
  obtain ⟨bc, entry⟩ := (Bytecode.configured_identity_iff_openings a s.native
    (bytecodeOccupancy p.frame) (s.bytecode y c) (s.trace d) halt).mp identity
  let r := Read.ConfiguredOutput.native (Epoch1.readPlan (portGeometry p.frame)).toPortPlan c.read
  let vt := Epoch1.valueTables (geometry := portGeometry p.frame) s.native v
    ((Crossings.fromRouter y.after).sources s.records)
  have same : vt.trace d = fieldTable (s.trace d) := rows
  dsimp only [vt] at same
  have canonical := red.canonical
  unfold CanonicalClaimsHold at canonical
  simp only [CycleSource.nativeInput, unpack_point] at canonical
  erw [unpack_point r.r₄, unpack_point r.aRam, unpack_point c.value.r₅] at canonical
  have columns (col) (mem : col ∈ s.addedColumns y bridge) : col.value =
      ∑ j, Protocol.eq (h.cyclePoint y.after.output) (Protocol.bits j) *
        ∑ k, col.columnWeight k * fieldTable (s.trace d) j k := by
    have eqn := red.columns col mem
    simp only [CycleSource.nativeInput, unpack_point] at eqn
    exact eqn
  have missing : h.advicePresent = false := s.advice_occupancy.symm.trans off
  have absent : (s.bytecode y c).adviceClaim.value = 0 := by
    have empty : (bytecodeOccupancy p.frame).advice = false := off
    exact no_claim (Bytecode.advicePresent s.native (bytecodeOccupancy p.frame))
      (h.advice y.after.output) (by rw [Bytecode.advicePresent, empty, Bool.false_and])
  refine ⟨Memory.Bytecode.configured_halt halt, entry, ?_, ?_, ?_, ?_, absent,
    fun on => (bc.2.1 on).symm.trans absent, ?_, ?_⟩
  · unfold Composition.Configured.AddressValues
    dsimp only
    rw [← register_point s.native]
    let x := slice r.aRam ((readConfig s.native).logKRam - 5) 5
    exact ⟨(congrArg (fun z => z.rs1Ra) bc.1).trans
        (sum_table x r.r₄ (Tables.rs1Ra a.widths (fieldTable (s.trace d)) s.native.pub)),
      (congrArg (fun z => z.rs2Ra) bc.1).trans
        (sum_table x r.r₄ (Tables.rs2Ra a.widths (fieldTable (s.trace d)) s.native.pub)),
      (congrArg (fun z => z.rdWaRead) bc.1).trans
        (sum_table x r.r₄ (Tables.rdWa a.widths (fieldTable (s.trace d)) s.native.pub)),
      canonical.2.1⟩
  · unfold Value.nativeValuesAt
    apply (Verifier.Stages.Memory.Value.Values.mk.injEq _ _ _ _ _ _ _ _).mpr
    refine ⟨?_, ?_, ?_, ?_⟩
    · unfold Value.writeAddressTable
      rw [same]
      exact congrArg (fun z => z.rdWaWrite) bc.1
    · unfold Value.storeTable
      rw [same]
      exact congrArg (fun z => z.store) bc.1
    · unfold Value.incrementTable
      rw [same]
      exact canonical.2.2.2.2.2.2.2.trans (sum_table (slice (s.slotPoint y) 0 6) c.value.r₅
        (Tables.incTable (fieldTable (s.trace d)))).symm
    · unfold Value.ramAddressTable
      rw [same]
      exact canonical.2.2.1.trans (sum_table r.aRam c.value.r₅
        (Tables.ramRa a.widths (fieldTable (s.trace d)))).symm
  · intro records cells
    apply (Verifier.Stages.Router.Cycles.Values.mk.injEq _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
      _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _).mpr
    refine ⟨rfl, rfl, rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rfl,
      ?_, ?_, ?_, canonical.2.2.2.2.2.2.1⟩
    · exact congrArg (fun z => z.imm) bc.1
    · exact congrArg (fun z => z.fallThroughPC) bc.1
    · exact congrArg (fun z => z.pcPlusImm) bc.1
    · exact congrArg (fun z => z.pc) bc.1
    · exact congrArg (fun z => z.nextPC) bc.1
    · exact canonical.2.2.2.1.trans (sum_table _ _ _).symm
    · exact congrArg (fun z => z.variant) bc.1
    · exact congrArg (fun z => z.shiftKind) bc.1
    · exact canonical.2.2.2.2.1.trans (sum_table _ _ _).symm
    · exact canonical.2.2.2.2.2.1.trans (sum_table _ _ _).symm
    · exact congrArg (fun z => z.accessKind) bc.1
    · exact congrArg (fun z => z.keyKind) bc.1
    · exact congrArg (fun z => z.branch) bc.1
  · unfold JoinHost.advice CycleValues.adviceValue
    exact dite_eq_right (Bool.eq_false_iff.mp missing)
  · intro load
    let x := slice (s.slotPoint y) 0 6
    refine (columns ⟨(BridgeRead.weight x · .increment), (s.keyOpenings y).values.increment load⟩
      (by simp [CycleSource.addedColumns, load, x])).trans ?_
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    exact (increment_columns (fieldTable (s.trace d)) j x).symm
  · intro on cells
    refine ⟨(s.bytecode_kind y c on).symm.trans (bc.2.2 on), ?_⟩
    let x := slice (s.slotPoint y) 0 6
    refine (columns ⟨(fun k => addressValue p.frame.widths x (fun i => i == k)), cells.address⟩
      (by simp [CycleSource.addedColumns, on, cells, x])).trans ?_
    refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
    change (∑ k, addressValue p.frame.widths x (fun i => i == k) * fieldTable (s.trace d) j k) = _
    rw [p.widths]
    exact (address_linear a.widths x (s.trace d j)).symm

private theorem cast_cells {l t l' t' : Bool} (hl : l = l') (ht : t = t')
    (z : StraddleOpening l t) (on : (l || t) = true) (placed : (l' || t') = true) :
    z.cells on = (cast (congrArg₂ StraddleOpening hl ht) z).cells placed := by
  subst l' t'
  rfl

private theorem cast_increment {adv l t l' t' : Bool} (hl : l = l') (ht : t = t')
    (z : CycleValues adv l t) (on : l = true) (placed : l' = true) :
    z.increment on = (cast (congrArg₂ (CycleValues adv) hl ht) z).increment placed := by
  subst l' t'
  rfl

/-- Return to the checked cycle's own indices. The family weights and counts
are independent obligations. No crossing cell is required for an empty layout. -/
theorem AddressReports.key_cells {d : o.bundle.Data} (report : AddressReports s y c d) :
    ((keyBatch h s.links).crossing y.result).cells =
        (s.links.openingAt y.after.output.linked y.after.output.point d).cells ∧
      ∀ load : h.load = true, (h.cells y.after.output).increment load =
        Router.Cycles.tableAt a (Tables.incTable (fieldTable (s.trace d)))
          (slice (h.native.view y.after.output.linked.statement).slotPoint 0 6)
          y.after.output.point := by
  let fit := matchesGeometry_of_families h (geometry := .ofPlaced p.frame) y.families
  have slot : s.slotPoint y = (h.native.view y.after.output.linked.statement).slotPoint :=
    (s.output_points y.after.output).1
  have cycle := (s.output_points y.after.output).2.1
  constructor
  · funext on
    have present : ((portGeometry p.frame).occupied .load ||
        (portGeometry p.frame).occupied .store) = true :=
      (congrArg₂ (fun l t => l || t) fit.load fit.store).symm.trans on
    have shared := report.shared present
    dsimp only at shared
    rw [slot, cycle] at shared
    refine (cast_cells fit.load fit.store ((keyBatch h s.links).crossing y.result) on present).trans ?_
    change (s.keyOpenings y).cells.cells present =
      (⟨Straddle.tableValue (s.links.shared y.after.output.linked d .code) y.after.output.point,
        Straddle.tableValue (s.links.shared y.after.output.linked d .address) y.after.output.point⟩ :
          Straddle.RouterCells)
    simp only [Straddle.tableValue, Router.Cycles.eval_table_eq_mleAt]
    exact (Straddle.RouterCells.mk.injEq _ _ _ _).mpr shared
  · intro load
    have placed : (portGeometry p.frame).occupied .load = true := fit.load.symm.trans load
    have inc := report.increment placed
    rw [slot, cycle] at inc
    refine (cast_increment fit.load fit.store (h.cells y.after.output) load placed).trans ?_
    dsimp only [CycleSource.keyOpenings, keyOutput] at inc
    rw [← y.same] at inc
    exact inc

/-- In the native schedule for masks 0–3, Advice is drawn first among the added
consumers whenever enabled, even when the producer is absent. Disabled
configurations use a zero coefficient.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::producer` -/
theorem address_advice_draw (coeff : s.AddressCoefficients) :
    let occ := bytecodeOccupancy p.frame
    Bytecode.adviceCoefficient s.native occ coeff =
      if enabled : s.native.configuration.adv = true then
        coeff ⟨17, by
          simp only [Bytecode.addedDraws, enabled, Bool.toNat_true]
          omega⟩
      else 0 := by
  intro occ
  by_cases enabled : s.native.configuration.adv = true
  · have size : 17 + 0 < 17 + Bytecode.addedDraws s.native occ := by
      simp only [Bytecode.addedDraws, enabled, Bool.toNat_true]
      omega
    rw [Bytecode.adviceCoefficient, ite_eq_left enabled, dite_eq_left enabled,
      Bytecode.addedCoefficient, dite_eq_left size]
  · rw [Bytecode.adviceCoefficient, ite_eq_right enabled, dite_eq_right enabled]

open Reduce.Ports.Epoch1 (Geometry portProtocol portProtocolSpec portDrawSpec
  crossingShapes hostMembers hostTargets portDrawProtocol placedRows)

private theorem port_datum {B : OracleBundle} {shape : Hosted.NativeShape}
    (g : Geometry) (view : B.Data → Reduce.Ports.Epoch1.Tables g)
    (native : Hosted.NativePart B shape) (input : Reduce.Ports.Epoch1.Input g)
    (targets : Fin shape.claimCount → F128) (d : B.Data)
    (tr : OracleTranscript (portProtocolSpec g shape [])) :
    ((portProtocol (O := B) g view native [] targets input).eval d tr).2.2 = d := by
  let q := Hosted.hostProtocolSpec shape (crossingShapes g)
  let tail := FreeM.append q fun _ => OracleProtocolSpec.done
  obtain ⟨draw, rest, rfl⟩ :
      ∃ (x : OracleTranscript (portDrawSpec g)) (y : OracleTranscript tail),
        tr = Generic.Transcript.append (portDrawSpec g) (fun _ => tail) x y :=
    ⟨_, _, (Generic.Transcript.append_split (portDrawSpec g) (fun _ => tail) tr).symm⟩
  obtain ⟨body, ⟨⟩, rfl⟩ :
      ∃ (x : OracleTranscript q) (y : OracleTranscript OracleProtocolSpec.done),
        rest = Generic.Transcript.append q (fun _ => OracleProtocolSpec.done) x y :=
    ⟨_, _, (Generic.Transcript.append_split q (fun _ => OracleProtocolSpec.done) rest).symm⟩
  let z := ((portDrawProtocol (O := B) g ()).eval d draw).2.1
  have run := SharedHost.port_eval (O := B) g view native input targets d draw body
  exact (congrArg (fun r => r.2.2) run).trans (Bytecode.host_data native
    (hostMembers (O := B) g view input z [])
    (hostTargets (O := B) (shape := shape) g view input z [] targets) d body)

/-- The actual returned data are still the original sheets, including on
a failed check and with or without a late port draw. -/
theorem address_wire_data (d : o.bundle.Data) (tr : OracleTranscript (jointWire p s.native [])) :
    ((s.bytecodeProtocol y c [] ()).eval d tr).2.2 = d := by
  let q := portProtocolSpec (.ofPlaced p.frame) (addressShape a) []
  let body := (Generic.Transcript.split q (fun _ => OracleProtocolSpec.done) tr.2).1
  have run := bytecode_read s y c [] d tr
  exact (congrArg (fun r => r.2.2) run).trans (port_datum (B := o.bundle) (.ofPlaced p.frame)
    (fun x => placedRows p.frame (p.bit x)) (s.addressPart y c tr.1)
    (y.ports s.records c) (fun _ =>
      Bytecode.configuredInputClaim a s.native (bytecodeOccupancy p.frame) (s.bytecode y c) tr.1)
    d body)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 800000 in
/-- Even on a failed wire the address is the native suffix of this host result.
The first check, before the draw, is the public final-row guard. -/
theorem address_of_wire (d : o.bundle.Data) (tr : OracleTranscript (jointWire p s.native [])) :
    let r := (s.bytecodeProtocol y c [] ()).eval d tr
    r.2.1.address = Bytecode.hostedNativeOutput (s.bytecode y c) tr.1
      (Reduce.Ports.claimShapes (O := o.bundle) [] ++
        Reduce.Ports.Epoch1.crossingShapes (.ofPlaced p.frame)) r.2.1.hosted ∧
    (r.1.all Choreo.VerifierCheck.holds = true →
      Bytecode.configuredHaltCheck a s.native = true) := by
  intro r
  have run := bytecode_read s y c [] d tr
  have eqn := congrArg (fun z =>
    z.2.1.1 = Bytecode.hostedNativeOutput (s.bytecode y c) tr.1
      (Reduce.Ports.claimShapes (O := o.bundle) [] ++
        Reduce.Ports.Epoch1.crossingShapes (.ofPlaced p.frame)) z.2.1.2.2 ∧
    (z.1.all Choreo.VerifierCheck.holds = true →
      Bytecode.configuredHaltCheck a s.native = true)) run
  refine Eq.mpr eqn ⟨rfl, ?_⟩
  intro ok
  have first := List.all_eq_true.mp ok
    ⟨"final row halts", decide (Bytecode.configuredHaltCheck a s.native = true)⟩ (.head _)
  exact of_decide_eq_true first

end Reports

section OriginalSheets

variable {f : Spec.Epoch1.PlacedHeader} {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam}
    {hw : f.widths = a.widths} {host : JoinHost a (Original.oracles f a ht)}
    (s : CycleSource host (Original.placement f a ht hr hw))

/-- Flattening a native column never selects a growth sheet. -/
theorem original_address_rows (d : f.Sheets) :
    (fun j => sheetZero ((Original.table f a).traceRow d j)) = fieldTable (s.trace d) := by
  rw [Original.trace_eq f a ht hr hw s d]
  funext j k
  rw [sheetZero, dite_eq_left (show k.val < (Original.table f a).traceColumns from k.isLt)]
  let cycle := Fin.cast (congrArg (2 ^ ·) ht.symm) j
  have cell : Original.cell f d j.val k.val = d ⟨0, Nat.two_pow_pos _⟩ cycle k := by
    unfold Original.cell
    congr 1 <;> apply Fin.ext
    · change (k.val / 256) % _ = 0
      rw [Nat.div_eq_of_lt k.isLt, Nat.zero_mod]
    · exact Nat.mod_eq_of_lt cycle.isLt
    · exact Nat.mod_eq_of_lt k.isLt
  change (if Original.cell f d j.val k.val then (1 : F128) else 0) =
    Tables.ofBool (d ⟨0, Nat.two_pow_pos _⟩ cycle k)
  rw [cell]
  cases d ⟨0, Nat.two_pow_pos _⟩ cycle k <;> simp [Tables.ofBool]

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
/-- Apply the original opening certificate at the returned port packet and datum.
The coefficient identity is a separate obligation of the preceding address draw.
No acceptance or agreement with an honest transcript is assumed. -/
theorem checked_address_reports (off : f.placement.integer.isSome = false)
    (y : CycleResult host s.links (Original.placement f a ht hr hw))
    (c : MemoryClaims (geometry := portGeometry f) s.native (Original.table f a)
      ((Crossings.fromRouter y.after).sources s.records))
    (d : f.Sheets)
    (tr : OracleTranscript (jointWire (Original.placement f a ht hr hw) s.native [])) :
    let o := Original.oracles f a ht
    let p := Original.placement f a ht hr hw
    let access := Original.access f a
    let integer : f.placement.integer.isSome = true → IntegerClaims (Original.table f a) :=
      fun present => False.elim (Bool.false_ne_true (off.symm.trans present))
    let r := (s.bytecodeProtocol y c [] ()).eval d tr
    let out := r.2.1
    let data := r.2.2
    let tail := s.finish y c out.address integer out.ports.draws out.ports.point
      out.ports.fields (.original access)
    let moves := finishMoves (oracles := o) s.native p
    let runs : tail.Follows moves.spec :=
      finish_follows (source := s) (absent := off) (access := access) (cycle := y)
        c out integer
    @Checked o.bundle .empty Unit moves.spec ⟨moves.uniform⟩ (tail.run moves.spec runs) data
      (AddressReduction (s.nativeInput y c out.address)
          (s.addedColumns y (fun present => (integer present).bridge)) (s.trace data) ∧
        (out.address, s.trace data) ∈ Bytecode.configuredOutputLanguage a s.native
          (bytecodeOccupancy f) ∧
        (r.1.all Choreo.VerifierCheck.holds = true →
          Bytecode.ConfiguredReadAddressIdentity a s.native (bytecodeOccupancy f)
            (s.bytecode y c) (s.trace data) → AddressReports s y c data))
      (fun _ _ => True) (placedFinishErrors (o := o) s.native p) := by
  intro o p access integer r out data tail moves runs
  have wire := address_of_wire s y c d tr
  have points : out.address.points = (s.bytecode y c).base.points :=
    congrArg (fun z => z.points) wire.1
  have rows := original_address_rows s data
  let packet := s.packet y c out.ports.draws out.ports.point out.ports.fields
  let bridge := fun present => (integer present).bridge
  let first := if present : f.placement.integer.isSome then (integer present).tensors else []
  let families := first ++ packet.tensors p
  let : Choreo.HasUniformChallenges moves.spec := ⟨moves.uniform⟩
  refine Checked.weaken (checked_finish_original s off y c out data) ?_ (fun _ _ _ => trivial)
  intro holds
  have red := native_reduction (Original.table f a) rfl (s.nativeInput y c out.address)
    (s.addedColumns y bridge) families data (s.trace data) rows holds
  exact ⟨red, returned_address s y c out (s.trace data) points red.canonical red.mirrors,
    fun ok => reports_of_address s y c data out bridge off rows red (wire.2 ok)⟩

end OriginalSheets

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
