import BinaryJoltQed.Piop.Composition.Defs.Empty
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Host
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Preparation

/-!
# Honest bytecode reports with live integer records

Member zero opens the pointer certificate. The straddle reductions read the remaining
reports in family order, even when the pointer member has an empty window.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Hosted Verifier.Transcript Integer.Bridge Reduce.Ports Reduce.Cycles

variable {bundle : OracleBundle} {geometry : PortGeometry}

/-- The schedule casts the chosen port members along their public shape equality. -/
private theorem shifted_members (ports : PortSchedule bundle)
    (params : ParameterOutput ports.geometry) (preceding : ℕ)
    (same : claimShapes (portMemberClaims (O := bundle) ports.geometry ports.reads ports.tables
      params.1 params.2 preceding) = ports.shapes) :
    ports.members params preceding = (same ▸ claimMembers
      (portMemberClaims (O := bundle) ports.geometry ports.reads ports.tables
        params.1 params.2 preceding) : HostedMembers bundle ports.shapes) := by
  unfold PortSchedule.members
  rfl

/-- A property of the ordered port members holds after transport to the public windows. -/
private theorem scheduled_members (ports : PortSchedule bundle)
    (params : ParameterOutput ports.geometry) (preceding : ℕ)
    (P : ∀ windows, HostedMembers bundle windows → Prop) :
    let claims := portMemberClaims (O := bundle) ports.geometry ports.reads ports.tables
      params.1 params.2 preceding
    P (claimShapes claims) (claimMembers claims) →
      P ports.shapes (ports.members params preceding) := by
  intro claims valid
  have same : claimShapes claims = ports.shapes := by
    rw [← ports.shapes_eq params.1 params.2]
    simp only [claims, claimShapes, portShapes, portMemberClaims, List.map_flatMap, List.map_map,
      Function.comp_def, hostedClaim]
  have transfer (ss : List MemberShape) (eq : claimShapes claims = ss) :
      P ss (eq ▸ claimMembers claims : HostedMembers bundle ss) := by
    subst ss
    exact valid
  rw [shifted_members ports params preceding same]
  exact transfer _ same

-- The prefixed family and the projected claim vector have dependent, definitionally equal indices.
set_option maxHeartbeats 600000 in
/-- Transporting the port windows preserves their reports after the initial record member. -/
theorem live_port_reports {admitted : Verifier.Admitted} {table : TableView admitted bundle}
    (placement : PortPlacement geometry table) (input : PortInput geometry)
    (draws : ParameterDraws geometry) {shape : NativeShape} (part : NativePart bundle shape)
    (record : HostedClaim bundle) (data : bundle.Data) (binary : placement.Binary data) :
    let windows := record.shape :: (schedule placement).shapes
    let members : HostedMembers bundle windows :=
      Fin.cases (motive := fun i => HostedMember bundle (windows.get i))
        record.member ((schedule placement).members (input, draws) 1)
    ∀ result : HostOutput shape windows, (result, data) ∈ hostOutputLanguage part members →
      PortClaimsHold table data (portTensors placement input draws 1 result) := by
  let claims := portMemberClaims (O := bundle) geometry (pointerReads geometry) placement.tables
    input draws 1
  let report (ss : List MemberShape) (ports : HostedMembers bundle ss) : Prop :=
    let windows := record.shape :: ss
    let members : HostedMembers bundle windows :=
      Fin.cases (motive := fun i => HostedMember bundle (windows.get i)) record.member ports
    ∀ result : HostOutput shape windows, (result, data) ∈ hostOutputLanguage part members →
      PortClaimsHold table data (portTensors placement input draws 1 result)
  refine scheduled_members (schedule placement) (input, draws) 1 report ?_
  change report (claimShapes claims) (claimMembers claims)
  have cons : claimMembers (record :: claims) =
      Fin.cases (motive := fun i => HostedMember bundle ((record.shape :: claimShapes claims).get i))
        record.member (claimMembers claims) := by
    funext i
    cases i using Fin.cases <;> rfl
  unfold report
  intro windows members result valid
  have reports : (result, data) ∈ hostOutputLanguage part (claimMembers (record :: claims)) := by
    rw [cons]
    exact valid
  exact (port_claims_hold_iff placement input draws shape [record] data binary result).mpr
    (fun i _ => reports.2.1 i)

/-- Every pointer tensor is the affine read authenticated by the first member. -/
theorem live_pointer_reports (host : BytecodeHost bundle) (output : host.batch.Output)
    (data : bundle.Data) (valid : (output, data) ∈ host.batch.outputLanguage) :
    PortClaimsHold (committedTable host.view) data (List.ofFn (host.finish output)) := by
  have reads := (bytecode_pointer_claims_iff host output data).mpr
    (valid.2.2.2.1 ⟨0, Nat.zero_lt_succ _⟩)
  intro claim member
  obtain ⟨read, rfl⟩ := List.mem_ofFn.mp member
  exact reads read

-- Comparing the input and both hosted reports unfolds the dependent bytecode schedule.
set_option maxHeartbeats 900000 in
/-- Pass the address, pointer, bridge column and port openings to the last reduction. -/
theorem live_bytecode_complete (view : BridgeView bundle)
    (placement : PortPlacement geometry (committedTable view))
    (load : geometry.occupied .load = view.straddleLoad)
    (store : geometry.occupied .store = view.straddleStore)
    (certificate : PointerCertificateView view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    {readCount : ℕ} (reads : Fin readCount → BridgeRead)
    (prepared : RecordPreparationInput view.sourceCount readCount ×
      RecordPreparation view certificate readCount)
    (claims : MemoryClaims view.bytecode placement) (data : bundle.Data)
    (opening : LastOpening (committedTable view)) (advice : List (TensorClaim (committedTable view)))
    (plan : ReadPlanMatches view reads)
    (ready : (prepared, data) ∈ recordPreparationOutputLanguage view certificate weights
      (prefixHead wordBits claims.router.slot) claims.router.cycle reads)
    (address : (claims.bytecode ⟨true, (schedule placement).occupied⟩, view.trace data) ∈
      Memory.Bytecode.configuredInputLanguage view.admitted view.bytecode
        ⟨true, (schedule placement).occupied⟩)
    (ports : (claims.ports, data) ∈ (schedule placement).inputLanguage) :
    let host : BytecodeHost bundle :=
      ⟨view, view.admitted.dims.bytecode.1, certificate, weights, prepared.2.pointerDraws,
        schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
        placement.ram, load, store⟩
    let projected := host.projectInput (claims.bytecode host.occupancy) claims.ports reads prepared
    (∀ (output : Memory.Bytecode.ConfiguredOutput view.admitted view.bytecode host.occupancy)
        (pointers tensors : List (TensorClaim (committedTable view))),
      output.points = (claims.bytecode host.occupancy).base.points →
      (output, view.trace data) ∈ Memory.Bytecode.configuredOutputLanguage view.admitted
        view.bytecode host.occupancy →
      PortClaimsHold (committedTable view) data pointers →
      PortClaimsHold (committedTable view) data tensors →
      (∀ c ∈ projected.2, c.value = ∑ j, Protocol.eq claims.router.cycle (Protocol.bits j) *
        ∑ y, c.columnWeight y * sheetZero ((committedTable view).traceRow data j) y) →
      (claims.reduction output projected.2 (pointers ++ advice) tensors opening).CompleteAt data) →
    (Batches.applyBatch host.batch.run projected.1
      (PhaseMap.hosted .memoryBytecode (2 + host.schedule.occupied.toNat)) fun output =>
        let tensors := portTensors placement claims.ports output.2.2.1.2 1
          (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2
        let integer := List.ofFn (host.finish output) ++ advice
        claims.reduction (host.batch.addressOutput output) projected.2 integer tensors opening
    ).CompleteAt data := by
  intro host projected next
  obtain ⟨record, extra⟩ := prepared_claims host (claims.bytecode host.occupancy) claims.ports
    reads prepared data plan rfl ready
  refine Batches.complete_step fun o ho => ?_
  obtain ⟨accepted, kept, saved, valid⟩ :=
    bytecode_batch_honest (.live host) projected.1 data ⟨address, record, ports⟩ o ho
  refine ⟨accepted, ?_⟩
  rw [kept]
  let out : host.batch.Output := o.2.1.1.1
  refine next _ _ _ ?_ valid.1 (live_pointer_reports host out data valid) ?_ ?_
  · exact congrArg (fun x : host.batch.Input => x.native.base.points) saved
  · let params := out.2.2.1
    have fixed : params.1 = claims.ports := valid.2.1.trans
      (congrArg (fun x : host.batch.Input => x.ports) saved)
    have binary : placement.Binary data := by
      intro cycle column
      simp only [committedTable]
      split <;> simp
    let member : HostedClaim bundle := ⟨_, recordMember view certificate weights
      (prefixHead wordBits out.1.native.base.points.x) out.1.native.base.points.r₃
      prepared.2.pointerDraws, 0⟩
    rw [← fixed]
    exact live_port_reports placement params.1 params.2 (host.batch.native out.1 out.2.1)
      member data binary out.2.2.2 valid.2.2
  · let stage := claims.nativeInput (host.batch.addressOutput out)
    have cycle : pointOf stage.r₃ = claims.router.cycle := by
      funext j
      change (Vector.ofFn claims.router.cycle)[j] = _
      simp
    intro c member
    have checked := bridge_columns view stage data c (extra stage cycle c member)
    rw [cycle] at checked
    exact checked

end BinaryJoltQed.Piop.Composition
