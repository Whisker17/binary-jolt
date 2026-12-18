import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.BytecodeRun
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Digits
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Flow
import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Composition

/-!
# Closing the bytecode stage with the physical opening checks

Both schedules project the authenticated reduction claims back to the bytecode
host. Its address opening and mirrored digits use the shared points, and each
port or pointer report is a tensor on the same tables. In the live schedule
the authenticated extra column completes the pending preparation check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Verifier.Transcript Integer.Bridge Reduce.Ports
  Reduce.Cycles Memory.Bytecode Memory.Bytecode.HostComposition

open private afterParams phase_preserves
  from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Host
open private scheduled_members from BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports

variable {O : OracleBundle} {g : PortGeometry} {admitted : Verifier.Admitted}
  {view : TableView admitted O}

private theorem noDeferred (s : BytecodeSchedule O) (x : s.batch.Input) :
    deferredMember s.batch.shapes = none := by
  have ports : deferralCount s.batch.schedule.shapes = 0 := by
    rw [← s.batch.schedule.shapes_eq x.ports 0]
    exact port_members_no_deferral _ _ _ _ _
  have zero : deferralCount s.batch.shapes = 0 := by
    cases s with
    | portsOnly host => exact ports
    | live host =>
      change deferralCount (recordShape host.view host.certificate :: host.ports) = 0
      change deferralCount host.ports = 0 at ports
      simpa [deferralCount, recordShape] using ports
  rw [deferralCount, List.length_eq_zero_iff, List.filter_eq_nil_iff] at zero
  exact List.find?_eq_none.mpr fun i _ => zero _ (List.get_mem _ i)

private theorem host_none {shape : NativeShape} {ss : List MemberShape}
    (n : NativePart O shape) (ms : HostedMembers O ss) (claims) (d : O.Data)
    (tr : OracleTranscript (hostProtocolSpec shape ss)) (noneDef : deferredMember ss = none) :
    ((hostProtocol n ms claims).eval d tr).2.1.2.2.2.2 = none := by
  unfold hostProtocol
  rw [← Generic.Transcript.append_split
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + ss.length) → F128))
    (fun _ => PFunctor.FreeM.append (hostRoundsProtocolSpec shape ss)
      fun _ => hostTerminalProtocolSpec shape ss) tr, Choreo.eval_bind]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨weights, ⟨⟩⟩, rest⟩
  rw [← Generic.Transcript.append_split (hostRoundsProtocolSpec shape ss)
    (fun _ => hostTerminalProtocolSpec shape ss) rest]
  dsimp only
  erw [Choreo.eval_bind]
  dsimp only
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨tr₁, v, w, ⟨⟩⟩
  exact congrArg (Option.map _) noneDef

/-- The output contains the input, the original oracle assignment and the port
draw next to the original port claims, with no deferred terminal. -/
theorem bytecode_keeps (s : BytecodeSchedule O) (x : s.batch.Input)
    (d : O.Data) (tr : OracleTranscript s.batch.protocolSpec) :
    let r := ((s.batch.run x).eval d tr).2
    r.2 = d ∧ r.1.1 = x ∧ r.1.2.2.1.1 = x.ports ∧ r.1.2.2.2.2.2.2.2 = none := by
  change OracleTranscript (OracleProtocolSpec.challenge (Fin s.batch.coefficientCount → F128)
    s.batch.afterCoefficientsSpec) at tr
  rcases tr with ⟨γ, tr⟩
  let b := s.batch
  let p := portPhaseSpec b.schedule.geometry b.schedule.occupied
  let q := hostProtocolSpec b.shape b.shapes
  let m := portPhase (O := O) b.schedule.geometry b.schedule.occupied x.ports
  change let r := ((m.bind (afterParams b x γ)).eval d tr).2
         r.2 = d ∧ r.1.1 = x ∧ r.1.2.2.1.1 = x.ports ∧ r.1.2.2.2.2.2.2.2 = none
  rw [← Generic.Transcript.append_split p
    (fun _ => PFunctor.FreeM.append q fun _ => OracleProtocolSpec.done) tr, Choreo.eval_bind]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨ptr, rest⟩
  obtain ⟨hp, hd⟩ := (phase_preserves (O := O) _ b.schedule.occupied x.ports d).1 ptr
  dsimp only
  rw [← Generic.Transcript.append_split q (fun _ => OracleProtocolSpec.done) rest]
  unfold afterParams
  erw [Choreo.eval_bind]
  generalize Generic.Transcript.split _ _ rest = parts
  rcases parts with ⟨htr, ⟨⟩⟩
  let params := (m.eval d ptr).2.1
  let n := b.native x γ
  let ms := b.members x params
  let c := b.claims x γ params
  exact ⟨(Reduce.Cycles.host_data n ms c (m.eval d ptr).2.2 htr).trans hd, rfl, hp,
    host_none n ms c (m.eval d ptr).2.2 htr (noDeferred s x)⟩

private def ReportsAt {shape : NativeShape} {ss : List MemberShape}
    (ms : HostedMembers O ss) (d : O.Data) (result : HostOutput shape ss) : Prop :=
  ∀ i, result.2.2.2.1 i = (ms i).outputs d (tailPoint (ss.get i).windowLength result.1)

/-- Physical tensor values recover all port reports without a pointer. -/
private theorem port_reports_true (placement : PortPlacement g view) (x : PortInput g)
    (draws : ParameterDraws g) {shape : NativeShape} (data : O.Data)
    (binary : placement.Binary data) :
    ∀ result : HostOutput shape (schedule placement).shapes,
      PortClaimsHold view data (portTensors placement x draws 0 result) →
      ReportsAt ((schedule placement).members (x, draws) 0) data result := by
  let report (ss : List MemberShape) (ms : HostedMembers O ss) : Prop :=
    ∀ result : HostOutput shape ss,
      PortClaimsHold view data (portTensors placement x draws 0 result) →
      ReportsAt ms data result
  refine scheduled_members (schedule placement) (x, draws) 0 report ?_
  intro result holds i
  exact (port_claims_hold_iff placement x draws shape [] data binary result).mp holds i
    (Nat.zero_le _)

private theorem live_reports_true (placement : PortPlacement g view) (x : PortInput g)
    (draws : ParameterDraws g) {shape : NativeShape} (record : HostedClaim O)
    (data : O.Data) (binary : placement.Binary data) :
    let windows := record.shape :: (schedule placement).shapes
    let ms : HostedMembers O windows :=
      Fin.cases (motive := fun i => HostedMember O (windows.get i)) record.member
        ((schedule placement).members (x, draws) 1)
    ∀ result : HostOutput shape windows,
      PortClaimsHold view data (portTensors placement x draws 1 result) →
      ∀ i, 1 ≤ i.val → result.2.2.2.1 i =
        (ms i).outputs data (tailPoint (windows.get i).windowLength result.1) := by
  let claims := portMemberClaims (O := O) g (pointerReads g) placement.tables x draws 1
  let report (ss : List MemberShape) (ports : HostedMembers O ss) : Prop :=
    let windows := record.shape :: ss
    let ms : HostedMembers O windows :=
      Fin.cases (motive := fun i => HostedMember O (windows.get i)) record.member ports
    ∀ result : HostOutput shape windows,
      PortClaimsHold view data (portTensors placement x draws 1 result) →
      ∀ i, 1 ≤ i.val → result.2.2.2.1 i =
        (ms i).outputs data (tailPoint (windows.get i).windowLength result.1)
  refine scheduled_members (schedule placement) (x, draws) 1 report ?_
  change report (claimShapes claims) (claimMembers claims)
  have cons : claimMembers (record :: claims) =
      Fin.cases (motive := fun i => HostedMember O ((record.shape :: claimShapes claims).get i))
        record.member (claimMembers claims) := by
    funext i
    cases i using Fin.cases <;> rfl
  unfold report
  intro windows members result holds i hi
  have valid := (port_claims_hold_iff placement x draws shape [record] data binary result).mp
    holds i hi
  change _ = (claimMembers (record :: claims) i).outputs _ _ at valid
  rw [cons] at valid
  exact valid

/-- Claims verified by the reduction after the bytecode host. -/
def BytecodeReports {native : NativeConfiguration admitted} {occ : Occupancy}
    (table : TableView admitted O) (output : ConfiguredOutput admitted native occ)
    (trace : BitTable admitted) (data : O.Data)
    (integer ports : List (TensorClaim table)) : Prop :=
  (output, trace) ∈ configuredOutputLanguage admitted native occ ∧
    PortClaimsHold table data integer ∧ PortClaimsHold table data ports

private theorem hosted_valid (s : BytecodeSchedule O) (x : s.batch.Input)
    (d : O.Data) (tr : OracleTranscript s.batch.protocolSpec) :
    let b := s.batch
    let out := ((b.run x).eval d tr).2.1
    (b.addressOutput out, b.trace d) ∈
        configuredOutputLanguage b.admitted b.bytecode b.occupancy →
    (∀ i, out.2.2.2.2.2.2.1 i = ((b.members out.1 out.2.2.1) i).outputs d
      (tailPoint (b.shapes.get i).windowLength out.2.2.2.1)) →
    ((b.run x).eval d tr).2 ∈ b.outputLanguage := by
  intro b out native reports
  obtain ⟨data, input, ports, noneDef⟩ := bytecode_keeps s x d tr
  change (out, ((b.run x).eval d tr).2.2) ∈ b.outputLanguage
  rw [data]
  refine ⟨native, ports.trans (congrArg BytecodeBatch.Input.ports input.symm), ?_, reports, ?_⟩
  · funext i
    have zero : i = (⟨0, Nat.zero_lt_one⟩ : Fin 1) := @Subsingleton.elim (Fin 1) _ _ _
    subst i
    exact native.1
  · rw [noDeferred s x]
    exact noneDef

private theorem empty_ok (host : PortsOnlyHost O) (x : host.batch.Input)
    (params : ParameterOutput host.schedule.geometry) (d : O.Data)
    (result : HostOutput host.batch.shape host.batch.shapes)
    (ok : ReportsAt (host.schedule.members params) d result) :
    ReportsAt (host.batch.members x params) d result := ok

private theorem live_ok (host : BytecodeHost O) (x : host.batch.Input)
    (params : ParameterOutput host.schedule.geometry) (d : O.Data)
    (result : HostOutput host.batch.shape host.batch.shapes)
    (first : result.2.2.2.1 ⟨0, Nat.zero_lt_succ _⟩ =
      (host.batch.members x params ⟨0, Nat.zero_lt_succ _⟩).outputs d
      (tailPoint (host.batch.shapes.get ⟨0, Nat.zero_lt_succ _⟩).windowLength result.1))
    (ok :
      let ms : HostedMembers O host.shapes :=
        Fin.cases (motive := fun i => HostedMember O (host.shapes.get i))
          (recordMember host.view host.certificate host.weights
            (prefixHead wordBits x.native.base.points.x) x.native.base.points.r₃ host.draws)
          (host.schedule.members params 1)
      ∀ i, 1 ≤ i.val → result.2.2.2.1 i = (ms i).outputs d
        (tailPoint (host.shapes.get i).windowLength result.1)) :
    ReportsAt (host.batch.members x params) d result := by
  intro i
  cases i using Fin.cases with
  | zero => exact first
  | succ i => exact ok i.succ (Nat.zero_lt_succ _)

private theorem hosted_sound_post (s : BytecodeSchedule O) (x : s.batch.Input)
    (d : O.Data) (post : s.batch.Output → O.Data → Prop)
    (valid : ∀ out : s.batch.Output, out.2.2.1.1 = x.ports → post out d →
      (s.batch.addressOutput out, s.batch.trace d) ∈
        configuredOutputLanguage s.batch.admitted s.batch.bytecode s.batch.occupancy ∧
      ReportsAt (s.batch.members out.1 out.2.2.1) d out.2.2.2) :
    SoundAt s.batch.roundError ((x, d) ∈ s.batch.inputLanguage)
      (Valid (s.batch.run x) d post) := by
  refine (soundAt_of_verifier (bytecode_host_round_by_round_sound s) x d).mono id ?_
  intro tr h
  obtain ⟨data, _, ports, _⟩ := bytecode_keeps s x d tr
  have ok := h.2
  rw [data] at ok
  obtain ⟨native, ms⟩ := valid _ ports ok
  exact ⟨h.1, hosted_valid s x d tr native ms⟩

set_option maxRecDepth 4096 in
set_option maxHeartbeats 380000 in
/-- Without a pointer member, the port reports begin at the first member. -/
theorem bytecode_empty_sound {native : NativeConfiguration admitted}
    (plain : native.configuration = { Bytecode.Configuration.rv64i with
      m := native.configuration.m, zicclsm := native.configuration.zicclsm })
    (trace : O.Data → BitTable admitted) (placement : PortPlacement g view)
    (on : (schedule placement).occupied = true → native.configuration.zicclsm = true)
    (d : O.Data) (binary : placement.Binary d) :
    let host : PortsOnlyHost O :=
      ⟨admitted, native, plain, admitted.dims.bytecode.1, trace, schedule placement,
        congrArg PortGeometry.logCycles placement.dimensions, placement.ram, on⟩
    ∀ x : host.batch.Input, SoundAt host.batch.roundError ((x, d) ∈ host.batch.inputLanguage)
      (Valid (host.batch.run x) d fun out data =>
        BytecodeReports view (host.batch.addressOutput out) (trace data) data []
          (portTensors placement x.ports out.2.2.1.2 0
            (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2)) := by
  intro host x
  let s := BytecodeSchedule.portsOnly host
  refine hosted_sound_post s x d _ ?_
  rintro ⟨upstream, γ, ⟨params, late⟩, result⟩ ports valid
  refine ⟨valid.1, ?_⟩
  have fixed : params = x.ports := ports
  have reports := valid.2.2
  rw [← fixed] at reports
  have h := port_reports_true placement params late (shape := host.batch.shape)
    d binary result reports
  exact empty_ok host upstream (params, late) d result h

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1000000 in
/-- The pointer and port reports verify the live schedule on the same sheets. -/
theorem bytecode_live_sound (bridge : BridgeView O)
    (placement : PortPlacement g (committedTable bridge))
    (load : g.occupied .load = bridge.straddleLoad)
    (store : g.occupied .store = bridge.straddleStore)
    (certificate : PointerCertificateView bridge)
    (weights : Fin bridge.sourceCount → Fin (2 ^ bridge.logRecords) → Fin (2 ^ wordBits) → F128)
    (draws : Fin (pointerDrawCount bridge certificate) → F128)
    (advice : List (TensorClaim (committedTable bridge))) (d : O.Data) :
    let host : BytecodeHost O :=
      ⟨bridge, bridge.admitted.dims.bytecode.1, certificate, weights, draws,
        schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
        placement.ram, load, store⟩
    ∀ x : host.batch.Input, SoundAt host.batch.roundError ((x, d) ∈ host.batch.inputLanguage)
      (Valid (host.batch.run x) d fun out data =>
        BytecodeReports (committedTable bridge) (host.batch.addressOutput out) (bridge.trace data)
          data (List.ofFn (host.finish out) ++ advice)
          (portTensors placement x.ports out.2.2.1.2 1
            (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2)) := by
  intro host x
  let s := BytecodeSchedule.live host
  refine hosted_sound_post s x d _ ?_
  rintro ⟨upstream, γ, ⟨params, late⟩, result⟩ ports valid
  let out : host.batch.Output := ⟨upstream, γ, ⟨params, late⟩, result⟩
  refine ⟨valid.1, ?_⟩
  refine live_ok host upstream (params, late) d result ?_ ?_
  · exact (bytecode_pointer_claims_iff host out d).mp fun j =>
      valid.2.1 _ (List.mem_append_left _ (List.mem_ofFn.mpr ⟨j, rfl⟩))
  · have binary : placement.Binary d := by
      intro cycle column
      simp only [committedTable]
      split <;> simp
    let record : HostedClaim O := ⟨_, recordMember bridge certificate weights
      (prefixHead wordBits out.1.native.base.points.x) out.1.native.base.points.r₃ draws, 0⟩
    have fixed : params = x.ports := ports
    have reports := valid.2.2
    rw [← fixed] at reports
    exact live_reports_true placement params late (shape := host.batch.shape)
      record d binary result reports

open Ledger

/-- Compose either host with a reduction that proves the required reports on
those same physical tables, at the original upstream statement. -/
theorem bytecode_step (s : Spec.Shape) (sched : BytecodeSchedule O) (x : sched.batch.Input)
    (d : O.Data) {P : Prop} {rest : sched.batch.Output → Batches O}
    {post : sched.batch.Output → O.Data → Prop}
    (charge : sched.batch.roundError = bridgeCharge s ∘ PhaseMap.hosted .memoryBytecode
      (2 + sched.batch.schedule.occupied.toNat))
    (sound : SoundAt sched.batch.roundError ((x,d) ∈ sched.batch.inputLanguage)
      (Valid (sched.batch.run x) d post))
    (tail : ∀ out, out.1 = x → (rest out).Proves s d (post out d ∧ P)) :
    (Batches.applyBatch sched.batch.run x (PhaseMap.hosted .memoryBytecode
      (2 + sched.batch.schedule.occupied.toNat)) rest).Proves s d
      ((x,d) ∈ sched.batch.inputLanguage ∧ P) := by
  apply Batches.Proves.and
  · refine Batches.proves_step (M := fun tr =>
      let r := ((sched.batch.run x).eval d tr).2
      post r.1 r.2) ?_ ?_
    · rw [charge] at sound
      exact sound
    intro tr
    obtain ⟨data, saved, _⟩ := bytecode_keeps sched x d tr
    dsimp only
    rw [data]
    exact (tail _ saved).mono And.left
  · refine Batches.proves_step (M := fun _ => P) (SoundAt.direct fun _ h => h.2) ?_
    intro tr
    obtain ⟨data, saved, _⟩ := bytecode_keeps sched x d tr
    dsimp only
    rw [data]
    exact (tail _ saved).mono And.right

end BinaryJoltQed.Piop.Composition.Configured
end

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Verifier.Transcript Integer.Bridge Reduce.Ports
  Reduce.Cycles Memory Ledger Hosted

variable {s : Spec.Shape} {inst : Spec.Instance s} {O : OracleBundle}
  {a : Verifier.Admitted} {v : TableView a O} {g : PortGeometry} {P : Prop}

private theorem bytecode_dims (inst : Spec.Instance s) (geom : FinalGeometry s v) :
    0 < s.logKRam.toNat ∧ a.logKBytecode = s.logKBytecode := by
  have layout := (Spec.shapeLayout inst).2.1.2.2
  exact ⟨(header_ram_pos inst).trans_eq layout.1,
    (congrArg Protocol.Tables.logKBytecode geom.widths).trans layout.2⟩

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
/-- A schedule without M records authenticates the bytecode, every port
parameter identity and any fixed consequence of the last reduction. -/
theorem empty_bytecode_suffix (scope : s.configuration.InScope = true)
    (native : Bytecode.NativeConfiguration a) (rows : NativeRows inst native)
    (trace : O.Data → BitTable a) (placement : PortPlacement g v)
    (on : (schedule placement).occupied = true → native.configuration.zicclsm = true)
    (opening : LastOpening v) (claims : MemoryClaims native placement) (d : O.Data)
    (geom : FinalGeometry s v) (ok : AccessCorrect opening) (binary : placement.Binary d)
    (tableRows : (fun j => sheetZero (v.traceRow d j)) = fieldTable (trace d))
    (geometry : g = headerPorts s) (empty : s.placement.integer = none)
    (recover : ∀ (out : Bytecode.ConfiguredOutput a native ⟨false, (schedule placement).occupied⟩)
      (tensors : List (TensorClaim v)),
      out.points = (claims.bytecode ⟨false, (schedule placement).occupied⟩).base.points →
      Reduced claims out none [] tensors opening d → P) :
    (emptyBytecode scope native rows trace placement on opening claims).Proves s d
      ((claims.bytecode ⟨false, (schedule placement).occupied⟩, trace d) ∈
        Bytecode.configuredInputLanguage a native ⟨false, (schedule placement).occupied⟩ ∧
       (claims.ports, d) ∈ (schedule placement).inputLanguage ∧ P) := by
  unfold emptyBytecode
  extract_lets host input
  obtain ⟨hr, bits⟩ := bytecode_dims inst geom
  have degrees := bytecode_degrees host.batch hr bits []
    (show host.batch.shapes = [] ++ plannedPorts (headerPorts s) by
      rw [← geometry, ← port_windows_eq placement]
      rfl)
    (by simp [ScheduleInputs.ofShape, empty])
  let rest := fun out : host.batch.Output =>
    let tensors := portTensors placement claims.ports out.2.2.1.2 0
      (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
    claims.reduction (host.batch.addressOutput out) none [] tensors opening
  have sound := bytecode_empty_sound (native := native) (configured_of_scope rows scope)
    trace placement on d binary input
  refine (bytecode_step s (.portsOnly host) input d (P := P) (rest := rest)
    (bytecode_charge host.batch geometry degrees) sound ?_).mono fun h =>
      ⟨h.1.1, h.1.2.2, h.2⟩
  intro out saved
  have points : (host.batch.addressOutput out).points =
      (claims.bytecode host.occupancy).base.points :=
    congrArg (fun x : host.batch.Input => x.native.base.points) saved
  let tensors := portTensors placement claims.ports out.2.2.1.2 0
    (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
  refine (proves_reduction geom claims (host.batch.addressOutput out) none []
    tensors ok d).mono fun h => ?_
  exact ⟨⟨h.bytecode tableRows points, h.integerClaims, h.portClaims⟩,
    recover _ _ points h⟩

private theorem bridge_columns_sound (view : BridgeView O) (stage : StageInput view.admitted)
    (d : O.Data) (c : AddedColumnClaim 256)
    (claim : c.value = ∑ j, Protocol.eq (pointOf stage.r₃) (Protocol.bits j) *
        ∑ y, c.columnWeight y * sheetZero ((committedTable view).traceRow d j) y) :
    termsSum ((committedTable view).traceRow d) (addedClaimTerms stage ![c] ![1]) = c.value := by
  have unit : Pi.single (0 : Fin 1) (1 : F128) = ![1] := by
    funext i
    rw [Fin.eq_zero i]
    simp
  have sum := added_sum stage ((committedTable view).traceRow d) ![c] 0
  rw [unit] at sum
  refine sum.trans (Eq.trans ?_ claim.symm)
  refine Finset.sum_congr rfl fun j _ => congrArg (_ * ·) ?_
  refine Finset.sum_congr rfl fun y _ => congrArg (_ * ·) ?_
  have first (row : Fin 256 → F128) (column : Fin 256) :
      row column = sheetZero row column := by
    simp only [sheetZero, dite_eq_left column.isLt]
  exact first _ y

private theorem bridge_held (view : BridgeView O)
    (placement : PortPlacement g (committedTable view))
    (claims : MemoryClaims view.bytecode placement) {occ : Bytecode.Occupancy}
    (out : Bytecode.ConfiguredOutput view.admitted view.bytecode occ)
    {bridge integer ports opening d} (red : Reduced claims out bridge integer ports opening d)
    (bitPoint : Fin wordBits → F128) {n : ℕ} (reads : Fin n → BridgeRead)
    (coefficients values : Fin n → F128) (plan : ReadPlanMatches view reads)
    (same : bridge = bridgeColumnClaim reads bitPoint coefficients values) :
    columnValue coefficients values =
      ∑ i, coefficients i * readValue view d bitPoint claims.router.cycle (reads i) := by
  let stage := claims.nativeInput out
  have cycle : pointOf stage.r₃ = claims.router.cycle := by
    funext j
    change (Vector.ofFn claims.router.cycle)[j] = _
    simp
  have col := bridge_column_claim_iff view stage bitPoint reads coefficients values d plan
  rw [cycle, ← same] at col
  apply col.mp
  intro c hc
  refine bridge_columns_sound view stage d c ?_
  rw [cycle]
  apply red.columns
  exact List.mem_append_left _ (List.mem_append_right _ (Option.mem_toList.mpr hc))

set_option maxRecDepth 4096 in
set_option maxHeartbeats 1200000 in
/-- With a live integer host, the pointer tensors and added column authenticate
the pending record preparation independently of the advice tensors. -/
theorem live_bytecode_suffix (inst : Spec.Instance s) (view : BridgeView O)
    (placement : PortPlacement g (committedTable view))
    (load : g.occupied .load = view.straddleLoad)
    (store : g.occupied .store = view.straddleStore)
    (certificate : PointerCertificateView view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    {n : ℕ} (reads : Fin n → BridgeRead)
    (prepared : RecordPreparationInput view.sourceCount n ×
      RecordPreparation view certificate n)
    (claims : MemoryClaims view.bytecode placement) (d : O.Data)
    (opening : LastOpening (committedTable view)) (advice : List (TensorClaim (committedTable view)))
    (geom : FinalGeometry s (committedTable view)) (ok : AccessCorrect opening)
    (tableRows : (fun j => sheetZero ((committedTable view).traceRow d j)) =
      fieldTable (view.trace d))
    (geometry : g = headerPorts s) (plan : ReadPlanMatches view reads)
    (degrees : [List.ofFn (recordShape view certificate).degrees] =
      (ScheduleInputs.ofShape s).bridge.toList.map BridgePlan.degrees) :
    let host : BytecodeHost O :=
      ⟨view, view.admitted.dims.bytecode.1, certificate, weights, prepared.2.pointerDraws,
        schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
        placement.ram, load, store⟩
    let projected := host.projectInput (claims.bytecode host.occupancy) claims.ports reads prepared
    (∀ (out : Bytecode.ConfiguredOutput view.admitted view.bytecode host.occupancy)
      (pointers tensors : List (TensorClaim (committedTable view))),
      out.points = (claims.bytecode host.occupancy).base.points →
      Reduced claims out projected.2 (pointers ++ advice) tensors opening d → P) →
    (Batches.applyBatch host.batch.run projected.1
      (PhaseMap.hosted .memoryBytecode (2 + host.schedule.occupied.toNat)) fun out =>
        let tensors := portTensors placement claims.ports out.2.2.1.2 1
          (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
        let integer := List.ofFn (host.finish out) ++ advice
        claims.reduction (host.batch.addressOutput out) projected.2 integer tensors opening
    ).Proves s d
      ((claims.bytecode host.occupancy, view.trace d) ∈
        Bytecode.configuredInputLanguage view.admitted view.bytecode host.occupancy ∧
       (claims.ports, d) ∈ (schedule placement).inputLanguage ∧
       (prepared, d) ∈ recordPreparationOutputLanguage view certificate weights
         (prefixHead wordBits claims.router.slot) claims.router.cycle reads ∧ P) := by
  intro host projected recover
  obtain ⟨hr, bits⟩ := bytecode_dims inst geom
  have merged := bytecode_degrees host.batch hr bits [recordShape view certificate]
    (show host.batch.shapes = [recordShape view certificate] ++ plannedPorts (headerPorts s) by
      rw [← geometry, ← port_windows_eq placement]
      rfl) degrees
  let extra := columnValue prepared.2.readCoefficients prepared.1.reads =
      ∑ i, prepared.2.readCoefficients i *
        readValue view d (prefixHead wordBits claims.router.slot) claims.router.cycle (reads i)
  let rest := fun out : host.batch.Output =>
    let tensors := portTensors placement claims.ports out.2.2.1.2 1
      (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
    claims.reduction (host.batch.addressOutput out) projected.2
      (List.ofFn (host.finish out) ++ advice) tensors opening
  have sound := bytecode_live_sound view placement load store certificate weights
    prepared.2.pointerDraws advice d projected.1
  refine (bytecode_step s (.live host) projected.1 d (P := extra ∧ P) (rest := rest)
    (bytecode_charge host.batch geometry merged) sound ?_).mono fun h =>
    ⟨h.1.1, h.1.2.2, ⟨h.1.2.1, h.2.1⟩, h.2.2⟩
  intro out saved
  have points : (host.batch.addressOutput out).points =
      (claims.bytecode host.occupancy).base.points :=
    congrArg (fun x : host.batch.Input => x.native.base.points) saved
  let tensors := portTensors placement claims.ports out.2.2.1.2 1
    (shape := host.batch.shape) (shapes := host.batch.shapes) out.2.2.2
  let pointers := List.ofFn (host.finish out)
  refine (proves_reduction geom claims (host.batch.addressOutput out) projected.2
    (pointers ++ advice) tensors ok d).mono fun h => ?_
  exact ⟨⟨h.bytecode tableRows points, h.integerClaims, h.portClaims⟩,
    bridge_held view placement claims _ h (prefixHead wordBits claims.router.slot)
      reads prepared.2.readCoefficients prepared.1.reads plan rfl,
    recover _ pointers tensors points h⟩

end BinaryJoltQed.Piop.Composition.Configured
