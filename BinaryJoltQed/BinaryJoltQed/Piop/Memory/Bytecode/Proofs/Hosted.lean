import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Coefficients
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Host.Mirrors
import BinaryJoltQed.Piop.Hosted.Proofs.Statements
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements

/-!
# The bytecode claim in the shared host

These results relate the configured batch to its native part and state security for the host.

## Main definitions

The statements are in `Statements.lean`.

## Main results

* `bytecode_native_input_iff` and `bytecode_native_terms_agree` give the native identities.
* `hosted_protocol_empty` and `hosted_protocol_spec_without_ports` give the specializations
  with no members and with M members alone.
* `hosted_complete`, `hosted_round_by_round_sound` and `hosted_knowledge_sound` give the
  security properties of the joint batch.
-/

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction CPoly OracleComp
open HostComposition
open scoped ENNReal
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Ports (PortInput ParameterDraws occupiedFamilies portMemberClaims)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- An unrestricted Spartan table evaluates in the catalogue's low-bit-first order. -/
private theorem eval_initial_table {n : ℕ} (table : Fin (2 ^ n) → F128) (x : Fin n → F128) :
    MvPolynomial.eval x (polyRingEquiv (Spartan.restrictTable table [] n (Nat.zero_add n))) =
      EvalContext.mleAt x table := by
  rw [Spartan.restrictTable_eq_MLE, coe_polyRingEquiv, CMvPolynomial.fromCMvPolynomial_MLE]
  simp only [Spartan.columnPoint_nil, CompPoly.CMlPolynomialEval.eval_ofFn_boolean]
  rw [MvPolynomial.MLE_eval, EvalContext.mleAt,
    ← Equiv.sum_comp finFunctionFinEquiv (fun k => Protocol.eq x (bits k) * table k)]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have hBits : (bits (finFunctionFinEquiv vertex) : Fin n → F128) =
      fun i => ((vertex i : ℕ) : F128) := funext (Exec.bits_finFunctionFinEquiv vertex)
  rw [hBits, ← eq_eq_eqTilde]
  exact congrArg (· * table (finFunctionFinEquiv vertex))
    (Finset.prod_congr rfl fun _ _ => by ring)

/-- Evaluate the six products before the host applies its joint batching weight. -/
private theorem eval_native {admitted : Admitted} {bundle : OracleBundle}
    (trace : bundle.Data → BitTable admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) (data : bundle.Data)
    (x : Fin admitted.logKBytecode → F128) :
    MvPolynomial.eval x ((bytecodeNative (bundle := bundle) trace native occupancy points
      coefficients).summand (0 : Fin 1) data) =
      ∑ term,
        let pair :=
          configuredFactors admitted native occupancy points coefficients 1 (trace data) term
        EvalContext.mleAt x pair.1 * EvalContext.mleAt x pair.2 := by
  change MvPolynomial.eval x (polyRingEquiv (productPolynomial admitted
    (configuredFactors admitted native occupancy points coefficients 1 (trace data))
    (initialCoordinates admitted))) = _
  simp only [productPolynomial, initialCoordinates, map_sum, _root_.map_mul, eval_initial_table]

/-- Summing the native polynomial over Boolean vertices enumerates the configured rows. -/
private theorem row_sum_eq_cube {admitted : Admitted} {bundle : OracleBundle}
    (trace : bundle.Data → BitTable admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (record : ConfiguredInput admitted native occupancy)
    (data : bundle.Data) (coefficients : Fin (17 + addedDraws native occupancy) → F128) :
    configuredRowSum native occupancy record (trace data) coefficients =
      Hosted.cubeSum ((bytecodeNative (bundle := bundle) trace native occupancy record.base.points
        coefficients).summand (0 : Fin 1) data) := by
  unfold configuredRowSum
  rw [Hosted.cubeSum, ← Equiv.sum_comp finFunctionFinEquiv]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have hGrid : (![0, 1] : Fin 2 → F128) ∘ vertex = bits (finFunctionFinEquiv vertex) := by
    funext i
    rw [Function.comp_apply, Exec.bits_finFunctionFinEquiv]
    generalize vertex i = b
    fin_cases b <;> simp
  erw [eval_native, hGrid]
  simp [EvalContext.mleAt, eq_bits]

/-- The native sum identity for every draw is the configured identity. -/
theorem bytecode_native_input_iff : BytecodeNativeInputIff := by
  intro admitted bundle trace native occupancy record data
  refine forall_congr' fun coefficients => ?_
  rw [← row_sum_eq_cube]
  rfl

/-- The native terminal term at the true address claim is the summand at the native point. -/
theorem bytecode_native_terms_agree : BytecodeNativeTermsAgree := by
  intro admitted bundle trace native occupancy points coefficients data x claim
  change Fin admitted.logKBytecode → F128 at x
  change configuredTerminalValue admitted native occupancy coefficients 1
    (configuredAddressClaimAt admitted native occupancy points coefficients x (trace data)) x =
    MvPolynomial.eval x ((bytecodeNative (bundle := bundle) trace native occupancy points
      coefficients).summand (0 : Fin 1) data)
  have hFinal (a : F128) :
      EvalContext.mleAt x (fun k => a * eqFinalOf native.pub (bits k)) =
        a * eqFinalOf native.pub x := by
    unfold eqFinalOf
    cases native.pub.finalRow with
    | none => simp [EvalContext.mleAt]
    | some f =>
      dsimp only
      rw [EvalContext.mleAt, Finset.sum_eq_single f]
      · rw [eq_bits, ite_eq_left rfl, mul_one, mul_comm]
      · intro k _ hne
        rw [eq_bits, ite_eq_right hne, mul_zero, mul_zero]
      · simp
  have hLanes : EvalContext.mleAt x (configuredLaneSumTable admitted native) =
      ∑ y, EvalContext.mleAt x (configuredColumnTable admitted native
        (variantLane native.configuration y)) := by
    simp only [EvalContext.mleAt, configuredLaneSumTable, Finset.mul_sum]
    exact Finset.sum_comm
  erw [eval_native, Fintype.sum_option]
  simp only [configuredTerminalValue, terminalValueOf, configuredAddressClaimAt,
    configuredFactors, one_mul, hFinal, hLanes]
  exact add_comm _ _

/-- With no members the batch is the configured protocol. -/
theorem hosted_protocol_empty : HostedProtocolEmpty := by
  intro admitted native occupancy
  rfl

/-- A dummy input suffices to read the public schedule, which is independent of the claims. -/
private def zeroPorts (geometry : Reduce.Ports.PortGeometry) : PortInput geometry :=
  ⟨⟨0, 0, 0, 0, 0⟩, none, fun family =>
    ⟨⟨0, 0, 0, 0, 0, by cases family; exact (); exact ⟨0, 0⟩⟩, ⟨0, 0, 0⟩, 0, 0, 0, 0⟩⟩

/-- With M members alone, joint batching immediately follows the bytecode draw. -/
theorem hosted_protocol_spec_without_ports : HostedProtocolSpecWithoutPorts := by
  intro admitted native occupancy members hEmpty
  have hSchedule := members.schedule 0 (zeroPorts members.geometry) 0
  simp only [orderedClaims, portMemberClaims, hEmpty, List.flatMap_nil, List.map_nil, List.append_nil,
    List.map_ofFn, Function.comp_def] at hSchedule
  have hShapes : members.records.map (fun member => member.1) = members.first :: members.rest := by
    rw [← List.ofFn_get members.records, List.map_ofFn]
    exact hSchedule
  dsimp only [hostedProtocolSpec]
  rw [hEmpty, hShapes]
  rfl

/-- Indexing a list along its public schedule preserves exactly the individual sum claims. -/
private theorem indexed_claims_iff {bundle : OracleBundle} (data : bundle.Data)
    (cs : List (BytecodeMember bundle × F128)) {shapes : List Hosted.MemberShape}
    (hs : cs.map (fun c => c.1.1) = shapes) :
    let prepared : PreparedClaims bundle shapes := hs ▸ indexClaims cs
    (∀ i, prepared.2 i = Hosted.cubeSum ((prepared.1 i).summand data)) ↔
      ∀ c ∈ cs, c.2 = Hosted.cubeSum (c.1.2.summand data) := by
  subst shapes
  dsimp only
  induction cs with
  | nil => exact ⟨fun _ _ h => (List.not_mem_nil h).elim, fun _ i => Fin.elim0 i⟩
  | cons c cs ih =>
    rw [List.forall_mem_cons, ← ih]
    constructor
    · intro h
      exact ⟨h ⟨0, Nat.succ_pos _⟩, fun i => h i.succ⟩
    · rintro ⟨hc, ht⟩ i
      exact Fin.cases hc ht i

section Joint

variable {admitted : Admitted} {native : NativeConfiguration admitted} {occ : Occupancy}
  (m : BytecodeMembers admitted) (record : ConfiguredInput admitted native occ)
  (γ : Fin (17 + addedDraws native occ) → F128) (targets : Fin m.records.length → F128)
  (ports : PortInput m.geometry) (draws : ParameterDraws m.geometry) (data : m.bundle.Data)

/-- The early M targets are independent of both parameter draws. -/
private def RecordsHold : Prop :=
  ∀ i, targets i = Hosted.cubeSum ((m.records.get i).2.summand data)

/-- The obligations carried from the bytecode and record inputs into the port phase. -/
private def EarlyClaims : Prop :=
  configuredInputClaim admitted native occ record γ =
      configuredRowSum native occ record (m.trace data) γ ∧
    RecordsHold m targets data ∧
    BytecodeMirrorsVanish admitted (m.trace data) record.base.points.r₃

/-- The port claims specialized to the late draw. -/
private def PortsHold : Prop :=
  ((ports, draws), data) ∈ Reduce.Ports.parameterOutputLanguage
    (O := m.bundle) m.geometry m.reads m.view

/-- The claims and summands indexed together by the public schedule. -/
private theorem prepared_iff :
    (∀ i, (m.prepare targets ports draws).2 i =
      Hosted.cubeSum (((m.prepare targets ports draws).1 i).summand data)) ↔
      RecordsHold m targets data ∧ PortsHold m ports draws data := by
  refine (indexed_claims_iff (bundle := m.bundle) data _ (m.schedule targets ports draws)).trans ?_
  simp only [orderedClaims, List.forall_mem_append, List.mem_ofFn, forall_exists_index]
  refine and_congr ?_ ?_
  · exact ⟨fun h i => h _ i rfl, fun h _ i he => he ▸ h i⟩
  · simp only [PortsHold, Reduce.Ports.parameterOutputLanguage, Set.mem_setOf_eq,
      List.forall_mem_map, portMemberClaims, List.forall_mem_flatMap, Reduce.Ports.hostedClaim]

/-- The native part of this instance of the joint protocol. -/
private noncomputable abbrev part :=
  bytecodeNative (bundle := m.bundle) m.trace native occ record.base.points γ

/-- The vector supplied to the host after the two draws. -/
private noncomputable abbrev sums :=
  bytecodeHostClaims record γ (m.prepare targets ports draws).2

/-- The host input splits into the one configured identity, M targets and port claims. -/
private theorem host_input_iff :
    (sums m record γ targets ports draws, data) ∈ Hosted.hostInputLanguage
        (part m record γ) (m.prepare targets ports draws).1 ↔
      configuredInputClaim admitted native occ record γ =
        configuredRowSum native occ record (m.trace data) γ ∧
      RecordsHold m targets data ∧ PortsHold m ports draws data := by
  rw [← prepared_iff, row_sum_eq_cube (bundle := m.bundle)]
  let cs := m.prepare targets ports draws
  change ((∀ i : Fin 1, Fin.append (fun _ : Fin 1 => configuredInputClaim admitted native occ
      record γ) cs.2 (Fin.castAdd _ i) = Hosted.cubeSum ((part m record γ).summand i data)) ∧
    ∀ i, Fin.append (fun _ : Fin 1 => configuredInputClaim admitted native occ record γ)
      cs.2 (Fin.natAdd 1 i) = Hosted.cubeSum ((cs.1 i).summand data)) ↔ _
  simp only [Fin.append_left, Fin.append_right, Fin.forall_fin_one]
  rfl

/-- The joint host followed by the deterministic projection of the native report. -/
private noncomputable def jointStage :
    Stage m.bundle (HostedOutput native occ (some m)) (jointProtocolSpec m) :=
  (Hosted.hostProtocol (part m record γ) (m.prepare targets ports draws).1
    (sums m record γ targets ports draws)).bind fun result =>
    .finish (OracleMap.id _) (pure (hostedNativeOutput record γ (m.first :: m.rest) result,
      targets, ports, draws, result))

/-- A true host output and vanishing mirrors at the native point give the hosted output. -/
private theorem project_output
    (result : Hosted.HostOutput (bytecodeShape admitted) (m.first :: m.rest))
    (hout : (result, data) ∈ Hosted.hostOutputLanguage (part m record γ)
      (m.prepare targets ports draws).1)
    (hmir : BytecodeMirrorsVanishAt admitted (m.trace data) record.base.points.r₃
      (Hosted.tailPoint admitted.logKBytecode result.1)) :
    ((hostedNativeOutput record γ (m.first :: m.rest) result, targets, ports, draws, result),
      data) ∈ hostedOutputLanguage native occ m :=
  ⟨rfl, rfl, ⟨congrFun hout.1 (0 : Fin 1), hmir⟩, hout⟩

/-- With honest inputs the host returns the true endpoints and preserves the oracle assignment. -/
private theorem joint_complete (hterms : HostedMemberTermsAgree native occ m)
    (hcount : Hosted.deferralCount (m.first :: m.rest) ≤ 1)
    (hearly : EarlyClaims m record γ targets data) (hports : PortsHold m ports draws data) :
    HonestAt (jointStage m record γ targets ports draws) data
      (fun out d => (out, d) ∈ hostedOutputLanguage native occ m) := by
  have hin := (host_input_iff m record γ targets ports draws data).mpr
    ⟨hearly.1, hearly.2.1, hports⟩
  have hhost := perfect_of_complete (Hosted.host_complete (part m record γ)
    (m.prepare targets ports draws).1
    ⟨bytecode_native_terms_agree admitted m.bundle m.trace native occ record.base.points γ,
      hterms _ _ _ _ _⟩ hcount)
  unfold jointStage
  refine honest_bind (mid := fun result d => d = data ∧
      (result, d) ∈ Hosted.hostOutputLanguage (part m record γ)
        (m.prepare targets ports draws).1) ?_ ?_
  · intro obs hobs
    obtain ⟨hv, ho⟩ := hhost (_, data) () hin obs hobs
    have he := Choreo.jointRunAux_claim_eq_evalClaim
      (Hosted.hostProtocol (part m record γ) (m.prepare targets ports draws).1
        (sums m record γ targets ports draws)) () data true obs hobs
    exact ⟨hv, (congrArg Prod.snd he).trans (host_data (part m record γ)
      (m.prepare targets ports draws).1 (sums m record γ targets ports draws) data obs.1), ho⟩
  · rintro result d ⟨hd, ho⟩ obs hobs
    subst d
    simp only [Choreo.jointRunAux, mem_support_pure_iff] at hobs
    subst obs
    refine ⟨rfl, project_output m record γ targets ports draws data result ho ?_⟩
    intro c hc
    rw [← eval_mirror, hearly.2.2 c hc, _root_.map_zero]

/-- The actual phase following the bytecode draw, with a possibly empty parameter step. -/
private noncomputable def afterDraw (empty : Bool) :
    Stage m.bundle (HostedOutput native occ (some m))
      (PFunctor.FreeM.append (portPhaseProtocolSpec m.geometry empty) fun _ =>
        jointProtocolSpec m) :=
  (portPhase m.bundle m.geometry empty ports).bind fun
    | (p, z) => jointStage m record γ targets p z

/-- A property of the port script is unchanged by the equality that selects the
empty or occupied protocol specification. -/
private theorem port_script_cast {p q : OracleProtocolSpec}
    (property : ∀ spec, Choreo.OracleScript (PortInput m.geometry) m.bundle
      (Reduce.Ports.ParameterOutput m.geometry) m.bundle spec Unit Unit → Prop)
    (same : p = q)
    (castSpec : Choreo.OracleScript (PortInput m.geometry) m.bundle
      (Reduce.Ports.ParameterOutput m.geometry) m.bundle p Unit Unit =
      Choreo.OracleScript (PortInput m.geometry) m.bundle
        (Reduce.Ports.ParameterOutput m.geometry) m.bundle q Unit Unit)
    (script : Choreo.OracleScript (PortInput m.geometry) m.bundle
      (Reduce.Ports.ParameterOutput m.geometry) m.bundle q Unit Unit)
    (valid : property q script) : property p (castSpec.mpr script) := by
  subst q
  exact valid

/-- The optional draw passes through the port inputs and specializes their universal identities. -/
private theorem phase_complete (empty : Bool)
    (h : (ports, data) ∈ Reduce.Ports.parameterInputLanguage
      (O := m.bundle) m.geometry m.reads m.view) :
    HonestAt (portPhase m.bundle m.geometry empty ports) data
      (fun out d => d = data ∧ PortsHold m out.1 out.2 data) := by
  cases empty
  · simp only [portPhase, portPhaseProtocolSpec, Reduce.Ports.parameterProtocol, id_eq]
    split <;> rename_i occupied
    · apply port_script_cast m (fun _ script => HonestAt (script ports) data
        (fun out d => d = data ∧ PortsHold m out.1 out.2 data)) (if_pos occupied)
      intro obs hobs
      exact (mem_support_pure_iff _ _).mp hobs ▸ ⟨rfl, rfl, h 0⟩
    · apply port_script_cast m (fun _ script => HonestAt (script ports) data
        (fun out d => d = data ∧ PortsHold m out.1 out.2 data)) (if_neg occupied)
      intro obs hobs
      simp only [Choreo.withInputOracles, Choreo.jointRunAux, mem_support_bind_iff,
        Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
      obtain ⟨z, _, _, rfl, rfl⟩ := hobs
      exact ⟨rfl, rfl, h z⟩
  · intro obs hobs
    exact (mem_support_pure_iff _ _).mp hobs ▸ ⟨rfl, rfl, h 0⟩

/-- Strengthening the output condition preserves soundness when the new input condition
follows from the old one. Both verifiers run the same checks. -/
private theorem sound_of_output {bundle : OracleBundle} {Output : Type}
    {spec : OracleProtocolSpec} [Choreo.HasUniformChallenges spec]
    {error : ChallengeNode oracleRoles spec → ℝ≥0∞}
    {script : Stage bundle Output spec} {witness : bundle.Data}
    {before after : Prop} {inner outer : Output → bundle.Data → Prop}
    (sound : SoundAt error before (Valid script witness inner))
    (input : before → after) (output : ∀ result assignment,
      outer result assignment → inner result assignment) :
    SoundAt error after (Valid script witness outer) :=
  sound.mono input fun _ accepted => ⟨accepted.1, output _ _ accepted.2⟩

/-- Soundness of the host with the mirror checks on its native tail. -/
private theorem joint_sound (hterms : HostedMemberTermsAgree native occ m) :
    SoundAt (errors (Hosted.hostRbrError (bytecodeShape admitted) (m.first :: m.rest))
      (q := OracleProtocolSpec.done) (fun _ => 0))
      (EarlyClaims m record γ targets data ∧ PortsHold m ports draws data)
      (Valid (jointStage m record γ targets ports draws) data
        (fun out d => (out, d) ∈ hostedOutputLanguage native occ m)) := by
  let nativePart := part m record γ
  let prepared := (m.prepare targets ports draws).1
  let input := sums m record γ targets ports draws
  let mirrors := fun result : Hosted.HostOutput (bytecodeShape admitted) (m.first :: m.rest) =>
    BytecodeMirrorsVanishAt admitted (m.trace data) record.base.points.r₃
      (Hosted.tailPoint admitted.logKBytecode result.1)
  unfold jointStage
  refine sound_bind (mid := fun result d =>
    (result, d) ∈ Hosted.hostOutputLanguage nativePart prepared ∧ mirrors result) ?_ ?_
  · by_cases hin : (input, data) ∈ Hosted.hostInputLanguage nativePart prepared
    · obtain ⟨hγ, hrecords, hports⟩ :=
        (host_input_iff m record γ targets ports draws data).mp hin
      exact sound_of_output (host_mirrors_sound nativePart prepared input data (m.trace data)
        record.base.points.r₃) (fun hm => ⟨⟨hγ, hrecords, hm⟩, hports⟩) fun _ _ h => h.2
    · have hs := Hosted.host_round_by_round_sound nativePart prepared
        ⟨bytecode_native_terms_agree admitted m.bundle m.trace native occ record.base.points γ,
          hterms _ _ _ _ _⟩
      exact sound_of_output (soundAt_of_verifier hs input data) (fun h => (hin h).elim)
        fun _ _ h => h.1
  · intro tr
    have hdata := host_data nativePart prepared input data tr
    generalize ((Hosted.hostProtocol nativePart prepared input).eval data tr).2 = result at hdata ⊢
    obtain ⟨report, assignment⟩ := result
    dsimp only at hdata
    subst assignment
    refine SoundAt.direct fun _ h => ?_
    have ho : ((hostedNativeOutput record γ (m.first :: m.rest) report, targets, ports,
        draws, report), data) ∈ hostedOutputLanguage native occ m := h.2
    exact ⟨ho.2.2.2, ho.2.2.1.2⟩

/-- Port preparation leaves the shared oracles untouched in either schedule. -/
private theorem phase_data (empty : Bool)
    (tr : OracleTranscript (portPhaseProtocolSpec m.geometry empty)) :
    ((portPhase m.bundle m.geometry empty ports).eval data tr).2.2 = data := by
  cases empty
  · revert tr
    simp only [portPhase, portPhaseProtocolSpec, Reduce.Ports.parameterProtocol, id_eq]
    split <;> rename_i occupied
    · apply port_script_cast m (fun spec script => ∀ tr : OracleTranscript spec,
        ((script ports).eval data tr).2.2 = data) (if_pos occupied)
      intro tr
      rfl
    · apply port_script_cast m (fun spec script => ∀ tr : OracleTranscript spec,
        ((script ports).eval data tr).2.2 = data) (if_neg occupied)
      intro tr
      rfl
  · rfl

/-- An empty schedule needs no port test. Otherwise use the parameter protocol's bound. -/
private theorem phase_sound (empty : Bool) (he : empty = (occupiedFamilies m.geometry).isEmpty) :
    letI := portPhaseUniformChallenges m.geometry empty
    SoundAt (portPhaseError m.geometry empty)
      ((ports, data) ∈ Reduce.Ports.parameterInputLanguage
        (O := m.bundle) m.geometry m.reads m.view)
      (Valid (portPhase m.bundle m.geometry empty ports) data
        fun out d => PortsHold m out.1 out.2 d) := by
  cases empty with
  | false =>
    exact soundAt_of_verifier (Reduce.Ports.parameter_round_by_round_sound
      (O := m.bundle) m.geometry m.reads m.view) ports data
  | true =>
    have hnil := List.isEmpty_iff.mp he.symm
    refine SoundAt.direct fun _ _ _ c hc => ?_
    simp [portMemberClaims, hnil] at hc

/-- The optional parameter draw carries all earlier claims into the joint host. -/
private theorem after_draw_sound (hterms : HostedMemberTermsAgree native occ m)
    (empty : Bool) (he : empty = (occupiedFamilies m.geometry).isEmpty) :
    letI := portPhaseUniformChallenges m.geometry empty
    SoundAt (errors (portPhaseError m.geometry empty)
      (errors (Hosted.hostRbrError (bytecodeShape admitted) (m.first :: m.rest))
        (q := OracleProtocolSpec.done) (fun _ => 0)))
      (EarlyClaims m record γ targets data ∧
        (ports, data) ∈ Reduce.Ports.parameterInputLanguage (O := m.bundle)
          m.geometry m.reads m.view)
      (Valid (afterDraw m record γ targets ports empty) data
        fun out d => (out, d) ∈ hostedOutputLanguage native occ m) := by
  let _ := portPhaseUniformChallenges m.geometry empty
  unfold afterDraw
  refine sound_bind (mid := fun out d => EarlyClaims m record γ targets d ∧
    PortsHold m out.1 out.2 d) ?_ ?_
  · by_cases h : EarlyClaims m record γ targets data
    · exact (phase_sound m ports data empty he).mono (fun hp => ⟨h, hp⟩)
        fun _ hv => ⟨hv.1, hv.2.2⟩
    · refine SoundAt.direct fun tr hv => ?_
      have hm := hv.2.1
      rw [phase_data] at hm
      exact (h hm).elim
  · intro tr
    generalize ((portPhase m.bundle m.geometry empty ports).eval data tr).2 = out
    obtain ⟨⟨p, z⟩, d⟩ := out
    exact joint_sound m record γ targets p z d hterms

/-- The halt check is deterministic. Only the native identity can change at the first draw. -/
private theorem first_draw_sound :
    SoundAt (p := configuredCoefficientProtocolSpec (addedDraws native occ))
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
      (((record, targets, ports), data) ∈ hostedInputLanguage native occ m)
      (fun tr => configuredHaltCheck admitted native = true ∧
        EarlyClaims m record tr.1 targets data ∧
        (ports, data) ∈ Reduce.Ports.parameterInputLanguage (O := m.bundle)
          m.geometry m.reads m.view) := by
  let next := fun γ => configuredHaltCheck admitted native = true ∧
    EarlyClaims m record γ targets data ∧
    (ports, data) ∈ Reduce.Ports.parameterInputLanguage (O := m.bundle)
      m.geometry m.reads m.view
  refine RBRSoundnessTree.toRbrSoundnessUsing _ _ _ _ _ fun _ hn =>
    .oracleChallenge next (fun _ => ?_) fun _ => .done fun h => h
  by_cases hid : ConfiguredReadAddressIdentity admitted native occ record (m.trace data)
  · refine le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ ?_) zero_le
    rintro _ ⟨hh, ⟨_, hr, hm⟩, hp⟩
    exact hn ⟨⟨hh, hid, hm⟩, hr, hp⟩
  · exact le_trans (prEvent_mono _ _ _ fun _ h => h.2.1.1)
      (coefficient_error native occ record (m.trace data) hid)

end Joint

/-- The hosted batch is perfectly complete when at most one member defers. -/
theorem hosted_complete : HostedComplete := by
  intro admitted native occ m hterms hcount oracle
  refine Choreo.oracleReduction_completeness_of_jointRun _ _ _ ?_ oracle
  rintro ⟨⟨record, targets, ports⟩, data⟩ ⟨⟩ ⟨⟨hhalt, hid, hmir⟩, hrecords, hports⟩ obs hobs
  let empty := (occupiedFamilies m.geometry).isEmpty
  have hall (γ) : HonestAt (afterDraw m record γ targets ports empty) data
      (fun out d => (out, d) ∈ hostedOutputLanguage native occ m) := by
    unfold afterDraw
    refine honest_bind (phase_complete m ports data empty hports) ?_
    rintro ⟨p, z⟩ d ⟨hd, hp⟩
    subst d
    exact joint_complete m record γ targets p z data hterms hcount
      ⟨hid γ, hrecords, hmir⟩ hp
  change obs ∈ support ((Choreo.check "final row halts" (decide (configuredHaltCheck admitted
    native = true)) (Choreo.challenge _ (fun γ => afterDraw m record γ targets ports empty)))
      |>.jointRunAux () data true) at hobs
  simp only [Choreo.jointRunAux_check, hhalt, decide_true, Bool.and_true,
    Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at hobs
  obtain ⟨γ, _, o, ho, rfl⟩ := hobs
  exact hall γ o ho

/-- The joint rounds carry the bytecode mirror residuals to the native address. -/
theorem hosted_round_by_round_sound : HostedRoundByRoundSound := by
  intro admitted native occ m hterms
  refine verifier_of_soundAt ?_
  rintro ⟨record, targets, ports⟩ data
  let empty := (occupiedFamilies m.geometry).isEmpty
  let _ := portPhaseUniformChallenges m.geometry empty
  let rest := PFunctor.FreeM.append (portPhaseProtocolSpec m.geometry empty)
    fun _ => jointProtocolSpec m
  let tailError := errors (portPhaseError m.geometry empty)
    (errors (Hosted.hostRbrError (bytecodeShape admitted) (m.first :: m.rest))
      (q := OracleProtocolSpec.done) (fun _ => 0))
  have hfirst := first_draw_sound m record targets ports data
  by_cases hh : configuredHaltCheck admitted native = true
  · refine hfirst.append (q := rest) (f := tailError) ?_
    rintro ⟨γ, ⟨⟩⟩
    refine (after_draw_sound m record γ targets ports data hterms empty rfl).mono
      (fun h => ⟨hh, h⟩) ?_
    intro tr h
    exact ⟨fun _ hm => h.1 _ (List.mem_cons_of_mem _ hm), h.2⟩
  · apply SoundAt.direct
    intro tr h
    have hcheck : decide (configuredHaltCheck admitted native = true) = true :=
      h.1 ⟨"final row halts", decide (configuredHaltCheck admitted native = true)⟩
        (List.mem_cons_self ..)
    exact (hh (of_decide_eq_true hcheck)).elim

/-- The same round errors give knowledge soundness with an empty auxiliary witness. -/
theorem hosted_knowledge_sound : HostedKnowledgeSound := by
  intro admitted native occupancy members hTerms
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (hosted_round_by_round_sound admitted native occupancy members hTerms)

end BinaryJoltQed.Piop.Memory.Bytecode
