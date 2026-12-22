import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LateParameters
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SharedHost
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured

/-!
# Checking the joint address and port host without a preceding record

The earlier cycle points and claims stay fixed. At a given address coefficient
vector only the late parameters range over all draws. A failing host input and
a failing mirror identity use the same host rounds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CheckedPorts

open Interactive Interaction OracleComp PFunctor FreeM Hosted
open scoped ENNReal
open Verifier (Admitted)
open Verifier.Transcript (F128)
open Router.Slots (Checked Errors)
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Reduce.Ports (HostedClaim)
open Reduce.Ports.Epoch1
open Memory.Bytecode (bytecodeShape BytecodeMirrorsVanish BytecodeMirrorsVanishAt
  configuredInputClaim configuredRowSum configuredOutputLanguage configuredHaltCheck
  ConfiguredReadAddressIdentity configuredInputLanguage)
open Memory.Bytecode.HostComposition (Stage Valid SoundAt errors)
open private Router.Slots.Checked.treeOf Router.Slots.Checked.rejected from
  BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

private theorem checked_of_at {O : OracleBundle} {X : Type} {q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges q] {script : Stage O X q} {d : O.Data} {root : Prop}
    {post : X → O.Data → Prop} {err : Errors q}
    (sound : SoundAt err root (Valid script d post)) :
    Checked script d root post err := by
  obtain ⟨F, bound⟩ := sound
  have tree := Router.Slots.Checked.treeOf () F.extendToLanguage
    (StateFunction.BoundedAt.extendToLanguage bound ())
  exact ⟨tree.weaken (fun hn h => hn (F.extendToLanguage.emptyTranscript () h))
    (fun _ h => h)⟩

/-- Once the targets are fixed, protect the native mirror on the very same
rounds if the host equations already hold. -/
private theorem checked_host {a : Admitted} {O : OracleBundle} {ss : List MemberShape}
    (part : NativePart O (bytecodeShape a)) (members : HostedMembers O ss)
    (targets : Fin ((bytecodeShape a).claimCount + ss.length) → F128)
    (trace : O.Data → BitTable a) (r : Fin a.logT → F128) (d : O.Data)
    (sound : (Choreo.oracleVerifier (hostProtocol part members)).rbrSoundness
      (hostInputLanguage part members) (hostOutputLanguage part members)
      (hostRbrError (bytecodeShape a) ss)) :
    Checked (hostProtocol part members targets) d
      ((targets, d) ∈ hostInputLanguage part members ∧ BytecodeMirrorsVanish a (trace d) r)
      (fun u e => (u, e) ∈ hostOutputLanguage part members ∧
        BytecodeMirrorsVanishAt a (trace e) r (tailPoint a.logKBytecode u.1))
      (hostRbrError (bytecodeShape a) ss) := by
  by_cases hin : (targets, d) ∈ hostInputLanguage part members
  · apply checked_of_at
    have mir := Memory.Bytecode.host_mirrors_sound part members targets d (trace d) r
    refine mir.mono (fun hm => ⟨hin, hm⟩) ?_
    intro tr h
    refine ⟨h.1, ?_⟩
    have hm := h.2.2
    change BytecodeMirrorsVanishAt a (trace ((hostProtocol part members targets).eval d tr).2.2)
      r (tailPoint a.logKBytecode ((hostProtocol part members targets).eval d tr).2.1.1) at hm
    rw [Memory.Bytecode.host_data part members targets d tr] at hm
    exact hm
  · rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
    exact Router.Slots.Checked.of_sound (s := hostProtocol part members) (a := targets) (d := d)
      (post := fun u e => (u, e) ∈ hostOutputLanguage part members ∧
        BytecodeMirrorsVanishAt a (trace e) r (tailPoint a.logKBytecode u.1))
      sound (fun h => (hin h).elim) (fun _ h => h.1)

/-- The optional late vector precedes the host's batch vector and scheduled rounds.
The final check introduces no draw. -/
def portErrors (g : Geometry) (a : Admitted) : Errors (portProtocolSpec g (addressShape a) []) :=
  errors (parameterErrors g) (errors (q := OracleProtocolSpec.done)
    (hostRbrError (addressShape a) (crossingShapes g)) (fun _ => 0))

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (s : CycleSource host p) (y : CycleResult host s.links p)
    (claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))
    (coeff : s.AddressCoefficients)

/-- Input to the optional late draw at the current address coefficients. -/
def AtCoefficients (d : o.bundle.Data) : Prop :=
  let record := s.bytecode y claims
  let occ := bytecodeOccupancy p.frame
  (configuredInputClaim a s.native occ record coeff =
      configuredRowSum s.native occ record (s.trace d) coeff ∧
    BytecodeMirrorsVanish a (s.trace d) record.base.points.r₃) ∧
    ∀ z, EqAt (y.ports s.records claims) (placedRows p.frame (p.bit d)) z

/-- Obligations on the returned address and occupied packets. Absence of a
deferred claim is checked by the verifier itself. -/
def Reports (out : s.BytecodeResult []) (e : o.bundle.Data) : Prop :=
  let g := Geometry.ofPlaced p.frame
  let input := y.ports s.records claims
  (out.address, s.trace e) ∈ configuredOutputLanguage a s.native (bytecodeOccupancy p.frame) ∧
    ∀ f, g.ports.occupied f = true →
      out.ports.fields f = fieldOutputs input.shared (parameters g out.ports.draws f)
        (placedRows p.frame (p.bit e) f) (out.ports.point f)

set_option maxHeartbeats 800000 in
/-- The actual empty-prefix port protocol, including the terminal check. The
packet and native claim are projected from the same returned pair.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
theorem checked_ports (d : o.bundle.Data) :
    let g := Geometry.ofPlaced p.frame
    let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
    let input := y.ports s.records claims
    let native := s.addressPart y claims coeff
    let targets := fun _ : Fin (addressShape a).claimCount =>
      configuredInputClaim a s.native (bytecodeOccupancy p.frame) (s.bytecode y claims) coeff
    Checked (portProtocol (O := o.bundle) g view native [] targets input) d
      (AtCoefficients s y claims coeff d)
      (fun r e => Reports s y claims (s.bytecodeResult y claims [] coeff r) e)
      (portErrors g a) := by
  intro g view input native targets
  let record := s.bytecode y claims
  let occ := bytecodeOccupancy p.frame
  let keep := configuredInputClaim a s.native occ record coeff =
      configuredRowSum s.native occ record (s.trace d) coeff ∧
    BytecodeMirrorsVanish a (s.trace d) record.base.points.r₃
  let members := fun z : Draws g => hostMembers (O := o.bundle) g view input z []
  let ts := fun z : Draws g =>
    hostTargets (O := o.bundle) (shape := addressShape a) g view input z [] targets
  let mid := fun (z : Draws g) (e : o.bundle.Data) =>
    (ts z, e) ∈ hostInputLanguage native (members z) ∧
    BytecodeMirrorsVanish a (s.trace e) record.base.points.r₃
  have draw := LateParameters.checked_with (O := o.bundle) (d := d) input (view d) keep mid
    (by
      intro z h
      have eqs := (SharedHost.host_input_iff s y claims coeff z d).mp h.1
      exact ⟨⟨eqs.1, h.2⟩, eqs.2⟩)
  unfold portProtocol
  refine Router.Slots.Checked.bind (p := portDrawSpec g)
    (q := FreeM.append (hostProtocolSpec (addressShape a) (crossingShapes g))
      fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done)
      (hostRbrError (addressShape a) (crossingShapes g)) (fun _ => 0)) draw ?_
  intro z e
  have joint := checked_host (a := a) native (members z) (ts z) s.trace record.base.points.r₃ e
    (SharedHost.host_sound s y claims coeff z)
  refine Router.Slots.Checked.bind (p := hostProtocolSpec (addressShape a) (crossingShapes g))
    (q := OracleProtocolSpec.done) (cost := fun _ => 0) joint ?_
  intro u data
  refine ⟨.done fun bad accepted => bad ?_⟩
  have passed : decide (u.2.2.2.2.isNone = true) = true :=
    accepted.1 ⟨"port terminal has no deferred claim", decide (u.2.2.2.2.isNone = true)⟩
      List.mem_cons_self
  let packet := portOutput (shape := addressShape a) g z ([] : List (HostedClaim o.bundle)) u
  have reports : Reports s y claims (s.bytecodeResult y claims [] coeff (packet, u)) data :=
    accepted.2
  exact ⟨(SharedHost.address_output_iff s y claims coeff z data u).mpr
    ⟨reports.1.1, reports.2, of_decide_eq_true passed⟩, reports.1.2⟩

/-- Before the native vector the configured identity and the universal
late equations concern the current claims on one oracle assignment. -/
def BeforeCoefficients (d : o.bundle.Data) : Prop :=
  (s.bytecode y claims, s.trace d) ∈
      configuredInputLanguage a s.native (bytecodeOccupancy p.frame) ∧
    ∀ z, EqAt (y.ports s.records claims) (placedRows p.frame (p.bit d)) z

/-- Separate the configured claims from the entry residual at the actual
earlier point. Only the native coefficients and late parameters were fresh. -/
theorem before_iff (d : o.bundle.Data) :
    let record := s.bytecode y claims
    let occ := bytecodeOccupancy p.frame
    BeforeCoefficients s y claims d ↔
      (configuredHaltCheck a s.native = true ∧
        (Memory.Bytecode.ConfiguredClaimsHold a s.native occ record (s.trace d) ∧
          Memory.Bytecode.entryResidualAt a (s.trace d)
            (Protocol.EvalContext.slice record.base.points.x 0 6) = 0) ∧
        BytecodeMirrorsVanish a (s.trace d) record.base.points.r₃) ∧
      ∀ z, EqAt (y.ports s.records claims) (placedRows p.frame (p.bit d)) z := by
  intro record occ
  have sep := Memory.Bytecode.configured_identity_iff_openings a s.native occ record (s.trace d)
  constructor
  · rintro ⟨⟨halt, identity, mirrors⟩, ports⟩
    exact ⟨⟨halt, (sep halt).mp identity, mirrors⟩, ports⟩
  · rintro ⟨⟨halt, openings, mirrors⟩, ports⟩
    exact ⟨⟨halt, (sep halt).mpr openings, mirrors⟩, ports⟩

private theorem coefficient_bound (d : o.bundle.Data)
    (halt : configuredHaltCheck a s.native = true) (bad : ¬ BeforeCoefficients s y claims d) :
    Pr{let c ← $ᵗ s.AddressCoefficients}[AtCoefficients s y claims c d] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  let record := s.bytecode y claims
  let occ := bytecodeOccupancy p.frame
  by_cases hid : ConfiguredReadAddressIdentity a s.native occ record (s.trace d)
  · refine le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ ?_) zero_le
    rintro _ ⟨⟨_, mirrors⟩, ports⟩
    exact bad ⟨⟨halt, hid, mirrors⟩, ports⟩
  · exact le_trans (prEvent_mono _ (fun c => AtCoefficients s y claims c d)
      (fun c => configuredInputClaim a s.native occ record c =
        configuredRowSum s.native occ record (s.trace d) c) fun _ h => h.1.1)
      (Memory.Bytecode.coefficient_error s.native occ record (s.trace d) hid)

private theorem checked_guard {O : OracleBundle} {X : Type} {q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges q] {script : Stage O X q} {d : O.Data} {root : Prop}
    {post : X → O.Data → Prop} {err : Errors q} {label : String} {flag : Bool}
    (next : flag = true → Checked script d root post err) :
    Checked (Choreo.check label flag script) d root post err := by
  by_cases pass : flag = true
  · obtain ⟨tree⟩ := next pass
    exact ⟨tree.weaken id fun _ h =>
      ⟨fun chk hc => h.1 chk (List.mem_cons_of_mem _ hc), h.2⟩⟩
  · exact ⟨Router.Slots.Checked.rejected fun _ h => pass (h.1 _ List.mem_cons_self)⟩

/-- The configured coefficient charge comes before the optional vector and host. -/
def bytecodeErrors : Errors (OracleProtocolSpec.challenge s.AddressCoefficients
    (FreeM.append (portProtocolSpec (.ofPlaced p.frame) (addressShape a) [])
      fun _ => OracleProtocolSpec.done)) :=
  errors (p := OracleProtocolSpec.challenge s.AddressCoefficients OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹)
    (errors (q := OracleProtocolSpec.done) (portErrors (.ofPlaced p.frame) a) (fun _ => 0))

set_option maxHeartbeats 800000 in
/-- Restore the public halt check and coefficient draw. The exposed return
retains the original host report together with its native and port projections.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges` -/
theorem checked_bytecode (d : o.bundle.Data) :
    Checked (s.bytecodeProtocol y claims [] ()) d (BeforeCoefficients s y claims d)
      (Reports s y claims) (bytecodeErrors s) := by
  unfold CycleSource.bytecodeProtocol
  refine checked_guard ?_
  intro passed
  refine Router.Slots.Checked.draw (fun c => AtCoefficients s y claims c d)
    (coefficient_bound s y claims d (of_decide_eq_true passed)) ?_
  intro c
  refine Router.Slots.Checked.bind
    (p := portProtocolSpec (.ofPlaced p.frame) (addressShape a) [])
    (q := OracleProtocolSpec.done) (cost := fun _ => 0)
    (checked_ports s y claims c d) ?_
  exact fun _ _ => ⟨.done fun bad accepted => bad accepted.2⟩

/-- On every transcript the packet comes from the exposed host report and
the oracle assignment is unchanged, including on rejected transcripts. -/
theorem port_facts {O : OracleBundle} {shape : NativeShape}
    (g : Geometry) (view : O.Data → Tables g) (native : NativePart O shape)
    (input : Reduce.Ports.Epoch1.Input g) (targets : Fin shape.claimCount → F128)
    (d : O.Data) (tr : OracleTranscript (portProtocolSpec g shape [])) :
    let r := (portProtocol (O := O) g view native [] targets input).eval d tr
    r.2.2 = d ∧
      r.2.1.1 = portOutput (shape := shape) g r.2.1.1.draws ([] : List (HostedClaim O)) r.2.1.2 ∧
      ((∀ chk ∈ r.1, chk.holds = true) → r.2.1.2.2.2.2.2.isNone = true) := by
  let q := hostProtocolSpec shape (crossingShapes g)
  let rest := FreeM.append q fun _ => OracleProtocolSpec.done
  obtain ⟨draw, tail, rfl⟩ :
      ∃ (draw : OracleTranscript (portDrawSpec g)) (tail : OracleTranscript rest),
        tr = Generic.Transcript.append (portDrawSpec g) (fun _ => rest) draw tail :=
    ⟨_, _, (Generic.Transcript.append_split (portDrawSpec g) (fun _ => rest) tr).symm⟩
  obtain ⟨body, ⟨⟩, rfl⟩ :
      ∃ (body : OracleTranscript q) (last : OracleTranscript OracleProtocolSpec.done),
        tail = Generic.Transcript.append q (fun _ => OracleProtocolSpec.done) body last :=
    ⟨_, _, (Generic.Transcript.append_split q (fun _ => OracleProtocolSpec.done) tail).symm⟩
  let z := ((portDrawProtocol (O := O) g ()).eval d draw).2.1
  let members := hostMembers (O := O) g view input z []
  let ts := hostTargets (O := O) (shape := shape) g view input z [] targets
  erw [SharedHost.port_eval g view native input targets d draw body]
  refine ⟨Memory.Bytecode.host_data native members ts d body, rfl, ?_⟩
  intro passed
  exact of_decide_eq_true (passed _ (List.mem_append_right _ List.mem_cons_self))

set_option maxHeartbeats 600000 in
/-- The earlier vector in the return is the actual first challenge. The
address and packet use the exposed host output on the original datum. -/
theorem bytecode_facts (d : o.bundle.Data)
    (tr : OracleTranscript (OracleProtocolSpec.challenge s.AddressCoefficients
      (FreeM.append (portProtocolSpec (.ofPlaced p.frame) (addressShape a) [])
        fun _ => OracleProtocolSpec.done))) :
    let r := (s.bytecodeProtocol y claims [] ()).eval d tr
    let out := r.2.1
    r.2.2 = d ∧
      out = s.bytecodeResult y claims [] tr.1
        (portOutput (shape := addressShape a) (.ofPlaced p.frame) out.ports.draws
          ([] : List (HostedClaim o.bundle)) out.hosted, out.hosted) ∧
      ((∀ chk ∈ r.1, chk.holds = true) →
        configuredHaltCheck a s.native = true ∧ out.hosted.2.2.2.2.isNone = true) := by
  obtain ⟨c, tail⟩ := tr
  let g := Geometry.ofPlaced p.frame
  let q := portProtocolSpec g (addressShape a) []
  obtain ⟨body, ⟨⟩, rfl⟩ :
      ∃ (body : OracleTranscript q) (last : OracleTranscript OracleProtocolSpec.done),
        tail = Generic.Transcript.append q (fun _ => OracleProtocolSpec.done) body last :=
    ⟨_, _, (Generic.Transcript.append_split q (fun _ => OracleProtocolSpec.done) tail).symm⟩
  let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
  let input := y.ports s.records claims
  let native := s.addressPart y claims c
  let targets := fun _ : Fin (addressShape a).claimCount =>
    configuredInputClaim a s.native (bytecodeOccupancy p.frame) (s.bytecode y claims) c
  let raw := (portProtocol (O := o.bundle) g view native [] targets input).eval d body
  have facts := port_facts (O := o.bundle) g view native input targets d body
  erw [SharedHost.bytecode_eval s y claims c d body]
  refine ⟨facts.1, ?_, ?_⟩
  · exact congrArg (fun packet => s.bytecodeResult y claims [] c (packet, raw.2.1.2)) facts.2.1
  · intro passed
    exact ⟨of_decide_eq_true (passed _ List.mem_cons_self),
      facts.2.2 fun chk hc => passed chk (List.mem_cons_of_mem _ (List.mem_append_left _ hc))⟩

/-- Carry independent obligations on the same sheets through the whole
address batch without assigning them an additional error. -/
theorem checked_bytecode_with (d : o.bundle.Data) (keep : o.bundle.Data → Prop) :
    Checked (s.bytecodeProtocol y claims [] ()) d (BeforeCoefficients s y claims d ∧ keep d)
      (fun out e => Reports s y claims out e ∧ keep e) (bytecodeErrors s) := by
  by_cases h : keep d
  · exact (checked_bytecode s y claims d).weaken (fun root => ⟨root, h⟩) (fun _ _ ok => ok.1)
  · apply Router.Slots.Checked.impossible
    intro tr ok
    exact h ((congrArg keep (bytecode_facts s y claims d tr).1).mp ok.2)

end BinaryJoltQed.Piop.Composition.Epoch1.CheckedPorts
