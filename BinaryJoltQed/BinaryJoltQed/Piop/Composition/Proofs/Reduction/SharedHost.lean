import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AddressIdentities
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Hosted

/-!
# Shared crossing blocks in the joint address host

With no preceding record, each occupied family sends one block at LinkWeights.
Every member reads that block at the common host point. The terminal identities
hold on arbitrary placed sheets, before interpreting the pointers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.SharedHost

open Interactive Interaction Hosted
open Verifier (Admitted)
open Verifier.Transcript (F128)
open Spec.Epoch1 (PlacedHeader)
open Reduce.Ports (StraddleFamily HostedClaim claimShapes claimMembers batchTargets
  occupiedFamilies)
open Reduce.Ports.Epoch1
open private Reduce.Ports.HostPorts.findBlock Reduce.Ports.HostPorts.uniquePrefix
  Reduce.Ports.HostPorts.honest_at Reduce.Ports.HostPorts.input_iff from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.HostPorts
open private CrossingRegistration.crossing_terms CrossingRegistration.packed_terms from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.AddressIdentities
open private Memory.Bytecode.row_sum_eq_cube from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Hosted

variable {O : OracleBundle} {shape : NativeShape}

section Blocks

variable (g : Geometry) (view : O.Data → Tables g) (input : Reduce.Ports.Epoch1.Input g)
    (z : Draws g)

private theorem attached_at {α β : Type} (xs : List α) (fn : {x // x ∈ xs} → β)
    {i : ℕ} {x : α} (hit : xs[i]? = some x) :
    ∃ hx : x ∈ xs, (xs.attach.map fn)[i]? = some (fn ⟨x, hx⟩) := by
  have proj : xs.attach.map Subtype.val = xs :=
    (List.attach_map_val (l := xs) (f := id)).trans (List.map_id xs)
  have h : (xs.attach.map Subtype.val)[i]? = some x := by rw [proj, hit]
  rw [List.getElem?_map] at h
  cases he : xs.attach[i]? with
  | none => simp [he] at h
  | some e =>
    rw [he, Option.map_some, Option.some.injEq] at h
    subst x
    refine ⟨e.property, ?_⟩
    rw [List.getElem?_map, he, Option.map_some]

/-- The actual claim at the packet offset, including its polynomial and combined target.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::family_checks` -/
theorem first_claim (f : StraddleFamily) (hf : g.ports.occupied f = true) :
    let e : CrossingMember g := ⟨f, .linkWeights,
      MemberKind.linkWeights.member g f input (parameters g z f),
      MemberKind.linkWeights.target g f input (parameters g z f)⟩
    ∃ he : e ∈ crossingMembers g input z,
      (hostClaims (O := O) g view input z [])[firstMember g 0 f]? =
        some (crossingClaim (O := O) g view input z 0 ⟨e, he⟩) := by
  intro e
  refine attached_at (crossingMembers g input z) (crossingClaim (O := O) g view input z 0)
    (i := firstMember g 0 f) (x := e) ?_
  simp only [firstMember, crossingMembers, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases f with
  | load =>
    change g.ports.occupied StraddleFamily.load = true at hf
    cases g.ports.occupied StraddleFamily.store <;> rw [hf] <;> rfl
  | store =>
    change g.ports.occupied StraddleFamily.store = true at hf
    cases g.ports.occupied StraddleFamily.load <;> rw [hf] <;> rfl

private theorem link_index (f : StraddleFamily) {j : ℕ}
    (hit : (kinds f)[j]? = some .linkWeights) : j = 0 := by
  cases j with
  | zero => rfl
  | succ j =>
    have mem : MemberKind.linkWeights ∈ (kinds f).tail := by
      apply List.mem_iff_getElem?.mpr
      refine ⟨j, ?_⟩
      cases f <;> simp only [kinds, List.getElem?_cons_succ] at hit <;> exact hit
    cases f <;> simp [kinds] at mem

-- Locating a nonempty output by its width suffices only in this direction.
private theorem sending_index {i : ℕ} {s : MemberShape}
    (hit : (crossingShapes g)[i]? = some s) (sends : s.outputCount ≠ 0) :
    ∃ f, g.ports.occupied f = true ∧ i = firstMember g 0 f := by
  unfold crossingShapes at hit
  obtain ⟨pre, f, post, j, order, offset, localHit⟩ := Reduce.Ports.HostPorts.findBlock hit
  rw [List.getElem?_map] at localHit
  cases hk : (kinds f)[j]? with
  | none => simp [hk] at localHit
  | some k =>
    rw [hk, Option.map_some, Option.some.injEq] at localHit
    have first : k = .linkWeights := by
      by_contra h
      apply sends
      rw [← localHit]
      simp only [MemberKind.shape, ite_eq_right h]
    have hf : f ∈ occupiedFamilies g.ports := by rw [order]; simp
    have nd : (pre ++ f :: post).Nodup := by
      rw [← order]
      exact List.Nodup.filter _ (by simp [StraddleFamily.store, StraddleFamily.load])
    refine ⟨f, (List.mem_filter.mp hf).2, ?_⟩
    subst k
    rw [offset, link_index f hk, Nat.add_zero, firstMember, order,
      Reduce.Ports.HostPorts.uniquePrefix nd, Nat.zero_add, List.length_flatMap]
    simp only [List.length_map]

private theorem honest_lookup (claims : List (HostedClaim O)) {ss : List MemberShape}
    (same : claimShapes claims = ss) (d : O.Data) (point : Fin (hostRounds shape ss) → F128)
    {i : ℕ} {c : HostedClaim O} (hit : claims[i]? = some c) :
    let members : HostedMembers O ss := same ▸ claimMembers claims
    (List.ofFn fun j => List.ofFn (honestMemberOutputs shape members d point j)).getD i [] =
      List.ofFn (c.member.outputs d (tailPoint c.shape.windowLength point)) := by
  subst ss
  exact Reduce.Ports.HostPorts.honest_at (shape := shape) (l := claims) d point hit

private theorem honest_block (d : O.Data) (point : Fin (hostRounds shape (crossingShapes g)) → F128)
    (f : StraddleFamily) (hf : g.ports.occupied f = true) :
    let members := hostMembers (O := O) g view input z []
    (List.ofFn fun j => List.ofFn (honestMemberOutputs shape members d point j)).getD
      (firstMember g 0 f) [] =
        List.ofFn (fieldOutputs input.shared (parameters g z f) (view d f)
          (tailPoint (g.recordBits f + 1) point)) := by
  obtain ⟨_, hit⟩ := first_claim (O := O) g view input z f hf
  exact honest_lookup (shape := shape) (hostClaims (O := O) g view input z [])
    (hostClaims_shapes (O := O) g view input z []) d point hit

private theorem blocks_ext {ss : List MemberShape}
    (x y : (j : Fin ss.length) → Fin (ss.get j).outputCount → F128)
    (same : ∀ j : Fin ss.length, (ss.get j).outputCount ≠ 0 →
      (List.ofFn fun i => List.ofFn (x i)).getD j.val [] =
        (List.ofFn fun i => List.ofFn (y i)).getD j.val []) :
    ∀ j, x j = y j := by
  intro j
  by_cases h : (ss.get j).outputCount = 0
  · funext k
    exact Fin.elim0 (Fin.cast h k)
  apply List.ofFn_injective
  simpa [List.getD_eq_getElem?_getD, j.isLt] using same j h

/-- The whole dependent report is honest exactly when each occupied packet block
is honest. This uses a single vector of reports for all the member windows. -/
theorem blocks_iff (d : O.Data) (u : HostOutput shape (crossingShapes g)) :
    (∀ j, u.2.2.2.1 j =
      honestMemberOutputs shape (hostMembers (O := O) g view input z []) d u.1 j) ↔
    ∀ f, g.ports.occupied f = true →
      (portOutput (shape := shape) g z ([] : List (HostedClaim O)) u).fields f =
        fieldOutputs input.shared (parameters g z f) (view d f)
          (tailPoint (g.recordBits f + 1) u.1) := by
  constructor
  · intro h f hf
    apply List.ofFn_injective
    rw [portOutput_fields (shape := shape) g z ([] : List (HostedClaim O)) u f hf,
      funext h]
    exact honest_block (O := O) (shape := shape) g view input z d u.1 f hf
  · intro h
    refine blocks_ext (ss := crossingShapes g) u.2.2.2.1
      (honestMemberOutputs shape (hostMembers (O := O) g view input z []) d u.1) ?_
    intro j sends
    have hit : (crossingShapes g)[j.val]? = some ((crossingShapes g).get j) :=
      List.getElem?_eq_getElem j.isLt
    obtain ⟨f, hf, hj⟩ := sending_index g hit sends
    rw [hj]
    have packet := portOutput_fields (shape := shape) g z ([] : List (HostedClaim O)) u f hf
    have honest := honest_block (O := O) (shape := shape) g view input z d u.1 f hf
    exact packet.symm.trans ((congrArg List.ofFn (h f hf)).trans honest.symm)

end Blocks

/-- Each term uses the same honest host vector, even when its own output is empty.
Beyond the reservation, blank rows follow from the physical read itself. -/
theorem crossing_terms_agree (frame : PlacedHeader) (bits : O.Data → PlacedBits frame)
    (native : NativePart O shape) (input : Reduce.Ports.Epoch1.Input (.ofPlaced frame))
    (z : Draws (.ofPlaced frame)) :
    MemberTermsAgree native (hostMembers (O := O) (.ofPlaced frame)
      (fun d => placedRows frame (bits d)) input z []) := by
  intro j _ d point
  let g := Geometry.ofPlaced frame
  let view := fun d : O.Data => placedRows frame (bits d)
  let members := hostMembers (O := O) g view input z []
  let values := native.values d (tailPoint shape.rounds point)
  let outputs := honestMemberOutputs shape members d point
  let u : HostOutput shape (crossingShapes g) := (point, 0, values, outputs, none)
  have fields := (blocks_iff (O := O) (shape := shape) g view input z d u).mp (fun _ => rfl)
  have correct := CrossingRegistration.crossing_terms (O := O) (shape := shape)
    g view input z d (placedRows_unused frame (bits d)) u fields
  have terms := CrossingRegistration.packed_terms (shape := shape)
    (hostClaims (O := O) g view input z []) (hostClaims_shapes (O := O) g view input z [])
    d point values outputs correct
  exact (terms j).2

private theorem no_deferred (g : Geometry) : deferredMember (crossingShapes g) = none := by
  have immediate (s : MemberShape) (hs : s ∈ crossingShapes g) : s.defers ≠ true := by
    simp only [crossingShapes, List.mem_flatMap, List.mem_map] at hs
    obtain ⟨_, _, _, _, rfl⟩ := hs
    exact Bool.false_ne_true
  exact List.find?_eq_none.mpr fun j _ => immediate _ (List.get_mem _ j)

private theorem residual_iff (g : Geometry) (v : Option F128)
    (fn : Fin (crossingShapes g).length → F128) :
    v = (deferredMember (crossingShapes g)).map fn ↔ v.isNone = true := by
  rw [no_deferred, Option.map_none, Option.isNone_iff_eq_none]

/-- All three components of the output language, including the final port check.
The check is retained even for a report supplied independently of the honest prover. -/
theorem host_output_iff (g : Geometry) (view : O.Data → Tables g)
    (native : NativePart O shape) (input : Reduce.Ports.Epoch1.Input g) (z : Draws g)
    (d : O.Data) (u : HostOutput shape (crossingShapes g)) :
    (u, d) ∈ hostOutputLanguage native (hostMembers (O := O) g view input z []) ↔
      u.2.2.1 = native.values d (tailPoint shape.rounds u.1) ∧
      (∀ f, g.ports.occupied f = true →
        (portOutput (shape := shape) g z ([] : List (HostedClaim O)) u).fields f =
          fieldOutputs input.shared (parameters g z f) (view d f)
            (tailPoint (g.recordBits f + 1) u.1)) ∧
      u.2.2.2.2.isNone = true := by
  simp only [hostOutputLanguage]
  refine and_congr Iff.rfl (and_congr (blocks_iff (O := O) (shape := shape) g view input z d u) ?_)
  exact residual_iff g u.2.2.2.2 _

section Inputs

private theorem cast_input (claims : List (HostedClaim O)) {ss : List MemberShape}
    (same : claimShapes claims = ss) (native : NativePart O shape)
    (targets : Fin shape.claimCount → F128) (d : O.Data) :
    let members : HostedMembers O ss := same ▸ claimMembers claims
    let allTargets : Fin (shape.claimCount + ss.length) → F128 :=
      same ▸ batchTargets (shape := shape) targets claims
    (allTargets, d) ∈ hostInputLanguage native members ↔
      (∀ j, targets j = cubeSum (native.summand j d)) ∧
      ∀ c ∈ claims, c.target = cubeSum (c.member.summand d) := by
  subst ss
  exact Reduce.Ports.HostPorts.input_iff claims native targets d

/-- Split the actual target vector at the native claim count, without changing
the shapes used by the members or replacing the sampled LinkWeights equation. -/
theorem targets_iff (g : Geometry) (view : O.Data → Tables g)
    (native : NativePart O shape) (input : Reduce.Ports.Epoch1.Input g) (z : Draws g)
    (targets : Fin shape.claimCount → F128) (d : O.Data) :
    (hostTargets (O := O) (shape := shape) g view input z [] targets, d) ∈
      hostInputLanguage native (hostMembers (O := O) g view input z []) ↔
      (∀ j, targets j = cubeSum (native.summand j d)) ∧
      ∀ f ∈ occupiedFamilies g.ports, ∀ k ∈ kinds f,
        (k.member g f input (parameters g z f)).sum (view d) =
          k.target g f input (parameters g z f) := by
  refine (cast_input (hostClaims (O := O) g view input z [])
    (hostClaims_shapes (O := O) g view input z []) native targets d).trans ?_
  refine and_congr Iff.rfl ?_
  simp only [hostClaims, List.nil_append, List.forall_mem_map]
  constructor
  · intro h f hf k hk
    let e : CrossingMember g := ⟨f, k, k.member g f input (parameters g z f),
      k.target g f input (parameters g z f)⟩
    have he : e ∈ crossingMembers g input z :=
      List.mem_flatMap.mpr ⟨f, hf, List.mem_map.mpr ⟨k, hk, rfl⟩⟩
    exact (h ⟨e, he⟩ (by simp)).symm
  · rintro h ⟨e, he⟩ _
    simp only [crossingMembers, List.mem_flatMap, List.mem_map] at he
    obtain ⟨f, hf, k, hk, rfl⟩ := he
    exact (h f hf k hk).symm

end Inputs

section Transcript

open PFunctor

private theorem draw_cast {g : Geometry} {p q : OracleProtocolSpec} (same : p = q)
    {castSpec : Choreo.OracleScript Unit O (Draws g) O p Unit Unit =
      Choreo.OracleScript Unit O (Draws g) O q Unit Unit}
    {script : Choreo.OracleScript Unit O (Draws g) O q Unit Unit} {d : O.Data}
    (valid : ∀ tr : OracleTranscript q,
      let r := (script ()).eval d tr
      r.1 = [] ∧ r.2.2 = d) :
    ∀ tr : OracleTranscript p,
      let r := (castSpec.mpr script ()).eval d tr
      r.1 = [] ∧ r.2.2 = d := by
  subst q
  exact valid

/-- Both the empty parameter phase and the single challenge preserve the data. -/
theorem draw_data (g : Geometry) (d : O.Data) (tr : OracleTranscript (portDrawSpec g)) :
    let r := (portDrawProtocol (O := O) g ()).eval d tr
    r.1 = [] ∧ r.2.2 = d := by
  revert tr
  unfold portDrawProtocol
  split <;> rename_i empty
  · apply draw_cast (g := g) (O := O) (p := portDrawSpec g) (q := OracleProtocolSpec.done)
      (by simp [portDrawSpec, empty])
    exact fun _ => ⟨rfl, rfl⟩
  · apply draw_cast (g := g) (O := O) (p := portDrawSpec g)
      (q := OracleProtocolSpec.challenge (Draws g) OracleProtocolSpec.done)
      (by simp [portDrawSpec, empty])
    rintro ⟨_, ⟨⟩⟩
    exact ⟨rfl, rfl⟩

/-- On the concatenated parameter and host transcripts, retain the actual reports
and the last check, including when an earlier host check fails. -/
theorem port_eval (g : Geometry) (view : O.Data → Tables g) (native : NativePart O shape)
    (input : Reduce.Ports.Epoch1.Input g) (targets : Fin shape.claimCount → F128) (d : O.Data)
    (draw : OracleTranscript (portDrawSpec g))
    (body : OracleTranscript (hostProtocolSpec shape (crossingShapes g))) :
    let q := hostProtocolSpec shape (crossingShapes g)
    let tr := Generic.Transcript.append (portDrawSpec g)
      (fun _ => FreeM.append q fun _ => OracleProtocolSpec.done) draw
      (Generic.Transcript.append q (fun _ => OracleProtocolSpec.done) body ⟨⟩)
    let z := ((portDrawProtocol (O := O) g ()).eval d draw).2.1
    let members := hostMembers (O := O) g view input z []
    let ts := hostTargets (O := O) (shape := shape) g view input z [] targets
    let r := (hostProtocol native members ts).eval d body
    let packet := portOutput (shape := shape) g z ([] : List (HostedClaim O)) r.2.1
    (portProtocol (O := O) g view native [] targets input).eval d tr =
      (r.1 ++ [⟨"port terminal has no deferred claim", decide (r.2.1.2.2.2.2.isNone = true)⟩],
        (packet, r.2.1), r.2.2) := by
  have hd := draw_data (O := O) g d draw
  dsimp only [portProtocol]
  conv_lhs => erw [Choreo.eval_bind]
  dsimp only
  conv_lhs => erw [Choreo.eval_bind, hd.1, hd.2]
  rfl

end Transcript

section Address

open Router.Cycles Integer.Bridge
open Memory.Bytecode (configuredInputClaim configuredRowSum bytecode_native_terms_agree
  configuredAddressClaimAt)

variable {a : Admitted} {o : ConfiguredOracles a} {host : JoinHost a o}
    {v : Reduce.Cycles.TableView a o.bundle} {p : Placement v}
    (s : CycleSource host p) (y : CycleResult host s.links p)
    (claims : MemoryClaims (geometry := portGeometry p.frame) s.native v
      ((Crossings.fromRouter y.after).sources s.records))
    (coeff : s.AddressCoefficients) (z : Draws (.ofPlaced p.frame))

/-- At a fixed address coefficient vector and subsequent late draw, the native
equation and every occupied member equation refer to the same commitment.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
theorem host_input_iff (d : o.bundle.Data) :
    let g := Geometry.ofPlaced p.frame
    let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
    let input := y.ports s.records claims
    let record := s.bytecode y claims
    let occ := bytecodeOccupancy p.frame
    let targets := hostTargets (O := o.bundle) (shape := addressShape a) g view input z []
      (fun _ => configuredInputClaim a s.native occ record coeff)
    (targets, d) ∈ hostInputLanguage (s.addressPart y claims coeff)
      (hostMembers (O := o.bundle) g view input z []) ↔
      configuredInputClaim a s.native occ record coeff =
        configuredRowSum s.native occ record (s.trace d) coeff ∧
      ∀ f ∈ occupiedFamilies g.ports, ∀ k ∈ kinds f,
        (k.member g f input (parameters g z f)).sum (view d) =
          k.target g f input (parameters g z f) := by
  intro g view input record occ targets
  refine (targets_iff (O := o.bundle) g view (s.addressPart y claims coeff) input z
    (fun _ => configuredInputClaim a s.native occ record coeff) d).trans ?_
  refine and_congr ?_ Iff.rfl
  rw [Memory.Bytecode.row_sum_eq_cube (bundle := o.bundle) s.trace s.native occ record d coeff]
  exact ⟨fun h => h (0 : Fin 1), fun h _ => h⟩

/-- The address report uses the native suffix, and the packet uses the lane and
record suffix of each family. This is the output cut for the host alone. -/
theorem address_output_iff (d : o.bundle.Data)
    (u : HostOutput (addressShape a) (crossingShapes (.ofPlaced p.frame))) :
    let g := Geometry.ofPlaced p.frame
    let view := fun x : o.bundle.Data => placedRows p.frame (p.bit x)
    let input := y.ports s.records claims
    let out := s.bytecodeResult y claims [] coeff
      (portOutput (shape := addressShape a) g z ([] : List (HostedClaim o.bundle)) u, u)
    (u, d) ∈ hostOutputLanguage (s.addressPart y claims coeff)
      (hostMembers (O := o.bundle) g view input z []) ↔
      out.address.addressClaim = configuredAddressClaimAt a s.native (bytecodeOccupancy p.frame)
        out.address.points out.address.coefficients out.address.aBc (s.trace d) ∧
      (∀ f, g.ports.occupied f = true →
        out.ports.fields f = fieldOutputs input.shared (parameters g z f) (view d f)
          (out.ports.point f)) ∧
      out.hosted.2.2.2.2.isNone = true := by
  intro g view input out
  refine (host_output_iff (O := o.bundle) g view (s.addressPart y claims coeff) input z d u).trans ?_
  refine and_congr ?_ (and_congr ?_ Iff.rfl)
  · constructor
    · exact fun h => congrFun h (0 : Fin 1)
    · intro h
      funext i
      rw [Fin.eq_zero i]
      exact h
  · have point (f : StraddleFamily) :
        out.ports.point f = tailPoint (g.recordBits f + 1) u.1 :=
      portOutput_point (shape := addressShape a) g z ([] : List (HostedClaim o.bundle)) u f
    refine forall_congr' fun f => forall_congr' fun _ => ?_
    conv_rhs => rw [point f]
    exact Iff.rfl

/-- The inner host has the original batch and round errors. The coefficient
and port draws are outside this script. -/
theorem host_sound :
    let native := s.addressPart y claims coeff
    let members := hostMembers (O := o.bundle) (.ofPlaced p.frame)
      (fun x => placedRows p.frame (p.bit x)) (y.ports s.records claims) z []
    (Choreo.oracleVerifier (hostProtocol native members)).rbrSoundness
      (hostInputLanguage native members) (hostOutputLanguage native members)
      (hostRbrError (addressShape a) (crossingShapes (.ofPlaced p.frame))) := by
  intro native members
  exact host_round_by_round_sound native members
    ⟨bytecode_native_terms_agree a o.bundle s.trace s.native (bytecodeOccupancy p.frame)
      (s.bytecode y claims).base.points coeff,
     crossing_terms_agree (O := o.bundle) p.frame p.bit native (y.ports s.records claims) z⟩

open PFunctor

/-- The actual bytecode script checks the halt first, reads the address coefficients,
then uses the joint port result verbatim to construct all three projections. -/
theorem bytecode_eval (d : o.bundle.Data)
    (body : OracleTranscript (portProtocolSpec (.ofPlaced p.frame) (addressShape a) [])) :
    let g := Geometry.ofPlaced p.frame
    let q := portProtocolSpec g (addressShape a) []
    let tr : OracleTranscript (OracleProtocolSpec.challenge s.AddressCoefficients
        (FreeM.append q fun _ => OracleProtocolSpec.done)) :=
      ⟨coeff, Generic.Transcript.append q (fun _ => OracleProtocolSpec.done) body ⟨⟩⟩
    let r := (portProtocol (O := o.bundle) g (fun x => placedRows p.frame (p.bit x))
      (s.addressPart y claims coeff) [] (fun _ => configuredInputClaim a s.native
        (bytecodeOccupancy p.frame) (s.bytecode y claims) coeff) (y.ports s.records claims)).eval d body
    (s.bytecodeProtocol y claims [] ()).eval d tr =
      (⟨"final row halts", decide (Memory.Bytecode.configuredHaltCheck a s.native = true)⟩ ::
        (r.1 ++ []), s.bytecodeResult y claims [] coeff r.2.1, r.2.2) := by
  dsimp only [CycleSource.bytecodeProtocol]
  conv_lhs => erw [Choreo.eval_check, Choreo.eval.eq_6, Choreo.eval_bind]
  rfl

end Address

end BinaryJoltQed.Piop.Composition.Epoch1.SharedHost
