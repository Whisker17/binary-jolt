import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UnreservedReplay
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.Indexed
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Columns
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.HostPorts

/-!
# Address identities from checked Boolean continuations

For each unit weight, each round message must work for both Boolean challenges.
The leaves check the configured address opening and the shared crossing fields
on the original sheets. Summing back to the root recovers the individual targets.
The cycle, memory claims and port parameters stay fixed across the weight tests.

These are deterministic premises. Lifting sampled checks to these continuations
requires a separate soundness argument.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Matrix
open Hosted Router.Cycles
open Memory.Bytecode (configuredInputClaim configuredHaltCheck adviceRowTable
  bytecode_native_terms_agree)
open Reduce.Ports (Vertex vertexPoint sum_slots HostedClaim claimShapes claimMembers)
open Reduce.Ports.Epoch1
open Straddle (LinkCycle linkCycleOf TableKeyLinkAt ValueReads ValueHolds CoverageHolds)
open Constraints.Run (FinalRowHalts laneRow)
open Constraints.Run.Epoch1 (indexedReplay unreservedAdviceAtSelected stepsOfSheets
  OutputsAgree ProtectionHolds LaneRowsHold laneBase scanPairs)
open Protocol (laneParts)
open Protocol.Tables (PublicRows logKRam ofBool)
open Rv64i (Window)
open Spec (ramWindow)
open Spec.Epoch1 (Shape Instance HaltingSailRun PlacedHeader)
open Verifier (Admitted)
open Verifier.Transcript (F128)
open private Hosted.trueClaimsIff from BinaryJoltQed.Piop.Hosted.Proofs.Batch
open private Reduce.Ports.HostPorts.pack from BinaryJoltQed.Piop.Reduce.Ports.Proofs.HostPorts
open private Memory.Bytecode.configured_halt from
  BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured

section Rounds

open Sumcheck
open Sumcheck.Impl.Representation (evaluate)

/-- The scheduled message at a prefix precedes the choice of the next bit.
The grid check and both child claims use the same decoded round polynomial.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def BooleanRoundChecks (bound : ℕ) (degree : ℕ → ℕ) :
    (n : ℕ) → F128 → (Vertex n → F128 → Prop) → Prop
  | 0, claim, leaf => leaf (fun j => j.elim0) claim
  | k + 1, claim, leaf =>
    ∃ msg : Fin (degree k) → F128,
      let grid : Fin 2 → F128 := ![0, 1]
      let poly := (scheduledCodec bound (degree k)).decode (Rule.grid grid) claim msg
      (∑ b, evaluate F128 bound poly (grid b)) = claim ∧
        ∀ b : Fin 2, BooleanRoundChecks bound degree k (evaluate F128 bound poly (grid b))
          (fun tail => leaf (Fin.cons b tail))

private theorem sum_of_rounds {bound : ℕ} {degree : ℕ → ℕ} {n : ℕ}
    {claim : F128} {leaf : Vertex n → F128 → Prop} (value : Vertex n → F128)
    (checked : BooleanRoundChecks bound degree n claim leaf)
    (truth : ∀ v t, leaf v t → t = value v) :
    claim = ∑ v, value v := by
  induction n generalizing claim with
  | zero =>
    rw [Fintype.sum_unique]
    exact (truth (fun j => j.elim0) claim checked).trans
      (congrArg value (Subsingleton.elim _ _))
  | succ k ih =>
    rw [BooleanRoundChecks] at checked
    obtain ⟨msg, total, next⟩ := checked
    rw [← total, sum_slots, Finset.sum_comm]
    exact Finset.sum_congr rfl fun b _ =>
      ih (fun tail => value (Fin.cons b tail)) (next b) (fun tail => truth (Fin.cons b tail))

end Rounds

section Terminals

variable {O : OracleBundle} {shape : NativeShape}

/-- A crossing terminal uses only the shared blocks, even at a member that sends
no fields of its own. -/
private def blockCorrect {n : ℕ} (data : O.Data) (point : Fin n → F128)
    (values : List F128) (blocks : List (List F128)) (c : HostedClaim O) : Prop :=
  c.shape.defers = false ∧
    ∀ own, c.member.expectedFinalClaim
      ⟨tailPoint c.shape.windowLength point, own, List.ofFn point, values, blocks⟩ =
        MvPolynomial.eval (tailPoint c.shape.windowLength point) (c.member.summand data)

private theorem packed_terms (claims : List (HostedClaim O)) {shapes : List MemberShape}
    (same : claimShapes claims = shapes) (data : O.Data)
    (point : Fin (hostRounds shape shapes) → F128) (values : Fin shape.valueCount → F128)
    (outputs : (j : Fin shapes.length) → Fin (shapes.get j).outputCount → F128)
    (correct : ∀ c ∈ claims, blockCorrect data point (List.ofFn values)
      (List.ofFn fun j => List.ofFn (outputs j)) c) :
    let members : HostedMembers O shapes := same ▸ claimMembers claims
    ∀ j, (shapes.get j).defers = false ∧
      (members j).expectedFinalClaim (hostView shape shapes point values outputs j) =
        MvPolynomial.eval (tailPoint (shapes.get j).windowLength point)
          ((members j).summand data) := by
  subst shapes
  intro members j
  have hj : j.val < claims.length := by simpa [claimShapes] using j.isLt
  have h := correct _ (List.getElem_mem hj)
  rw [← Reduce.Ports.HostPorts.pack claims j] at h
  exact ⟨h.1, h.2 (outputs j)⟩

private theorem crossing_terms (g : Geometry) (view : O.Data → Tables g)
    (input : Reduce.Ports.Epoch1.Input g) (draws : Draws g) (data : O.Data)
    (unused : ∀ family, PastCapacityUnused g family (view data family))
    (out : HostOutput shape (claimShapes ([] : List (HostedClaim O)) ++ crossingShapes g))
    (fields : ∀ family, g.ports.occupied family = true →
      (portOutput (shape := shape) g draws ([] : List (HostedClaim O)) out).fields family =
        fieldOutputs input.shared (parameters g draws family) (view data family)
          (tailPoint (g.recordBits family + 1) out.1)) :
    ∀ c ∈ hostClaims (O := O) g view input draws [],
      blockCorrect data out.1 (List.ofFn out.2.2.1)
        (List.ofFn fun j => List.ofFn (out.2.2.2.1 j)) c := by
  intro c hc
  simp only [hostClaims, List.nil_append, List.mem_map] at hc
  obtain ⟨⟨e, he⟩, _, rfl⟩ := hc
  have listed := he
  simp only [crossingMembers, List.mem_flatMap, List.mem_map] at listed
  obtain ⟨family, hf, kind, hk, rfl⟩ := listed
  have occupied : g.ports.occupied family = true := (List.mem_filter.mp hf).2
  let pre : List (HostedClaim O) := []
  let packet := portOutput (shape := shape) g draws pre out
  have block : blockField g pre.length family (List.ofFn fun j => List.ofFn (out.2.2.2.1 j)) =
      fieldValues input.shared (parameters g draws family) (view data family)
        (packet.point family) := by
    have eq := portOutput_fields (shape := shape) g draws pre out family occupied
    rw [fields family occupied] at eq
    funext j
    unfold blockField
    rw [← eq]
    unfold packet
    rw [portOutput_point]
    by_cases hj : j < (fieldPlan g family).length <;>
      simp [fieldValues, List.getD, hj]
  refine ⟨rfl, ?_⟩
  intro own
  have terminal := terminal_honest g family input (parameters g draws family) (view data)
    (packet.point family) kind hk (unused family)
  unfold packet at terminal
  rw [portOutput_window (shape := shape) g draws pre out family occupied kind] at terminal
  dsimp only [crossingClaim, MemberKind.shape]
  rw [portOutput_lane (shape := shape) g draws pre out family occupied, block]
  exact terminal

end Terminals

section Batch

variable {O : OracleBundle} {shape : NativeShape}

/-- The final address claim opens on the native suffix. Each occupied family's
shared block opens as scalar products on the physical sheets, including all
allocated ranks. There is no preceding record on this branch.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
def AddressOpenings (f : PlacedHeader) (bits : O.Data → PlacedBits f)
    (native : NativePart O shape) (input : Reduce.Ports.Epoch1.Input (.ofPlaced f))
    (draws : Draws (.ofPlaced f)) (data : O.Data)
    (out : HostOutput shape (claimShapes ([] : List (HostedClaim O)) ++
      crossingShapes (.ofPlaced f))) : Prop :=
  let g := Geometry.ofPlaced f
  let packet := portOutput (shape := shape) g draws ([] : List (HostedClaim O)) out
  out.2.2.1 = native.values data (tailPoint shape.rounds out.1) ∧
    ∀ family, g.ports.occupied family = true → ∀ j : Fin (fieldPlan g family).length,
      packet.fields family j =
        ∑ row, ∑ col, placedWeight f (family := family)
          (fieldWeight input.shared (parameters g draws family) (packet.point family) j) row col *
            Reduce.Ports.bitValue (bits data row col)

private theorem opened_terminal (f : PlacedHeader) (bits : O.Data → PlacedBits f)
    (native : NativePart O shape) (agree : NativeTermsAgree native)
    (input : Reduce.Ports.Epoch1.Input (.ofPlaced f)) (draws : Draws (.ofPlaced f))
    (data : O.Data)
    (out : HostOutput shape (claimShapes ([] : List (HostedClaim O)) ++
      crossingShapes (.ofPlaced f)))
    (opened : AddressOpenings f bits native input draws data out) :
    let members := hostMembers (O := O) (.ofPlaced f)
      (fun d => placedRows f (bits d)) input draws []
    expectedFinalValue native members out.2.1 out.1 out.2.2.1 out.2.2.2.1 =
      MvPolynomial.eval out.1 (hostPolynomial native members out.2.1 data) := by
  intro members
  let g := Geometry.ofPlaced f
  let view := fun d : O.Data => placedRows f (bits d)
  have correct := crossing_terms (O := O) (shape := shape) g view input draws data
    (placedRows_unused f (bits data)) out (by
      intro family occupied
      funext j
      have h := (opened.2 family occupied j).trans
        (placed_field_eval f (bits data) input.shared (parameters g draws family) _ j)
      rw [portOutput_point] at h
      exact h)
  have terms := packed_terms (shape := shape) (hostClaims (O := O) g view input draws [])
    (hostClaims_shapes (O := O) g view input draws []) data out.1 out.2.2.1 out.2.2.2.1 correct
  rw [hostTerminal native members, expectedFinalValue]
  refine congrArg₂ (· + ·) (Finset.sum_congr rfl fun j _ => ?_)
    (Finset.sum_congr rfl fun j _ => ?_)
  · rw [opened.1, agree data _ j]
  · rw [ite_eq_right (Bool.eq_false_iff.mp (terms j).1)]
    exact congrArg (_ * ·) (terms j).2

/-- Only unit weights are needed. A fresh message may depend on the weight and
the preceding challenges. The leaf uses the host's full checked terminal.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def AddressBatchChecks (f : PlacedHeader) (bits : O.Data → PlacedBits f)
    (native : NativePart O shape) (input : Reduce.Ports.Epoch1.Input (.ofPlaced f))
    (draws : Draws (.ofPlaced f)) (targets : Fin shape.claimCount → F128) (data : O.Data) : Prop :=
  let g := Geometry.ofPlaced f
  let view := fun d : O.Data => placedRows f (bits d)
  let shapes := claimShapes ([] : List (HostedClaim O)) ++ crossingShapes g
  let members := hostMembers (O := O) g view input draws []
  let claims := hostTargets (O := O) (shape := shape) g view input draws [] targets
  ∀ index : Fin (shape.claimCount + shapes.length),
    let weights : Weights shape shapes := Pi.single index 1
    BooleanRoundChecks (hostDegreeBound shape shapes) (degreeLeftOf (degreeSchedule shape shapes))
      (hostRounds shape shapes) (weights ⬝ᵥ claims) fun vertex final =>
        ∃ (values : Fin shape.valueCount → F128)
            (outputs : (j : Fin shapes.length) → Fin (shapes.get j).outputCount → F128),
          final = expectedFinalValue native members weights (vertexPoint vertex) values outputs ∧
          AddressOpenings f bits native input draws data
            (vertexPoint vertex, weights, values, outputs, none)

/-- The native and member sums on their own windows, in the original host order.
The idle factors disappear by the host cube identity, including at scalar members. -/
theorem addressSums (f : PlacedHeader) (bits : O.Data → PlacedBits f)
    (native : NativePart O shape) (agree : NativeTermsAgree native)
    (input : Reduce.Ports.Epoch1.Input (.ofPlaced f)) (draws : Draws (.ofPlaced f))
    (targets : Fin shape.claimCount → F128) (data : O.Data)
    (checks : AddressBatchChecks f bits native input draws targets data) :
    let g := Geometry.ofPlaced f
    let view := fun d : O.Data => placedRows f (bits d)
    let members := hostMembers (O := O) g view input draws []
    let claims := hostTargets (O := O) (shape := shape) g view input draws [] targets
    (claims, data) ∈ hostInputLanguage native members := by
  intro g view members claims
  let shapes := claimShapes ([] : List (HostedClaim O)) ++ crossingShapes g
  have component (index : Fin (shape.claimCount + shapes.length)) :
      claims index = trueClaims native members data index := by
    let w : Weights shape shapes := Pi.single index 1
    have h : w ⬝ᵥ claims = cubeSum (hostPolynomial native members w data) := by
      refine sum_of_rounds (fun v => MvPolynomial.eval (vertexPoint v)
        (hostPolynomial native members w data)) (checks index) ?_
      rintro v t ⟨values, outputs, terminal, opened⟩
      exact terminal.trans (opened_terminal f bits native agree input draws data
        (vertexPoint v, w, values, outputs, none) opened)
    rw [hostTarget] at h
    simpa only [w, single_dotProduct, one_mul] using h
  exact (Hosted.trueClaimsIff native members claims data).mp component

private theorem all_weights {shapes : List MemberShape}
    (native : NativePart O shape) (members : HostedMembers O shapes)
    (claims : Weights shape shapes) (data : O.Data)
    (sums : (claims, data) ∈ hostInputLanguage native members) (weights : Weights shape shapes) :
    weights ⬝ᵥ claims = cubeSum (hostPolynomial native members weights data) := by
  have eq : claims = trueClaims native members data := by
    funext index
    refine Fin.addCases (m := shape.claimCount) (n := shapes.length) ?_ ?_ index
    · intro j
      simpa only [trueClaims, Fin.addCases_left] using sums.1 j
    · intro j
      simpa only [trueClaims, Fin.addCases_right] using sums.2 j
  rw [hostTarget, eq]

end Batch

/-- For one registration and commitment, the cycle and memory claims are fixed
before the address vector. The late draws may depend on that vector and are
shared by all unit weights, even with both crossing families occupied. -/
def AddressChecks {f : PlacedHeader} {a : Admitted}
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
        AddressBatchChecks (O := Original.bundle f) f placed.bit
          (source.addressPart cycle claims coefficients) (cycle.ports source.records claims) draws
          (fun _ => configuredInputClaim a source.native (bytecodeOccupancy f)
            (source.bytecode cycle claims) coefficients) data

/-- The full address identities used by unreserved replay. The configured native
target is first and the port members follow it with no preceding integer member.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
theorem addressIdentities_of_openings {f : PlacedHeader} {a : Admitted}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (data : f.Sheets)
    (checks : AddressChecks (ht := ht) (hr := hr) (hw := hw) plan data) :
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
              members weights data) := by
  intro placed source point
  obtain ⟨cycle, claims, ends, rounds⟩ := checks point
  refine ⟨cycle, claims, ends, ?_⟩
  intro coefficients
  obtain ⟨draws, checked⟩ := rounds coefficients
  refine ⟨draws, ?_⟩
  intro view input members targets
  have agree : NativeTermsAgree (source.addressPart cycle claims coefficients) :=
    bytecode_native_terms_agree a (Original.bundle f) source.trace source.native
      (bytecodeOccupancy f) (source.bytecode cycle claims).base.points coefficients
  have sums := addressSums (O := Original.bundle f) f placed.bit
    (source.addressPart cycle claims coefficients) agree input draws
    (fun _ => configuredInputClaim a source.native (bytecodeOccupancy f)
      (source.bytecode cycle claims) coefficients) data checked
  exact all_weights (source.addressPart cycle claims coefficients) members targets data sums

private theorem halt_at_widths {a : Admitted} (reader : Memory.Bytecode.NativeConfiguration a)
    {w : Protocol.Layout.ChunkWidths}
    {P : PublicRows (logKRam w) (Protocol.Tables.logKBytecode w)}
    (widths : w = a.widths) (pub : HEq reader.pub P)
    (checked : configuredHaltCheck a reader = true) :
    FinalRowHalts reader.configuration w P a.statement.panic := by
  subst w
  obtain rfl := eq_of_heq pub
  exact Memory.Bytecode.configured_halt checked

set_option maxHeartbeats 1200000 in
/-- Admission selects a reader before the registration samples and the sheets.
The address checks discharge the enabled, unreserved Advice obligation. The
halt check and the remaining lane and crossing checks give indexed replay.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::producer` -/
theorem indexedReplay_unreserved {s : Shape} (i : Instance s)
    (empty : i.frame.placement.integer = none) :
    let f := i.frame
    let lay := i.selectedLayout
    let P := cast (congrArg₂ PublicRows lay.2.2.1.symm lay.2.2.2.symm) i.base.pub
    ∃ (a : Admitted) (reader : Memory.Bytecode.NativeConfiguration a)
        (ht : f.logT = a.logT) (hr : f.logKRam = a.logKRam) (hw : f.widths = a.widths)
        (hn : reader.configuration = f.registration.configuration)
        (absent : f.placement.integer.isSome = false),
      let o := Original.oracles f a ht
      let placed := Original.placement f a ht hr hw
      let sources := Placed.fixed placed reader (fun _ _ => 0)
      let first := noM (oracles := o) placed absent
      HEq reader.pub P ∧ a.statement.panic = i.statement.panic ∧
      ∀ (samples : Selections f) (data : s.Sheets),
        let plan : Native o placed :=
          { program := reader
            configuration := hn
            scope := (congrArg Bytecode.Configuration.InScope hn).trans i.scope
            absent := absent
            load := samples.load.entry sources
            store := samples.store.entry sources
            loadKind := samples.load.kind sources
            storeKind := samples.store.kind sources
            layout := layout first sources samples }
        (f.registration.configuration.m = true →
          AddressChecks (ht := ht) (hr := hr) (hw := hw) plan data) →
        (f.registration.configuration.m = true →
          let trace : BitTable a := fun j =>
            data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht.symm) j)
          ∀ j, Protocol.Tables.fetch a.widths (fieldTable trace)
            (adviceRowTable plan.program) j = 0) ∧
        (configuredHaltCheck a reader = true →
          ∀ (F : Type) [Field F] [CharP F 2] [DecidableEq F]
            (cycles : ℕ → LinkCycle) (selector : ℕ → Bool),
          let W := cast (congrArg (fun a => Window (2 ^ a)) lay.2.2.1.symm)
            (ramWindow s.configuration i.base)
          let B := data ⟨0, Nat.two_pow_pos _⟩
          let bits := fun j c => (ofBool (B j c) : F)
          let tables := f.decodeTable data
          let rows := (tables .load).live ++ (tables .store).live
          Protocol.ChunksOneHot f.widths bits →
          Protocol.EntryPc f.widths bits P →
          OutputsAgree f.widths bits rows P →
          ProtectionHolds f.widths bits rows P i.base.protectedWords →
          LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress →
          (∀ j : Fin (2 ^ f.logT), cycles j.val =
            linkCycleOf f.registration.configuration
              (laneRow f.registration.configuration B f.widths P j)
              (laneBase rows B f.widths P j) (laneParts B f.widths j)) →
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
          HaltingSailRun i (stepsOfSheets f i.source P data)) := by
  intro f lay P
  have absent : f.placement.integer.isSome = false := congrArg Option.isSome empty
  obtain ⟨same, _, time, _, code, _⟩ := i.baseChecks
  have ok : Spec.admitBase i.base.statement f.logT f.logKRam f.header.finalPc = .ok i.base := by
    rw [same]
    exact i.checked
  obtain ⟨a, reader, ht, hr, hw, hn, _, _, pub, _, _, _, _, _, _, _, _, _, _, panic, _⟩ :=
    selected_native f i.base i.source i.sourceProgram rfl i.scope time code ok absent
  have rows : HEq P i.base.pub :=
    cast_heq (congrArg₂ PublicRows lay.2.2.1.symm lay.2.2.2.symm) i.base.pub
  have selected := pub.trans rows.symm
  have flag : a.statement.panic = i.statement.panic := by rw [panic, same]
  refine ⟨a, reader, ht, hr, hw, hn, absent, ?_⟩
  intro o placed sources first
  refine ⟨selected, flag, ?_⟩
  intro samples data plan checks
  have advice (enabled : f.registration.configuration.m = true) :=
    unreservedAdviceAtSelected f i.base lay (a := a) (ht := ht) (hr := hr) (hw := hw)
      plan pub data enabled
        (addressIdentities_of_openings (ht := ht) (hr := hr) (hw := hw) plan data (checks enabled))
  refine ⟨fun enabled => (advice enabled).2.2.2, ?_⟩
  intro halt F fieldF charF decF cycles selector W B bits tables live chunks entry outputs protect
    lanes decoded inside key values control coverage
  have final := halt_at_widths reader hw selected halt
  rw [hn, flag] at final
  obtain ⟨_, k, row, valid⟩ := final
  have ready := indexedReplay i data F cycles selector chunks entry
    (fun j hj => by
      obtain rfl := Option.some.inj (row.symm.trans hj)
      exact valid)
    outputs protect lanes decoded inside key values control coverage
  rw [empty] at ready
  exact ready (fun enabled => ⟨a, plan.program, ht.symm, advice enabled⟩)

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
