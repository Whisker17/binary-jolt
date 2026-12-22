import BinaryJoltQed.Piop.Reduce.Ports.Defs.Protocol
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Degrees

/-!
# The hosted port batch for epoch 1

The verifier draws the late parameters of the occupied families in key order and appends
their members to the record members. The first member of each family sends its fields.
Every terminal of the family reads that block, and the packet takes the same fields and
the same suffix of the host point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier.Transcript

variable {O : OracleBundle} {shape : Hosted.NativeShape}

/-- The verifier draws a single vector in the order of the five parameter groups per family.
An empty list of families has no parameter phase.
See crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters. -/
def portDrawSpec (geometry : Geometry) : OracleProtocolSpec :=
  if (occupiedFamilies geometry.ports).isEmpty then OracleProtocolSpec.done
  else OracleProtocolSpec.challenge (Draws geometry) OracleProtocolSpec.done

instance portDrawUniform (geometry : Geometry) :
    Choreo.HasUniformChallenges (portDrawSpec geometry) := by
  unfold portDrawSpec
  split <;> infer_instance

/-- Draw the late parameters without changing the oracles. -/
def portDrawProtocol (geometry : Geometry) :
    Choreo.OracleScript Unit O (Draws geometry) O (portDrawSpec geometry) Unit Unit := by
  unfold portDrawSpec
  split
  · exact protocol
      input _statement, oracles data
      output (fun _ => 0 : Draws geometry), oracles data
  · exact protocol
      input _statement, oracles data
      verifier sends challenge draws : Draws geometry
      output draws, oracles data

/-- The index of LinkWeights among the hosted members. Native claims have separate outputs.
See crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members. -/
def firstMember (geometry : Geometry) (preceding : ℕ) (family : StraddleFamily) : ℕ :=
  preceding + (((occupiedFamilies geometry.ports).takeWhile (· != family)).map
    fun earlier => (kinds earlier).length).sum

/-- Read a field by its index in the family's single block. -/
def blockField (geometry : Geometry) (preceding : ℕ) (family : StraddleFamily)
    (blocks : List (List F128)) (index : ℕ) : F128 :=
  (blocks.getD (firstMember geometry preceding family) []).getD index 0

/-- Only LinkWeights has a nonempty output vector. Its window includes the lane coordinate. -/
private def memberFields (geometry : Geometry) (family : StraddleFamily) (input : Input geometry)
    (params : Parameters geometry family) (tables : Tables geometry) (kind : MemberKind) :
    (Fin (kind.window geometry family) → F128) →
      Fin (kind.shape geometry family).outputCount → F128 := by
  cases kind
  · exact fieldOutputs input.shared params (tables family)
  all_goals exact fun _ index => Fin.elim0 index

private theorem listed_degrees (geometry : Geometry) (input : Input geometry)
    (draws : Draws geometry)
    (entry : CrossingMember geometry) (listed : entry ∈ crossingMembers geometry input draws)
    (tables : Tables geometry) (round : Fin (entry.kind.window geometry entry.family)) :
    (entry.member.raw tables).degreeOf round ≤
      entry.kind.degrees geometry entry.family round := by
  simp only [crossingMembers, List.mem_flatMap, List.mem_map] at listed
  obtain ⟨family, _, kind, _, rfl⟩ := listed
  exact member_degrees geometry family input (parameters geometry draws family) tables kind round

/-- Host the listed polynomial and target. Each terminal reads its own window and the
shared block at the lane challenge of LinkWeights.
See crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::family_checks. -/
def crossingClaim (geometry : Geometry) (view : O.Data → Tables geometry)
    (input : Input geometry) (draws : Draws geometry) (preceding : ℕ)
    (entry : {e // e ∈ crossingMembers geometry input draws}) : HostedClaim O :=
  let family := entry.val.family
  let params := parameters geometry draws family
  ⟨entry.val.kind.shape geometry family, {
    summand data := entry.val.member.raw (view data)
    degreeOf_summand_le data round :=
      listed_degrees geometry input draws entry.val entry.property (view data) round
    outputs data := memberFields geometry family input params (view data) entry.val.kind
    expectedFinalClaim endpoint :=
      let lane := endpointLane (geometry.recordBits family) endpoint.hostPoint
      entry.val.member.terminal (fieldRead input.shared params lane
        (blockField geometry preceding family endpoint.memberOutputs)) endpoint.windowPoint },
    entry.val.target⟩

/-- Append the occupied crossing members in the precise order of the parameterized list. -/
def hostClaims (geometry : Geometry) (view : O.Data → Tables geometry) (input : Input geometry)
    (draws : Draws geometry) (preceding : List (HostedClaim O)) : List (HostedClaim O) :=
  preceding ++ (crossingMembers geometry input draws).attach.map
    (crossingClaim geometry view input draws preceding.length)

/-- The draws change the members and their targets but leave the transcript shape fixed. -/
theorem hostClaims_shapes (geometry : Geometry) (view : O.Data → Tables geometry)
    (input : Input geometry) (draws : Draws geometry) (preceding : List (HostedClaim O)) :
    claimShapes (hostClaims geometry view input draws preceding) =
      claimShapes preceding ++ crossingShapes geometry := by
  rw [hostClaims, claimShapes, List.map_append, List.map_map]
  refine congrArg (claimShapes preceding ++ ·) ?_
  exact (List.attach_map_val (l := crossingMembers geometry input draws)
    (f := fun e => e.kind.shape geometry e.family)).trans
      (crossingMembers_shapes geometry input draws)

/-- The members indexed by the fixed host shape. -/
def hostMembers (geometry : Geometry) (view : O.Data → Tables geometry)
    (input : Input geometry) (draws : Draws geometry) (preceding : List (HostedClaim O)) :
    Hosted.HostedMembers O (claimShapes preceding ++ crossingShapes geometry) :=
  hostClaims_shapes geometry view input draws preceding ▸
    claimMembers (hostClaims geometry view input draws preceding)

/-- One target per coefficient, native claims first, then record and port claims. -/
def hostTargets (geometry : Geometry) (view : O.Data → Tables geometry)
    (input : Input geometry) (draws : Draws geometry) (preceding : List (HostedClaim O))
    (nativeTargets : Fin shape.claimCount → F128) :
    Fin (shape.claimCount + (claimShapes preceding ++ crossingShapes geometry).length) → F128 :=
  hostClaims_shapes geometry view input draws preceding ▸
    batchTargets (shape := shape) nativeTargets (hostClaims geometry view input draws preceding)

/-- The data needed to construct the ordered tensor claims for the next stage. -/
structure PortOutput (geometry : Geometry) where
  /-- The exact vector drawn before the batch. -/
  draws : Draws geometry
  /-- All host challenges in round order. -/
  hostPoint : List F128
  /-- The field vector sent once per occupied family. Unoccupied families have zeroes. -/
  fields : (family : StraddleFamily) → Fin (fieldPlan geometry family).length → F128

/-- The lane followed by the family's record point, as a suffix of the common host point. -/
def PortOutput.point {geometry : Geometry} (out : PortOutput geometry) (family : StraddleFamily) :
    Fin (geometry.recordBits family + 1) → F128 :=
  Hosted.tailPoint (geometry.recordBits family + 1)
    (Hosted.pointOfChallenges out.hostPoint.length out.hostPoint)

/-- Extract both families from the single checked host output. -/
def portOutput (geometry : Geometry) (draws : Draws geometry)
    (preceding : List (HostedClaim O))
    (out : Hosted.HostOutput shape (claimShapes preceding ++ crossingShapes geometry)) :
    PortOutput geometry where
  draws := draws
  hostPoint := List.ofFn out.1
  fields family index :=
    if geometry.ports.occupied family then
      blockField geometry preceding.length family
        (List.ofFn fun i => List.ofFn (out.2.2.2.1 i)) index.val
    else 0

private theorem point_roundtrip {n m : ℕ} (p : Fin n → F128) :
    Hosted.tailPoint m (Hosted.pointOfChallenges (List.ofFn p).length (List.ofFn p)) =
      Hosted.tailPoint m p := by
  rw [List.length_ofFn]
  suffices Hosted.pointOfChallenges n (List.ofFn p) = p by rw [this]
  funext i
  unfold Hosted.pointOfChallenges
  rw [List.getD_eq_getElem _ _ (by simpa using i.isLt), List.getElem_ofFn]

/-- The packet uses the exact point at which the host asks LinkWeights for the fields. -/
theorem portOutput_point (geometry : Geometry) (draws : Draws geometry)
    (preceding : List (HostedClaim O))
    (out : Hosted.HostOutput shape (claimShapes preceding ++ crossingShapes geometry))
    (family : StraddleFamily) :
    (portOutput (shape := shape) geometry draws preceding out).point family =
      Hosted.tailPoint (geometry.recordBits family + 1) out.1 :=
  point_roundtrip out.1

/-- Even without ports the existing native and record members still run. -/
abbrev portProtocolSpec (geometry : Geometry) (nativeShape : Hosted.NativeShape)
    (preceding : List Hosted.MemberShape) : OracleProtocolSpec :=
  FreeM.append (portDrawSpec geometry) fun _ =>
    FreeM.append (Hosted.hostProtocolSpec nativeShape (preceding ++ crossingShapes geometry))
      fun _ => OracleProtocolSpec.done

/-- Run the parameter phase and the joint host. Require the terminal check to finish here,
then retain the native and record results along with the packet's port data.
See crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports. -/
def portProtocol (geometry : Geometry) (view : O.Data → Tables geometry)
    (native : Hosted.NativePart O shape) (preceding : List (HostedClaim O))
    (nativeTargets : Fin shape.claimCount → F128) :
    Choreo.OracleScript (Input geometry) O (PortOutput geometry ×
      Hosted.HostOutput shape (claimShapes preceding ++ crossingShapes geometry)) O
      (portProtocolSpec geometry shape (claimShapes preceding)) Unit Unit :=
  protocol
    input statement
    run draws, oracles _first : O ← fun _ => portDrawProtocol (O := O) geometry ()
    run result, oracles data : O ← fun _ =>
      Hosted.hostProtocol native (hostMembers geometry view statement draws preceding)
        (hostTargets (shape := shape) geometry view statement draws preceding nativeTargets)
    verifier checks "port terminal has no deferred claim" : result.2.2.2.2.isNone
    output (portOutput (shape := shape) geometry draws preceding result, result), oracles data

/-- The selected index in the full schedule always belongs to LinkWeights. -/
theorem firstMember_shape (geometry : Geometry) (preceding : List (HostedClaim O))
    (family : StraddleFamily) (occupied : geometry.ports.occupied family = true) :
    (claimShapes preceding ++ crossingShapes geometry)[
      firstMember geometry preceding.length family]? =
      some (MemberKind.linkWeights.shape geometry family) := by
  unfold firstMember
  rw [List.getElem?_append_right (by simp [claimShapes]), show (claimShapes preceding).length =
    preceding.length by simp [claimShapes], Nat.add_sub_cancel_left]
  simp only [crossingShapes, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases family with
  | load =>
    change geometry.ports.occupied StraddleFamily.load = true at occupied
    cases geometry.ports.occupied StraddleFamily.store <;> rw [occupied] <;> rfl
  | store =>
    change geometry.ports.occupied StraddleFamily.store = true at occupied
    cases geometry.ports.occupied StraddleFamily.load <;> rw [occupied] <;> rfl

private theorem window_bound {s : Hosted.MemberShape} {shapes : List Hosted.MemberShape}
    (h : s ∈ shapes) : s.windowLength ≤ Hosted.hostRounds shape shapes := by
  induction shapes with
  | nil => simp at h
  | cons a shapes ih =>
    rcases List.mem_cons.mp h with rfl | ht
    · exact le_max_left ..
    · exact le_trans (ih ht) (le_max_right ..)

/-- The first member forces the host to include both the lane and the record suffix. -/
theorem portWindow_le (geometry : Geometry) (preceding : List (HostedClaim O))
    (family : StraddleFamily) (occupied : geometry.ports.occupied family = true) :
    geometry.recordBits family + 1 ≤ Hosted.hostRounds shape
      (claimShapes preceding ++ crossingShapes geometry) :=
  window_bound (shape := shape) (List.mem_iff_getElem?.mpr
    ⟨_, firstMember_shape geometry preceding family occupied⟩)

private theorem block_size {shapes : List Hosted.MemberShape}
    (values : (i : Fin shapes.length) → Fin (shapes.get i).outputCount → F128)
    {j : ℕ} {s : Hosted.MemberShape} (h : shapes[j]? = some s) :
    ((List.ofFn fun i => List.ofFn (values i)).getD j []).length = s.outputCount := by
  obtain ⟨hj, rfl⟩ := List.getElem?_eq_some_iff.mp h
  simp [List.getD_eq_getElem?_getD, hj]

/-- The entire field vector is the block on the wire, with no truncation or padding. -/
theorem portOutput_fields (geometry : Geometry) (draws : Draws geometry)
    (preceding : List (HostedClaim O))
    (out : Hosted.HostOutput shape (claimShapes preceding ++ crossingShapes geometry))
    (family : StraddleFamily) (occupied : geometry.ports.occupied family = true) :
    List.ofFn ((portOutput (shape := shape) geometry draws preceding out).fields family) =
      (List.ofFn fun i => List.ofFn (out.2.2.2.1 i)).getD
        (firstMember geometry preceding.length family) [] := by
  have len := block_size out.2.2.2.1 (firstMember_shape geometry preceding family occupied)
  change _ = (fieldPlan geometry family).length at len
  simp only [portOutput, occupied, ↓reduceIte, blockField]
  exact (show ∀ (xs : List F128) (n : ℕ), xs.length = n →
      (List.ofFn fun i : Fin n => xs.getD i 0) = xs from by
    intro xs n h
    subst n
    simp only [List.getD_eq_get, List.ofFn_get]) _ _ len

/-- The lane used for the public constants is the first coordinate of the packet point. -/
theorem portOutput_lane (geometry : Geometry) (draws : Draws geometry)
    (preceding : List (HostedClaim O))
    (out : Hosted.HostOutput shape (claimShapes preceding ++ crossingShapes geometry))
    (family : StraddleFamily) (occupied : geometry.ports.occupied family = true) :
    endpointLane (geometry.recordBits family) (List.ofFn out.1) =
      (portOutput (shape := shape) geometry draws preceding out).point family 0 := by
  rw [portOutput_point]
  have bound := portWindow_le (shape := shape) geometry preceding family occupied
  have hm : Hosted.hostRounds shape (claimShapes preceding ++ crossingShapes geometry) -
      (geometry.recordBits family + 1) <
      Hosted.hostRounds shape (claimShapes preceding ++ crossingShapes geometry) := by omega
  simp [endpointLane, List.getD_eq_getElem?_getD, hm, Hosted.tailPoint]

private theorem record_suffix {m n : ℕ} (p : Fin n → F128) (h : m + 1 ≤ n) :
    Fin.tail (Hosted.tailPoint (m + 1) p) = Hosted.tailPoint m p := by
  funext j
  simp only [Fin.tail_def, Hosted.tailPoint, Fin.val_succ,
    show n - (m + 1) + (j.val + 1) = n - m + j.val by omega]

/-- The packet point restricts to the exact window used by every hosted member. -/
theorem portOutput_window (geometry : Geometry) (draws : Draws geometry)
    (preceding : List (HostedClaim O))
    (out : Hosted.HostOutput shape (claimShapes preceding ++ crossingShapes geometry))
    (family : StraddleFamily) (occupied : geometry.ports.occupied family = true)
    (kind : MemberKind) :
    kind.windowPoint geometry family
      ((portOutput (shape := shape) geometry draws preceding out).point family) =
      Hosted.tailPoint (kind.window geometry family) out.1 := by
  rw [portOutput_point]
  have ht := record_suffix out.1 (portWindow_le (shape := shape) geometry preceding family occupied)
  cases kind <;> first | rfl | exact ht

private theorem append_empty_attached {α : Type*} {β : Type*} (pre : List β) (xs : List α)
    (f : {x // x ∈ xs} → β) (h : xs = []) :
    pre ++ xs.attach.map f = pre := by
  subst xs
  exact List.append_nil pre

/-- An empty port plan adds no draws, claims or windows to the host. -/
theorem no_ports (geometry : Geometry) (view : O.Data → Tables geometry) (input : Input geometry)
    (draws : Draws geometry) (preceding : List (HostedClaim O))
    (empty : occupiedFamilies geometry.ports = []) :
    portDrawSpec geometry = OracleProtocolSpec.done ∧
    hostClaims geometry view input draws preceding = preceding ∧
    crossingShapes geometry = [] := by
  refine ⟨by simp [portDrawSpec, empty], ?_, by simp [crossingShapes, empty]⟩
  exact append_empty_attached preceding (crossingMembers geometry input draws)
    (crossingClaim (O := O) geometry view input draws preceding.length)
    (by simp [crossingMembers, empty])

/-- The host uses each target once and in the same order as the member list. -/
theorem hostClaims_targets (geometry : Geometry) (view : O.Data → Tables geometry)
    (input : Input geometry) (draws : Draws geometry) (preceding : List (HostedClaim O)) :
    (hostClaims geometry view input draws preceding).map HostedClaim.target =
      preceding.map HostedClaim.target ++
        (crossingMembers geometry input draws).map CrossingMember.target := by
  rw [hostClaims, List.map_append, List.map_map]
  exact congrArg (preceding.map HostedClaim.target ++ ·)
    (List.attach_map_val (l := crossingMembers geometry input draws)
      (f := CrossingMember.target))

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
