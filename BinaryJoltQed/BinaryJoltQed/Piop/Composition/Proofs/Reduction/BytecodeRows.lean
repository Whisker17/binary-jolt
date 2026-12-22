import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Bytecode.Flags
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.BytecodePrice
import BinaryJoltQed.Piop.Composition.Proofs.Position.Native
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.AppendPrice
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeFinish
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrependBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TailShape

/-!
# Public bytecode rows without an integer reservation

The public halt check precedes the address coefficients. All occupied families
share one late vector, with separate relation indices. Every member joins the
host batch even if its record window is empty. The terminal messages consume
no rows, so the next batch starts immediately after the last hosted round.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.BytecodeRows

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1
open Hosted (MemberShape NativeShape hostRounds degreeSchedule hostProtocolSpec
  hostRoundsProtocolSpec hostTerminalProtocolSpec hostRbrError)
open Reduce.Ports (StraddleFamily occupiedFamilies widths_length)
open Reduce.Ports.StraddleFamily (headerFamily)
open Reduce.Ports.Epoch1 (Geometry MemberKind kinds crossingShapes portDrawSpec portProtocolSpec)
open PublicRows (Row rows_append)
open CrossingRegistration.AdmittedShape (Auxiliary dimension)
open Commitment (reader)
open BinaryDraws (price)
open Memory.Bytecode.HostComposition (errors)
open private PublicRows.one_part PublicRows.linear PublicRows.exit_rows from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PublicRows
open private squeeze_rows BinaryDraws.charge from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.Prices
open private CrossingRegistration.scheduled_draws from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.LedgerPrefix
open private Configured.mirror_draws from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.BytecodePrice
open private hosted_degrees_eq from BinaryJoltQed.Piop.Ledger.Proofs.Ports
open private linear_loss nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private countHost countVector from BinaryJoltQed.Piop.Composition.Proofs.Position.Native
open private CrossingRegistration.bytecodeMoves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule

local notation "rows" => PublicRows.rows
local notation "replay" => CrossingRegistration.AdmittedShape.replay

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (a : Auxiliary)

abbrev geo := Geometry.ofPlaced i.frame
abbrev native := addressShape (reader i).admitted
abbrev width := 17 + Memory.Bytecode.addedDraws (reader i).program (bytecodeOccupancy i.frame)

theorem crossings :
    (replay i a).crossings = (occupiedFamilies (geo i).ports).map fun f =>
      (headerFamily f, (geo i).recordBits f) := by
  change ((dimension i.frame .load).map (Spec.StraddleFamily.load, ·)).toList ++
    ((dimension i.frame .store).map (Spec.StraddleFamily.store, ·)).toList =
      (occupiedFamilies (portGeometry i.frame)).map _
  simp only [dimension, occupiedFamilies, StraddleFamily.load, StraddleFamily.store,
    List.filter_cons, List.filter_nil]
  cases (portGeometry i.frame).occupied .load <;>
    cases (portGeometry i.frame).occupied .store <;> rfl

theorem active (g : Geometry) :
    (!(occupiedFamilies g.ports).isEmpty) = (g.ports.occupied .load || g.ports.occupied .store) := by
  cases hl : g.ports.occupied .load <;> cases hs : g.ports.occupied .store <;>
    simp [occupiedFamilies, hl, hs, StraddleFamily.load, StraddleFamily.store]

/-- Configured advice survives even when M has no reservation. The two families
together require a single additional native coefficient.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::present` -/
theorem native_width (off : s.placement.integer = none) :
    (replay i a).bytecodeChallenges = width i := by
  have m := (CrossingRegistration.AdmittedShape.unreserved i a
    (i.placed.integer_none_iff.mp off)).2.2.2.1
  have configured : (replay i a).mConfigured = s.configuration.m := by
    rw [ReplayShape.mConfigured, m]
    cases s.configuration.m <;> rfl
  have scope := i.scope
  simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
  have gf : (replay i a).xgf128 = false := scope.1.1.2
  have cl : (replay i a).zbc = false := scope.1.1.1
  have adv : s.configuration.adv = s.configuration.m := by
    simp [Bytecode.Configuration.adv_eq, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2]
  have occ : (!(replay i a).crossings.isEmpty) =
      ((portGeometry i.frame).occupied .load || (portGeometry i.frame).occupied .store) := by
    rw [crossings, List.isEmpty_map]
    exact active (geo i)
  rw [ReplayShape.bytecodeChallenges, configured, gf, cl, occ, width, TailShape.bytecodeDraws i, adv]
  simp

/-- The ledger uses the selected balanced widths. Each digit has padding and
each digit of width other than one has a mirror. -/
theorem mirrors (f : StraddleFamily) :
    (replay i a).cycleMirrors = (geo i).ports.cycleDrawCount f ∧
    (replay i a).baseMirrors = (geo i).ports.baseDrawCount f :=
  ⟨Configured.mirror_draws i.frame.logT, Configured.mirror_draws i.frame.logKRam⟩

private theorem indexed_groups (fs : List StraddleFamily) (j : ℕ) :
    (((fs.map fun f => (headerFamily f, (geo i).recordBits f)).zipIdx j).flatMap
      fun ((family, records), relation) =>
        group (.linear (replay i a).cycleMirrors) relation ++
        group (.linear (decide (family = .store)).toNat) relation ++
        group (.point records) relation ++ group (.linear 1) relation ++
        group (.linear (replay i a).baseMirrors) relation) =
    (((fs.map (Reduce.Ports.Epoch1.parameterGroups (geo i))).zipIdx j).flatMap
      fun (ks, relation) => ks.flatMap (group · relation)) := by
  induction fs generalizing j with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.map_cons, List.zipIdx_cons, List.flatMap_cons]
    rw [ih]
    congr 1
    rw [(mirrors i a f).1, (mirrors i a f).2]
    simp only [Reduce.Ports.Epoch1.parameterGroups, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.append_assoc]
    cases f <;> rfl

/-- The store is relation zero when it is the only occupied family.
Zero-width groups disappear within their own relation.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
theorem groups :
    (replay i a).portGroups = Ledger.parameterGroups
      ((occupiedFamilies (geo i).ports).map (Reduce.Ports.Epoch1.parameterGroups (geo i))) := by
  rw [ReplayShape.portGroups, crossings]
  exact indexed_groups i a _ 0

private theorem indexed_width (g : Geometry) (fs : List StraddleFamily) (j : ℕ) :
    coordinates (((fs.map (Reduce.Ports.Epoch1.parameterGroups g)).zipIdx j).flatMap
      fun (ks, relation) => ks.flatMap (group · relation)) =
      (fs.map g.familyDrawCount).sum := by
  induction fs generalizing j with
  | nil => rfl
  | cons f fs ih =>
    simp only [List.map_cons, List.zipIdx_cons, List.flatMap_cons, coords_append,
      List.sum_cons, ih]
    simp only [Reduce.Ports.Epoch1.parameterGroups, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, coords_append, group_coordinates, GroupKind.len, Geometry.familyDrawCount,
      Geometry.baseMirrorStart, Geometry.recordPointStart, Geometry.protectionStart, Nat.add_assoc]

theorem late_width : coordinates (replay i a).portGroups = (geo i).drawCount := by
  rw [groups]
  exact indexed_width (geo i) _ 0

theorem family_width (f : StraddleFamily) :
    (geo i).familyDrawCount f = (replay i a).cycleMirrors +
      (decide (headerFamily f = .store)).toNat + i.frame.logRecords f + 1 +
        (replay i a).baseMirrors := by
  rw [(mirrors i a f).1, (mirrors i a f).2]
  cases f <;> rfl

theorem late_loss :
    lateLoss (geo i) = if (replay i a).crossings.isEmpty then 0
      else phaseLoss (replay i a).portGroups := by
  rw [groups, crossings, List.isEmpty_map]
  rfl

private theorem mirror_positive (bits : ℕ) (pos : 0 < bits) :
    0 < mirrorDraws (Spec.straddleWidths bits) := by
  rw [Configured.mirror_draws]
  have h : 0 < Reduce.Ports.pointerChunks bits := by
    unfold Reduce.Ports.pointerChunks
    omega
  let j : Fin (Reduce.Ports.pointerChunks bits) := ⟨0, h⟩
  unfold Reduce.Ports.mirrorDrawCount
  refine lt_of_lt_of_le ?_ (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ j))
  exact Nat.add_pos_left Nat.one_pos _

private theorem loss_max (r : ReplayShape) (hc : 0 < r.cycleMirrors) (hb : 0 < r.baseMirrors) :
    (if r.crossings.isEmpty then 0 else phaseLoss r.portGroups) =
      (r.crossings.map fun (family, m) =>
        m + 3 + (decide (family = .store)).toNat).foldr max 0 := by
  rcases hl : r.load with _ | (_ | load) <;>
    rcases hs : r.store with _ | (_ | store) <;>
    simp [ReplayShape.portGroups, ReplayShape.crossings, hl, hs, group, GroupKind.len,
      hc.ne', hb.ne', phaseLoss, relationBit, GroupKind.loss] <;> omega

/-- Both pointer widths are positive by admission. Their linear groups cost
one each, even when the record point is empty. Only the store adds protection. -/
theorem late_max :
    lateLoss (geo i) = ((replay i a).crossings.map fun (family, m) =>
      m + 3 + (decide (family = .store)).toNat).foldr max 0 := by
  have ht : 0 < s.logT := by
    rw [← (TailShape.readerDimensions i).1]
    exact (reader i).admitted.dims.trace.1
  have hr : 0 < s.logKRam.toNat := by
    rw [← (TailShape.readerDimensions i).2.1]
    exact lt_of_lt_of_le (by decide : 0 < 5) (reader i).admitted.dims.ram.1
  rw [late_loss i a]
  exact loss_max _ (mirror_positive _ ht) (mirror_positive _ hr)

theorem occupied_width (g : Geometry) (on : (occupiedFamilies g.ports).isEmpty ≠ true) :
    0 < g.drawCount := by
  unfold Geometry.drawCount
  cases h : occupiedFamilies g.ports with
  | nil => exact (on (List.isEmpty_iff.mpr h)).elim
  | cons f fs =>
    rw [List.map_cons, List.sum_cons]
    have pos : 0 < g.familyDrawCount f := by
      unfold Geometry.familyDrawCount Geometry.baseMirrorStart
      omega
    exact Nat.add_pos_left pos _

/-- An occupied one-rank family has a zero-bit point but still draws its
bound coefficient. The vector has positive width and positive loss. -/
theorem occupied_loss (g : Geometry) (f : StraddleFamily) (hf : f ∈ occupiedFamilies g.ports) :
    0 < g.drawCount ∧ g.recordBits f + 1 ≤ lateLoss g := by
  refine ⟨occupied_width g ?_, LateParameters.degree_le_loss hf⟩
  intro h
  rw [List.isEmpty_iff.mp h] at hf
  contradiction

def lateRows (g : Geometry) : List Row :=
  if (occupiedFamilies g.ports).isEmpty then []
  else [(g.drawCount, ⟨.draw .ports 0, .binary (lateLoss g)⟩)]

theorem late_rows :
    rows (draw .ports (.phase 1) [(replay i a).portGroups]) = lateRows (geo i) := by
  by_cases h : (occupiedFamilies (geo i).ports).isEmpty = true
  · have zero : coordinates (replay i a).portGroups = 0 := by
      rw [late_width]
      simp [Geometry.drawCount, List.isEmpty_iff.mp h]
    simp [draw, fieldDraw, zero, lateRows, h, PublicRows.rows]
  · rw [PublicRows.one_part .ports (.phase 1) _ rfl,
      squeeze_rows .ports (.phase 1) _ rfl (late_width i a) (occupied_width _ h),
      lateRows, ite_eq_right h, late_loss i a, crossings, List.isEmpty_map, ite_eq_right h]

theorem late_draws (g : Geometry) : BinaryDraws (portDrawSpec g) (lateRows g) := by
  unfold portDrawSpec lateRows
  cases h : (occupiedFamilies g.ports).isEmpty with
  | true => exact .done
  | false => exact .vector (occupied_width g (by rw [h]; decide)) .done

theorem late_price (g : Geometry) :
    price (s := portDrawSpec g) (lateRows g) = parameterErrors g := by
  have draws := late_draws g
  by_cases h : (occupiedFamilies g.ports).isEmpty = true
  · rw [lateRows, ite_eq_left h] at draws
    funext c
    obtain ⟨_, found, _⟩ := draws.price_at c
    simp at found
  · rw [lateRows, ite_eq_right h] at draws ⊢
    exact draws.price_singleton

/-- A lane, when present, is the first coordinate. The empty record suffix
still leaves that lane in the link weights and the access and write members. -/
private theorem member_list (g : Geometry) (f : StraddleFamily) (k : MemberKind) :
    List.ofFn (k.shape g f).degrees =
      (if k.hasLane then [k.degreeAt g f true] else []) ++
        List.replicate (g.recordBits f) (k.degreeAt g f false) := by
  change List.ofFn (fun j : Fin (k.window g f) =>
    k.degreeAt g f (k.hasLane && j.val == 0)) = _
  cases k <;> simp [MemberKind.window, MemberKind.hasLane, List.ofFn_succ, List.ofFn_const]

/-- The four link members precede access, the optional write, bounds and
base OneHot in the joint batch.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::member_relations` -/
theorem family_members (f : StraddleFamily) :
    Ledger.Epoch1.crossingMembers (replay i a).cycleDigits (replay i a).baseDigits
      (headerFamily f) ((geo i).recordBits f) =
      ((kinds f).map fun k => k.shape (geo i) f).map fun m => List.ofFn m.degrees := by
  have cycle : (replay i a).cycleDigits = (geo i).cycleChunks f := widths_length i.frame.logT
  have base : (replay i a).baseDigits = (geo i).baseChunks f := widths_length i.frame.logKRam
  rw [cycle, base]
  cases f <;> simp only [kinds, List.map_cons, List.map_nil, member_list,
    MemberKind.hasLane, MemberKind.degreeAt, Ledger.Epoch1.crossingMembers, headerFamily,
    ↓reduceIte, List.cons_append, List.nil_append] <;> rfl

theorem members (off : s.placement.integer = none) :
    (replay i a).bytecodeMembers =
      (crossingShapes (geo i)).map fun m => List.ofFn m.degrees := by
  have absent := (CrossingRegistration.AdmittedShape.unreserved i a
    (i.placed.integer_none_iff.mp off)).2.2.2.2.1
  have products : (replay i a).products = [] := rfl
  rw [ReplayShape.bytecodeMembers, absent, products, crossings, List.flatMap_map,
    crossingShapes, List.map_flatMap]
  simp only [Option.toList_none, List.map_nil, List.flatMap_nil, List.nil_append]
  apply List.flatMap_congr
  intro f _
  exact family_members i a f

theorem batch_width (g : Geometry) :
    1 + (crossingShapes g).length =
      1 + 7 * (g.ports.occupied .load).toNat + 8 * (g.ports.occupied .store).toNat := by
  cases hl : g.ports.occupied .load <;> cases hs : g.ports.occupied .store <;>
    simp [crossingShapes, occupiedFamilies, hl, hs, StraddleFamily.load, StraddleFamily.store,
      kinds]

private theorem longest (g : Geometry) (f : StraddleFamily) (b : ℕ) :
    ((kinds f).map fun k => k.shape g f).foldr (fun m n => max m.windowLength n) b =
      max (g.recordBits f + 1) b := by
  cases f <;> simp only [kinds, List.map_cons, List.map_nil, List.foldr_cons,
    List.foldr_nil, MemberKind.shape, MemberKind.window] <;> omega

theorem host_length :
    hostRounds (native i) (crossingShapes (geo i)) =
      (occupiedFamilies (geo i).ports).foldr
        (fun f n => max ((geo i).recordBits f + 1) n) s.logKBytecode := by
  have bits : (native i).rounds = s.logKBytecode := (TailShape.readerDimensions i).2.2.2.1
  rw [hostRounds, bits, crossingShapes]
  generalize occupiedFamilies (geo i).ports = fs
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    rw [List.flatMap_cons, List.foldr_append, longest, ih, List.foldr_cons]

/-- Full tail-aligned maximum, with idle degree one and native degree two. -/
theorem degrees (off : s.placement.integer = none) :
    hostedDegrees (replay i a).logKBytecode 2 (replay i a).bytecodeMembers =
      List.ofFn (degreeSchedule (native i) (crossingShapes (geo i))) := by
  have bits : (native i).rounds = (replay i a).logKBytecode :=
    (TailShape.readerDimensions i).2.2.2.1
  rw [members i a off, ← bits]
  exact (hosted_degrees_eq (native i) (crossingShapes (geo i)) 2 (fun _ => rfl)).symm

def roundNodes (ds : List ℕ) : List Ledger.Epoch1.Node :=
  ds.zipIdx.map fun (d, j) => ⟨.round .bytecode j, .binary d⟩

def hostRows (shape : NativeShape) (ss : List MemberShape) : List Row :=
  (shape.claimCount + ss.length, ⟨.draw (.batching .bytecode) 0, .binary 1⟩) ::
    (roundNodes (List.ofFn (degreeSchedule shape ss))).map fun n => (1, n)

private theorem round_rows (b : ℕ) (ms : List (List ℕ)) :
    rows (sumcheck ⟨.bytecode, .binary, b, 2, ms, [], []⟩) =
      (roundNodes (hostedDegrees b 2 ms)).map fun n => (1, n) := by
  have ds : (⟨.bytecode, .binary, b, 2, ms, [], []⟩ : Ledger.Epoch1.Window).degrees =
      hostedDegrees b 2 ms := by
    simp only [Window.degrees, List.getD_nil, Nat.max_zero]
    rw [List.zipIdx_map_fst]
  unfold sumcheck
  split
  · rename_i h
    change (hostedDegrees b 2 ms).isEmpty = true at h
    rw [List.isEmpty_iff.mp h]
    rfl
  · simp only [PublicRows.rows, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      PublicRows.eventRows, Window.nodes, ds, Field.price, roundNodes]

private theorem batch_rows (empty : Bool) (n : ℕ) :
    rows (draw (.batching .bytecode) (if empty then .plain else .phase 1)
      [group (.linear (1 + n)) 0]) =
      [(1 + n, ⟨.draw (.batching .bytecode) 0, .binary 1⟩)] := by
  have priced : (if empty then Guard.plain else .phase 1).priced = true := by
    cases empty <;> rfl
  have pos := Nat.add_pos_left Nat.one_pos n
  rw [PublicRows.one_part _ _ _ priced, squeeze_rows _ _ _ priced
    (group_coordinates (.linear (1 + n)) 0) pos, linear_loss pos.ne']
  rfl

def front (n : ℕ) : Row := (n, ⟨.draw (.challenges .bytecode) 0, .binary 1⟩)

def portRows (g : Geometry) (b : Admitted) : List Row :=
  lateRows g ++ hostRows (addressShape b) (crossingShapes g)

def block := front (width i) :: portRows (geo i) (reader i).admitted

/-- The first event is a check. Neither this event nor the exit contributes
a challenge, and there are no product record draws on this public route.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges` -/
theorem event_split (off : s.placement.integer = none) :
    (replay i a).bytecodeEvents.head? = some (.check .publicHalt) ∧
    rows (replay i a).bytecodeEvents = block i := by
  have products : (replay i a).products = [] := rfl
  have publicMode : (replay i a).committed = false := rfl
  have pos : 0 < width i := Nat.add_pos_left (by decide : 0 < 17) _
  constructor
  · rfl
  · rw [ReplayShape.bytecodeEvents, publicMode, products, native_width i a off]
    simp only [Bool.false_eq_true, ↓reduceIte, List.flatMap_nil, rows_append,
      PublicRows.linear (.challenges .bytecode) (width i) pos, late_rows, batch_rows,
      round_rows, PublicRows.exit_rows]
    rw [degrees i a off, members i a off, List.length_map]
    simp only [show rows [.check .publicHalt] = [] by rfl, show rows [] = [] by rfl,
      List.append_nil, List.nil_append, List.append_assoc, List.cons_append]
    rfl

theorem event_nodes (off : s.placement.integer = none) :
    (replay i a).bytecodeEvents.flatMap Event.nodes = (block i).map Prod.snd := by
  rw [← PublicRows.rows_nodes, (event_split i a off).2]

theorem host_draws (shape : NativeShape) (ss : List MemberShape)
    (pos : 0 < shape.claimCount) : BinaryDraws (hostProtocolSpec shape ss) (hostRows shape ss) := by
  let ns := roundNodes (List.ofFn (degreeSchedule shape ss))
  have size : ns.length = hostRounds shape ss := by
    simp only [ns, roundNodes, List.length_map, List.length_zipIdx, List.length_ofFn]
  have rounds : BinaryDraws (hostRoundsProtocolSpec shape ss) (ns.map fun n => (1, n)) :=
    CrossingRegistration.scheduled_draws _ _ _ _ size
  have terminal : BinaryDraws (hostTerminalProtocolSpec shape ss) [] :=
    .message fun _ => .message fun _ => .done
  have rest := rounds.append terminal
  rw [List.append_nil] at rest
  exact .vector (Nat.add_pos_left pos _) rest

/-- Round j uses the degree at j, including when a lane extends the window
past the native address rounds. -/
theorem host_price (shape : NativeShape) (ss : List MemberShape) :
    price (s := hostProtocolSpec shape ss) (hostRows shape ss) = hostRbrError shape ss := by
  let cost := fun j : ℕ =>
    (((hostRows shape ss)[j]?).map fun row => row.2.price.error).getD 0
  have later (j : Fin (hostRounds shape ss)) :
      cost (1 + j.val) = nodeError (degreeSchedule shape ss j) := by
    simp only [cost, hostRows, Nat.one_add, List.getElem?_cons_succ, List.getElem?_map,
      roundNodes, List.getElem?_zipIdx, List.getElem?_ofFn, j.isLt, ↓reduceDIte,
      Option.map_some, Option.getD_some]
    rfl
  funext c
  rw [Configured.variable_host_cost shape ss cost rfl later c]
  simp only [price, BinaryDraws.prefixPrice, BinaryDraws.charge, List.take_length, cost]

theorem port_draws (g : Geometry) (b : Admitted) :
    BinaryDraws (portProtocolSpec g (addressShape b) []) (portRows g b) := by
  have host := (host_draws (addressShape b) (crossingShapes g) Nat.one_pos).append
    BinaryDraws.done
  rw [List.append_nil] at host
  exact (late_draws g).append host

theorem port_price (g : Geometry) (b : Admitted) :
    price (s := portProtocolSpec g (addressShape b) []) (portRows g b) =
      CheckedPorts.portErrors g b := by
  have host := (host_draws (addressShape b) (crossingShapes g) Nat.one_pos).price_done
  rw [host_price] at host
  have combined := (late_draws g).price_append
    (FreeM.append (hostProtocolSpec (addressShape b) (crossingShapes g)) fun _ =>
      OracleProtocolSpec.done) (hostRows (addressShape b) (crossingShapes g))
  rw [late_price, host] at combined
  exact combined

/-- The exact first window in BytecodeFinish.schedule. -/
abbrev moves := CrossingRegistration.bytecodeMoves (reader i).program i.frame

theorem draws : BinaryDraws (moves i).spec (block i) := by
  have tail := (port_draws (geo i) (reader i).admitted).append BinaryDraws.done
  rw [List.append_nil] at tail
  have pos : 0 < width i := Nat.add_pos_left (by decide : 0 < 17) _
  exact .vector pos tail

def hasPorts (g : Geometry) := !(occupiedFamilies g.ports).isEmpty

abbrev rounds := hostRounds (native i) (crossingShapes (geo i))

theorem length : (block i).length = 2 + (hasPorts (geo i)).toNat + rounds i := by
  have len (g : Geometry) : (lateRows g).length = (hasPorts g).toNat := by
    unfold lateRows hasPorts
    cases (occupiedFamilies g.ports).isEmpty <;> rfl
  simp only [block, portRows, List.length_cons, List.length_append, len, hostRows,
    List.length_map, roundNodes, List.length_zipIdx, List.length_ofFn]
  change (hasPorts (geo i)).toNat + (rounds i + 1) + 1 = _
  omega

private theorem late_count (g : Geometry) : Count (portDrawSpec g) (hasPorts g).toNat := by
  unfold portDrawSpec hasPorts
  cases h : (occupiedFamilies g.ports).isEmpty with
  | true => exact .done
  | false => exact countVector (occupied_width g (by rw [h]; decide)) .done

/-- Count also checks that every message type is inhabited and that all
the charged receivers have at least two possible outcomes. -/
theorem count : Count (moves i).spec (2 + (hasPorts (geo i)).toNat + rounds i) := by
  have host := countHost (native i) (crossingShapes (geo i)) Nat.one_pos
  have port := (late_count (geo i)).append (host.append Count.done)
  have pos : 0 < width i := Nat.add_pos_left (by decide : 0 < 17) _
  have all := countVector pos (port.append Count.done)
  rw [show 2 + (hasPorts (geo i)).toNat + rounds i =
    1 + ((hasPorts (geo i)).toNat + (1 + rounds i + 0) + 0) by omega]
  exact all

def label (on : Bool) : NodeId → Option PhaseId
  | .draw (.challenges .bytecode) 0 => some ⟨.memoryBytecode, 0, .draw 0⟩
  | .draw .ports 0 => some ⟨.memoryBytecode, 0, .draw 1⟩
  | .draw (.batching .bytecode) 0 => some ⟨.memoryBytecode, 0, .draw (1 + on.toNat)⟩
  | .round .bytecode j => some ⟨.memoryBytecode, 0, .round j⟩
  | _ => none

def ids := hostedIds .memoryBytecode (2 + (hasPorts (geo i)).toNat) (rounds i)

private theorem round_labels (ds : List ℕ) (on : Bool) :
    ((roundNodes ds).map fun n => (1, n)).map (fun r => label on r.2.id) =
      (List.range ds.length).map fun j => some (⟨.memoryBytecode, 0, .round j⟩ : PhaseId) := by
  rw [List.range_eq_range', ← List.zipIdx_map_snd 0 ds]
  simp only [roundNodes, List.map_map, Function.comp_def]
  rfl

theorem labels :
    (block i).map (fun r => label (hasPorts (geo i)) r.2.id) = (ids i).map some := by
  simp only [block, portRows, hostRows, List.map_cons, List.map_append, round_labels,
    List.length_ofFn, ids, hostedIds]
  simp only [List.map_map, Function.comp_def]
  unfold lateRows hasPorts
  cases (occupiedFamilies (geo i).ports).isEmpty <;> rfl

theorem spells :
    Spells (PhaseMap.hosted (spec := (moves i).spec) .memoryBytecode
      (2 + (hasPorts (geo i)).toNat)) (ids i) :=
  (count i).hosted .memoryBytecode

variable (off : s.placement.integer = none) (route : Straddle.Family → ℕ → ℕ)
    (xs : CrossingRegistration.Selections i.frame)

abbrev selected := (CrossingRegistration.ResumeCycles.plan off i route xs).source

/-- This is the phase map of withBytecode for every output continuation.
No successful halt check or terminal equation is required. -/
theorem withBytecode_names
    (y : CycleResult (CrossingRegistration.ResumeCycles.plan off i route xs).host
      (selected i off route xs).links (CrossingRegistration.ResumeCycles.placement i))
    (claims : MemoryClaims (geometry := portGeometry i.frame) (reader i).program
      (Original.table i.frame (reader i).admitted)
      ((Crossings.fromRouter y.after).sources (selected i off route xs).records))
    (rest : (selected i off route xs).BytecodeResult [] → Batches (Original.bundle i.frame))
    (later : List PhaseId) (names : ∀ out, (rest out).Names later) :
    ((selected i off route xs).withBytecode y claims [] rest).Names (ids i ++ later) :=
  .step (spells i) names

/-- The native draw, late parameters and scheduled host all use the errors
of the checked script at the same challenge nodes. -/
theorem bytecode_price :
    price (s := (moves i).spec) (block i) =
      CheckedPorts.bytecodeErrors (selected i off route xs) := by
  let first := OracleProtocolSpec.challenge (Fin (width i) → F128) OracleProtocolSpec.done
  have one : BinaryDraws first [front (width i)] :=
    .vector (Nat.add_pos_left (by decide : 0 < 17) _) .done
  have start : price (s := first) [front (width i)] =
      fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
    one.price_singleton.trans (funext fun _ => nodeError_one)
  have tail := (port_draws (geo i) (reader i).admitted).price_done
  rw [port_price] at tail
  have joined := one.price_append
    (FreeM.append (portProtocolSpec (geo i) (native i) []) fun _ => OracleProtocolSpec.done)
    (portRows (geo i) (reader i).admitted)
  rw [start, tail] at joined
  exact joined

/-- A concrete location, width, label and cost for every receiver, independently
of the preceding checks and the particular selection. -/
theorem receiver (c : ChallengeNode oracleRoles (moves i).spec) :
    ∃ row, (rows (replay i a).bytecodeEvents)[PhaseMap.localIndex c]? = some row ∧
      BinarySample ((challengeSpec oracleRoles (moves i).spec).Range c) row.1 ∧
      ¬ Subsingleton ((challengeSpec oracleRoles (moves i).spec).Range c) ∧
      label (hasPorts (geo i)) row.2.id =
        PhaseMap.hosted .memoryBytecode (2 + (hasPorts (geo i)).toNat) c ∧
      CheckedPorts.bytecodeErrors (selected i off route xs) c = row.2.price.error := by
  obtain ⟨row, found, sample, paid⟩ := (draws i).price_at c
  rw [(event_split i a off).2, ← bytecode_price i off route xs]
  refine ⟨row, found, sample, sample.charged, ?_, paid⟩
  have eq := congrArg (fun l : List (Option PhaseId) => l[PhaseMap.localIndex c]?) (labels i)
  have lookup := ((spells i).lookup c).2 sample.charged
  rw [← ((draws i).sample_at c).1] at lookup
  simp only [List.getElem?_map, found, Option.map_some, ← lookup] at eq
  apply Option.some.inj
  exact eq

/-- Conversely every row has exactly one receiver on each path, even when
an earlier check fails. No terminal message uses a second copy of a row. -/
theorem ordered (path : Path (moves i).spec) {j : ℕ} {row : Row}
    (found : (rows (replay i a).bytecodeEvents)[j]? = some row) :
    ∃! c : ChallengeNode oracleRoles (moves i).spec,
      c ∈ challengeNodesOn oracleRoles (moves i).spec path ∧ PhaseMap.localIndex c = j ∧
      BinarySample ((challengeSpec oracleRoles (moves i).spec).Range c) row.1 ∧
      CheckedPorts.bytecodeErrors (selected i off route xs) c = row.2.price.error := by
  have bound : j < (ids i).length := by
    rw [(event_split i a off).2] at found
    have lt := (List.getElem?_eq_some_iff.mp found).choose
    rw [length i] at lt
    simpa only [ids, hostedIds, List.length_append, List.length_map, List.length_range] using lt
  obtain ⟨c, ⟨mem, _, idx⟩, unique⟩ := (spells i).ordered path j bound
  have pos := ((draws i).sample_at c).1.trans idx
  obtain ⟨entry, atIndex, sample, _, _, cost⟩ := receiver i a off route xs c
  rw [pos, found] at atIndex
  obtain rfl := Option.some.inj atIndex
  refine ⟨c, ⟨mem, pos, sample, cost⟩, ?_⟩
  rintro d ⟨onPath, hd, sampled, _⟩
  exact unique d ⟨onPath, sampled.charged, ((draws i).sample_at d).1.symm.trans hd⟩

/-- There is no condition on the following tree or on the supplied rows.
Its local index starts again at zero. -/
theorem price_append (q : OracleProtocolSpec) (ys : List Row) :
    price (s := FreeM.append (moves i).spec fun _ => q)
      (rows (replay i a).bytecodeEvents ++ ys) =
    errors (CheckedPorts.bytecodeErrors (selected i off route xs)) (price (s := q) ys) := by
  rw [(event_split i a off).2, (draws i).price_append q ys, bytecode_price i off route xs]
  rfl

/-- Specialize the cut to the original finish, leaving exactly the prices
of the final reduction and opening to be identified. -/
theorem finish_split (ys : List Row) :
    let src := selected i off route xs
    price (s := (BytecodeFinish.schedule src).spec) (rows (replay i a).bytecodeEvents ++ ys) =
      errors (CheckedPorts.bytecodeErrors src)
        (price (s := (BytecodeFinish.lastWindow src).spec) ys) := by
  intro src
  exact price_append i a off route xs (BytecodeFinish.lastWindow src).spec ys

/-- The same split with a suffix that may stop early or contain singleton draws.
Only lookup safety in that suffix depends on a remaining budget. -/
theorem prepend {q : OracleProtocolSpec} (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (FreeM.append (moves i).spec fun _ => q))
    (ns : List Ledger.Epoch1.Node) :
    let budget := (replay i a).bytecodeEvents.flatMap Event.nodes ++ ns
    (PathBudget.Fits u ns → PathBudget.Fits w budget) ∧
      PathBudget.atNode w budget =
        errors (CheckedPorts.bytecodeErrors (selected i off route xs)) (PathBudget.atNode u ns) := by
  intro budget
  unfold budget
  rw [event_nodes i a off, PathBudget.atNode_prepend_binary u w (draws i) ns,
    bytecode_price i off route xs]
  exact ⟨PathBudget.prepend_binary u w _ ns (draws i), rfl⟩

end BinaryJoltQed.Piop.Composition.Epoch1.BytecodeRows
