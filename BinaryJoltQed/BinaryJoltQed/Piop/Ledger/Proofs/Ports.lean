import BinaryJoltQed.Piop.Ledger.Statements.Ports
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DegreeBounds

/-!
# Proofs of agreement of the port rounds with the ledger

## Main definitions

* `ledgerFamily` maps port families back to the ledger catalogue.

## Main results

* `port_lane_degree_le`: `PortLaneDegreeLe`.
* `port_schedule_eq`: `PortScheduleEq`.
-/

namespace BinaryJoltQed.Piop.Ledger

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Reduce.Ports

/-! ### Lane degrees -/

variable {oracle : OracleBundle} {geometry : PortGeometry} {family : StraddleFamily}

/-- Only the low RAM digit uses the lane. With no address bits there are no head terms.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::head_scope` -/
private theorem head_lane_le (reads : PointerReads geometry family) : reads.headLaneDegree ≤ 1 := by
  by_cases h : 0 < geometry.logRamWords
  · exact (laneDegree geometry family reads h).1.le
  · have empty : reads.headTermCount = 0 := by
      change (geometry.logRamWords + 3) / 4 = 0
      omega
    exact Finset.sup_le fun t _ => False.elim (by have := t.isLt; omega)

/-- The higher address digits are fixed in the lane, so the port summands are quadratic
at most in that variable. -/
theorem port_lane_degree_le : PortLaneDegreeLe := by
  intro oracle geometry reads view input draws family hFamily claim hClaim data round
  have bounded : Bounded claim.1 data :=
    allBounds (O := oracle) geometry family (reads family) view input
      (familyParameters geometry draws family) data claim hClaim
  rw [bounded.raw]
  have lane := head_lane_le (reads family)
  dsimp only [scopedPortDegrees, scopedPortShape]
  split
  · next hScope =>
      obtain ⟨hLength, hFirst, hLarge⟩ := hScope
      simp only [familyMemberClaims, List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false] at hClaim
      rcases hClaim with ((hMain | hWrite) | hLast)
      · rcases hMain with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          try exact False.elim (Nat.succ_ne_self (geometry.recordBits family) hLength.symm)
        · dsimp only [linkWeightsMember, columnMember] at hLarge
          split at hLarge
          · contradiction
          · next hNe => exact False.elim (hNe (Fin.ext hFirst))
        · dsimp only [portTableMember, columnMember] at hLarge
          split at hLarge
          · contradiction
          · next hNe => exact False.elim (hNe (Fin.ext hFirst))
        · dsimp only [portAccessMember, columnMember] at hLarge
          split at hLarge
          · exact False.elim (hLarge.not_ge (Nat.add_le_add_left lane 1))
          · next hNe => exact False.elim (hNe (Fin.ext hFirst))
      · cases family with
        | load => simp [writeMemberClaims] at hWrite
        | store =>
          simp only [writeMemberClaims, List.mem_singleton] at hWrite
          subst claim
          dsimp only [portWriteMember, columnMember] at hLarge
          split at hLarge
          · exact False.elim (hLarge.not_ge (Nat.add_le_add_left lane 1))
          · next hNe => exact False.elim (hNe (Fin.ext hFirst))
      · rcases hLast with rfl | rfl <;>
          exact False.elim (Nat.succ_ne_self (geometry.recordBits family) hLength.symm)
  · exact bounded round

-- keep: (c) a singleton port with two RAM digits needs no extra lane hypothesis.
example :
    let g : PortGeometry := ⟨4, 8, fun _ => 1, fun _ => true⟩
    ∀ (view : oracle.Data → PortTables g) (input : PortInput g) (draws : ParameterDraws g),
      PortDegreesRespected (oracle := oracle) g (pointerReads g) view input draws :=
  port_lane_degree_le (oracle := oracle) _ _

/-! ### Member windows -/

/-- A record-only window keeps its constant degree, even in its first round. -/
private theorem record_window (bits degree outputs : ℕ) (hPositive : ∀ _ : Fin bits, 0 < degree) :
    List.ofFn (n := bits) (scopedPortShape bits
      ⟨bits, fun _ => degree, hPositive, outputs, false⟩).degrees =
      List.replicate bits degree := by
  simp [scopedPortShape, List.ofFn_const]

/-- Scoping caps just the leading degree of a lane-and-record window. -/
private theorem lane_window (bits lane record outputs : ℕ)
    (hPositive : ∀ i : Fin (bits + 1), 0 < if i = 0 then lane else record) :
    List.ofFn (n := bits + 1) (scopedPortShape bits
      ⟨bits + 1, fun i => if i = 0 then lane else record, hPositive, outputs, false⟩).degrees =
      min lane 2 :: List.replicate bits record := by
  dsimp only [scopedPortShape]
  rw [List.ofFn_succ]
  by_cases h : 2 < lane
  · simp [h, min_eq_right h.le, List.ofFn_const]
    rfl
  · simp [h, min_eq_left (le_of_not_gt h), List.ofFn_const]

/-- The maximum length of a nonempty family of equal-length products is that length. -/
private theorem sup_factor_count {count : ℕ} (hCount : 0 < count) {lengths : Fin count → ℕ}
    {digits : ℕ} (hLengths : ∀ i, lengths i = digits) :
    Finset.univ.sup lengths = digits := by
  rw [show lengths = fun _ => digits from funext hLengths]
  exact Finset.sup_const ⟨⟨0, hCount⟩, Finset.mem_univ _⟩ _

/-- Translate the two port constructors back to the family names used by the ledger. -/
private def ledgerFamily : StraddleFamily → Spec.StraddleFamily
  | .load => .load
  | .store => .store

/-- The selected cycle and RAM product lengths give the ledger windows in member order. -/
private theorem family_windows {shape : Spec.Shape}
    {reads : (f : StraddleFamily) → PointerReads geometry f}
    (hSelected : SelectedPortReads shape geometry reads)
    (view : oracle.Data → PortTables geometry) (input : PortInput geometry)
    (parameters : FamilyParameters geometry family) (hFamily : family ∈ occupiedFamilies geometry) :
    (familyMemberClaims (O := oracle) geometry family (reads family) view input parameters).map
        (fun claim => List.ofFn (scopedPortDegrees claim.1)) =
      straddleDegrees shape (ledgerFamily family) (geometry.recordBits family) := by
  obtain ⟨hCycles, hRam, _, hReads⟩ := hSelected
  obtain ⟨hCycle, hBase, hPos, hTerms, hFactors, hProducts, hCarries⟩ := hReads family hFamily
  have hHead : (reads family).headDegree = (geometry.shape family).baseChunks :=
    sup_factor_count (hTerms.symm ▸ hPos) hFactors
  have hCarry := sup_factor_count (show 0 < (reads family).carryProductCount by omega) hCarries
  have hLane : (reads family).headLaneDegree = 1 := by
    change 0 < (geometry.logRamWords + 3) / 4 at hPos
    exact (laneDegree geometry family (reads family) (by omega)).1
  rw [hCycles] at hCycle
  rw [hRam] at hBase
  cases family <;>
    simp only [scopedPortDegrees, familyMemberClaims, writeMemberClaims, List.map_append, List.map_cons,
      List.map_nil, linkWeightsMember, linkCountMember, linkTableMember, oneHotMember,
      groupFlagsMember, portTableMember, portAccessMember, portWriteMember, portBoundsMember,
      portOneHotMember, columnMember, record_window, lane_window, straddleDegrees, ledgerFamily] <;>
    simp only [hLane] <;>
    simp only [hHead, hCarry, hCycle, hBase, ite_true] <;> rfl

/-- Projecting the scoped claims preserves the selected order of families and their windows. -/
private theorem port_windows {shape : Spec.Shape}
    {reads : (f : StraddleFamily) → PointerReads geometry f}
    (hSelected : SelectedPortReads shape geometry reads)
    (view : oracle.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry)
    (hDegrees : PortDegreesRespected (oracle := oracle) geometry reads view input draws) :
    (scopedPortClaims (oracle := oracle) geometry reads view input draws hDegrees).map
        (fun claim => List.ofFn claim.shape.degrees) =
      (occupiedStraddles shape).flatMap fun entry => straddleDegrees shape entry.1 entry.2 := by
  let windows := fun entry : StraddleFamily × ℕ =>
    straddleDegrees shape (ledgerFamily entry.1) entry.2
  have hFamilies := congrArg (List.flatMap windows) hSelected.2.2.1
  rw [List.flatMap_map, List.flatMap_map] at hFamilies
  have hPort : ∀ f : Spec.StraddleFamily, ledgerFamily f.port = f := by
    intro f
    cases f <;> rfl
  simp only [windows, hPort] at hFamilies
  rw [← hFamilies, scopedPortClaims, List.map_flatMap]
  simp only [List.flatMap_def, List.map_map, Function.comp_def]
  congr 1
  refine Eq.trans ?_ (List.attach_map_val (l := occupiedFamilies geometry)
    (f := fun f => straddleDegrees shape (ledgerFamily f) (geometry.recordBits f)))
  refine List.map_congr_left fun f _ => ?_
  rw [← family_windows (oracle := oracle) hSelected view input
    (familyParameters geometry draws f.val) f.property]
  let claims := familyMemberClaims (O := oracle) geometry f.val (reads f.val) view input
    (familyParameters geometry draws f.val)
  let window := fun claim : PortMember oracle geometry f.val × F128 =>
    List.ofFn (scopedPortDegrees claim.1)
  change (claims.attach.zipIdx.map fun entry => window entry.1.val) = claims.map window
  have indexed := congrArg (List.map fun claim : {claim // claim ∈ claims} => window claim.val)
    (List.zipIdx_map_fst 0 claims.attach)
  rw [List.map_map, List.attach_map_val] at indexed
  exact indexed

/-- Turning a window into a list preserves its padded degree at every host round. -/
private theorem padded_ofFn (total rounds : ℕ) (degrees : Fin rounds → ℕ) (round : ℕ) :
    Hosted.paddedDegree total (List.ofFn degrees).length (List.ofFn degrees).get round =
      Hosted.paddedDegree total rounds degrees round := by
  unfold Hosted.paddedDegree
  have hLength := List.length_ofFn (f := degrees)
  split <;> split
  · simp
  · omega
  · omega
  · rfl

/-- The host and ledger fold the same padded degrees over the longest window. -/
private theorem hosted_degrees_eq (native : Hosted.NativeShape) (members : List Hosted.MemberShape)
    (degree : ℕ) (hNative : ∀ round, native.degrees round = degree) :
    List.ofFn (Hosted.degreeSchedule native members) =
      hostedDegrees native.rounds degree (members.map fun member => List.ofFn member.degrees) := by
  unfold Hosted.degreeSchedule
  simp only [hostedDegrees, List.foldr_map, List.length_ofFn, padded_ofFn,
    Hosted.hostRounds, show native.degrees = fun _ => degree from funext hNative]
  rfl

/-- The scoped port windows and the merged bytecode rounds have the ledger's degrees. -/
theorem port_schedule_eq : PortScheduleEq := by
  intro shape oracle geometry reads hSelected view input draws
  have hDegrees := port_lane_degree_le (oracle := oracle) geometry reads view input draws
  refine ⟨hDegrees, ?_⟩
  intro ports schedule records hRecords members
  have hWindows : members.map (fun member => List.ofFn member.degrees) =
      schedule.hosted .memoryBytecode := by
    rw [show members = records ++ ports.map HostedClaim.shape from rfl,
      List.map_append, hRecords, List.map_map]
    exact congrArg (_ ++ ·) (port_windows (oracle := oracle) hSelected view input draws hDegrees)
  refine ⟨hWindows, ?_⟩
  intro native hRounds hNative
  rw [hosted_degrees_eq native members 2 hNative, hRounds, hWindows]

end BinaryJoltQed.Piop.Ledger
