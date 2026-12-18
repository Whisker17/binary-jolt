import BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
import BinaryJoltQed.Piop.Ledger.Proofs.Statements
import BinaryJoltQed.Piop.Ledger.Proofs.Ports
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Host

/-!
# Prices for the configured bytecode batch

The ledger and the verifier use the same per-round maximum of padded window
degrees. The bit layout also gives identical mirror draw counts and hence
the same loss for the optional port parameter challenge.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Verifier.Transcript Integer.Bridge Reduce.Ports
  PFunctor FreeM Ledger

open scoped ENNReal NNReal
open private nodeError_one phasePrice_of_mem from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private occupied_eq port_draws from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
open private hosted_degrees_eq from BinaryJoltQed.Piop.Ledger.Proofs.Ports

private theorem scheduled_round_cost (bound : ℕ) (left : ℕ → ℕ) (n : ℕ)
    (shape : NativeShape) (ss : List MemberShape)
    (c : ChallengeNode oracleRoles (FreeM.append (scheduledSumcheckProtocolSpec bound left n)
      fun _ => hostTerminalProtocolSpec shape ss)) :
    PhaseMap.localIndex c < n ∧
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scheduledSumcheckProtocolSpec bound left n)
      (fun _ => hostTerminalProtocolSpec shape ss)
      (scheduledRbrError bound left n) (fun _ _ => 0) c =
        nodeError (left (n - 1 - PhaseMap.localIndex c)) := by
  induction n with
  | zero =>
    rcases c with ⟨_ | ⟨_, _ | ⟨_,e⟩⟩, h⟩
    · exact nomatch h
    · exact nomatch h
    · cases e
  | succ n ih =>
    rcases c with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change (((left n : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = nodeError (left n)
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0),
        ENNReal.coe_natCast, ENNReal.coe_natCast]
      rfl
    · let next : ChallengeNode oracleRoles
          (FreeM.append (scheduledSumcheckProtocolSpec bound left n)
          fun _ => hostTerminalProtocolSpec shape ss) := ⟨child,h⟩
      obtain ⟨lt, eq⟩ := ih next
      change 0 + (1 + PhaseMap.localIndex next) < n + 1 ∧
        _ = nodeError (left (n + 1 - 1 - (0 + (1 + PhaseMap.localIndex next))))
      rw [show n + 1 - 1 - (0 + (1 + PhaseMap.localIndex next)) =
        n - 1 - PhaseMap.localIndex next by omega]
      exact ⟨by omega, eq⟩

/-- The batching draw and each scheduled Sum-check round use the host's own
degree, even if the longest window belongs to a hosted member. -/
theorem variable_host_cost (shape : NativeShape) (ss : List MemberShape) (f : ℕ → ℝ≥0∞)
    (first : f 0 = nodeError 1)
    (later : ∀ i, f (1 + i.val) = nodeError (degreeSchedule shape ss i))
    (c : ChallengeNode oracleRoles (hostProtocolSpec shape ss)) :
    hostRbrError shape ss c = f (PhaseMap.localIndex c) := by
  rcases c with ⟨_ | ⟨⟨⟩, n⟩, h⟩
  · exact nodeError_one.symm.trans first.symm
  · let node : ChallengeNode oracleRoles (FreeM.append (hostRoundsProtocolSpec shape ss)
        fun _ => hostTerminalProtocolSpec shape ss) := ⟨n,h⟩
    obtain ⟨hi, eq⟩ := scheduled_round_cost (hostDegreeBound shape ss)
      (degreeLeftOf (degreeSchedule shape ss)) (hostRounds shape ss) shape ss node
    refine eq.trans ?_
    rw [degreeLeftOf, dite_eq_left (by omega)]
    exact (congrArg (nodeError ∘ degreeSchedule shape ss) (Fin.ext (by
      change hostRounds shape ss - 1 - (hostRounds shape ss - 1 - PhaseMap.localIndex node) =
        PhaseMap.localIndex node
      omega))).trans (later ⟨PhaseMap.localIndex node, hi⟩).symm

/-- The occurrence of a per-round degree in a ledger list. -/
theorem degree_mem (batch : Ledger.Batch) (label : String) {n : ℕ} (d : Fin n → ℕ)
    (i : Fin n) :
    (⟨⟨batch,0,.round i.val⟩, label, .binary (d i)⟩ : Phase) ∈
      roundPhases batch 0 label ((List.ofFn d).map .binary) := by
  apply List.mem_map.mpr
  refine ⟨(.binary (d i), i.val), ?_, rfl⟩
  simpa using List.getElem_mem (l := List.zipIdx ((List.ofFn d).map Price.binary))
    (n := i.val) (by simp)


variable {s : Spec.Shape} {O : OracleBundle}

private theorem mirror_draws (n : ℕ) :
    mirrorDraws (Spec.straddleWidths n) = mirrorDrawCount
      (fun i : Fin (pointerChunks n) => digitWidth n i != 1) := by
  let v := pointerWidths n
  have h : v.length = pointerChunks n := widths_length n
  change mirrorDrawCount (fun i : Fin v.length => v.get i != 1) = _
  unfold mirrorDrawCount
  refine Fintype.sum_equiv (finCongr h) _ _ (fun i => ?_)
  simp [digitWidth, ← show v = pointerWidths n from rfl]

private theorem parameter_groups (s : Spec.Shape) :
    (ScheduleInputs.ofShape s).ports = parameterGroups
      ((occupiedFamilies (headerPorts s)).map (familyParameterGroups (headerPorts s))) := by
  simp only [ScheduleInputs.ofShape, occupied_eq, List.map_map]
  refine congrArg parameterGroups (List.map_congr_left fun f _ => ?_)
  cases f <;> simp only [Function.comp_apply, straddleParameters, mirror_draws,
    familyParameterGroups, StraddleFamily.headerFamily] <;> rfl

theorem bytecode_mem {p : Phase}
    (h : p ∈ memoryBytecodePhases (BaseParameters.ofShape s)
      (ScheduleInputs.ofShape s).ports ((ScheduleInputs.ofShape s).hosted .memoryBytecode)) :
    bridgeCharge s (some p.id) = p.error := by
  have mem : p ∈ ledger s (ScheduleInputs.ofShape s) := by
    simp only [ledger, List.mem_append]
    tauto
  simp [bridgeCharge, phasePrice_of_mem mem, Phase.error]

theorem bytecode_draws (s : Spec.Shape) :
    let g := headerPorts s
    let active := !(occupiedFamilies g).isEmpty
    bridgeCharge s (some ⟨.memoryBytecode,0,.draw 0⟩) = nodeError 1 ∧
    (active = true → bridgeCharge s (some ⟨.memoryBytecode,0,.draw 1⟩) =
      nodeError (parameterLoss g)) ∧
    bridgeCharge s (some ⟨.memoryBytecode,0,.draw (1 + active.toNat)⟩) = nodeError 1 := by
  intro g active
  let ports := (ScheduleInputs.ofShape s).ports
  have h := port_draws s
  change ([binaryDraw "memory.bytecode folding" 1] ++
    (if ports.isEmpty then [] else [groupDraw "reduce.ports parameters" ports]) ++
    [binaryDraw "memory.bytecode batching" 1]).length = 2 + active.toNat at h
  refine ⟨?_, ?_, ?_⟩
  · apply bytecode_mem (p := ⟨⟨.memoryBytecode,0,.draw 0⟩,"memory.bytecode folding",.binary 1⟩)
    apply List.mem_append_left
    cases ports.isEmpty <;> simp [drawPhases, List.zipIdx_cons, binaryDraw]
  · intro on
    have nonempty : ports.isEmpty = false := by
      cases he : ports.isEmpty <;> simp [he, on] at *
    have loss : phaseLoss ports = parameterLoss g := by
      have ne : (occupiedFamilies g).isEmpty = false := by simpa only [active, Bool.not_eq_true'] using on
      simp only [ports, parameter_groups, parameterLoss, ne, Bool.false_eq_true, ↓reduceIte, g]
    rw [← loss]
    apply bytecode_mem (p :=
      ⟨⟨.memoryBytecode,0,.draw 1⟩,"reduce.ports parameters",.binary (phaseLoss ports)⟩)
    apply List.mem_append_left
    rw [ite_eq_right (show ¬ (ScheduleInputs.ofShape s).ports.isEmpty = true by
      change ¬ ports.isEmpty = true
      rw [nonempty]; decide)]
    exact .tail _ (.head _)
  · apply bytecode_mem (p :=
      ⟨⟨.memoryBytecode,0,.draw (1 + active.toNat)⟩,"memory.bytecode batching",.binary 1⟩)
    apply List.mem_append_left
    dsimp only [ports] at h
    split at h <;> rename_i ht <;> simp only [ht, ↓reduceIte] <;>
      cases he : active <;> simp only [he] at h
    · exact .tail _ (.head _)
    · exact (show (2 : ℕ) ≠ 3 by decide) h |>.elim
    · exact (show (3 : ℕ) ≠ 2 by decide) h |>.elim
    · exact .tail _ (.tail _ (.head _))


private theorem lane_degrees (bits lane rest : ℕ) :
    List.ofFn (fun i : Fin (bits + 1) => if i = 0 then lane else rest) =
      lane :: List.replicate bits rest := by
  simp [List.ofFn_succ, List.ofFn_const]

private theorem head_degree {g : PortGeometry} {f : StraddleFamily} (r : PointerReads g f)
    (ram : 0 < g.logRamWords) : r.headDegree = pointerChunks g.logRamWords ∧
    r.headLaneDegree = 1 ∧ Finset.univ.sup r.carryFactorCount = pointerChunks g.logRamWords := by
  have pos : 0 < pointerChunks g.logRamWords := by unfold pointerChunks; omega
  have nonempty : (Finset.univ : Finset (Fin r.headTermCount)).Nonempty :=
    ⟨⟨0, pos⟩, Finset.mem_univ _⟩
  have lane (t : Fin r.headTermCount) :
      (Finset.univ.filter fun i => r.headUsesLane t i) = {⟨0, pos⟩} := by
    ext i
    simp [PointerReads.headUsesLane, Fin.ext_iff]
  refine ⟨Finset.sup_const nonempty _, ?_, Finset.sup_const ⟨⟨0, Nat.zero_lt_one⟩,
    Finset.mem_univ _⟩ _⟩
  simp only [PointerReads.headLaneDegree, lane, Finset.card_singleton]
  exact Finset.sup_const nonempty _

/-- The planned port reports use the exact ledger degrees, including the lane
in the first round of each two-word member. -/
theorem planned_port_degrees (hr : 0 < s.logKRam.toNat) :
    (plannedPorts (headerPorts s)).map (fun m => List.ofFn m.degrees) =
      (occupiedStraddles s).flatMap fun f => straddleDegrees s f.1 f.2 := by
  rw [occupied_eq, List.flatMap_map]
  simp only [plannedPorts, portShapes, claimShapes, portMemberClaims, List.map_flatMap]
  apply List.flatMap_congr
  intro family _
  obtain ⟨head, lane, carry⟩ := head_degree (pointerReads (headerPorts s) family) hr
  have cycle : (headerPorts s).cycleChunks family = (Spec.straddleWidths s.logT).length :=
    (widths_length _).symm
  have base : pointerChunks (headerPorts s).logRamWords =
      (Spec.straddleWidths s.logKRam.toNat).length := (widths_length _).symm
  cases family <;>
    simp only [Function.comp_def, straddleDegrees, StraddleFamily.headerFamily,
      ↓reduceIte, familyMemberClaims, writeMemberClaims,
      List.cons_append, List.nil_append, List.zipIdx_cons, List.zipIdx_nil, List.map_cons,
      List.map_nil, hostedClaim, linkWeightsMember, linkCountMember, linkTableMember,
      oneHotMember, groupFlagsMember, portTableMember, portAccessMember, portWriteMember,
      portBoundsMember, portOneHotMember, columnMember, lane_degrees, List.ofFn_const,
      head, carry, cycle, lane, base]
  rfl

/-- The record member precedes all port members, even with no record rounds. -/
theorem bytecode_degrees (b : BytecodeBatch O) (hr : 0 < s.logKRam.toNat)
    (bits : b.admitted.logKBytecode = s.logKBytecode)
    (records : List MemberShape)
    (ordered : b.shapes = records ++ plannedPorts (headerPorts s))
    (recordDegrees : records.map (fun m => List.ofFn m.degrees) =
      (ScheduleInputs.ofShape s).bridge.toList.map BridgePlan.degrees) :
    List.ofFn (degreeSchedule b.shape b.shapes) =
      hostedDegrees s.logKBytecode 2 ((ScheduleInputs.ofShape s).hosted .memoryBytecode) := by
  rw [hosted_degrees_eq b.shape b.shapes 2 (fun _ => rfl), ordered, List.map_append,
    recordDegrees, planned_port_degrees hr, show b.shape.rounds = _ from bits]
  rfl


end BinaryJoltQed.Piop.Composition.Configured
