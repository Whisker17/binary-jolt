import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link
import BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger
import BinaryJoltQed.Piop.Ledger.Proofs.Statements

/-!
# Ledger prices for the configured cycle router

The optional link phase, the batching challenge and each quintic round have
the price of the corresponding hosted phase. All extra members use degree
two and the same cycle window, so they leave the round prices unchanged.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LinkProof

open Interactive Interaction Router Reduce.Ports PFunctor FreeM Ledger Verifier.Transcript
open scoped ENNReal NNReal

open private phasePrice_of_mem nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open private occupied_eq link_draws from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

variable {shape : Spec.Shape}

/-- A phase in the cycle batch has the price of that phase in the whole ledger. -/
private theorem cycle_mem {p : Phase}
    (h : p ∈ routerCyclesPhases (BaseParameters.ofShape shape)
      (ScheduleInputs.ofShape shape).link ((ScheduleInputs.ofShape shape).hosted .routerCycles)) :
    bridgeCharge shape (some p.id) = p.error := by
  have mem : p ∈ ledger shape (ScheduleInputs.ofShape shape) := by
    simp only [ledger, List.mem_append]
    exact .inl (.inl (.inl (.inl (.inl (.inl (.inr h))))))
  simp [bridgeCharge, phasePrice_of_mem mem, Phase.error]

/-- Extra degree-two members only repeat the native cycle window. -/
private theorem degrees (n k : ℕ) :
    hostedDegrees n 5 (List.replicate k (List.replicate n 2)) = List.replicate n 5 := by
  let members := List.replicate k (List.replicate n 2)
  have len : members.foldr (fun ds longest => max ds.length longest) n = n := by
    dsimp only [members]
    induction k <;> simp [List.replicate_succ, *]
  have round (i : Fin n) :
      members.foldr (fun ds cost =>
        max (Hosted.paddedDegree n ds.length ds.get i) cost)
        (Hosted.paddedDegree n n (fun _ => 5) i) = 5 := by
    dsimp only [members]
    clear len
    induction k with
    | zero => simp [Hosted.paddedDegree, i.isLt]
    | succ k ih =>
      rw [List.replicate_succ, List.foldr_cons, ih]
      have le : Hosted.paddedDegree n (List.replicate n 2).length
          (List.replicate n 2).get i ≤ 5 := by
        unfold Hosted.paddedDegree
        split <;> simp
      exact max_eq_right le
  unfold hostedDegrees
  dsimp only
  rw [len]
  apply List.ext_getElem
  · simp
  intro i hi hj
  rw [List.getElem_ofFn, List.getElem_replicate]
  exact round ⟨i,hj.trans_eq (List.length_replicate ..)⟩

private theorem round_cost (i : ℕ) (hi : i < shape.logT) :
    bridgeCharge shape (some ⟨.routerCycles, 0, .round i⟩) = nodeError 5 := by
  apply cycle_mem (p := ⟨⟨.routerCycles, 0, .round i⟩, "router.cycles round", .binary 5⟩)
  apply List.mem_append_right
  simp only [hostedRoundPhases, ScheduleInputs.ofShape, BaseParameters.ofShape, degrees,
    roundPhases, List.map_replicate]
  apply List.mem_map.mpr
  refine ⟨(.binary 5, i), ?_, rfl⟩
  apply List.mem_zipIdx_iff_getElem?.mpr
  rw [List.getElem?_eq_getElem (by simpa using hi), List.getElem_replicate]

/-- Each codec challenge has the declared degree and index below the round count. -/
theorem codec_cost {d : ℕ} (codec : Sumcheck.Codec F128 d) (n : ℕ) (Opening : Type)
    (c : ChallengeNode oracleRoles (FreeM.append (codec.sumcheckProtocolSpec n) fun _ =>
      OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)) :
    PhaseMap.localIndex c < n ∧
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (codec.sumcheckProtocolSpec n)
        (fun _ => OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done)
        (codec.sumcheckRbrError n) (fun _ _ => 0) c = nodeError d := by
  induction n with
  | zero =>
    rcases c with ⟨_ | ⟨_,e⟩, h⟩
    · exact nomatch h
    · cases e
  | succ n ih =>
    rcases c with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
    · exact nomatch h
    · refine ⟨Nat.zero_lt_succ _, ?_⟩
      change (((d : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
      rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
        ENNReal.coe_natCast]
      rfl
    · obtain ⟨lt, eq⟩ := ih ⟨child,h⟩
      refine ⟨?_, eq⟩
      exact Nat.add_lt_add_left (Nat.add_lt_add_left lt 1) 0 |>.trans_eq
        ((Nat.zero_add _).trans (Nat.one_add n))

/-- The link draw price is the degree bound of the physical link identity. -/
theorem link_loss (shape : Spec.Shape) :
    phaseLoss (ScheduleInputs.ofShape shape).link = straddleLinkLoss (headerPorts shape) := by
  simp only [ScheduleInputs.ofShape, occupied_eq, List.map_map, straddleLinkLoss, Function.comp_def]

private theorem draw_cost (shape : Spec.Shape) :
    let ph := linkPhase (headerPorts shape)
    bridgeCharge shape (some ⟨.routerCycles,0,.draw ph.isSome.toNat⟩) = nodeError 1 ∧
    (ph.isSome = true → bridgeCharge shape (some ⟨.routerCycles,0,.draw 0⟩) =
      nodeError (straddleLinkLoss (headerPorts shape))) := by
  intro ph
  have h := link_draws shape
  let link := (ScheduleInputs.ofShape shape).link
  change ((if link.isEmpty then [] else [groupDraw "router.cycles link" link]) ++
    [binaryDraw "router.cycles batching" 1]).length = 1 + ph.isSome.toNat at h
  constructor
  · apply cycle_mem (p := ⟨⟨.routerCycles,0,.draw ph.isSome.toNat⟩, "router.cycles batching", .binary 1⟩)
    apply List.mem_append_left
    cases e : link.isEmpty
    · simp [e] at h
      rw [show ph.isSome.toNat = 1 by omega]
      simp [drawPhases, binaryDraw]
    · simp [e] at h
      simp [drawPhases, binaryDraw, h]
  · intro present
    rw [← link_loss]
    apply cycle_mem (p := ⟨⟨.routerCycles,0,.draw 0⟩, "router.cycles link", .binary (phaseLoss link)⟩)
    apply List.mem_append_left
    have nonempty : link.isEmpty = false := by
      cases eq : link.isEmpty <;> simp [present,eq] at h ⊢
    simp [drawPhases, groupDraw, binaryDraw, show (ScheduleInputs.ofShape shape).link.isEmpty = _ from nonempty, link]

private theorem core_cost (shape : Spec.Shape) (count : ℕ) (Opening : Type)
    (prior : ℕ)
    (price : bridgeCharge shape (some ⟨.routerCycles,0,.draw prior⟩) = nodeError 1)
    (c : ChallengeNode oracleRoles (Cycles.configuredCoreSpec shape.logT count Opening)) :
    Cycles.configuredCoreRoundError shape.logT count Opening c =
      bridgeCharge shape (some ⟨.routerCycles, 0,
        if prior + PhaseMap.localIndex c < 1 + prior then .draw (prior + PhaseMap.localIndex c)
        else .round (prior + PhaseMap.localIndex c - (1 + prior))⟩) := by
  rcases c with ⟨_ | ⟨⟨⟩, child⟩, h⟩
  · change (Fintype.card F128 : ℝ≥0∞)⁻¹ = bridgeCharge shape (some ⟨.routerCycles, 0,
      if prior + 0 < 1 + prior then .draw (prior + 0) else .round (prior + 0 - (1 + prior))⟩)
    rw [Nat.add_zero, ite_eq_left (by omega), price, nodeError_one]
  · let member : ChallengeNode oracleRoles (FreeM.append
        (Cycles.quinticCodec.sumcheckProtocolSpec shape.logT) fun _ =>
          OracleProtocolSpec.message Opening fun _ => OracleProtocolSpec.done) := ⟨child,h⟩
    obtain ⟨hi, eq⟩ := codec_cost Cycles.quinticCodec shape.logT Opening member
    refine eq.trans ?_
    let i := PhaseMap.localIndex member
    change nodeError 5 = bridgeCharge shape (some ⟨.routerCycles, 0,
      if prior + (1 + i) < 1 + prior then .draw (prior + (1 + i))
      else .round (prior + (1 + i) - (1 + prior))⟩)
    rw [ite_eq_right (by omega), show prior + (1 + i) - (1 + prior) = i by omega]
    exact (round_cost i hi).symm

private theorem hosted_cost (shape : Spec.Shape) (count : ℕ) (Opening : Type)
    (ph : Option Cycles.LinkPhase) (loss : ℕ)
    (prices : bridgeCharge shape (some ⟨.routerCycles,0,.draw ph.isSome.toNat⟩) = nodeError 1 ∧
      (ph.isSome = true → bridgeCharge shape (some ⟨.routerCycles,0,.draw 0⟩) = nodeError loss)) :
    Cycles.configuredRoundError shape.logT (nodeError loss) ph count Opening =
      bridgeCharge shape ∘ PhaseMap.hosted .routerCycles (1 + ph.isSome.toNat) := by
  funext c
  cases ph with
  | none =>
    have h := core_cost shape count Opening 0 prices.1 c
    simp only [Nat.zero_add] at h
    exact h
  | some ph =>
    rcases c with ⟨_ | ⟨⟨⟩, _ | ⟨_, child⟩⟩, h⟩
    · exact (prices.2 rfl).symm
    · exact nomatch h
    · let member : ChallengeNode oracleRoles
          (Cycles.configuredCoreSpec shape.logT count Opening) := ⟨child,h⟩
      have cost := core_cost shape count Opening 1 prices.1 member
      have index : 0 + PhaseMap.localIndex member = PhaseMap.localIndex member := Nat.zero_add _
      rw [← index] at cost
      exact cost

/-- The error of each challenge is exactly its price in the shape's configured ledger. -/
theorem cycle_charge (shape : Spec.Shape) (logT : ℕ) (g : PortGeometry) (count : ℕ)
    (Opening : Type) (ht : logT = shape.logT) (hg : g = headerPorts shape) :
    Cycles.configuredRoundError logT (nodeError (straddleLinkLoss g)) (linkPhase g) count Opening =
      bridgeCharge shape ∘ PhaseMap.hosted .routerCycles (1 + (linkPhase g).isSome.toNat) := by
  subst logT g
  exact hosted_cost shape count Opening _ _ (draw_cost shape)

end BinaryJoltQed.Piop.Composition.Configured.LinkProof
