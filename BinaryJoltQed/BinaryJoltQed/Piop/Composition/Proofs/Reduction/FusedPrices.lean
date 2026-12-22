import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Defs.Reduction.CrossingRegistration
import BinaryJoltQed.Piop.Composition.Proofs.Position.Path
import BinaryJoltQed.Piop.Ledger.Proofs.Epoch1.Schedule

/-!
# Prefix prices of the closing crossing and slot draws

The final crossing has two priced parts. The split protocol visits the gather, lanes and
mix at positions 0, 1 and 2. Taking the image of these positions under truncated subtraction
by one charges the shared first part once. This accounts for the fragment after successful
decoding. It assigns no individual soundness bound to either side of the internal split.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript
open Ledger.Epoch1
open Router.Slots (slotsShape)
open Router.Slots.Virtual (batchProtocolSpec jointShape)
open Integer.Bridge (wordBits)
open private width from BinaryJoltQed.Piop.Composition.Proofs.Position.Path

private theorem closing_event (s : ReplayShape) (family : Spec.StraddleFamily)
    (last : s.finalCrossing = some family) :
    Event.squeeze ⟨.straddleGather family, .binary, .phase 1, gatherParts [] 3 true, []⟩ ∈
      s.schedule := by
  have h := last
  unfold ReplayShape.finalCrossing at h
  obtain ⟨⟨f, n⟩, hf, he⟩ := Option.map_eq_some_iff.mp h
  change f = family at he
  subst f
  have hm : (family, n) ∈ s.crossings := List.mem_of_mem_getLast? hf
  have hit : Event.squeeze ⟨.straddleGather family, .binary, .phase 1, gatherParts [] 3 true, []⟩ ∈
      s.slotInputEvents := by
    unfold ReplayShape.slotInputEvents
    refine List.mem_append.mpr (.inl (List.mem_append.mpr (.inr ?_)))
    refine List.mem_flatMap.mpr ⟨(family, n), hm, List.mem_append.mpr (.inr ?_)⟩
    simp [last, draw, fieldDraw, gatherParts, Ledger.group, Ledger.GroupKind.len, coordinates]
  simp only [ReplayShape.schedule, ReplayShape.slotEvents, List.mem_append, hit, true_or, or_true]

private theorem separate_draw (s : ReplayShape) (d : Squeeze) (hd : Event.squeeze d ∈ s.schedule) :
    ∃ pre post : List Ledger.Epoch1.Node, s.nodes = pre ++ d.nodes ++ post ∧
      List.Disjoint (d.nodes.map (·.id)) ((pre ++ post).map (·.id)) := by
  obtain ⟨a, b, h⟩ := List.mem_iff_append.mp hd
  let pre := a.flatMap Event.nodes
  let post := b.flatMap Event.nodes
  have split : s.nodes = pre ++ d.nodes ++ post := by
    simp only [ReplayShape.nodes, h, List.flatMap_append, List.flatMap_cons, Event.nodes,
      List.append_assoc, pre, post]
  refine ⟨pre, post, split, ?_⟩
  have unique := s.node_ids_nodup
  rw [split, List.map_append, List.map_append, List.nodup_append', List.nodup_append'] at unique
  rw [List.map_append]
  intro id hrow hrest
  rcases List.mem_append.mp hrest with left | right
  · exact unique.1.2.2 left hrow
  · exact unique.2.2 (List.mem_append.mpr (.inr hrow)) right

private theorem fused_sum {M : Type} [AddCommMonoid M] (f : ℕ → M)
    (path : Path (OracleProtocolSpec.challenge (Fin 5 → F128)
      (OracleProtocolSpec.challenge (Fin 2 → F128) OracleProtocolSpec.done))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, f (before c)) = f 0 + f 1 := by
  obtain ⟨⟨⟩, ⟨⟩, ⟨⟩⟩ := path
  erw [sum_challengeNodesOn_receiver rfl, sum_challengeNodesOn_receiver rfl,
    challengeNodesOn_pure, Finset.sum_empty, add_zero]
  change f 0 + f (width (.challenge (Fin 5 → F128)) + 0) = _
  simp only [width, not_subsingleton (Fin 5 → F128), ↓reduceIte, Nat.add_zero]

private theorem split_sum {M : Type} [AddCommMonoid M] (f : ℕ → M)
    (path : Path (OracleProtocolSpec.challenge (Fin 3 → F128)
      (OracleProtocolSpec.challenge (Fin 2 → F128)
        (OracleProtocolSpec.challenge (Fin 2 → F128) OracleProtocolSpec.done)))) :
    (∑ c ∈ challengeNodesOn oracleRoles _ path, f (before c)) = f 0 + (f 1 + f 2) := by
  obtain ⟨⟨⟩, ⟨⟩, ⟨⟩, ⟨⟩⟩ := path
  erw [sum_challengeNodesOn_receiver rfl, sum_challengeNodesOn_receiver rfl,
    sum_challengeNodesOn_receiver rfl, challengeNodesOn_pure, Finset.sum_empty, add_zero]
  let a := width (.challenge (Fin 3 → F128))
  let b := width (.challenge (Fin 2 → F128))
  change f 0 + (f (a + 0) + f (a + (b + 0))) = _
  simp only [a, b, width, not_subsingleton (Fin 3 → F128), not_subsingleton (Fin 2 → F128),
    ↓reduceIte, Nat.add_zero, one_add_one_eq_two]

private theorem in_image {α : Type*} (s : Finset α) (j : α → ℕ) (i : ℕ) :
    i ∈ s.image j ↔ 0 < ∑ c ∈ s, if j c = i then (1 : ℕ) else 0 := by
  rw [Finset.sum_boole, Nat.cast_id, Finset.card_pos]
  simp [Finset.mem_image, Finset.Nonempty]

private theorem row_prefix (site : Site) (k : ℕ) :
    let rows : List (ℕ × Ledger.Epoch1.Node) :=
      [(5, ⟨.draw site 0, .binary 1⟩), (2, ⟨.draw site 1, .binary 1⟩)]
    let charge := fun i : ℕ => if i < k then Ledger.nodeError 1 else 0
    charge 0 + charge 1 = ((rows.take k).map fun r => r.2.price.error).sum ∧
      charge 0 + charge 1 ≤ Ledger.nodeError 2 := by
  intro rows charge
  constructor
  · cases k with
    | zero => simp [charge]
    | succ k =>
      cases k <;> simp [charge, rows, Ledger.Price.error, Ledger.Price.idealError]
  · have total : Ledger.nodeError 1 + Ledger.nodeError 1 = Ledger.nodeError 2 := by
      change _ = Ledger.nodeError (1 + 1)
      unfold Ledger.nodeError
      rw [Nat.cast_add, ENNReal.add_div]
    rw [← total]
    exact add_le_add (by unfold charge; split <;> simp) (by unfold charge; split <;> simp)

/-- The last reserved crossing contributes exactly two consecutive ledger nodes. Every
grouped prefix costs the corresponding prefix of those rows, at most two field shares.
On the split path, gather and lanes project to the same position and the mix to the next.
The image is formed before summing. The prefix length counts whole priced parts.

`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::straddle_gather`,
`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseDraws::gather_lambdas`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
theorem fused_prices (s : ReplayShape) (family : Spec.StraddleFamily)
    (last : s.finalCrossing = some family) :
    let site := Site.straddleGather family
    let d : Squeeze := ⟨site, .binary, .phase 1, gatherParts [] 3 true, []⟩
    let rows := (d.parts.map coordinates).zip d.nodes
    let mix := OracleProtocolSpec.challenge (Fin 2 → F128) OracleProtocolSpec.done
    let fused := OracleProtocolSpec.challenge (Fin 5 → F128) mix
    let split := OracleProtocolSpec.challenge (Fin 3 → F128)
      (OracleProtocolSpec.challenge (Fin 2 → F128) mix)
    Event.squeeze d ∈ s.schedule ∧ d.loss = 2 ∧
    rows.map Prod.fst = d.parts.map coordinates ∧ rows.map Prod.snd = d.nodes ∧
    rows = [(5, ⟨.draw site 0, .binary 1⟩), (2, ⟨.draw site 1, .binary 1⟩)] ∧
    (∃ pre post : List Ledger.Epoch1.Node, s.nodes = pre ++ d.nodes ++ post ∧
      List.Disjoint (d.nodes.map (·.id)) ((pre ++ post).map (·.id))) ∧
    (∀ (exit : VirtualOperands.ExitShape) (sent : Straddle.ValueFields F128),
      ∃ tail : OracleProtocolSpec, afterSpec (batchProtocolSpec exit) (some sent) =
        FreeM.append split (fun _ => tail)) ∧
    (∀ path : Path fused, ∀ k : ℕ,
      let paid := ∑ c ∈ challengeNodesOn oracleRoles fused path,
        if before c < k then Ledger.nodeError 1 else 0
      paid = ((rows.take k).map fun r => r.2.price.error).sum ∧ paid ≤ Ledger.nodeError 2) ∧
    ∀ (path : Path fused) (original : Path split),
      let positions := (challengeNodesOn oracleRoles split original).image fun c => before c - 1
      positions = (challengeNodesOn oracleRoles fused path).image (fun c => before c) ∧
      ∀ k : ℕ, (∑ i ∈ positions, if i < k then Ledger.nodeError 1 else 0) =
        ∑ c ∈ challengeNodesOn oracleRoles fused path, if before c < k then Ledger.nodeError 1 else 0 := by
  intro site d rows mix fused split
  have hd : Event.squeeze d ∈ s.schedule := closing_event s family last
  have hr : rows = [(5, ⟨.draw site 0, .binary 1⟩), (2, ⟨.draw site 1, .binary 1⟩)] := by
    rfl
  refine ⟨hd, ?_, rfl, rfl, hr, separate_draw s d hd, ?_, ?_, ?_⟩
  · have mem : d ∈ s.squeezes := List.mem_filterMap.mpr ⟨_, hd, rfl⟩
    exact (s.part_losses_sum mem rfl rfl).symm
  · intro exit sent
    let rest := FreeM.append (Hosted.prefixHeadProtocolSpec slotsShape [jointShape] wordBits)
      fun _ => OracleProtocolSpec.message F128 fun _ =>
        OracleProtocolSpec.message (Fin exit.fieldCount → F128) fun _ =>
          FreeM.append (Hosted.prefixTailProtocolSpec slotsShape wordBits) fun _ =>
            OracleProtocolSpec.message (Fin slotsShape.valueCount → F128) fun _ =>
              OracleProtocolSpec.done
    exact ⟨FreeM.append rest (fun _ => OracleProtocolSpec.done), rfl⟩
  · intro path k paid
    have cost := fused_sum (fun i => if i < k then Ledger.nodeError 1 else 0) path
    rw [hr]
    have rowsPaid := row_prefix site k
    exact ⟨cost.trans rowsPaid.1, cost.trans_le rowsPaid.2⟩
  · intro path original positions
    have projected : positions = {0, 1} := by
      ext i
      unfold positions
      rw [in_image, split_sum (fun j => if j - 1 = i then (1 : ℕ) else 0) original]
      simp only [Finset.mem_insert, Finset.mem_singleton]
      split_ifs <;> omega
    rw [projected]
    constructor
    · ext i
      rw [in_image, fused_sum (fun j => if j = i then (1 : ℕ) else 0) path]
      simp only [Finset.mem_insert, Finset.mem_singleton]
      split_ifs <;> omega
    · intro k
      rw [Finset.sum_insert (by decide), Finset.sum_singleton]
      exact (fused_sum (fun i => if i < k then Ledger.nodeError 1 else 0) path).symm

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
