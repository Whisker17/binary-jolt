import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BytecodeRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReductionRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RowBlocks

/-!
# Public rows at the joint reduction draw

The native identifier pays for the full product. Removing the optional family
price from the local budget leaves the batching, round and opening identifiers
in replay order. The continuation keeps its own sampler and lookup defaults.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CompressedRows

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1 Hosted Reduce.Cycles
open CrossingRegistration.AdmittedShape (Auxiliary)
open PublicRows (rows_nodes)
open RowBlocks (selected preceding nativeRow familyRow)
open ReductionRows (joint localRows hostedRows moves batch view)
open PathBudget (Fits atNode lookup onDraw)
open Memory.Bytecode.HostComposition (errors)
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements
open Classical

local notation "replay" => CrossingRegistration.AdmittedShape.replay
local notation "rows" => PublicRows.rows

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (u : Auxiliary)

private theorem gamma_nodes :
    (ReductionRows.gammaRows i).map Prod.snd = (familyRow s).toList := by
  have pick : familyRow s =
      if ReductionRows.active i then some RowBlocks.gammaRow else none := rfl
  rw [ReductionRows.gammaRows, pick]
  cases ReductionRows.active i <;> rfl

/-- Select by public identifier, then remove exactly the family price from
the raw block. The opening rows retain their widths until the projection. -/
theorem compressed (off : s.placement.integer = none) :
    (selected s).compressed = preceding s (replay i u) ++
      (localRows i u ++ rows (replay i u).openingEvents).map Prod.snd := by
  have raw : Configured.publicNodes s =
      ((preceding s (replay i u) ++ [nativeRow]) ++ (familyRow s).toList) ++
        ((hostedRows i u).map Prod.snd ++ (rows (replay i u).openingEvents).map Prod.snd) := by
    rw [PublicRows.noM i u off]
    have head : (ReductionRows.native (replay i u)).2 = nativeRow := rfl
    simp only [PublicRows.later, preceding, List.flatMap_append,
      ReductionRows.replay_nodes i u off, ReductionRows.block, List.map_cons, head,
      gamma_nodes i, rows_nodes, List.append_assoc, List.cons_append, List.nil_append]
  obtain ⟨tail, chosen, full⟩ := RowBlocks.selection i u off
  rw [chosen] at full ⊢
  change Configured.publicNodes s =
    ((preceding s (replay i u) ++ [nativeRow]) ++ (familyRow s).toList) ++
      (RowBlocks.batchRow :: tail) at full
  let pre := (preceding s (replay i u) ++ [nativeRow]) ++ (familyRow s).toList
  have rest := congrArg (fun xs => List.drop pre.length xs) (full.symm.trans raw)
  dsimp only [pre] at rest
  rw [List.drop_left, List.drop_left] at rest
  change (preceding s (replay i u) ++ [nativeRow]) ++ (RowBlocks.batchRow :: tail) = _
  have rep : (joint i u).2 = nativeRow := rfl
  simp only [rest, List.append_assoc, List.map_append, localRows, List.map_cons, rep,
    List.cons_append, List.nil_append]

variable {q : OracleProtocolSpec}

private theorem receiver {X : Type} [SampleableType X] (charged : ¬ Subsingleton X)
    (v : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (OracleProtocolSpec.challenge X q))
    (n : Ledger.Epoch1.Node) (ns : List Ledger.Epoch1.Node) :
    (Fits v ns ↔ Fits w (n :: ns)) ∧
    atNode w (n :: ns) =
      errors (p := OracleProtocolSpec.challenge X OracleProtocolSpec.done)
        (fun _ => n.price.error) (atNode v ns) := by
  let draw := @Choreo.UniformChallenges.challenge X inferInstance q v
  have same := PathBudget.uniform_independent draw w (n :: ns)
  rw [← same.1, ← same.2]
  constructor
  · unfold draw
    rw [Fits, ite_eq_right charged]
    exact ⟨fun fit => ⟨Nat.succ_pos _, fit⟩, fun fit => fit.2⟩
  · funext c
    rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, hc⟩
    · change (if Subsingleton X then 0 else lookup (n :: ns) 0) = n.price.error
      exact ite_eq_right charged
    · let d : ChallengeNode oracleRoles q := ⟨child, hc⟩
      change (if Subsingleton ((challengeSpec oracleRoles q).Range d) then 0 else
        lookup (n :: ns) ((if Subsingleton X then 0 else 1) + phasePosition v d)) =
          atNode v ns d
      simp only [ite_eq_right charged, Nat.one_add, atNode, onDraw, lookup,
        List.getElem?_cons_succ]

/-- One product consumes one node even when both crossing capacities are zero.
Only fit depends on suffix coverage. A missing suffix lookup still costs infinity. -/
theorem prepend_joint (v : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (OracleProtocolSpec.challenge (MemberCoefficients (batch i)) q))
    (ns : List Ledger.Epoch1.Node) :
    (Fits v ns ↔ Fits w ((joint i u).2 :: ns)) ∧
    atNode w ((joint i u).2 :: ns) =
      errors (p := coefficientProtocolSpec (batch i))
        (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) (atNode v ns) := by
  let : Nontrivial (MemberCoefficients (batch i)) := (ReductionRows.joint_receiver i u).1
  have start := receiver (not_subsingleton (MemberCoefficients (batch i))) v w (joint i u).2 ns
  rw [(ReductionRows.block_prices i u).1, nodeError_one] at start
  exact start

private theorem regroup {X : Type} {p : OracleProtocolSpec} (rate : ℝ≥0∞)
    (e : ChallengeNode oracleRoles p → ℝ≥0∞) (f : ChallengeNode oracleRoles q → ℝ≥0∞) :
    errors (p := OracleProtocolSpec.challenge X OracleProtocolSpec.done)
        (fun _ => rate) (errors e f) =
      errors (p := OracleProtocolSpec.challenge X p)
        (errors (p := OracleProtocolSpec.challenge X OracleProtocolSpec.done)
          (fun _ => rate) e) f := by
  funext c
  rcases c with ⟨⟨⟩ | ⟨⟨⟩, child⟩, hc⟩ <;> rfl

/-- Prepend the product, hosted batch and every scalar round. The terminal
messages and final return consume no rows. The suffix can stop on any branch.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
theorem prepend_reduction (off : s.placement.integer = none)
    (v : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges ((moves i).spec.append fun _ => q))
    (ns : List Ledger.Epoch1.Node) :
    (Fits v ns → Fits w ((localRows i u).map Prod.snd ++ ns)) ∧
    atNode w ((localRows i u).map Prod.snd ++ ns) =
      errors (reduceCyclesRoundError (view i) (batch i)) (atNode v ns) := by
  let sh := batch i
  let host := hostProtocolSpec (nativeShape (view i) sh) (familyShapes (view i) sh)
  let tail := host.append fun _ => OracleProtocolSpec.done
  have draws := ReductionRows.hosted_draws i u off
  have full : BinaryDraws tail (hostedRows i u) := by
    have h := draws.append BinaryDraws.done
    rw [List.append_nil] at h
    exact h
  let sampler := (inferInstance : Choreo.HasUniformChallenges tail).uniform
  let next : Choreo.UniformChallenges (tail.append fun _ => q) :=
    sampler.append fun _ => v
  have start := prepend_joint i u next w ((hostedRows i u).map Prod.snd ++ ns)
  refine ⟨fun fit => start.1.mp (PathBudget.prepend_binary v next _ ns full fit), ?_⟩
  have paid := draws.price_done
  rw [ReductionRows.hosted_price i u off] at paid
  have split := PathBudget.atNode_prepend_binary v next full ns
  rw [paid] at split
  have joined := congrArg (fun e => errors (p := coefficientProtocolSpec sh)
    (q := tail.append fun _ => q) (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) e) split
  refine start.2.trans (joined.trans ?_)
  exact regroup (X := MemberCoefficients sh) (p := tail)
    (Fintype.card F128 : ℝ≥0∞)⁻¹
    (errors (q := OracleProtocolSpec.done)
      (hostRbrError (nativeShape (view i) sh) (familyShapes (view i) sh)) (fun _ => 0))
    (atNode v ns)

/-- A path pays the reduction and only the branch it takes in the suffix.
This split also applies to a stopping branch with unused budget. -/
theorem reduction_path (off : s.placement.integer = none)
    (v : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges ((moves i).spec.append fun _ => q))
    (ns : List Ledger.Epoch1.Node) (path : Path ((moves i).spec.append fun _ => q)) :
    let parts := Path.split (moves i).spec (fun _ => q) path
    (∑ c ∈ challengeNodesOn oracleRoles _ path, atNode w ((localRows i u).map Prod.snd ++ ns) c) =
      (∑ c ∈ challengeNodesOn oracleRoles (moves i).spec parts.1,
        reduceCyclesRoundError (view i) (batch i) c) +
      ∑ c ∈ challengeNodesOn oracleRoles q parts.2, atNode v ns c := by
  intro parts
  have split : atNode w ((localRows i u).map Prod.snd ++ ns) =
      errors (p := (moves i).spec) (reduceCyclesRoundError (view i) (batch i)) (atNode v ns) :=
    (prepend_reduction i u off v w ns).2
  rw [split]
  exact sum_challengeNodesOn_combineDraw (roles := oracleRoles) (moves i).spec (fun _ => q)
    (reduceCyclesRoundError (view i) (batch i)) (fun _ => atNode v ns) path

/-- Restart at the exact public cut. Only the remaining opening budget has
to fit the supplied continuation. Its pointwise costs are left unchanged. -/
theorem suffix (off : s.placement.integer = none)
    (v : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges ((moves i).spec.append fun _ => q)) :
    let ns := (rows (replay i u).openingEvents).map Prod.snd
    let budget := (selected s).compressed.drop (preceding s (replay i u)).length
    (Fits v ns → Fits w budget) ∧
    atNode w budget = errors (reduceCyclesRoundError (view i) (batch i)) (atNode v ns) := by
  intro ns budget
  unfold budget
  rw [compressed i u off, List.drop_left, List.map_append]
  exact prepend_reduction i u off v w ns

/-- The bytecode window uses the same selected source on every branch.
Its last charged position precedes the product, including for a lone store. -/
theorem prepend_bytecode (off : s.placement.integer = none)
    (route : Straddle.Family → ℕ → ℕ) (xs : CrossingRegistration.Selections i.frame)
    (v : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges ((BytecodeRows.moves i).spec.append fun _ =>
      (moves i).spec.append fun _ => q)) :
    let ns := (rows (replay i u).openingEvents).map Prod.snd
    let budget := (replay i u).bytecodeEvents.flatMap Event.nodes ++
      (selected s).compressed.drop (preceding s (replay i u)).length
    (Fits v ns → Fits w budget) ∧
    atNode w budget =
      errors (CheckedPorts.bytecodeErrors (BytecodeRows.selected i off route xs))
        (errors (reduceCyclesRoundError (view i) (batch i)) (atNode v ns)) := by
  intro ns budget
  let rest : Choreo.UniformChallenges ((moves i).spec.append fun _ => q) :=
    (moves i).uniform.append fun _ => v
  have red := suffix i u off v rest
  have front := BytecodeRows.prepend i u off route xs rest w
    ((selected s).compressed.drop (preceding s (replay i u)).length)
  refine ⟨fun fit => front.1 (red.1 fit), front.2.trans ?_⟩
  exact congrArg (errors (q := (moves i).spec.append fun _ => q)
    (CheckedPorts.bytecodeErrors (BytecodeRows.selected i off route xs))) red.2

/-- Transport a fitting budget through an equality of schedules. Every paid
node retrieves its own identifier and error, even if the target sampler was
constructed separately. Singleton challenges remain free. -/
theorem cast_budget {p : OracleProtocolSpec} (h : p = q)
    (v : Choreo.UniformChallenges p) (w : Choreo.UniformChallenges q)
    (ns : List Ledger.Epoch1.Node) :
    let cost := (h ▸ atNode v ns : ChallengeNode oracleRoles q → ℝ≥0∞)
    (Fits v ns ↔ Fits w ns) ∧ cost = atNode w ns ∧
    (Fits v ns → ∀ c : ChallengeNode oracleRoles q,
      ¬ Subsingleton ((challengeSpec oracleRoles q).Range c) →
        ∃ n, ns[phasePosition w c]? = some n ∧ cost c = n.price.error) ∧
    (∀ c : ChallengeNode oracleRoles q,
      Subsingleton ((challengeSpec oracleRoles q).Range c) → cost c = 0) := by
  cases h
  intro cost
  obtain ⟨fit, same⟩ := PathBudget.uniform_independent v w ns
  refine ⟨fit, same, ?_, ?_⟩
  · intro ok c charged
    obtain ⟨n, found, paid⟩ := PathBudget.lookup_safe (fit.mp ok) c charged
    exact ⟨n, found, (congrFun same c).trans paid⟩
  · intro c single
    exact (congrFun same c).trans (PathBudget.deterministic w ns c single)

end BinaryJoltQed.Piop.Composition.Epoch1.CompressedRows
