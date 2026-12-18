import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.BytecodePrice

/-!
# Outer Sum-check prices in the configured ledger

The comparison and decoder windows have separate degree ranges for bits, positions and
records. The selected sparse plan places them before the optional auxiliary window. Taking
the maximum with the native cubic rounds recovers the price at every outer challenge.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Integer Integer.Records Verifier.Transcript Ledger
open private hosted_degrees_eq from BinaryJoltQed.Piop.Ledger.Proofs.Ports
open private empty_candidate from BinaryJoltQed.Piop.Composition.Proofs.Position.Ledger

variable {s : Spec.Shape} {inst : Spec.Instance s} {t : ℕ} {ms : List MemberShape}

/-- Without a BitZ plan the placement has no integer suffix. -/
theorem absence (inst : Spec.Instance s) (h : s.bitzPlan = none) : s.placement.integer = none := by
  obtain ⟨⟨key, b, r⟩, _, place, eq⟩ := empty_candidate inst h
  simp only [Spec.placeCandidate, Option.bind_eq_bind, Option.bind_eq_some_iff, pure] at place
  obtain ⟨_, _, place⟩ := place
  cases place
  rw [← eq]

private theorem outer_mem {p : Phase}
    (h : p ∈ spartanOuterPhases (BaseParameters.ofShape s)
      ((ScheduleInputs.ofShape s).hosted .spartanOuter)) :
    bridgeCharge s (some p.id) = p.error := by
  apply charge_of_mem
  simp only [ledger, List.mem_append]
  tauto

/-- The ledger prices the outer `tau` draw at the binary error of $6 + t$ coordinates. -/
theorem outer_tau_price (s : Spec.Shape) :
    price s .spartanOuter 2 0 = nodeError (6 + s.logT) :=
  outer_mem (s := s)
    (p := ⟨⟨.spartanOuter,0,.draw 0⟩, "spartan.outer tau", .binary (6 + s.logT)⟩)
    (List.mem_append_left _ (.head _))

/-- Each hosted outer challenge has the ledger price of its local index, given the scheduled
degrees. -/
theorem outer_host_price (deg : List.ofFn (degreeSchedule (outerShape t) ms) =
    hostedDegrees (6 + s.logT) 3 ((ScheduleInputs.ofShape s).hosted .spartanOuter))
    (node : ChallengeNode oracleRoles (hostProtocolSpec (outerShape t) ms)) :
    hostRbrError (outerShape t) ms node = price s .spartanOuter 2 (1 + PhaseMap.localIndex node) := by
  refine variable_host_cost (outerShape t) ms (fun i => price s .spartanOuter 2 (1 + i)) ?_ ?_ node
  · exact outer_mem (s := s)
      (p := ⟨⟨.spartanOuter,0,.draw 1⟩, "spartan.outer batching", .binary 1⟩)
      (List.mem_append_left _ (.tail _ (.head _)))
  intro i
  dsimp only [price]
  rw [ite_eq_right (by omega), show 1 + (1 + i.val) - 2 = i.val by omega]
  apply outer_mem (p := ⟨⟨.spartanOuter,0,.round i.val⟩,"spartan.outer round",
    .binary (degreeSchedule (outerShape t) ms i)⟩)
  apply List.mem_append_right
  rw [hostedRoundPhases, ← show List.ofFn (degreeSchedule (outerShape t) ms) =
    hostedDegrees (6 + (BaseParameters.ofShape s).logT) 3
      ((ScheduleInputs.ofShape s).hosted .spartanOuter) from deg]
  exact degree_mem _ _ _ _

/-- Without a BitZ plan the outer host has no sparse members and the scheduled degrees. -/
theorem outer_degrees_empty (h : s.bitzPlan = none) (ht : t = s.logT) :
    List.ofFn (degreeSchedule (outerShape t) []) =
      hostedDegrees (6 + s.logT) 3 ((ScheduleInputs.ofShape s).hosted .spartanOuter) := by
  rw [hosted_degrees_eq (outerShape t) [] 3 (fun _ => rfl), ht]
  simp only [ScheduleInputs.ofShape, h, Option.map_none, Option.bind_none, Option.getD_none]
  rfl

private theorem compare_window (n : ℕ) :
    List.ofFn (fun i : Fin (12 + n) =>
        if i.val < 6 then 3 else if i.val < 12 then 2 else 5) =
      List.replicate 6 3 ++ List.replicate 6 2 ++ List.replicate n 5 := by
  apply List.ext_getElem
  · simp only [List.length_ofFn, List.length_append, List.length_replicate]
  intro i _ _
  simp only [List.getElem_ofFn, List.getElem_append, List.length_append, List.length_replicate]
  split_ifs <;> rw [List.getElem_replicate]
  omega

private theorem decoder_window (m n : ℕ) :
    List.ofFn (fun i : Fin (m + n) => if i.val < m then 2 else 4) =
      List.replicate m 2 ++ List.replicate n 4 := by
  apply List.ext_getElem
  · simp only [List.length_ofFn, List.length_append, List.length_replicate]
  intro i _ _
  simp only [List.getElem_ofFn, List.getElem_append, List.length_replicate]
  split_ifs <;> rw [List.getElem_replicate]

/-- The sparse windows have the block degrees followed by the auxiliary rounds of degree two. -/
theorem sparse_window_degrees (sparse : SparseShape) :
    (sparseWindows sparse).map (fun m => List.ofFn m.degrees) =
      sparse.blocks.flatMap sparseDegrees ++
        (sparse.auxiliary.map AuxiliaryGeometry.variableCount).toList.map
          fun rounds => List.replicate rounds 2 := by
  rw [sparseWindows, List.map_append]
  congr 1
  · rw [List.map_flatMap]
    apply List.flatMap_congr
    intro block _
    cases comparison : SparseShape.hasComparison block.opcode <;>
      cases decoder : SparseShape.hasDecoder block.opcode <;>
      simp [sparseDegrees, blockWindows, comparison, decoder, compare_window, decoder_window]
  · cases sparse.auxiliary <;> simp [List.ofFn_const]

namespace LivePlan

open private layout_eq auxiliary_variables from BinaryJoltQed.Piop.Composition.Configured.Proofs.Base
open private member_windows from BinaryJoltQed.Piop.Composition.Configured.Proofs.Schedule

/-- With a live plan the outer host members have the scheduled degrees.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::new` -/
theorem outer_degrees (live : LivePlan inst) (split : live.front.stage.Split)
    (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
    (ht : t = s.logT) :
    List.ofFn (degreeSchedule (outerShape t) (live.members split prologue).shapes) =
      hostedDegrees (6 + s.logT) 3 ((ScheduleInputs.ofShape s).hosted .spartanOuter) := by
  have blocks : live.sparse.shape.blocks =
      (live.plan.boundLayout (s.header 0).integerCapacity (s.header 0).integerCount).classBlocks :=
    congrArg MLayout.classBlocks (layout_eq live)
  rw [hosted_degrees_eq (outerShape t) _ 3 (fun _ => rfl), member_windows live split prologue,
    sparse_window_degrees, ht]
  simp only [ScheduleInputs.ofShape, live.selected, Option.map_some, Option.getD_some,
    Option.bind_some, ← blocks, auxiliary_variables live]

end LivePlan

end BinaryJoltQed.Piop.Composition.Configured
