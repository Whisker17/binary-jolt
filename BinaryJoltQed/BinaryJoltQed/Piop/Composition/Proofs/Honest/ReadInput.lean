import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory
import BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning

/-!
# Honest input to the memory read batch

The router and the port comparisons use the same RAM history once port writes
agree with the record increments. The run's protection and output equations then
give the two residuals at the router point.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Memory Reduce.Ports Protocol
open Memory.Read
open private twoPart_right twoPart_scale scale_mle from BinaryJoltQed.Piop.Memory.Read.Proofs.Meaning

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted bundle}

/-- Projecting the input keeps the same native reads for both forms of the plan. -/
private theorem native_read_projection {config : ReadConfig} (plan : PortPlan)
    (reads : ReadSources config) :
    ConfiguredInput.native plan (projectConfiguredInput plan id (fun _ _ => 0) reads) =
      reads.toInput := by
  cases plan <;> rfl

/-- The first six slot coordinates are the address within a word. -/
private theorem word_bit_slice (slot : Fin 17 → F128) :
    EvalContext.slice slot 0 6 = fun i => slot (Fin.castLE (by decide) i) := by
  funext i
  have bound : 0 + i.val < 17 := by omega
  unfold EvalContext.slice EvalContext.coord
  rw [dite_eq_left bound]
  exact congrArg slot (Fin.ext (Nat.zero_add i.val))

/-- Every straddle family compares old words directly, leaving no virtual read target. -/
private theorem no_virtual_reads (geometry : PortGeometry) :
    memoryReads (memoryPlan geometry) = 0 := by
  have noVirtual : (memoryPlan geometry).any PortFamily.readsVirtually = false := by
    unfold memoryPlan
    induction occupiedFamilies geometry with
    | nil => rfl
    | cons _ _ ih => exact ih
  simp [memoryReads, noVirtual]

/-- Correct old words give the folded port identity at every word-bit point. -/
private theorem folded_straddle_reads (config : ReadConfig)
    (hooks : PortHooks config bundle (memoryPlan geometry)) (bits : ReadBits config)
    (data : bundle.Data) (point : Fin 6 → F128)
    (memory : Fin (memoryReads (memoryPlan geometry)) → F128)
    (agree : ComparisonsAgree config hooks bits data) :
    FoldedReadsHold config hooks bits data point memory := by
  refine (portReads_iff_carried config bundle _ hooks bits data point memory).mpr ⟨?_, ?_⟩
  · intro accessor shape compared lane port bitRest
    simp only [EvalContext.mleAt, comparisonResidual, agree accessor shape compared lane port,
      sub_self, mul_zero, Finset.sum_const_zero]
  · intro target
    exact (Nat.not_lt_zero _ (lt_of_lt_of_eq target.isLt (no_virtual_reads geometry))).elim

/-- Pointwise protection and output equations vanish after multilinear evaluation. -/
private theorem read_residuals (config : ReadConfig) {plan : PortPlan}
    (hooks : PortHooks config bundle plan) (bits : ReadBits config) (data : bundle.Data)
    (p : Fin 6 → F128) (r : Fin config.logT → F128)
    (keep : ∀ i j, protectedResidual config bits i j = 0)
    (stable : ∀ k i j, Tables.protectedMask config.protectedWords k *
      portWrites config hooks data k i j = 0)
    (out : ConfiguredOutputsAgree config hooks bits data) :
    (∀ k, combinedProtectionResidual config hooks bits data p r k = 0) ∧
    (∀ k, portOutputResidual config hooks bits data p k = 0) := by
  constructor
  · intro k
    rw [combinedProtectionResidual, portWriteResidual, twoPart_scale]
    simp only [twoPartValue, keep, stable, mul_zero, Finset.sum_const_zero, zero_add]
  · intro k
    rw [portOutputResidual, scale_mle]
    unfold EvalContext.mleAt
    exact Finset.sum_eq_zero fun i _ => mul_eq_zero_of_right _ (out k i)

variable (native : Bytecode.NativeConfiguration admitted) (placement : PortPlacement geometry view)
  (trace : bundle.Data → BitTable admitted) (router : RouterClaims admitted geometry)
  (data : bundle.Data) (records : List Rv64i.StraddleRecord)

-- The four router projections unfold the native tables and both descriptions of RAM.
set_option maxHeartbeats 800000 in
/-- The router's honest values and the run's RAM equations establish the memory read input. -/
theorem memory_input
    (values : router.values = nativeValues native records router.slot router.cycle (trace data))
    (writes : ∀ k bit j, portWrites (readConfig native) (readHooks native placement) data k bit j =
      Constraints.Run.recordIncrement admitted.widths records k bit j)
    (active : PortReadsDisjoint (readConfig native) (readHooks native placement) (trace data) data)
    (compared : ComparisonsAgree (readConfig native) (readHooks native placement) (trace data) data)
    (outputs : Constraints.Run.OutputsAgree admitted.widths (fieldTable (trace data))
      records native.pub)
    (protect : Constraints.Run.ProtectionHolds admitted.widths (fieldTable (trace data))
      records native.pub admitted.protectedWords) :
    (router.readInput native, data) ∈ configuredInputLanguage (readConfig native)
      bundle trace (memoryPlan geometry) (readHooks native placement) := by
  have ram : portRamRead (readConfig native) (readHooks native placement) (trace data) data =
      Constraints.Run.ramRead admitted.widths (fieldTable (trace data)) records native.pub := by
    funext i j
    simp only [portRamRead, portRamVal, writes]
    rfl
  have stable : ∀ k i j, Tables.protectedMask (readConfig native).protectedWords k *
      portWrites (readConfig native) (readHooks native placement) data k i j = 0 := by
    intro k i j
    rw [writes]
    exact protect.2 k i j
  have agree : ConfiguredOutputsAgree (readConfig native) (readHooks native placement)
      (trace data) data := by
    intro k i
    simp only [portRamFinal, writes]
    exact outputs k i
  let reads : ReadSources (readConfig native) :=
    ⟨router.slot, router.cycle, router.values.rs1, router.values.rs2,
      router.values.rdPre, router.values.ramRead⟩
  have residuals := read_residuals (readConfig native) (readHooks native placement)
    (trace data) data reads.toInput.p router.cycle protect.1 stable agree
  have projected : ConfiguredInput.native (memoryPlan geometry) (router.readInput native) =
      reads.toInput := native_read_projection _ reads
  change ConfiguredInputHolds (readConfig native) trace (readHooks native placement)
    (ConfiguredInput.native (memoryPlan geometry) (router.readInput native))
    (ConfiguredInput.memory (memoryPlan geometry) (router.readInput native)) data
  rw [projected]
  refine ⟨⟨?_, ?_, ?_, ?_, active, folded_straddle_reads _ _ _ _ _ _ compared⟩,
    residuals.1, residuals.2⟩
  all_goals
    simp only [reads, ReadSources.toInput, values, nativeValues, word_bit_slice, ram]
    erw [twoPart_right]
    rfl

end BinaryJoltQed.Piop.Composition
