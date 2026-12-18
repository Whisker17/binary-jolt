import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.BytecodePrice
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction

/-!
# The bytecode host in the configured ledger

The coefficient draw, the optional occupied-port draw and the joint host
consume the consecutive nodes labelled by the bytecode batch. The schedule
of the host is fixed by the record and port windows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Hosted Verifier.Transcript Integer.Bridge Reduce.Ports
  PFunctor FreeM Ledger

open scoped ENNReal
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

variable {s : Spec.Shape} {O : OracleBundle}

private theorem bytecode_host_cost (b : BytecodeBatch O)
    (degrees : List.ofFn (degreeSchedule b.shape b.shapes) =
      hostedDegrees s.logKBytecode 2 ((ScheduleInputs.ofShape s).hosted .memoryBytecode))
    (active : Bool)
    (batching : bridgeCharge s (some ⟨.memoryBytecode,0,.draw (1 + active.toNat)⟩) = nodeError 1)
    (n : ChallengeNode oracleRoles (FreeM.append (hostProtocolSpec b.shape b.shapes)
      fun _ => OracleProtocolSpec.done)) :
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec b.shape b.shapes)
      (fun _ => OracleProtocolSpec.done) (hostRbrError b.shape b.shapes)
      (fun _ _ => 0) n =
      price s .memoryBytecode (2 + active.toNat)
        (1 + (active.toNat + PhaseMap.localIndex n)) := by
  let cost := fun i => price s .memoryBytecode (2 + active.toNat)
    (1 + (active.toNat + i))
  refine priced_done _ cost (variable_host_cost _ _ cost ?_ ?_) n
  · unfold cost price
    rw [Nat.add_zero, ite_eq_left (by omega)]
    exact batching
  intro i
  unfold cost price
  rw [ite_eq_right (by omega), show
    1 + (active.toNat + (1 + i.val)) - (2 + active.toNat) = i.val by omega]
  apply bytecode_mem (p := ⟨⟨.memoryBytecode,0,.round i.val⟩, "memory.bytecode round",
    .binary (degreeSchedule b.shape b.shapes i)⟩)
  apply List.mem_append_right
  rw [hostedRoundPhases, ← show List.ofFn (degreeSchedule b.shape b.shapes) =
    hostedDegrees (BaseParameters.ofShape s).logKBytecode 2
      ((ScheduleInputs.ofShape s).hosted .memoryBytecode) from degrees]
  exact degree_mem _ _ _ _

private theorem port_cost (b : BytecodeBatch O) (g : PortGeometry)
    (degrees : List.ofFn (degreeSchedule b.shape b.shapes) =
      hostedDegrees s.logKBytecode 2 ((ScheduleInputs.ofShape s).hosted .memoryBytecode))
    (active : Bool) (on : active = !(occupiedFamilies g).isEmpty)
    (param : active = true → bridgeCharge s (some ⟨.memoryBytecode,0,.draw 1⟩) =
      nodeError (parameterLoss g))
    (batching : bridgeCharge s (some ⟨.memoryBytecode,0,.draw (1 + active.toNat)⟩) = nodeError 1)
    (n : ChallengeNode oracleRoles (FreeM.append (portPhaseSpec g active) fun _ =>
      FreeM.append (hostProtocolSpec b.shape b.shapes) fun _ => OracleProtocolSpec.done)) :
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (portPhaseSpec g active)
      (fun _ => FreeM.append (hostProtocolSpec b.shape b.shapes) fun _ => OracleProtocolSpec.done)
      (portPhaseError g active) (fun _ =>
        combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec b.shape b.shapes)
          (fun _ => OracleProtocolSpec.done) (hostRbrError b.shape b.shapes) fun _ _ => 0) n =
      price s .memoryBytecode (2 + active.toNat) (1 + PhaseMap.localIndex n) := by
  cases active
  · have cost := bytecode_host_cost b degrees false batching n
    simp only [Bool.toNat_false, Nat.zero_add] at cost
    exact cost
  · have nonempty : (occupiedFamilies g).isEmpty = false := by
      simpa only [Bool.not_eq_true'] using on.symm
    revert n
    let q := FreeM.append (hostProtocolSpec b.shape b.shapes) fun _ => OracleProtocolSpec.done
    change ∀ n : ChallengeNode oracleRoles
        (FreeM.append (parameterProtocolSpec g) fun _ => q),
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (parameterProtocolSpec g)
        (fun _ => q) (fun _ => nodeError (parameterLoss g)) (fun _ =>
          combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostProtocolSpec b.shape b.shapes)
            (fun _ => OracleProtocolSpec.done) (hostRbrError b.shape b.shapes) fun _ _ => 0) n =
        price s .memoryBytecode (2 + true.toNat) (1 + PhaseMap.localIndex n)
    rw [parameterProtocolSpec, ite_eq_right (by rw [nonempty]; decide)]
    intro n
    rcases n with ⟨_ | ⟨⟨⟩, child⟩, h⟩
    · exact (param rfl).symm
    · exact bytecode_host_cost b degrees true batching ⟨child, h⟩

/-- Every challenge of either bytecode schedule has the price of its label. -/
theorem bytecode_charge (b : BytecodeBatch O) (geometry : b.schedule.geometry = headerPorts s)
    (degrees : List.ofFn (degreeSchedule b.shape b.shapes) =
      hostedDegrees s.logKBytecode 2 ((ScheduleInputs.ofShape s).hosted .memoryBytecode)) :
    b.roundError = bridgeCharge s ∘ PhaseMap.hosted .memoryBytecode
      (2 + b.schedule.occupied.toNat) := by
  obtain ⟨coef, param, batching⟩ := bytecode_draws s
  funext c
  rcases c with ⟨_ | ⟨⟨⟩, child⟩, h⟩
  · change (Fintype.card F128 : ℝ≥0∞)⁻¹ = price s .memoryBytecode
      (2 + b.schedule.occupied.toNat) 0
    rw [price, ite_eq_left (by omega), coef, nodeError_one]
  · rw [← geometry] at param batching
    exact port_cost b b.schedule.geometry degrees b.schedule.occupied rfl param batching ⟨child,h⟩

end BinaryJoltQed.Piop.Composition.Configured
