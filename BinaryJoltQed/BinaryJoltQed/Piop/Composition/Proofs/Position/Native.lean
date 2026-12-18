import BinaryJoltQed.Piop.Composition.Proofs.Position.Trace

/-!
# Challenge counts for the native windows

Each Sum-check contributes one challenge per round. The link, comparison and
port phases also depend on the occupied families. The proofs below check that
every vector charged by these batches has at least one coordinate.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Hosted Integer.Bridge Reduce.Ports Router Verifier.Transcript Protocol
open Memory

/-- A vector with a coordinate gives a nontrivial challenge. -/
private theorem countVector {size n : ℕ} {tail : OracleProtocolSpec}
    (positive : 0 < size) (next : Count tail n) :
    Count (OracleProtocolSpec.challenge (Fin size → F128) tail) (1 + n) := by
  have : Nonempty (Fin size) := ⟨⟨0, positive⟩⟩
  exact Count.challenge next

/-- Sending the last message of a batch does not advance the phase index. -/
private theorem countTerminal (X : Type) [Nonempty X] :
    Count (OracleProtocolSpec.message X fun _ => OracleProtocolSpec.done) 0 :=
  Count.message fun _ => Count.done

/-- A varying degree changes the message size but leaves one challenge per round. -/
private theorem countScheduled (bound : ℕ) (degrees : ℕ → ℕ) (rounds : ℕ) :
    Count (scheduledSumcheckProtocolSpec bound degrees rounds) rounds := by
  induction rounds with
  | zero => exact Count.done
  | succ n ih =>
    have step : Count (scheduledCodec bound (degrees n)).roundProtocolSpec 1 := by
      change Count (OracleProtocolSpec.message (Fin (degrees n) → F128) fun _ =>
        OracleProtocolSpec.challenge F128 OracleProtocolSpec.done) 1
      exact Count.message fun _ => Count.challenge Count.done
    have total := step.append ih
    rw [Nat.add_comm 1 n] at total
    exact total

/-- A nonempty native claim list makes the batching vector nontrivial for every host. -/
private theorem countHost (shape : NativeShape) (shapes : List MemberShape)
    (positive : 0 < shape.claimCount) :
    Count (hostProtocolSpec shape shapes) (1 + hostRounds shape shapes) := by
  have terminal : Count (hostTerminalProtocolSpec shape shapes) 0 :=
    Count.message fun _ => Count.message fun _ => Count.done
  have rounds : Count (hostRoundsProtocolSpec shape shapes) (hostRounds shape shapes) :=
    countScheduled _ _ _
  exact countVector (Nat.add_pos_left positive _) (rounds.append terminal)

/-- The outer equality point and the joint batching vector precede the hosted rounds. -/
theorem NativeWindows.count_outer (w : NativeWindows) (shapes : List MemberShape) :
    Count (w.outer shapes).spec (2 + hostRounds (outerShape w.cycles) shapes) := by
  rw [show 2 = 1 + 1 by rfl, Nat.add_assoc]
  exact countVector (Nat.add_pos_left (by decide : 0 < 6) _)
    (countHost (outerShape w.cycles) shapes Nat.one_pos)

/-- The native slot batch draws the two lane weights together and then the scale. -/
theorem count_slots : Count (Slots.configuredProtocolSpec []) (2 + 17) := by
  have terminal : Count Slots.foldProtocolSpec 0 := countTerminal _
  exact countVector (by decide : 0 < 2)
    (Count.challenge ((Count.sumcheck Slots.quadraticCodec 17).append terminal))

/-- The gather exit message separates the six prefix rounds from the eleven remaining rounds. -/
theorem count_prefixed (shapes : List MemberShape) :
    Count (Slots.prefixedProtocolSpec shapes) (2 + 17) := by
  have headRounds : Count (prefixHeadProtocolSpec Slots.slotsShape shapes wordBits) 6 :=
    countScheduled _ _ _
  have tailRounds : Count (prefixTailProtocolSpec Slots.slotsShape wordBits) 11 :=
    countScheduled _ _ _
  have tail := tailRounds.append (countTerminal (Fin Slots.slotsShape.valueCount → F128))
  have exit : Count (OracleProtocolSpec.message F128 fun _ =>
      PFunctor.FreeM.append (prefixTailProtocolSpec Slots.slotsShape wordBits) fun _ =>
        OracleProtocolSpec.message (Fin Slots.slotsShape.valueCount → F128) fun _ =>
          OracleProtocolSpec.done) 11 := Count.message fun _ => tail
  have prefixBatch : Count (prefixProtocolSpec Slots.slotsShape shapes wordBits) (1 + 17) :=
    countVector (Nat.add_pos_left (by decide : 0 < Slots.slotsShape.claimCount) _)
      (headRounds.append exit)
  exact countVector (by decide : 0 < 2) (prefixBatch.append Count.done)

/-- Every occupied family supplies a triple even when its record point has no coordinates. -/
private theorem countCycles (geometry : PortGeometry) (cycles count : ℕ)
    (Opening : Type) [Nonempty Opening] (positive : 0 < count) :
    Count (Cycles.configuredProtocolSpec cycles (linkPhase geometry) count Opening)
      ((1 + (linkPhase geometry).isSome.toNat) + cycles) := by
  have core : Count (Cycles.configuredCoreSpec cycles count Opening) (1 + cycles) :=
    countVector positive ((Count.sumcheck Cycles.quinticCodec cycles).append (countTerminal Opening))
  unfold linkPhase
  cases occupiedFamilies geometry with
  | nil => exact core
  | cons family rest =>
    let phase : Cycles.LinkPhase :=
      ⟨((family :: rest).map fun f => 3 + geometry.recordBits f).sum,
        false, false, 0, 0, geometry.occupied .load, geometry.occupied .store⟩
    have draws : 0 < phase.draws := by
      simp only [phase, List.map_cons, List.sum_cons]
      omega
    have link : Count (Cycles.linkPhaseSpec phase) 1 :=
      countVector draws (countTerminal phase.Targets)
    change Count _ (2 + cycles)
    rw [show 2 = 1 + 1 by rfl, Nat.add_assoc]
    exact link.append core

/-- Zeroes provide a native cycle message for every choice of optional cells. -/
private theorem cycleValuesNonempty (advice load store : Bool) :
    Nonempty (CycleValues advice load store) :=
  ⟨⟨Verifier.Stages.Router.Cycles.Values.ofVector (Vector.replicate 18 0),
    fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0⟩⟩

/-- The straddle report always permits zero weights and zero shared cells. -/
private theorem straddleNonempty (load store : Bool) : Nonempty (StraddleOpening load store) :=
  ⟨⟨fun _ => ⟨0, 0⟩, 0⟩⟩

attribute [local instance] cycleValuesNonempty straddleNonempty

/-- The five native routers suffice to make the batching draw nonempty. -/
theorem NativeWindows.count_cyclesOnly (w : NativeWindows) :
    Count w.cyclesOnly.spec ((1 + (linkPhase w.ports).isSome.toNat) + w.cycles) :=
  countCycles w.ports w.cycles _ _ (Nat.add_pos_left (by decide : 0 < 5) _)

/-- The gather changes the size of the batching vector without adding a phase. -/
theorem NativeWindows.count_cyclesWithGather (w : NativeWindows) (records : RecordWindows) :
    Count (w.cyclesWithGather records).spec ((1 + (linkPhase w.ports).isSome.toNat) + w.cycles) :=
  countCycles w.ports w.cycles _ _ (Nat.add_pos_left (by decide : 0 < 5 + (0 + 1)) _)

/-- The certificate contributes a coordinate even without any record bits or reads. -/
theorem RecordWindows.count_preparation (records : RecordWindows) :
    Count records.preparation.spec 1 := by
  unfold RecordWindows.preparation
  dsimp only [Moves.batch]
  refine Count.message fun _ => countVector ?_ Count.done
  omega

/-- Each port endpoint is a message with no intervening challenge. -/
private theorem countReadMessages (count : ℕ) : Count (Read.messagesProtocolSpec count) 0 := by
  induction count with
  | zero => exact Count.done
  | succ _ ih => exact Count.message fun _ => ih.append Count.done

/-- After each comparison draw the prover sends a target, then the verifier draws again. -/
private theorem countComparisons (comparisons : List Read.ComparisonShape)
    (ports : ∀ shape ∈ comparisons, 0 < shape.ports) :
    Count (Read.comparisonPhasesProtocolSpec comparisons) (comparisons.length + 1) := by
  induction comparisons with
  | nil => exact countVector (by decide : 0 < 3) Count.done
  | cons shape rest ih =>
    have : Nonempty (Fin shape.ports) := ⟨⟨0, ports shape List.mem_cons_self⟩⟩
    have next := ih (fun s hs => ports s (List.mem_cons_of_mem _ hs))
    rw [List.length_cons, Nat.add_comm _ 1]
    exact Count.challenge (Count.message fun _ => next.append Count.done)

/-- The protection draw always contains the native protection coefficient. -/
private theorem countReadTail (plan : Read.PortPlan) (address cycles : ℕ) :
    Count (Read.afterComparisonsProtocolSpec plan address cycles) (1 + (1 + (address + cycles))) := by
  have values : Count (Read.readValuesProtocolSpec plan) 0 := by
    iterate 7 refine Count.message fun _ => ?_
    exact (countReadMessages _).append Count.done
  have : Nontrivial (Read.ProtectionDraw address plan) := by
    cases plan <;> unfold Read.ProtectionDraw <;> infer_instance
  exact Count.challenge (countVector (by decide : 0 < 3)
    ((Count.sumcheck cubicCodec (address + cycles)).append values))

/-- With comparisons the output point and register weights occupy separate phases. -/
theorem NativeWindows.count_read (w : NativeWindows) (ram : 0 < Tables.logKRam w.widths) :
    let plan := memoryPlan w.ports
    let comparisons := Read.portComparisons plan
    Count (Read.configuredProtocolSpec plan (Tables.logKRam w.widths) w.cycles)
      ((if comparisons.isEmpty then 3 else 4 + comparisons.length) +
        (Tables.logKRam w.widths + w.cycles)) := by
  intro plan comparisons
  have ports : ∀ shape ∈ comparisons, 0 < shape.ports := by
    intro shape present
    obtain ⟨family, member, eq⟩ := List.mem_filterMap.mp present
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp member
    cases eq
    exact Nat.one_pos
  have tail := countReadTail plan (Tables.logKRam w.widths) w.cycles
  unfold Read.configuredProtocolSpec
  change Count (OracleProtocolSpec.challenge (Read.OutputDraw _ comparisons)
    (PFunctor.FreeM.append (Read.comparisonsProtocolSpec comparisons) fun _ =>
      Read.afterComparisonsProtocolSpec plan _ _)) _
  generalize comparisons = cs at ports ⊢
  cases cs with
  | nil =>
    simp only [List.isEmpty_nil, ↓reduceIte, Read.OutputDraw]
    rw [show 3 = 1 + (1 + 1) by rfl, Nat.add_assoc, Nat.add_assoc]
    exact Count.challenge tail
  | cons shape rest =>
    have phases := countComparisons (shape :: rest) ports
    simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
    rw [show 4 + (shape :: rest).length + (Tables.logKRam w.widths + w.cycles) =
      1 + ((shape :: rest).length + 1 + (1 + (1 + (Tables.logKRam w.widths + w.cycles)))) by omega]
    exact countVector ram (phases.append tail)

/-- Both coefficient pairs are drawn before the value rounds, independently of writer count. -/
theorem NativeWindows.count_value (w : NativeWindows) :
    Count (Value.valueEvaluationProtocolSpec w.cycles (Read.writerCount (memoryPlan w.ports)))
      (2 + w.cycles) := by
  have values : Count (Value.valuesProtocolSpec (Read.writerCount (memoryPlan w.ports))) 0 := by
    iterate 5 refine Count.message fun _ => ?_
    exact Count.done
  rw [show 2 = 1 + 1 by rfl, Nat.add_assoc]
  exact countVector (by decide : 0 < 2) (countVector (by decide : 0 < 2)
    ((Count.sumcheck Value.quarticCodec w.cycles).append values))

/-- A present family contributes at least its bound weight to the port vector. -/
private theorem countPort (geometry : PortGeometry) :
    Count (portPhaseSpec geometry (!(occupiedFamilies geometry).isEmpty))
      (!(occupiedFamilies geometry).isEmpty).toNat := by
  cases families : occupiedFamilies geometry with
  | nil => exact Count.done
  | cons family rest =>
    change Count (parameterProtocolSpec geometry) 1
    rw [parameterProtocolSpec, families]
    have positive : 0 < parameterCount geometry := by
      rw [parameterCount, families, List.map_cons, List.sum_cons]
      exact Nat.add_pos_left (Nat.add_pos_left (Nat.succ_pos _) _) _
    exact countVector positive Count.done

/-- Bytecode draws folding weights, optional port parameters and the joint batching weights. -/
theorem NativeWindows.count_bytecode (w : NativeWindows) (records : List MemberShape) :
    Count (w.bytecode records).spec
      ((2 + (!(occupiedFamilies w.ports).isEmpty).toNat) + w.byteRounds records) := by
  let native : NativeShape :=
    ⟨1, Tables.logKBytecode w.widths, w.bytecode_pos, fun _ => 2, fun _ => by decide, 1⟩
  let occupied := !(occupiedFamilies w.ports).isEmpty
  have host := countHost native (records ++ plannedPorts w.ports) Nat.one_pos
  have first : 0 < 17 + (w.advice.toNat + occupied.toNat) := Nat.add_pos_left (by decide) _
  have total := countVector first ((countPort w.ports).append (host.append Count.done))
  change Count _ ((2 + occupied.toNat) + hostRounds native (records ++ plannedPorts w.ports))
  have counts (ports rounds : ℕ) : 2 + ports + rounds = 1 + (ports + (1 + rounds)) := by omega
  rw [counts]
  exact total

/-- The deferred family member, when present, uses the native cycle window. -/
theorem NativeWindows.count_reduction (w : NativeWindows) (columns families : ℕ) :
    Count (w.reduction columns families).spec (2 + w.cycles) := by
  let member : MemberShape := ⟨w.cycles, fun _ => 2, fun _ => by decide, 0, true⟩
  let shapes := if w.deferred families then [member] else []
  have rounds : hostRounds (w.cycleShape families) shapes = w.cycles := by
    unfold shapes
    split <;> simp [hostRounds, member, cycleShape]
  have host := countHost (w.cycleShape families) shapes (Nat.add_pos_left (by decide : 0 < 4) _)
  rw [rounds] at host
  rw [show 2 = 1 + 1 by rfl, Nat.add_assoc]
  exact Count.challenge (host.append Count.done)

/-- Only a deferred family opens columns. Auxiliary queries add no challenge. -/
theorem NativeWindows.count_opening (w : NativeWindows) (families : ℕ) (auxiliary : Bool) :
    Count (w.opening families auxiliary).spec
      (if w.deferred families then 2 + (8 + w.sheets) else 0) := by
  have main : Count (w.columns (w.deferred families)).spec
      (if w.deferred families then 2 + (8 + w.sheets) else 0) := by
    cases w.deferred families with
    | false => exact Count.done
    | true =>
      change Count _ (2 + (8 + w.sheets))
      rw [show 2 = 1 + 1 by rfl, Nat.add_assoc]
      exact countVector (Nat.mul_pos (by decide : 0 < 256) (Nat.two_pow_pos w.traceSheets))
        (Count.challenge ((Count.sumcheck Openings.columnCodec (8 + w.sheets)).append Count.done))
  cases auxiliary
  · exact main
  · exact main.append Count.done

end BinaryJoltQed.Piop.Composition
