import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Memory.Value.Proofs.Record

/-!
# The memory value check at a fixed read report

The bytecode and cycle claims determine all four native output fields. The value batch
then authenticates the three history values used by the memory read check. Its two draws
and quartic rounds have the prices of the corresponding memory value phases.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction PFunctor FreeM Protocol EvalContext Reduce.Cycles Memory
open Reduce.Ports Ledger Verifier.Transcript
open scoped ENNReal NNReal

open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
open private value_points low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private nodeError_one from BinaryJoltQed.Piop.Ledger.Proofs.Statements

variable {s : Spec.Shape} {B : OracleBundle} {a : Verifier.Admitted}
  {v : TableView a B} {g : PortGeometry} {placement : PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}
  {claims : MemoryClaims native placement} {d : B.Data} {bits : BitTable a}

private theorem value_cost (t k : ℕ) (ht : t = s.logT)
    (c : ChallengeNode oracleRoles (Value.valueEvaluationProtocolSpec t k)) :
    Value.valueEvaluationRoundError t k c = price s .memoryValue 2 (PhaseMap.localIndex c) := by
  have mem {p : Phase} (h : p ∈ memoryValuePhases (BaseParameters.ofShape s) []) :
      bridgeCharge s (some p.id) = p.error := by
    apply charge_of_mem
    have h' : p ∈ memoryValuePhases (BaseParameters.ofShape s)
        ((ScheduleInputs.ofShape s).hosted .memoryValue) := h
    simp only [ledger, List.mem_append]
    tauto
  rcases c with ⟨_ | ⟨⟨⟩, _ | ⟨⟨⟩, n⟩⟩, h⟩
  · exact nodeError_one.symm.trans (mem (p :=
      ⟨⟨.memoryValue,0,.draw 0⟩, "memory.value coefficients", .binary 1⟩)
      (List.mem_append_left _ (.head _))).symm
  · exact nodeError_one.symm.trans (mem (p :=
      ⟨⟨.memoryValue,0,.draw 1⟩, "memory.value batching", .binary 1⟩)
      (List.mem_append_left _ (.tail _ (.head _)))).symm
  have rounds (m : ℕ) (node : ChallengeNode oracleRoles (FreeM.append
      (Value.quarticCodec.sumcheckProtocolSpec m) fun _ => Value.valuesProtocolSpec k)) :
      PhaseMap.localIndex node < m ∧
        combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (Value.quarticCodec.sumcheckProtocolSpec m)
          (fun _ => Value.valuesProtocolSpec k) (Value.quarticCodec.sumcheckRbrError m)
          (fun _ _ => 0) node = nodeError 4 := by
    induction m with
    | zero =>
      rcases node with ⟨_ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, _ | ⟨_, e⟩⟩⟩⟩⟩, h⟩
      all_goals exact nomatch h
    | succ m ih =>
      rcases node with ⟨_ | ⟨_, _ | ⟨⟨⟩, child⟩⟩, h⟩
      · exact nomatch h
      · refine ⟨Nat.zero_lt_succ _, ?_⟩
        change ((((4 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) = _
        rw [ENNReal.coe_div (by simp : (Fintype.card F128 : ℝ≥0) ≠ 0), ENNReal.coe_natCast,
          ENNReal.coe_natCast]
        rfl
      · obtain ⟨lt, eq⟩ := ih ⟨child,h⟩
        refine ⟨?_, eq⟩
        change 0 + (1 + _) < _
        rw [Nat.zero_add]
        exact (Nat.add_lt_add_left lt 1).trans_eq (Nat.one_add m)
  let node : ChallengeNode oracleRoles (FreeM.append
      (Value.quarticCodec.sumcheckProtocolSpec t) fun _ => Value.valuesProtocolSpec k) := ⟨n,h⟩
  have hc := rounds t node
  change _ = price s _ 2 (1 + (1 + PhaseMap.localIndex node))
  rw [price, ite_eq_right (by omega), show 1 + (1 + PhaseMap.localIndex node) - 2 =
    PhaseMap.localIndex node by omega]
  refine hc.2.trans (mem (p := ⟨⟨.memoryValue,0,.round (PhaseMap.localIndex node)⟩,
    "memory.value round", .binary 4⟩) (List.mem_append_right _ ?_)).symm
  have base (i : Fin s.logT) : Hosted.paddedDegree s.logT s.logT (fun _ => 4) i = 4 := by
    simp [Hosted.paddedDegree, i.isLt]
  have deg : hostedDegrees s.logT 4 [] = List.replicate s.logT 4 :=
    (congrArg List.ofFn (funext base)).trans (List.ofFn_const _ _)
  unfold hostedRoundPhases
  rw [show (BaseParameters.ofShape s).logT = s.logT from rfl, deg, List.map_replicate]
  exact round_mem _ _ _ (hc.1.trans_eq ht)

private theorem reg_eq (native : Bytecode.NativeConfiguration a) (placement : PortPlacement g v)
    (addr : Fin (readConfig native).logKRam → F128) :
    Value.registerPoint (valueTables native placement) addr =
      Read.registerPoint (config := readConfig native) addr := by
  funext i
  have bound : (readConfig native).logKRam - 5 + i.val < (readConfig native).logKRam := by
    have : 5 ≤ (readConfig native).logKRam := (readConfig native).ramBound
    omega
  change EvalContext.coord addr ((readConfig native).logKRam - 5 + i.val) = _
  rw [EvalContext.coord, dite_eq_left bound]
  rfl

theorem value_native (same : (valueTables native placement).trace d = fieldTable bits)
    (bc : Bytecode.ConfiguredClaimsHold a native occ (claims.bytecode occ) bits)
    {out : Bytecode.ConfiguredOutput a native occ}
    (canonical : CanonicalClaimsHold (claims.nativeInput out) (fieldTable bits)) :
    claims.value.values = Value.nativeValuesAt (valueTables native placement)
      claims.reads.aRam (fun i => claims.router.slot (Fin.castLE (by decide) i))
      claims.value.r₅ d := by
  have unpack {n : ℕ} (p : Fin n → F128) : pointOf (Vector.ofFn p) = p := by
    funext i
    simp [pointOf]
  unfold CanonicalClaimsHold at canonical
  simp only [MemoryClaims.nativeInput, unpack] at canonical
  erw [unpack claims.value.r₅, unpack claims.reads.aRam] at canonical
  have rd := congrArg (fun c => c.rdWaWrite) bc.1
  have st := congrArg (fun c => c.store) bc.1
  unfold Value.nativeValuesAt
  apply (Verifier.Stages.Memory.Value.Values.mk.injEq _ _ _ _ _ _ _ _).mpr
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold Value.writeAddressTable
    rw [same]
    exact rd
  · unfold Value.storeTable
    rw [same]
    exact st
  · unfold Value.incrementTable
    rw [same, low_bits]
    exact canonical.2.2.2.2.2.2.2.trans (sum_table (slice claims.router.slot 0 6) claims.value.r₅
      (Tables.incTable (fieldTable bits))).symm
  · unfold Value.ramAddressTable
    rw [same]
    exact canonical.2.2.1.trans (sum_table claims.reads.aRam claims.value.r₅
      (Tables.ramRa a.widths (fieldTable bits))).symm

def AddressValues (native : Bytecode.NativeConfiguration a) (bits : BitTable a)
    (r : Read.ReadOutput (readConfig native)) : Prop :=
  let x := Read.registerPoint (config := readConfig native) r.aRam
  r.values.rs1Ra = Read.twoPartValue x r.r₄ (Tables.rs1Ra a.widths (fieldTable bits) native.pub) ∧
  r.values.rs2Ra = Read.twoPartValue x r.r₄ (Tables.rs2Ra a.widths (fieldTable bits) native.pub) ∧
  r.values.rdWa = Read.twoPartValue x r.r₄ (Tables.rdWa a.widths (fieldTable bits) native.pub) ∧
  r.values.ramRa = Read.twoPartValue r.aRam r.r₄ (Tables.ramRa a.widths (fieldTable bits))

theorem read_addresses (bc : Bytecode.ConfiguredClaimsHold a native occ (claims.bytecode occ) bits)
    {out : Bytecode.ConfiguredOutput a native occ}
    (canonical : CanonicalClaimsHold (claims.nativeInput out) (fieldTable bits)) :
    AddressValues native bits claims.reads := by
  have unpack {n : ℕ} (p : Fin n → F128) : pointOf (Vector.ofFn p) = p := by
    funext i
    simp [pointOf]
  unfold CanonicalClaimsHold at canonical
  simp only [MemoryClaims.nativeInput, unpack] at canonical
  erw [unpack claims.reads.r₄, unpack claims.reads.aRam] at canonical
  unfold AddressValues
  dsimp only
  rw [← reg_eq native placement]
  let x := Value.registerPoint (valueTables native placement) claims.reads.aRam
  exact ⟨(congrArg (fun c => c.rs1Ra) bc.1).trans
      (sum_table x claims.reads.r₄ (Tables.rs1Ra a.widths (fieldTable bits) native.pub)),
    (congrArg (fun c => c.rs2Ra) bc.1).trans
      (sum_table x claims.reads.r₄ (Tables.rs2Ra a.widths (fieldTable bits) native.pub)),
    (congrArg (fun c => c.rdWaRead) bc.1).trans
      (sum_table x claims.reads.r₄ (Tables.rdWa a.widths (fieldTable bits) native.pub)),
    canonical.2.1⟩

theorem read_values (same : (valueTables native placement).trace d = fieldTable bits)
    (router : RouterClaims a g) (r : Read.ReadOutput (readConfig native))
    (point : r.p = fun i => router.slot (Fin.castLE (by decide) i))
    (addresses : AddressValues native bits r)
    (values : (Value.projectInput (valueView native placement router) r, d) ∈
      Value.inputLanguage (valueTables native placement)) :
    r.values = Read.portTrueValues (readConfig native) (readHooks native placement)
      bits d r.p r.γp r.aRam r.r₄ := by
  have history : Read.portProtectedRamVal (readConfig native) (readHooks native placement)
      bits d r.γp = Value.portRamValTable (valueTables native placement) r.γp d := by
    funext k i j
    unfold Read.portProtectedRamVal Read.portRamVal Value.portRamValTable Tables.protectedRamVal
    rw [same, add_right_comm]
    rfl
  have opened := (Value.inputLanguage_iff_portValueClaims _ _ _).mp values
  have hp : (Value.projectInput (valueView native placement router) r).p = r.p := point.symm
  obtain ⟨ha, hr⟩ := value_points native placement router r
  rw [Value.ValueInput.aReg, ha, hr, hp, reg_eq] at opened
  obtain ⟨reg, ram, finalVal⟩ := opened
  unfold Read.portTrueValues Read.trueValues
  dsimp only
  apply (Verifier.Stages.Memory.Read.Values.mk.injEq _ _ _ _ _ _ _ _ _ _ _ _ _ _).mpr
  refine ⟨addresses.1, addresses.2.1, addresses.2.2.1, ?_, addresses.2.2.2, ?_, ?_⟩
  · simp only [same, mleAt, Finset.mul_sum] at reg
    simp only [Read.threePartValue, mul_assoc]
    exact reg
  · rw [history]
    simp only [mleAt, Finset.mul_sum] at ram
    simp only [Read.threePartValue, mul_assoc]
    exact ram
  · simp only [Value.portRamFinalTable, same, mleAt, Finset.mul_sum] at finalVal
    simp only [Read.portRamFinal, Read.twoPartValue, mul_assoc]
    exact finalVal

set_option maxHeartbeats 800000 in
theorem value_step (ht : a.logT = s.logT) (native : Bytecode.NativeConfiguration a)
    (placement : PortPlacement g v) (router : RouterClaims a g)
    (r : Read.ReadOutput (readConfig native)) (d : B.Data)
    (P : Prop) (rest : Value.ValueClaims (valueTables native placement) → Batches B)
    (tail : ∀ values, (rest values).Proves s d
      ((Value.pendingOutput (valueView native placement router) (r, values), d) ∈
        Value.outputLanguage (valueTables native placement) ∧ P)) :
    (Batches.applyBatch (Value.recordProtocol _ (valueView native placement router)) r
      (PhaseMap.hosted .memoryValue 2) (fun out => rest out.2)).Proves s d
      ((Value.projectInput (valueView native placement router) r, d) ∈
        Value.inputLanguage (valueTables native placement) ∧ P) := by
  let view := valueView native placement router
  refine Batches.proves_apply (Value.record_round_by_round_sound _ _ view (fun _ _ => P))
    (fun c => (value_cost _ _ ht c).le) ?_
  intro tr
  obtain ⟨_, output, data, _⟩ := Value.record_evaluation_keeps_record _ _ view r d tr
  dsimp only
  have keep : ((Value.recordProtocol _ view r).eval d tr).2 =
      (Value.updateOutput r ((Value.protocol _ (Value.projectInput view r)).eval d tr).2.1, d) :=
    Prod.ext output data
  rw [keep]
  dsimp only [Value.updateOutput]
  exact tail _

end BinaryJoltQed.Piop.Composition.Configured
