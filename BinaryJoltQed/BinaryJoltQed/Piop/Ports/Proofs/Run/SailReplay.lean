import BinaryJoltQed.Machine.Run.Proofs.Traces
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Replay
import BinaryJoltQed.Piop.Ports.Proofs.Run.FinalOutputs

/-!
# Sail execution of the epoch-1 replay

The protection equations keep the native write and the aggregate port write zero on
each protected word. The admitted program supplies code coverage and the representation
of the concrete initial Sail state. Only the prefix before the first halt retires in
Sail. The state there already contains the masked outputs of the padded machine trace.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Piop.Composition (machineWindow publicRows)
open BinaryJoltQed.Piop.Composition.MachineProof (atDimensions selectedRows windowFields)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (ProtectedWord laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool
  protectedMask wordBit)
open BinaryJoltQed.Rv64i (CodeWord Halted KeepsWords Program Represents RunKeeps Word)
open BinaryJoltQed.Spec (AdmissibleRun Instance Shape admissibleRun_iff_machine haltPc
  ramImage represents_sailInit sailInit sailPrefix source_rows_and_code_protected)
open BinaryJoltQed.Verifier.Transcript (F128)
open private mask_map from BinaryJoltQed.Run.Protection
open private zero_word from BinaryJoltQed.Machine.Run.Proofs.History

variable {F : Type} [Field F] [CharP F 2] {rows : List CrossingRow}

section Protection

variable {widths : ChunkWidths} {pub : PublicRows (logKRam widths) (logKBytecode widths)}
  {ws : List (ℕ × ℕ)}

/-- One-hot RAM addressing isolates the native write. For the ports the check already
sums all writes at a word, exactly as the committed scan does.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
private theorem protectedScanStep {T : ℕ} {B : Fin T → Fin 256 → Bool}
    {bits : Fin T → Fin 256 → F} (embed : ∀ j c, bits j c = ofBool (B j c))
    (hot : Machine.Run.Hot widths B) (protect : ProtectionHolds widths bits rows pub ws)
    (j : Fin T) (k : Fin (2 ^ logKRam widths)) (hk : ProtectedWord ws k) :
    scanRam B widths rows pub (j.val + 1) k = scanRam B widths rows pub j.val k := by
  have mask : protectedMask (R := F) ws k = 1 := by
    rw [mask_map, show protectedMask (R := ZMod 2) ws k = 1 from hk, map_one]
  have ports : recordDelta rows j.val k = 0 := by
    apply (zero_word F _).mp
    intro i
    simpa only [mask, one_mul, recordIncrement_eq F, wordBit] using protect.2 k i j
  have native : nativeWrite B widths pub j.val k.val = 0 := by
    -- Specialize the native part of the machine lemma with its auxiliary record sum empty.
    have alone : Run.ProtectionHolds widths (fun t c => (ofBool (B t c) : F)) [] pub ws := by
      constructor
      · rw [← show bits = fun t c => ofBool (B t c) from funext fun t => funext (embed t)]
        exact protect.1
      · intro a i t
        simp [Run.recordIncrement, Rv64i.StraddleRecord.recordsAt]
    have zero := ((Machine.Run.protection_iff F hot ws).mp alone j k hk).1
    rw [nativeWrite, dite_eq_left j.isLt]
    exact zero
  unfold scanRam scanWord
  rw [Piop.Ports.Epoch1.history_succ, scanWrite, ite_eq_left j.isLt,
    Piop.Ports.Epoch1.cycleWrite, native]
  unfold recordDelta at ports
  simp [ports]

/-- RAM agreement transfers protection through the last update as well as earlier cycles. -/
private theorem protectedExtract [DecidableEq F] {logT : ℕ}
    {cfg : Bytecode.Configuration} {prog : Program} {low : Word}
    {B : Fin (2 ^ logT) → Fin 256 → Bool} {bits : Fin (2 ^ logT) → Fin 256 → F}
    (valid : ValidInstance cfg logT widths pub low prog)
    (embed : ∀ j c, bits j c = ofBool (B j c)) (chunks : Protocol.ChunksOneHot widths bits)
    (protect : ProtectionHolds widths bits rows pub ws) (j : Fin (2 ^ logT)) :
    KeepsWords (ProtectedWord ws) (extract cfg widths bits rows pub j.castSucc)
      (extract cfg widths bits rows pub j.succ) := by
  have ramExp : logKRam widths ≤ 64 := by have := valid.dims.ram.2; omega
  have ram := scanAgreesWithExtract cfg widths rows pub valid.encoded valid.lists ramExp
    bits B embed chunks
  intro k hk
  rw [ram j.succ, ram j.castSucc, Fin.val_succ, Fin.val_castSucc]
  exact protectedScanStep embed (hot_of_embed B widths embed chunks) protect j k hk

end Protection

/-- The live tables and pointwise checks yield a successful Sail execution from the public
initial state. The first halt has the header PC and the masked outputs, even when machine
cycles remain after that halt. Record capacity bounds are separate from execution. -/
theorem sailReplay_of_liveTables [DecidableEq F] {shape : Shape} (inst : Instance shape)
    {B : Fin (2 ^ shape.logT) → Fin 256 → Bool}
    (bits : Fin (2 ^ shape.logT) → Fin 256 → F)
    (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot inst.admitted.widths bits)
    (entry : Protocol.EntryPc inst.admitted.widths bits (publicRows inst))
    (final : FinalRowHalts shape.configuration inst.admitted.widths (publicRows inst)
      inst.statement.panic)
    (outputs : OutputsAgree inst.admitted.widths bits rows (publicRows inst))
    (protect : ProtectionHolds inst.admitted.widths bits rows (publicRows inst)
      inst.base.protectedWords)
    (laneRows : LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec)
    (integerRows : IntegerRecordsHold shape.configuration inst.admitted.widths bits rows
      (publicRows inst))
    (cycles : ℕ → LinkCycle)
    (decoded : ∀ j : Fin (2 ^ shape.logT), cycles j.val =
      linkCycleOf shape.configuration (laneRow shape.configuration B inst.admitted.widths
        (publicRows inst) j) (laneBase rows B inst.admitted.widths (publicRows inst) j)
        (laneParts B inst.admitted.widths j))
    (tables : ∀ family : Family, Table family)
    (layout : rows = (tables .load).live ++ (tables .store).live)
    (valid : ∀ f, (tables f).Valid)
    (inside : ∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam inst.admitted.widths)
    (key : ∀ f α b u, TableKeyLinkAt shape.logT (tables f) (fun n => (cycles n).key) α b u)
    (values : ∀ f, ∃ view v,
      ValueReads (tables f) view cycles
        (scanPairs B inst.admitted.widths (publicRows inst) rows (tables f)) v ∧
      ValueHolds (tables f) view v)
    (selector : ℕ → Bool)
    (control : ∀ j : Fin (2 ^ shape.logT), selector j.val =
      (laneRow shape.configuration B inst.admitted.widths (publicRows inst) j).crossesWord
        shape.configuration ((laneParts B inst.admitted.widths j).pos.toNat % 8))
    (coverage : CoverageHolds F128 shape.logT selector
      [(tables .load).records, (tables .store).records]) :
    let σ := extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
    ∃ (n : ℕ) (hn : n ≤ 2 ^ shape.logT) (states : Fin (n + 1) → SailState),
      AdmissibleRun inst n states ∧ haltPc inst n = inst.finalPc ∧
      (∀ j : Fin (n + 1), WholeRun.sailRun j.val (sailInit inst) = .ok () (states j)) ∧
      (∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
        (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) ∧
      Halted inst.source (σ ⟨n, Nat.lt_succ_of_le hn⟩) ∧
      (∀ j : Fin (n + 1), j.val < n →
        ¬ Halted inst.source (σ (Fin.castLE (Nat.succ_le_succ hn) j))) ∧
      σ ⟨n, Nat.lt_succ_of_le hn⟩ = σ (Fin.last _) := by
  intro σ
  obtain ⟨low, flag⟩ := windowFields inst
  have ordinary : shape.configuration.ap = false :=
    Piop.Router.Slots.Routing.no_expansion _ inst.admitted.validRegistration.1
  have admitted : ValidInstance shape.configuration shape.logT inst.admitted.widths
      (publicRows inst) (machineWindow inst).lowestAddress inst.source := by
    rw [low]
    exact (selectedRows inst).2
  rw [← low] at laneRows
  obtain ⟨trace, last, first, firstHalted, minimal, same, _⟩ :=
    traceRuns_of_liveTables (w := machineWindow inst) admitted ordinary flag bits embed chunks
      entry inst.statement.panic final outputs laneRows integerRows cycles decoded tables layout
      valid inside key values selector control coverage
  have kept : RunKeeps inst.source (machineWindow inst) (2 ^ shape.logT)
      (Run.initialState (publicRows inst)) (ProtectedWord inst.base.protectedWords) := by
    intro m hm u v before hs
    let j : Fin (2 ^ shape.logT) := ⟨m, hm⟩
    have reached := Run.Sail.run_prefix trace j.castSucc
    rw [trace.initial] at reached
    obtain rfl := Option.some.inj (reached.symm.trans before)
    obtain rfl := Option.some.inj ((trace.steps j).symm.trans hs)
    exact protectedExtract admitted embed chunks protect j
  have rep := (atDimensions inst (fun window rows =>
    Represents inst.source (ramImage inst.base) window (Run.initialState rows)
      (sailInit inst))).mpr (represents_sailInit shape inst)
  rw [← trace.initial] at rep
  have cover := (atDimensions inst (fun window _ =>
    ∀ k, CodeWord inst.source window k → ProtectedWord inst.base.protectedWords k)).mpr
    (source_rows_and_code_protected shape inst).2.2.2
  obtain ⟨n, hn, states, start, sail, reps, before⟩ :=
    Machine.Run.lift_trace trace (Nat.two_pow_pos _) last cover kept rep
  have lifted := (atDimensions inst (fun window rows => Machine.Run.AdmissibleSailRun inst.source
    (ramImage inst.base) window rows inst.statement.panic (ProtectedWord inst.base.protectedWords)
      n states)).mp sail
  obtain ⟨execution, pc⟩ := (admissibleRun_iff_machine shape inst n states).mpr ⟨start, lifted⟩
  have halted : Halted inst.source (σ ⟨n, Nat.lt_succ_of_le hn⟩) := by
    have eq := Option.some.inj ((reps (Fin.last n)).pc.symm.trans sail.halts.1)
    change (σ ⟨n, Nat.lt_succ_of_le hn⟩).pc = (publicRows inst).final at eq
    rw [Halted, eq]
    exact ⟨sail.halts.2.1, _, sail.halts.2.2, by cases inst.statement.panic <;> rfl⟩
  have index : (⟨n, Nat.lt_succ_of_le hn⟩ : Fin (2 ^ shape.logT + 1)) = first := by
    apply Fin.ext
    change n = first.val
    apply le_antisymm
    · exact le_of_not_gt fun lt => before ⟨first.val, Nat.lt_succ_of_lt lt⟩ lt firstHalted
    · exact le_of_not_gt fun lt => minimal ⟨n, Nat.lt_succ_of_le hn⟩ lt halted
  refine ⟨n, hn, states, execution, pc, ?_, reps, halted, before, ?_⟩
  · exact sailPrefix execution.initial (fun j => (execution.retires j).2.2)
  · rw [index]
    exact same

end BinaryJoltQed.Constraints.Run.Epoch1
