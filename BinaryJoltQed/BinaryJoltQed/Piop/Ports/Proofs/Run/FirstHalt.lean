import BinaryJoltQed.Piop.Ports.Proofs.Run.CapacityReplay

/-!
# The first halt of the committed epoch-1 sheets

The search includes the state after the last cycle. An empty execution can halt at
the entry PC, and a full trace can reach its halt without a single padding row.
`crates/binary-jolt-trace/src/adapt.rs::adapt`,
`crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall`
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (NativeRows machineWindow publicRows)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Piop.Integer.Records (MOpcode)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKBytecode logKRam ofBool)
open BinaryJoltQed.Rv64i (Halted Program Represents State)
open BinaryJoltQed.Spec (AdmissibleRun Instance Shape haltPc ramImage sailInit selectedPlan)
open BinaryJoltQed.Spec.Epoch1 (FitsCapacity PlacedHeader)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {shape : Shape}

open Classical in
/-- On sheets with no halt the search returns the trace bound. -/
private noncomputable def firstHaltOrBound {T K : ℕ} (source : Program)
    (σ : Fin (T + 1) → State K) : ℕ :=
  if found : ∃ i : ℕ, ∃ hi : i < T + 1, Halted source (σ ⟨i, hi⟩) then
    Nat.find found
  else T

private theorem firstHaltOrBound_eq {T K n : ℕ} (source : Program)
    (σ : Fin (T + 1) → State K) (hn : n ≤ T)
    (halted : Halted source (σ ⟨n, Nat.lt_succ_of_le hn⟩))
    (before : ∀ j : Fin (n + 1), j.val < n →
      ¬ Halted source (σ (Fin.castLE (Nat.succ_le_succ hn) j))) :
    firstHaltOrBound source σ = n := by
  classical
  have found : ∃ i : ℕ, ∃ hi : i < T + 1, Halted source (σ ⟨i, hi⟩) :=
    ⟨n, Nat.lt_succ_of_le hn, halted⟩
  rw [firstHaltOrBound, dite_eq_left found]
  refine le_antisymm (Nat.find_min' found ⟨Nat.lt_succ_of_le hn, halted⟩)
    (le_of_not_gt fun lt => ?_)
  obtain ⟨_, hit⟩ := Nat.find_spec found
  exact before ⟨_, Nat.lt_succ_of_lt lt⟩ lt hit

/-- Sheet zero and the live load and store rows determine the trace before any
checks on the sheets. The public context supplies the program and native tables.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
private noncomputable def epoch1Replay (frame : PlacedHeader) (source : Program)
    (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (sheets : frame.Sheets) : ℕ :=
  let B := sheets ⟨0, Nat.two_pow_pos _⟩
  let tables := frame.decodeTable sheets
  let rows := (tables .load).live ++ (tables .store).live
  firstHaltOrBound source (extract (logT := frame.logT) frame.registration.configuration widths
    (fun j c => (ofBool (B j c) : F128)) rows pub)

/-- Reindexing the native columns and changing their field embedding preserve
the Boolean trace on which the search runs. -/
private theorem search_eq (inst : Instance shape) (F : Type) [Field F] [DecidableEq F]
    {t : ℕ} (time : t = shape.logT) (B : Fin (2 ^ t) → Fin 256 → Bool)
    (rows : List CrossingRow) :
    firstHaltOrBound inst.source (extract (logT := t) shape.configuration inst.admitted.widths
      (fun j c => (ofBool (B j c) : F128)) rows (publicRows inst)) =
    firstHaltOrBound inst.source (extract (logT := shape.logT) shape.configuration inst.admitted.widths
      (fun j c => (ofBool (B (Fin.cast (congrArg (2 ^ ·) time.symm) j) c) : F))
      rows (publicRows inst)) := by
  subst t
  exact congrArg (fun table => firstHaltOrBound inst.source
    (fun j : Fin (2 ^ shape.logT + 1) =>
      stateAt table inst.admitted.widths (publicRows inst) rows shape.configuration j.val))
    ((Run.Sound.boolOf_embed (F := F128) B).trans (Run.Sound.boolOf_embed (F := F) B).symm)

/-- The count extracted from the original sheets selects the very Sail prefix
whose class counts and shared slots fit the placed header. Its final PC is the
one in that header, even when the halt repeats through the padded suffix.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`,
`crates/binary-jolt-verifier/src/bitz/front.rs::plan` -/
theorem firstHalt_of_liveTables (inst : Instance shape) (frame : PlacedHeader)
    (sheets : frame.Sheets) (time : frame.logT = shape.logT)
    (cfg : frame.registration.configuration = shape.configuration)
    (widths : frame.widths = inst.admitted.widths) (finish : frame.header.finalPc = inst.finalPc)
    (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool) :
    let B := fun j : Fin (2 ^ shape.logT) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := frame.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    let row := laneRow shape.configuration B inst.admitted.widths (publicRows inst)
    let rs := frame.decodeInteger sheets
    Protocol.ChunksOneHot frame.widths bits →
    Protocol.EntryPc inst.admitted.widths bits (publicRows inst) →
    FinalRowHalts shape.configuration inst.admitted.widths (publicRows inst)
      inst.statement.panic →
    OutputsAgree inst.admitted.widths bits rows (publicRows inst) →
    ProtectionHolds inst.admitted.widths bits rows (publicRows inst)
      inst.base.protectedWords →
    LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec →
    IntegerRecordsHold shape.configuration inst.admitted.widths bits rows
      (publicRows inst) →
    (∀ j : Fin (2 ^ shape.logT), cycles j.val =
      linkCycleOf shape.configuration (laneRow shape.configuration B inst.admitted.widths
        (publicRows inst) j) (laneBase rows B inst.admitted.widths (publicRows inst) j)
        (laneParts B inst.admitted.widths j)) →
    (∀ f, (tables f).Valid) →
    (∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam inst.admitted.widths) →
    (∀ f α b u, TableKeyLinkAt shape.logT (tables f) (fun n => (cycles n).key) α b u) →
    (∀ f, ∃ view v,
      ValueReads (tables f) view cycles
        (scanPairs B inst.admitted.widths (publicRows inst) rows (tables f)) v ∧
      ValueHolds (tables f) view v) →
    (∀ j : Fin (2 ^ shape.logT), selector j.val =
      (laneRow shape.configuration B inst.admitted.widths (publicRows inst) j).crossesWord
        shape.configuration ((laneParts B inst.admitted.widths j).pos.toNat % 8)) →
    CoverageHolds F128 shape.logT selector
      [(tables .load).records, (tables .store).records] →
    (if frame.placement.integer.isSome then
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data),
        NativeRows inst v.bytecode ∧
        v.pointer.committedSheetsLog = frame.placement.logSheets ∧
        (∀ j c, v.pointer.cell d j c = Original.cell frame sheets j.val c.val) ∧
        v.registration.placement.counts = (fun op => frame.header.integerCount (MOpcode.index op)) ∧
        BytecodeSelected v d ∧ v.pointer.OneHot v.live d ∧
        ParityCoverage v d ∧ MembershipHolds v d ∧
        ∀ (i : Fin rs.length) (rank : Fin (2 ^ v.logRecords)), rank.val = i.val →
          let r := rs.get i
          ∃ (j : Fin (2 ^ v.logT)) (localIndex : ℕ), j.val = r.cycle ∧ PointsTo v d rank j ∧
            v.registration.placement.recordAt rank = some (r.op, localIndex)
    else ∀ j, (row j).variant ≠ some .ADVICE) →
    let σ := extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
    let steps := epoch1Replay frame inst.source inst.admitted.widths (publicRows inst) sheets
    (steps ≤ 2 ^ frame.logT ∧
      ∃ states, AdmissibleRun inst steps states ∧
        FitsCapacity frame.header (selectedPlan frame.header.integerCapacity) inst.source states ∧
        (∀ j : Fin (steps + 1), WholeRun.sailRun j.val (sailInit inst) = .ok () (states j)) ∧
        ∃ hn : steps ≤ 2 ^ shape.logT,
          (∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
            (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) ∧
          Halted inst.source (σ ⟨steps, Nat.lt_succ_of_le hn⟩) ∧
          (∀ j : Fin (steps + 1), j.val < steps →
            ¬ Halted inst.source (σ (Fin.castLE (Nat.succ_le_succ hn) j))) ∧
          σ ⟨steps, Nat.lt_succ_of_le hn⟩ = σ (Fin.last _)) ∧
    haltPc inst steps = frame.header.finalPc := by
  intro B bits tables rows row rs chunks entry final outputs protect laneRows integerRows
    decoded valid inside key values control coverage checked σ steps
  obtain ⟨n, hn, states, run, _, pc, prefixes, reps, halted, before, same, fits, _, _⟩ :=
    capacityReplay_of_liveTables inst frame sheets time cfg widths finish F cycles selector
      chunks entry final outputs protect laneRows integerRows decoded valid inside key values
      control coverage checked
  have count : steps = n := by
    refine Eq.trans ?_ (firstHaltOrBound_eq inst.source σ hn halted before)
    unfold steps epoch1Replay
    rw [cfg]
    exact search_eq inst F time (sheets ⟨0, Nat.two_pow_pos _⟩) rows
  subst n
  have bound : steps ≤ 2 ^ frame.logT := hn.trans_eq (congrArg (2 ^ ·) time.symm)
  exact ⟨⟨bound, states, run, fits, prefixes, hn, reps, halted, before, same⟩, pc⟩

end BinaryJoltQed.Constraints.Run.Epoch1
