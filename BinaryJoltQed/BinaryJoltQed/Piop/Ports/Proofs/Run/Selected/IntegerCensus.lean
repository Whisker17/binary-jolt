import BinaryJoltQed.Piop.Ports.Proofs.Run.BridgeReplay
import BinaryJoltQed.Piop.Ports.Proofs.Run.RankBinding
import BinaryJoltQed.Piop.Ports.Proofs.Run.SelectedRows

/-!
# Integer census of the represented prefix at the selected widths

The pre-state PC identifies an active instruction in the selected public rows.
On a reserved table the registered pointer and the decoder read the same sheets.
Coverage supplies a live rank, and membership binds its opcode. Counting the
image of the live ranks under the cycle projection allows repeated pointers.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Composition.MachineProof (adviceCode)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Piop.Integer.Records (MOpcode)
open BinaryJoltQed.Protocol (boolTable)
open BinaryJoltQed.Protocol.Layout (ChunkWidths balancedWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows bitHom logKBytecode logKRam mapTable ofBool)
open BinaryJoltQed.Rv64i (Program Represents Window)
open BinaryJoltQed.Spec (BaseAdmitted SourceProgram bitzPlanAdmitted fetchedInstruction
  integerCount pointerIndicators ramImage ramWindow sailPc selectedPlan selectedSlots)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader classCount)
open BinaryJoltQed.Verifier (LayoutFacts)
open private bridgeTrace castTrace from BinaryJoltQed.Piop.Ports.Proofs.Run.BridgeReplay
open private bridgeLength framePlan from BinaryJoltQed.Piop.Ports.Proofs.Run.CapacityReplay
open private countActive pointedRecord from BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerCensus
open private atTrace inactiveRows selectedNative from BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerRows
open private replayFetch replayPc from BinaryJoltQed.Piop.Ports.Proofs.Run.ReplayStep
open private immediate_of_mode from BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
open private integerRecord_iff_eval from BinaryJoltQed.Piop.Integer.Proofs.Configured.Trace
open private classOf from BinaryJoltQed.Spec.Proofs.Counts
open private countBound from BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

variable {cfg : Configuration} {n : ℕ}

/-- Only the represented PC at the retired pre-state is needed for the M fetch. -/
private theorem selectedAdvice {t : ℕ} {w : ChunkWidths}
    {P : PublicRows (logKRam w) (logKBytecode w)} {W : Window (2 ^ logKRam w)}
    {src : Program} (valid : ValidInstance cfg t w P W.lowestAddress src)
    {rows : List CrossingRow} {B : Fin (2 ^ t) → Fin 256 → Bool}
    {F : Type} [Field F] [CharP F 2] [DecidableEq F]
    (bits : Fin (2 ^ t) → Fin 256 → F) (embed : ∀ j c, bits j c = ofBool (B j c))
    (hot : Machine.Run.Hot w B) (entry : Protocol.EntryPc w bits P)
    (laneRows : LaneRowsHold cfg w bits rows P W.lowestAddress)
    (hn : n ≤ 2 ^ t) (states : Fin (n + 1) → SailState) (j : Fin n)
    (pc : sailPc (states j.castSucc) = some
      ((extract (logT := t) cfg w bits rows P (Fin.castLE (Nat.succ_le_succ hn) j.castSucc)).pc))
    (cls : Fin Verifier.mClassCount)
    (active : (fetchedInstruction src (states j.castSucc)).bind Spec.Instr.mClass = some cls) :
    let row := laneRow cfg B w P (Fin.castLE hn j)
    row.variant = some .ADVICE ∧ row.imm.toNat = cls.val := by
  intro row
  obtain ⟨D, ed, lanes⟩ := laneRows
  cases embedded_unique embed ed
  let cycle := Fin.castLE hn j
  obtain ⟨instr, fetch, lower, _⟩ := (replayFetch (w := W) valid hot lanes cycle).2
  have embedded : bits = fun j c => ofBool (B j c) := funext fun j => funext (embed j)
  have first : Protocol.EntryPc w (boolTable B) P := by
    have mapped : bits = mapTable bitHom (boolTable B) :=
      embedded.trans (Protocol.Tables.embed_eq_mapTable B)
    intro i
    apply Run.Sound.bitHom_injective (F := F)
    rw [← Protocol.Tables.pc_map, ← mapped, Protocol.Tables.map_wordBit, entry]
  unfold extract at pc
  rw [embedded, Run.Sound.boolOf_embed] at pc
  change sailPc (states j.castSucc) = some ((stateAt B w P rows cfg cycle.val).pc) at pc
  rw [replayPc cfg rows first cycle.val cycle.isLt.le] at pc
  simp only [fetchedInstruction, pc, Option.bind_some, fetch, classOf] at active
  obtain ⟨op, hop, index⟩ := Option.map_eq_some_iff.mp active
  have code := adviceCode lower
  rw [hop] at code
  exact ⟨code.1, code.2.trans (congrArg Fin.val index)⟩

/-- With M disabled, scope excludes every other producer of the advice variant.
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv` -/
private theorem noAdviceAtSelected {t : ℕ} {w : ChunkWidths}
    {P : PublicRows (logKRam w) (logKBytecode w)} {B : Fin (2 ^ t) → Fin 256 → Bool}
    (scope : cfg.InScope = true) (off : cfg.m = false) (j : Fin (2 ^ t)) :
    (laneRow cfg B w P j).variant ≠ some .ADVICE := by
  have inactive : cfg.adv = false := by
    simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
    simp [Bytecode.Configuration.adv_eq, off, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2]
  intro hit
  simp only [laneRow] at hit
  obtain ⟨_, _, found⟩ := Option.bind_eq_some_iff.mp hit
  have enabled := ((cfg.mem_variants_iff .ADVICE).mp (List.mem_of_getElem? found)).2.2 rfl
  exact Bool.false_ne_true (inactive.symm.trans enabled)

/-- Transfer coverage from the actual registered trace to sheet zero. The live
rank used for membership is the rank whose pointer the frame decodes.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::record_rects`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::draw_membership` -/
private theorem reservedCoverage (f : PlacedHeader) (sheets : f.Sheets)
    (P : PublicRows (logKRam f.widths) (logKBytecode f.widths))
    {m : Spec.IntegerPlacement} (placed : f.placement.integer = some m)
    {O : OracleBundle} (v : BridgeView O) (d : O.Data) (dim : v.logT = f.logT)
    (widths : v.admitted.widths = f.widths)
    (config : v.bytecode.configuration = f.registration.configuration)
    (pub : HEq v.bytecode.pub P)
    (depth : v.pointer.committedSheetsLog = f.placement.logSheets)
    (cells : ∀ j c, v.pointer.cell d j c = Original.cell f sheets j.val c.val)
    (counts : v.registration.placement.counts = fun op => f.header.integerCount (MOpcode.index op))
    (ranks : v.registration.placement.ranks = m.ranks)
    (digits : List.ofFn v.pointer.width = balancedWidths f.logT m.pointerChunks)
    (pointers : v.pointer.OneHot v.live d) (parity : ParityCoverage v d)
    (member : MembershipHolds v d) :
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let row := laneRow f.registration.configuration B f.widths P
    let ws := balancedWidths f.logT m.pointerChunks
    let spans := Piop.Integer.Records.recordSpans m.ranks (pointerIndicators ws).flatten.length
    let rects := f.placement.rects.drop (f.placement.rects.length - spans.length)
    v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
      ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩) →
    Machine.Run.Hot f.widths B →
    ∀ k, (row k).variant = some .ADVICE →
      ∃ r ∈ f.decodeInteger sheets, r.cycle = k.val ∧ (row k).mode = some (.mul r.op) := by
  intro B row ws spans rects aligned hot
  have same : HEq (v.trace d) B := bridgeTrace f sheets rfl v d dim cells
  have align := atTrace dim widths config pub same
  have selected : BytecodeSelected v d := selectedNative (v.trace d)
    ((align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot)
  have size := bridgeLength f sheets (by simp [placed]) v counts
  have binding := (integerRanks_of_placed f sheets placed v d dim depth cells counts ranks
    digits pointers aligned).2.1
  refine (align (fun _ c w p b => ∀ k, (laneRow c b w p k).variant = some .ADVICE →
    ∃ r ∈ f.decodeInteger sheets, r.cycle = k.val ∧
      (laneRow c b w p k).mode = some (.mul r.op))).mp ?_
  exact pointedRecord v d (f.decodeInteger sheets) selected pointers parity member size
    (fun i => binding i (Fin.castLE (size.le.trans v.live_le) i) rfl)

/-- The M clauses of epoch-1 capacity for the supplied represented states. The
frame selects the plan from capacities, including reservations with no live
records. With no reservation, only an M-enabled router owes a zero advice fetch.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage`,
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected` -/
theorem integerCensusAtSelected (f : PlacedHeader) (b : BaseAdmitted cfg) (src : Program)
    (listed : SourceProgram cfg b src) (config : f.registration.configuration = cfg)
    (time : b.traceExponent = f.logT) (layout : LayoutFacts b.logKBytecode b.logKRam f.widths)
    (finish : b.finalPc = f.header.finalPc) (scope : f.registration.configuration.InScope = true)
    (sheets : f.Sheets) (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (hn : n ≤ 2 ^ f.logT) (states : Fin (n + 1) → SailState) :
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) b.pub
    let W := cast (congrArg (fun a => Window (2 ^ a)) layout.2.2.1.symm) (ramWindow cfg b)
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := f.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    let σ := extract (logT := f.logT) f.registration.configuration f.widths bits rows P
    Protocol.ChunksOneHot f.widths bits →
    Protocol.EntryPc f.widths bits P →
    LaneRowsHold f.registration.configuration f.widths bits rows P W.lowestAddress →
    IntegerRecordsHold f.registration.configuration f.widths bits rows P →
    (∀ j, Represents src (ramImage b) W
      (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) →
    (match f.placement.integer with
    | some m =>
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data),
        v.logT = f.logT ∧ v.admitted.widths = f.widths ∧
        v.bytecode.configuration = f.registration.configuration ∧ HEq v.bytecode.pub P ∧
        v.pointer.committedSheetsLog = f.placement.logSheets ∧
        (∀ j c, v.pointer.cell d j c = Original.cell f sheets j.val c.val) ∧
        v.registration.placement.counts = (fun op => f.header.integerCount (MOpcode.index op)) ∧
        v.registration.placement.ranks = m.ranks ∧
        List.ofFn v.pointer.width = balancedWidths f.logT m.pointerChunks ∧
        v.pointer.OneHot v.live d ∧ ParityCoverage v d ∧ MembershipHolds v d ∧
        let ws := balancedWidths f.logT m.pointerChunks
        let spans := Piop.Integer.Records.recordSpans m.ranks (pointerIndicators ws).flatten.length
        let rects := f.placement.rects.drop (f.placement.rects.length - spans.length)
        v.pointer.spans = (spans.zip rects).map (fun (s, r) =>
          ⟨s.first, s.logRecords, s.offset, s.logWidth, r.row, r.column, r.logColumns⟩)
    | none =>
      f.registration.configuration.m = true →
      ∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
          (dim : a.logT = f.logT),
        a.widths = f.widths ∧ native.configuration = f.registration.configuration ∧
        HEq native.pub P ∧
        let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
        ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable native) j = 0) →
    (∀ (j : Fin n) cls,
      (fetchedInstruction src (states j.castSucc)).bind Spec.Instr.mClass = some cls →
      ∃ r ∈ f.decodeInteger sheets, r.cycle = j.val ∧ MOpcode.index r.op = cls ∧
        let base := laneBase rows B f.widths P (Fin.castLE hn j)
        base.rdWriteValue = MOpcode.eval r.op base.rs1Value base.rs2Value) ∧
    (∀ cls, classCount src states (.m cls) ≤ f.header.records.liveCount (.m cls)) ∧
    bitzPlanAdmitted f.header.integerCapacity (selectedPlan f.header.integerCapacity) = true ∧
    ∀ p ∈ selectedPlan f.header.integerCapacity,
      ∑ cls, integerCount src states cls ≤ 2 ^ p.logSlots := by
  intro P W B bits tables rows σ chunks entry laneRows integerRows rep checked
  obtain ⟨_, _, _, _, valid⟩ := selectedRowsOfFrame f b src listed config time layout finish
  have embed : ∀ j c, bits j c = ofBool (B j c) := fun _ _ => rfl
  have hot : Machine.Run.Hot f.widths B := hot_of_embed B f.widths embed chunks
  let row := laneRow f.registration.configuration B f.widths P
  have linked : ∀ k, (row k).variant = some .ADVICE →
      ∃ r ∈ f.decodeInteger sheets, r.cycle = k.val ∧ (row k).mode = some (.mul r.op) := by
    cases placed : f.placement.integer with
    | some m =>
      rw [placed] at checked
      obtain ⟨O, v, d, dim, widths, cfgEq, pub, depth, cells, counts, ranks, digits,
        pointers, parity, member, aligned⟩ := checked
      exact reservedCoverage f sheets P placed v d dim widths cfgEq pub depth cells counts
        ranks digits pointers parity member aligned hot
    | none =>
      rw [placed] at checked
      have absent : ∀ k, (row k).variant ≠ some .ADVICE := by
        cases enabled : f.registration.configuration.m with
        | false => exact noAdviceAtSelected (B := B) (w := f.widths) (P := P) scope enabled
        | true =>
          obtain ⟨a, native, dim, widths, cfgEq, pub, zero⟩ := checked enabled
          let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) dim) j)
          have same : HEq trace B := castTrace dim B
          have align := atTrace dim widths cfgEq pub same
          have nativeHot := (align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot
          exact (align (fun _ c w p b => ∀ j, (laneRow c b w p j).variant ≠ some .ADVICE)).mp
            (inactiveRows native trace nativeHot zero)
      exact fun k advice => (absent k advice).elim
  obtain ⟨D, ed, arithmetic⟩ := integerRows
  have same : D = B := embedded_unique ed embed
  subst D
  have matched (j : Fin n) (cls : Fin Verifier.mClassCount)
      (active : (fetchedInstruction src (states j.castSucc)).bind Spec.Instr.mClass = some cls) :
      ∃ r ∈ f.decodeInteger sheets, r.cycle = j.val ∧ MOpcode.index r.op = cls ∧
        let base := laneBase rows B f.widths P (Fin.castLE hn j)
        base.rdWriteValue = MOpcode.eval r.op base.rs1Value base.rs2Value := by
    let k := Fin.castLE hn j
    obtain ⟨advice, code⟩ := selectedAdvice (W := W) (B := B) valid bits embed hot entry
      laneRows hn states j (rep j.castSucc).pc cls active
    obtain ⟨r, mem, ptr, mode⟩ := linked k advice
    have decode : (row k).mode =
        if (row k).variant = some .ADVICE then modeOfCode (row k).imm else none := rfl
    have word : modeOfCode (row k).imm = some (.mul r.op) := by
      rw [decode, ite_eq_left (show (row k).variant = some .ADVICE from advice)] at mode
      exact mode
    have opcode := immediate_of_mode (row k).imm r.op word
    exact ⟨r, mem, ptr, Fin.ext (opcode.symm.trans code),
      (integerRecord_iff_eval (row k) _ r.op mode).mp (arithmetic k)⟩
  have counts := countActive f sheets src states (fun j cls active => by
    obtain ⟨r, mem, ptr, index, _⟩ := matched j cls active
    exact ⟨r, mem, ptr, index⟩)
  refine ⟨matched, counts, framePlan f, ?_⟩
  intro p hp
  have choice : selectedPlan f.header.integerCapacity = some p := hp
  exact (Finset.sum_le_sum fun cls _ => (counts cls).trans (countBound f cls)).trans
    (selectedSlots choice)

end BinaryJoltQed.Constraints.Run.Epoch1
