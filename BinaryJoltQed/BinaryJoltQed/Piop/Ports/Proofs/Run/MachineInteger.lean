import BinaryJoltQed.Piop.Ports.Proofs.Run.BridgeReplay
import BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerRows

/-!
# Integer rows at the selected epoch-1 widths

The native reader must agree with the selected public rows. In the reserved case
it is the bridge's own reader, and its trace comes from the same sheets as the
crossing tables. The integer checks need only the register operands from the
reconstructed lane base.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Bytecode (Configuration straddles)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold)
open BinaryJoltQed.Piop.Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds ParityCoverage)
open BinaryJoltQed.Piop.Integer.Records (MOpcode PrologueInput mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open BinaryJoltQed.Rv64i (Program Word)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open private atTrace inactiveRows bridgeRows from BinaryJoltQed.Piop.Ports.Proofs.Run.IntegerRows
open private bridgeTrace castTrace from BinaryJoltQed.Piop.Ports.Proofs.Run.BridgeReplay

private theorem noAdviceWhenDisabled {cfg : Configuration} {T : ℕ}
    (scope : cfg.InScope = true) (off : cfg.m = false)
    (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T) :
    (laneRow cfg B widths pub j).variant ≠ some .ADVICE := by
  have inactive : cfg.adv = false := by
    simp only [Bytecode.Configuration.InScope, Bool.and_eq_true, Bool.not_eq_true'] at scope
    simp [Bytecode.Configuration.adv_eq, off, scope.1.1.1, scope.1.1.2, scope.1.2, scope.2]
  intro hit
  simp only [laneRow] at hit
  obtain ⟨_, _, found⟩ := Option.bind_eq_some_iff.mp hit
  have enabled := ((cfg.mem_variants_iff .ADVICE).mp (List.mem_of_getElem? found)).2.2 rfl
  exact Bool.false_ne_true (inactive.symm.trans enabled)

/-- Supply the integer premise of `traceRuns_of_liveTables` on sheet zero.
A positive reservation uses the checked bridge even if all live counts vanish.
With no reservation, only enabled M needs the router's pointwise zero ADVICE fetch.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer`
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage` -/
theorem integerRowsAtSelected {F : Type} [Field F] [CharP F 2]
    (frame : PlacedHeader) (sheets : frame.Sheets)
    {pub : PublicRows (logKRam frame.widths) (logKBytecode frame.widths)}
    {low : Word} {prog : Program}
    (scope : frame.registration.configuration.InScope = true)
    (admitted : ValidInstance frame.registration.configuration frame.logT frame.widths pub low prog)
    (bits : Fin (2 ^ frame.logT) → Fin 256 → F) (cycles : ℕ → LinkCycle) :
    let cfg := frame.registration.configuration
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let tables := frame.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    (∀ j c, bits j c = ofBool (B j c)) →
    Protocol.ChunksOneHot frame.widths bits →
    (∀ j : Fin (2 ^ frame.logT), cycles j.val =
      linkCycleOf cfg (laneRow cfg B frame.widths pub j) (laneBase rows B frame.widths pub j)
        (laneParts B frame.widths j)) →
    (∀ f, (tables f).Valid) →
    (∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam frame.widths) →
    (∀ f α b u, TableKeyLinkAt frame.logT (tables f) (fun n => (cycles n).key) α b u) →
    (∀ f, ∃ view v,
      ValueReads (tables f) view cycles (scanPairs B frame.widths pub rows (tables f)) v ∧
      ValueHolds (tables f) view v) →
    (if frame.placement.integer.isSome then
      ∃ (O : OracleBundle) (view : BridgeView O) (data : O.Data)
          (witness : ArithmeticWitness view) (input : PrologueInput witness.sparse),
        view.logT = frame.logT ∧ view.admitted.widths = frame.widths ∧
        view.bytecode.configuration = cfg ∧ HEq view.bytecode.pub pub ∧
        view.pointer.committedSheetsLog = frame.placement.logSheets ∧
        (∀ j c, view.pointer.cell data j c = Original.cell frame sheets j.val c.val) ∧
        view.registration.placement.counts = (fun op => frame.header.integerCount (MOpcode.index op)) ∧
        (∀ op, witness.layout.capacities op = frame.placement.integerCapacity (MOpcode.index op)) ∧
        IntegerEquationsHold (witness.layout.toIntegerSystem
          (mLayout_residualBounded _ witness.admitted))
          (witness.layout.logicalVector (witness.live data)) ∧
        witness.sparse.SparseRelationsHold input (witness.sources data) ∧
        view.pointer.OneHot view.live data ∧ ParityCoverage view data ∧ MembershipHolds view data
    else cfg.m = true →
      ∃ (a : Verifier.Admitted) (reader : Piop.Memory.Bytecode.NativeConfiguration a)
          (time : a.logT = frame.logT),
        a.widths = frame.widths ∧ reader.configuration = cfg ∧ HEq reader.pub pub ∧
        let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) time) j)
        ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable reader) j = 0) →
    IntegerRecordsHold cfg frame.widths bits rows pub := by
  intro cfg B tables rows embed chunks decoded valid inside key values integer
  have hot : Machine.Run.Hot frame.widths B := hot_of_embed B frame.widths embed chunks
  have ramExp : logKRam frame.widths ≤ 61 := by
    have := admitted.dims.ram.2
    omega
  have checked (row : CrossingRow) (mem : row ∈ rows) :
      straddles row.1.kind.width row.1.offset = true ∧
      (row.1.kind.isStore = true → ∀ r,
        reconstruct B frame.widths pub rows row = some r →
          row.2.delta.getD 0 = deltaPair r) := by
    obtain ⟨f, live⟩ : ∃ f, row ∈ (tables f).live := by
      change row ∈ (tables .load).live ++ (tables .store).live at mem
      exact (List.mem_append.mp mem).elim (fun h => ⟨.load, h⟩) (fun h => ⟨.store, h⟩)
    obtain ⟨view, w, reads, value⟩ := values f
    obtain ⟨cross, _, fields⟩ := liveRow_agrees_stateAt B frame.widths pub rows cfg
      admitted.encoded admitted.lists ramExp hot cycles decoded
      (tables f) (valid f) (inside f) (key f) reads value row live
    exact ⟨cross, fun store r found => (fields r found).1 store⟩
  have straddling : RowsStraddle rows := fun row mem => (checked row mem).1
  have deltas : DeltasMatch B frame.widths pub rows := fun row mem => (checked row mem).2
  apply (integerRecordsHold_iff B frame.widths pub rows straddling deltas cfg bits).mpr
  refine ⟨B, embed, ?_⟩
  by_cases reserved : frame.placement.integer.isSome = true
  · rw [ite_eq_left reserved] at integer
    obtain ⟨O, view, data, witness, input, time, widths, config, publicEq, _, cells, _, _,
      equations, sparse, pointers, parity, membership⟩ := integer
    have same : HEq (view.trace data) B :=
      bridgeTrace frame sheets rfl view data time cells
    have align := atTrace time widths config publicEq same
    have present := (align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot
    let rs := records B frame.widths pub rows
    exact (align (fun _ c w p b => ∀ j, Rv64i.Configured.IntegerRecord (laneRow c b w p j)
      (Run.laneBase rs b w p j))).mp
        (bridgeRows view data witness input present equations sparse pointers parity membership rs)
  · rw [ite_eq_right reserved] at integer
    have absent : ∀ j, (laneRow cfg B frame.widths pub j).variant ≠ some .ADVICE := by
      cases enabled : cfg.m with
      | false => exact noAdviceWhenDisabled scope enabled B frame.widths pub
      | true =>
        obtain ⟨a, reader, time, widths, config, publicEq, zero⟩ := integer enabled
        let trace : Piop.BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) time) j)
        have same : HEq trace B := castTrace time B
        have align := atTrace time widths config publicEq same
        have present := (align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot
        exact (align (fun _ c w p b => ∀ j,
          (laneRow c b w p j).variant ≠ some .ADVICE)).mp (inactiveRows reader trace present zero)
    intro j
    have hv := absent j
    simp only [laneRow] at hv
    simp only [Rv64i.Configured.IntegerRecord, laneRow, ite_eq_right hv]

end BinaryJoltQed.Constraints.Run.Epoch1
