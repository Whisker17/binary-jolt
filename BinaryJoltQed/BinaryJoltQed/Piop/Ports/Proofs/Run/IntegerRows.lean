import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
import BinaryJoltQed.Piop.Ports.Proofs.Run.SailReplay

/-!
# Integer rows of the epoch-1 replay

The arithmetic bridge reads sheet zero as Boolean columns embedded in the transcript
field. Replay may embed the same columns in another field. The two crossing histories
need only agree on the register operands, which are independent of the port RAM read.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Bytecode (BytecodeRow Configuration straddles)
open BinaryJoltQed.Piop.Composition (publicRows variant_fetch)
open BinaryJoltQed.Piop.Composition.MachineProof (selectedRows)
open BinaryJoltQed.Piop.Integer (IntegerEquationsHold)
open BinaryJoltQed.Piop.Integer.Bridge (ArithmeticWitness BridgeView MembershipHolds ParityCoverage)
open BinaryJoltQed.Piop.Integer.Records (PrologueInput mLayout_residualBounded)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open BinaryJoltQed.Rv64i (StraddleRecord)
open BinaryJoltQed.Spec (Instance Shape)
open BinaryJoltQed.Verifier.Transcript (F128)

private theorem atTrace {t t' : ℕ} {u w : ChunkWidths} {c cfg : Configuration}
    {p : PublicRows (logKRam u) (logKBytecode u)}
    {pub : PublicRows (logKRam w) (logKBytecode w)}
    {trace : Fin (2 ^ t) → Fin 256 → Bool} {B : Fin (2 ^ t') → Fin 256 → Bool}
    (time : t = t') (widths : u = w) (config : c = cfg)
    (rows : HEq p pub) (same : HEq trace B)
    (P : ∀ (n : ℕ), Configuration → (width : ChunkWidths) →
      PublicRows (logKRam width) (logKBytecode width) →
      (Fin (2 ^ n) → Fin 256 → Bool) → Prop) :
    P t c u p trace ↔ P t' cfg w pub B := by
  subst t u c
  obtain rfl := eq_of_heq rows
  obtain rfl := eq_of_heq same
  rfl

private theorem selectedNative {a : Verifier.Admitted} (trace : Piop.BitTable a)
    (hot : Machine.Run.Hot a.widths trace) :
    Protocol.BytecodeRowSelected a.widths (Piop.fieldTable trace) := by
  intro j
  obtain ⟨bound, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := F128) a.widths trace j
    (fun c hc => hot j c (by simp [constraintChunks, hc]))
  exact ⟨⟨_, bound⟩, fetch⟩

/-- Only the RAM read in the lane base depends on the list of crossings. -/
private theorem registerWords {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
    (bc : BytecodeRow) (xs ys : List StraddleRecord) :
    Rv64i.Configured.IntegerRecord bc (Run.laneBase xs B widths pub j) ↔
      Rv64i.Configured.IntegerRecord bc (Run.laneBase ys B widths pub j) := by
  unfold Rv64i.Configured.IntegerRecord
  cases bc.mode with
  | none => rfl
  | some mode =>
    cases mode with
    | mul op => cases op <;> rfl
    | _ => rfl

private theorem inactiveRows {a : Verifier.Admitted}
    (native : Piop.Memory.Bytecode.NativeConfiguration a) (trace : Piop.BitTable a)
    (hot : Machine.Run.Hot a.widths trace)
    (zero : ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
      (Piop.Memory.Bytecode.adviceRowTable native) j = 0) :
    ∀ j, (laneRow native.configuration trace a.widths native.pub j).variant ≠ some .ADVICE := by
  intro j hit
  have h := variant_fetch native trace (selectedNative trace hot) j
    (fun variant => ofBool (decide (variant = some .ADVICE)))
  have eq := (zero j).symm.trans h
  simp [hit, ofBool] at eq

private theorem bridgeRows {O : OracleBundle} (view : BridgeView O) (data : O.Data)
    (witness : ArithmeticWitness view) (input : PrologueInput witness.sparse)
    (hot : Machine.Run.Hot view.admitted.widths (view.trace data))
    (equations : IntegerEquationsHold (witness.layout.toIntegerSystem
      (mLayout_residualBounded _ witness.admitted))
      (witness.layout.logicalVector (witness.live data)))
    (sparse : witness.sparse.SparseRelationsHold input (witness.sources data))
    (pointers : view.pointer.OneHot view.live data) (parity : ParityCoverage view data)
    (membership : MembershipHolds view data) (rs : List StraddleRecord) :
    ∀ j, Rv64i.Configured.IntegerRecord
      (laneRow view.bytecode.configuration (view.trace data) view.admitted.widths view.bytecode.pub j)
      (Run.laneBase rs (view.trace data) view.admitted.widths view.bytecode.pub j) := by
  obtain ⟨C, ec, checked⟩ := Piop.Integer.Bridge.MachineProofs.arithmetic_integer_records
    view witness (mLayout_residualBounded _ witness.admitted) input data equations sparse
      (selectedNative (view.trace data) hot) pointers parity membership
  have same : C = view.trace data := embedded_unique ec (fun _ _ => rfl)
  subst C
  intro j
  exact (registerWords (view.trace data) view.admitted.widths view.bytecode.pub j _
    (view.straddles data) rs).mp (checked j)

/-- The integer input of `sailReplay_of_liveTables`. Without a reservation we use the zero
ADVICE identity. The reserved branch covers M with optional Zicclsm, where the other
ADVICE counts vanish. It permits an empty live prefix.
Both branches identify the native configuration, public rows and committed trace explicitly.
The crossing key and value checks supply the deltas for the reconstructed records.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage` -/
theorem integerRecordsHold_of_liveTables {F : Type} [Field F] [CharP F 2]
    {shape : Shape} (inst : Instance shape) {rows : List CrossingRow}
    {B : Fin (2 ^ shape.logT) → Fin 256 → Bool}
    (bits : Fin (2 ^ shape.logT) → Fin 256 → F)
    (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot inst.admitted.widths bits)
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
    (integer :
      (∃ (a : Verifier.Admitted) (native : Piop.Memory.Bytecode.NativeConfiguration a)
          (trace : Piop.BitTable a),
        a.logT = shape.logT ∧ a.widths = inst.admitted.widths ∧
        native.configuration = shape.configuration ∧ HEq native.pub (publicRows inst) ∧
        HEq trace B ∧
        ∀ j, Protocol.Tables.fetch a.widths (Piop.fieldTable trace)
          (Piop.Memory.Bytecode.adviceRowTable native) j = 0) ∨
      (∃ (O : OracleBundle) (view : BridgeView O) (data : O.Data)
          (witness : ArithmeticWitness view) (input : PrologueInput witness.sparse),
        view.logT = shape.logT ∧ view.admitted.widths = inst.admitted.widths ∧
        view.bytecode.configuration = shape.configuration ∧
        HEq view.bytecode.pub (publicRows inst) ∧ HEq (view.trace data) B ∧
        IntegerEquationsHold (witness.layout.toIntegerSystem
          (mLayout_residualBounded _ witness.admitted))
          (witness.layout.logicalVector (witness.live data)) ∧
        witness.sparse.SparseRelationsHold input (witness.sources data) ∧
        view.pointer.OneHot view.live data ∧ ParityCoverage view data ∧ MembershipHolds view data)) :
    IntegerRecordsHold shape.configuration inst.admitted.widths bits rows (publicRows inst) := by
  have admitted := (selectedRows inst).2
  have hot : Machine.Run.Hot inst.admitted.widths B :=
    hot_of_embed B inst.admitted.widths embed chunks
  have ramExp : logKRam inst.admitted.widths ≤ 61 := by have := admitted.dims.ram.2; omega
  have checked (row : CrossingRow) (mem : row ∈ rows) :
      straddles row.1.kind.width row.1.offset = true ∧
      (row.1.kind.isStore = true → ∀ r,
        reconstruct B inst.admitted.widths (publicRows inst) rows row = some r →
          row.2.delta.getD 0 = deltaPair r) := by
    obtain ⟨f, live⟩ : ∃ f, row ∈ (tables f).live := by
      rw [layout] at mem
      exact (List.mem_append.mp mem).elim (fun h => ⟨.load, h⟩) (fun h => ⟨.store, h⟩)
    obtain ⟨view, w, reads, value⟩ := values f
    obtain ⟨cross, _, fields⟩ := liveRow_agrees_stateAt B inst.admitted.widths (publicRows inst)
      rows shape.configuration admitted.encoded admitted.lists ramExp hot cycles decoded
      (tables f) (valid f) (inside f) (key f) reads value row live
    exact ⟨cross, fun store r found => (fields r found).1 store⟩
  have straddling : RowsStraddle rows := fun row mem => (checked row mem).1
  have deltas : DeltasMatch B inst.admitted.widths (publicRows inst) rows :=
    fun row mem => (checked row mem).2
  apply (integerRecordsHold_iff B inst.admitted.widths (publicRows inst) rows straddling deltas
    shape.configuration bits).mpr
  refine ⟨B, embed, ?_⟩
  rcases integer with empty | active
  · obtain ⟨a, native, trace, time, widths, config, pub, same, zero⟩ := empty
    have align := atTrace time widths config pub same
    have present := (align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot
    have absent := (align (fun _ cfg w p b => ∀ j,
      (laneRow cfg b w p j).variant ≠ some .ADVICE)).mp (inactiveRows native trace present zero)
    intro j
    have hv := absent j
    simp only [laneRow] at hv
    simp only [Rv64i.Configured.IntegerRecord, laneRow, ite_eq_right hv]
  · obtain ⟨O, view, data, witness, input, time, widths, config, pub, same, equations, sparse,
      pointers, parity, membership⟩ := active
    have align := atTrace time widths config pub same
    have present := (align (fun _ _ w _ b => Machine.Run.Hot w b)).mpr hot
    let rs := records B inst.admitted.widths (publicRows inst) rows
    exact (align (fun _ cfg w p b => ∀ j, Rv64i.Configured.IntegerRecord (laneRow cfg b w p j)
      (Run.laneBase rs b w p j))).mp
        (bridgeRows view data witness input present equations sparse pointers parity membership rs)

end BinaryJoltQed.Constraints.Run.Epoch1
