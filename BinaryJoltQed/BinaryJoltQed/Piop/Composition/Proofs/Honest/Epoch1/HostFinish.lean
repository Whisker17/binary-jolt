import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.FinishSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.JointHostSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ValueSupport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights

/-!
# From the epoch-1 memory reports to the original opening without M

One cycle opening supplies ten bytecode fields and four reduction fields.
The joint host supplies all five folds at its own address and the
terminal blocks. The earlier store message supplies the independent
increment tensor even when the allocated store table is idle.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.HostFinish

open Interactive Verifier Verifier.Transcript Protocol Memory Integer.Bridge
open EvalContext (mleAt slice)
open Router.Cycles (ConfiguredOracles)
open Reduce.Cycles (TableView pointOf foldOf CanonicalClaimsHold sheetZero)
open CrossingRegistration
open Spec.Epoch1 (Shape Instance)
open Commitment (reader Bundle Committed)
open private low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private folds_at from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns
open private CrossingRegistration.shared_tables CrossingRegistration.increment_table from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OccupiedWeights

section Native

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)

/-- The four native claims that bypass the bytecode address sum. -/
def Four : Prop :=
  let base := (plan.host.cells y.after.output).base
  let x := plan.source.slotPoint y
  let r := plan.host.cyclePoint y.after.output
  let bits := fieldTable (plan.trace d)
  base.variantBits = Router.Cycles.tableAt a (Tables.variantBits a.widths bits) (slice x 0 10) r ∧
    base.pos0 = Router.Cycles.tableAt a (Tables.posTable bits 0) (slice x 6 3) r ∧
    base.pos1 = Router.Cycles.tableAt a (Tables.posTable bits 1) (slice x 9 3) r ∧
    base.shouldBranch = mleAt r (Tables.sbTable bits)

/-- Both consumers project the same native opening. Of the eighteen common
fields only the RAM read depends on the reconstructed crossing history.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
theorem router_fields
    (native : y.after.output.nativeOpening =
      plan.host.native.batch.openingAt y.after.output.linked y.after.output.point d) :
    Four plan y d ∧
    ∀ m : MemoryClaims (geometry := portGeometry p.frame) plan.source.native v
        ((Crossings.fromRouter y.after).sources plan.source.records),
      let record := plan.source.bytecode y m
      JointHostSupport.RouterFields record.base.claims
        (Bytecode.configuredOpeningsAt a plan.source.native record.base.points (plan.trace d)) := by
  have cells : (plan.host.cells y.after.output).base =
      (plan.opening (plan.input y.after.output.linked.statement) y.after.output.point d).cells.base :=
    congrArg (fun u => (plan.host.values u).base) native
  constructor
  · dsimp only [Four]
    rw [cells]
    exact ⟨rfl, rfl, rfl, rfl⟩
  · intro m record
    simp only [JointHostSupport.RouterFields, record, CycleSource.bytecode, cells,
      Bytecode.configuredOpeningsAt, EvalContext.factorPoint_eq_slice]
    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

variable (m : MemoryClaims (geometry := portGeometry p.frame) plan.source.native v
    ((Crossings.fromRouter y.after).sources plan.source.records))

private theorem unpack {n : ℕ} (x : Fin n → F128) : pointOf (Vector.ofFn x) = x := by
  funext i
  simp [pointOf]

set_option maxHeartbeats 1000000 in
/-- The address returned by this host uses the earlier three cycle points.
Both RAM openings retain the read address. The increment uses the read's
six bit coordinates and the value cycle point.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
theorem native_claims (four : Four plan y d)
    (binary : ∀ i j, v.cells d i j = 0 ∨ v.cells d i j = 1)
    (memory : ValueSupport.Reports plan.source y d m)
    (out : plan.source.BytecodeResult [])
    (joint : JointHostSupport.Reports plan.source y m d out) :
    CanonicalClaimsHold (plan.source.nativeInput y m out.address) (fieldTable (plan.trace d)) := by
  let s := plan.source
  let r := Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan m.read
  let cfg := valueTables (geometry := portGeometry p.frame) s.native v
    ((Crossings.fromRouter y.after).sources s.records)
  have same : cfg.trace d = fieldTable (plan.trace d) :=
    RecordValueChecked.same_trace s y d binary
  have bit : r.p = slice (s.slotPoint y) 0 6 := memory.point.trans (low_bits (s.slotPoint y))
  have values : m.value.values = Value.nativeValuesAt cfg r.aRam r.p m.value.r₅ d :=
    memory.openings.1
  have folds : foldOf (plan.source.nativeInput y m out.address) = fun group =>
      mleAt out.address.aBc (Bytecode.configuredFoldTable a s.native (bytecodeOccupancy p.frame)
        out.address.points out.address.coefficients group) := by
    funext group
    cases group <;> simp only [foldOf, CycleSource.nativeInput, bytecodeFolds,
      Vector.getElem_ofFn] <;> rfl
  unfold CanonicalClaimsHold
  rw [folds]
  simp only [CycleSource.nativeInput, unpack]
  erw [unpack r.r₄, unpack r.aRam, unpack m.value.r₅]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, four.2.2.2, ?_⟩
  · have address : out.address.addressClaim = Bytecode.configuredAddressClaimAt a s.native
        (bytecodeOccupancy p.frame) out.address.points out.address.coefficients out.address.aBc
        (plan.trace d) := joint.checked.1.1
    rw [address, Bytecode.configured_address_claim_eq_opening a s.native (bytecodeOccupancy p.frame)
      out.address.points out.address.coefficients out.address.aBc (plan.trace d),
      folds_at s.native (bytecodeOccupancy p.frame) out.address.points out.address.coefficients
        out.address.aBc, joint.points]
    rfl
  · exact congrArg (fun u => u.ramRa) memory.values
  · rw [values]
    change mleAt m.value.r₅ (Value.ramAddressTable cfg d r.aRam) = _
    unfold Value.ramAddressTable
    rw [same]
    exact sum_table r.aRam m.value.r₅ (Tables.ramRa a.widths (fieldTable (plan.trace d)))
  · exact four.1.trans (sum_table _ _ _)
  · exact four.2.1.trans (sum_table _ _ _)
  · exact four.2.2.1.trans (sum_table _ _ _)
  · rw [values]
    change mleAt m.value.r₅ (Value.incrementTable cfg d r.p) = _
    unfold Value.incrementTable
    rw [same, bit]
    exact sum_table (slice (s.slotPoint y) 0 6) m.value.r₅
      (Tables.incTable (fieldTable (plan.trace d)))

/-- The sheet-zero identity and one-hot equations also settle every certified
digit mirror, including the RAM digits outside the bytecode test. -/
theorem canonical (four : Four plan y d)
    (binary : ∀ i j, v.cells d i j = 0 ∨ v.cells d i j = 1)
    (hot : ChunksOneHot a.widths (fieldTable (plan.trace d)))
    (memory : ValueSupport.Reports plan.source y d m)
    (out : plan.source.BytecodeResult [])
    (joint : JointHostSupport.Reports plan.source y m d out) :
    PacketClaims.Canonical v (plan.source.nativeInput y m out.address) d := by
  have same : (fun j => sheetZero (v.traceRow d j)) = fieldTable (plan.trace d) :=
    RecordValueChecked.same_trace plan.source y d binary
  unfold PacketClaims.Canonical
  rw [same]
  refine ⟨native_claims plan y d m four binary memory out joint, ?_⟩
  intro k _
  rw [(chunksOneHot_iff_mirrorResidual _ _).mp hot k, _root_.map_zero]

end Native

section Columns

private theorem transport {adv l t l' t' : Bool} (hl : l = l') (ht : t = t')
    (values : CycleValues adv l t) (keys : StraddleOpening l t)
    (inc code addr : F128)
    (hi : values.increment = fun _ => inc)
    (hk : keys.cells = fun _ => ⟨code, addr⟩) :
    let v := cast (congrArg₂ (CycleValues adv) hl ht) values
    let k := cast (congrArg₂ StraddleOpening hl ht) keys
    (∀ h, v.increment h = inc) ∧ (∀ h, (k.cells h).address = addr) ∧
      (∀ h, (k.cells h).code = code) := by
  subst l' t'
  exact ⟨congrFun hi, fun h => congrArg (fun c => c.address) (congrFun hk h),
    fun h => congrArg (fun c => c.code) (congrFun hk h)⟩

variable {a : Admitted} {f : Spec.Epoch1.PlacedHeader} {ht : f.logT = a.logT}
    {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult plan.host plan.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

/-- Only the shared cells of the key return are needed here. No weight or
terminal success is required to identify the added columns and the kind.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::column_claims` -/
theorem router_columns
    (native : y.after.output.nativeOpening =
      plan.host.native.batch.openingAt y.after.output.linked y.after.output.point d)
    (keys : ((keyBatch plan.host plan.source.links).crossing y.result).cells =
      (plan.source.links.openingAt y.after.output.linked y.after.output.point d).cells) :
    FinishSupport.RouterColumns plan.source y d ∧
    ∀ on, ((plan.source.keyOpenings y).cells.cells on).code =
      mleAt (plan.host.cyclePoint y.after.output)
        (Tables.fetch a.widths (fieldTable (plan.trace d))
          (Bytecode.straddleRowTable plan.program)) := by
  let k := keyBatch plan.host plan.source.links
  let out := k.joinOutput y.result
  let fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced f) y.families
  have inc : (plan.host.cells out).increment =
      (plan.opening (plan.input y.after.output.linked.statement)
        y.after.output.point d).cells.increment := by
    have same : y.after.output = out := y.same
    rw [← same]
    exact congrArg (fun u => (plan.host.values u).increment) native
  have shared := keys.trans (CrossingRegistration.shared_tables plan d y.after.output)
  simp only [Straddle.tableValue, Router.Cycles.eval_table_eq_mleAt] at shared
  have h := transport fit.load fit.store (plan.host.cells out) (k.crossing y.result)
    _ _ _ (inc.trans (CrossingRegistration.increment_table plan d y.after.output)) shared
  exact ⟨⟨h.1, h.2.1⟩, h.2.2⟩

end Columns

section Machine

open Constraints.Run (NativeAgree ConstraintEquations laneRow)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open private Constraints.Run.pair_mem from BinaryJoltQed.Spec.Proofs.Counts.Classes
open private Configured.adviceAt from BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer

variable {shape : Shape} (off : shape.placement.integer = none)
    (i : Instance shape) (d : (Bundle shape).Data)

private def Rows (t : ℕ) (cfg : BinaryJoltQed.Bytecode.Configuration) (w : ChunkWidths)
    (pub : PublicRows (logKRam w) (logKBytecode w)) (tab : Fin (2 ^ t) → Fin 256 → Bool) : Prop :=
  let bits := fun j c => (ofBool (tab j c) : F128)
  EntryPc w bits pub ∧ ChunksOneHot w bits ∧ BytecodeRowSelected w bits ∧
    ∀ j, (laneRow cfg tab w pub j).variant ≠ some .ADVICE

include off in
private theorem rows_of_commitment (committed : Committed i d) :
    Rows shape.logT shape.configuration i.frame.widths (rows i) (d.2 ⟨0, Nat.two_pow_pos _⟩) := by
  obtain ⟨tab, rs, ms, enc, _, fits, _, proj, bundle, _⟩ := committed.encoding
  have noM : ms = [] := by
    cases ms with
    | nil => rfl
    | cons x xs =>
      have zero := (fits.1 x.op).trans
        (((IndexedOuter.unreserved off i).2.2.2 (Integer.Records.MOpcode.index x.op)).2)
      simp at zero
  subst ms
  obtain ⟨σ, prem⟩ := committed.execution.finalState
  let load := (portGeometry i.frame).occupied .load
  let rt := Router.Slots.canonicalRoutes shape.configuration i.frame.widths
    (window i).lowestAddress load
  have realize : Constraints.Run.RoutesRealize shape.configuration i.frame.widths (rows i)
      (window i).lowestAddress rt :=
    (Router.Slots.canonical_routes_realize_witness _ _ _ _ i.scope load).2
  have missing : rt.straddleLoad = false →
      Constraints.Run.crossingCount i.source (window i) (Run.initialState (rows i))
        (2 ^ shape.logT) .load = 0 := by
    intro absent
    change (i.frame.ranks .load != 0) = false at absent
    have zero : i.frame.ranks .load = 0 := by simpa using absent
    have idle := bundle.2.idle .load
      (Nat.eq_zero_of_le_zero ((i.frame.census_live_le_ranks .load).trans_eq zero))
    have counts := Constraints.Run.honest_record_counts shape.configuration Integer.encodeIntegerFields
      i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i)) σ
      (2 ^ shape.logT) tab rs [] prem.runs enc.toHonestEncoding
    rw [← counts.2.1 .load]
    suffices (rs.filter fun r => r.family = .load) = [] from congrArg List.length this
    apply List.filter_eq_nil_iff.mpr
    intro r hr
    have other : r.family ≠ .load := by
      intro eq
      have cross : r.offset < 8 ∧ 8 < r.offset + r.kind.width :=
        of_decide_eq_true r.straddling
      have mem : r.pair ∈ Constraints.Run.familyPairs (Constraints.Run.pairFamily r.pair) :=
        Constraints.Run.pair_mem r.kind cross.1 cross.2
      change Constraints.Run.pairFamily r.pair = .load at eq
      rw [eq] at mem
      have listed : r.pair ∈ Straddle.Family.load.pairs := mem
      have present : r ∈ Straddle.familyRecords .load rs :=
        List.mem_filter.mpr ⟨hr, decide_eq_true listed⟩
      rw [idle.2.1] at present
      exact List.not_mem_nil present
    simp [other]
  have normal := MachineProof.noExpansion (cfg := shape.configuration) i.scope
  let bits := fun j c => (ofBool (tab j c) : F128)
  have eqs : ConstraintEquations shape.configuration i.frame.widths bits rs (rows i)
      (window i).lowestAddress rt i.statement.panic 0 (Run.columnRow bits 0) := by
    cases enabled : shape.configuration.zicclsm with
    | true =>
      exact Machine.Run.Replay.equations ⟨enabled, normal⟩ prem enc.toHonestEncoding F128
        realize missing 0
    | false =>
      exact Machine.Run.AlignedEncoding.equations
        ⟨⟨enabled, normal⟩, committed.execution.valid.programAligned⟩ prem enc.toHonestEncoding
          F128 realize 0
  have agree : NativeAgree i.frame.widths (d.2 ⟨0, Nat.two_pow_pos _⟩) tab := proj.native
  have physical := agree.equations eqs
  refine ⟨physical.entryPc, physical.chunksOneHot, physical.bytecodeRow, ?_⟩
  intro j
  rw [agree.row (rows i) shape.configuration]
  have parity := (Configured.adviceAt j prem enc.toHonestEncoding).2
  intro active
  simp [Constraints.Run.mRecordsAt, active] at parity

include off in
/-- Replay on the selected native columns works with occupied crossing tables.
Only the integer list must be empty for the zero Advice opening. -/
theorem machine (committed : Committed i d) :
    let r := reader i
    let bits := fieldTable (MachineRows.nativeTrace i d)
    EntryPc r.admitted.widths bits r.program.pub ∧ ChunksOneHot r.admitted.widths bits ∧
      ∀ j, Tables.fetch r.admitted.widths bits (Bytecode.adviceRowTable r.program) j = 0 := by
  intro r bits
  have pub : HEq (rows i) i.base.pub :=
    (Constraints.Run.Epoch1.selectedRowsOfFrame i.frame i.base i.source i.sourceProgram rfl
      i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1).1
  have move (t : ℕ) (w : ChunkWidths) (p : PublicRows (logKRam w) (logKBytecode w))
      (ht : t = shape.logT) (hw : w = i.frame.widths) (hp : HEq p (rows i)) :
      Rows t shape.configuration w p
        (fun j => d.2 ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) ht) j)) := by
    subst t w
    obtain rfl := eq_of_heq hp
    exact rows_of_commitment off i d committed
  have facts : Rows r.admitted.logT r.program.configuration r.admitted.widths r.program.pub
      (MachineRows.nativeTrace i d) := by
    have trace : MachineRows.nativeTrace i d =
        (Original.oracles i.frame r.admitted r.time).trace d.2 := (r.physical d.2).2.2.2.1
    rw [r.config, trace]
    exact move _ _ r.program.pub r.time.symm r.widths.symm (r.pub.trans pub.symm)
  refine ⟨facts.1, facts.2.1, ?_⟩
  intro j
  refine (variant_fetch r.program (MachineRows.nativeTrace i d) facts.2.2.1 j
    (fun variant => ofBool (decide (variant = some .ADVICE)))).trans ?_
  simp [facts.2.2.2 j, ofBool]

end Machine

section Continuation

variable {shape : Shape} (off : shape.placement.integer = none) (i : Instance shape)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (y : CycleResult (ResumeCycles.plan off i route xs).host
      (ResumeCycles.plan off i route xs).source.links (ResumeCycles.placement i))
    (d : (Bundle shape).Data)

/-- At one actual value report, the joint host supplies both the address
and the blocks for the original finish. The store delta comes from the
earlier selected reply, independently of the late draws.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
theorem complete_from_fields (committed : Committed i d)
    (reply : ∀ x, xs.store.sample = some x →
      x.message = Commitment.liveMessage (ResumeCycles.placement i) (reader i).program
        .store x.point d.2) :
    let plan := ResumeCycles.plan off i route xs
    let s := plan.source
    let a := (reader i).admitted
    ∀ m, ValueSupport.Reports s y d.2 m →
      let record := s.bytecode y m
      JointHostSupport.RouterFields record.base.claims
        (Bytecode.configuredOpeningsAt a s.native record.base.points (s.trace d.2)) →
      Four plan y d.2 →
      FinishSupport.RouterColumns s y d.2 →
      (∀ active : (bytecodeOccupancy i.frame).straddle = true,
        ((s.keyOpenings y).cells.cells active).code =
          mleAt record.base.points.r₃ (Tables.fetch a.widths (fieldTable (s.trace d.2))
            (Bytecode.straddleRowTable s.native))) →
      JointHostSupport.Members s y m d.2 →
      (s.withBytecode y m [] fun output =>
        s.finish y m output.address
          (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
          output.ports.draws output.ports.point output.ports.fields
          (.original (Original.access i.frame a))).CompleteAt d.2 := by
  intro plan s a m memory record ten four columns kind members
  obtain ⟨entry, hot, advice⟩ := machine off i d committed
  have valid := JointHostSupport.before_reports i d off route xs committed y m ten
    memory.values memory.openings entry hot (by
      intro _
      unfold mleAt
      have zero : ∀ j, Tables.fetch a.widths (fieldTable (s.trace d.2))
          (Bytecode.adviceRowTable s.native) j = 0 := advice
      exact Finset.sum_eq_zero fun j _ => by rw [zero j, mul_zero]) kind members
  refine JointHostSupport.complete_withBytecode s y m d.2 _ valid ?_
  intro out joint
  exact FinishSupport.resume_complete off i route xs d.2 reply y m out
    (canonical plan y d.2 m four (Original.binary i.frame a d.2) hot memory out joint)
    columns joint.blocks

/-- The continuation after memory, for every report satisfying the actual
read and value postcondition. Each occupied member uses this report and
the same physical rows, including when the family's live count is zero.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem complete (committed : Committed i d)
    (native : y.after.output.nativeOpening =
      (ResumeCycles.plan off i route xs).host.native.batch.openingAt
        y.after.output.linked y.after.output.point d.2)
    (keys :
      let plan := ResumeCycles.plan off i route xs
      let k := keyBatch plan.host plan.source.links
      let out := k.joinOutput y.result
      (k.crossing y.result).cells = (plan.source.links.openingAt out.linked out.point d.2).cells)
    (reply : ∀ x, xs.store.sample = some x →
      x.message = Commitment.liveMessage (ResumeCycles.placement i) (reader i).program
        .store x.point d.2)
    (members :
      let s := (ResumeCycles.plan off i route xs).source
      ∀ m, ValueSupport.Reports s y d.2 m → JointHostSupport.Members s y m d.2) :
    let plan := ResumeCycles.plan off i route xs
    let s := plan.source
    ∀ m, ValueSupport.Reports s y d.2 m →
      (s.withBytecode y m [] fun output =>
        s.finish y m output.address
          (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
          output.ports.draws output.ports.point output.ports.fields
          (.original (Original.access i.frame (reader i).admitted))).CompleteAt d.2 := by
  intro plan s m memory
  obtain ⟨four, ten⟩ := router_fields plan y d.2 native
  obtain ⟨columns, kind⟩ := router_columns plan y d.2 native (by
    rw [y.same]
    exact keys)
  exact complete_from_fields off i route xs y d committed reply m memory (ten m) four
    columns kind (members m memory)

/-- No crossing capacity means no shared cells, no sampled store and no
member equations. The native opening still drives both reductions, even
for an enabled extension without reservations. -/
theorem complete_empty (committed : Committed i d) (absent : ∀ f, i.frame.ranks f = 0)
    (native : y.after.output.nativeOpening =
      (ResumeCycles.plan off i route xs).host.native.batch.openingAt
        y.after.output.linked y.after.output.point d.2) :
    let plan := ResumeCycles.plan off i route xs
    let s := plan.source
    ∀ m, ValueSupport.Reports s y d.2 m →
      (s.withBytecode y m [] fun output =>
        s.finish y m output.address
          (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
          output.ports.draws output.ports.point output.ports.fields
          (.original (Original.access i.frame (reader i).admitted))).CompleteAt d.2 := by
  refine complete off i route xs y d committed native ?_ ?_ ?_
  · intro plan k out
    funext active
    have fit := matchesGeometry_of_families plan.host (geometry := .ofPlaced i.frame) y.families
    have present : (plan.host.load || plan.host.store) = true := active
    rw [fit.load, fit.store] at present
    change (bytecodeOccupancy i.frame).straddle = true at present
    simp [bytecodeOccupancy, portGeometry, absent] at present
  · intro x picked
    have present := xs.store.present
    simp [picked, portGeometry, absent] at present
  · intro s m _
    refine JointHostSupport.members_empty s y m d.2 ?_
    change Reduce.Ports.occupiedFamilies (portGeometry i.frame) = []
    simp [Reduce.Ports.occupiedFamilies, portGeometry, absent]

end Continuation

end BinaryJoltQed.Piop.Composition.Epoch1.HostFinish
