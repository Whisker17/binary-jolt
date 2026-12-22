import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Value
import BinaryJoltQed.Piop.Composition.Defs.Memory.Bytecode
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Original
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
import BinaryJoltQed.Piop.Memory.Value.Proofs.Relation

/-!
# Checked record values at the epoch-1 memory read return

The value batch consumes the three history claims at the returned read point.
Its continuation must protect the four native fields at the new cycle point
and the store opening precisely when a store rectangle is occupied. The earlier
obligations stay fixed through both coefficient pairs and every quartic round.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.RecordValueChecked

open Interactive Interaction PFunctor FreeM Protocol EvalContext Verifier Verifier.Transcript
open Memory Reduce.Cycles Reduce.Ports
open Router.Slots (Checked Errors)
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Memory.Bytecode.HostComposition (errors)
open private CrossingRegistration.checked_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private swap_mle low_bits from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private sum_table from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Columns

section Record

variable (cfg : Value.ValueConfig) {R : Type} (v : Value.UpstreamView cfg R)
  (r : R) (d : cfg.Oracle.Data)

/-- Evaluation retains the original record and data even on a rejected transcript. -/
theorem kept (tr : OracleTranscript (Value.valueEvaluationProtocolSpec cfg.logT cfg.portCount)) :
    let u := (Value.recordProtocol cfg v r).eval d tr
    u.2.1.1 = r ∧ u.2.2 = d := by
  obtain ⟨_, update, same, _⟩ := Value.record_evaluation_keeps_record cfg R v r d tr
  exact ⟨congrArg Prod.fst update, same⟩

private theorem output_of_kept (C : Prop) (u : (R × Value.ValueClaims cfg) × cfg.Oracle.Data)
    (same : u.1.1 = r ∧ u.2 = d)
    (ok : (Value.pendingOutput v (r, u.1.2), d) ∈ Value.outputLanguage cfg ∧ C) :
    u ∈ Value.recordOutputLanguage cfg v (fun _ _ => C) := by
  rcases u with ⟨⟨record, claims⟩, data⟩
  change record = r ∧ data = d at same
  obtain ⟨rfl, rfl⟩ := same
  exact ok

/-- The postcondition uses the fixed record. Only the appended claims are sent on.
The carried proposition can be false, even on a passing prefix. -/
theorem checked_record (C : Prop) :
    Checked (Value.recordProtocol cfg v r) d
      ((Value.projectInput v r, d) ∈ Value.inputLanguage cfg ∧ C)
      (fun u _ => (Value.pendingOutput v (r, u.2), d) ∈ Value.outputLanguage cfg ∧ C)
      (Value.valueEvaluationRoundError cfg.logT cfg.portCount) := by
  have sound := Value.record_round_by_round_sound cfg R v (fun _ _ => C)
  rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
  exact Checked.of_sound (s := Value.recordProtocol cfg v) (a := r) (d := d)
    sound id (fun tr => output_of_kept cfg v r d C
      ((Value.recordProtocol cfg v r).eval d tr).2 (kept cfg v r d tr))

end Record

section Tables

variable {a : Admitted} {B : OracleBundle} (g : PortGeometry)
  (native : Bytecode.NativeConfiguration a) (view : TableView a B) (src : MemorySources B)
  (reads : Read.ReadSources (readConfig native)) (r : Read.ReadOutput (readConfig native))
  (d : B.Data)

/-- The address and cycle restrictions are taken in that order. The word point
is the first six coordinates of the router point. -/
theorem projected_points :
    let x := Value.projectInput (valueView (geometry := g) native view src reads) r
    x.aRam = r.aRam ∧ x.r₄ = r.r₄ ∧ x.p = reads.toInput.p ∧ x.γp = r.γp := by
  refine ⟨?_, ?_, rfl, rfl⟩
  · funext i
    exact Fin.append_left r.aRam r.r₄ i
  · funext i
    exact Fin.append_right r.aRam r.r₄ i

/-- In all four occupancy cases, only a reserved store contributes a writer. -/
theorem writer_count :
    Read.writerCount (readPlan g).toPortPlan = if g.occupied .store then 1 else 0 := by
  cases load : g.occupied .load <;> cases store : g.occupied .store <;>
    simp only [readPlan, occupiedFamilies, List.filter_cons, load, store] <;> rfl

/-- A cycle-first interpolation of a write is the address, bit, cycle opening
used by the committed port member. -/
private theorem write_order {m n : ℕ} (x : Fin m → F128) (b : Fin 6 → F128)
    (t : Fin n → F128) (f : Fin (2 ^ m) → Fin 64 → Fin (2 ^ n) → F128) :
    (mleAt t fun j => mleAt x fun k => mleAt b fun i => f k i j) =
      Read.threePartValue x b t f := by
  rw [swap_mle t x (fun j k => mleAt b fun i => f k i j)]
  have inner (k : Fin (2 ^ m)) :
      (mleAt t fun j => mleAt b fun i => f k i j) = mleAt b fun i => mleAt t (f k i) :=
    swap_mle t b (fun j i => f k i j)
  simp only [inner]
  simp only [mleAt, Read.threePartValue, Finset.mul_sum, mul_assoc]

/-- An occupied store has exactly one field at index zero. With no store the
writer vector is empty, and there is no opening equation to supply. -/
def StoreOpening (address : Fin a.logKRam → F128) (bits : Fin 6 → F128)
    (v : Value.ValueClaims (valueTables (geometry := g) native view src)) : Prop :=
  g.occupied .store = true →
    (List.ofFn v.portValues).getD 0 0 =
      Read.threePartValue address bits v.r₅ fun k i j =>
        Read.Epoch1.writeBits (src.records .store d) k.val i.val j.val

private theorem one_or_none {n : ℕ} (occupied : Bool) (count : n = if occupied then 1 else 0)
    (v : Fin n → F128) (x : F128) :
    v = (fun _ => x) ↔ (occupied = true → (List.ofFn v).getD 0 0 = x) := by
  cases occupied with
  | false =>
    change n = 0 at count
    subst n
    exact ⟨fun _ no => (Bool.false_ne_true no).elim, fun _ => funext fun i => Fin.elim0 i⟩
  | true =>
    change n = 1 at count
    subst n
    rw [List.getD_eq_getElem (List.ofFn v) 0 (by simp), List.getElem_ofFn]
    constructor
    · exact fun h _ => congrFun h 0
    · intro h
      funext i
      rw [Subsingleton.elim i 0]
      exact h rfl

theorem writer_iff (address : Fin a.logKRam → F128) (bits : Fin 6 → F128)
    (v : Value.ValueClaims (valueTables (geometry := g) native view src)) :
    v.portValues = Value.portValuesAt (valueTables (geometry := g) native view src)
        address bits v.r₅ d ↔ StoreOpening g native view src d address bits v := by
  let f := fun (k : Fin (2 ^ a.logKRam)) (i : Fin 64) (j : Fin (2 ^ a.logT)) =>
    Read.Epoch1.writeBits (src.records .store d) k.val i.val j.val
  have all : Value.portValuesAt (valueTables (geometry := g) native view src)
      address bits v.r₅ d = fun _ => Read.threePartValue address bits v.r₅ f := by
    funext _
    exact write_order address bits v.r₅ f
  rw [all]
  exact one_or_none _ (writer_count g) v.portValues _

/-- These are the outgoing fields needed at the actual returned cycle point. -/
def Openings (v : Value.ValueClaims (valueTables (geometry := g) native view src)) : Prop :=
  v.values = Value.nativeValuesAt (valueTables (geometry := g) native view src)
    r.aRam r.p v.r₅ d ∧ StoreOpening g native view src d r.aRam r.p v

theorem output_iff (point : r.p = reads.toInput.p)
    (v : Value.ValueClaims (valueTables (geometry := g) native view src)) :
    (Value.pendingOutput (valueView (geometry := g) native view src reads) (r, v), d) ∈
        Value.outputLanguage (valueTables (geometry := g) native view src) ↔
      Openings g native view src r d v := by
  obtain ⟨addr, _, bit, _⟩ := projected_points g native view src reads r
  let cfg := valueTables (geometry := g) native view src
  let x := Value.projectInput (valueView (geometry := g) native view src reads) r
  change (v.values = Value.nativeValuesAt cfg x.aRam x.p v.r₅ d ∧
    v.portValues = Value.portValuesAt cfg x.aRam x.p v.r₅ d) ↔ _
  have ha : x.aRam = r.aRam := addr
  have hp : x.p = r.p := bit.trans point.symm
  rw [ha, hp]
  exact and_congr Iff.rfl (writer_iff g native view src d r.aRam r.p v)

/-- At a common word point, protect the three read identities and the fixed earlier
obligations by the four native fields and the occupied store field. -/
theorem checked_value (point : r.p = reads.toInput.p) (C : Prop) :
    let cfg := valueTables (geometry := g) native view src
    let v := valueView (geometry := g) native view src reads
    Checked (Value.recordProtocol cfg v r) d
      ((Value.projectInput v r, d) ∈ Value.inputLanguage cfg ∧ C)
      (fun u _ => Openings g native view src r d u.2 ∧ C)
      (Value.valueEvaluationRoundError a.logT (Read.writerCount (readPlan g).toPortPlan)) := by
  intro cfg v
  refine (checked_record cfg v r d C).weaken id ?_
  exact fun u _ h => ⟨(output_iff g native view src reads r d point u.2).mpr h.1, h.2⟩

/-- A restriction fixed by the preceding read can also pass through this batch
alone. This branch needs no truth assumption about the reports. -/
theorem checked_carry (C : Prop) :
    Checked (Value.recordProtocol _ (valueView (geometry := g) native view src reads) r)
      d C (fun _ _ => C)
      (Value.valueEvaluationRoundError a.logT (Read.writerCount (readPlan g).toPortPlan)) :=
  ⟨Integer.Bridge.HostProofs.staticTree fun _ accepted => accepted.2⟩

set_option maxHeartbeats 600000 in
/-- Compose the actual value step with its continuation. Only passing evaluations
need a continuation tree. The returned datum is the one used by that tree. -/
theorem checked_bind (point : r.p = reads.toInput.p) (C : Prop)
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (rest : Value.ValueClaims (valueTables (geometry := g) native view src) → Batches B)
    (runs : ∀ u, (rest u).Follows q) (later : Errors q)
    (next : ∀ tr : OracleTranscript (Value.valueEvaluationProtocolSpec a.logT
        (Read.writerCount (readPlan g).toPortPlan)),
      let result := (Value.recordProtocol _
        (valueView (geometry := g) native view src reads) r).eval d tr
      (∀ check ∈ result.1, check.holds = true) →
      Checked ((rest result.2.1.2).run q (runs result.2.1.2)) result.2.2
        (Openings g native view src r d result.2.1.2 ∧ C) (fun _ _ => True) later) :
    let cfg := valueTables (geometry := g) native view src
    let v := valueView (geometry := g) native view src reads
    let batch := Batches.applyBatch (Value.recordProtocol cfg v) r
      (PhaseMap.hosted .memoryValue 2) (fun u => rest u.2)
    let schedule := FreeM.append (Value.valueEvaluationProtocolSpec a.logT
      (Read.writerCount (readPlan g).toPortPlan)) fun _ => q
    ∀ h : batch.Follows schedule, Checked (batch.run schedule h) d
      ((Value.projectInput v r, d) ∈ Value.inputLanguage cfg ∧ C)
      (fun _ _ => True) (errors (Value.valueEvaluationRoundError cfg.logT cfg.portCount) later) := by
  intro cfg v batch schedule h
  exact CrossingRegistration.checked_step (Value.recordProtocol cfg v r)
    (PhaseMap.hosted .memoryValue 2) (fun u => rest u.2) (fun u => runs u.2) h d
    (mid := fun u _ => Openings g native view src r d u.2 ∧ C)
    (err := Value.valueEvaluationRoundError cfg.logT cfg.portCount)
    later (errors (Value.valueEvaluationRoundError cfg.logT cfg.portCount) later)
    (fun _ => rfl) (checked_value g native view src reads r d point C) next

private theorem register_point (addr : Fin (readConfig native).logKRam → F128) :
    Value.registerPoint (valueTables (geometry := g) native view src) addr =
      Read.registerPoint (config := readConfig native) addr := by
  funext i
  have bound : (readConfig native).logKRam - 5 + i.val < (readConfig native).logKRam := by
    have : 5 ≤ (readConfig native).logKRam := (readConfig native).ramBound
    omega
  change EvalContext.coord addr ((readConfig native).logKRam - 5 + i.val) = _
  rw [EvalContext.coord, dite_eq_left bound]
  rfl

variable (bits : BitTable a)

/-- Both histories include the same strict prefix of committed writes. The current
native protected increment remains weighted by the read coefficient. -/
theorem protected_history
    (same : (valueTables (geometry := g) native view src).trace d = fieldTable bits) :
    Read.portProtectedRamVal (readConfig native) (readHooks (geometry := g) native src)
        bits d r.γp = Value.portRamValTable (valueTables (geometry := g) native view src) r.γp d := by
  funext k i j
  unfold Read.portProtectedRamVal Read.portRamVal Value.portRamValTable Tables.protectedRamVal
  rw [same, add_right_comm]
  rfl

/-- The three authenticated entries of the preceding read report. -/
def History : Prop :=
  let actual := Read.portTrueValues (readConfig native) (readHooks (geometry := g) native src)
    bits d r.p r.γp r.aRam r.r₄
  r.values.registersVal = actual.registersVal ∧ r.values.ramVal = actual.ramVal ∧
    r.values.ramFinal = actual.ramFinal

theorem history_of_input
    (same : (valueTables (geometry := g) native view src).trace d = fieldTable bits)
    (point : r.p = reads.toInput.p)
    (input : (Value.projectInput (valueView (geometry := g) native view src reads) r, d) ∈
      Value.inputLanguage (valueTables (geometry := g) native view src)) :
    History g native src r d bits := by
  have opened := (Value.inputLanguage_iff_portValueClaims _ _ _).mp input
  obtain ⟨addr, cycle, bit, _⟩ := projected_points g native view src reads r
  rw [Value.ValueInput.aReg, addr, cycle, bit, ← point, register_point] at opened
  obtain ⟨reg, ram, finalVal⟩ := opened
  unfold History Read.portTrueValues Read.trueValues
  dsimp only
  refine ⟨?_, ?_, ?_⟩
  · simp only [same, mleAt, Finset.mul_sum] at reg
    simp only [Read.threePartValue, mul_assoc]
    exact reg
  · rw [protected_history g native view src r d bits same]
    simp only [mleAt, Finset.mul_sum] at ram
    simp only [Read.threePartValue, mul_assoc]
    exact ram
  · simp only [Value.portRamFinalTable, same, mleAt, Finset.mul_sum] at finalVal
    simp only [Read.portRamFinal, Read.twoPartValue, mul_assoc]
    exact finalVal

/-- The value check leaves exactly the four address openings to the other reductions. -/
theorem report_of_history (addresses : Configured.AddressValues native bits r)
    (history : History g native src r d bits) :
    r.values = Read.portTrueValues (readConfig native) (readHooks (geometry := g) native src)
      bits d r.p r.γp r.aRam r.r₄ := by
  unfold Read.portTrueValues Read.trueValues
  dsimp only
  apply (Verifier.Stages.Memory.Read.Values.mk.injEq _ _ _ _ _ _ _ _ _ _ _ _ _ _).mpr
  exact ⟨addresses.1, addresses.2.1, addresses.2.2.1, history.1, addresses.2.2.2,
    history.2.1, history.2.2⟩

end Tables

section Reduction

variable {a : Admitted} {oracles : ConfiguredOracles a} {host : JoinHost a oracles}
    {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)
    (d : oracles.bundle.Data)

/-- The original commitment satisfies the cell condition by `Original.binary`.
Only sheet zero contributes to native values. -/
theorem same_trace (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1) :
    (valueTables (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records)).trace d =
        fieldTable (source.trace d) := by
  funext j z
  change Fin (2 ^ a.logT) at j
  have within : z.val < view.traceColumns := by
    unfold TableView.traceColumns
    have := Nat.two_pow_pos view.logTraceSheets
    omega
  let col := view.traceColumn ⟨z.val, within⟩
  let cycle := Fin.cast (congrArg (2 ^ ·) p.trace.symm) j
  let flat : Fin (256 * 2 ^ p.frame.placement.logSheets) :=
    ⟨0 * 256 + z.val, by
      have := Nat.two_pow_pos p.frame.placement.logSheets
      omega⟩
  have entry : p.field d cycle flat = view.cells d j col := by
    unfold Placement.field
    have rowEq : Fin.cast (congrArg (2 ^ ·) p.trace) cycle = j := Fin.ext rfl
    have colEq : Fin.cast (congrArg (fun n => 256 * 2 ^ n) p.sheets.symm) flat = col := by
      apply Fin.ext
      exact Nat.zero_add z.val
    rw [rowEq, colEq]
  change sheetZero (view.traceRow d j) z = Tables.ofBool (decide (p.field d cycle flat = 1))
  rw [sheetZero, dite_eq_left within, entry]
  change view.cells d j col = Tables.ofBool (decide (view.cells d j col = 1))
  rcases binary j col with zero | one
  · simp [zero, Tables.ofBool]
  · simp [one, Tables.ofBool]

variable (claims : MemoryClaims (geometry := portGeometry p.frame) source.native view
    ((Crossings.fromRouter y.after).sources source.records))

private theorem unpack {n : ℕ} (x : Fin n → F128) : pointOf (Vector.ofFn x) = x := by
  funext i
  simp [pointOf]

set_option maxHeartbeats 600000 in
/-- Bytecode supplies the destination write address and store flag. The canonical
cycle reduction supplies the increment at the six slot bits and the RAM address. -/
theorem native_of_reductions
    (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1)
    (bc : Bytecode.ConfiguredClaimsHold a source.native (bytecodeOccupancy p.frame)
      (source.bytecode y claims) (source.trace d))
    {out : Bytecode.ConfiguredOutput a source.native (bytecodeOccupancy p.frame)}
    (canonical : CanonicalClaimsHold (source.nativeInput y claims out) (fieldTable (source.trace d))) :
    let r := Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan claims.read
    claims.value.values = Value.nativeValuesAt
      (valueTables (geometry := portGeometry p.frame) source.native view
        ((Crossings.fromRouter y.after).sources source.records))
      r.aRam (y.reads source.native).toInput.p claims.value.r₅ d := by
  intro r
  have same := same_trace source y d binary
  have rd := congrArg (fun c => c.rdWaWrite) bc.1
  have st := congrArg (fun c => c.store) bc.1
  have inc : claims.value.values.inc =
      tableAt (slice (pointOf (Vector.ofFn (source.slotPoint y))) 0 6)
        (pointOf (Vector.ofFn claims.value.r₅)) (Tables.incTable (fieldTable (source.trace d))) :=
    canonical.2.2.2.2.2.2.2
  have ram : claims.value.values.ramRa =
      tableAt (pointOf (Vector.ofFn r.aRam)) (pointOf (Vector.ofFn claims.value.r₅))
        (Tables.ramRa a.widths (fieldTable (source.trace d))) := canonical.2.2.1
  rw [unpack, unpack] at inc ram
  unfold Value.nativeValuesAt
  apply (Verifier.Stages.Memory.Value.Values.mk.injEq _ _ _ _ _ _ _ _).mpr
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold Value.writeAddressTable
    rw [same]
    exact rd
  · unfold Value.storeTable
    rw [same]
    exact st
  · have bit : (y.reads source.native).toInput.p = slice (source.slotPoint y) 0 6 :=
      low_bits (source.slotPoint y)
    unfold Value.incrementTable
    rw [same, bit]
    exact inc.trans (sum_table (slice (source.slotPoint y) 0 6) claims.value.r₅
      (Tables.incTable (fieldTable (source.trace d)))).symm
  · unfold Value.ramAddressTable
    rw [same]
    exact ram.trans (sum_table r.aRam claims.value.r₅
      (Tables.ramRa a.widths (fieldTable (source.trace d)))).symm

set_option maxHeartbeats 600000 in
/-- The same reductions supply the four address entries of the read report at
the earlier cycle point. -/
theorem addresses_of_reductions
    (bc : Bytecode.ConfiguredClaimsHold a source.native (bytecodeOccupancy p.frame)
      (source.bytecode y claims) (source.trace d))
    {out : Bytecode.ConfiguredOutput a source.native (bytecodeOccupancy p.frame)}
    (canonical : CanonicalClaimsHold (source.nativeInput y claims out) (fieldTable (source.trace d))) :
    Configured.AddressValues source.native (source.trace d)
      (Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan claims.read) := by
  let r := Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan claims.read
  let src := (Crossings.fromRouter y.after).sources source.records
  let x := Value.registerPoint (valueTables (geometry := portGeometry p.frame)
    source.native view src) r.aRam
  have ram : r.values.ramRa = tableAt (pointOf (Vector.ofFn r.aRam))
      (pointOf (Vector.ofFn r.r₄)) (Tables.ramRa a.widths (fieldTable (source.trace d))) :=
    canonical.2.1
  rw [unpack, unpack] at ram
  unfold Configured.AddressValues
  dsimp only
  rw [← register_point (portGeometry p.frame) source.native view src]
  exact ⟨(congrArg (fun c => c.rs1Ra) bc.1).trans
      (sum_table x r.r₄ (Tables.rs1Ra a.widths (fieldTable (source.trace d)) source.native.pub)),
    (congrArg (fun c => c.rs2Ra) bc.1).trans
      (sum_table x r.r₄ (Tables.rs2Ra a.widths (fieldTable (source.trace d)) source.native.pub)),
    (congrArg (fun c => c.rdWaRead) bc.1).trans
      (sum_table x r.r₄ (Tables.rdWa a.widths (fieldTable (source.trace d)) source.native.pub)),
    ram⟩

/-- The writer endpoint as seen by the port reduction, before combining it
with the independent protected share at the read point. -/
def WriterEndpoint : Prop :=
  let input := y.ports source.records claims
  (portGeometry p.frame).occupied .store = true →
    (input.family .store).memory.writeClaims.written =
      Read.threePartValue input.shared.address input.shared.wordBits input.shared.value
        fun k z j => Read.Epoch1.writeBits (source.records .store d) k.val z.val j.val

private theorem cast_opening {m n t u : ℕ} (hm : m = n) (ht : t = u)
    (address : Fin n → F128) (bits : Fin 6 → F128) (cycle : Fin u → F128)
    (f : ℕ → ℕ → ℕ → F128) :
    Read.threePartValue (address ∘ Fin.cast hm) bits (cycle ∘ Fin.cast ht)
        (fun k z j => f k.val z.val j.val) =
      Read.threePartValue address bits cycle (fun k z j => f k.val z.val j.val) := by
  subst m t
  rfl

/-- Use the writer target at its actual occupied position. In particular, a lone
store has the same writer index as a store following a load. -/
theorem store_of_endpoint (endpoint : WriterEndpoint source y d claims) :
    let g := portGeometry p.frame
    let r := Read.ConfiguredOutput.native (readPlan g).toPortPlan claims.read
    StoreOpening g source.native view ((Crossings.fromRouter y.after).sources source.records)
      d r.aRam r.p claims.value := by
  intro g r occupied
  change (portGeometry p.frame).occupied .store = true at occupied
  obtain ⟨c, selected⟩ := y.has_crossing .store occupied
  have written : ((y.ports source.records claims).family .store).memory.writeClaims.written =
      (List.ofFn claims.value.portValues).getD 0 0 := by
    simp only [CycleResult.ports, selected, MemoryClaims.familyMemory, occupied, ↓reduceIte,
      KeyOutput.familyInput]
  exact written.symm.trans ((endpoint occupied).trans
    (cast_opening p.ram p.trace r.aRam r.p claims.value.r₅
      (Read.Epoch1.writeBits (source.records .store d))))

/-- Claims for the subsequent reductions to protect. The cycle output is used
only through the canonical claim predicate on the actual memory record. -/
def Reports : Prop :=
  Bytecode.ConfiguredClaimsHold a source.native (bytecodeOccupancy p.frame)
    (source.bytecode y claims) (source.trace d) ∧
  (∃ out, CanonicalClaimsHold (source.nativeInput y claims out) (fieldTable (source.trace d))) ∧
  WriterEndpoint source y d claims

/-- Project both the later value openings and the earlier address openings.
The common bit point is supplied by evaluating the read script below. -/
theorem reports_project
    (binary : ∀ i j, view.cells d i j = 0 ∨ view.cells d i j = 1)
    (point : (Read.ConfiguredOutput.native (readPlan (portGeometry p.frame)).toPortPlan
      claims.read).p = (y.reads source.native).toInput.p)
    (reports : Reports source y d claims) :
    let g := portGeometry p.frame
    let r := Read.ConfiguredOutput.native (readPlan g).toPortPlan claims.read
    Openings g source.native view ((Crossings.fromRouter y.after).sources source.records)
      r d claims.value ∧ Configured.AddressValues source.native (source.trace d) r := by
  intro g r
  obtain ⟨bc, ⟨out, canonical⟩, endpoint⟩ := reports
  refine ⟨⟨?_, store_of_endpoint source y d claims endpoint⟩,
    addresses_of_reductions source y d claims bc canonical⟩
  have bit : r.p = (y.reads source.native).toInput.p := point
  rw [bit]
  exact native_of_reductions source y d claims binary bc canonical

end Reduction

section Returned

variable {a : Admitted} {oracles : ConfiguredOracles a} {host : JoinHost a oracles}
    {view : TableView a oracles.bundle} {p : Placement view}
    (source : CycleSource host p) (y : CycleResult host source.links p)
    (data : oracles.bundle.Data)
    (trRead : OracleTranscript (Read.configuredProtocolSpec
      (readPlan (portGeometry p.frame)).toPortPlan a.logKRam a.logT))

/-- The value tree at every evaluated epoch-1 read, including a failing transcript.
All fixed conditions on this read may be conjoined in `C`. The root authenticates
all seven entries by keeping the address claims fixed while testing history. -/
theorem checked_return (C : Prop) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native src)
      (reads.toInput, target)).eval data trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let v := valueView (geometry := g) source.native view src reads
    (∀ i j, view.cells rd.2.2 i j = 0 ∨ view.cells rd.2.2 i j = 1) →
    Checked (Value.recordProtocol _ v r) rd.2.2
      (r.values = Read.portTrueValues (readConfig source.native)
        (readHooks (geometry := g) source.native src) (source.trace rd.2.2) rd.2.2
          r.p r.γp r.aRam r.r₄ ∧ C)
      (fun u _ => Reports source y rd.2.2
        ⟨reads, target, slotTarget_present g y.fields, rd.2.1, u.2⟩ ∧ C)
      (Value.valueEvaluationRoundError a.logT (Read.writerCount plan)) := by
  intro g plan src reads target rd r v binary
  have point : r.p = reads.toInput.p :=
    readProtocol_point (readConfig source.native) oracles.bundle source.trace (readPlan g)
      (readHooks (geometry := g) source.native src) (reads.toInput, target) data trRead
  let hold := Configured.AddressValues source.native (source.trace rd.2.2) r ∧ C
  refine (checked_value g source.native view src reads r rd.2.2 point hold).weaken ?_ ?_
  · rintro ⟨input, addresses, fixed⟩
    have hist := history_of_input g source.native view src reads r rd.2.2 (source.trace rd.2.2)
      (same_trace source y rd.2.2 binary) point input
    exact ⟨report_of_history g source.native src r rd.2.2 (source.trace rd.2.2) addresses hist,
      fixed⟩
  · rintro u _ ⟨reports, fixed⟩
    let claims : MemoryClaims (geometry := g) source.native view src :=
      ⟨reads, target, slotTarget_present g y.fields, rd.2.1, u.2⟩
    obtain ⟨openings, addresses⟩ := reports_project source y rd.2.2 claims binary point reports
    exact ⟨openings, addresses, fixed⟩

set_option maxHeartbeats 800000 in
/-- The second bind of `memory` on the actual value schedule, for any proof
that the batches follow it. Only a passing value transcript calls the suffix.
The suffix receives precisely the claims installed by the epoch-1 builder.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
theorem checked_return_bind (C : Prop)
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (rest : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter y.after).sources source.records) → Batches oracles.bundle)
    (runs : ∀ m, (rest m).Follows q) (later : Errors q) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig source.native) oracles.bundle
      source.trace (readPlan g) (readHooks (geometry := g) source.native src)
      (reads.toInput, target)).eval data trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let v := valueView (geometry := g) source.native view src reads
    let attach := fun values => (⟨reads, target, slotTarget_present g y.fields, rd.2.1, values⟩ :
      MemoryClaims (geometry := g) source.native view src)
    let batch := Batches.applyBatch (Value.recordProtocol _ v) r (PhaseMap.hosted .memoryValue 2)
      (fun u => rest (attach u.2))
    let spec := Value.valueEvaluationProtocolSpec a.logT (Read.writerCount plan)
    let schedule := FreeM.append spec fun _ => q
    (∀ i j, view.cells rd.2.2 i j = 0 ∨ view.cells rd.2.2 i j = 1) →
    (∀ tr : OracleTranscript spec,
      let result := (Value.recordProtocol _ v r).eval rd.2.2 tr
      let m := attach result.2.1.2
      (∀ check ∈ result.1, check.holds = true) → result.2.1.1 = r → result.2.2 = rd.2.2 →
      Checked ((rest m).run q (runs m)) result.2.2
        (Reports source y rd.2.2 m ∧ C) (fun _ _ => True) later) →
    ∀ h : batch.Follows schedule, Checked (batch.run schedule h) rd.2.2
      (r.values = Read.portTrueValues (readConfig source.native)
        (readHooks (geometry := g) source.native src) (source.trace rd.2.2) rd.2.2
          r.p r.γp r.aRam r.r₄ ∧ C)
      (fun _ _ => True)
      (errors (Value.valueEvaluationRoundError a.logT (Read.writerCount plan)) later) := by
  intro g plan src reads target rd r v attach batch spec schedule binary next h
  let err := Value.valueEvaluationRoundError a.logT (Read.writerCount plan)
  refine CrossingRegistration.checked_step (Value.recordProtocol _ v r) (PhaseMap.hosted .memoryValue 2)
    (fun u => rest (attach u.2)) (fun u => runs (attach u.2)) h rd.2.2
    (mid := fun u _ => Reports source y rd.2.2 (attach u.2) ∧ C) (err := err)
    later (errors err later) (fun _ => rfl)
    (checked_return source y data trRead C binary) ?_
  intro tr result passed
  obtain ⟨record, same⟩ := kept _ v r rd.2.2 tr
  exact next tr passed record same

end Returned

set_option maxHeartbeats 600000 in
/-- At the original commitment the binary cell proof is available on every
returned datum. No hypothesis on the read messages or their validity is needed. -/
theorem checked_original {a : Admitted} {frame : Spec.Epoch1.PlacedHeader}
    {time : frame.logT = a.logT} {ram : frame.logKRam = a.logKRam}
    {widths : frame.widths = a.widths}
    {host : JoinHost a (Original.oracles frame a time)}
    (source : CycleSource host (Original.placement frame a time ram widths))
    (y : CycleResult host source.links (Original.placement frame a time ram widths))
    (data : frame.Sheets) (trRead : OracleTranscript (Read.configuredProtocolSpec
      (readPlan (portGeometry frame)).toPortPlan a.logKRam a.logT))
    (C : Prop) :
    let g := portGeometry frame
    let plan := (readPlan g).toPortPlan
    let src := (Crossings.fromRouter y.after).sources source.records
    let reads := y.reads source.native
    let target := slotTarget g y.fields
    let rd := (Read.Epoch1.readProtocol (readConfig source.native) (Original.bundle frame)
      source.trace (readPlan g) (readHooks (geometry := g) source.native src)
      (reads.toInput, target)).eval data trRead
    let r := Read.ConfiguredOutput.native plan rd.2.1
    let v := valueView (geometry := g) source.native (Original.table frame a) src reads
    Checked (Value.recordProtocol _ v r) rd.2.2
      (r.values = Read.portTrueValues (readConfig source.native)
        (readHooks (geometry := g) source.native src) (source.trace rd.2.2) rd.2.2
          r.p r.γp r.aRam r.r₄ ∧ C)
      (fun u _ => Reports source y rd.2.2
        ⟨reads, target, slotTarget_present g y.fields, rd.2.1, u.2⟩ ∧ C)
      (Value.valueEvaluationRoundError a.logT (Read.writerCount plan)) := by
  intro g plan src reads target rd r v
  exact checked_return source y data trRead C (Original.binary frame a rd.2.2)

end BinaryJoltQed.Piop.Composition.Epoch1.RecordValueChecked
