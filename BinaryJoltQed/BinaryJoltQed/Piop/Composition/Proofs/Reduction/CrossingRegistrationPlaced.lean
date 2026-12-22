import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CrossingRegistration

/-!
# Crossing sources at a placed commitment

The scan uses only earlier committed increments. It gives both pre-state words
without a hypothesis on the value equations. The trace supplies RdPre and Inc.
The registered table has a fixed pointer function, so we specialize it to the
commitment under analysis. The verifier does not receive the commitment's contents.

* `reads` establishes all four fields of `Straddle.ValueReads` on the decoded rows.
* `store_tensor` identifies the fourth honest response with the cycle reduction's
  tensor on the original binary sheets, including the allocated padding ranks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles
open Straddle (Family)
open Reduce.Cycles (TableView)
open Reduce.Ports (bitValue)
open Reduce.Ports.Epoch1
open BinaryJoltQed.Records.PublicTiles (cubeWeight)

variable {admitted : Admitted} {bundle : OracleBundle} {view : TableView admitted bundle}
    (placed : Placement view) (program : Memory.Bytecode.NativeConfiguration admitted)

/-- The original trace is sheet zero, with cycles indexed by the admitted trace exponent. -/
def trace (data : bundle.Data) : BitTable admitted :=
  fun cycle column => placed.witness data ⟨0, Nat.two_pow_pos _⟩
    (Fin.cast (congrArg (2 ^ ·) placed.trace.symm) cycle) column

/-- Decode the class table directly from the commitment, including the store increments. -/
def table (data : bundle.Data) (family : Family) :=
  placed.frame.decodeTable (placed.witness data) family

/-- The history uses exactly the rows that the outer and cycle batches read. -/
def rows (data : bundle.Data) :=
  (table placed data .load).live ++ (table placed data .store).live

/-- Trace word sources of the value identity, extended by zero past the trace. -/
def cycle (data : bundle.Data) (j : ℕ) : Straddle.LinkCycle :=
  if h : j < 2 ^ admitted.logT then
    let i : Fin (2 ^ admitted.logT) := ⟨j, h⟩
    let bits := trace placed data
    Straddle.linkCycleOf program.configuration
      (Constraints.Run.laneRow program.configuration bits admitted.widths program.pub i)
      (Constraints.Run.Epoch1.laneBase (rows placed data) bits admitted.widths program.pub i)
      (Protocol.laneParts bits admitted.widths i)
  else ⟨0, 0, 0, 0⟩

/-- Word zero occupies the low half. Both words come from RAM before this row's cycle. -/
def oldPair (data : bundle.Data) (family : Family) (rank : ℕ) : BitVec 128 :=
  let row := (table placed data family).row rank
  let scan := Constraints.Run.Epoch1.scanWord (trace placed data) admitted.widths
    (rows placed data) program.pub row.cycle
  scan (row.baseWord + 1) ++ scan row.baseWord

/-- The crossing-only providers read RamPre. A store's increment is on the committed
sheet, while a load has no increment. -/
def ram : Router.Slots.Virtual.RamSources bundle where
  old data provider lane rank :=
    if provider = (Ports.PortId.ofStraddle .load).familyIndex then
      Straddle.pairBits (oldPair placed program data .load rank) lane
    else if provider = (Ports.PortId.ofStraddle .store).familyIndex then
      Straddle.pairBits (oldPair placed program data .store rank) lane
    else fun _ => 0
  increment data provider lane rank :=
    if provider = (Ports.PortId.ofStraddle .store).familyIndex then
      Straddle.pairBits (((table placed data .store).row rank).delta.getD 0) lane
    else fun _ => 0

/-- Uniform trace and RAM sources. The public routing is a separate parameter. -/
def fixed (pointer : Family → ℕ → ℕ) : Sources bundle where
  pointer := pointer
  trace input source j :=
    match source with
    | .rdOut => Straddle.wordBits (Straddle.cycleValueWord .load (cycle placed program input j))
    | .rdPreValue => Straddle.wordBits (Straddle.cycleValueWord .store (cycle placed program input j))
    | _ => fun _ => 0
  ram := ram placed program

/-- Specialization for analysis at one commitment. The public verifier has no
access to this datum when choosing its routing. -/
def sources (data : bundle.Data) : Sources bundle :=
  fixed placed program fun family rank => ((table placed data family).row rank).cycle

/-- The witness for the actual value response at this commitment. -/
def witness (data : bundle.Data) (family : Family) :=
  placedSources placed (sources placed program data) data family

/-- The fixed routing is the only remaining condition on these sources. This
equivalence concerns a single commitment, including its inactive records. -/
theorem fixed_reads_iff (pointer : Family → ℕ → ℕ) (data : bundle.Data) (family : Family) :
    Straddle.ValueReads (table placed data family) 0 (cycle placed program data)
      (oldPair placed program data family)
      (placedSources placed (fixed placed program pointer) data family) ↔
    ∀ rank, pointer family rank = ((table placed data family).row rank).cycle := by
  refine ⟨fun h => h.pointer, fun h => ⟨h, ?_, ?_, ?_⟩⟩
  · intro rank _
    cases family <;> rfl
  · intro rank _
    cases family <;> rfl
  · rintro rfl rank _ i hi
    simp [placedSources, table, Spec.Epoch1.PlacedHeader.decodeTable,
      Spec.Epoch1.PlacedHeader.decodeRow, Straddle.Table.deltaColumn, Straddle.boolF,
      BitVec.getLsbD_ofFnLE, hi, -BitVec.getLsbD_eq_getElem]

/-- Every component reads the placed witness at this commitment. No one-hot,
value or key check is needed to identify these inputs. -/
theorem reads (data : bundle.Data) (family : Family) :
    Straddle.ValueReads (table placed data family) 0 (cycle placed program data)
      (oldPair placed program data family) (witness placed program data family) :=
  (fixed_reads_iff placed program
    (fun f g => ((table placed data f).row g).cycle) data family).2 (fun _ => rfl)

/-- No fixed registration can read two different cycle pointers at one rank,
even with arbitrary trace and RAM sources. -/
theorem incompatible (s : Sources bundle) (family : Family) (a b : bundle.Data) (rank : ℕ)
    (different : ((table placed a family).row rank).cycle ≠ ((table placed b family).row rank).cycle)
    (first : Straddle.ValueReads (table placed a family) 0 (cycle placed program a)
      (oldPair placed program a family) (placedSources placed s a family)) :
    ¬ Straddle.ValueReads (table placed b family) 0 (cycle placed program b)
      (oldPair placed program b family) (placedSources placed s b family) :=
  fun second => different ((first.pointer rank).symm.trans (second.pointer rank))

/-- This is the witness of the sampled gather, with its own pointer and RAM provider. -/
theorem registered_reads (data : bundle.Data) {family : Family}
    (sample : Sample placed.frame family) :
    let c := sample.gather (sources placed program data)
    Straddle.ValueReads (table placed data family) c.shape.deltaView
      (cycle placed program data) (oldPair placed program data family)
      (registeredWitness c data (witness placed program data family).committed) :=
  reads placed program data family

/-- The fourth response is the evaluation of the same unscaled tensor that the
reduction opens. Its weights are independent of the target field in the claim. -/
theorem store_tensor (s : Sources bundle) (data : bundle.Data)
    (point : Point placed.frame .store) (target : F128)
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) :
    let inc : Increment := ⟨cubeWeight (records point), theta point, target⟩
    honest placed s .store point data ⟨3, by decide⟩ =
      ∑ i, ∑ j, (tensor placed (Packet.deltaClaim (.ofPlaced placed.frame) inc)).weight i j *
        view.cells data i j := by
  intro inc
  rw [tensor_eval placed _ data binary]
  let w := placedSources placed s data .store
  have materialized : DeltaMaterialized (placedRows placed.frame (placed.bit data) .store)
      w.committed 0 := by
    intro g _ bit
    simp only [placedRows, BitVec.getLsbD_ofFnLE, dite_eq_left bit.isLt]
    rfl
  exact (deltaWeight_eq_deltaReads (placedRows placed.frame (placed.bit data) .store)
    (shape placed.frame .store) rfl w.committed (cubeWeight (records point)) (theta point)
    materialized).symm

/-- The no-M registration has exactly the layout and slot gathers of the
crossing-only native host. This holds for arbitrary public sources and every
pair of selections returned by the interaction. -/
theorem noM_slots {oracles : ConfiguredOracles admitted} {v : TableView admitted oracles.bundle}
    (p : Placement v) (absent : p.frame.placement.integer.isSome = false)
    (s : Sources oracles.bundle) (samples : Selections p.frame) :
    let native := Join.Registered.crossingOnly (logT := admitted.logT)
      (samples.load.entry s) (samples.store.entry s) (samples.load.kind s) (samples.store.kind s)
    registrationLayout (.ofPlaced p.frame) native.crossings ∧
      native.gathers = (register (noM (oracles := oracles) p absent) s samples).gathers :=
  ⟨layout (noM (oracles := oracles) p absent) s samples, rfl⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.Placed
