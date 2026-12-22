import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Plan
import BinaryJoltQed.Piop.Ports.Proofs.History
import BinaryJoltQed.Piop.Ports.Proofs.VirtualRead

/-!
# The epoch-1 virtual read from committed records

This file states the read reduction of epoch 1 against the endpoints that Rust registers. The
endpoints of a family sum to its memory part, a read of the words before the records' cycles,
plus its increment part, the `RamPost` weights on the committed increments. A crossing family
registers only `RamPre` endpoints, so its increment part is zero and it adds no scalar exit to
the read batch. The memory parts of the virtual readers sum to $c_{\rm mem}$, which the read
batch reduces through one fold: with the port tables of `recordHooks` and the RAM history of the
native and port writes, the virtual-read claim of the batch holds. A write-address opening
regroups into the increment sum that `reduce.ports` checks.

## Main results

* `endpointSum_eq`: the endpoints of a family are its memory part plus its increment part.
* `incrementPart_eq_zero_of_pre`, `incrementPart_crossingReads`,
  `endpointSum_crossingReads`: a family without `RamPost` endpoint, such as a crossing, has no
  increment part.
* `memoryPart_eq_table`: the memory part regrouped by cycle and word.
* `portWrites_recordHooks`, `portRamVal_recordHooks`, `portRamVal_history`: the RAM history of
  the read batch is the history of the native and port writes.
* `virtualReadsHold_recordHooks`: the virtual-read claim from the true $c_{\rm mem}$.
* `writeOpening_eq_incrementSum`: a write-address opening is the increment sum of its records.
-/

namespace BinaryJoltQed.Piop.Memory.Read.Epoch1

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open Ports (Ram)
open Ports.Epoch1 (CommittedRecord readSum incrementSum portWrite prefixWrite history
  cycleWrite IncrementsWritten)
open Straddle (wordBits)

/-! ## Endpoints -/

private theorem wordBits_xor (two : ∀ x : F128, x + x = 0) (a b : BitVec 64) (z : ℕ) :
    (wordBits (a ^^^ b) z : F128) = wordBits a z + wordBits b z := by
  simp only [wordBits, BitVec.getLsbD_xor]
  cases a.getLsbD z <;> cases b.getLsbD z <;> simp [Straddle.boolF, two]

/-- **The endpoints of a family split** into its memory part and its increment part: in
characteristic two the word after a record's cycle is the word before plus the port's increment,
so a `RamPost` weight reaches both the old word and the increment, and a `RamPre` weight only the
old word.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes`,
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
theorem endpointSum_eq (two : ∀ x : F128, x + x = 0) (ram : ℕ → Ram) (p : Fin 6 → F128)
    (family : FamilyReads) :
    family.endpointSum ram p = family.memoryPart ram p + family.incrementPart p := by
  obtain ⟨records, endpoints⟩ := family
  induction endpoints with
  | nil =>
    simp [FamilyReads.endpointSum, FamilyReads.memoryPart, FamilyReads.incrementPart,
      FamilyReads.memoryWeight, FamilyReads.incrementWeight, laneWeights, readSum, incrementSum,
      Ports.Epoch1.laneSum]
  | cons endpoint rest ih =>
    simp only [FamilyReads.endpointSum, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    obtain ⟨source, weight⟩ := endpoint
    cases source <;>
      simp [Endpoint.value, FamilyReads.memoryPart, FamilyReads.incrementPart,
        FamilyReads.memoryWeight, FamilyReads.incrementWeight, laneWeights, readSum,
        Ports.Epoch1.afterSum, incrementSum, Ports.Epoch1.laneSum, Ports.PortAccess.readAfter,
        wordBits_xor two, add_mul, mul_add, Finset.sum_add_distrib] <;> ac_rfl

/-- **A family without `RamPost` endpoint has no increment part.** -/
theorem incrementPart_eq_zero_of_pre (p : Fin 6 → F128) (family : FamilyReads)
    (pre : ∀ endpoint ∈ family.endpoints, endpoint.source = RamSource.pre) :
    family.incrementPart p = 0 := by
  have hpost : family.endpoints.filter (fun endpoint => endpoint.source == RamSource.post) = [] :=
    List.filter_eq_nil_iff.mpr fun endpoint hmem => by simp [pre endpoint hmem]
  simp [FamilyReads.incrementPart, FamilyReads.incrementWeight, hpost, laneWeights, incrementSum,
    Ports.Epoch1.laneSum]

/-- **A crossing has no increment part**: both of its endpoints read the word before the cycle,
so the read batch receives no scalar store exit from it.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem incrementPart_crossingReads (p : Fin 6 → F128) (records : List CommittedRecord)
    (low high : ℕ → F128) : (crossingReads records low high).incrementPart p = 0 :=
  incrementPart_eq_zero_of_pre p _ (by simp [crossingReads])

/-- **The endpoints of a crossing are its memory part**: the read of lane 0 under `low` and the
read of lane 1 under `high` sum to the read under their summed lane weight. -/
theorem endpointSum_crossingReads (ram : ℕ → Ram) (p : Fin 6 → F128)
    (records : List CommittedRecord) (low high : ℕ → F128) :
    (crossingReads records low high).endpointSum ram p =
      (crossingReads records low high).memoryPart ram p := by
  rw [endpointSum_eq CharTwo.add_self_eq_zero, incrementPart_crossingReads, add_zero]

/-- **The memory part by cycle and word**: when every record names a cycle below `T` and every
port lies in a RAM of `K` words, the memory part of a family is its read-address share against
the bits of RAM before each cycle at the bit point $p$.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem memoryPart_eq_table (ram : ℕ → Ram) (p : Fin 6 → F128) (family : FamilyReads)
    (T K : ℕ) (cycles : ∀ record ∈ family.records, record.cycle < T)
    (inRam : ∀ record ∈ family.records, record.InRam K) :
    family.memoryPart ram p =
      ∑ j ∈ Finset.range T, ∑ k ∈ Finset.range K,
        readShare family.records family.memoryWeight k j *
          ∑ z ∈ Finset.range 64, pointWeight p z * wordBits (ram j k) z := by
  rw [FamilyReads.memoryPart, Ports.Epoch1.readSum_eq_table ram _ _ T K cycles inRam]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [← mul_assoc]
  simp only [Ports.Epoch1.readAddress, readShare, laneWeights, Finset.sum_mul, ite_mul, zero_mul]

/-! ## The RAM history of the read batch -/

variable {config : ReadConfig} {oracle : OracleBundle}

private theorem charP_of_two (two : ∀ x : F128, x + x = 0) : CharP F128 2 :=
  (CharP.charP_iff_prime_eq_zero Nat.prime_two).mpr (by rw [Nat.cast_two, ← one_add_one_eq_two, two])

private theorem writeBits_flatten (two : ∀ x : F128, x + x = 0)
    (families : List (List CommittedRecord)) (k z j : ℕ) :
    writeBits families.flatten k z j = (families.map fun rs => writeBits rs k z j).sum := by
  have : CharP F128 2 := charP_of_two two
  induction families with
  | nil => simp [writeBits, Ports.Epoch1.wordBits_portWrite]
  | cons rs rest ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    simp [writeBits, Ports.Epoch1.wordBits_portWrite, List.filter_append]

/-- **The port writes of committed records** at a word, bit and cycle are, in characteristic
two, the bits of the port write of all writers' records.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem portWrites_recordHooks (two : ∀ x : F128, x + x = 0) (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord)
    (data : oracle.Data) (k : Fin (2 ^ config.logKRam)) (bit : Fin 64)
    (cycle : Fin (2 ^ config.logT)) :
    portWrites config (recordHooks plan reads writes) data k bit cycle =
      wordBits (portWrite (allWrites writes data) cycle.val k.val) bit.val := by
  change (∑ writer, writeBits (writes writer data) k.val bit.val cycle.val) =
    writeBits (allWrites writes data) k.val bit.val cycle.val
  rw [allWrites, writeBits_flatten two, List.map_ofFn, List.sum_ofFn]
  rfl

private theorem wordBits_prefixWrite (two : ∀ x : F128, x + x = 0) (write : ℕ → Ram)
    (j k z : ℕ) :
    (wordBits (prefixWrite write j k) z : F128) =
      ∑ l ∈ Finset.range j, wordBits (write l k) z := by
  induction j with
  | zero => simp [prefixWrite, wordBits, Straddle.boolF]
  | succ j ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp only [prefixWrite, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      wordBits_xor two]

/-- **The RAM history of the read batch with committed records**: the native history plus the
bits of the port writes of the cycles before `cycle`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem portRamVal_recordHooks (two : ∀ x : F128, x + x = 0) (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord)
    (bits : ReadBits config) (data : oracle.Data) (k : Fin (2 ^ config.logKRam))
    (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) :
    portRamVal config (recordHooks plan reads writes) bits data k bit cycle =
      Tables.ramVal config.widths (readFieldTable bits) config.pub k bit cycle +
        wordBits (prefixWrite (portWrite (allWrites writes data)) cycle.val k.val) bit.val := by
  rw [portRamVal, wordBits_prefixWrite two]
  simp only [portWrites_recordHooks two]
  rw [Exec.sum_lt_eq_range
    (fun j => (wordBits (portWrite (allWrites writes data) j k.val) bit.val : F128)) cycle]

/-- **The RAM history of the read batch is the word history**: when the native table is the
history of `initial` under the native writes `native`, the table with the committed port writes
is the history under the native and port writes of every cycle.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem portRamVal_history (two : ∀ x : F128, x + x = 0) (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord)
    (bits : ReadBits config) (data : oracle.Data) (initial : Ram) (native : ℕ → Ram)
    (nativeHistory : ∀ (k : Fin (2 ^ config.logKRam)) (bit : Fin 64)
      (cycle : Fin (2 ^ config.logT)),
      Tables.ramVal config.widths (readFieldTable bits) config.pub k bit cycle =
        wordBits (history initial native cycle.val k.val) bit.val)
    (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) :
    portRamVal config (recordHooks plan reads writes) bits data k bit cycle =
      wordBits (history initial (cycleWrite native (allWrites writes data)) cycle.val k.val)
        bit.val := by
  rw [portRamVal_recordHooks two, nativeHistory, wordBits_prefixWrite two,
    Ports.Epoch1.wordBits_history, Ports.Epoch1.wordBits_history]
  simp only [cycleWrite, wordBits_xor two, Finset.sum_add_distrib, add_assoc]

/-! ## The virtual-read claim -/

private theorem pointWeight_val {n : ℕ} (x : Fin n → F128) (i : Fin (2 ^ n)) :
    pointWeight x i.val = Protocol.eq x (Protocol.bits i) := by
  rw [pointWeight, dite_eq_left i.isLt]

/-- **The virtual-read claim holds for the true $c_{\rm mem}$.** Let `ram` be the RAM history
that the read batch opens (`portRamVal`), every reader record name a cycle of the trace and lie
in RAM, and $c_{\rm mem}$ be the memory parts of the readers. Then the configured virtual-read
claim holds for the port tables of the records. Together with
`foldedReadsHold_iff_virtualReadsHold` this is the read reduction of epoch 1: one fold tests
$c_{\rm mem}$ against the read-address shares and the RAM history.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory` -/
theorem virtualReadsHold_recordHooks (plan : ReadPlan)
    (reads : Fin (accessorCount plan.toPortPlan) → oracle.Data → FamilyReads)
    (writes : Fin (writerCount plan.toPortPlan) → oracle.Data → List CommittedRecord)
    (bits : ReadBits config) (data : oracle.Data) (ram : ℕ → Ram) (p : Fin 6 → F128)
    (opened : ∀ (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)),
      portRamVal config (recordHooks plan reads writes) bits data k bit cycle =
        wordBits (ram cycle.val k.val) bit.val)
    (cycles : ∀ reader, ∀ record ∈ (reads reader data).records, record.cycle < 2 ^ config.logT)
    (inRam : ∀ reader, ∀ record ∈ (reads reader data).records,
      record.InRam (2 ^ config.logKRam))
    (memory : Fin (memoryReads plan.toPortPlan) → F128)
    (target : ∀ index, memory index =
      virtualTarget ram p (List.ofFn fun reader => reads reader data)) :
    VirtualReadsHold config (recordHooks plan reads writes) bits data p memory := by
  intro index
  rw [target, virtualTarget, List.map_ofFn, List.sum_ofFn]
  refine Finset.sum_congr rfl fun reader _ => ?_
  rw [ite_eq_left (accessor_readsVirtually plan reader)]
  change (reads reader data).memoryPart ram p = _
  rw [memoryPart_eq_table ram p _ _ _ (cycles reader) (inRam reader), Finset.sum_comm]
  simp only [Finset.sum_range, pointWeight_val, mleAt, opened]
  rfl

/-! ## Write-address openings -/

/-- **A write-address opening is an increment sum**: when only written ports carry increments,
every record names a cycle of the trace and every port lies in RAM, the multilinear extension of
`writeBits` at $(a_{\rm ram}, p, r)$ is the increment sum of the records under the factored
weight `writeWeights`. This is the opening $\mathrm{WA}_P$ that the read batch sends at $r_4$ and
the value batch at $r_5$, and the claim that `reduce.ports` checks.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem writeOpening_eq_incrementSum (two : ∀ x : F128, x + x = 0) {a t : ℕ}
    (records : List CommittedRecord) (aRam : Fin a → F128) (p : Fin 6 → F128)
    (r : Fin t → F128) (written : IncrementsWritten records)
    (cycles : ∀ record ∈ records, record.cycle < 2 ^ t)
    (inRam : ∀ record ∈ records, record.InRam (2 ^ a)) :
    threePartValue aRam p r (fun k z j => writeBits records k.val z.val j.val) =
      incrementSum records (writeWeights records aRam p r) := by
  have : CharP F128 2 := charP_of_two two
  have factors : ∀ (g : Fin records.length) (port : Fin records[g].accesses.length)
      (lane z : ℕ), writeWeights records aRam p r g port lane z =
        pointWeight r records[g].cycle *
          pointWeight aRam (records[g].accesses[port].base + lane) * pointWeight p z := by
    intro g port lane z
    simp [writeWeights]
  rw [Ports.Epoch1.incrementSum_eq_table records _ _ _ _ _ _ factors written cycles inRam,
    threePartValue, Exec.sum_comm3]
  simp only [Finset.sum_range, pointWeight_val, Finset.mul_sum, writeBits]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ =>
    Finset.sum_congr rfl fun z _ => ?_
  ac_rfl

end BinaryJoltQed.Piop.Memory.Read.Epoch1
