import BinaryJoltQed.Piop.Ports.Defs.Memory
import BinaryJoltQed.Piop.Ports.History
import BinaryJoltQed.Piop.Straddle.BitMap
import BinaryJoltQed.Protocol.Tables.Public

/-!
# The RAM history: strict-prefix identities

RAM before cycle $j$ is the initial RAM plus the writes of the cycles below $j$. It depends only
on those writes, so on the port records of strictly earlier cycles. A port's read before its own
cycle therefore never depends on its own increment or on any later record. In characteristic two
the bits of a word in the history are the initial bits plus the bits of the earlier writes,
which is the form the RAM value check evaluates.

## Main results

* `history_zero`, `history_succ`, `history_eq_prefix`, `eq_history`: the history and its
  characterization.
* `history_congr`, `portWrite_filter_lt`, `history_cycleWrite_filter`,
  `PortAccess.readBefore_filter`: the history before `j` reads only the records of cycles
  below `j`.
* `wordBits_history`, `wordBits_portWrite`: the history and the port writes as sums of bits.
* `ramHistory_history`: the epoch-5 RAM history of epoch-5 records is this history.
* `history_cycleWrite_protected`: protected words keep their initial value.
-/

namespace BinaryJoltQed.Piop.Ports.Epoch1

open scoped BigOperators
open Rv64i (Word)
open Straddle (wordBits)

/-- Before cycle 0 the history is the initial RAM. -/
theorem history_zero (initial : Ram) (write : ℕ → Ram) : history initial write 0 = initial :=
  rfl

/-- Before cycle `j + 1` the history adds the writes of cycle `j`. -/
theorem history_succ (initial : Ram) (write : ℕ → Ram) (j k : ℕ) :
    history initial write (j + 1) k = history initial write j k ^^^ write j k :=
  rfl

/-- **The history is the initial RAM plus the earlier writes.**
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem history_eq_prefix (initial : Ram) (write : ℕ → Ram) (j k : ℕ) :
    history initial write j k = initial k ^^^ prefixWrite write j k := by
  induction j with
  | zero => simp [history_zero, prefixWrite]
  | succ j ih =>
    rw [history_succ, ih, BitVec.xor_assoc]
    simp only [prefixWrite, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

/-- **The history is the unique RAM sequence** that starts at `initial` and adds the writes of
each cycle. -/
theorem eq_history (initial : Ram) (write : ℕ → Ram) (ram : ℕ → Ram) (start : ram 0 = initial)
    (step : ∀ j k, ram (j + 1) k = ram j k ^^^ write j k) : ram = history initial write := by
  funext j
  induction j with
  | zero => exact start
  | succ j ih =>
    funext k
    rw [step, ih, history_succ]

/-- The history before `j` depends only on the writes of the cycles below `j`. -/
theorem history_congr (initial : Ram) (write write' : ℕ → Ram) (j : ℕ)
    (agree : ∀ l < j, ∀ k, write l k = write' l k) :
    history initial write j = history initial write' j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    funext k
    rw [history_succ, history_succ, ih (fun l hl => agree l (Nat.lt_succ_of_lt hl)),
      agree j (Nat.lt_succ_self j) k]

/-- Keeping only the records of cycles below `j` keeps the port writes of those cycles and drops
the others. -/
theorem portWrite_filter_lt (records : List CommittedRecord) (j l k : ℕ) :
    portWrite (records.filter fun record => record.cycle < j) l k =
      if l < j then portWrite records l k else 0 := by
  unfold portWrite
  rw [List.filter_filter]
  split
  · rename_i h
    congr 1
    apply List.filter_congr
    intro record _
    by_cases heq : record.cycle = l <;> simp [heq, h]
  · rename_i h
    rw [List.filter_eq_nil_iff.mpr]
    · rfl
    intro record _
    by_cases heq : record.cycle = l <;> simp [heq, h]

/-- **The strict-prefix identity**: RAM before cycle `j` is the same when only the records of
cycles below `j` are kept. No record of cycle `j` or later enters it.
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
theorem history_cycleWrite_filter (initial : Ram) (native : ℕ → Ram)
    (records : List CommittedRecord) (j : ℕ) :
    history initial (cycleWrite native records) j =
      history initial (cycleWrite native (records.filter fun record => record.cycle < j)) j := by
  apply history_congr
  intro l hl k
  rw [cycleWrite, cycleWrite, portWrite_filter_lt, ite_eq_left hl]

/-- **A port reads only earlier records**: the word a port of a record at `cycle` reads is the
same when only the records of cycles below `cycle` are kept. In particular it does not depend
on the port's own increment.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
theorem _root_.BinaryJoltQed.Piop.Ports.PortAccess.readBefore_filter (initial : Ram)
    (native : ℕ → Ram) (records : List CommittedRecord) (cycle : ℕ) (access : PortAccess)
    (lane : ℕ) :
    access.readBefore (history initial (cycleWrite native records)) cycle lane =
      access.readBefore
        (history initial
          (cycleWrite native (records.filter fun record => record.cycle < cycle)))
        cycle lane := by
  exact congrFun (history_cycleWrite_filter initial native records cycle) (access.base + lane)

section Bits

variable {F : Type} [CommRing F] [CharP F 2]

private theorem wordBits_xor (a b : Word) (z : ℕ) :
    (wordBits (a ^^^ b) z : F) = wordBits a z + wordBits b z := by
  unfold wordBits
  rw [BitVec.getLsbD_xor]
  exact Protocol.Tables.ofBool_xor (R := F) (a.getLsbD z) (b.getLsbD z)

/-- **The bits of the history are sums**: in characteristic two, bit `z` of RAM word `k` before
cycle `j` is the initial bit plus the bits of the writes of the cycles below `j`.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` -/
theorem wordBits_history (initial : Ram) (write : ℕ → Ram) (j k z : ℕ) :
    (wordBits (history initial write j k) z : F) =
      wordBits (initial k) z + ∑ l ∈ Finset.range j, wordBits (write l k) z := by
  induction j with
  | zero => simp [history_zero]
  | succ j ih =>
    rw [history_succ, wordBits_xor, ih, Finset.sum_range_succ, add_assoc]

/-- In characteristic two, bit `z` of a port write is the sum of that bit of the addressed
increments of the records naming the cycle.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem wordBits_portWrite (records : List CommittedRecord) (cycle k z : ℕ) :
    (wordBits (portWrite records cycle k) z : F) =
      ((records.filter fun record => record.cycle = cycle).map fun record =>
        (wordBits (record.writeAt k) z : F)).sum := by
  unfold portWrite
  generalize (records.filter fun record => record.cycle = cycle) = writes
  induction writes using List.reverseRecOn with
  | nil => simp [wordBits, Straddle.boolF]
  | append_singleton writes record ih =>
    rw [List.foldl_append, List.foldl_cons, List.foldl_nil, wordBits_xor, ih,
      List.map_append, List.sum_append, List.map_singleton, List.sum_singleton]

end Bits

/-- **The epoch-5 RAM history is the epoch-1 history** of the committed parts of the records:
`Ports.RamHistory` holds for the history of the native and port writes.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem ramHistory_history (initial : Ram) (native : ℕ → Ram) (records : List PortRecord) :
    RamHistory initial native records
      (history initial (cycleWrite native (records.map CommittedRecord.ofPort))) := by
  refine ⟨rfl, ?_⟩
  intro j k
  rw [history_succ, cycleWrite, BitVec.xor_assoc, portWrite, List.filter_map, List.foldl_map]
  rfl

/-- **Protected words keep their initial value**: when no native write and no aggregate port
write changes a protected word, the history leaves it at its initial value.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
theorem history_cycleWrite_protected (isProtected : ℕ → Prop) (initial : Ram)
    (native : ℕ → Ram) (records : List CommittedRecord)
    (nativeKeeps : ∀ j k, isProtected k → native j k = 0)
    (portsKeep : PortsKeepProtected isProtected records) (j k : ℕ) (hk : isProtected k) :
    history initial (cycleWrite native records) j k = initial k := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [history_succ, ih, cycleWrite, nativeKeeps j k hk, portsKeep j k hk]
    exact BitVec.xor_zero (x := initial k)

end BinaryJoltQed.Piop.Ports.Epoch1
