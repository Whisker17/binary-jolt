import BinaryJoltQed.Tests.Exec.Fetched
import BinaryJoltQed.Exec.Defs.States
import BinaryJoltQed.Run.State

/-!
# The register and RAM scan on Rust's runs

The fifteen standard runs of `fixtures/runs/`, read as executable inputs as in `Tests/Exec/Fetched.lean`
(the committed rows are the run's trace table), with the admitted initial RAM $M_0$
(`Admitted.initialRam`). The ground truth is the machine of `Machine.lean`: `Rv64i.step` runs
the program that `Run.programOf` decodes from the admitted public rows, from
`Run.initialState`, in the RAM window of the admitted lowest address. The scan reads only the
committed increments and the fetched masks, never an instruction. One fixture check asserts on
each run that before every cycle the scan's registers and RAM words are the machine's; that every
cycle's reads are the machine's, where the RAM read is RAM word 0 on a cycle without a load or
store, as in Rust's replay (`crates/binary-jolt-prover/src/plane/replay.rs::ReplayCycle::ram_index`,
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayContext::build_row`); that every cycle's
next PC is the machine's; and that so is the final RAM. At log_T 6 it also asserts that the state
openings at Boolean points give the bits of these words, and that points of the wrong length and
other ids open to `none`.

In detail, for each run:

* before every cycle, the scan's 32 registers are the machine's (register 0 reads zero) and its
  $2^a$ RAM words are the machine's; after the last cycle, so is the scan's final RAM;
* at every cycle, the scan's reads are the machine's: `rs1`, `rs2` and `rdPre` are the
  registers that `Rv64i.rowOf` of the fetched instruction names, and `ramRead` is the word that
  `Window.locate` gives for a load or store and RAM word 0 on every other cycle, which Rust reads
  there (`replay.rs::ReplayCycle::ram_index`);
* `nextPcs` at every cycle is the machine's PC after that cycle, and at the last cycle the
  header's final PC;
* at log_T 6, `openStates` at Boolean points gives the bits of these words. The read and next-PC
  word tables are checked at (bit, cycle) at the first and last cycle, the first cycle whose
  `rs1` and `rs2` values differ and the first load or store, at bits 0, 1, 2, 31 and 63 and every
  bit set in one of the cycle's words, its RAM read included. `registersVal` (every register)
  and `ramVal` (every word) are checked at the first and last cycle at which the machine's
  registers, or RAM, change, at bit 0 and the bits that change there: a prefix that also counted
  the cycle's own write would differ there. `ramFinal` is checked at every word and every bit
  set in the final RAM;
* at log_T 6, a point of the wrong length opens to `none`, and so does `.pc`, an id outside the
  state tables, at the point length of the word tables.

The openings are checked at log_T 6 only: one opening of a table with cycle coordinates costs a
pass over the $T$ cycles, and `Exec.openStates_eq` proves them for every run. `ramFinal` reads
only the scan's final RAM, and is checked at the same runs as the others.
-/

namespace BinaryJoltQed.Tests.Exec.States

open Lean BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Protocol BinaryJoltQed.Rv64i
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.Fetched

/-- The run's inputs with the admitted initial RAM. -/
def inputs (r : Run) : Inputs Verifier.Transcript.F128 :=
  { r.inp with pub := { r.inp.pub with
      initialRam := Array.ofFn fun k : Fin (2 ^ r.adm.logKRam) =>
        UInt64.ofBitVec (r.adm.initialRam k) } }

/-- The machine before one cycle: its PC, the 32 architectural register values, the RAM words,
and what the cycle's instruction reads. -/
structure Snapshot where
  /-- The PC. -/
  pc : Word
  /-- `State.read` of each register. -/
  regs : Array Word
  /-- The RAM words. -/
  ram : Array Word
  /-- The registers that `rowOf` of the fetched instruction names as `rs1`, `rs2` and `rd`. -/
  rs1 : Nat
  rs2 : Nat
  rd : Nat
  /-- The RAM word of a load or store, `none` on other cycles. -/
  access : Option Nat
  deriving Inhabited

/-- The RAM word that a load or store at `σ` accesses, by `Window.locate`. -/
def accessOf {K : Nat} (w : Window K) (σ : Rv64i.State K) : Instr → Option Nat
  | .load op _ rs1 imm => (w.locate (σ.read rs1 + sext imm) op.width).map (·.1.val)
  | .store op _ rs1 imm => (w.locate (σ.read rs1 + sext imm) op.width).map (·.1.val)
  | _ => none

/-- The machine's snapshots before each of the $T$ cycles, and its state after the last cycle
as a final snapshot. The registers and RAM are read into arrays after each step, so that no
read walks a chain of earlier writes. -/
def machine (r : Run) : Except String (Array Snapshot) := do
  let adm := r.adm
  let w := Run.windowOf adm.logKRam adm.lowestAddress.toBitVec adm.ramAligned adm.ramFits
  let prog := Run.programOf adm.pub adm.lowestAddress.toBitVec
  let snap (σ : Rv64i.State (2 ^ adm.logKRam)) (i : Option Instr) : Snapshot :=
    let row := i.map (Rv64i.rowOf adm.lowestAddress.toBitVec σ.pc)
    { pc := σ.pc, regs := Array.ofFn (n := 32) fun k => σ.read (BitVec.ofNat 5 k.val),
      ram := Array.ofFn σ.ram,
      rs1 := (row.map (·.rs1.toNat)).getD 0, rs2 := (row.map (·.rs2.toNat)).getD 0,
      rd := (row.map (·.rd.toNat)).getD 0, access := i.bind (accessOf w σ) }
  let mut σ := Run.initialState adm.pub
  let mut out := #[]
  for j in List.range (2 ^ r.logT) do
    let some i := prog σ.pc | throw s!"{r.name}: the machine fetches nothing at cycle {j}"
    let s := snap σ (some i)
    out := out.push s
    let some σ' := Rv64i.step prog w σ | throw s!"{r.name}: the machine stops at cycle {j}"
    let regs := Array.ofFn (n := 32) fun k => σ'.regs (BitVec.ofNat 5 k.val)
    let ram := Array.ofFn σ'.ram
    σ := { σ' with regs := fun k => regs.getD k.toNat 0, ram := fun k => ram.getD k.val 0 }
  pure (out.push (snap σ none))

/-- The scan's states and reads at every cycle are the machine's, and so is its final RAM. -/
def checkScan (r : Run) (ms : Array Snapshot) : Except String Unit := do
  let inp := inputs r
  let sc := scan inp
  let next := nextPcs inp
  let mut st := Exec.initialState inp
  for j in List.range (2 ^ r.logT) do
    let m := ms[j]!
    for k in List.range 32 do
      unless st.regs[k]!.toBitVec = m.regs[k]! do
        throw s!"{r.name}: register {k} before cycle {j} differs from the machine's"
    unless st.ram.map (·.toBitVec) = m.ram do
      throw s!"{r.name}: the RAM before cycle {j} differs from the machine's"
    let rd := sc.1[j]!
    unless rd.rs1.toBitVec = m.regs[m.rs1]! ∧ rd.rs2.toBitVec = m.regs[m.rs2]! ∧
        rd.rdPre.toBitVec = m.regs[m.rd]! do
      throw s!"{r.name}: the register reads of cycle {j} differ from the machine's"
    unless rd.ramRead.toBitVec = m.ram[m.access.getD 0]! do
      throw s!"{r.name}: the RAM read of cycle {j} differs from the machine's"
    unless next[j]!.toBitVec = ms[j + 1]!.pc do
      throw s!"{r.name}: the next PC of cycle {j} differs from the machine's"
    st := (step inp st j).2
  unless next[2 ^ r.logT - 1]! = r.adm.finalPc do
    throw s!"{r.name}: the next PC of the last cycle is not the final PC"
  unless sc.2.ram.map (·.toBitVec) = ms[2 ^ r.logT]!.ram do
    throw s!"{r.name}: the final RAM differs from the machine's"

/-- Bits 0, 1, 2, 31 and 63 and every bit set in one of `xs`. -/
def bitsOf (xs : List Word) : List Nat :=
  ([0, 1, 2, 31, 63] ++ (List.range 64).filter fun i => xs.any (·.getLsbD i)).eraseDups

/-- The first and the last cycle at which `f` of the machine changes, with the bits that change
there; cycle 1 and bit 0 if it never changes. A table that also counted cycle `j`'s own write
($\ell\le j$ for $\ell<j$) differs at these points. -/
def changes (ms : Array Snapshot) (logT : Nat) (f : Snapshot → Array Word) :
    List (Nat × List Nat) :=
  let cs := (List.range (2 ^ logT)).filter fun j => f ms[j]! != f ms[j + 1]!
  let at_ (j : Nat) : Nat × List Nat :=
    let (a, b) := (f ms[j]!, f ms[j + 1]!)
    (j, ([0] ++ (List.range 64).filter fun i =>
      (List.range a.size).any fun k => a[k]!.getLsbD i != b[k]!.getLsbD i).eraseDups)
  match cs.head?, cs.getLast? with
  | some j₀, some j₁ => if j₀ = j₁ then [at_ j₀] else [at_ j₀, at_ j₁]
  | _, _ => [(1, [0])]

/-- `openStates` at Boolean points gives the bits of the machine's words. -/
def checkOpenings (r : Run) (ms : Array Snapshot) : Except String Unit := do
  let inp := inputs r
  let sc := scan inp
  let a := inp.widths.logKRam
  let logT := r.logT
  let op (v : VirtualPolynomial) (u : Array Verifier.Transcript.F128) := openStates inp sc v u
  let bit (x : Word) (i : Nat) := some (ofBit (x.getLsbD i))
  let reads (m : Snapshot) := [m.regs[m.rs1]!, m.regs[m.rs2]!, m.regs[m.rd]!]
  let differ := (List.range (2 ^ logT)).find? fun j =>
    ms[j]!.regs[ms[j]!.rs1]! != ms[j]!.regs[ms[j]!.rs2]!
  let access := (List.range (2 ^ logT)).find? fun j => ms[j]!.access.isSome
  let cycles : List Nat := ([0, 2 ^ logT - 1] ++ differ.toList ++ access.toList).eraseDups
  for j in cycles do
    let m := ms[j]!
    let ram := [m.ram[m.access.getD 0]!]
    for i in bitsOf (reads m ++ [ms[j + 1]!.pc] ++ ram) do
      let u := boolPoint 6 i ++ boolPoint logT j
      for (name, v, x) in [("rs1Value", VirtualPolynomial.rs1Value, m.regs[m.rs1]!),
          ("rs2Value", .rs2Value, m.regs[m.rs2]!), ("rdPreValue", .rdPreValue, m.regs[m.rd]!),
          ("nextPC", .nextPC, ms[j + 1]!.pc)] do
        unless op v u = bit x i do
          throw s!"{r.name}: {name} at bit {i} of cycle {j} differs from the machine's"
      for x in ram do
        unless op .ramReadValue u = bit x i do
          throw s!"{r.name}: ramReadValue at bit {i} of cycle {j} differs from the machine's"
  for (j, bits) in changes ms logT (·.regs) do
    for i in bits do
      for k in List.range 32 do
        unless op .registersVal (boolPoint 5 k ++ boolPoint 6 i ++ boolPoint logT j) =
            bit ms[j]!.regs[k]! i do
          throw s!"{r.name}: registersVal at register {k}, bit {i}, cycle {j} differs"
  for (j, bits) in changes ms logT (·.ram) do
    for i in bits do
      for k in List.range (2 ^ a) do
        unless op .ramVal (boolPoint a k ++ boolPoint 6 i ++ boolPoint logT j) =
            bit ms[j]!.ram[k]! i do
          throw s!"{r.name}: ramVal at word {k}, bit {i}, cycle {j} differs"
  let final := ms[2 ^ logT]!
  for i in bitsOf final.ram.toList do
    for k in List.range (2 ^ a) do
      unless op .ramFinal (boolPoint a k ++ boolPoint 6 i) = bit final.ram[k]! i do
        throw s!"{r.name}: ramFinal at word {k}, bit {i} differs from the machine's"
  let u := boolPoint 6 0 ++ boolPoint logT 0
  unless op .rs1Value (boolPoint logT 0) = none ∧ op .registersVal u = none ∧
      op .ramVal u = none ∧ op .ramFinal u = none ∧ op .pc u = none do
    throw s!"{r.name}: a point of the wrong length or an id outside the state tables opens"

/-- All checks on every run, with the cases checked. -/
def check : Except String Unit := do
  let mut checked := []
  for r in ← runs do
    let ms ← machine r
    checkScan r ms
    if r.logT = 6 then checkOpenings r ms
    checked := checked ++ [(r.name.splitOn " " |>.head!, r.logT)]
  checkCases "states" checked

-- keep: (c) the scan of Rust's trace increments reproduces, cycle by cycle, the registers, RAM,
-- reads and next PCs of the machine running the decoded program, and so do the state openings
#eval fixtureCheck check

end BinaryJoltQed.Tests.Exec.States
