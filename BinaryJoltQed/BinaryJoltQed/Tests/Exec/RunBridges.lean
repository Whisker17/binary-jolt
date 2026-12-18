import BinaryJoltQed.Tests.Exec.States
import BinaryJoltQed.Exec.Defs.RunBridges
import BinaryJoltQed.Run.Extract

/-!
# The run bridges on Rust's runs

The fifteen standard runs of `fixtures/runs/`, read as executable inputs with the admitted initial RAM as
in `Tests/Exec/States.lean`. The machine is `Rv64i.step` on the program that `Run.programOf`
decodes from the admitted public rows, from `Run.initialState`, in the window of the admitted
lowest address. One fixture check asserts on each run that Rust's committed bytes, the trace
table of the opening as `write_canonical` writes it
(`crates/binary-jolt-prover/src/commitment/transparent.rs::write_canonical`), are
`Committed.ofTable` of `Run.honestTable` of the machine's run, with every row read through
`honestTable_restart` from the machine state before its cycle. At log_T 6 it also asserts that
before every cycle and after the last, the scan's nonzero registers and RAM words are those of
`Run.extract` of the committed table, and that before every cycle its register 0 is zero.

In detail, for each run:

* Rust's committed bytes, the trace table of the opening as `write_canonical` writes it
  (`crates/binary-jolt-prover/src/commitment/transparent.rs::write_canonical`), are
  `Committed.ofTable` of the honest table of the machine's run: the premise `hc` of
  `Exec.stateBefore_honest` and `Exec.scan_honestTable` holds on every run.
  Entry $(j,c)$ of `Run.honestTable` is `Run.honestRow` at cycle 0 from the state before cycle
  $j$ (`Exec.honestTable_restart`), and `rowFrom` is that row (the `example` below). The states
  come from one `Rv64i.step` per cycle (`Exec.run_succ_bind`), and `flatten` does not change a
  state (the `example` below), so every entry of `Run.honestTable` is checked. Evaluating
  `Run.honestTable` directly reruns the first $j$ cycles for each entry, about 45 s per run at
  log_T 6. `Tests/Exec/States.lean` checks the theorems' conclusions on the same runs: the
  machine's registers and RAM before each of the $T$ cycles, and its final RAM. The registers
  after the last cycle, which `Exec.stateBefore_honest` also states, are compared by no test;
* at log_T 6, before every cycle and after the last, every nonzero register and every RAM word
  of the scan is that of `Run.extract` of Rust's committed table (`Committed.toBits` over
  $\mathbb{F}_{2^{128}}$), the conclusion of `Exec.stateBefore_eq_extract`, and before every
  cycle the scan's register 0 is zero (`Exec.stateBefore_regZero`). `Run.extract` at $j$ is
  `Run.stateAt`, which applies `Run.cycleState` $j$ times; the test applies it once per cycle and
  reads the registers and RAM into arrays after each cycle. One cycle of `Run.cycleState` costs
  about 140 ms in the interpreter, so log_T 8 and 10 would cost minutes.
-/

namespace BinaryJoltQed.Tests.Exec.RunBridges

open Lean BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Protocol BinaryJoltQed.Rv64i
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.Fetched

/-- The RAM window of the admitted lowest address. Cost: $O(1)$. -/
def window (r : Run) : Window (2 ^ r.adm.logKRam) :=
  Run.windowOf r.adm.logKRam r.adm.lowestAddress.toBitVec r.adm.ramAligned r.adm.ramFits

/-- The program that the admitted public rows list. Cost: $O(1)$ to build; each fetch is one
`Run.programOf` lookup. -/
def program (r : Run) : Program := Run.programOf r.adm.pub r.adm.lowestAddress.toBitVec

/-- The state `σ` with its registers and RAM read into arrays, so that no read walks a chain of
earlier writes. Cost: 32 register reads and `K` RAM reads of `σ`, and $32+K$ words. -/
def flatten {K : Nat} (σ : Rv64i.State K) : Rv64i.State K :=
  let regs := Array.ofFn (n := 32) fun k => σ.regs (BitVec.ofNat 5 k.val)
  let ram := Array.ofFn σ.ram
  { σ with regs := fun k => regs.getD k.toNat 0, ram := fun k => ram.getD k.val 0 }

/-- `flatten` does not change a state. -/
example {K : Nat} (σ : Rv64i.State K) : flatten σ = σ := by
  cases σ
  simp only [flatten, Rv64i.State.mk.injEq, true_and]
  constructor
  · funext k
    simp [Array.getD, k.isLt]
  · funext k
    simp [Array.getD, k.isLt]

/-- The machine's states before each of the $T$ cycles and after the last. Cost: $T$ machine
steps and $T$ calls of `flatten`; it keeps all $T+1$ states, $O(T\cdot 2^a)$ words. -/
def states (r : Run) : Except String (Array (Rv64i.State (2 ^ r.adm.logKRam))) := do
  let mut σ := Run.initialState r.adm.pub
  let mut out := #[]
  for j in List.range (2 ^ r.logT) do
    out := out.push σ
    let some σ' := Rv64i.step (program r) (window r) σ
      | throw s!"{r.name}: the machine stops at cycle {j}"
    σ := flatten σ'
  pure (out.push σ)

/-- `Run.honestRow` from `σ` at cycle 0, as an array: the honest witness is computed once, not
once per column. Cost: one `Run.honestCycle` (one machine step) and 256 columns of
`Run.committedRow`. -/
def rowFrom (r : Run) (σ : Rv64i.State (2 ^ r.adm.logKRam)) : Array Bool :=
  match Run.honestCycle (program r) (window r) (Nat.two_pow_pos _) σ with
  | none => Array.replicate 256 false
  | some (_, _, parts) =>
    Array.ofFn (Run.committedRow r.adm.widths ((σ.pc - r.adm.pub.pcBase).toNat / 4) parts)

/-- `rowFrom` is `Run.honestRow` at cycle 0. -/
example (r : Run) (σ : Rv64i.State (2 ^ r.adm.logKRam)) (c : Fin 256) :
    (rowFrom r σ).getD c.val false =
      Run.honestRow r.adm.widths r.adm.pub.pcBase (program r) (window r) σ 0 c := by
  simp only [rowFrom, Run.honestRow, Rv64i.run]
  rcases Run.honestCycle (program r) (window r) (Nat.two_pow_pos _) σ with _ | ⟨_, _, parts⟩
  · simp only [Array.getD, Array.size_replicate, c.isLt, dite_true, Array.getInternal_eq_getElem,
      Array.getElem_replicate]
  · simp only [Array.getD, Array.size_ofFn, c.isLt, dite_true, Array.getInternal_eq_getElem,
      Array.getElem_ofFn]

/-- The committed bytes are `Committed.ofTable` of the honest table, read by `rowFrom` from the
machine's states. Cost: $T$ calls of `rowFrom`, the encoder's $256T$ reads, and $256T$ bit
comparisons with Rust's bytes; the rows take $256T$ Booleans. -/
def checkRoundTrip (r : Run) (ss : Array (Rv64i.State (2 ^ r.adm.logKRam))) :
    Except String Unit := do
  let T := 2 ^ r.logT
  let rows := Array.ofFn fun j : Fin T => rowFrom r (ss.getD j.val (Run.initialState r.adm.pub))
  let bytes := (Committed.ofTable (T := T) fun j c => Run.readRows rows j.val c.val).words
  unless bytes.size = r.trace.size do
    throw s!"{r.name}: the honest table has {bytes.size} bytes, Rust's {r.trace.size}"
  for j in List.range T do
    for y in List.range 256 do
      unless (bytes.get! (32 * j + y / 8)).toNat.testBit (y % 8) = rawBit r j y do
        throw s!"{r.name}: column {y} of cycle {j} differs from Rust's committed table"

/-- Before every cycle and after the last, the scan's nonzero registers and RAM words are those
of `Run.extract` of the committed table, and before every cycle its register 0 is zero. Cost:
`States.inputs` materializes the $2^a$ words of the admitted initial RAM, then $T$ scan steps,
$T$ applications of `Run.cycleState` with `flatten` (about 140 ms each in the interpreter at
log_T 6), and $(T+1)(32+2^a)$ word comparisons. -/
def checkExtract (r : Run) : Except String Unit := do
  let inp := States.inputs r
  let B := Run.boolOf (inp.committed.toBits (R := Verifier.Transcript.F128) r.logT)
  let mut σ := Run.initialState r.adm.pub
  let mut st := Exec.initialState inp
  for j in List.range (2 ^ r.logT + 1) do
    for k in List.range 32 do
      unless k = 0 ∨ st.regs[k]!.toBitVec = σ.read (BitVec.ofNat 5 k) do
        throw s!"{r.name}: register {k} before cycle {j} differs from Run.extract"
    for k in List.finRange (2 ^ r.adm.logKRam) do
      unless st.ram[k.val]!.toBitVec = σ.ram k do
        throw s!"{r.name}: RAM word {k} before cycle {j} differs from Run.extract"
    if h : j < 2 ^ r.logT then
      unless st.regs[0]! = 0 do
        throw s!"{r.name}: register 0 before cycle {j} is not zero"
      σ := flatten (Run.cycleState r.adm.widths B r.adm.pub ⟨j, h⟩ σ)
      st := (step inp st j).2

/-- All checks on every run, with the cases checked. Cost: `runs` first loads the fixtures,
parsing the JSON files once and, per run, decoding the proof header and running admission
(`Fetched.loadRun`); this is test setup, outside the verifier path. Then per run, `states` and
`checkRoundTrip`, and `checkExtract` at log_T 6. -/
def check : Except String Unit := do
  let mut checked := []
  for r in ← runs do
    checkRoundTrip r (← states r)
    if r.logT = 6 then checkExtract r
    checked := checked ++ [(r.name.splitOn " " |>.head!, r.logT)]
  checkCases "run bridges" checked

-- keep: (c) Rust's committed bytes are the encoded honest table of the machine's run, and on
-- them the scan's states are those of `Run.extract`
#eval fixtureCheck check

end BinaryJoltQed.Tests.Exec.RunBridges
