import BinaryJoltQed.Run.State
import BinaryJoltQed.Cycle.AllInstructions

/-!
# Whole runs: the trace extractor and the honest table

`extract` computes a trace from the public rows and a committed table. Starting from
`initialState`, it applies `Rv64i.post` (made total as `postTotal`) to the bytecode row and
source parts read by `Protocol.laneRow` and `Protocol.laneParts`, the table's `NextPC` and
the register and RAM pre-values of the state so far (`stateBase`).

`honestTable` computes the committed table of a machine run. Each `honestRow` records the
increment, flags and position, RAM-word and bytecode-row digits of `honestCycle`.
`honestRows` holds the same entries as arrays and `honestBits` embeds the table in a field.
`Rv64i.cycle_complete_all` covers only RV64I (`Instr.inM i = false`). `Tests/Run.lean`
evaluates the extractor and honest table at $T=2^4$.

`extract` reads the fetched fields through the sums of `Protocol/Tables/Committed.lean`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow BaseWords SourceParts)
open BinaryJoltQed.Protocol (laneRow laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

variable {K T : ℕ}

/-! ## The extractor -/

/-- The Boolean table of a committed table over a field: entry `true` where the entry is 1.
On a table whose entries are 0 or 1 (`Protocol.BitsBoolean`, the commitment premise) the field
table is its 0/1 embedding, which is the form `Protocol.LaneRowsHold` quantifies over. -/
def boolOf {F : Type*} [DecidableEq F] [One F] (bits : Fin T → Fin 256 → F) :
    Fin T → Fin 256 → Bool :=
  fun j c => decide (bits j c = 1)

/-- `Rv64i.post` made total: the authenticated update when the RAM index is below `K`, and
otherwise the same update without the RAM write. The RAM index of `Protocol.laneParts` is below
$2^a$ on every table, because each chunk digit is below its chunk's range, so the second branch
is never taken there; it only spares `extract` a proof argument. -/
def postTotal (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts) :
    State K :=
  if h : parts.ramIndex.toNat < K then post σ row base parts h
  else ({ σ with pc := base.nextPc } : State K).write (row.rd.setWidth 5) base.rdWriteValue

/-- The base words of a cycle from the state `σ` before it, the row, the source parts and the
successor PC: the register reads of the row's `rs1`, `rs2` and `rd` in `σ`, the write word
$\mathrm{rd}_{\rm pre}\oplus\mathrm{inc}$ (the pre-value itself for a store), the RAM word at
the parts' index (zero past `K`), and `nextPc`. These are the values that `Rv64i.Obligations`
(fields `rs1`, `rs2`, `rdPre`, `rdWrite` and `ramRead`) requires the table's base words
`Protocol.laneBase` to have, so wherever the obligations hold the two are equal; `cycleState`
passes the table's `NextPC` (the `nextPc` of `laneBase`) as `nextPc`. Reading the pre-values
from `σ` rather than from the register and RAM histories of the tables (`Tables.regVal`,
`Tables.ramVal`) keeps one cycle linear in the table size, which `#eval` at $T=2^4$ needs. -/
def stateBase (σ : State K) (row : BytecodeRow) (parts : SourceParts) (nextPc : Word) :
    BaseWords where
  rs1Value := σ.read (row.rs1.setWidth 5)
  rs2Value := σ.read (row.rs2.setWidth 5)
  rdPreValue := σ.read (row.rd.setWidth 5)
  rdWriteValue := σ.read (row.rd.setWidth 5) ^^^ (if Bytecode.stores row then 0 else parts.inc)
  ramReadValue := if h : parts.ramIndex.toNat < K then σ.ram ⟨parts.ramIndex.toNat, h⟩ else 0
  nextPc := nextPc
  prevAddress := 0
  prevFT2 := 0

/-- The state after cycle `j` of the Boolean table `boolBits`, from the state `σ` before it:
`postTotal` on the lane row and source parts read at `j` (`Protocol.laneRow`,
`Protocol.laneParts`) and the base words `stateBase` with the table's `NextPC` at `j`. Under the
cycle obligations this is `Rv64i.post` on `laneRow`, `laneBase` and `laneParts`, the update of
`Rv64i.cycle_sound_all`. -/
def cycleState (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
    (σ : State (2 ^ logKRam widths)) : State (2 ^ logKRam widths) :=
  let row := laneRow boolBits widths pub j
  let parts := laneParts boolBits widths j
  let nextPc := Protocol.wordOf fun i =>
    Protocol.Tables.nextPC widths (Protocol.boolTable boolBits) pub i j
  postTotal σ row (stateBase σ row parts nextPc) parts

/-- The extracted state before cycle `n`, by structural recursion on `n`: `initialState pub` at
0, then `cycleState` at each cycle below `T`. Past `T` it stays at the state after the last
cycle. -/
def stateAt (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    ℕ → State (2 ^ logKRam widths)
  | 0 => initialState pub
  | n + 1 =>
    if h : n < T then cycleState widths boolBits pub ⟨n, h⟩ (stateAt widths boolBits pub n)
    else stateAt widths boolBits pub n

/-- **The trace extractor.** The machine trace that the committed table `bits` over
$T=2^{\mathit{logT}}$ cycles and the public rows `pub` determine: state `j` is the state before
cycle `j`, and state $T$ (`Fin.last`) is the final state. It reads `bits` as a Boolean table
(`boolOf`) and applies `stateAt`. `ExtractSound` in `Run/Statements/RV64I.lean`
states that this trace runs the program under `SoundPremises` and the alignment and no-wrap
hypotheses on the RAM window. -/
def extract {F : Type*} [DecidableEq F] [One F] {logT : ℕ} (widths : ChunkWidths)
    (bits : Fin (2 ^ logT) → Fin 256 → F)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) :
    Fin (2 ^ logT + 1) → State (2 ^ logKRam widths) :=
  fun j => stateAt widths (boolOf bits) pub j.val

/-! ## The honest witness of one cycle -/

/-- The honest bytecode row, base words and source parts of the machine step from `σ`, or `none`
if the step fails. On RV64I these are the witnesses of `Rv64i.cycle_complete_all`:

* a load or store: `accessBase` and `accessParts` at the located doubleword and byte offset
  (`load_complete` and `store_complete`, `Cycle/Access/Complete.lean`);
* a shift: `shiftBase` and `shiftParts` with position `shiftPosition rd n` for the shift amount
  `n` (`cycle_complete_shift`, `Cycle/Shift/Complete.lean`);
* every other RV64I instruction (`Instr.inM i = false`): `honestBase` and `honestParts`
  (`cycle_complete`, `Cycle/Complete.lean`).

The fallback also covers an M instruction, with no configured witness guarantee: it does not
build the integer-record fields that Rust stores on an M row's `ADVICE` cycle. For an active `DIV` by zero,
`honestParts` sets `shouldBranch` to false, while Rust stores the record's zero-divisor flag there
(`crates/binary-jolt-arith/src/integer/view.rs::RecordFlag::field`). Adding these fields is open work.

For RV64I, Rust computes the base words in `crates/binary-jolt-arith/src/words.rs::BaseWords::from_facts`
and the committed bits in `crates/binary-jolt-arith/src/cycle.rs::sheet_row_with_parts`.
It builds the lane witness with `crates/binary-jolt-arith/src/words.rs::Words::compute` and
`crates/binary-jolt-arith/src/words/lane.rs::LaneWitness::assemble`. No theorem relates these
functions to this definition. Three tests compare separate pieces.

* `Tests/Exec/RunBridges.lean` checks that Rust's committed bytes are those of `honestTable` on
  the fifteen standard runs of `fixtures/runs/` (five programs at log_T 6, 8 and 10). It compares
  the committed row only and does not read the base words.
* The generated `Tests/Words.lean` compares `Rv64i.laneWords` with `Words::compute` on 64 seeded
  cycles of the S1 variants, with honest and perturbed base words.
* The generated `Tests/Lane.lean` compares the lane-word assembly with `LaneWitness::assemble` on
  16 seeded witnesses and 12 honest witnesses of decoded cycles. Rust's generator supplies the
  lane words directly. The test never calls `honestCycle`.

No test compares the complete lane witness built from `honestCycle` with Rust's. That
comparison rests on reading. One unused base word differs. On a cycle without a RAM access,
`honestBase` takes RAM word 0 as the RAM pre-value, while Rust's `CycleFacts` sets
`ram_pre_value` to zero by convention
(`crates/binary-jolt-arith/src/cycle.rs::CycleFacts`). -/
def honestCycle (prog : Program) (w : Window K) (hK : 0 < K) (σ : State K) :
    Option (BytecodeRow × BaseWords × SourceParts) := do
  let i ← prog σ.pc
  let σ' ← step prog w σ
  let row := rowOf w.lowestAddress σ.pc i
  match i with
  | .load op rd rs1 imm =>
    let (idx, off) ← w.locate (σ.read rs1 + sext imm) op.width
    let value : Word := if rd = 0 then 0 else op.extend (σ.ram idx >>> (8 * off))
    let base := accessBase σ row value idx
    some (row, base, accessParts (base.rdPreValue ^^^ value) idx.val off)
  | .store op rs2 rs1 imm =>
    let (idx, off) ← w.locate (σ.read rs1 + sext imm) op.width
    some (row, accessBase σ row (σ.read rs2) idx,
      accessParts (σ.ram idx ^^^ storeBytes (σ.ram idx) (σ.read rs2) op.width off) idx.val off)
  | _ =>
    match shiftRoute i with
    | some (k, a, b, rd, imm) =>
      let base := shiftBase σ σ' a b rd hK
      some (row, base, shiftParts base (shiftPosition rd (k.amount (σ.read a ^^^ imm))))
    | none =>
      let base := honestBase σ σ' row hK
      some (row, base, honestParts w.lowestAddress i σ row base)

/-! ## The committed row of one cycle -/

/-- The columns set by the one-hot digits of `x` on the chunks `cs` (`(start, width)`, least
significant first): chunk `(s, k)` takes digit $v = x \bmod 2^k$ and sets column $s+v-1$ when
$v\ge1$; digit 0 sets none. This is the chunk rule that `Layout.indexOf` and
`Tables.restoredEntry` read back. -/
def chunkColumns : List (ℕ × ℕ) → ℕ → List ℕ
  | [], _ => []
  | (s, k) :: cs, x =>
    let v := x % 2 ^ k
    (if v = 0 then [] else [s + v - 1]) ++ chunkColumns cs (x / 2 ^ k)

/-- The committed row of a cycle with source parts `parts` that fetches bytecode row `k`:
`Inc` in columns 0–63, `ShouldBranch` 64, `JalrLowBit` 65, `KeysDiffer` 80, and the one-hot
digits of the position, the RAM index and `k` on the position, RAM and bytecode chunks
(`chunkColumns`). This is the column map of Rust's `Layout`: the fixed columns
`should_branch`, `jalr_low_bit` and `keys_differ`
(`crates/binary-jolt-arith/src/layout.rs::keys_differ`,
`crates/binary-jolt-arith/src/layout.rs::should_branch`,
`crates/binary-jolt-arith/src/layout.rs::jalr_low_bit`) and the chunks placed after the 81 fixed
columns by `Layout::from_widths` (`crates/binary-jolt-arith/src/layout.rs::from_widths`), as
`Protocol.laneParts` reads it. -/
def committedRow (widths : ChunkWidths) (k : ℕ) (parts : SourceParts) : Fin 256 → Bool :=
  let chunks := chunkColumns [(Protocol.Layout.posChunkStart 0, 3), (Protocol.Layout.posChunkStart 1, 3)]
      parts.pos.toNat ++
    chunkColumns (Protocol.Layout.ramChunks widths) parts.ramIndex.toNat ++
    chunkColumns (Protocol.Layout.bytecodeChunks widths) k
  fun c =>
    if c.val < 64 then parts.inc.getLsbD c.val
    else if c.val = Protocol.Layout.shouldBranchColumn then parts.shouldBranch
    else if c.val = Protocol.Layout.jalrLowBitColumn then parts.jalrLowBit
    else if c.val = Protocol.Layout.keysDifferColumn then parts.keysDiffer
    else decide (c.val ∈ chunks)

/-- The committed row of cycle `j` of the run of `prog` in window `w` from `σ₀`: `committedRow`
of the honest witness (`honestCycle`) of the step from `run prog w j σ₀`, fetching bytecode row
$(\mathrm{pc}-\mathrm{pc}_{\rm base})/4$. A cycle whose state or step does not exist gets the
all-zero row. `pcBase` is the PC of bytecode row 0 (`PublicRows.pcBase`). -/
def honestRow (widths : ChunkWidths) (pcBase : Word) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths)) (j : ℕ) :
    Fin 256 → Bool :=
  match run prog w j σ₀ with
  | none => fun _ => false
  | some σ =>
    match honestCycle prog w (Nat.two_pow_pos _) σ with
    | none => fun _ => false
    | some (_, _, parts) => committedRow widths ((σ.pc - pcBase).toNat / 4) parts

/-- The honest rows of `T` cycles as arrays, `honestRow` at each cycle and column. A closed
term of this type is evaluated once, so a test that binds it to a constant reads each entry
without recomputing the run. -/
def honestRows (widths : ChunkWidths) (pcBase : Word) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths)) (T : ℕ) :
    Array (Array Bool) :=
  Array.ofFn fun j : Fin T => Array.ofFn (honestRow widths pcBase prog w σ₀ j.val)

/-- Entry `(j, c)` of rows stored as arrays, `false` outside them. -/
def readRows (rows : Array (Array Bool)) (j c : ℕ) : Bool := (rows.getD j #[]).getD c false

/-- **The honest table.** The Boolean committed table of the run of `prog` in window `w` from
`σ₀` over `T` cycles: entry `(j, c)` is column `c` of `honestRow` at cycle `j`, read from
`honestRows`. -/
def honestTable (widths : ChunkWidths) (pcBase : Word) (prog : Program)
    (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths)) (T : ℕ) :
    Fin T → Fin 256 → Bool :=
  fun j c => readRows (honestRows widths pcBase prog w σ₀ T) j.val c.val

/-- The honest table over a field of characteristic two: the 0/1 embedding of `honestTable`
(`Tables.ofBool`), the form in which `Protocol.ConstraintEquations` takes the table. -/
def honestBits (F : Type*) [CommRing F] {logT : ℕ} (widths : ChunkWidths) (pcBase : Word)
    (prog : Program) (w : Window (2 ^ logKRam widths)) (σ₀ : State (2 ^ logKRam widths)) :
    Fin (2 ^ logT) → Fin 256 → F :=
  fun j c => Protocol.Tables.ofBool (honestTable widths pcBase prog w σ₀ (2 ^ logT) j c)

end BinaryJoltQed.Run
