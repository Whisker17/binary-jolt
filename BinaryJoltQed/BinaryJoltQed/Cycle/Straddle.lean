import BinaryJoltQed.Cycle.Obligations
import BinaryJoltQed.Bytecode.Flags
import Batteries.Data.BitVec.Basic

/-!
# Straddle records: the two-word port of misaligned accesses

Under the RISC-V extension Zicclsm a load or store may be misaligned, and a misaligned access of
2, 4 or 8 bytes may *straddle* two consecutive 64-bit RAM words: its byte offset $o$ inside the
first word and its width $w$ satisfy $o + w > 8$. The proof system executes such an access in one
cycle. The cycle's bytecode row reads only the first word, and a separate *straddle record*
(`docs/book/src/04-families.md`) carries the access over both words: it commits the two old
words and, for a store, the source word, and it determines the load result or the two word
increments from them.

This file defines the record as the constraint model sees it, what the proof system must
establish about the records of one cycle, and the state a cycle with a record produces.
Throughout, `memorySize` is the number of 64-bit words in the RAM window.

For a cycle satisfying the state and row checks, *parity coverage* means that the number of
records naming the cycle is odd exactly when the access straddles. Duplicate records are allowed.
All records naming the cycle must agree with it. They therefore give equal results and equal
increments, so an odd number of copies has the effect of one access.

## Main definitions

* `StraddleRecord`: one record of the two port families, `StraddleLoad` and `StraddleStore`.
* `StraddleRecord.loadResult` and `StraddleRecord.increment`: the record's load result and its two
  word increments, as the record equations define them.
* `StraddleRecord.Agrees`: a record agrees with a cycle's row, words and machine state.
* `StraddleObligations`: parity coverage and agreement of the records naming a cycle.
* `StraddleRecord.KeepsProtected`: a record's increments vanish at protected words.
* `Configured.postWithRecord`: the state a cycle writes, with the record's increments applied.
* `Configuration.ZicclsmLines`: the configurations whose access lines follow the Zicclsm rule.

## Main results

* `Configuration.zicclsm_lines_iff_mask_mem`: `ZicclsmLines` holds for exactly masks 2, 3, 6 and 7.

## References

* `docs/book/src/04-families.md`, section "Zicclsm": the record layout, the record
  equations, the link to the cycle and parity coverage.
* `docs/book/src/04-families.md`: the RAM read check of both old words and the protection check
  of the combined increments at each address and cycle.
-/

namespace BinaryJoltQed.Bytecode

/-- The number of bytes an access of this kind reads or writes.
`crates/binary-jolt-arith/src/variant.rs::AccessKind::width` -/
def AccessKind.width : AccessKind → Nat
  | .LB | .LBU | .SB => 1
  | .LH | .LHU | .SH | .LOAD2_X0 => 2
  | .LW | .LWU | .SW | .LOAD4_X0 => 4
  | .LD | .SD | .LOAD8_X0 => 8

/-- Whether this kind is a store.
`crates/binary-jolt-arith/src/variant.rs::AccessKind::is_store` -/
def AccessKind.isStore : AccessKind → Bool
  | .SB | .SH | .SW | .SD => true
  | _ => false

/-- This kind represents a two-, four- or eight-byte load whose destination is the zero register
`x0`. Its record authenticates both words and returns zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_bit` -/
def AccessKind.discards : AccessKind → Bool
  | .LOAD2_X0 | .LOAD4_X0 | .LOAD8_X0 => true
  | _ => false

/-- A straddling signed halfword or word load copies its sign bit into the remaining result bits.
Unsigned loads fill with zero, a doubleword fills the destination, and bytes cannot straddle.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_bit` -/
def AccessKind.signExtends : AccessKind → Bool
  | .LH | .LW => true
  | _ => false

/-- The optional access kind used by the configured row. A row with no data access and a byte load
to `x0` both have no kind. A wider load to `x0` has a width-specific discard kind under Zicclsm
and no kind otherwise. The record link compares this selector with the record's kind.
`crates/binary-jolt-arith/src/decode.rs::line` -/
def BytecodeRow.accessKind (row : BytecodeRow) (config : Configuration) : Option AccessKind :=
  row.variant.bind fun variant => (variant.lineFor config).access.bind (·.kind)

/-- This is the crossing contribution to control bit 3 for a byte offset below eight. It is set when
Zicclsm is enabled and the access extends past the first word. Without Zicclsm it is always
clear, and the row equations separately enforce alignment.
`crates/binary-jolt-arith/src/decode.rs::CrossingControl` -/
def BytecodeRow.crossesWord (row : BytecodeRow) (config : Configuration) (offset : Nat) : Bool :=
  match row.variant.bind (fun variant => variant.line.access) with
  | some access => config.zicclsm && straddles access.width offset
  | none => false

namespace Configuration

/-- These configurations allow misaligned accesses and exclude expansion rows. Zicclsm removes the
access alignment checks. Disabling Xgf128, Xkeccak and Xbigint keeps the ordinary jump rules
(`ap = false`).
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::ap` -/
def ZicclsmLines (config : Configuration) : Prop := config.zicclsm = true ∧ config.ap = false

/-- The configurations with Zicclsm and no expansion rows have exactly masks
2, 3, 6 and 7. The optional bits enable integer multiplication and division (M)
and carry-less multiplication (Zbc). -/
theorem zicclsm_lines_iff_mask_mem (config : Configuration) :
    config.ZicclsmLines ↔ config.mask ∈ [2, 3, 6, 7] := by
  unfold ZicclsmLines
  obtain ⟨hasM, hasZicclsm, hasZbc, hasXgf128, hasXkeccak, hasXbigint⟩ := config
  cases hasM <;> cases hasZicclsm <;> cases hasZbc <;> cases hasXgf128 <;>
    cases hasXkeccak <;> cases hasXbigint <;> decide

end Configuration

end BinaryJoltQed.Bytecode

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {memorySize : Nat}

/-- The ordinary load kind selected by the instruction, independent of the destination. A row
targeting the zero register `x0` uses a separate variant. Only multi-byte loads to `x0` under
Zicclsm select discard kinds.
`crates/binary-jolt-arith/src/variant.rs::Variant::with_rd_x0` -/
def LoadOp.accessKind : LoadOp → AccessKind
  | .lb => .LB | .lh => .LH | .lw => .LW | .ld => .LD
  | .lbu => .LBU | .lhu => .LHU | .lwu => .LWU

/-- The store instruction selects its access kind by the number of bytes it writes.
`crates/binary-jolt-arith/src/decode.rs::decode` -/
def StoreOp.accessKind : StoreOp → AccessKind
  | .sb => .SB | .sh => .SH | .sw => .SW | .sd => .SD

/-- A live record of the two straddle port families, as the constraint model sees it. A record
describes one straddling access: a load (family `StraddleLoad`) or a store (family
`StraddleStore`) of `kind` that starts at byte `offset` of RAM word `baseWord` and continues into
word `baseWord + 1`. It commits the two old words $M_0$ and $M_1$ and, for a store, the source word
$S$. Its result or increments are linear functions of these (`loadResult`, `increment`).

The proof system also includes inactive records with all flags zero. They contribute nothing,
so this model omits them.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
structure StraddleRecord where
  /-- The cycle that the record's cycle pointer names. -/
  cycle : Nat
  /-- The access kind that the record's flag selects: one of the load kinds `LH`, `LHU`, `LW`,
  `LWU`, `LD`, `LOAD2_X0`, `LOAD4_X0`, `LOAD8_X0`, or one of the store kinds `SH`, `SW`, `SD`. -/
  kind : AccessKind
  /-- The byte offset $o$ of the access's first byte inside word `baseWord`. -/
  offset : Nat
  /-- The access straddles: $o < 8$ and $o + w > 8$ for the width $w$ of `kind`. Each flag of a
  record selects one such pair of kind and offset, so a record never describes a byte access or
  an access inside one word.
  `crates/binary-jolt-arith/src/straddle.rs::Family::pairs` -/
  straddling : straddles kind.width offset = true
  /-- The index $A$ of the first of the two RAM words, counted from the start of the RAM window. -/
  baseWord : Nat
  /-- The committed old value $M_0$ of word $A$. -/
  oldLow : Word
  /-- The committed old value $M_1$ of word $A + 1$. -/
  oldHigh : Word
  /-- The committed source word $S$ of a store. The load family commits no source word, and
  nothing reads this field for a load. -/
  source : Word

namespace StraddleRecord

/-- The two old words as one little-endian 128-bit value $B$: bit $i$ of $B$ is bit
$i \bmod 64$ of $M_{\lfloor i/64 \rfloor}$, laid out as `State.pairAt` lays out two RAM words. -/
def oldPair (record : StraddleRecord) : BitVec 128 := record.oldHigh ++ record.oldLow

/-- The record's load result $R$. Bit $z$ of $R$ is $B(8o + z)$ for $z < 8w$, the sign bit
$B(8o + 8w - 1)$ above that for `LH` and `LW`, and zero otherwise. A discard kind's result is zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_word` -/
def loadResult (record : StraddleRecord) : Word :=
  if record.kind.discards then 0
  else BitVec.ofFnLE fun bit : Fin 64 =>
    if bit.val < 8 * record.kind.width then
      record.oldPair.getLsbD (8 * record.offset + bit.val)
    else if record.kind.signExtends then
      record.oldPair.getLsbD (8 * record.offset + 8 * record.kind.width - 1)
    else false

/-- The record's increment $D_\ell$ of word $A + \ell$, for lane $\ell \in \{0, 1\}$. For a store,
bit $z$ of $D_\ell$ is $B(64\ell + z) \oplus S(v)$ with $v = 64\ell + z - 8o$ when
$0 \le v < 8w$, and zero otherwise, so that $M_\ell \oplus D_\ell$ holds source byte $j$ at byte
$o + j$ of the pair and the old byte elsewhere. A load writes no RAM: its increments are zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_words` -/
def increment (record : StraddleRecord) (lane : Fin 2) : Word :=
  if record.kind.isStore then
    BitVec.ofFnLE fun bit : Fin 64 =>
      let position := 64 * lane.val + bit.val
      if 8 * record.offset ≤ position ∧ position < 8 * record.offset + 8 * record.kind.width then
        record.oldPair.getLsbD position ^^ record.source.getLsbD (position - 8 * record.offset)
      else false
  else 0

/-- The RAM `ram` after the record's increments: word $A$ is XORed with $D_0$, word $A + 1$
with $D_1$, and every other word keeps its value. -/
def applyIncrements (record : StraddleRecord) (ram : Fin memorySize → Word) : Fin memorySize → Word :=
  fun index => ram index ^^^
    if index.val = record.baseWord then record.increment 0
    else if index.val = record.baseWord + 1 then record.increment 1
    else 0

/-- The records of `records` whose cycle pointer names `cycle`. -/
def recordsAt (records : List StraddleRecord) (cycle : Nat) : List StraddleRecord :=
  records.filter fun record => record.cycle == cycle

/-- A record agrees with one cycle: with its bytecode row `row` in configuration `config`, its
words `base` and `parts`, and the machine state `state` before the cycle. These are the equalities
the port and RAM arguments must establish for each live record naming this cycle. The row uses
its destination slot for the store source. Its old register value is `RdPreValue` and the
cycle's XOR increment is `Inc`.

* The record link compares kind, relative address and value with the cycle
  (`docs/book/src/04-families.md`). Its kind
  equals the row's access kind. Its address $8A + o$ equals the row's relative RAM address, whose
  word index is `parts.ramIndex` and whose byte offset is the low three bits of `parts.pos`.
* The RAM read check compares both old words with RAM before the cycle, which needs both words
  inside RAM. It does so for every record, a discard load's included.
* A store record's source is the row's `RdPreValue`, the store's source register before the
  cycle. A load record's result is the row's `RdPreValue` $\oplus$ `Inc`, the value the row
  writes to its destination. For a discard load this binds that value to zero.

Records that agree with the same cycle have the same kind, offset, base word and old words, and
store records also the same source, so they have equal results and equal increments.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
structure Agrees (config : Configuration) (state : State memorySize) (row : BytecodeRow)
    (base : BaseWords) (parts : SourceParts) (record : StraddleRecord) : Prop where
  /-- The record's kind is the access kind of the row. -/
  kind : row.accessKind config = some record.kind
  /-- The record's first word is the row's RAM word. -/
  baseWord : record.baseWord = parts.ramIndex.toNat
  /-- The record's byte offset is the row's byte offset. -/
  offset : record.offset = parts.pos.toNat % 8
  /-- Both words lie inside RAM. -/
  inside : record.baseWord + 1 < memorySize
  /-- The first old word is RAM word $A$ before the cycle. -/
  oldLow : record.oldLow = state.ram ⟨record.baseWord, by omega⟩
  /-- The second old word is RAM word $A + 1$ before the cycle. -/
  oldHigh : record.oldHigh = state.ram ⟨record.baseWord + 1, inside⟩
  /-- For a store, the source equals the register value before the cycle. -/
  source : record.kind.isStore = true → record.source = base.rdPreValue
  /-- For a load, the result equals the old destination value XOR the cycle's increment. -/
  result : record.kind.isStore = false → record.loadResult = base.rdPreValue ^^^ parts.inc

/-- Each of the record's two increments must vanish if its word is protected. The memory argument
checks the combined port increment at each protected address and cycle. At a checked straddling
store, all records agree and their count is odd, so this combined increment equals each record's
increment there. A load has zero increments. The whole-run argument also checks native writes.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def KeepsProtected (isProtected : Fin memorySize → Prop) (record : StraddleRecord) : Prop :=
  ∀ (lane : Fin 2) (index : Fin memorySize),
    index.val = record.baseWord + lane.val → isProtected index → record.increment lane = 0

end StraddleRecord

open StraddleRecord

/-- The straddle obligations of one cycle: what the proof system must establish about the
records that name cycle `cycle`, against the cycle's row `row` in configuration `config`, its words
`base` and `parts`, and the machine state `state` before the cycle.

Under Zicclsm, control bit 3 equates the parity of the number of live records naming this cycle
to its crossing indicator. The load and store counts add modulo two because the field has
characteristic two. Every matching record must agree with the cycle. Its kind and offset force a
crossing, so agreement excludes records for contained accesses. Without Zicclsm the parity field
requires an even count. The separate alignment check excludes crossings on valid base rows.
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect` -/
structure StraddleObligations (config : Configuration) (state : State memorySize) (row : BytecodeRow)
    (base : BaseWords) (parts : SourceParts) (records : List StraddleRecord) (cycle : Nat) :
    Prop where
  /-- The count modulo two equals the configured crossing bit. -/
  parity : (recordsAt records cycle).length % 2 =
    (row.crossesWord config (parts.pos.toNat % 8)).toNat
  /-- Every record naming the cycle agrees with it. -/
  agrees : ∀ record ∈ recordsAt records cycle, record.Agrees config state row base parts

/-- The state a cycle writes when `record` is the agreed record of its straddling access, or
`none` when its access does not straddle. It is `post`, the state of the native row, with the
record's increments applied to RAM words $A$ and $A + 1$.

For a straddling store satisfying the state and lane checks, the empty native store form forces
a zero increment and the authenticated read restores the first word. A load record's increments
are zero, so for a load this is `post`, whose destination value the record's result fixed. Both
words exist when the record agrees with the cycle (`StraddleRecord.Agrees.inside`).
`crates/binary-jolt-arith/src/decode.rs::store_form_for` -/
def Configured.postWithRecord (state : State memorySize) (row : BytecodeRow) (base : BaseWords)
    (parts : SourceParts) (indexInside : parts.ramIndex.toNat < memorySize)
    (record : Option StraddleRecord) : State memorySize :=
  let native := post state row base parts indexInside
  match record with
  | none => native
  | some agreed => { native with ram := agreed.applyIncrements native.ram }

end BinaryJoltQed.Rv64i
