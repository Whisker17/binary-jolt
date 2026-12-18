import BinaryJoltQed.Exec.Defs.Input

/-!
# Committed bytes of a Boolean table

`Committed.ofTable` writes a Boolean table of $T$ rows of 256 columns as Rust's committed bytes:
32 bytes per cycle, cycle-major, with column `y` of cycle `j` at bit `y % 8` of byte
$32j+\lfloor y/8\rfloor$. This is the 256-column sheet, four-word rows and bit positions of
`crates/binary-jolt-arith/src/layout.rs::SHEET_COLUMNS`,
`crates/binary-jolt-arith/src/layout.rs::ROW_WORDS` and
`crates/binary-jolt-arith/src/layout.rs::BitsRow`, written in order with each word little-endian
as `crates/binary-jolt-prover/src/commitment/transparent.rs::write_canonical` writes it. The bytes
go into one `ByteArray` preallocated with capacity $32T$. Lean's runtime aborts that allocation
unless $32T$ is a scalar `Nat` (at most `SIZE_MAX >> 1`); when it succeeds, every `Nat` in the
loop is a scalar and each byte costs $O(1)$. `Committed.toBits_ofTable` (`Exec/RunBridges.lean`)
reads the bytes back as the table when $32T<$ `USize.size`. The run bridges encode
`Run.honestTable` with it.
-/

namespace BinaryJoltQed.Exec

/-- Byte `b` of a Boolean row: bit `t` is column `8 b + t`. Cost: 8 reads of `row` and $O(1)$
word operations. -/
def rowByte (row : Fin 256 → Bool) (b : Fin 32) : UInt8 :=
  UInt8.ofBitVec ((BitVec.ofBoolListLE (List.ofFn fun t : Fin 8 =>
    row ⟨8 * b.val + t.val, by omega⟩)).setWidth 8)

/-- Byte `p` of the committed bytes of `B`: byte `p % 32` of row `p / 32`, zero past the table.
Cost: one `rowByte` and four `Nat` operations ($32T$, the comparison with `p`, `p / 32` and
`p % 32`). Each is $O(1)$ while $32T$ and `p` are scalar `Nat`s, at most `SIZE_MAX >> 1`
(`LEAN_MAX_SMALL_NAT` in `lean.h`, $2^{63}-1$ on a 64-bit host), and linear in their bit length
beyond. `Committed.ofTable` calls it only in that regime. -/
def tableByte {T : Nat} (B : Fin T → Fin 256 → Bool) (p : Nat) : UInt8 :=
  if h : p < 32 * T then rowByte (B ⟨p / 32, by omega⟩) ⟨p % 32, Nat.mod_lt _ (by omega)⟩
  else 0

/-- Appends `n` bytes of `B` to `acc`, starting at byte `acc.size`. Cost: `n` calls of
`tableByte` and `n` pushes, in place when `acc` is unshared and has the capacity. -/
def pushTableBytes {T : Nat} (B : Fin T → Fin 256 → Bool) : Nat → ByteArray → ByteArray
  | 0, acc => acc
  | n + 1, acc => pushTableBytes B n (acc.push (tableByte B acc.size))

/-- Rust's committed bytes of a Boolean table: 32 bytes per cycle, cycle-major, column `y` of
cycle `j` at bit `y % 8` of byte $32j + \lfloor y/8\rfloor$. Rust's sheet has 256 columns
(`SHEET_COLUMNS`, `crates/binary-jolt-arith/src/layout.rs::SHEET_COLUMNS`), column `y` is bit `y mod
64` of word $\lfloor y/64\rfloor$ of the row (`BitsRow`, `layout.rs::BitsRow`), and the opening
writes the rows in order and each word little-endian (`write_canonical`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::write_canonical`), so a row takes four
words (`ROW_WORDS`, `layout.rs::ROW_WORDS`), 32 bytes. Cost: Lean's runtime allocates the capacity
$32T$ only when $32T$ is a scalar `Nat`, at most `SIZE_MAX >> 1` (`lean_mk_empty_byte_array` in
`lean.h`), and otherwise aborts with an out-of-memory panic before any byte is written. When the
allocation succeeds, every `Nat` in the loop is at most $32T$ and so a scalar, and the cost is $32T$
calls of `tableByte` at $O(1)$ each, so $256T$ reads of `B`, written into the one `ByteArray`:
$O(1)$ scratch beyond the $32T$ output bytes. -/
def Committed.ofTable {T : Nat} (B : Fin T → Fin 256 → Bool) : Committed :=
  ⟨pushTableBytes B (32 * T) (ByteArray.emptyWithCapacity (32 * T))⟩

end BinaryJoltQed.Exec
