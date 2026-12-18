import BinaryJoltQed.Protocol.Tables.Public
import BinaryJoltQed.Bytecode.Table.Configuration

/-!
# Defining odd addresses beyond the program text and excluding them from the final row

Under a configuration with `ap`, every bytecode row at or past the text extent sits one byte past
its text slot, at an odd PC. Rust builds this grid in
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::pc_at`. The verifier's PC and fall-through
lifts follow the same grid (`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry`). This
module defines both columns and the checked final row for every configuration and extent.
`Protocol/Tables/Aperture.lean` proves their properties.

The extent is the number of text slots, holes included. A row below the extent is a text row. A
row at or past it is in the odd tail when the configuration has `ap`.

## Main definitions

* `inOddTail`: whether a row sits at an odd PC.
* `pcAt`, `ftAt`: the PC and fall-through columns on valid and invalid rows, modulo `2^64`.
* `finalRowAt`: the checked final row, with the extent check `FinalPcPastExtent`.
-/

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol.Tables (PublicRows)

/-- Whether table row `index` lies in the odd tail: the configuration has `ap` and the row is at
or past the text extent `extent`. Such a row sits one byte past its text slot. Rust:
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::in_odd_tail`, on the grid that
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::for_configuration` builds. -/
def inOddTail (cfg : Configuration) (extent index : ℕ) : Bool :=
  cfg.ap && decide (extent ≤ index)

variable {a b : ℕ}

/-- The PC column at row `k`, on valid and invalid rows: $\mathrm{pc}_{\rm base}+4k$ modulo
$2^{64}$, plus one when the row is in the odd tail.

Rust computes this column as the PC lift of
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry`. That function first runs
`crates/binary-jolt-arith/src/bytecode/table.rs::Bytecode::check_aperture`, which requires a
4-aligned base. It then adds `k` to the slot base $\mathrm{pc}_{\rm base}/4$ above the two low
bits and drops the carry past bit 63. On an aligned base this is $\mathrm{pc}_{\rm base}+4k$
modulo $2^{64}$. The odd-tail bit lands in bit 0. Rust adds it only when the extent is below
$2^b$, which is exactly when some row of the table lies in the tail. -/
def pcAt (cfg : Configuration) (extent : ℕ) (pub : PublicRows a b) (k : Fin (2 ^ b)) :
    BitVec 64 :=
  pub.pcBase + BitVec.ofNat 64 (4 * k.val) +
    (if inOddTail cfg extent k.val then 1#64 else 0#64)

/-- The fall-through column at row `k`, on valid and invalid rows: `pcAt` plus four, modulo
$2^{64}$. Rust computes it as the fall-through lift of
`crates/binary-jolt-verifier/src/public/bytecode.rs::geometry`, from the next slot base
$\mathrm{pc}_{\rm base}/4+1$ with the same odd-tail bit as the PC. -/
def ftAt (cfg : Configuration) (extent : ℕ) (pub : PublicRows a b) (k : Fin (2 ^ b)) :
    BitVec 64 :=
  pcAt cfg extent pub k + 4#64

/-- The checked final row: `PublicRows.finalRow`, and `none` when that row lies in the odd tail.
Rust: `crates/binary-jolt-verifier/src/statement.rs::check_final_pc`, whose error
`FinalPcPastExtent` rejects a final PC whose slot is in the odd tail.

Rust checks alignment, then the base, then the odd tail, then the range. Every failure here is
`none`. The order therefore does not change the result. A slot past the range is never a row, and
`PublicRows.finalRow` already rejects it. -/
def finalRowAt (cfg : Configuration) (extent : ℕ) (pub : PublicRows a b) :
    Option (Fin (2 ^ b)) :=
  match pub.finalRow with
  | some row => if inOddTail cfg extent row.val then none else some row
  | none => none

end BinaryJoltQed.Full
