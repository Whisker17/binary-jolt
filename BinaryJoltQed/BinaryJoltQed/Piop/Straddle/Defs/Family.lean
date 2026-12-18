import BinaryJoltQed.Cycle.Straddle
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# The flag catalogue of straddling loads and stores

A flag identifies the access kind and the byte offset of a record. The verifier allocates
one column per flag. The router and the record reduction use the same order of kinds.

## Main definitions

* `Family.kinds` lists the access kinds of each family in catalogue order.
* `StraddlePair` gives the kind and offset of a straddling access.
* `Family.pairs` and `Family.flagCount` determine the order and number of flag columns.
* `Family.hasValue` selects the flags whose records contribute a value to the link.

## Main results

`Spec/Statements/Machine.lean` states how the verifier recovers records from their columns.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open BinaryJoltQed.Bytecode

/-- The two straddle families, in the order Rust lists them (`Family::ALL`): the load family
before the store family. A load family record reads two words; a store family record also writes
them.
`crates/binary-jolt-arith/src/straddle.rs::Family` -/
inductive Family where
  /-- The family `StraddleLoad` of straddling loads, on the read port. -/
  | load
  /-- The family `StraddleStore` of straddling stores, on the read-write port. -/
  | store
  deriving DecidableEq, Repr

/-- The access kinds of a family, in catalogue order.
`crates/binary-jolt-arith/src/straddle.rs::Family::kinds` -/
def Family.kinds : Family → List AccessKind
  | .load => [.LH, .LHU, .LW, .LWU, .LD, .LOAD2_X0, .LOAD4_X0, .LOAD8_X0]
  | .store => [.SH, .SW, .SD]

end BinaryJoltQed.Piop.Straddle

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Verifier.Transcript (F128)

/-- A straddling pair: an access kind and the byte offset $o$ of its first byte in the first
word. A record's flag selects one pair.
`crates/binary-jolt-arith/src/straddle.rs::Pair` -/
structure StraddlePair where
  /-- The access kind $k$. -/
  kind : AccessKind
  /-- The byte offset $o$, with $o < 8 < o + w$ for the width $w$ of `kind`. -/
  offset : ℕ
  deriving DecidableEq, Repr

end BinaryJoltQed.Piop.Reduce.Ports

namespace BinaryJoltQed.Piop.Straddle

open BinaryJoltQed.Bytecode

/-- **The flag catalogue of a family**: its kinds in catalogue order, each with the offsets
$9 - w, \ldots, 7$ at which it straddles, ascending. The position of a pair in this list is its
flag index. A load family has 26 flags and a store family 11.
`crates/binary-jolt-arith/src/straddle.rs::Family::pairs` -/
def Family.pairs (family : Family) : List Reduce.Ports.StraddlePair :=
  family.kinds.flatMap fun kind =>
    ((List.range 8).filter fun offset => straddles kind.width offset).map fun offset =>
      ⟨kind, offset⟩

/-- The number $F$ of flags of a family, one per straddling pair. -/
def Family.flagCount (family : Family) : ℕ :=
  family.pairs.length

/-- The pair of flag `flag`. -/
def Family.pair (family : Family) (flag : Fin family.flagCount) : Reduce.Ports.StraddlePair :=
  family.pairs.get flag

/-- Whether the pair of a flag has a value form: every store pair, and every load pair whose
kind does not discard its result.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::value_form` at `9780f8d31a` -/
abbrev Family.hasValue (family : Family) (flag : Fin family.flagCount) : Prop :=
  family = Family.store ∨ (family.pair flag).kind.discards = false

end BinaryJoltQed.Piop.Straddle

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Verifier.Transcript (F128)

/-- The record and router checks use the same catalogue of straddling accesses.
`crates/binary-jolt-arith/src/straddle.rs::Family` -/
abbrev StraddleFamily := Straddle.Family

/-- Straddling loads read two old words. -/
@[match_pattern] abbrev StraddleFamily.load : StraddleFamily := Straddle.Family.load

/-- Straddling stores read and update two old words. -/
@[match_pattern] abbrev StraddleFamily.store : StraddleFamily := Straddle.Family.store

/-- The access kinds in the order used by the router. -/
abbrev StraddleFamily.kinds (family : StraddleFamily) : List AccessKind :=
  Straddle.Family.kinds family

/-- The kind and offset of each flag in a record. -/
abbrev StraddleFamily.pairs (family : StraddleFamily) : List StraddlePair :=
  Straddle.Family.pairs family

/-- The number of flag columns in the record table. -/
abbrev StraddleFamily.flagCount (family : StraddleFamily) : ℕ :=
  Straddle.Family.flagCount family

/-- The kind and offset selected by a flag. -/
abbrev StraddleFamily.pair (family : StraddleFamily) (flag : Fin family.flagCount) : StraddlePair :=
  Straddle.Family.pair family flag

end BinaryJoltQed.Piop.Reduce.Ports
