import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Schedule
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# The opened positions of a level

An exact level opens every position of its domain. A Johnson level draws its positions from the
transcript. Rust squeezes four bytes per query and reads them as little-endian 32-bit words.
Each drawn field element gives 16 bytes, which make four words. The low `d` bits of each word
pick a position in the level's domain of $2^d$ positions. The verifier sorts the positions and
removes repeats.

`Commitment/Whir/Positions.lean` proves that these computations equal the reference rule
`positionsSpec` of `Spec/Formulas`.

## Main definitions

* `wordsOf`: the 32-bit words of the drawn field elements.
* `positionsOf`: the sorted distinct positions of a Johnson level.
* `Level.positions`: the opened positions of any level.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The 32-bit query words of the position draws, four per draw and low word first. Word `j`
of a draw is its raw 128-bit value shifted right by $32j$ bits, modulo $2^{32}$. These are the
little-endian words of the draw's 16 little-endian bytes.
`crates/binary-jolt-verifier/src/whir/challenge.rs::query_words`,
`crates/binary-jolt-verifier/src/commitment.rs::squeeze_bytes` -/
def wordsOf (draws : Array F128) : Array UInt32 :=
  draws.flatMap fun draw =>
    let raw := draw.toBitVec.toNat
    #[0, 1, 2, 3].map fun j => (raw >>> (32 * j)).toUInt32

/-- The opened positions of a Johnson level with $2^{\mathrm{logDomain}}$ positions and
`queries` queries. The rule takes the first `queries` words of the draws, keeps the low
`logDomain` bits of each, sorts them and removes repeats. Rust rejects zero queries with a
shape error and a `logDomain` above 32 with a length overflow. A valid schedule excludes both.
Lean therefore has neither error.
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_positions`,
`crates/binary-jolt-verifier/src/whir/challenge.rs::project_sampled_positions` -/
def positionsOf (logDomain queries : Nat) (draws : Array F128) : Array Nat :=
  let positions := ((wordsOf draws).extract 0 queries).toList.map fun word =>
    word.toNat % 2 ^ logDomain
  (positions.mergeSort (· ≤ ·)).eraseReps.toArray

/-- The opened positions of `level` given the position draws `draws`. An exact level opens
every position and reads no draw. A Johnson level opens `positionsOf` its draws.
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_positions`,
`crates/binary-jolt-verifier/src/whir/challenge.rs::project_positions` -/
def Level.positions (level : Level) (draws : Array F128) : Array Nat :=
  match level.kind with
  | .exact => Array.range (2 ^ level.d)
  | .johnson queries _ => positionsOf level.d queries draws

end BinaryJoltQed.Verifier.Whir
