import BinaryJoltQed.Tests.Exec.Fetched
import BinaryJoltQed.Exec.Defs.Chunks

/-!
# Chunk openings on Rust's runs

The fifteen standard runs of `fixtures/runs/`, read as executable inputs as in `Tests/Exec/Fetched.lean` (the
committed rows are the run's trace table). One fixture check asserts on each run, at the first and
the last cycle, that the bytecode and mirror chunk openings at Boolean points are the indicators of
the digits of Rust's entry and final PC rows, and the flipped openings those of the complemented
digits; that the RAM chunks select one word, whose digits the RAM chunk openings indicate; that
`ramRa` is one at that word and zero at its neighbour; and, at log_T 6, that the position chunks are
one-hot. Points of the wrong length, chunk indices past the layout and a non-chunk id open to
`none`. At log_T 6 every digit is checked; at log_T 8 and 10, the expected digit and its neighbour
only.

In detail, at the first and the last cycle of each run:

* `bytecodeRaChunk i` and `mirrorChunk i` at the Boolean point (digit `v`, cycle) are one exactly
  at digit `i` of the row of Rust's PC at that cycle (the program's entry PC, the header's final
  PC), and `mirrorFlip i` is one exactly at the complement of that digit;
* the RAM chunks select one word address, which the test reads from `supportRows`;
  `ramRaChunk i` and `mirrorChunk` of RAM chunk `i` are one exactly at its digit `i`, and
  `ramRa` at the Boolean point (address, cycle) is one at that address and zero at its neighbour;
* at log_T 6, the test counts one set digit per position chunk at those two cycles;
* a point of the wrong length opens to `none`, and so do a chunk index past the layout at the
  point length of its family's last chunk (the chunk a clamped index would open) and `.pc`, a
  non-chunk id, at its own point length of 6 bit coordinates and the cycle coordinates.
-/

namespace BinaryJoltQed.Tests.Exec.Chunks

open Lean BinaryJoltQed.Exec BinaryJoltQed.Protocol
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Exec.Fetched

/-- The digits of `k` by the chunk widths, least significant first. -/
def digitsOf : List (Nat × Nat) → Nat → List Nat
  | [], _ => []
  | (_, w) :: cs, k => k % 2 ^ w :: digitsOf cs (k / 2 ^ w)

/-- The digits checked at a chunk of width `w` with expected digit `d`. -/
def checkedDigits (r : Run) (w d : Nat) : List Nat :=
  if r.logT = 6 then List.range (2 ^ w) else [d, d ^^^ 1]

/-- The opening of chunk id `v` (`label`, width `w`) at (digit `x`, cycle `j`) is one exactly at `x = d`. -/
def checkIndicator (r : Run) (label : String) (v : VirtualPolynomial) (w d j : Nat) :
    Except String Unit := do
  for x in checkedDigits r w d do
    let u := boolPoint w x ++ boolPoint r.logT j
    unless openChunks r.inp v u = some (ofBit (x = d)) do
      throw s!"{r.name}: {label} at digit {x} of cycle {j} is not the indicator of {d}"

/-- The bytecode chunks at cycle `j`, whose Rust PC is `pc`. -/
def checkBytecode (r : Run) (j : Nat) (pc : UInt64) : Except String Unit := do
  let chunks := r.inp.widths.bytecodeChunks
  let mut c := 0
  for (i, (_, w), d) in (List.range chunks.length).zip (chunks.zip (digitsOf chunks (rowOf r pc))) do
    checkIndicator r s!"bytecodeRaChunk {i}" (.bytecodeRaChunk i) w d j
    if w != 1 then
      checkIndicator r s!"mirrorChunk {c}" (.mirrorChunk c) w d j
      checkIndicator r s!"mirrorFlip {c}" (.mirrorFlip c) w (2 ^ w - 1 - d) j
      c := c + 1

/-- The RAM chunks and `ramRa` at cycle `j`. -/
def checkRam (r : Run) (j : Nat) : Except String Unit := do
  let chunks := r.inp.widths.ramChunks
  let [k] := supportRows r.inp.committed j chunks
    | throw s!"{r.name}: cycle {j} does not select one RAM word"
  let mut c := (certifiedIndices r.inp.widths.bytecodeChunks).length
  for (i, (_, w), d) in (List.range chunks.length).zip (chunks.zip (digitsOf chunks k)) do
    checkIndicator r s!"ramRaChunk {i}" (.ramRaChunk i) w d j
    if w != 1 then
      checkIndicator r s!"mirrorChunk {c}" (.mirrorChunk c) w d j
      c := c + 1
  let a := r.inp.widths.logKRam
  for (x, bit) in [(k, true), (k ^^^ 1, false)] do
    unless openChunks r.inp .ramRa (boolPoint a x ++ boolPoint r.logT j) = some (ofBit bit) do
      throw s!"{r.name}: ramRa at word {x} of cycle {j} is not {bit}"

/-- Each position chunk is one at exactly one digit of cycle `j`. -/
def checkPositions (r : Run) (j : Nat) : Except String Unit := do
  let n := (certifiedIndices r.inp.widths.constraintChunks).length - 2
  for c in [n, n + 1] do
    let ones := (List.range 8).filter fun x =>
      openChunks r.inp (.mirrorChunk c) (boolPoint 3 x ++ boolPoint r.logT j) = some 1
    let zeros := (List.range 8).filter fun x =>
      openChunks r.inp (.mirrorChunk c) (boolPoint 3 x ++ boolPoint r.logT j) = some 0
    unless ones.length = 1 ∧ zeros.length = 7 do
      throw s!"{r.name}: position chunk {c} of cycle {j} is not one-hot"

/-- A point at cycle 0 for the last chunk of `cs`: its width, then the cycle coordinates. -/
def lastChunkPoint (r : Run) (cs : List (Nat × Nat)) : Array Verifier.Transcript.F128 :=
  boolPoint ((cs.getLast?.map (·.2)).getD 0) 0 ++ boolPoint r.logT 0

/-- The openings that are `none`. Each index past the layout is opened at the point length of
its family's last chunk, so that the check fails if an opening clamps the index to that chunk. -/
def checkNone (r : Run) : Except String Unit := do
  let w := r.inp.widths
  let past := (certifiedIndices w.constraintChunks).length
  unless openChunks r.inp (.bytecodeRaChunk w.bytecode.length)
        (lastChunkPoint r w.bytecodeChunks) = none ∧
      openChunks r.inp (.ramRaChunk w.ram.length) (lastChunkPoint r w.ramChunks) = none ∧
      openChunks r.inp (.mirrorChunk past) (lastChunkPoint r w.constraintChunks) = none ∧
      openChunks r.inp (.mirrorFlip past) (lastChunkPoint r w.constraintChunks) = none ∧
      openChunks r.inp .ramRa (boolPoint r.logT 0) = none ∧
      openChunks r.inp (.ramRaChunk 0) (boolPoint r.logT 0) = none ∧
      openChunks r.inp .pc (boolPoint 6 0 ++ boolPoint r.logT 0) = none do
    throw s!"{r.name}: an opening outside the chunk ids or points opens"

/-- All checks on every run, with the cases checked. -/
def check : Except String Unit := do
  let mut checked := []
  for r in ← runs do
    let last := 2 ^ r.logT - 1
    for (j, pc) in [(0, r.adm.program.entryPc), (last, r.adm.finalPc)] do
      checkBytecode r j pc
      checkRam r j
      if r.logT = 6 then checkPositions r j
    checkNone r
    checked := checked ++ [(r.name.splitOn " " |>.head!, r.logT)]
  checkCases "chunks" checked

-- keep: (d) on Rust's trace tables the chunk openings are the indicators of the digits of
-- Rust's entry and final PC rows and of the selected RAM word, and ramRa is their product
#eval fixtureCheck check

end BinaryJoltQed.Tests.Exec.Chunks
