import BinaryJoltQed.Tests.Verifier.DerivedValues
import BinaryJoltQed.Exec.Defs.Derived

/-!
# The sparse public RAM values against Rust

`fixtures/derived_values.json` (read by `Tests/Verifier/DerivedValues.lean`) records, for the
counting loop at $a=5$ and the byte copy at $a=6$, the I/O mask interval, the words of the I/O
segments and the nonzero input words, as Rust's `PublicIoMemory` and
`CheckedInputs::input_words` hold them, with seeded points and the values of
`RamOutputCheck(IoMask)`, `RamOutputCheck(ValIo)` and `RamValEvaluation(RamInitialInput)`: the first
two from `RamOutputCheck::new(tau_out, p, checked.shared_io())` at $a_{\rm ram}$, the third from
`evaluate_words(checked, checked.input_words(), a_ram, p)`, with $p=x_{0:6}$; the generator
makes these calls and names the values in
`BinaryJoltQed/scripts/fixtures/generator/src/derived.rs::record`.

The test builds the runtime `IoMemory` from the record, grouping the (index, word) pairs of the
I/O words into maximal runs of consecutive indices, one segment per run. Then `ioMaskEval`,
`valIoEval` and `inputWordsEval` (`Exec/Defs/SparseIo.lean`) at the record's $a_{\rm ram}$ and
$p$, with `eqIndex` as the weight as `derivedValue` passes it, must give the three recorded
values.
-/

namespace BinaryJoltQed.Tests.Exec.SparseIoValues

open BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.DerivedValues

/-- The segments of (index, word) pairs in increasing index order: one segment per maximal run
of consecutive indices. -/
def segmentsOf (pairs : Array (UInt64 × UInt64)) : Array IoSegment :=
  pairs.foldl (fun acc (i, w) =>
    match acc.back? with
    | some s =>
      if s.start + s.words.size = i.toNat then acc.pop.push { s with words := s.words.push w }
      else acc.push ⟨i.toNat, #[w]⟩
    | none => acc.push ⟨i.toNat, #[w]⟩) #[]

/-- The runtime public I/O of a record. -/
def ioOf (r : Record) : IoMemory :=
  ⟨r.publicData.ioMask.1.toNat, r.publicData.ioMask.2.toNat, segmentsOf r.publicData.valIo⟩

/-- The three ids, in Rust's `Debug` form. -/
def ids : List String :=
  ["RamOutputCheck(IoMask)", "RamOutputCheck(ValIo)", "RamValEvaluation(RamInitialInput)"]

/-- The runtime values of the three ids at the record's points, for the public I/O `io`. -/
def values (r : Record) (io : IoMemory) : List F128 :=
  let a := r.widths.ram.sum
  let aRam := r.points.aRam.toArray
  let tab := liftTables (slicePt r.points.x.toArray 0 6)
  [ioMaskEval aRam io, valIoEval a (eqIndex aRam) tab io,
    inputWordsEval a (eqIndex aRam) tab r.inputRam]

/-- Fail unless every record's runtime values equal Rust's. -/
def check : Except String Unit := do
  for r in ← records do
    let rust := ids.map fun n => (r.derived.find? (·.1 == n)).map (·.2)
    unless (values r (ioOf r)).map some == rust do
      throw s!"{r.program}: the sparse RAM values differ from Rust's"

-- keep: (d) IoMask, ValIo and RamInitialInput from Rust's sparse I/O and input words against Rust's
-- values; mutation: moving the I/O mask end one word up fails this guard.
#guard check.toBool

end BinaryJoltQed.Tests.Exec.SparseIoValues
