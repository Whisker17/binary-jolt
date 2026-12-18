import BinaryJoltQed.Tests.Verifier.DerivedValues
import BinaryJoltQed.Tests.Verifier.Initialized
import BinaryJoltQed.Verifier.Stages.Memory.Words

/-!
# Public RAM words against Rust's evaluations

`wordsEval` against the two fixtures that record Rust's evaluations of public RAM words:

* `fixtures/initialized.json` (family 2): each of the five programs records two image
  evaluations with a value, and `wordsEval` of `Admitted.imageWords` at each must give Rust's
  `public::ram_init::evaluate_words(checked, program.image(), a_ram, r_bit)`
  (`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate_words`). The test counts them
  and requires 10 in all. Each program also records two cases that Rust rejects with
  `PointsError::Dimension` before it evaluates any index, and the test skips them: a short
  address point, of length 2 where `InputEvaluation::new` expects 5
  (`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::new`), and a short bit
  point, of length 5 where `WordLift::point_weights` expects 6
  (`crates/binary-jolt-verifier/src/points.rs::WordLift::point_weights`, through
  `crates/binary-jolt-verifier/src/points.rs::WordLift::new_for_words`);
* `fixtures/derived_values.json`: for each of its two records, `wordsEval` of the input words
  (`CheckedInputs::input_words`,
  `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`) at $a_{\rm ram}$
  and $p = x[0..6]$ must give Rust's
  `RamValEvaluation(RamInitialInput)`, and `wordsEval` of the I/O words `val_io` there must give
  `RamOutputCheck(ValIo)`, which Rust sums from the I/O segments
  (`crates/binary-jolt-verifier/src/public/io.rs::val_io_with_first_segment`).

The checked cases hold no word at or past $2^{|a_{\rm ram}|}$, so a `#guard` checks on the first
derived record that `wordsEval` drops such a word, and that a changed input word changes the
value. The guard evaluates under a local `Inhabited` instance whose default is one, so that a
kernel which kept the index $2^{|a_{\rm ram}|}$ would read a nonzero out-of-bounds entry and
change the value instead of adding zero.

Every helper below is bounded by the fixture size: for $W$ words, $a$ address coordinates and
$R$ records, one evaluation costs $O(2^{\lceil a/2\rceil}+W)$ field operations
(`wordsEval`) and the checks make a fixed number of evaluations per record.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.Memory.Words

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures
open BinaryJoltQed.Tests.Verifier.DerivedValues (Record records)

/-- Sparse words with `Nat` indices: $O(W)$. -/
def natWords (ws : Array (UInt64 × UInt64)) : Array (Nat × UInt64) :=
  ws.map fun e => (e.1.toNat, e.2)

/-- The image evaluations of `initialized.json` with a value; return how many were checked.
Parsing the file, one admission per program, a scan of every recorded outcome, and
$O(2^{\lceil a/2\rceil}+W)$ field operations per evaluation with a value. -/
def checkImages : Except String Nat := do
  let mut checked := 0
  for record in ← arr (← body Initialized.text) "programs" do
    let name ← str record "name"
    let some entry := (← arr record "initialized")[0]? | throw s!"{name}: no initialized state"
    let adm ← admitted (← statement record) (← header record entry)
    for e in ← arr record "image_evals" do
      let .ok (.ok value) := Initialized.outcomeOf (← get e "rust") | continue
      let aRam ← (← arr e "a_ram").mapM fun c => do field (← c.getStr?)
      let rBit ← (← arr e "r_bit").mapM fun c => do field (← c.getStr?)
      unless wordsEval adm.imageWords aRam rBit == value do
        throw s!"{name}: the image evaluation differs from Rust"
      checked := checked + 1
  pure checked

/-- The recorded derived value `id` of `r`: one linear search, $O(D)$ for $D$ recorded values. -/
def derived (r : Record) (id : String) : Except String F128 :=
  match r.derived.find? (·.1 == id) with
  | some (_, v) => pure v
  | none => throw s!"{r.program}: no derived value {id}"

/-- The bit point $p = x[0..6]$ of `r`: a projection of the backing array and a copy of at most six
entries, $O(1)$. -/
def bitPoint (r : Record) : Array F128 := r.points.x.toArray.extract 0 6

/-- `wordsEval` of `words` at the address and bit points of `r`: $O(2^{\lceil a/2\rceil}+W)$
field operations. -/
def evalAt (r : Record) (words : Array (Nat × UInt64)) : F128 :=
  wordsEval words r.points.aRam.toArray (bitPoint r)

/-- The input and I/O evaluations of `derived_values.json`: loading and validating the file
(`records`), then two evaluations and two lookups per record. -/
def checkDerived : Except String Unit := do
  for r in ← records do
    unless evalAt r (natWords r.inputRam) == (← derived r "RamValEvaluation(RamInitialInput)") do
      throw s!"{r.program}: the input evaluation differs from Rust"
    unless evalAt r (natWords r.publicData.valIo) == (← derived r "RamOutputCheck(ValIo)") do
      throw s!"{r.program}: the I/O evaluation differs from Rust"

/-- Every value checks, and the image evaluations with a value number 10 in all (the fixture has
two per program; the count checks only the total): `checkImages` then `checkDerived`. -/
def check : Except String Unit := do
  let n ← checkImages
  unless n = 10 do throw s!"{n} image evaluations with a value, not 10"
  checkDerived

-- keep: (c) the word evaluation checked against Rust's recorded values
#eval fixtureCheck check

/-- On the first derived record: a word at index $2^{|a_{\rm ram}|}$ leaves the input value
unchanged, and an input word plus one changes it. The out-of-bounds default is one here (see the
module summary). Loading and validating `derived_values.json` (`records`), then four evaluations,
$O(2^{\lceil a/2\rceil}+W)$ field operations each. -/
def filterAndChange : Except String Bool := do
  let _ : Inhabited F128 := ⟨1⟩
  let some r := (← records)[0]? | throw "no derived record"
  let ev (words : Array (Nat × UInt64)) := wordsEval words r.points.aRam.toArray (bitPoint r)
  let words := natWords r.inputRam
  let some e := words[0]? | throw "no input word"
  let past := words.push (2 ^ r.points.aRam.size, 1)
  pure (ev past == ev words && ev (words.set! 0 (e.1, e.2 + 1)) != ev words)

-- keep: (a) indices past the address domain are dropped, and the value depends on the words
#guard filterAndChange == .ok true

end BinaryJoltQed.Tests.Verifier.Stages.Memory.Words
