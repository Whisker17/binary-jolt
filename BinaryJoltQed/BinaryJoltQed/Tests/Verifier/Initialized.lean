import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Image
import BinaryJoltQed.Refinement.Relation

/-!
# Initialized states

Fixture family 2 (`fixtures/initialized.json`): the five small test programs `PROGRAMS` of
`crates/binary-jolt-prover/src/test_programs.rs::PROGRAMS` as public programs, at trace exponents 6,
8 and 10. For each program and exponent, 15 standard cases in all, the test builds the trusted program with
`TrustedProgram.ofRows` from Rust's rows, image and entry PC and checks the computed digest against Rust's.
After checking the rows and the header, the test verifies that the preamble of `Admitted`
equals Rust's state after the session id and the statement instance, and that the
session id and instance bytes number Rust's initialization byte count. At the same cases,
`imageEvalPublic` gives Rust's outcome of
`public::ram_init::evaluate_words(checked, program.image(), a_ram, r_bit)`, as `memory.value`
calls it
(`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`),
at the recorded points: the value at points of the right dimensions, and Rust's `Dimension`
error at an address point too short for the largest image index and at a bit point of five
coordinates. The cases must include a value of a nonempty image, a `Dimension` error at such a
short address point, and a `Dimension` error at a bit point of the wrong length after an address
point of the right length. A `#guard` checks that `packedRows` fills each program's exponent and
rejects a dropped row.

For each program, the test also decodes the image bytes from the entry PC through the final PC.
These are the source instructions that feed Rust's lowering
(`crates/binary-jolt-prover/src/test_programs.rs::least_bytecode`). The test uses the row to suggest
candidates and selects the instruction that decodes from the image. It checks `CodeAt` for that
instruction and compares its `rowOf` with the corresponding Rust row. In `calls_returns`, the
instruction at row 19 must be `FENCE`.
-/

namespace BinaryJoltQed.Tests.Verifier.Initialized

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures
open BinaryJoltQed.Rv64i (CodeAt Instr SourceDecodes Word rowOf toRiscv)
open BinaryJoltQed.Run (candidates storedRow)
open LeanRV64D (regidx)

/-- `fixtures/initialized.json`. -/
def text : String := include_str "../../../fixtures/initialized.json"

/-- Rust's recorded outcome of an image evaluation. -/
def outcomeOf (j : Json) : Except String (Except ImageEvalError F128) := do
  match j.getObjVal? "value" with
  | .ok v => pure (.ok (← field (← v.getStr?)))
  | .error _ =>
    match ← str j "error" with
    | "Dimension" => pure (.error (.dimension (← nat j "expected") (← nat j "actual")))
    | "Index" => pure (.error (.index (← nat j "index") (← nat j "variables")))
    | e => throw s!"unknown image evaluation error {e}"

/-- The two outcomes are equal. -/
def sameOutcome : Except ImageEvalError F128 → Except ImageEvalError F128 → Bool
  | .ok a, .ok b => a == b
  | .error a, .error b => a == b
  | _, _ => false

/-- What the image cases of a program cover: a value of a nonempty image, and Rust's
`Dimension` error at an address point too short for the largest image index and at a bit point
of the wrong length. -/
structure ImageCover where
  /-- A value of a nonempty image. -/
  value : Bool := false
  /-- A `Dimension` error at an address point too short for the largest image index. -/
  shortAddress : Bool := false
  /-- A `Dimension` error at a bit point of the wrong length, after an address point of the
  right length. -/
  shortBit : Bool := false

/-- The cases that either cover covers. -/
def ImageCover.or (a b : ImageCover) : ImageCover :=
  ⟨a.value || b.value, a.shortAddress || b.shortAddress, a.shortBit || b.shortBit⟩

/-- Every kind is covered. -/
def ImageCover.all (c : ImageCover) : Bool := c.value && c.shortAddress && c.shortBit

/-- Check the image evaluations of `record` against `imageEvalPublic adm`. Each case parses
its coordinates and recorded result. At valid dimensions the evaluator scans the sparse
image and uses $O(a+1)$ field operations per image word for address width $a$. A dimension
error can also require one image scan to classify the case. -/
def checkImage (what : String) (adm : Admitted) (record : Json) : Except String ImageCover := do
  let mut cover : ImageCover := {}
  for e in ← arr record "image_evals" do
    let aRam ← (← arr e "a_ram").mapM fun c => do field (← c.getStr?)
    let rBit ← (← arr e "r_bit").mapM fun c => do field (← c.getStr?)
    let rust ← outcomeOf (← get e "rust")
    let lean := imageEvalPublic adm aRam rBit
    unless sameOutcome lean rust do throw s!"{what}: the image evaluation differs from Rust"
    if lean matches .ok _ && adm.program.image.size > 0 then cover := { cover with value := true }
    let dimension := rust matches .error (.dimension _ _)
    if dimension && adm.program.image.any (2 ^ aRam.size ≤ ·.1.toNat) then
      cover := { cover with shortAddress := true }
    if dimension && aRam.size = adm.logKRam && rBit.size ≠ 6 then
      cover := { cover with shortBit := true }
  pure cover

deriving instance DecidableEq for regidx, RiscvInstruction

/-- Decode the source word, using the row to suggest operands. Cost: one word decode and
one comparison of decoded instructions per candidate (at most 53 in this test). -/
private def decodeSource (bits : BitVec 32) (options : List Instr) :
    Option {i : Instr // SourceDecodes bits i} :=
  if hs : bits = Decode.joltSuccessWord then
    some ⟨.success, by simpa [SourceDecodes] using hs⟩
  else
    match hd : Decode.joltDecode bits 0 with
    | none => none
    | some r =>
      options.findSome? fun i =>
        if hr : toRiscv i = some r then
          some ⟨i, by
            have hn : i ≠ .success := by
              intro he
              simp [he, toRiscv] at hr
            unfold SourceDecodes
            rw [ite_eq_right hn]
            exact ⟨r, hr, hd⟩⟩
        else none

attribute [- instance] instDecidableEqRegidx_binaryJoltQed instDecidableEqRiscvInstruction

/-- Read one byte from the Rust fixture's sparse little-endian image. Cost: one linear search
of the image words and one shift. -/
private def imageByte (adm : Admitted) (address : Nat) : Option (BitVec 8) := do
  let base := adm.lowestAddress.toNat
  if address < base then none else
    let offset := address - base
    let (_, word) ← adm.program.image.find? (·.1.toNat = offset / 8)
    pure ((word.toBitVec >>> (8 * (offset % 8))).setWidth 8)

/-- Decode four bytes of an uncompressed instruction in executable RAM. Cost: four calls
to `image` and at most one `decodeSource`. -/
private def sourceAt (image : Nat → Option (BitVec 8)) (pc : Word) (options : List Instr) :
    Option {i : Instr // CodeAt image pc i} :=
  let p := pc.toNat
  match h0 : image p, h1 : image (p + 1), h2 : image (p + 2), h3 : image (p + 3) with
  | some b0, some b1, some b2, some b3 =>
    if h : (b1 ++ b0 : BitVec 16).extractLsb 1 0 = 0b11#2 ∧
        JoltISA.RAM_START_ADDRESS ≤ p ∧ p + 4 ≤ 2 ^ 64 then
      (decodeSource (b3 ++ b2 ++ (b1 ++ b0)) options).map fun ⟨i, hi⟩ =>
        ⟨i, b0, b1, b2, b3, h0, h1, h2, h3, h.1, hi, h.2⟩
    else none
  | _, _, _, _ => none

/-- Check that the source text lowers to the public rows, including the invalid padding.
The fixture's source text runs from entry through the final PC
(`crates/binary-jolt-prover/src/test_programs.rs::program_words_fixture_with_facts`).
The check visits every public row. For each source instruction it performs four linear
searches of the sparse image, one decode, at most 53 candidate comparisons and one lowering.
With $R$ rows, $S$ source instructions and $I$ image words, this takes $O(R+SI)$ time. -/
private def checkSource (name : String) (adm : Admitted) : Except String Unit := do
  let pub := adm.pub
  unless pub.pcBase = pub.entry do
    throw s!"{name}: the rows do not start at the source entry"
  let rowCount := 2 ^ adm.logKBytecode
  if name = "calls_returns" && rowCount ≤ 19 then
    throw "calls_returns: the rows omit FENCE"
  for k in List.finRange rowCount do
    let pc := pub.pc k
    let row := storedRow pub k
    let src ← if pc.toNat ≤ pub.final.toNat then do
      unless pc.toNat % 4 = 0 do throw s!"{name}: unaligned source PC {pc}"
      let some i := sourceAt (imageByte adm) pc (candidates adm.lowestAddress.toBitVec row)
        | throw s!"{name}: the image does not contain RV64I code at {pc}"
      pure (some i.val)
    else pure none
    let expected := if pub.valid k then some row else none
    unless src.map (rowOf adm.lowestAddress.toBitVec pc) = expected do
      throw s!"{name}: the source instruction lowers to a different row at {pc}"
    if name = "calls_returns" && k.val = 19 then
      unless src = some .fence do throw "calls_returns: row 19 does not contain FENCE"

/-- Check one program record at every trace exponent; return the cases checked and the
kinds of image cases it covers. Each of the three standard exponents builds and admits one
statement, runs `checkImage`, and encodes the instance and checks the preamble in time linear
in the public I/O bytes. `checkSource` runs once at exponent 6 and searches the sparse image
up to four times per source instruction. -/
def checkProgram (record : Json) : Except String (List (String × Nat) × ImageCover) := do
  let name ← str record "name"
  let mut checked := []
  let mut cover : ImageCover := {}
  for entry in ← arr record "initialized" do
    let adm ← admitted (← statement record) (← header record entry)
    let logT := adm.logT
    if logT = 6 then checkSource name adm
    let c ← checkImage s!"{name} at log_T {logT}" adm record
    cover := cover.or c
    checkState s!"{name} at log_T {logT}" (← preambleOf adm) (← get entry "state")
    let some inst := adm.instance.bytes.toOption | throw s!"{name}: the instance does not encode"
    unless 32 + inst.size = (← nat entry "initialization_bytes") do
      throw s!"{name} at log_T {logT}: the initialization byte count differs"
    checked := checked ++ [(name, logT)]
  pure (checked, cover)

/-- Every program at every exponent: the 15 states of `cases`, and image cases of every kind. -/
def check : Except String Unit := do
  let mut checked := []
  let mut cover : ImageCover := {}
  for record in ← arr (← body text) "programs" do
    let (c, programCover) ← checkProgram record
    checked := checked ++ c
    cover := cover.or programCover
  checkCases "states" checked
  unless cover.all do
    throw "the image cases miss a nonempty image, a short address point or a short bit point"

-- keep: (c) admission, preamble, image evaluation and image decoding checked against Rust
#eval fixtureCheck check

/-- `packedRows` of every program record, with the last row of the first record dropped when
`drop` holds. -/
def packedRowCounts (drop : Bool) : Except String (List Nat) := do
  let programs ← arr (← body text) "programs"
  let programs ← if drop then do
      let p ← get programs[0]! "program"
      pure (programs.set! 0 (programs[0]!.setObjVal! "program" (← dropLast p "packed_rows")))
    else pure programs
  programs.toList.mapM fun r => do pure (← packedRows r).size

-- keep: (a) the packed rows fill each program's exponent, and a dropped row is rejected
#guard packedRowCounts false == .ok [8, 32, 32, 32, 32] && !(packedRowCounts true).toBool

end BinaryJoltQed.Tests.Verifier.Initialized
