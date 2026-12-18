import Lean.Data.Json
import BinaryJoltQed.Verifier.Admit

/-!
# Reading the generated fixtures

Readers for the JSON files of `fixtures/` that the fixture tests embed with `include_str`: the
hexadecimal and JSON fields, the trusted program, Rust's packed bytecode rows (`packedRows`), and
the statement and header of a program record of `fixtures/initialized.json`. The module also
compares duplex states (`checkState`) and gives the full list `cases` of (program, exponent)
cases that every fixture gate over the five programs must check. Every reader returns
`Except String`, so that a malformed file fails the test that reads it with a message.
`fixtureCheck` turns such a result into a command error, which fails the build.

`lakefile.toml` declares `fixtures/` as an input of the library `FixtureTests`, which holds the
modules that embed the files, so they rebuild when a fixture changes.
-/

namespace BinaryJoltQed.Tests.Verifier.Fixtures

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Decode

/-- The value of a hexadecimal digit. -/
def hexDigit (c : Char) : Except String Nat :=
  if '0' ≤ c ∧ c ≤ '9' then .ok (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then .ok (c.toNat - 'a'.toNat + 10)
  else .error s!"not a lowercase hexadecimal digit: {c}"

/-- The bytes of an even-length lowercase hexadecimal string. -/
def ofHex (s : String) : Except String ByteArray := do
  let cs := s.toList.toArray
  if cs.size % 2 ≠ 0 then throw s!"odd hexadecimal length {cs.size}"
  let mut out := ByteArray.emptyWithCapacity (cs.size / 2)
  for i in [0:cs.size / 2] do
    let hi ← hexDigit cs[2 * i]!
    let lo ← hexDigit cs[2 * i + 1]!
    out := out.push (16 * hi + lo).toUInt8
  pure out

/-- The natural number of a hexadecimal string, most significant digit first. -/
def natOfHex (s : String) : Except String Nat :=
  s.toList.foldlM (fun acc c => return 16 * acc + (← hexDigit c)) 0

/-- The field element of a hexadecimal string of 32 digits, Rust's `F128::to_raw` most
significant digit first: bit `i` of the integer is the coefficient of $X^i$. -/
def field (s : String) : Except String F128 := do
  unless s.length = 32 do throw s!"a field element has 32 hexadecimal digits: {s}"
  pure (BF128Ghash.ofBitVec (BitVec.ofNat 128 (← natOfHex s)))

/-- Field `k` of an object. -/
def get (j : Json) (k : String) : Except String Json := j.getObjVal? k

/-- Natural-number field `k`. -/
def nat (j : Json) (k : String) : Except String Nat := do (← get j k).getNat?

/-- Read a byte field and reject out-of-range integers. After JSON lookup, the check costs
at most linear time in the integer's bit length. -/
def byte (j : Json) (k : String) : Except String UInt8 := do
  let n ← nat j k
  if n < 256 then pure n.toUInt8 else throw s!"{k} = {n} is not a byte"

-- keep: (b) out-of-range fixture bytes previously wrapped to the low eight bits
#guard (byte (Json.mkObj [("xor", toJson 257)]) "xor").toOption.isNone

/-- Word field `k`, which must be below $2^{64}$. -/
def word (j : Json) (k : String) : Except String UInt64 := do
  let n ← nat j k
  if n < 2 ^ 64 then pure n.toUInt64 else throw s!"{k} = {n} is not a word"

/-- String field `k`. -/
def str (j : Json) (k : String) : Except String String := do (← get j k).getStr?

/-- The verdict field `result`, which Rust writes as `accept` or `reject`: whether Rust
accepted. Cost: O(1). -/
def verdict (j : Json) : Except String Bool := do
  match ← str j "result" with
  | "accept" => pure true
  | "reject" => pure false
  | other => throw s!"result {other} is neither accept nor reject"

/-- Array field `k`. -/
def arr (j : Json) (k : String) : Except String (Array Json) := do (← get j k).getArr?

/-- A JSON array of words. -/
def words (j : Json) : Except String (Array UInt64) := do
  (← j.getArr?).mapM fun x => do
    let n ← x.getNat?
    if n < 2 ^ 64 then pure n.toUInt64 else throw s!"{n} is not a word"

/-- Parse an embedded file and return its `fixtures` body. -/
def body (text : String) : Except String Json := do
  get (← Json.parse text) "fixtures"

/-- The cases of families 2 and 4, in the generator's order: each program of
`support::PROGRAMS` (`crates/binary-jolt-prover/src/test_programs.rs::PROGRAMS`) at each trace
exponent of `LOG_TS`. The gates compare the cases they checked with this list, so a duplicated or
dropped case fails even when the count stays the same. -/
def cases : List (String × Nat) :=
  ["counting_loop", "byte_copy", "calls_returns", "shift_xor", "branch_ladder"].flatMap
    fun name => [6, 8, 10].map (name, ·)

/-- Fail unless `checked` is exactly `cases`. -/
def checkCases (what : String) (checked : List (String × Nat)) : Except String Unit :=
  unless checked = cases do throw s!"checked the {what} {checked}, not {cases}"

/-- The program record of `initialized.json` named `name`. -/
def programNamed (initialized : Json) (name : String) : Except String Json := do
  for p in ← arr initialized "programs" do
    if (← str p "name") = name then return p
  throw s!"no program {name}"

/-- The bytecode rows of a program record, in the field order of `BytecodeRows`. Every selector
mask must fit its width in `BytecodeRows` (`Verifier/Types.lean`): 8 bits for `ShiftKind` and
`KeyKind`, 16 for `AccessKind`, 32 for the register masks and 3 for the flags. A bit past the
width would be dropped by `PublicData.toRows`, and a flag past a byte would wrap when narrowed
to `UInt8`, so each width is checked before anything is narrowed. -/
def rows (j : Json) : Except String BytecodeRows := do
  let r ← get j "rows"
  let f k := do words (← get r k)
  let masked (k : String) (bits : Nat) : Except String (Array UInt64) := do
    let ws ← f k
    unless ws.all (·.toNat < 2 ^ bits) do throw s!"a row's {k} has a bit past its {bits} bits"
    pure ws
  pure ⟨← f "imm", ← f "pc_imm", ← f "variant", ← masked "shift_kind" 8,
    ← masked "access_kind" 16, ← masked "key_kind" 8, ← masked "rs1_ra" 32,
    ← masked "rs2_ra" 32, ← masked "rd_wa" 32, (← masked "flags" 3).map (·.toUInt8)⟩

-- CHECK: BinaryJoltQed/scripts/fixtures/generator/src/runs.rs::admitted_inputs stores
-- the program metadata's entry PC in the JSON field `statement.entry_pc`.
/-- The program of a program record, with the entry PC from Rust's preprocessing.
`crates/binary-jolt-verifier/src/program.rs::describe` -/
def program (record : Json) : Except String TrustedProgram := do
  let p ← get record "program"
  let image ← (← arr p "image").mapM fun e => do
    let ws ← words e
    if h : ws.size = 2 then pure (ws[0], ws[1]) else throw "an image entry is not a pair"
  let bytes ← ofHex (← str p "digest")
  let digest : Vector UInt8 32 ← if h : bytes.data.size = 32 then pure ⟨bytes.data, h⟩
    else throw "the digest is not 32 bytes"
  match TrustedProgram.ofRows (← nat p "log_K_bytecode") (← word p "pc_base")
      (← word (← get record "statement") "entry_pc") (← word p "lowest_address") (← rows p)
      image with
  | .ok program =>
    unless program.digest = digest do throw "the public program digest differs from Rust"
    pure program
  | .error e => throw s!"ofRows rejects the program: {repr e}"

/-- Rust's packed bytecode rows of a program record (`PublicProgram::rows`,
`crates/binary-jolt-verifier/src/program.rs::rows`), row by row, each the four words of a
`BitsRow` (`crates/binary-jolt-arith/src/layout.rs::BitsRow`), lane `y` at bit `y % 64` of word `y /
64`. Rust stores one row per bytecode index, so there must be exactly $2^b$ rows, $b$ the record's
`log_K_bytecode`. -/
def packedRows (record : Json) : Except String (Array (Vector UInt64 4)) := do
  let p ← get record "program"
  let b ← nat p "log_K_bytecode"
  let rows ← (← arr p "packed_rows").mapM fun r => do
    let ws ← words r
    if h : ws.size = 4 then pure ⟨ws, h⟩ else throw "a packed row is not four words"
  unless rows.size = 2 ^ b do throw s!"{rows.size} packed rows, not 2^{b}"
  pure rows

/-- `j` with the last entry of its array field `k` removed, for the truncation tests. -/
def dropLast (j : Json) (k : String) : Except String Json := do
  pure (j.setObjVal! k (Json.arr (← arr j k).pop))

/-- The memory layout of 18 words, in the order of `MemoryLayout`. -/
def memoryLayout (j : Json) : Except String MemoryLayout := do
  let w ← words j
  if h : w.size = 18 then
    pure ⟨w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12],
      w[13], w[14], w[15], w[16], w[17]⟩
  else throw "the memory layout is not 18 words"

/-- The public program and device shared by all runs of a program record. -/
def statement (record : Json) : Except String Statement := do
  let s ← get record "statement"
  pure ⟨← program record, ← memoryLayout (← get s "memory_layout"),
    ← ofHex (← str s "inputs"), ← ofHex (← str s "outputs"), ← (← get s "panic").getBool?⟩

/-- The initialization fixture stores the trace exponent per run and the other
header words per program. It has no commitment bytes. -/
def header (record run : Json) : Except String Header := do
  let h ← get record "header"
  pure ⟨← byte run "log_T", ← byte h "log_K_ram", ← word h "final_pc", ByteArray.empty⟩

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent reads the
-- exponent from the proof before any trace-dependent dimension.
/-- Decode the proof's header and compare its trace exponent with Rust's recorded value. -/
def runHeader (run : Json) (proof : ByteArray) : Except String (Header × Nat) := do
  let some (decoded, offset) := (Decode.fixtureHeader proof).toOption
    | throw "the header does not decode"
  unless decoded.logT.toNat = (← nat run "log_T") do
    throw "the proof's trace exponent differs from the recorded run"
  pure (decoded, offset)

/-- Fail unless the duplex state equals the recorded `state` (`LaneInspection`). -/
def checkState (what : String) (d : Duplex) (state : Json) : Except String Unit := do
  let lanes ← (← arr state "lanes").mapM fun l => do natOfHex (← l.getStr?)
  let expected := (lanes, ← nat state "absorb_pos", ← nat state "squeeze_pos")
  let actual := (d.lanes.map (·.toNat), d.absorbed, d.squeezed)
  unless actual == expected do throw s!"{what}: the state differs"

/-- Admission of a statement and header, with the error rendered. -/
def admitted (s : Statement) (h : Header) : Except String Admitted :=
  match admit s h with
  | .ok adm => pure adm
  | .error (.decode e) => throw s!"admission: decode {repr e}"
  | .error (.admission e) => throw s!"admission: {repr e}"
  | .error (.payload e) => throw s!"admission: payload {repr e}"

/-- The preamble state of an admitted statement. -/
def preambleOf (adm : Admitted) : Except String Duplex :=
  match adm.preamble with
  | .ok d => pure d
  | .error _ => throw "the preamble does not encode"

/-- The transcript of the generator's `fixed_transcript seed`: the snapshot commit session with
the one-word instance `seed` (`crates/binary-jolt-verifier/src/transcript/session.rs::snapshot_commit`). -/
def fixedTranscript (seed : UInt64) : Duplex :=
  (Duplex.init snapshotCommitSessionId).absorb (encodeAll [.word seed])

/-- Run a fixture check at elaboration time; a failure is a command error. -/
def fixtureCheck (check : Except String Unit) : IO Unit :=
  match check with
  | .ok () => pure ()
  | .error e => throw (IO.userError e)

end BinaryJoltQed.Tests.Verifier.Fixtures
