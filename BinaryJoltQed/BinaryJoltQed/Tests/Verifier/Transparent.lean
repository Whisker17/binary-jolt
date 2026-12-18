import BinaryJoltQed.Tests.Verifier.Runs
import BinaryJoltQed.Verifier.Commitment.Transparent

/-!
# The transparent commitment and the committed openings

Two groups of tests. First, `#guard` tests of `openCommitted` at Boolean points of a 4-row table
against the bits read from its bytes, one per opening family. Second, fixture family 4 through
`transparentBits`: for each of the 15 standard runs of `fixtures/runs/`, the record's `verifyCommit` from
the preamble reaches Rust's state after the first event and returns the retained commitment
state. The record's `verifyOpening` uses that state to accept Rust's request and table and rejects
ten tampered requests or tables with the error of Rust's first failing check. The column sums at
the row point are Rust's 256 column values, and eight column openings and `ShouldBranch` agree
with Rust's values.

The committed openings of `Exec/Defs/Committed.lean` at Boolean points, on a 4-row table: a
multilinear extension at a Boolean point is the table entry, which the test reads from the bytes
directly (`refBit`), not through `Committed.bit`. Each opening family has its own guard.

The `TransparentBits` scheme on the 15 standard runs of `fixtures/runs/` (family 4). Rust's verifier
accepted each proof, so the Lean scheme must accept it. For each run the test:

* decodes the commitment from the proof header with `readCommitment`, runs
  `transparentBits.verifyCommit` from the preamble state, and checks that its duplex state is Rust's
  after the first event;
* reads the opening request from the recorded transcript: the last event draws the eight column
  coordinates (`transcript.challenge_vector(LOG_SHEET_COLUMNS)`,
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`, with
  `LOG_SHEET_COLUMNS = 8` at `crates/binary-jolt-arith/src/layout.rs::LOG_SHEET_COLUMNS`) with no
  tag before it (`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new`), the 256 events
  before it absorb the column values, one per sheet column (`SHEET_COLUMNS`,
  `crates/binary-jolt-arith/src/layout.rs::SHEET_COLUMNS`;
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`, one append per
  column in the batch driver's absorb at
  `crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`), and the row
  point is the last `log_T` single-element draws before the columns, the reduce sum-check challenges
  in draw order. Rust builds the opening request from the folded row point and columns
  (`crates/binary-jolt-verifier/src/verifier/openings.rs::request`) and passes it to `verify_trace_stream`
  (`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme::verify_trace_stream`,
  `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`);
* decodes the opened table, the tail of the opening section, with `readOpening`, and checks that
  `transparentBits.verifyOpening` accepts with the retained commitment state and no transcript
  effect;
* checks Rust values against the column sums: the claimed column values are the column sums at the
  `eq` table of the row point (`columnSums`), and eight of them are the column openings of
  `openCommitted`;
* checks the rejections, each with the error of the first failing check in Rust's order
  (`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`): a
  flipped column value low or high, the row point in reverse order, a flipped table byte,
  a short table, a wrong or oversized geometry, and short points and column vectors;
* checks that the fold reads column coordinate 7: a pair of column values changed by $(c, 1+c)$,
  with $c$ coordinate 7, still passes, and fails with `Evaluation` once coordinate 7 alone
  changes.

The fixtures record no rejection by `TransparentBits`, so the expected errors follow the Rust
source, not a Rust run.
-/

namespace BinaryJoltQed.Tests.Verifier.Transparent

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Runs
open BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Exec BinaryJoltQed.Verifier.Transparent

/-! ## Committed openings at Boolean points -/

/-- Runtime inputs that carry only the trace exponent, the widths and the committed rows. -/
def inputsOf (logT : Nat) (widths : Widths) (c : Committed) : Inputs F128 where
  logT := logT
  widths := widths
  lowestAddress := 0
  committed := c
  pub := ⟨0, #[], #[], #[], #[], #[], #[], #[], #[], #[], #[], #[], default, 0, 0⟩
  inputWords := #[]
  protectedWords := []
  points := ⟨0, #[], #[], #[], #[], #[], #[], #[], #[], #[], #[], #[], 0, 0,
    fun _ => 0, 0, fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0, #[]⟩

/-- Four rows of 32 pseudo-random bytes. -/
def table4 : ByteArray :=
  ⟨(Array.range 128).map fun k => (k * 2654435761 / 2048 % 256).toUInt8⟩

/-- Bit `y` of row `j`, read from the bytes: bit `y % 8` of byte `32 j + y / 8`. -/
def refBit (bytes : ByteArray) (j y : Nat) : Bool :=
  y < 256 && (bytes[32 * j + y / 8]! >>> (y % 8).toUInt8) &&& 1 == 1

/-- The field element of a bit. -/
def fb (b : Bool) : F128 := if b then 1 else 0

/-- The `n` bits of `k`, low first, as field elements. -/
def boolPoint (k n : Nat) : Array F128 := (Array.range n).map fun i => fb (k.testBit i)

/-- Two RAM chunks of three bits: the Variant columns end at $81+7+7=95$. -/
def widths4 : Widths := ⟨[3, 3], [4]⟩

/-- The inputs of the 4-row table. -/
def inp4 : Inputs F128 := inputsOf 2 widths4 ⟨table4⟩

/-- The opening of `q` at the address or bit index `a` of `n` bits and cycle `j`. -/
def openAt (q : Protocol.CommittedPolynomial) (a n j : Nat) : Option F128 :=
  openCommitted inp4 q (boolPoint a n ++ boolPoint j 2)

-- keep: (c) a column opening at a Boolean cycle is the table bit, none from column 256
#guard (List.range 4).all fun j => (List.range 260).all fun i =>
  openAt (.column i) 0 0 j == if i < 256 then some (fb (refBit table4 j i)) else none

-- keep: (c) the ShouldBranch opening at a Boolean cycle is column 64
#guard (List.range 4).all fun j => openAt .shouldBranch 0 0 j == some (fb (refBit table4 j 64))

-- keep: (c) the Inc opening at a Boolean point is column i of cycle j, for i < 64
#guard (List.range 4).all fun j => (List.range 64).all fun i =>
  openAt .inc i 6 j == some (fb (refBit table4 j i))

/-- The restored position digit `v` of chunk `d` at cycle `j`: column `66 + 7d + v - 1` for
`v ≥ 1`, and one plus the parity of the seven stored columns for `v = 0`. -/
def refPos (d v j : Nat) : F128 :=
  if v = 0 then fb (!(List.range 7).foldl (fun acc w => acc ^^ refBit table4 j (66 + 7 * d + w))
    false)
  else fb (refBit table4 j (66 + 7 * d + v - 1))

-- keep: (c) the position chunk openings at a Boolean point are the restored digits
#guard (List.range 4).all fun j => (List.range 8).all fun v =>
  openAt .posRa0 v 3 j == some (refPos 0 v j) && openAt .posRa1 v 3 j == some (refPos 1 v j)

/-- `VariantBits[z, j]`: column `z - 512` of cycle `j` when $512 \le z$ and $z - 512 < 95$. -/
def refVariant (z j : Nat) : F128 :=
  if 512 ≤ z ∧ z - 512 < 95 then fb (refBit table4 j (z - 512)) else 0

-- keep: (c) the VariantBits opening at a Boolean point is the routed column, zero past the end
#guard (List.range 4).all fun j => [0, 100, 511, 512, 513, 575, 576, 600, 606, 607, 700, 1023].all
  fun z => openAt .variantBits z 10 j == some (refVariant z j)

-- keep: (a) a point of the wrong length and the bridge columns have no committed opening
#guard openCommitted inp4 (.column 3) (boolPoint 0 3) == none &&
  openCommitted inp4 .inc (boolPoint 0 7) == none &&
  openCommitted inp4 .posRa0 (boolPoint 0 4) == none &&
  openCommitted inp4 .variantBits (boolPoint 0 11) == none &&
  openCommitted inp4 .bridgeColumns (boolPoint 0 2) == none

/-! ## `TransparentBits` on the runs -/

/-- The opening request of a run, read from its typed events. The test copies the events
before the columns and allocates an array of single-element draws from that prefix. The suffix
checks and reads 256 field absorbs and eight column coordinates, then copies
the last `logT` single-element draws. Time and auxiliary space are linear in the prefix size
and the number of bytes inspected in the suffix, with at most `logT` entries in the output
row point. -/
def request (logT : Nat) (events : Array Event) : Except String BitsOpening := do
  let n := events.size
  unless 257 ≤ n do throw "too few events"
  let some (.challenge coords) := events[n - 1]?
    | throw "the last event is not a draw"
  unless coords.length = 8 do throw "the last event does not draw eight elements"
  let toField (v : Nat) : F128 := BF128Ghash.ofBitVec (BitVec.ofNat 128 v)
  let ρ := coords.toArray.map toField
  let columns ← (events.extract (n - 257) (n - 1)).mapM fun e => do
    let .absorb raw := e | throw "a column event is not an absorb"
    let bytes : ByteArray := ⟨raw.toArray⟩
    unless bytes.size = 16 ∧ le128 (ofLE128 bytes 0) = bytes do
      throw "a column absorb is not one field element"
    pure (ofLE128 bytes 0)
  let draws := (events.extract 0 (n - 257)).filterMap fun
    | .challenge [v] => some (toField v)
    | _ => none
  unless logT ≤ draws.size do throw "too few draws before the columns"
  pure ⟨⟨logT⟩, ρ, draws.extract (draws.size - logT) draws.size, columns⟩

/-- Test whether the scheme run returned the stage rejection `e`. One match and at most one
error comparison. -/
def rejects (r : Except (Failure TransparentError) (Unit × Duplex × Array F128))
    (e : TransparentError) : Bool :=
  match r with
  | .error (.stage e') => e' == e
  | _ => false

/-- Add one to entry `i`. -/
def bump (xs : Array F128) (i : Nat) : Array F128 := xs.set! i (xs[i]! + 1)

/-- Check one run of program `record`. The cost is linear in the proof bytes, encoded events,
bytes replayed from the first event and opened rows, plus the decimal conversions in
`Event.parse` and the cost of building and admitting the statement. The test reconstructs
one request, runs two commit cases and thirteen opening cases, and evaluates a fixed number
of column openings. -/
def checkRun (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, _) ← runHeader run proof
  let logT := h.logT.toNat
  let g : BitsGeometry := ⟨logT⟩
  let some cm := readCommitment h.commitment g
    | throw s!"log_T {logT}: the commitment does not decode"
  -- The commit phase from the preamble state, against Rust's first event.
  let d0 ← preambleOf (← admitted (← statement record) h)
  let events ← readEvents run
  let some first := events[0]? | throw s!"log_T {logT}: no transcript events"
  let d1 ← first.replay d0
  let .ok (st, d, draws) := (transparentBits.verifyCommit () g .publicTrace cm).runDuplex d0
    | throw s!"log_T {logT}: verifyCommit rejects"
  unless (d.lanes.map (·.toNat), d.absorbed, d.squeezed) ==
      (d1.lanes.map (·.toNat), d1.absorbed, d1.squeezed) ∧ draws.size = 0 do
    throw s!"log_T {logT}: verifyCommit does not absorb Rust's first message"
  -- The opening.
  let table ← get run "trace_table"
  let start ← nat table "start"
  let stop ← nat table "end"
  let some rows := readOpening (proof.extract start stop) g
    | throw s!"log_T {logT}: the opened table does not decode"
  let op ← (request logT events).mapError (s!"log_T {logT}: " ++ ·)
  let runOpening (op : BitsOpening) (rows : Committed) :=
    (transparentBits.verifyOpening () st op rows).runDuplex d
  match runOpening op rows with
  | .ok ((), d', draws) =>
    unless d' == d ∧ draws.size = 0 do
      throw s!"log_T {logT}: verifyOpening touches the transcript"
  | .error _ => throw s!"log_T {logT}: verifyOpening rejects Rust's opening"
  -- Rust's column values are the column sums and the column openings.
  let S := columnSums rows (eqTable op.rowPoint)
  unless S == op.columns do
    throw s!"log_T {logT}: the column sums differ from Rust's column values"
  let inp := inputsOf logT ⟨[], []⟩ rows
  for i in [0, 1, 63, 65, 127, 128, 200, 255] do
    unless openCommitted inp (.column i) op.rowPoint == some op.columns[i]! do
      throw s!"log_T {logT}: the opening of column {i} differs from Rust's value"
  unless openCommitted inp .shouldBranch op.rowPoint == some op.columns[64]! do
    throw s!"log_T {logT}: the ShouldBranch opening differs from Rust's column 64"
  -- Rejections, each the first failing check in Rust's order.
  let flipped : Committed := ⟨rows.words.set! 5 (rows.words[5]! ^^^ 1)⟩
  let short : Committed := ⟨rows.words.extract 0 (rows.words.size - 32)⟩
  let cases : List (String × BitsOpening × Committed × TransparentError) := [
    ("column 0", { op with columns := bump op.columns 0 }, rows, .evaluation),
    ("column 255", { op with columns := bump op.columns 255 }, rows, .evaluation),
    ("reversed row point", { op with rowPoint := op.rowPoint.reverse }, rows, .evaluation),
    ("table byte", op, flipped, .digest),
    ("short table", op, short, .rowCount),
    ("geometry", { op with geometry := ⟨logT + 1⟩ }, rows, .geometry),
    ("oversized geometry", { op with geometry := ⟨21⟩ }, rows, .dimension 21),
    ("short row point", { op with rowPoint := op.rowPoint.pop }, rows, .openingShape),
    ("short column point", { op with columnPoint := op.columnPoint.pop }, rows,
      .openingShape),
    ("short columns", { op with columns := op.columns.pop }, rows, .openingShape)]
  for (what, tampered, table, e) in cases do
    unless rejects (runOpening tampered table) e do
      throw s!"log_T {logT}: the {what} case is not rejected with {repr e}"
  -- The fold coordinate: adding $(c, 1+c)$ to the columns $(b, b+128)$ keeps every partial at
  -- $c$ = coordinate 7, so the check still accepts; it rejects once coordinate 7 alone changes.
  let c := op.columnPoint[7]!
  let pair := (op.columns.set! 5 (op.columns[5]! + c)).set! 133 (op.columns[133]! + (1 + c))
  let paired := { op with columns := pair }
  unless runOpening paired rows matches .ok ((), _, _) do
    throw s!"log_T {logT}: a column pair cancelling at coordinate 7 is rejected"
  unless rejects (runOpening { paired with columnPoint := paired.columnPoint.set! 7 (c + 1) }
      rows) .evaluation do
    throw s!"log_T {logT}: the cancelling pair is accepted after coordinate 7 changes"
  unless (readOpening short.words g).isNone ∧
      (readCommitment (h.commitment.extract 0 31) g).isNone ∧
      (readCommitment h.commitment ⟨21⟩).isNone do
    throw s!"log_T {logT}: a decoder accepts a wrong length or geometry"
  match (transparentBits.verifyCommit () ⟨21⟩ .publicTrace cm).runDuplex d0 with
  | .error (.stage (.dimension 21)) => pure ()
  | _ => throw s!"log_T {logT}: verifyCommit accepts log_rows = 21"

/-- Check every run of one file; return the cases checked. -/
def checkFile (programs : Json) (text : String) : Except String (List (String × Nat)) := do
  let runs ← body text
  let name ← str runs "program"
  let record ← programNamed programs name
  let mut checked := []
  for run in ← arr runs "runs" do
    (checkRun record run).mapError (s!"{name} " ++ ·)
    checked := checked ++ [(name, ← nat run "log_T")]
  pure checked

/-- Every program at every exponent: the 15 standard runs of `cases`. -/
def check : Except String Unit := do
  let programs ← body initialized
  let mut checked := []
  for text in files do
    checked := checked ++ (← checkFile programs text)
  checkCases "transparent openings" checked

-- keep: (d) TransparentBits accepts Rust's 15 openings and the column sums are Rust's values
-- keep: (e) TransparentBits rejects tampered openings with Rust's error
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Transparent
