import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Bound
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Stream

/-!
# Compiled WHIR codec and stream checks

`whir-wire-cases` runs the WHIR readers on Rust's vectors (`fixtures/whir/wire.json`,
`fixtures/whir/stream.json`, documented in `scripts/fixtures/README.md`).

* `trace_set`, `commitment`, `opening`: the standalone codecs. Each verdict must match Rust's, and
  each accepted section must encode back to its bytes. A rejected section must record `Scheme`,
  and a rejected set must record `UnsupportedParameterSet` with its id. The `frame` and `typed` cases run the
  registered verifier and the shape check. The planned chain and walk tests (`ChainCases`,
  `WalkCases`) cover those, and this test counts and skips them.
* `stream`: the production reads. On each base proof, the layout must list Rust's recorded reads
  with their offsets, sizes and difficulties. Both readers must consume exactly the recorded
  bytes, and the uncounted writer must reproduce the opening. Each edit must fail at Rust's offset
  with Rust's error. For a commitment or opening read failure, `firstFailure` must also predict
  it. A proof longer than the admitted bound fails admission, and a trailing byte fails the
  end-of-stream check (`Stream.finish`).
* `stream_count`: direct row and sibling reads of the cursor, with Rust's counts.

The test takes the positions of each level from the recorded `rows` read, as the planned transcript
walk will draw them. An edit that makes the proof longer than the admitted `byte_bound` fails admission
with `Length` at offset 0 before any read. The row-generic chain will implement that check. This
test applies it directly to the recorded bound.
-/

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Whir BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Decode BinaryJoltQed.Tests.Verifier.Fixtures

namespace BinaryJoltQed.Tests.Verifier.Whir.WireCases

/-- The standalone codec vectors. -/
def wireText : String := include_str "../../../../fixtures/whir/wire.json"

/-- The production stream vectors. -/
def streamText : String := include_str "../../../../fixtures/whir/stream.json"

/-- The ordered cases of a WHIR fixture file. -/
def cases (text : String) : Except String (Array Json) := do
  let root ← Json.parse text
  (← get (← get root "fixtures") "cases").getArr?

/-- Field `key` of `json`, or `none` when it is absent. -/
def field? (json : Json) (key : String) : Option Json := (json.getObjVal? key).toOption

/-- Applies an edit case to `base`: replace `remove` bytes at `at` with `insert` and `zeros` zero
bytes. -/
def applyEdit (base : ByteArray) (input : Json) : Except String ByteArray := do
  let start ← nat input "at"
  let remove ← nat input "remove"
  let insert ← ofHex (← str input "insert")
  let zeros ← nat input "zeros"
  unless start + remove ≤ base.size do throw s!"edit past the end at {start}"
  pure (base.extract 0 start ++ insert ++ ⟨Array.replicate zeros 0⟩ ++
    base.extract (start + remove) base.size)

/-- The decode error that a fixture `cause` names. -/
def cause (name : String) : Except String DecodeError :=
  match name with
  | "Truncated" => pure .truncated
  | "Length" => pure .length
  | "ProofShape" => pure .proofShape
  | "TrailingBytes" => pure .trailingBytes
  | other => throw s!"unknown cause {other}"

/-- Rust's recorded wire failure. -/
def wireError (rust : Json) : Except String Stream.WireError := do
  unless (← str rust "error") == "Wire" do throw "expected a Wire error"
  pure ⟨← nat rust "at", ← cause (← str rust "cause")⟩

/-- The fixture name of a read kind. -/
def kindName : MessageKind → String
  | .bridge => "bridge"
  | .batch => "batch"
  | .fold => "fold"
  | .root => "root"
  | .overflow => "overflow"
  | .samples => "samples"
  | .finalValues => "final_values"
  | .positions => "positions"
  | .rows => "rows"
  | .siblings => "siblings"
  | .closing => "closing"

/-! ## Standalone codecs -/

/-- The bytes of a standalone case, resolving an edit against the base with the same `op`. -/
def wireBytes (bases : Std.HashMap (String × String) Json) (op : String) (input : Json) :
    Except String (ByteArray × Json) := do
  match field? input "base" with
  | none => pure (← ofHex (← str input "bytes"), input)
  | some base =>
    let some baseInput := bases.get? (op, ← base.getStr?) | throw s!"no base {base}"
    pure (← applyEdit (← ofHex (← str baseInput "bytes")) input, baseInput)

/-- Checks that Rust rejected a standalone section with `Scheme`, the error the standalone
readers stand for. -/
def schemeRejection (op id : String) (rust : Json) : Except String Bool := do
  unless (← str rust "error") == "Scheme" do throw s!"{op}/{id}: expected Scheme"
  pure true

-- keep: (d) Standalone codec verdicts, values and canonical re-encoding match Rust's vectors.
/-- Checks one standalone case and returns whether it ran (`false` for a skipped kind). -/
def checkWire (bases : Std.HashMap (String × String) Json) (case : Json) :
    Except String Bool := do
  let op ← str case "op"
  let id ← str case "id"
  let input ← get case "input"
  let rust ← get case "rust"
  let accepted := (field? rust "error").isNone
  match op with
  | "trace_set" =>
    let set ← byte input "set"
    let geometry : BitsGeometry := ⟨← nat input "log_rows"⟩
    unless (publicTrace set geometry).isSome == accepted do throw s!"trace_set/{id}: verdict"
    unless accepted do
      unless (← str rust "error") == "UnsupportedParameterSet" && (← nat rust "id") == set.toNat do
        throw s!"trace_set/{id}: error"
    pure true
  | "commitment" =>
    let (bytes, base) ← wireBytes bases op input
    let geometry : BitsGeometry := ⟨← nat base "log_rows"⟩
    match readCommitment geometry bytes, accepted with
    | none, false => schemeRejection op id rust
    | some commitment, true =>
      let value ← get rust "value"
      unless commitment.parameters.toNat == (← nat value "set") do throw s!"commitment/{id}: set"
      unless commitment.root.toArray == (← ofHex (← str value "root")).data do
        throw s!"commitment/{id}: root"
      let samples ← (← (← get value "samples").getArr?).mapM fun j => do field (← j.getStr?)
      unless commitment.samples == samples do throw s!"commitment/{id}: samples"
      unless (writeCommitment commitment).data == bytes.data do
        throw s!"commitment/{id}: re-encoding"
      pure true
    | _, _ => throw s!"commitment/{id}: Lean accepts {!accepted}, Rust accepts {accepted}"
  | "opening" =>
    let (bytes, base) ← wireBytes bases op input
    let set ← byte base "set"
    let geometry : BitsGeometry := ⟨← nat base "log_rows"⟩
    let some schedule := publicTrace set geometry | throw s!"opening/{id}: no schedule"
    unless (Wire.firstPass schedule bytes).toOption.isSome == accepted do
      throw s!"opening/{id}: first pass"
    match readOpening set geometry bytes, accepted with
    | none, false => schemeRejection op id rust
    | some proof, true =>
      unless (writeOpening schedule proof).data == bytes.data do
        throw s!"opening/{id}: re-encoding"
      pure true
    | _, _ => throw s!"opening/{id}: Lean accepts {!accepted}, Rust accepts {accepted}"
  | "frame" | "typed" => pure false
  | other => throw s!"unknown op {other}"

/-! ## Production stream -/

/-- A base proof of `stream.json` with what its edits need. -/
structure Base where
  /-- The whole proof. -/
  proof : ByteArray
  /-- The parameter set. -/
  set : UInt8
  /-- The schedule of the set at the proof's row exponent. -/
  schedule : Schedule
  /-- The positions of each level, from the recorded rows reads. -/
  positions : Array (Array Nat)
  /-- The offset of the commitment. -/
  commitment : Nat
  /-- The offset of the opening. -/
  opening : Nat
  /-- The admitted maximum proof size. -/
  byteBound : Nat

/-- The positions of each level, from the recorded `rows` reads. -/
def recordedPositions (levels : Nat) (messages : Array Json) : Except String (Array (Array Nat)) :=
  do
  let mut positions := Array.replicate levels #[]
  for message in messages do
    if (← str message "kind") == "rows" then
      let level ← nat message "level"
      unless level < levels do throw s!"rows at level {level}"
      let values ← (← (← get message "positions").getArr?).mapM fun j => j.getNat?
      positions := positions.set! level values
  pure positions

/-- Compares one recorded read with the layout's read at `offset`. -/
def checkMessage (id : String) (index offset : Nat) (message : Whir.Message) (json : Json) :
    Except String Unit := do
  let place := s!"stream/{id}: read {index}"
  unless kindName message.kind == (← str json "kind") do throw s!"{place}: kind"
  unless message.level == (← nat json "level") do throw s!"{place}: level"
  unless offset == (← nat json "offset") do throw s!"{place}: offset"
  unless message.length == (← nat json "length") do throw s!"{place}: length"
  if let some round := field? json "round" then
    unless message.round == (← round.getNat?) do throw s!"{place}: round"
  if let some count := field? json "count" then
    unless message.count == (← count.getNat?) do throw s!"{place}: count"
  if let some width := field? json "width" then
    unless message.width == (← width.getNat?) do throw s!"{place}: width"
  if let some bits := field? json "bits" then
    let recorded ← if bits.isNull then pure 0 else bits.getNat?
    unless message.bits == recorded do throw s!"{place}: bits"

-- keep: (d) The stream layout, both readers and the uncounted writer match Rust's recorded reads.
/-- Checks a base proof and returns what its edits need. -/
def checkBase (id : String) (input value : Json) : Except String Base := do
  let prefixBytes ← ofHex (← str input "prefix")
  let openingBytes ← ofHex (← str input "bytes")
  let proof := prefixBytes ++ openingBytes
  let set ← byte input "set"
  let some schedule := publicTrace set ⟨← nat input "log_rows"⟩ | throw s!"stream/{id}: schedule"
  let messages ← (← get value "messages").getArr?
  let positions ← recordedPositions schedule.levels.size messages
  let commitmentJson ← get value "commitment"
  let commitment ← nat commitmentJson "offset"
  let opening ← nat value "offset"
  unless opening == prefixBytes.size && (← nat value "length") == openingBytes.size do
    throw s!"stream/{id}: opening span"
  let reads := layout schedule positions
  unless reads.length == messages.size do throw s!"stream/{id}: {reads.length} reads"
  let mut offset := opening
  for (message, index) in reads.zipIdx do
    checkMessage id index offset message messages[index]!
    offset := offset + message.length
  unless totalLength reads == openingBytes.size do throw s!"stream/{id}: layout length"
  unless totalLength (commitmentLayout schedule) == (← nat commitmentJson "length") do
    throw s!"stream/{id}: commitment length"
  match readCommitmentStream set schedule ⟨proof, commitment⟩ with
  | .ok (decoded, cursor) =>
    let encoded := (Msg.digest decoded.root).encode ++ (Msg.fields decoded.samples).encode
    unless decoded.parameters == set && decoded.samples.size == schedule.commitSamples &&
        encoded.data == (proof.extract commitment cursor.offset).data do
      throw s!"stream/{id}: markerless commitment"
    unless cursor.offset == commitment + (← nat commitmentJson "length") do
      throw s!"stream/{id}: commitment end"
  | .error error => throw s!"stream/{id}: commitment {repr error}"
  match readOpeningStream set schedule positions ⟨proof, opening⟩ with
  | .ok (opened, cursor) =>
    unless cursor.offset == proof.size do throw s!"stream/{id}: opening end {cursor.offset}"
    unless (Stream.finish cursor).toOption.isSome do throw s!"stream/{id}: finish"
    unless (writeBody schedule false opened).data == openingBytes.data do
      throw s!"stream/{id}: uncounted re-encoding"
  | .error error => throw s!"stream/{id}: opening {repr error}"
  let byteBound ← nat value "byte_bound"
  unless opening + (OpeningWireBound.forSchedule schedule).bytes == byteBound do
    throw s!"stream/{id}: wire bound"
  pure { proof, set, schedule, positions, commitment, opening, byteBound }

/-- Runs the commitment read, the opening read and the end check on `bytes`, as the verifier
reaches them. A proof above the admitted size fails first with `Length` at 0. -/
def runEdit (base : Base) (bytes : ByteArray) : Except String (Option Stream.WireError) := do
  if base.byteBound < bytes.size then return some ⟨0, .length⟩
  if let .error error := readCommitmentStream base.set base.schedule ⟨bytes, base.commitment⟩ then
    return some error
  match readOpeningStream base.set base.schedule base.positions ⟨bytes, base.opening⟩ with
  | .error (.wire error) => return some error
  | .error (.hints level) => throw s!"hint check fails at level {level}"
  | .ok (_, cursor) =>
    match Stream.finish cursor with
    | .error error => return some error
    | .ok _ => return none

/-- The failure that `runEdit` should report for `bytes`. It applies the checks in `runEdit`'s
order: the admission bound, `firstFailure` on the commitment and opening layouts, and the
end-of-stream check after `totalLength` opening bytes. -/
def predicted (base : Base) (bytes : ByteArray) : Option Stream.WireError :=
  if base.byteBound < bytes.size then some ⟨0, .length⟩
  else
    (firstFailure bytes base.commitment (commitmentLayout base.schedule)).orElse fun _ =>
      (firstFailure bytes base.opening (layout base.schedule base.positions)).orElse fun _ =>
        let finish := base.opening + totalLength (layout base.schedule base.positions)
        if bytes.size ≤ finish then none else some ⟨finish, .trailingBytes⟩

-- keep: (e) Every truncation, nonce bound and trailing byte fails at Rust's offset with Rust's
-- error. `predicted` must agree: `firstFailure` for a read failure, the admission bound or the
-- end-of-stream check for a trailing byte.
/-- Checks one stream edit. -/
def checkEdit (bases : Std.HashMap String Base) (id : String) (input rust : Json) :
    Except String Unit := do
  let some base := bases.get? (← str input "base") | throw s!"stream/{id}: no base"
  let bytes ← applyEdit base.proof input
  let expected ← wireError rust
  let some actual ← runEdit base bytes | throw s!"stream/{id}: Lean accepts"
  unless actual == expected do throw s!"stream/{id}: Lean {repr actual}, Rust {repr expected}"
  unless predicted base bytes == some expected do throw s!"stream/{id}: firstFailure"

-- keep: (e) Oversized and past-the-end row and sibling reads fail as Rust's cursor does.
/-- Checks one direct row or sibling read. -/
def checkCount (bases : Std.HashMap String Base) (id : String) (input rust : Json) :
    Except String Unit := do
  let some base := bases.get? (← str input "base") | throw s!"stream_count/{id}: no base"
  let cursor : Stream.Cursor := ⟨base.proof, ← nat input "offset"⟩
  let count ← nat input "count"
  let result ← match ← str input "kind" with
    | "rows" => pure ((Stream.rows count (← nat input "width") cursor).map fun _ => ())
    | "siblings" => pure ((Stream.siblings count cursor).map fun _ => ())
    | other => throw s!"stream_count/{id}: kind {other}"
  match result with
  | .error actual =>
    unless actual == (← wireError rust) do throw s!"stream_count/{id}: {repr actual}"
  | .ok _ => throw s!"stream_count/{id}: Lean accepts"

/-- Runs every case and returns the counts of checked standalone, skipped standalone and stream
cases. -/
def run : Except String (Nat × Nat × Nat) := do
  let wire ← cases wireText
  let mut wireBases : Std.HashMap (String × String) Json := {}
  for case in wire do
    let input ← get case "input"
    if (field? input "base").isNone then
      wireBases := wireBases.insert (← str case "op", ← str case "id") input
  let mut checked := 0
  let mut skipped := 0
  for case in wire do
    if ← checkWire wireBases case then checked := checked + 1 else skipped := skipped + 1
  let stream ← cases streamText
  let mut bases : Std.HashMap String Base := {}
  for case in stream do
    let input ← get case "input"
    if (← str case "op") == "stream" && (field? input "base").isNone then
      let id ← str case "id"
      bases := bases.insert id (← checkBase id input (← get (← get case "rust") "value"))
  for case in stream do
    let id ← str case "id"
    let input ← get case "input"
    match ← str case "op" with
    | "stream" =>
      if (field? input "base").isSome then checkEdit bases id input (← get case "rust")
    | "stream_count" => checkCount bases id input (← get case "rust")
    | other => throw s!"unknown op {other}"
  pure (checked, skipped, stream.size)

end BinaryJoltQed.Tests.Verifier.Whir.WireCases
