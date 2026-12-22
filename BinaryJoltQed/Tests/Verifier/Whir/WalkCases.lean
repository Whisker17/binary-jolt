import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Tests.Verifier.Whir.WireCases
import BinaryJoltQed.Verifier.Chain.Defs.Run
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Run
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Events

/-! # Compiled WHIR commit and opening checks on Rust's streams and rejection corpus -/

open Lean (Json)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Whir BinaryJoltQed.Verifier.Transcript
  BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Whir

namespace WalkCases

/-- Lowercase hexadecimal of a byte string. -/
private def hex (bytes : ByteArray) : String :=
  bytes.foldl (fun out b =>
    out ++ (if b < 16 then "0" else "") ++ String.ofList (Nat.toDigits 16 b.toNat)) ""

/-- Rust's 32-digit display of a field element, most significant digit first. -/
private def fieldHex (x : F128) : String :=
  hex ⟨(le128 x).data.reverse⟩

/-- One entry of an ordered verifier dump. -/
private structure Entry where
  stage : String
  name : String
  index : Nat
  value : Json
  deriving Inhabited

/-- Decode one dump entry. -/
private def entry (j : Json) : Except String Entry :=
  return { stage := ← str j "stage", name := ← str j "name", index := ← nat j "index"
           value := ← get j "value" }

/-- The bytes of an untagged absorb, or `none` for a record. -/
private def absorbed (e : Entry) : Except String (Option ByteArray) := do
  let .ok (.str bytes) := e.value.getObjVal? "bytes" | return none
  let .ok .null := e.value.getObjVal? "tag" | throw s!"tagged absorb {e.name}"
  return some (← ofHex bytes)

/-- A list of field elements in Rust's display. -/
private def fields (j : Json) : Except String (Array F128) := do
  (← j.getArr?).mapM fun x => do field (← x.getStr?)

/-- The 16-byte little-endian field elements of a byte string. -/
private def leFields (bytes : ByteArray) : Array F128 :=
  (Array.range (bytes.size / 16)).map fun i => ofLE128 bytes (16 * i)

/-- The entries of `dump` with the given stage and name, in order. -/
private def find (dump : Array Entry) (stage name : String) : Array Entry :=
  dump.filter fun e => e.stage == stage && e.name == name

/-- Replay through the column draw. Keep the duplex states immediately before and after the
commitment events, and the state and dump index after the column draw. -/
private def replay (dump : Array Entry) : Except String (Duplex × Duplex × Duplex × Nat) := do
  let mut state := Duplex.empty
  let mut initial : Option Duplex := none
  let mut committed : Option Duplex := none
  for (e, i) in dump.toList.zipIdx do
    match e.name with
    | "session" => state := Duplex.init (← ofHex (← e.value.getStr?))
    | "instance" =>
      state := state.absorb (← ofHex (← e.value.getStr?))
      initial := some state
    | "squeeze" =>
      let expected ← ofHex (← e.value.getStr?)
      let (out, next) := state.squeeze expected.size
      unless out.data == expected.data do throw s!"squeeze {i} differs"
      state := next
    | "draw" =>
      let values ← fields e.value
      let (out, next) := state.squeeze (16 * values.size)
      unless (decodeFields out values.size).toArray == values do throw s!"draw {i} differs"
      state := next
      if e.stage == "open" then
        let some before := initial | throw "missing instance"
        let some after := committed | throw "missing commitment"
        return (before, after, state, i + 1)
    | _ => if let some bytes ← absorbed e then state := state.absorb bytes
    if e.stage == "commit" then committed := some state
  throw "no draw in the open stage"

/-- The whole execution proof: the header, every untagged absorb and every leaf and sibling
block, in dump order. -/
private def wholeProof (header : ByteArray) (dump : Array Entry) : Except String ByteArray := do
  let mut out := header
  for e in dump do
    if e.name == "whir.leaves" || e.name == "whir.siblings" then
      out := out ++ (← ofHex (← e.value.getStr?))
    else if let some bytes ← absorbed e then
      out := out ++ bytes
  pure out

/-- Render one draw as a single entry, so that the draw boundaries are compared too. -/
private def renderDraw (values : List String) : String := "d:" ++ ",".intercalate values

/-- Render events from the duplex `start` as Rust's dump shows them. A draw is one entry with
all its elements. A proof of work is three entries: the difficulty and nonce, the absorbed nonce
word and the eight squeezed check bytes. Replaying the events on the duplex gives the check
bytes, including those of a failed proof of work. -/
private def renderAll (start : Duplex) (events : List Event) : List String := Id.run do
  let mut state := start
  let mut out := #[]
  for event in events do
    match event with
    | .absorb message =>
      out := out.push ("a:" ++ hex message.encode)
      state := state.absorb message.encode
    | .draw values =>
      out := out.push (renderDraw (values.map fieldHex))
      unless values.isEmpty do state := (state.squeeze (16 * values.length)).2
    | .grind bits nonce =>
      let (check, next) := (state.absorb (le64 nonce)).squeeze 8
      out := out ++ #[s!"g:{bits}:{nonce}", "a:" ++ hex (le64 nonce), "s:" ++ hex check]
      state := next
  pure out.toList

/-- The events in a stage of the dump. A draw is one entry
and a proof of work is its `pow`, nonce absorb and check squeeze entries. Records are skipped. -/
private def dumpEvents (stage : String) (entries : Array Entry) : Except String (List String) := do
  let mut out := #[]
  for e in entries do
    unless e.stage == stage do continue
    match e.name with
    | "pow" => out := out.push s!"g:{← nat e.value "bits"}:{← nat e.value "nonce"}"
    | "squeeze" => out := out.push ("s:" ++ hex (← ofHex (← e.value.getStr?)))
    | "draw" => out := out.push (renderDraw (← (← e.value.getArr?).mapM (·.getStr?)).toList)
    | _ => if let some bytes ← absorbed e then out := out.push ("a:" ++ hex bytes)
  pure out.toList

/-- Report the first index at which two event lists differ. -/
private def compareEvents (actual expected : List String) : Except String Unit := do
  if actual == expected then return
  let i := ((actual.zip expected).findIdx? fun (a, b) => a != b).getD
    (min actual.length expected.length)
  throw s!"events differ at {i} of {actual.length} and {expected.length}: \
    {actual[i]?.map (·.take 80)} vs {expected[i]?.map (·.take 80)}"

/-- The inputs of an opening run, read from a dump. -/
private structure Context where
  state : State
  request : BitsOpening
  start : Duplex
  events : List String

/-- The registered hash suite of a fixture. -/
private def suiteOf (input : Json) : Except String HashSuite := do
  match ← nat input "suite" with
  | 1 => pure .sha3
  | 2 => pure .keccak
  | n => throw s!"unknown suite {n}"

-- keep: (a) The opening must start with the state and samples that Rust retained at commit.
/-- Run the commit program on the recorded root and answers. Compare its draws, retained state,
events and final duplex with the independent replay of Rust's dump. -/
private def context (input : Json) (dump : Array Entry) : Except String Context := do
  let suite ← suiteOf input
  let parameters ← byte input "set"
  let geometry : BitsGeometry := ⟨← nat input "log_rows"⟩
  let some schedule := publicTrace parameters geometry | throw "no schedule"
  let (initial, committed, start, next) ← replay dump
  let some rootEntry := (find dump "commit" "commitment")[0]? | throw "no root"
  let some rootBytes ← absorbed rootEntry | throw "root is not an absorb"
  let root : Digest ← if h : rootBytes.data.size = 32 then pure ⟨rootBytes.data, h⟩
    else throw "root is not 32 bytes"
  let points ← (find dump "commit" "draw").foldlM (fun acc e => do pure (acc ++ (← fields e.value)))
    #[]
  let mut values := #[]
  for e in find dump "commit" "whir.ood" do
    let some bytes ← absorbed e | throw "samples are not an absorb"
    values := values ++ leFields bytes
  let program := commit suite geometry ⟨parameters, root, values⟩
  let .ok (state, after, draws) := program.runDuplex initial | throw "commit rejected"
  unless state.suite == suite && state.geometry == geometry && state.root == root &&
      state.parameters == parameters && state.schedule == schedule &&
      draws == points && points.size == values.size && state.samples == points.zip values do
    throw "retained commitment or sample points differ"
  unless after == committed do throw "duplex after commit differs"
  compareEvents (renderAll initial (observed program initial)) (← dumpEvents "commit" dump)
  let columns ← (find dump "reduce.cycles" "claimed").mapM fun e => do
    let some bytes ← absorbed e | throw "column claim is not an absorb"
    pure (ofLE128 bytes 0)
  let some row := (find dump "open" "trace.row")[0]? | throw "no row point"
  let some column := (find dump "open" "trace.column")[0]? | throw "no column point"
  let request : BitsOpening :=
    { geometry, columnPoint := ← fields column.value, rowPoint := ← fields row.value, columns }
  pure { state, request, start, events := ← dumpEvents "open" (dump.extract next dump.size) }

/-- The first element of a recorded field list. -/
private def scalar (e : Entry) : Except String F128 := do
  let some x := (← fields e.value)[0]? | throw s!"empty {e.name}"
  pure x

/-- Compare the walk's recorded values with the dump's `whir.*` records. -/
private def checkOpened (dump : Array Entry) (opened : Opened) : Except String Unit := do
  let some level0 := (find dump "open" "whir.level0")[0]? | throw "no level0"
  unless (← scalar level0) == opened.levelZero do throw "level0 differs"
  let batched ← (find dump "open" "whir.batched").mapM scalar
  unless batched == opened.batched do throw "batched claims differ"
  let positions ← (find dump "open" "whir.positions").mapM fun e => do
    (← e.value.getArr?).mapM Json.getNat?
  unless positions == opened.positions do throw "positions differ"
  let folded ← (find dump "open" "whir.folded").mapM fun e => fields e.value
  unless folded == opened.folded do throw "folded values differ"
  let some closing := (find dump "open" "whir.closing")[0]? | throw "no closing"
  unless (← fields closing.value) == #[opened.closing.1, opened.closing.2] do
    throw "closing identity differs"

/-- Wrap a decoded opening as Rust's typed proof, whose closing rounds are scalar. -/
private def typedOf (proof : Opening) : Except String TypedOpening :=
  if h : proof.closingRounds.all (!·.isAffine) = true then pure ⟨proof, h⟩
  else throw "a decoded closing round is affine"

/-- The values two accepted runs return agree. -/
private def sameOpened (a b : Opened) : Bool :=
  a.levelZero == b.levelZero && a.batched == b.batched && a.positions == b.positions &&
    a.folded == b.folded && a.closing == b.closing

/-- Recover the opening request from the native messages between the commitment and opening.
`Decode.body` expects a transparent table after the seven batches. Supply its exact size so
that decoding checks the boundary. `Chain.run` uses only the batches. -/
private def nativeRequest (adm : Admitted) (base : WireCases.Base) (offset : Nat)
    (committed : Duplex) : Except String (BitsOpening × Duplex) := do
  let native := base.proof.extract 0 base.opening
  let table : ByteArray := ⟨Array.replicate (32 * 2 ^ adm.logT) 0⟩
  let messages ← (Decode.body adm (native ++ table) offset).mapError
    fun e => s!"native messages: {repr e}"
  let (trace, after, _) ← ((Chain.run adm messages).runDuplex committed).mapError
    fun e => s!"native stages: {repr e}"
  let .ok () := trace.read.2.vectors.finish | throw "unfinished vector schedule"
  let .ok (column, start) := drawDuplex 8 after | throw "column draw failed"
  pure (trace.reduce.2.opening column.toArray, start)

-- keep: (a) The transcript must reproduce the positions and consume each accepted stream.
/-- Start from the recorded session and the public program. Check the preamble, run commit,
replay the native stages and draw the opening positions without supplying them to the walk.
The typed replay uses Rust's recorded positions to decode an independent copy of the proof. -/
private def checkStream (initialized : Json) (id : String) (input value : Json) :
    Except String Unit := do
  let base ← WireCases.checkBase id input value
  let record ← programNamed initialized (← str input "program")
  let h ← header record (Lean.Json.mkObj [("log_T", ← get input "log_rows")])
  let registration ← ofHex (← str input "registration")
  let digest : Digest ← if size : registration.data.size = 32 then pure ⟨registration.data, size⟩
    else throw "registration length"
  unless (h.encode digest).data == (base.proof.extract 0 base.commitment).data do
    throw "WHIR header differs"
  let adm ← admitted (← statement record) h
  let pre ← get value "preamble"
  let inst := { adm.instance with registrationDigest := some digest }
  let .ok payload := inst.bytes | throw "cannot encode instance"
  let initial := (Duplex.init (← ofHex (← str pre "session_id"))).absorb payload
  checkState "WHIR preamble" initial (← get pre "state")
  let .ok (cm, cursor) := readCommitmentStream base.set base.schedule ⟨base.proof, base.commitment⟩
    | throw "commitment read failed"
  let suite ← suiteOf input
  let geometry : BitsGeometry := ⟨adm.logT⟩
  let program := commit suite geometry cm
  let .ok (state, committed, points) := program.runDuplex initial | throw "commit failed"
  unless state.geometry == geometry && state.parameters == base.set && state.suite == suite &&
      state.root == cm.root && state.schedule == base.schedule && points.size == cm.samples.size &&
      state.samples == points.zip cm.samples do throw "retained state differs from commitment"
  compareEvents (renderAll initial (observed program initial))
    (renderAll initial (commitEvents cm points))
  let (request, start) ← nativeRequest adm base cursor.offset committed
  let atOpening : Stream.Cursor := ⟨base.proof, base.opening⟩
  let stream := (openingStream state request).run atOpening
  let ((opened, next), finish, draws) ← (stream.runDuplex start).mapError
    fun e => s!"stream walk: {repr e}"
  unless next.offset == base.proof.size && opened.positions == base.positions do
    throw "opening end or positions differ from Rust"
  let .ok (proof, _) := readOpeningStream base.set base.schedule base.positions atOpening
    | throw "opening read failed"
  let typed := opening state request (← typedOf proof)
  let .ok (result, last, challenges) := typed.runDuplex start | throw "typed walk failed"
  unless sameOpened opened result && last == finish && challenges == draws do
    throw "typed and streamed runs differ"
  compareEvents (renderAll start (observed stream start)) (renderAll start (observed typed start))

/-- Require every accepted vector, including the two reference-set suites, exactly once. -/
private def checkStreams (initialized : Json) : Except String Nat := do
  let mut ids : Array String := #[]
  for record in ← WireCases.cases WireCases.streamText do
    let input ← get record "input"
    if (← str record "op") == "stream" && (WireCases.field? input "base").isNone then
      let id ← str record "id"
      let value ← get (← get record "rust") "value"
      (checkStream initialized id input value).mapError fun e => s!"stream/{id}: {e}"
      ids := ids.push id
  let expected := #["reference_sha3", "reference_keccak", "exact", "sampled"]
  unless ids.size == expected.size && expected.all (ids.contains ·) do
    throw s!"unexpected accepted stream cases {ids}"
  pure ids.size

/-- An accepted proof of the corpus, with its counted standalone opening. -/
private structure Base where
  input : Json
  dump : Array Entry
  bytes : ByteArray
  counted : ByteArray
  blocks : Array String

-- keep: (b) Generated schedules and valid retained states exclude these first-error cases.
/-- Exercise the request and position checks directly, then run both walks with a bridge
difficulty above the duplex limit. -/
private def checkBoundaries (ctx : Context) (proof : Opening) : Except String Unit := do
  let request := { ctx.request with geometry := ⟨0⟩, rowPoint := #[] }
  let .error (.unsupportedGeometry 0) := checkRequest { ctx.state with geometry := ⟨0⟩ } request
    | throw "matching zero row exponents must fail the request check"
  let level : Level := ⟨.johnson 0 1, 1, 1, 2, #[0], 0⟩
  let .error (.stage (.nonceShape ⟨.positions, 0, 0⟩)) :=
      (positionsStep level 0 none).runReplay []
    | throw "the position nonce check must precede the zero-query check"
  let .error (.stage (.shape .leaves 1 0)) := (positionsStep level 0 (some 0)).runReplay []
    | throw "zero Johnson queries must fail before any draw"
  let state := { ctx.state with schedule := { ctx.state.schedule with bridgeBits := 58 } }
  let typed ← typedOf { proof with bridgeNonce := some 0 }
  let .error (.transcript .grindShape) := (opening state ctx.request typed).runDuplex ctx.start
    | throw "typed opening must report the invalid bridge difficulty"
  let stream := (openingStream state ctx.request).run ⟨le64 0, 0⟩
  let .error (.transcript .grindShape) := stream.runDuplex ctx.start
    | throw "streamed opening must report the invalid bridge difficulty"
  pure ()

/-- Check the first error and both size arguments even when a later guard would also fail. -/
private def expectError {α : Type} (result : Except Error α) (expected : Error) :
    Except String Unit := do
  let .error actual := result | throw s!"expected {repr expected}, got success"
  unless actual == expected do throw s!"expected {repr expected}, got {repr actual}"

-- keep: (b) The walk's schedule and proof checks mask malformed inputs to the three helpers.
/-- Test the final code, authenticated fold and closing evaluation at their size limits. -/
private def checkGuards (ctx : Context) : Except String Unit := do
  let level : Level := ⟨.exact, 0, 2, 3, #[], 0⟩
  expectError (checkFinal { level with d := 33 } #[] #[] #[]) (.shape .levels 32 33)
  expectError (checkFinal { level with d := 1 } #[] #[] #[]) (.shape .levels 1 2)
  expectError (checkFinal level #[0] #[] #[0]) (.shape .finalValues 4 0)
  let values := Array.replicate 4 (0 : F128)
  expectError (checkFinal level #[0, 8] values #[1, 0]) (.finalCodeMismatch 8)
  let leaves : Leaves := ⟨16, 1, ⟨Array.replicate 16 0⟩, by simp [ByteArray.size]⟩
  let root := hashLeaf .sha3 leaves 0
  let fold := authenticate .sha3 root 0 { level with d := 0, c := 0 } #[0] leaves #[]
  expectError (fold #[.scalar 0] #[0, 0]) (.shape .laneValues 2 1)
  expectError (fold #[] #[0, 0]) (.shape .overflow 1 2)
  expectError (authenticate .sha3 root 0 { level with d := 0, c := 32 } #[0] leaves #[] #[] #[0])
    (.shape .overflow 64 1)
  let walk := Walk.start { ctx.state with samples := #[] } 0 0
  let schedule := ctx.state.schedule
  let close (n count : Nat) := closingIdentity schedule ctx.request 0
    { walk with q := Array.replicate (schedule.mu - schedule.res + n) 0
                finalValues := Array.replicate count 0 }
  expectError (close 1 3) (.shape .finalValues 1 2)
  expectError (close 65 1) (.shape .finalValues 65 0)
  for (n, count) in [(1, 2), (64, 1), (65, 0)] do
    unless (close n count).toOption.isSome do throw s!"rejected {count} values at length {n}"

-- keep: (a) Every accepted execution proof must pass both walks with Rust's events and values.
/-- Run the production walk on an accepted proof and check the verdict, the final offset, the
events and the recorded values. Re-encode the opening it consumed with counts, decode it and run
the typed walk, which must agree. -/
private def checkHonest (input : Json) (dumpJson : Array Json) : Except String Base := do
  let dump ← dumpJson.mapM entry
  let bytes ← wholeProof (← ofHex (← str input "header")) dump
  let ctx ← context input dump
  let cursor : Stream.Cursor := ⟨bytes, ← nat input "opening"⟩
  let program := (openingStream ctx.state ctx.request).run cursor
  let (opened, next) ← match program.runDuplex ctx.start with
    | .ok ((opened, next), _, _) => pure (opened, next)
    | .error e => throw s!"stream walk rejects: {repr e}"
  unless next.offset == bytes.size do throw s!"walk stops at {next.offset} of {bytes.size}"
  checkOpened dump opened
  compareEvents (renderAll ctx.start (observed program ctx.start)) ctx.events
  let schedule := ctx.state.schedule
  let proof ← match readOpeningStream ctx.state.parameters schedule opened.positions cursor with
    | .ok (proof, _) => pure proof
    | .error e => throw s!"stream read fails: {repr e}"
  checkBoundaries ctx proof
  checkGuards ctx
  let counted := writeOpening schedule proof
  let some decoded := readOpening ctx.state.parameters ctx.state.geometry counted
    | throw "counted opening does not decode"
  let typed := opening ctx.state ctx.request (← typedOf decoded)
  match typed.runDuplex ctx.start with
  | .ok (typedOpened, _, _) =>
    unless sameOpened typedOpened opened do throw "typed walk returns other values"
  | .error e => throw s!"typed walk rejects: {repr e}"
  compareEvents (renderAll ctx.start (observed typed ctx.start)) ctx.events
  let blocks ← (← arr input "blocks").mapM Json.getStr?
  pure { input, dump, bytes, counted, blocks }

/-- The first failure Rust records for a rejection. -/
private inductive Expected where
  | check (error : Error)
  | grind (site : Site)
  | wire (error : Stream.WireError)
  | scheme
  | native (stage : String)

/-- The phase of a recorded proof-of-work failure or nonce error. -/
private def phase (j : Json) : Except String Phase := do
  match ← str j "phase" with
  | "Bridge" => pure .bridge
  | "Fold" => pure .fold
  | "Positions" => pure .positions
  | "Batch" => pure .batch
  | "Closing" => pure .closing
  | p => throw s!"unknown phase {p}"

/-- The part of a recorded size error. -/
private def part (j : Json) : Except String Part := do
  match ← str j "part" with
  | "Rounds" => pure .rounds
  | "Leaves" => pure .leaves
  | "Digests" => pure .digests
  | "FinalValues" => pure .finalValues
  | "Overflow" => pure .overflow
  | "CommitSamples" => pure .commitSamples
  | p => throw s!"unknown part {p}"

/-- Read Rust's observed first failure. Failures in the header or a native stage never reach
the opening. -/
private def expected (observed : Json) : Except String Expected := do
  let stage ← str observed "stage"
  unless stage == "open" || stage == "decode" do return .native stage
  match ← str observed "error" with
  | "MerkleAuthentication" => pure (.check (.merkleAuthentication (← nat observed "level")))
  | "ClosingIdentityMismatch" => pure (.check .closingIdentityMismatch)
  | "FinalCodeMismatch" => pure (.check (.finalCodeMismatch (← nat observed "position")))
  | "CountMismatch" =>
    pure (.check (.countMismatch (← nat observed "level") (← part observed)
      (← nat observed "expected") (← nat observed "actual")))
  | "PhaseProofOfWork" =>
    pure (.grind ⟨← phase observed, ← nat observed "level", ← nat observed "round"⟩)
  | "Wire" =>
    let cause ← match ← str observed "cause" with
      | "Truncated" => pure Decode.DecodeError.truncated
      | "Length" => pure .length
      | "ProofShape" => pure .proofShape
      | "TrailingBytes" => pure .trailingBytes
      | c => throw s!"unknown cause {c}"
    pure (.wire ⟨← nat observed "at", cause⟩)
  | "Scheme" => pure .scheme
  | e => throw s!"unknown error {e}"

/-- Apply a wire edit to `base`. An inserted object names blocks of the whole proof. -/
private def edit (blocks : Array String) (base : ByteArray) (wire : Json) :
    Except String ByteArray := do
  let offset ← nat wire "at"
  let remove ← nat wire "remove"
  let inserted ← match ← get wire "insert" with
    | .str s => ofHex s
    | object => (← arr object "blocks").foldlM (init := ByteArray.empty) fun out j => do
      let some block := blocks[← j.getNat?]? | throw "block index out of range"
      pure (out ++ (← ofHex block))
  unless offset + remove ≤ base.size do throw "edit past the end"
  pure (base.extract 0 offset ++ inserted ++ ⟨Array.replicate (← nat wire "zeros") 0⟩ ++
    base.extract (offset + remove) base.size)

/-- The dump of a rejection: the honest prefix of `length` entries with the replacements. -/
private def effective (honest : Array Entry) (rust : Json) : Except String (Array Entry) := do
  let length ← nat rust "length"
  unless length ≤ honest.size do throw "dump prefix past the honest dump"
  let mut out := honest.extract 0 length
  let mut seen : Array (String × String × Nat) := #[]
  for r in ← arr rust "replace" do
    let key := (← str r "stage", ← str r "name", ← nat r "index")
    if seen.contains key then throw "duplicate replacement"
    seen := seen.push key
    let some i := out.findIdx? (fun e => (e.stage, e.name, e.index) == key)
      | throw "replacement outside the prefix"
    out := out.set! i { out[i]! with value := ← get r "value" }
  pure out

/-- Compare a failure with Rust's first failure. A failed proof of work must be at the last
active site, which must be Rust's site. -/
private def checkFailure {ε : Type} [Repr ε] (schedule : Schedule) (failure : Failure ε)
    (asCheck : ε → Option Error) (asWire : ε → Option Stream.WireError) (events : List Event)
    (want : Expected) : Except String Unit := do
  match want, failure with
  | .check error, .stage e =>
    unless asCheck e == some error do throw s!"expected {repr error}, got {repr e}"
  | .wire error, .stage e =>
    unless asWire e == some error do throw s!"expected {repr error}, got {repr e}"
  | .grind site, .transcript .grindRejected =>
    let n := (active events).length
    unless (schedule.grindSites[n - 1]?.map (·.1)) == some site do
      throw s!"failed proof of work at active site {n}, expected {repr site}"
  | _, f => throw s!"unexpected failure {repr f}"

-- keep: (b) Leaf and sibling mutations emit identical events before authentication.
/-- Take the cut points from Rust's honest dump. The number of distinct positions and the
missing siblings depend on the transcript. Both mutations must consume both blocks. -/
private def checkHintCuts (ctx : Context) (base : Base) (bytes : ByteArray) (offset : Nat) :
    Except String Unit := do
  let some i := base.dump.findIdx? (fun e => e.stage == "open" && e.name == "whir.leaves")
    | throw "missing leaf block"
  let some leaves := base.dump[i]? | throw "missing leaf block"
  let some digests := base.dump[i + 1]? | throw "missing sibling block"
  unless leaves.index == 0 && digests.stage == "open" && digests.name == "whir.siblings" &&
      digests.index == 0 do throw "expected adjacent level-zero hint blocks"
  let header ← ofHex (← str base.input "header")
  let rows := (← wholeProof header (base.dump.extract 0 i)).size
  let siblings := rows + (← ofHex (← leaves.value.getStr?)).size
  let finish := siblings + (← ofHex (← digests.value.getStr?)).size
  unless rows < siblings ∧ siblings < finish do throw "expected two nonempty hint blocks"
  let runAt (stop : Nat) :=
    ((openingStream ctx.state ctx.request).run ⟨bytes.extract 0 stop, offset⟩).runDuplex ctx.start
  for (stop, start) in [(siblings - 1, rows), (siblings, siblings), (finish - 1, siblings)] do
    let .error (.stage (.read (.wire error))) := runAt stop
      | throw s!"expected a truncated hint at cut {stop}"
    unless error == ⟨start, .truncated⟩ do throw s!"wrong hint failure at cut {stop}: {repr error}"
  let .error (.stage (.check (.merkleAuthentication 0))) := runAt finish
    | throw s!"expected authentication failure after the hints at {finish}"
  pure ()

-- keep: (e) Each rejection must fail first where Rust fails, with the same events before it.
/-- Run one rejection. A mutation of an execution proof runs the production walk. A mutation of
a counted opening decodes it, and runs the typed walk when it decodes. -/
private def checkRejection (id : String) (base : Base) (input rust recorded : Json) :
    Except String (Option String) := do
  let want ← expected recorded
  if let .native stage := want then return some stage
  let wire ← get input "wire"
  let counted := (← str wire "base").endsWith "_counted"
  let bytes ← edit base.blocks (if counted then base.counted else base.bytes) wire
  let parameters ← byte base.input "set"
  let geometry : BitsGeometry := ⟨← nat base.input "log_rows"⟩
  if let .scheme := want then
    unless counted do throw "a decoder failure needs a counted opening"
    if (readOpening parameters geometry bytes).isSome then throw "malformed opening decodes"
    return none
  let ctx ← context base.input (← effective base.dump rust)
  let schedule := ctx.state.schedule
  if counted then
    let some proof := readOpening parameters geometry bytes | throw "counted opening fails to decode"
    let typed := opening ctx.state ctx.request (← typedOf proof)
    let events := observed typed ctx.start
    match typed.runDuplex ctx.start with
    | .ok _ => throw "typed walk accepts"
    | .error failure => checkFailure schedule failure some (fun _ => none) events want
    compareEvents (renderAll ctx.start events) ctx.events
  else
    let offset ← nat base.input "opening"
    if id == "A_12_1_leaf_0" || id == "A_12_1_sibling_0" then
      checkHintCuts ctx base bytes offset
    let program := (openingStream ctx.state ctx.request).run ⟨bytes, offset⟩
    let events := observed program ctx.start
    let asCheck : WalkError → Option Error
      | .check e => some e
      | .read _ => none
    let asWire : WalkError → Option Stream.WireError
      | .read (.wire w) => some w
      | _ => none
    match program.runDuplex ctx.start with
    | .ok _ => throw "stream walk accepts"
    | .error failure => checkFailure schedule failure asCheck asWire events want
    compareEvents (renderAll ctx.start events) ctx.events
  return none

-- keep: (e) The typed shape check must report Rust's first shape or nonce error.
/-- Apply a named change to a decoded opening and check it against the schedule. With
`retained_samples`, check a state with that many zero samples instead. -/
private def checkShape (bases : Array (String × Json)) (input rust : Json) :
    Except String Unit := do
  let some (_, base) := bases.find? (·.1 == (← str input "base")) | throw "unknown typed base"
  let parameters ← byte base "set"
  let geometry : BitsGeometry := ⟨← nat base "log_rows"⟩
  let some schedule := publicTrace parameters geometry | throw "no schedule"
  let some proof := readOpening parameters geometry (← ofHex (← str base "bytes"))
    | throw "typed base fails to decode"
  let want ← match ← str rust "error" with
    | "Shape" => pure (Error.shape (← part rust) (← nat rust "expected") (← nat rust "actual"))
    | "NonceShape" =>
      pure (.nonceShape ⟨← phase rust, ← nat rust "level", ← nat rust "round"⟩)
    | e => throw s!"unknown typed error {e}"
  let level (i : Nat) (f : LevelProof → LevelProof) := { proof with levels := proof.levels.modify i f }
  let result ← match (get input "retained_samples").toOption with
    | some count => do
      let samples := Array.replicate (← count.getNat?) (0, 0)
      let state : State :=
        { suite := .sha3, geometry, root := default, samples, schedule, parameters }
      pure (Whir.checkTyped state (← typedOf proof))
    | none => do
      let changed ← match ← str input "mutation" with
        | "form" => pure <| level 0 fun l => { l with rounds := l.rounds.set! 0 (.affine 0 0 0 0) }
        | "width" => pure <| level 0 fun l =>
          let n := l.leaves.count
          { l with leaves := ⟨16, n, ⟨Array.replicate (n * 16) 0⟩, by simp [ByteArray.size]⟩ }
        | "final_values" | "overflow" =>
          let final := (← str input "mutation") == "final_values"
          pure <| level 0 fun l => { l with message := match l.message with
            | .final values overflow =>
              if final then .final values.pop overflow else .final values overflow.pop
            | .next root overflow samples => .next root overflow.pop samples }
        | "bridge" => pure { proof with bridgeNonce := none }
        | "closing" => pure { proof with closingNonces := proof.closingNonces.set! 0 none }
        | "positions" => pure <| level 0 fun l => { l with positionNonce := none }
        | "batch" => pure <| level 1 fun l => { l with batchNonce := none }
        | "fold_and_batch" => pure <| level 1 fun l =>
          { l with batchNonce := none, roundNonces := l.roundNonces.set! 0 none }
        | m => throw s!"unknown mutation {m}"
      pure (changed.check schedule)
  match result with
  | .error e => unless e == want do throw s!"expected {repr want}, got {repr e}"
  | .ok () => throw s!"expected {repr want}, the check passes"

/-- Counts of the checked cases. -/
private structure Tally where
  accepted : Nat := 0
  stream : Nat := 0
  typed : Nat := 0
  decoder : Nat := 0
  native : Nat := 0
  shapes : Nat := 0

/-- Run the accepted streams, the rejection corpus and the typed shape cases of `wire.json`. -/
def run (corpus reasons wire initialized : String) : Except String String := do
  let streams ← checkStreams (← body initialized)
  let records ← arr (← body corpus) "cases"
  let observedOf ← (← arr (← body reasons) "cases").mapM fun r => do
    pure (← str r "id", ← get (← get r "rust") "observed")
  let mut tally : Tally := {}
  let mut bases : Array (String × Base) := #[]
  for record in records do
    let id ← str record "id"
    let input ← get record "input"
    match ← str record "op" with
    | "honest" =>
      let base ← (checkHonest input (← (← get record "rust").getObjValAs? (Array Json) "value"))
        |>.mapError fun e => s!"{id}: {e}"
      bases := bases.push (id, base)
      tally := { tally with accepted := tally.accepted + 1 }
    | "standalone" =>
      let some (_, base) := bases.find? (·.1 == (← str input "base")) | throw s!"{id}: no base"
      let widths ← (← arr input "leaf_bytes").mapM Json.getNat?
      let parameters ← byte base.input "set"
      let some proof := readOpening parameters ⟨← nat base.input "log_rows"⟩ base.counted
        | throw s!"{id}: counted opening fails to decode"
      unless proof.levels.map (·.leaves.width) == widths do throw s!"{id}: leaf widths differ"
    | _ =>
      let some (_, base) := bases.find? (·.1 == (← str input "base")) | throw s!"{id}: no base"
      let some (_, observed) := observedOf.find? (·.1 == id) | throw s!"{id}: no reason"
      match ← (checkRejection id base input (← get (← get record "rust") "value") observed).mapError
          (fun e => s!"{id}: {e}") with
      | some _ => tally := { tally with native := tally.native + 1 }
      | none =>
        match ← str observed "error" with
        | "Scheme" => tally := { tally with decoder := tally.decoder + 1 }
        | "CountMismatch" => tally := { tally with typed := tally.typed + 1 }
        | _ => tally := { tally with stream := tally.stream + 1 }
  let wireCases ← arr (← body wire) "cases"
  let mut typedBases := #[]
  for record in wireCases do
    if (← str record "op") == "opening" then
      typedBases := typedBases.push (← str record "id", ← get record "input")
  for record in wireCases do
    if (← str record "op") == "typed" then
      let id ← str record "id"
      (checkShape typedBases (← get record "input") (← get record "rust")).mapError
        fun e => s!"{id}: {e}"
      tally := { tally with shapes := tally.shapes + 1 }
  unless tally.accepted == 5 && tally.shapes == 10 do throw "missing accepted or typed cases"
  unless tally.stream + tally.typed + tally.decoder + tally.native == observedOf.size do
    throw "some rejections were not checked"
  return s!"WHIR walk passed {streams} accepted streams and {tally.accepted} honest corpus proofs, \
    {tally.stream} streamed and \
    {tally.typed} typed rejections, {tally.decoder} decoder rejections and {tally.shapes} typed \
    shape cases; {tally.native} rejections fail before the opening."

end WalkCases

def main : IO Unit := do
  let localPath : System.FilePath := "fixtures/whir"
  let dir := if ← localPath.pathExists then localPath else "BinaryJoltQed" / localPath
  let read (name : String) := IO.FS.readFile (dir / name)
  match WalkCases.run (← read "rejections.json") (← read "reasons.json") (← read "wire.json")
      (← read "../initialized.json") with
  | .error e => throw (IO.userError e)
  | .ok line => IO.println line
