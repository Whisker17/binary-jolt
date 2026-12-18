import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# Transcript event logs

The recorded transcript events of fixture family 4 (`fixtures/runs/<program>.json`, written from
Rust's `TranscriptEvent`, `crates/jolt-transcript/src/scripted.rs::TranscriptEvent`) and a run of a
transcript program on the duplex that records the same events, so that a stage test can compare
the two logs event by event: `Event.parse` reads a recorded event, `Event.replay` applies it to the
duplex, and `runLog` runs a transcript program on the duplex as `FS.runDuplex` does and logs the
same events, also up to a failing step.

- `Event.parse` reads one recorded event: `a <hex>` an absorb of those bytes, `s <n>` a raw
  squeeze of `n` bytes, `c <v₁> … <vₙ>` a draw of `n` field elements, each the hex numeral of its
  coefficient vector.
- `Event.replay` applies a recorded event to the duplex and checks a draw's values.
- `runLog` runs a program on the duplex as `FS.runDuplex` does, with the same `Duplex.absorb`,
  `drawDuplex` and `grindDuplex`, and logs one event per absorbed message, one draw event per
  draw, and the absorb of the nonce word and the eight-byte squeeze of each proof of work with a
  nonce. The log is returned also when the run fails, up to the failing step: a rejected proof of
  work logs its absorb and squeeze, and a proof of work of the wrong shape logs nothing.
- `eraseLog_runLog` connects the fixture interpreter to `FS.runDuplexFrom`. The proof stays
  beside the fixture interpreter because only tests use the event representation.
-/

namespace BinaryJoltQed.Tests.Verifier.Events

open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Tests.Verifier.Fixtures

/-- One transcript event. -/
inductive Event where
  /-- An absorb of these bytes. -/
  | absorb (bytes : List UInt8)
  /-- A raw squeeze of `n` bytes. -/
  | squeeze (n : Nat)
  /-- A draw of field elements, each given by the number of its coefficient vector. -/
  | challenge (values : List Nat)
  deriving BEq, Repr

/-- Read one event from the Rust fixture writer. Each challenge occupies 32 hex digits.
Splitting and decoding take linear time in the encoded length apart from the squeeze count's
decimal conversion. For a count with $d$ digits, allow up to $d$ multiply-add steps on natural
numbers of up to $O(d)$ bits. -/
def Event.parse (event : String) : Except String Event :=
  match event.splitOn " " with
  | ["a", bytes] => return .absorb (← ofHex bytes).toList
  | ["s", n] => match n.toNat? with
    | some n => pure (.squeeze n)
    | none => throw s!"bad squeeze {event}"
  | ["c", ""] => pure (.challenge [])
  | "c" :: first :: rest => return .challenge (← (first :: rest).mapM fun v => do
      unless v.length = 32 do throw s!"expected a 32-digit challenge: {v}"
      natOfHex v)
  | _ => throw s!"bad event {event}"

-- keep: (b) Rust writes a trailing space for a draw of zero elements
#guard (Event.parse "c ").toOption == some (.challenge [])

/-- Read a run's events once in order. The cost is linear in their total encoded length plus
the decimal conversions in `Event.parse`. -/
def readEvents (run : Lean.Json) : Except String (Array Event) := do
  (← arr run "events").mapM fun e => do Event.parse (← e.getStr?)

/-- Apply a recorded event to the duplex and check a draw's values. Time and auxiliary space
are linear in the absorbed or squeezed bytes, including 16 squeezed bytes per field draw.
Comparing challenge values takes one additional pass over the drawn elements. -/
def Event.replay (d : Duplex) : Event → Except String Duplex
  | .absorb bytes => pure (d.absorb ⟨bytes.toArray⟩)
  | .squeeze n => pure (d.squeeze n).2
  | .challenge values => do
    let (drawn, d') ← (drawDuplex values.length d).mapError fun _ => "the draw is too long"
    unless drawn.toList.map (·.toBitVec.toNat) = values do throw "a challenge differs"
    pure d'

/-- The events of a proof of work with nonce `n`: absorb the nonce word, squeeze eight bytes. -/
def grindEvents : Option UInt64 → Array Event
  | some n => #[.absorb (le64 n).toList, .squeeze 8]
  | none => #[]

variable {ε α : Type}

/-- Run a program on the duplex after the log `log`, returning the result with the final state
and the log followed by the program's events. In addition to the duplex operations, logging
takes linear time and space in the bytes absorbed, elements drawn and events emitted, with at
most one initial copy of a shared `log`. -/
def runLog : FS ε α → Duplex → Array Event → Except (Failure ε) (α × Duplex) × Array Event
  | .pure a, d, log => (.ok (a, d), log)
  | .fail e, _, log => (.error (.stage e), log)
  | .absorb m k, d, log =>
    let bytes := m.encode
    runLog k (d.absorb bytes) (log.push (.absorb bytes.toList))
  | .draw n k, d, log =>
    match drawDuplex n d with
    | .error e => (.error (.transcript e), log)
    | .ok (v, d') => runLog (k v) d' (log.push (.challenge (v.toList.map (·.toBitVec.toNat))))
  | .grind bits nonce k, d, log =>
    match grindDuplex bits nonce d with
    | .error .grindRejected => (.error (.transcript .grindRejected), log ++ grindEvents nonce)
    | .error e => (.error (.transcript e), log)
    | .ok d' => runLog k d' (log ++ grindEvents nonce)

/-- The field elements in one event, in draw order. Cost: O(1) per 128-bit coefficient. -/
private def eventChallenges : Event → List F128
  | .challenge values => values.map (fun v => BF128Ghash.ofBitVec (BitVec.ofNat 128 v))
  | _ => []

/-- Recover the field elements in a log in draw order. For 128-bit coefficients, the cost
is linear in the number of events and field elements. -/
def logChallenges (log : Array Event) : Array F128 :=
  (log.toList.flatMap eventChallenges).toArray

private theorem logChallenges_push (log : Array Event) (event : Event) :
    logChallenges (log.push event) = logChallenges log ++ (eventChallenges event).toArray := by
  simp [logChallenges]

private theorem logChallenges_grind (log : Array Event) (nonce : Option UInt64) :
    logChallenges (log ++ grindEvents nonce) = logChallenges log := by
  cases nonce <;> simp [logChallenges, grindEvents, eventChallenges]

/-- Keep the verdict and, on success, the final state and ordered field elements. Cost: linear
in the number of events and field elements on success, O(1) on failure. -/
def eraseLog (run : Except (Failure ε) (α × Duplex) × Array Event) :
    Except (Failure ε) (α × Duplex × Array F128) :=
  match run.1 with
  | .ok (a, d) => .ok (a, d, logChallenges run.2)
  | .error e => .error e

/-- Erasing fixture events returns the production result, final duplex state and ordered
challenges on success, or the same error on failure. -/
theorem eraseLog_runLog (p : FS ε α) (d : Duplex) (log : Array Event) :
    eraseLog (runLog p d log) = p.runDuplexFrom d (logChallenges log) := by
  induction p generalizing d log with
  | pure a => rfl
  | fail e => rfl
  | absorb m k ih =>
    simpa [runLog, FS.runDuplexFrom, logChallenges_push, eventChallenges] using
      ih (d.absorb m.encode) (log.push (.absorb m.encode.toList))
  | draw n k ih =>
    cases h : drawDuplex n d with
    | error e => simp [runLog, FS.runDuplexFrom, h, eraseLog]
    | ok vd =>
      obtain ⟨v, d'⟩ := vd
      simpa [runLog, FS.runDuplexFrom, h, logChallenges_push, eventChallenges, List.map_map,
        Function.comp_def, -BF128Ghash.toNat_toBitVec, BitVec.ofNat_toNat, Vector.toArray_toList] using
        ih v d' (log.push (.challenge (v.toList.map (·.toBitVec.toNat))))
  | grind bits nonce k ih =>
    cases h : grindDuplex bits nonce d with
    | error e => cases e <;> simp [runLog, FS.runDuplexFrom, h, eraseLog]
    | ok d' =>
      simpa [runLog, FS.runDuplexFrom, h, logChallenges_grind] using ih d' (log ++ grindEvents nonce)

/-- A fixture run with its production interpretation certified. It costs one `runLog`
execution. Lean erases the proof before execution. -/
def runVerifiedLog (p : FS ε α) (d : Duplex) :
    {run : Except (Failure ε) (α × Duplex) × Array Event // eraseLog run = p.runDuplex d} :=
  ⟨runLog p d #[], eraseLog_runLog p d #[]⟩

end BinaryJoltQed.Tests.Verifier.Events
