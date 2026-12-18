import BinaryJoltQed.Tests.Verifier.Stages.Memory.Bytecode
import BinaryJoltQed.Tests.Verifier.Transparent
import BinaryJoltQed.Verifier.Stages.Memory

/-!
# The `reduce/cycles` stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`).
The 15 standard runs have reduction degree 3. The panicking counting loop has a RAM exponent of
11, RAM chunk widths 4, 4 and 3, one bytecode chunk, and reduction degree 4.
The test replays Rust's events up to `memory.bytecode`, then runs `Bytecode.run` before reduction.
The readers supply the earlier stage outputs and decode the wire bytes.
The test also runs the three memory batches together. It compares every event through
the last column absorb and every reduction input with the independent readers.

* seven input claims come from the proof's value bytes at the end of the upstream sections.
  Counting from 0, `variant_bits`, `pos_ra_0`, `pos_ra_1` and `should_branch` are values 8, 11, 12 and 17
  of the 18 `router.cycles` values
  (`crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues`); the `memory.read`
  `ram_ra` is value 4 of its 7
  (`crates/binary-jolt-verifier/src/proof/values.rs::ReadCheckingValues`); `inc` and the
  `memory.value` `ram_ra` are values 2 and 3 of its 4
  (`crates/binary-jolt-verifier/src/proof.rs::ValEvaluationValues`, in the order of
  `crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream`);
* $x$, $r_3$, $a_{\mathrm{ram}}$ with $r_4$, and $r_5$ are Rust's recorded draws (`roundPoint`).
  The test reads the 17 round challenges of `router.slots` (two coefficients per round), the $t$
  of `router.cycles` (five), the $a + t$ of `memory.read` (three), and the $t$ of `memory.value`
  (four). It splits the `memory.read` point into its first $a$ and last $t$ coordinates. Rust reads
  the five folds after the `router.slots` rounds
  (`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
  `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs`,
  `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::values`);
* `memory.bytecode` has $19 + 4b$ events and ends with the absorb of its address claim, the
  section's last 16 bytes, which locates the start of `reduce.cycles` in Rust's events. The test
  checks those events against `Bytecode.run`. It reads the address claim from the last 16 bytes of the
  section and $a_{\mathrm{bc}}$ from the recorded round challenges. It computes the five
  folds from the public rows and the first 17 recorded Bytecode draws (`foldsOf`).
  Rust computes the folds from the columns after the value absorbs
  (`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish`).

`message` builds the stage's message with `Read.readSection`: $t$ rounds of degree $D$, each
followed by its canonical nonce at `roundPowBits D`, and the 256 columns, which must fill the
`reduce.cycles` section after `memory.bytecode`.
For each run the test:

* runs `Cycles.run` on the duplex with `Events.runVerifiedLog` from the replayed state: it must accept, and
  its $267 + N + 4t$ events must be Rust's from the first $\delta$ draw on, ending with the absorb
  of the section's last 16 bytes. The stage absorbs no input claim, so the four claims of
  `inputClaims` enter only through the rounds, and acceptance checks them, `expected` and the
  terminal comparison on Rust's honest proof;
* checks the transcript suffix that the opening produces: Rust's next event draws eight values.
  The test draws those coordinates on the stage's final duplex, passes them to `Out.opening`, and
  compares the request
  with the one `Transparent.request` reconstructs from Rust's events. Replaying Rust's remaining
  events reaches Rust's final state;
* flips the first byte of column `tamperedColumn`. Rust absorbs the columns only after the
  terminal check
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` runs the batch
  driver, `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` then
  `crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`),
  so the rounds still accept and Rust fails the terminal equation with
  `TerminalMismatch { batch: "reduce.cycles" }`
  (`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError::TerminalMismatch`). The
  Lean run must reject it with `outputMismatch 6`, with Rust's events up to the 256 column
  absorbs;
* flips the first byte of round 0. The run must reject it with `grindRejected`, with Rust's
  $11 + N$ draws before round 0, a different absorb of round 0, and a proof of work last. The
  failing round depends on the run, and the test accepts a failure in any round.

The fixture records only the `spartan.outer` tamper, so the test takes both failure points from
Rust's code, for the round
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`,
and does not compare them with a recorded Rust rejection.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.ReduceCycles

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Stages.Reduce
open BinaryJoltQed.Verifier.Stages.Memory
open BinaryJoltQed.Exec (Inputs Points Widths bytecodeFolds)
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.Memory.Bytecode (roundPoint vec)
open BinaryJoltQed.Tests.Verifier.Stages.Memory.Read (readSection)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter (endsSection)

/-- The coefficient of a challenge among `memory.bytecode`'s 17 draws, in the order of
`Batches.bytecodeReadAddressMember`'s input terms: zero for the consumer and capture coefficients,
which a public `RV64I` program does not draw. One match and one read. -/
def coeff (γ : Vector F128 17) : BytecodeChallenge → F128
  | .imm => γ[0]
  | .fallThroughPC => γ[1]
  | .pcPlusImm => γ[2]
  | .pc => γ[3]
  | .variant => γ[4]
  | .shiftKind => γ[5]
  | .accessKind => γ[6]
  | .keyKind => γ[7]
  | .branch => γ[8]
  | .rs1Ra => γ[9]
  | .rs2Ra => γ[10]
  | .rdWaRead => γ[11]
  | .rdWaWrite => γ[12]
  | .store => γ[13]
  | .entry => γ[14]
  | .next => γ[15]
  | .kappa => γ[16]
  | .consumer _ => 0
  | .capture => 0

/-- The five bytecode folds in `CycleWeight` order: `Exec.bytecodeFolds` on the admitted public
rows, with no RAM data, at $x$, $a_{\mathrm{ram}}$, $a_{\mathrm{bc}}$ and the coefficients
`γ`, every other point empty or zero, which `bytecodeFolds` does not read. $O(2^b)$. -/
def foldsOf (adm : Admitted) (x aRam aBc : Array F128) (γ : Vector F128 17) : Vector F128 5 :=
  let pts : Points F128 :=
    { θ := 0, τ := #[], ρ₁ := #[], r₁ := #[], x, r₃ := #[], τOut := #[], aRam, r₄ := #[],
      r₅ := #[], aBc, r₆ := #[], laneA := 0, laneB := 0, γRead := fun _ => 0,
      γProtect := 0, γRamVal := fun _ => 0, γBc := coeff γ, γRamRa := fun _ => 0, δ := fun _ => 0, μ := #[] }
  let p := adm.program
  let inp : Inputs F128 :=
    { logT := adm.logT, widths := Widths.ofChunkWidths adm.widths,
      lowestAddress := p.lowestAddress, committed := ⟨ByteArray.empty⟩,
      pub := p.rows.withRam p.pcBase #[] default adm.program.entryPc adm.finalPc,
      inputWords := #[], protectedWords := [], points := pts }
  let a := bytecodeFolds inp
  Vector.ofFn fun e => a.getD e.val 0

/-- The bytecode address claim and the seven wire values from the upstream sections. Three
`sectionRange` lookups and seven reads of 16 bytes. -/
def claimsOf (proof : ByteArray) (run : Json) (addressClaim : F128) :
    Except String Cycles.Claims := do
  let (_, cycles) ← sectionRange run "router.cycles"
  let (_, read) ← sectionRange run "memory.read"
  let (_, value) ← sectionRange run "memory.value"
  let c k := ofLE128 proof (cycles - 16 * 18 + 16 * k)
  let v k := ofLE128 proof (value - 16 * 4 + 16 * k)
  pure { addressClaim, ramRaRead := ofLE128 proof (read - 16 * 3),
         ramRaVal := v 3, variantBits := c 8, posRa0 := c 11, posRa1 := c 12,
         shouldBranch := c 17, inc := v 2 }

/-- Read all eight claims from the wire and all points and coefficients from Rust's events.
Five disjoint `roundPoint` walks and one `foldsOf` on the public rows give the reference input.
Run Bytecode separately to check its events and outputs and obtain the duplex before
`reduce.cycles`. -/
def input (adm : Admitted) (proof : ByteArray) (run : Json) (events : Array Event) (first : Nat) :
    Except String (Cycles.In adm × Duplex) := do
  let (logT, a, b) := (adm.logT, adm.logKRam, adm.logKBytecode)
  let (slots, _) ← sectionRange run "router.slots"
  let (x, i₁) ← roundPoint events proof slots 2 17 0
  let (cycles, _) ← sectionRange run "router.cycles"
  let (r₃, i₂) ← roundPoint events proof cycles 5 logT i₁
  let (read, _) ← sectionRange run "memory.read"
  let (ar, i₃) ← roundPoint events proof read 3 (a + logT) i₂
  let (value, _) ← sectionRange run "memory.value"
  let (r₅, i₄) ← roundPoint events proof value 4 logT i₃
  unless i₄ + 19 + 4 * b ≤ first do throw "memory.bytecode does not fit before reduce.cycles"
  let start := first - (19 + 4 * b)
  let (bytecode, stop) ← sectionRange run "memory.bytecode"
  unless bytecode + 40 * b + 16 = stop ∧ stop ≤ proof.size do
    throw "unexpected memory.bytecode section length"
  let addressClaim := ofLE128 proof (stop - 16)
  let γ : Vector F128 17 ← vec (logChallenges (events.extract start (start + 17)))
  let (aBc, endRounds) ← roundPoint events proof bytecode 2 b (start + 18)
  unless endRounds + 1 = first do throw "unexpected end of memory.bytecode rounds"
  let folds := foldsOf adm x (ar.extract 0 a) aBc γ
  let bi : Bytecode.In adm.logKRam adm.logT :=
    ⟨← Memory.Bytecode.claimsOf proof run, ← vec x, ← vec (ar.extract 0 a), ← vec r₃⟩
  let bm ← Memory.Bytecode.message adm proof run
  let mut before ← preambleOf adm
  for e in events.extract 0 start do
    before ← e.replay before
  let (result, log) := (runVerifiedLog (Bytecode.run adm bi bm) before).val
  let ((draws, out), after) ← match result with
    | .ok x => pure x
    | .error e => throw s!"memory.bytecode rejects: {repr e}"
  unless log == events.extract start first do
    throw "memory.bytecode events differ from Rust's"
  unless draws.γ == γ && out.addressClaim == addressClaim && out.aBc.toArray == aBc do
    throw "memory.bytecode draws or address claim differ from Rust's"
  unless out.folds == folds do
    throw "memory.bytecode folds differ from the row-based reference"
  pure ({ claims := ← claimsOf proof run addressClaim, x := bi.x, r₃ := bi.r₃,
          r₄ := ← vec (ar.extract a (a + logT)), r₅ := ← vec r₅, aRam := bi.aRam,
          aBc := ← vec aBc, folds }, after)

/-- The stage's message from `proof`: one `readSection` of $t$ rounds of degree $D$ and 256
columns. -/
def message (adm : Admitted) (proof : ByteArray) (run : Json) :
    Except String (Cycles.Msg adm) := do
  let (rounds, ns, columns) ←
    readSection proof run "reduce.cycles" "memory.bytecode" adm.logT (Cycles.degree adm) 256
  pure ⟨rounds, ns, columns⟩

/-- Column zero contributes to the terminal equation on every fixture. Columns with zero
weight outside the chunk projections can leave that equation unchanged when flipped
(`crates/binary-jolt-verifier/src/claims/bits_reduction.rs::BitsReductionSymbolic::output_expression`). -/
def tamperedColumn : Nat := 0

-- keep: (d) no intermediate challenge, nonce or claim may change at a memory batch boundary
private def checkMemory (adm : Admitted) (proof : ByteArray) (run : Json) (events : Array Event)
    (first : Nat) (expected : Cycles.In adm) : Except String Unit := do
  let (n, _, _) ← Memory.Read.outputNonce adm proof run
  let start ← Memory.Read.outputIndex adm proof run events
  let mut before ← preambleOf adm
  for e in events.extract 0 start do
    before ← e.replay before
  let vectors : Grinding.VectorVerifier :=
    { plan := Grinding.nativePlan adm.logT adm.logKRam, nonces := [n.toUInt64], next := 1 }
  let router := (← RouterCycles.message adm proof run).values
  let msg : Stages.Memory.Msg adm :=
    ⟨← Memory.Read.message adm proof run, ← Memory.Value.message adm proof run,
      ← Memory.Bytecode.message adm proof run⟩
  let program := Stages.Memory.run adm ⟨router, expected.x, expected.r₃⟩ vectors msg
  let (result, log) := (runVerifiedLog program before).val
  let .ok ((actual, cursor), _) := result | throw "memory chain rejected"
  unless cursor.finish == .ok () && log == events.extract start first do
    throw "memory phases or transcript differ from Rust"
  let claims (c : Cycles.Claims) := [c.addressClaim, c.ramRaRead, c.ramRaVal, c.variantBits,
    c.posRa0, c.posRa1, c.shouldBranch, c.inc]
  unless claims actual.claims == claims expected.claims && actual.x == expected.x &&
      actual.r₃ == expected.r₃ && actual.r₄ == expected.r₄ && actual.r₅ == expected.r₅ &&
      actual.aRam == expected.aRam && actual.aBc == expected.aBc && actual.folds == expected.folds do
    throw "memory outputs differ from the independent reduction inputs"

/-- Check one run of program `record`: one hex decoding of the proof, $O(|\mathit{proof}|)$; one
header decode; one `statement` built from `record` and one admission, whose cost depends only on
the program record, which is fixed for each fixture file; one `readEvents`; one
`findIdx?` for the address-claim absorb; one `input` including the $O(2^b)$ row-based fold check,
one `checkMemory` over all three stages; one replay of Rust's events from the opening to the end and
one comparison of the final state; one
eight-element draw, one `Transparent.request` over the events, and one
opening comparison of $t + 264$ field elements and the geometry; one
`sectionRange` lookup; three runs of the stage (honest, column, round), each after one
message read; two tampered proofs, each at most one copy of the proof, $O(|\mathit{proof}|)$; and
three comparisons of the stage's events with Rust's, each over at most $267 + N + 4t$ events of at
most $16D$ bytes. For a fixed program record, the cost is linear in the proof size and encoded
event log, plus decimal conversion of squeeze counts, the bytes processed by `Event.replay`,
the stage runs and the row-based fold check. -/
def checkRun (name : String) (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, _) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  if name = "counting_loop_panics" then
    unless adm.logKRam = 11 ∧ adm.widths.ram = [4, 4, 3] ∧
        adm.widths.bytecode.length = 1 ∧ Cycles.degree adm = 4 do
      throw "the panicking fixture has the wrong layout or reduction degree"
  let events ← readEvents run
  let (_, bytecodeEnd) ← sectionRange run "memory.bytecode"
  let address := Event.absorb (proof.extract (bytecodeEnd - 16) bytecodeEnd).toList
  let some last := events.findIdx? (· == address)
    | throw s!"log_T {logT}: no absorb of the bytecode address claim"
  let first := last + 1
  let (i, before) ← (input adm proof run events first).mapError (s!"log_T {logT}: input: " ++ ·)
  checkMemory adm proof run events first i
  let m ← message adm proof run
  let (res, slog) := (runVerifiedLog (Cycles.run adm i m) before).val
  let ((_, out), after) ← match res with
    | .ok x => pure x
    | .error e =>
      let k := (List.range slog.size).find? fun k => slog[k]? != events[first + k]?
      throw s!"log_T {logT}: the stage rejects: {repr e}; {slog.size} events, first difference {k}"
  let size := 267 + Cycles.chunkCount adm + 4 * logT
  unless slog.size = size do throw s!"log_T {logT}: the stage has {slog.size} events, not {size}"
  unless slog == events.extract first (first + size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  -- The handoff to the opening.
  unless endsSection proof events slog first (← sectionRange run "reduce.cycles").2
      (· matches .challenge [_, _, _, _, _, _, _, _]) do
    throw s!"log_T {logT}: the opening does not draw eight values after the stage"
  let (ρ, _) ← (drawDuplex 8 after).mapError
    fun _ => s!"log_T {logT}: the opening draw fails"
  let actual := out.opening ρ.toArray
  let expected ← Transparent.request logT events
  unless actual.geometry.logRows == expected.geometry.logRows &&
      actual.columnPoint == expected.columnPoint && actual.rowPoint == expected.rowPoint &&
      actual.columns == expected.columns do
    throw s!"log_T {logT}: the opening request differs from Rust's"
  let mut d := after
  for e in events.extract (first + size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  let (bodyStart, bodyStop) ← sectionRange run "reduce.cycles"
  -- A column: the terminal equation fails, before the column absorbs.
  let at_ := bodyStop - 4096 + 16 * tamperedColumn
  let col := proof.set! at_ (proof[at_]! ^^^ 1)
  let (res, clog) := (runVerifiedLog (Cycles.run adm i (← message adm col run)) before).val
  unless res matches .error (.stage (.outputMismatch 6)) do
    throw s!"log_T {logT}: the tampered column is not rejected by the terminal check"
  unless clog == slog.extract 0 (size - 256) do
    throw s!"log_T {logT}: the tampered column is rejected after other events than Rust's"
  -- Round 0: the proof of work of some round fails.
  let n := 7 + Cycles.chunkCount adm + 4
  let round := proof.set! bodyStart (proof[bodyStart]! ^^^ 1)
  let (res, rlog) := (runVerifiedLog (Cycles.run adm i (← message adm round run)) before).val
  unless res matches .error (.transcript .grindRejected) do
    throw s!"log_T {logT}: the tampered round is not rejected by a proof of work"
  unless rlog.extract 0 n == slog.extract 0 n ∧ rlog[n]? != slog[n]? ∧
      rlog.back? == some (.squeeze 8) do
    throw s!"log_T {logT}: the tampered round is rejected after other events than expected"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "reduce/cycles" checkRun

-- keep: (d) the stage's events and opening request are Rust's, a column tamper fails the
-- terminal check and a round tamper a proof of work
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.ReduceCycles
