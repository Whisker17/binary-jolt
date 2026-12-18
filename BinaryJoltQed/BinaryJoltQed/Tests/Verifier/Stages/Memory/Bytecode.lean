import BinaryJoltQed.Tests.Verifier.Stages.Memory.Value
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode

/-!
# The `memory/bytecode` stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`), including
the panicking counting loop with three RAM chunks and one bytecode chunk.
The test does not run the earlier stages in Lean.
It reaches the state before the stage by replaying Rust's
recorded events up to it (`Event.replay`), and the readers here stand in for the earlier stages
and for the conversion between them. After the stage, replaying Rust's recorded remaining events must reach Rust's final
duplex state. The readers:

* the 15 input claims are read from the proof's value bytes, which end each section: counting
  from 0 in the 18 `router.cycles` values, `imm`, `fall_through_pc`, `pc_plus_imm`, `pc` and
  `next_pc` are values 3 to 7, `variant` value 9, `shift_kind` value 10, `access_kind` value 14,
  `key_kind` value 15 and `branch` value 16; `rs1_ra`, `rs2_ra` and `rd_wa` are the first three of
  the seven `memory.read` values, and the register `rd_wa` and `store` the first two of the four
  `memory.value` values;
* $x$, $r_3$ and $a_{\mathrm{ram}}$ are Rust's recorded draws (`roundPoint`): the 17 round
  challenges of `router.slots` (degree 2), the $t$ of `router.cycles` (degree 5) and the first $a$
  of the $a + t$ of `memory.read` (degree 3);
* the stage starts after the four absorbs of the `memory.value` values, the first run of four
  consecutive events that are those absorbs after $a_{\mathrm{ram}}$ (a single value's bytes can
  recur earlier, as `store`'s do on `counting_loop` at $t = 6$).

For each run the test:

* reads the message with `Read.readSection`: $b$ rounds, each its coefficients followed by its
  canonical nonce, and the address claim, which must fill the `memory.bytecode` section after
  `memory.value`;
* runs `Bytecode.run` on the duplex with `Events.runVerifiedLog`: it must accept, its $19 + 4b$ events
  must be Rust's, the last of them the absorb of the address claim before Rust's next draw, and replaying the rest of Rust's events from the state after it must reach Rust's
  final state. Rust accepts every honest proof, so its `check_public_halt` passed, and Lean's
  `haltCheck` must accept too;
* flips bit 0 of the address claim, the last 16 bytes of the section: the run must fail with
  `outputMismatch 6` after Rust's events up to the address-claim absorb;
* XORs the first byte of round 0 with the smallest nonzero mask that makes a round's proof of work
  fail in transcript replay. For `byte_copy` at $t = 6$, the mask must cause a failure in round 0.
  The events must be Rust's 18 draws, and the absorb of round 0 must differ. The stage must reject
  with `grindRejected` at the predicted round, whose last event is the eight-byte squeeze;
* moves the final PC back one row (`final_pc - 4`) in the header and admits again: `haltCheck`
  must reject the new final row, and the run must fail with `finalPcNotHalt` before any event.
  The test runs only the stage on it: in Rust the changed header also changes the transcript
  before this stage, so the whole proof may fail earlier.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.Memory.Bytecode

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages.Memory
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.Memory.Read (failingRound readSection)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter (endsSection isChallenge)

-- keep: (d) the five groups follow the native claim and keep scalar members in place
#guard BytecodeHost.ordered
  { keccak := [1, 2], integer := [3], binary := [4], bigint := [5], ports := [6, 7] } 0 == List.range 8

-- keep: (c) a longer port window shifts the address window and scalar records add no rounds
#guard BytecodeHost.widths
  { integer := [[]], binary := [[5]], bigint := [[]], ports := [[3, 1, 4, 2]] } 3 == [3, 2, 4, 5]

/-- The first index at or after `i` whose event satisfies `p`, with no allocation: $j - i + 1$
tests of `p` when the answer is $j$, at most $N - i$ for $N$ events. -/
def findFrom (events : Array Event) (i : Nat) (p : Event → Bool) : Option Nat := Id.run do
  for j in [i:events.size] do
    if (events[j]?.map p).getD false then return some j
  return none

/-- The first `k` round challenges of a batch whose rounds of `d` coefficients start at byte
`start` of `proof`, each round followed by its 8-byte nonce, searched for in `events` from index
`i`: for each round, the first absorb of its coefficients and then the first draw of one element
after it. Returns the challenges and the index
after the last one. The searches start where the previous one stopped, so together they make one
pass over the events from `i`; each test compares at most $16d$ bytes, and the round bytes are
$16dk$ in all. -/
def roundPoint (events : Array Event) (proof : ByteArray) (start d k i : Nat) :
    Except String (Array F128 × Nat) := do
  let mut i := i
  let mut out := #[]
  for r in List.range k do
    let at_r := start + (16 * d + Decode.nonceBytes) * r
    let bytes := (proof.extract at_r (at_r + 16 * d)).toList
    let some j := findFrom events i (· == .absorb bytes)
      | throw s!"round {r} at byte {start} is not absorbed"
    let some j' := findFrom events (j + 1) (· matches .challenge [_])
      | throw s!"round {r} at byte {start} has no challenge"
    let some (.challenge [v]) := events[j']? | throw "not a draw"
    out := out.push (BF128Ghash.ofBitVec (BitVec.ofNat 128 v))
    i := j' + 1
  pure (out, i)

/-- An array of size `n` as a vector. A size check. -/
def vec {n : Nat} (a : Array F128) : Except String (Vector F128 n) :=
  if h : a.size = n then pure ⟨a, h⟩ else throw s!"{a.size} coordinates, not {n}"

/-- The 15 input claims from the value bytes at the end of the three upstream sections: 15 reads
of 16 bytes. -/
def claimsOf (proof : ByteArray) (run : Json) : Except String Bytecode.Claims := do
  let (_, cycles) ← sectionRange run "router.cycles"
  let (_, read) ← sectionRange run "memory.read"
  let (_, value) ← sectionRange run "memory.value"
  let c k := ofLE128 proof (cycles - 16 * 18 + 16 * k)
  let r k := ofLE128 proof (read - 16 * 7 + 16 * k)
  let v k := ofLE128 proof (value - 16 * 4 + 16 * k)
  pure { imm := c 3, fallThroughPC := c 4, pcPlusImm := c 5, pc := c 6, nextPC := c 7,
         variant := c 9, shiftKind := c 10, accessKind := c 14, keyKind := c 15, branch := c 16,
         rs1Ra := r 0, rs2Ra := r 1, rdWaRead := r 2, rdWaWrite := v 0, store := v 1 }

/-- The stage's message from `proof`: one `readSection` of $b$ rounds and the address claim. -/
def message (adm : Admitted) (proof : ByteArray) (run : Json) :
    Except String (Bytecode.Msg adm.logKBytecode) := do
  let (rounds, ns, values) ←
    readSection proof run "memory.bytecode" "memory.value" adm.logKBytecode 2 1
  pure ⟨rounds, ns, values[0]⟩

/-- Check one run of program `name` from its parsed JSON. Here $t$ and $b$ are the trace and
bytecode exponents. The check does the following.

- Decode the proof hex and header in time linear in the proof size. Parse the events in time
  linear in their encoded length plus decimal conversion. Each squeeze count of $d$ digits
  takes up to $d$ multiply-adds on $O(d)$-bit natural numbers.
- Construct `statement` twice. Each construction decodes the program fields and public I/O
  and calls `TrustedProgram.ofRows`, which scans the $2^b$ bytecode rows and the image a
  bounded number of times. Each `admitted` call takes constant time on the preprocessed
  statement. `preambleOf` encodes and absorbs an instance whose variable size is the public I/O.
- Scan the section list for each lookup. The three `roundPoint` searches and the search for the
  value absorbs together make at most one pass over the events. Each test compares a bounded
  number of bytes. Each round copies its $16d$ coefficient bytes for degree $d$, and each
  value-absorb test copies up to four events. `findFrom` reads in place.
- Copy and replay Rust's events before and after the stage. Replay takes time linear in those
  events and their absorbed and squeezed bytes, including 16 squeezed bytes per field element.
- Read `message` four times. Each read is one `readSection` of $40b + 16$ bytes. Each byte tamper copies the proof because `proof` is
  still in use.
- Replay the round transcript for each candidate XOR mask until a mask meets the rejection
  condition. Each candidate takes at most $b$ proof-of-work checks and draws.
- Run the stage four times (honest, address claim, round, final PC), each in $O(t + 2^b)$ time.
  Copying and comparing the stage logs takes time linear in their events and payload sizes. -/
def checkRun (name : String) (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, _) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  let events ← readEvents run
  let (slots, _) ← sectionRange run "router.slots"
  let (x, i₁) ← roundPoint events proof slots 2 17 0
  let (cycles, _) ← sectionRange run "router.cycles"
  let (r₃, i₂) ← roundPoint events proof cycles 5 logT i₁
  let (read, _) ← sectionRange run "memory.read"
  let (aRam, i₃) ← roundPoint events proof read 3 adm.logKRam i₂
  let (_, valueEnd) ← sectionRange run "memory.value"
  let values := (List.range 4).map fun k =>
    Event.absorb (proof.extract (valueEnd - 64 + 16 * k) (valueEnd - 48 + 16 * k)).toList
  let some start := Id.run do
      for j in [i₃:events.size] do
        if (events.extract j (j + 4)).toList == values then return some j
      return none
    | throw s!"log_T {logT}: the memory.value values are not absorbed"
  let first := start + 4
  let mut d ← preambleOf adm
  for e in events.extract 0 first do
    d ← e.replay d
  let before := d
  let claims ← claimsOf proof run
  let i : Bytecode.In adm.logKRam adm.logT := ⟨claims, ← vec x, ← vec aRam, ← vec r₃⟩
  let m ← message adm proof run
  unless Bytecode.haltCheck adm do throw s!"log_T {logT}: haltCheck rejects the honest final row"
  let (res, slog) := (runVerifiedLog (Bytecode.run adm i m) before).val
  let (_, after) ← match res with
    | .ok x => pure x
    | .error e =>
      let k := (List.range slog.size).find? fun k => slog[k]? != events[first + k]?
      throw s!"log_T {logT}: the stage rejects: {repr e}; {slog.size} events, first difference \
        {k}: {repr (k.bind (slog[·]?))} against {repr (k.bind (events[first + ·]?))}"
  let size := 19 + 4 * adm.logKBytecode
  unless slog.size = size do throw s!"log_T {logT}: the stage has {slog.size} events, not {size}"
  unless slog == events.extract first (first + size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  unless endsSection proof events slog first (← sectionRange run "memory.bytecode").2 isChallenge do
    throw s!"log_T {logT}: the stage does not end before the reduce.cycles draws"
  d := after
  for e in events.extract (first + size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  let (bodyStart, bodyStop) ← sectionRange run "memory.bytecode"
  -- The address claim: the terminal equation fails, before the value absorbs.
  let addr := proof.set! (bodyStop - 16) (proof[bodyStop - 16]! ^^^ 1)
  let (res, alog) := (runVerifiedLog (Bytecode.run adm i (← message adm addr run)) before).val
  unless res matches .error (.stage (.outputMismatch 6)) do
    throw s!"log_T {logT}: the tampered address claim is not rejected by the terminal check"
  unless alog == slog.extract 0 (size - 1) do
    throw s!"log_T {logT}: the tampered address claim is rejected after other events than Rust's"
  let mut beforeRounds := before
  for e in slog.extract 0 18 do
    beforeRounds ← e.replay beforeRounds
  let chooseTamper : Except String (ByteArray × Nat) := do
    for mask in [1:256] do
      let round := proof.set! bodyStart (proof[bodyStart]! ^^^ mask.toUInt8)
      if let some badRound ← failingRound m.nonces round bodyStart beforeRounds then
        if (name, logT) ≠ ("byte_copy", 6) || badRound == 0 then
          return (round, badRound)
    throw s!"log_T {logT}: no round-0 byte tamper fails at the required proof-of-work site"
  let (round, badRound) ← chooseTamper
  let (res, rlog) := (runVerifiedLog (Bytecode.run adm i (← message adm round run)) before).val
  unless rlog.extract 0 18 == slog.extract 0 18 ∧ rlog[18]? != slog[18]? do
    throw s!"log_T {logT}: the tampered round does not change the absorb of round 0"
  unless (res matches .error (.transcript .grindRejected)) ∧ rlog.back? == some (.squeeze 8) do
    throw s!"log_T {logT}: the tampered round is not rejected by a proof of work"
  unless rlog.size = 21 + 4 * badRound do
    throw s!"log_T {logT}: the tampered coefficients do not fail at round {badRound}"
  -- The final PC one row back: the halt check fails before any event.
  let adm' ← admitted (← statement record) { h with finalPc := h.finalPc - 4 }
  if Bytecode.haltCheck adm' then throw s!"log_T {logT}: haltCheck accepts the row before the halt"
  let i' : Bytecode.In adm'.logKRam adm'.logT := ⟨claims, ← vec x, ← vec aRam, ← vec r₃⟩
  let (res, hlog) := (runVerifiedLog (Bytecode.run adm' i' (← message adm' proof run)) before).val
  unless (res matches .error (.stage .finalPcNotHalt)) ∧ hlog.isEmpty do
    throw s!"log_T {logT}: the moved final PC is not rejected by the halt check"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "memory/bytecode" checkRun

-- keep: (c) the stage against Rust's events on all 16 runs, with three tampers each
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.Memory.Bytecode
