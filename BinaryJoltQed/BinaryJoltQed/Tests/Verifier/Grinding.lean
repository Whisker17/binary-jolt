import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Grinding

/-!
# Testing proof-of-work nonces and difficulty for vectors of verifier challenges

Fixture family 3: `bitsFor` against `phase_bits` at every length of
`fixtures/schedule.json`, and `VectorVerifier.protect` against Rust's proofs of work in
`fixtures/grind.json`: at each recorded difficulty and seed, the least passing nonce reaches
Rust's state after the check, and every smaller nonce, which the file lists in `rejected_below`,
is rejected by the transcript. Then `grindDuplex` against `Transcript::check_public_grind` on the
nonce shapes of `grind_cases`, with Rust's verdict and the error Lean gives each, and `powCheck`
on the last legal nonce at difficulty 57 (`last_nonce_57`), which Rust absorbs and hashes before
it rejects it; Lean's state after the failed check must be Rust's. Each of these checks requires
exactly the generator's cases. `#guard` tests then cover each rejection of `protect` before the
transcript, the two native points and their RegisterRead tail, and phase and nonce exhaustion
(`crates/binary-jolt-verifier/src/grinding/vector.rs::VectorVerifier::finish`).
-/

namespace BinaryJoltQed.Tests.Verifier.Grinding

open Lean BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Grinding
open BinaryJoltQed.Tests.Verifier.Fixtures

/-- `fixtures/schedule.json`. -/
def schedule : String := include_str "../../../fixtures/schedule.json"

/-- `fixtures/grind.json`. -/
def grind : String := include_str "../../../fixtures/grind.json"

/-- The lengths of `vector_bits`, in the generator's order: 0 to 64, then the lengths at the
largest admitted difficulty and just past it (`schedule`,
`BinaryJoltQed/scripts/fixtures/generator/src/main.rs::schedule`). -/
def vectorLengths : List Nat := List.range 65 ++ [2 ^ 24, 2 ^ 25 - 1, 2 ^ 25, 2 ^ 25 + 1]

/-- `bitsFor` at every length of `vector_bits`, where Rust writes `0` for no nonce and `null`
for a rejected difficulty. The lengths checked must be exactly `vectorLengths`. -/
def checkBits : Except String Unit := do
  let mut lengths := []
  for entry in ← arr (← body schedule) "vector_bits" do
    let length ← nat entry "length"
    let expected ← match ← get entry "bits" with
      | .null => pure none
      | j => some <$> j.getNat?
    let ok := match bitsFor length, expected with
      | .ok none, some 0 => true
      | .ok (some g), some e => g.bits == e && e != 0
      | .error _, none => true
      | _, _ => false
    unless ok do throw s!"bitsFor {length} differs from Rust"
    lengths := lengths ++ [length]
  unless lengths = vectorLengths do throw s!"checked the lengths {lengths}, not {vectorLengths}"

/-- A verifier whose `F2` nonce is `nonce`. -/
def withF2 (nonce : UInt64) (len : Nat := 16) : VectorVerifier :=
  { nonces := [nonce], plan := [.point .f2 len] }

/-- `protect` at the `F2` site of a vector of $2^{\mathrm{bits}}$ elements, whose difficulty is
`bits`. -/
def protectF2 (bits : Nat) (nonce : UInt64) : FS GrindingError VectorVerifier :=
  (withF2 nonce (2 ^ bits)).protect id .f2 (2 ^ bits)

/-- One proof of work of `grinds`: the recorded nonce passes and reaches the recorded state with
the cursor past `F2`, and every nonce of `rejected_below`, which must be exactly the smaller
nonces, fails the transcript's test (Rust's search returns the least passing nonce). Returns the
record's seed and difficulty. Cost: `protect` once per nonce up to the recorded one, each one
absorb and one squeeze: O(N) permutations for a recorded nonce N. -/
def checkGrind (record : Json) : Except String (UInt64 × Nat) := do
  let seed ← word record "seed"
  let bits ← nat record "bits"
  let nonce ← word record "nonce"
  let what := s!"seed {seed} at difficulty {bits}"
  let some g := (bitsFor (2 ^ bits)).toOption.join | throw s!"{what}: the length has no difficulty"
  unless g.bits = bits do throw s!"{what}: the length has another difficulty"
  match (protectF2 bits nonce).runDuplex (fixedTranscript seed) with
  | .ok (v, d, draws) =>
    unless v.next = 1 && draws.isEmpty do throw s!"{what}: the cursor or draws differ"
    checkState what d (← get record "after")
  | .error e => throw s!"{what}: protect rejects the recorded nonce: {repr e}"
  let rejected ← words (← get record "rejected_below")
  unless rejected.toList.map (·.toNat) = List.range nonce.toNat do
    throw s!"{what}: rejected_below is not every smaller nonce"
  for n in rejected do
    unless (protectF2 bits n).runDuplex (fixedTranscript seed) matches
        .error (.transcript .grindRejected) do
      throw s!"{what}: nonce {n} is not rejected by the transcript"
  pure (seed, bits)

/-- The proofs of work of `grinds`, in the generator's order: each of its two `SEEDS` at
difficulties 1, 4 and 8
(`BinaryJoltQed/scripts/fixtures/generator/src/main.rs::SEEDS`,
`BinaryJoltQed/scripts/fixtures/generator/src/main.rs::grind`). -/
def grindCases : List (UInt64 × Nat) :=
  [0, 0x0123_4567_89ab_cdef].flatMap fun seed => [1, 4, 8].map (seed, ·)

/-- Every record of `grinds`; the cases checked must be exactly `grindCases`. -/
def checkGrinds : Except String Unit := do
  let checked ← (← arr (← body grind) "grinds").toList.mapM checkGrind
  unless checked = grindCases do throw s!"checked the proofs of work {checked}, not {grindCases}"

-- keep: (c) the difficulty schedule checked against Rust's `phase_bits`
#eval fixtureCheck checkBits

-- keep: (c) the proof of work of a site checked against Rust's states and rejected nonces
#eval fixtureCheck checkGrinds

/-- An optional word field `k`, where Rust writes `null` for no nonce. Cost: O(1). -/
def nonceField (j : Json) (k : String) : Except String (Option UInt64) := do
  match ← get j k with
  | .null => pure none
  | _ => some <$> word j k

/-- The cases of `grind_cases` at seed 0, in the generator's order, each with the error Lean's
`grindDuplex` gives, if any: each side of difficulty 0, the first nonce past the bound
$2^{\mathrm{bits}+7}-1$ at difficulties 1 and 8, which the shape check refuses, a nonce in range
at difficulty 57 (whose bound is $2^{64}-1$,
`crates/jolt-transcript/src/pow.rs::SpongePow::last_nonce`) that the hash check rejects, and
difficulty 58, past `maxPowBits`. -/
def shapeCases : List (Nat × Option UInt64 × Option TranscriptError) :=
  [(0, none, none), (0, some 0, some .grindShape), (1, none, some .grindShape),
   (1, some 256, some .grindShape), (8, some 32768, some .grindShape),
   (57, some (2 ^ 57 + 1), some .grindRejected), (58, some 0, some .grindShape),
   (58, none, some .grindShape)]

/-- One record of `grind_cases` against its case of `shapeCases`: the record names the case's
difficulty and nonce at seed 0, which is checked before anything runs; then `grindDuplex` on
the fixed transcript of seed 0 accepts exactly when Rust does and gives the case's error, if
any. Cost: at most one absorb and one squeeze. -/
def checkShape (record : Json)
    (case : Nat × Option UInt64 × Option TranscriptError) : Except String Unit := do
  let (bits, nonce, expected) := case
  let what := s!"difficulty {bits} with nonce {nonce}"
  unless (← nat record "bits") = bits && (← nonceField record "nonce") = nonce &&
      (← word record "seed") = 0 do
    throw s!"{what}: the record is another case"
  let error := match grindDuplex bits nonce (fixedTranscript 0) with
    | .ok _ => none
    | .error e => some e
  unless error.isNone == (← verdict record) do throw s!"{what}: Lean and Rust disagree"
  unless error = expected do throw s!"{what}: Lean gives {repr error}, not {repr expected}"

/-- `last_nonce_57`: the nonce $2^{64} - 1$ is in range at difficulty 57, so the shape check
passes and `powCheck` rejects it, as Rust does. Rust's state after the failed check is the state
`powCheck` reaches, after absorbing the nonce and squeezing the eight check bytes. Cost: one
absorb and one squeeze. -/
def checkLastNonce (record : Json) : Except String Unit := do
  let what := "the last nonce at difficulty 57"
  let some nonce ← nonceField record "nonce" | throw s!"{what}: no nonce"
  unless (← word record "seed") = 0 && (← nat record "bits") = 57 && nonce = 0 - 1 &&
      !(← verdict record) do
    throw s!"{what}: the record is not seed 0, difficulty 57, nonce 2^64 - 1, rejected"
  let d := fixedTranscript 0
  checkState s!"{what}, before" d (← get record "before")
  unless grindShape 57 (some nonce) do throw s!"{what}: Lean refuses its shape"
  let (ok, d') := powCheck 57 nonce d
  if ok then throw s!"{what}: Lean's hash check accepts it"
  checkState s!"{what}, after" d' (← get record "after")

/-- Every record of `grind_cases`, which must be exactly the cases of `shapeCases` in order, and
`last_nonce_57`, from one parse of the file. The number of records is checked before any record
runs, and each record's case before it runs, so a fixture with other or more cases fails
without replaying them. Cost: the parse, O(n) in the file's n bytes, and at most nine absorbs
and squeezes. -/
def checkShapes : Except String Unit := do
  let b ← body grind
  let records ← arr b "grind_cases"
  unless records.size = shapeCases.length do
    throw s!"grind_cases has {records.size} records, not the {shapeCases.length} of shapeCases"
  for (record, case) in records.toList.zip shapeCases do
    checkShape record case
  checkLastNonce (← get b "last_nonce_57")

-- keep: (e) the nonce shapes and the last nonce at difficulty 57 checked against Rust's verdicts
#eval fixtureCheck checkShapes

/-! ## Rejections before the transcript -/

/-- The stage error of `protect` on the fixed transcript of seed 0, if any. -/
def stageError (v : VectorVerifier) (site : TauSite) (degree : Nat) : Option GrindingError :=
  match (v.protect id site degree).runDuplex (fixedTranscript 0) with
  | .error (.stage e) => some e
  | _ => none

-- keep: (e) the `Output` site before `F2` is a plan mismatch, ahead of the missing nonce
#guard stageError {nonces := [], plan := nativePlan 10 16} .output 16 == some (.planMismatch 0)

-- keep: (e) a site past the end of the plan is a plan mismatch
#guard stageError {nonces := [], plan := nativePlan 10 16, next := 3} .f2 1 == some (.planMismatch 3)

-- keep: (e) a vector longer than $2^{25}$ has no admitted difficulty
#guard stageError (withF2 0 (2 ^ 25 + 1)) .f2 (2 ^ 25 + 1) == some (.planMismatch 0)

-- keep: (e) a site of positive difficulty without a nonce
#guard stageError {nonces := [], plan := nativePlan 10 16} .f2 16 == some (.missingNonce 0)

-- keep: (e) a nonce at the bound $2^{\mathrm{bits}+7}$ is out of range, one below it is not
#guard stageError (withF2 2048) .f2 16 == some (.nonceOutOfRange 0) &&
  (withF2 2047).precheck .f2 16 == .ok (4, some 2047)

-- keep: (e) a nonce at a site of difficulty zero
#guard VectorVerifier.nonceCheck 0 none (some 0) == .error .leftoverNonces

-- keep: (e) zero-bit phases leave the extra nonce for the final check
#guard match ((withF2 0 1).protect id .f2 1).runDuplex (fixedTranscript 0) with
  | .ok (v, _, _) => v.finish == .error .leftoverNonces
  | _ => false

-- keep: (e) the plan fixes the length even for another length of the same price
#guard match ((withF2 0 1).draw id .f2 0).runDuplex (fixedTranscript 0) with
  | .error (.stage (.planMismatch 0)) => true
  | _ => false

/-! ## The plan -/

/-- The least `F2` nonce below $2^{11}$ whose difficulty-4 draw passes on the seed-0 transcript. -/
def f2Nonce : Option UInt64 :=
  ((List.range (2 ^ 11)).map Nat.toUInt64).find? fun n =>
    ((withF2 n).draw id .f2 16).runDuplex (fixedTranscript 0) matches .ok _

/-- Both native sites in plan order, each a vector of 16 elements at difficulty 4: `F2` with the
least passing nonce for seed 0, and `Output` with `output`. After the `F2` search, this runs two
proof-of-work checks and two draws of 16 elements (256 bytes each). -/
def bothSites (output : Option UInt64) : FS GrindingError VectorVerifier := do
  let start : VectorVerifier := { nonces := f2Nonce.toList ++ output.toList, plan := nativePlan 10 16 }
  let (_, v) ← start.draw id .f2 16
  let (_, v) ← v.draw id .output 16
  pure v

/-- The least `Output` nonce below $2^{11}$, the bound at difficulty 4, that completes
`bothSites`. -/
def outputNonce : Option UInt64 :=
  ((List.range (2 ^ 11)).map Nat.toUInt64).find? fun n =>
    (bothSites (some n)).runDuplex (fixedTranscript 0) matches .ok _

-- keep: (a) both point nonces are required and the three register weights consume no nonce
#guard match outputNonce with
  | some n =>
    match (bothSites (some n)).runDuplex (fixedTranscript 0) with
    | .ok (v, d, draws) =>
      v.finish == .error .planNotExhausted && draws.size == 32 &&
        match (v.registerRead id).runDuplex d with
        | .ok ((_, done), _, weights) => done.finish == .ok () && weights.size == 3
        | _ => false
    | .error _ => false
  | none => false

-- keep: (e) the `Output` site of positive difficulty without its nonce, after `F2` passed
#guard match (bothSites none).runDuplex (fixedTranscript 0) with
  | .error (.stage e) => e == .missingNonce 1
  | _ => false

-- keep: (e) `finish` before every planned site was met
#guard (withF2 2).finish == .error .planNotExhausted &&
  ({ withF2 2 with next := 1, plan := nativePlan 10 16 } : VectorVerifier).finish == .error .planNotExhausted

end BinaryJoltQed.Tests.Verifier.Grinding
