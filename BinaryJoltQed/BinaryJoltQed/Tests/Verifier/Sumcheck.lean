import BinaryJoltQed.Tests.Transcript.Bytes
import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Sumcheck

/-!
# The compressed sum-check verifier

- `roundPowBits` against Rust's `round_pow_bits` at every degree of `fixtures/schedule.json`,
  which must be exactly 1 to 8.
- The scheduled rows of Rust's session vectors
  (`crates/binary-jolt-verifier/tests/vectors/session_vectors.json`, read here directly): every
  row is compared with its hand-made copy in `Tests/Transcript/Vectors.lean`, and `rounds` runs
  on one compressed round of each of the two compressed rows (`ordinary-D3`, `quotient-D2`),
  which must each occur once, reaching Rust's state and challenge at the difficulty `roundPowBits`
  gives the row's width.
- The `device_pow` rows of the same file: the row count and every field of every row are compared
  with `devicePow` in `Tests/Transcript/Vectors.lean`, and each prepared state must stop absorbing
  at the row's `nonce_word_index`, where the nonce word goes. `Tests/Transcript/Bytes.lean` checks
  the copies against raw absorbs and squeezes.
- `rounds` on Rust's two-round compressed sum-check of degree 3 (`fixtures/sumcheck.json`): the
  final claim, both challenges in round order and the final state, and the rejection of the same
  rounds with the two distinct nonces swapped.
- `#guard` tests of decompression of a compressed polynomial, of the zero-round case and of each
  rejection of `NonceSchedule.ofList`.
-/

namespace BinaryJoltQed.Tests.Verifier.Sumcheck

open Lean BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Tests.Verifier.Fixtures
open BinaryJoltQed.Tests.Transcript
  (DevicePow ScheduledRound Snapshot devicePow scheduledRounds fieldOfHex)

/-- `fixtures/schedule.json`. -/
def schedule : String := include_str "../../../fixtures/schedule.json"

/-- `fixtures/sumcheck.json`. -/
def sumcheckFixture : String := include_str "../../../fixtures/sumcheck.json"

/-- Rust's session vectors. `lakefile.toml` declares the file as an input of `FixtureTests`. -/
def sessionVectors : String :=
  include_str "../../../../crates/binary-jolt-verifier/tests/vectors/session_vectors.json"

/-- `roundPowBits` at every degree of `round_pow_bits`, which must be 1 to 8. -/
def checkRoundBits : Except String Unit := do
  let mut degrees := []
  for entry in ← arr (← body schedule) "round_pow_bits" do
    let degree ← nat entry "degree"
    unless roundPowBits degree = some (← nat entry "bits") do
      throw s!"roundPowBits {degree} differs from Rust"
    degrees := degrees ++ [degree]
  unless degrees = List.range' 1 8 do throw s!"checked the degrees {degrees}, not 1 to 8"

-- keep: (c) the round difficulty checked against Rust's `round_pow_bits`
#eval fixtureCheck checkRoundBits

/-- The compressed round of degree `d` with coefficients `cs`. -/
def compressedOf (cs : Array F128) (d : Nat) : Except String (CompressedRound d) :=
  if h : cs.size = d then pure ⟨⟨cs, h⟩⟩ else throw s!"{cs.size} coefficients, not {d}"

/-! ## Session-vector rounds -/

/-- A session-vector snapshot. -/
def snapshotOf (j : Json) : Except String Snapshot := do
  pure ⟨← str j "lanes", ← nat j "absorb_pos", ← nat j "squeeze_pos"⟩

/-- Field `k` of `j` read by `read`, or `none` at `null`. -/
def optional {α : Type} (j : Json) (k : String) (read : Json → Except String α) :
    Except String (Option α) := do
  match ← get j k with
  | .null => pure none
  | v => some <$> read v

/-- A `scheduled_rounds` row. -/
def scheduledRow (j : Json) : Except String ScheduledRound := do
  pure {
    kind := ← str j "kind"
    fields := (← (← arr j "fields").mapM (·.getStr?)).toList
    bits := ← nat j "bits"
    absorbedWords := ← nat j "absorbed_words"
    squeezedWords := ← nat j "squeezed_words"
    before := ← snapshotOf (← get j "before")
    round := ← snapshotOf (← get j "round")
    nonce := ← optional j "nonce" fun v => do
      let n ← v.getNat?
      unless n < 2 ^ 64 do throw s!"nonce {n} is not a word"
      pure n.toUInt64
    check := ← optional j "check" (·.getStr?)
    challenge := ← str j "challenge"
    final := ← snapshotOf (← get j "final") }

/-- The two snapshots are equal. -/
def sameSnapshot (a b : Snapshot) : Bool :=
  a.lanes == b.lanes && a.absorbed == b.absorbed && a.squeezed == b.squeezed

/-- The two rows are equal field by field. -/
def sameRow (a b : ScheduledRound) : Bool :=
  a.kind == b.kind && a.fields == b.fields && a.bits == b.bits &&
    a.absorbedWords == b.absorbedWords && a.squeezedWords == b.squeezedWords &&
    sameSnapshot a.before b.before && sameSnapshot a.round b.round && a.nonce == b.nonce &&
    a.check == b.check && a.challenge == b.challenge && sameSnapshot a.final b.final

/-- The `scheduled_rounds` rows of Rust's session vectors. -/
def rustRows : Except String (List ScheduledRound) := do
  let root ← Json.parse sessionVectors
  pure (← (← arr (← get root "0") "scheduled_rounds").mapM scheduledRow).toList

/-- The only row of `rows` named `kind`. -/
def rowNamed (rows : List ScheduledRound) (kind : String) : Except String ScheduledRound :=
  match rows.filter (·.kind == kind) with
  | [r] => pure r
  | rs => throw s!"{rs.length} rows named {kind}"

/-- `rounds` on the one compressed round of row `kind`, of degree `d`, at the schedule of the
row's nonce: the schedule's difficulty is the row's, and the round reaches the row's final state
and draws its challenge. The claim is arbitrary: it changes only the result. -/
def checkRow (rows : List ScheduledRound) (kind : String) (d : Nat) [NeZero d] :
    Except String Unit := do
  let r ← rowNamed rows kind
  let p ← compressedOf (r.fields.map fieldOfHex).toArray d
  let ns ← (NonceSchedule.ofList 1 d r.nonce.toList).mapError fun e => s!"{kind}: {repr e}"
  unless ns.bits = r.bits do throw s!"{kind}: difficulty {ns.bits}, Rust {r.bits}"
  match (rounds (ε := Unit) 1 d 0 #v[p] ns).runDuplex r.start with
  | .ok ((_, chs), dup, cs) =>
    unless chs[0] == fieldOfHex r.challenge && cs == #[chs[0]] && r.final.matches dup do
      throw s!"{kind}: the challenge or the final state differs from Rust"
  | .error _ => throw s!"{kind}: the round rejects"

/-- The copies in `Tests/Transcript/Vectors.lean` are Rust's rows, and the compressed rows of
degree 3 and 2 each occur once and pass `checkRow`. -/
def checkRows : Except String Unit := do
  let rows ← rustRows
  unless rows.length = scheduledRounds.length && (rows.zip scheduledRounds).all
      fun (a, b) => sameRow a b do
    throw "the rows of Tests/Transcript/Vectors.lean differ from Rust's session vectors"
  checkRow rows "ordinary-D3" 3
  checkRow rows "quotient-D2" 2

-- keep: (d) compressed rounds of degree 3 and 2 follow Rust's transcript order and difficulty
#eval fixtureCheck checkRows

/-! ## Device proof-of-work rows -/

/-- Field `k` of `j` as a 64-bit word. -/
def wordField (j : Json) (k : String) : Except String UInt64 := do
  let n ← nat j k
  unless n < 2 ^ 64 do throw s!"{k} {n} is not a word"
  pure n.toUInt64

/-- A `device_pow` row and its `nonce_word_index`. The JSON's `seed` is the row's body. -/
def devicePowRow (j : Json) : Except String (DevicePow × Nat) := do
  pure (⟨← nat j "bits", ← str j "seed", ← wordField j "nonce", ← wordField j "check",
    ← snapshotOf (← get j "prepared"), ← str j "next", ← snapshotOf (← get j "final")⟩,
    ← nat j "nonce_word_index")

/-- The two device rows are equal field by field. -/
def sameDevicePow (a b : DevicePow) : Bool :=
  a.bits == b.bits && a.body == b.body && a.nonce == b.nonce && a.check == b.check &&
    sameSnapshot a.prepared b.prepared && a.next == b.next && sameSnapshot a.final b.final

/-- The copies in `Tests/Transcript/Vectors.lean` are Rust's `device_pow` rows, in order, and each
prepared state has absorbed exactly up to the row's nonce word. -/
def checkDevicePow : Except String Unit := do
  let root ← Json.parse sessionVectors
  let rows := (← (← arr root "device_pow").mapM devicePowRow).toList
  unless rows.length = devicePow.length && (rows.zip devicePow).all
      fun ((a, _), b) => sameDevicePow a b do
    throw "the device_pow rows of Tests/Transcript/Vectors.lean differ from Rust's session vectors"
  unless rows.all fun (r, word) => r.prepared.absorbed = 8 * word do
    throw "a prepared state does not stop at its nonce word"

-- keep: (d) the hand-made device proof-of-work rows are Rust's session-vector rows
#eval fixtureCheck checkDevicePow

/-! ## Two rounds -/

/-- `rounds` on Rust's two rounds of degree 3 from `fixed_transcript seed`: the schedule has
Rust's difficulty and two distinct nonces; the output claim, the challenges in round order, the
draws and the final state are Rust's; and the schedule with the nonces swapped rejects. -/
def checkTwoRounds : Except String Unit := do
  let j ← body sumcheckFixture
  unless (← nat j "degree") = 3 do throw "the fixture's degree is not 3"
  let rs ← (← arr j "rounds").mapM fun r => do
    compressedOf (← (← r.getArr?).mapM fun c => do field (← c.getStr?)) 3
  let some ps := (if h : rs.size = 2 then some (⟨rs, h⟩ : Vector _ 2) else none)
    | throw s!"{rs.size} rounds, not 2"
  let nonces := (← words (← get j "nonces")).toList
  unless nonces.length = 2 && nonces.eraseDups.length = 2 do
    throw s!"the nonces {nonces} are not two distinct nonces"
  let ns ← (NonceSchedule.ofList 2 3 nonces).mapError fun e => s!"schedule: {repr e}"
  unless ns.bits = (← nat j "bits") do throw s!"difficulty {ns.bits} differs from Rust"
  let start := fixedTranscript (← word j "seed")
  checkState "before" start (← get j "before")
  let claim ← field (← str j "claim")
  let expected ← (← arr j "challenges").mapM fun c => do field (← c.getStr?)
  match (rounds (ε := Unit) 2 3 claim ps ns).runDuplex start with
  | .ok ((c, chs), dup, cs) =>
    unless chs.toArray == expected && cs == expected do throw "the challenges differ from Rust"
    unless c == (← field (← str j "final_claim")) do throw "the final claim differs from Rust"
    checkState "after" dup (← get j "after")
  | .error _ => throw "the rounds reject"
  unless (← str j "swapped_nonces") = "reject" do throw "Rust accepts the swapped nonces"
  let swapped ← (NonceSchedule.ofList 2 3 nonces.reverse).mapError fun e => s!"swap: {repr e}"
  if (rounds (ε := Unit) 2 3 claim ps swapped).runDuplex start matches .ok _ then
    throw "the rounds accept the swapped nonces"

-- keep: (c) two rounds reach Rust's challenges, final claim and state, and reject swapped nonces
#eval fixtureCheck checkTwoRounds

/-! ## Decompression -/

/-- `x` as a field element. -/
def f (x : Nat) : F128 := BF128Ghash.ofBitVec (BitVec.ofNat 128 x)

/-- The polynomial $3 + 5X + 7X^2 + 11X^3$, its claim $p(0) + p(1)$ and its compressed form. -/
def cubic : Vector F128 4 := #v[f 3, f 5, f 7, f 11]

-- keep: (c) decompression recovers the polynomial from its claim and compressed form
#guard decompress (eval cubic 0 + eval cubic 1) ⟨#v[f 3, f 7, f 11]⟩ == cubic

-- keep: (a) zero rounds draw nothing and return the input claim
#guard match NonceSchedule.ofList 0 3 [] with
  | .ok ns =>
    match (rounds (ε := Unit) 0 3 (f 9) #v[] ns).runReplay [] with
    | .ok ((c, rs), rest) => c == f 9 && rs.size == 0 && rest.isEmpty
    | .error _ => false
  | .error _ => false

/-! ## Nonce schedules -/

/-- The error of `NonceSchedule.ofList`, if any. -/
def scheduleError (n d : Nat) (nonces : List UInt64) : Option SumcheckError :=
  match NonceSchedule.ofList n d nonces with
  | .ok _ => none
  | .error e => some e

-- keep: (e) a round count with a missing nonce, and a nonce at difficulty 0
#guard scheduleError 2 3 [1] == some (.wrongNumberOfPowNonces 2 1) &&
  scheduleError 2 1 [1] == some (.wrongNumberOfPowNonces 0 1) && scheduleError 2 1 [] == none

-- keep: (e) a nonce at $2^{\mathrm{bits}+7}$ at difficulty 2, after one below it
#guard scheduleError 2 3 [511, 512] == some (.nonceOutOfRange 1)

-- keep: (e) a degree whose difficulty would exceed 57 bits
#guard scheduleError 1 (2 ^ 57 + 1) [0] == some (.powDifficulty (2 ^ 57 + 1)) &&
  roundPowBits (2 ^ 57) == some 57

end BinaryJoltQed.Tests.Verifier.Sumcheck
