/-!
# WHIR schedules

A WHIR opening runs in levels. Level $i$ holds a committed oracle of $2^{k_i}$ Reed–Solomon
codewords. Each encodes a message of $2^{c_i}$ coefficients over a domain of $2^{d_i}$ positions.
The leaf at a position holds the $2^{k_i}$ codeword symbols there. The level folds $k_i$ variables
of the claim with one Sum-check round each. After the last level, $\mathrm{res}$ closing rounds fold
the remaining variables. The committed table has $\mu = t + 1$ variables, where $t$ is the row
exponent.

A schedule fixes these dimensions, the level kinds and the proof-of-work difficulties. A
difficulty of $g$ bits asks the prover for a nonce whose transcript check has $g$ zero bits. A
difficulty of 0 means the step has no proof of work.

This module defines schedules, the counts derived from them, the validity check and the list of
proof-of-work steps.

## Main definitions

* `LevelKind`, `Level`, `Schedule`: the schedule data.
* `Schedule.mu`, `Schedule.res`, `Schedule.samplesBefore`, `Schedule.offset`,
  `Schedule.batchBits`: counts derived from a schedule.
* `Level.validAt`, `validLevels`, `Schedule.valid`: the validity check.
* `Phase`, `Site`, `Schedule.grindSites`: the proof-of-work steps in transcript order.

## Main results

This module states no theorems. `Commitment/Whir/Schedule.lean` proves the dimension laws.

## References

* G. Arnon, A. Chiesa, G. Fenzi and E. Yogev, *WHIR: Reed–Solomon Proximity Testing with
  Super-Fast Verification*.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- How a level folds and which positions it opens.
`crates/binary-jolt-verifier/src/whir/params.rs::LevelKind` -/
inductive LevelKind where
  /-- An exact level folds with scalar rounds and opens every position. -/
  | exact
  /-- A Johnson level folds with affine rounds. The verifier draws `queries` positions with
  replacement from the transcript and opens each distinct position once. The draw needs proof
  of work of `positionBits` bits. Its soundness analysis uses
  list decoding up to the Johnson bound. -/
  | johnson (queries positionBits : Nat)
  deriving DecidableEq, Repr

/-- One level of a WHIR schedule. The oracle has $2^k$ codewords of messages with $2^c$
coefficients over $2^d$ positions.
`crates/binary-jolt-verifier/src/whir/params.rs::Level` -/
structure Level where
  /-- The fold form and the position rule. -/
  kind : LevelKind
  /-- The number $k$ of variables the level folds. A leaf holds $2^k$ field elements. -/
  k : Nat
  /-- The number $c$ of variables of each codeword's message. -/
  c : Nat
  /-- The base-2 logarithm $d$ of the number of domain positions. -/
  d : Nat
  /-- The proof-of-work difficulty of each of the $k$ fold rounds. -/
  foldBits : Array Nat
  /-- The proof-of-work difficulty of the batching challenge that starts the next level. -/
  nextBatchBits : Nat
  deriving DecidableEq, Repr

instance : Inhabited Level := ⟨⟨.exact, 0, 0, 0, #[], 0⟩⟩

/-- A WHIR schedule for one committed table.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule` -/
structure Schedule where
  /-- The row exponent $t$: the table has $2^t$ rows of 256 bits. -/
  logRows : Nat
  /-- The proof-of-work difficulty before the verifier draws the bridge challenge $\alpha$. -/
  bridgeBits : Nat
  /-- The levels, in opening order. -/
  levels : Array Level
  /-- The proof-of-work difficulty of each closing round. -/
  closingBits : Array Nat
  deriving DecidableEq, Repr

/-- The level is a Johnson level. -/
def Level.isJohnson (level : Level) : Bool :=
  match level.kind with
  | .exact => false
  | .johnson .. => true

/-- The proof-of-work difficulty before the verifier draws positions: 0 at an exact level,
which draws none. -/
def Level.positionBits (level : Level) : Nat :=
  match level.kind with
  | .exact => 0
  | .johnson _ positionBits => positionBits

/-- The number of field elements the verifier draws for positions. Each element gives four
32-bit words. Then `queries` positions need $\lceil \mathrm{queries} / 4 \rceil$ elements.
An exact level draws none.
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_positions` -/
def Level.wordDraws (level : Level) : Nat :=
  match level.kind with
  | .exact => 0
  | .johnson queries _ => (queries + 3) / 4

/-- The number of overflow coefficients the prover sends after the fold rounds. It is $k$ at a
Johnson level and 0 at an exact level.
`crates/binary-jolt-verifier/src/whir/params.rs::Level::overflow_len` -/
def Level.overflowLen (level : Level) : Nat := if level.isJohnson then level.k else 0

/-- The number of bytes in one leaf: 16 bytes for each of the $2^k$ field elements. -/
def Level.leafBytes (level : Level) : Nat := 16 * 2 ^ level.k

/-- The number $\mu = t + 1$ of variables of the committed table. The $256 \cdot 2^t$ bits of
the table are $2^{t+1}$ elements of the 128-bit field.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::mu` -/
def Schedule.mu (schedule : Schedule) : Nat := schedule.logRows + 1

/-- The number $\mathrm{res}$ of closing rounds, one per closing difficulty.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::res` -/
def Schedule.res (schedule : Schedule) : Nat := schedule.closingBits.size

/-- The number of out-of-domain samples sent with the root of level `i`. It is 2 when level `i` is a
Johnson level, and 0 otherwise. Past the last level there is no root and no sample.
Rust shifts the index by one. `samplesBefore 0` is Rust's `commit_samples()`, and
`samplesBefore (i + 1)` is Rust's `samples_after(i)`.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::commit_samples`,
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::samples_after` -/
def Schedule.samplesBefore (schedule : Schedule) (i : Nat) : Nat :=
  match schedule.levels[i]? with
  | some level => if level.isJohnson then 2 else 0
  | none => 0

/-- The number of out-of-domain samples sent with the commitment.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::commit_samples` -/
def Schedule.commitSamples (schedule : Schedule) : Nat := schedule.samplesBefore 0

/-- The number of variables folded before level `i`: $\sum_{j < i} k_j$. At `i` equal to the
number of levels it is the number of variables before the closing rounds.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::offset` -/
def Schedule.offset (schedule : Schedule) (i : Nat) : Nat :=
  ((schedule.levels.toList.take i).map (·.k)).sum

/-- The proof-of-work difficulty of the batching challenge that starts level `i`. Level 0 has no
batching pair $(\lambda, \gamma)$ and no batching proof of work. It batches the commit samples
with $\gamma_0$ instead. Level $i > 0$ takes the difficulty that level $i - 1$ records.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites` -/
def Schedule.batchBits (schedule : Schedule) (i : Nat) : Nat :=
  if i = 0 then 0 else (schedule.levels[i - 1]?.map (·.nextBatchBits)).getD 0

/-- The largest proof-of-work difficulty a schedule may ask for. -/
def maxScheduleBits : Nat := 20

/-- The checks on one level. They take the variables `remaining` before it, the level before it, and
whether it is the last level. In order, the conjuncts require:

* the level folds `remaining` variables down to $c$, with $0 < c < d \le 32$;
* one fold difficulty per fold round, and every difficulty at most `maxScheduleBits`;
* no batching challenge after the last level;
* fewer than $2^{63}$ bytes of leaves over the whole domain;
* at most 32 field elements per leaf at level 0;
* a smaller domain than the previous level, and a smaller $d + k$;
* at an exact level, $d < 32$;
* at a Johnson level, between 1 and $2^{16} - 1$ queries, $k \le \min(64, 2^c)$ and
  $2^c + k < 2^d$.

`crates/binary-jolt-verifier/src/whir/verify.rs::check_levels`,
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule` -/
def Level.validAt (level : Level) (remaining : Nat) (previous : Option Level) (isLast : Bool) :
    Bool :=
  level.k + level.c == remaining &&
  decide (0 < level.c) &&
  decide (level.c < level.d) &&
  decide (level.d ≤ 32) &&
  level.foldBits.size == level.k &&
  level.foldBits.all (decide <| · ≤ maxScheduleBits) &&
  decide (level.nextBatchBits ≤ maxScheduleBits) &&
  (!isLast || level.nextBatchBits == 0) &&
  decide (2 ^ level.d * level.leafBytes < 2 ^ 63) &&
  (match previous with
   | none => decide (level.k ≤ 5)
   | some previous =>
     decide (level.d < previous.d) && decide (level.d + level.k < previous.d + previous.k)) &&
  (match level.kind with
   | .exact => decide (level.d < 32)
   | .johnson queries positionBits =>
     decide (0 < queries) &&
     decide (queries < 2 ^ 16) &&
     decide (positionBits ≤ maxScheduleBits) &&
     decide (level.k ≤ min 64 (2 ^ level.c)) &&
     decide (2 ^ level.c + level.k < 2 ^ level.d))

/-- The checks on a list of levels, given the variables `remaining` before the first and the
level `previous` before it. Each level passes `Level.validAt`. The empty list passes when
`previous` is a level and `remaining` equals `closingRounds`. So the variables left after the
last level must equal `closingRounds`. A call with no previous level, as in `Schedule.valid`,
also requires a nonempty list. -/
def validLevels :
    List Level → (remaining : Nat) → (previous : Option Level) → (closingRounds : Nat) →
      Bool
  | [], remaining, previous, closingRounds => previous.isSome && remaining == closingRounds
  | level :: rest, remaining, previous, closingRounds =>
    level.validAt remaining previous rest.isEmpty &&
    validLevels rest level.c (some level) closingRounds

/-- The schedule is valid. Its row exponent lies in 1 through 32, and it has fewer than 256
levels. Every difficulty is at most `maxScheduleBits`. Its levels pass `validLevels`, starting
from $\mu$ variables and leaving $\mathrm{res}$ for the closing rounds. The proofs about a
schedule's dimensions need only this check. -/
def Schedule.valid (schedule : Schedule) : Bool :=
  decide (1 ≤ schedule.logRows) &&
  decide (schedule.logRows ≤ 32) &&
  decide (schedule.bridgeBits ≤ maxScheduleBits) &&
  decide (schedule.levels.size < 256) &&
  schedule.closingBits.all (decide <| · ≤ maxScheduleBits) &&
  validLevels schedule.levels.toList schedule.mu none schedule.res

/-- The phase of a WHIR proof-of-work step.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirPhase` -/
inductive Phase where
  /-- Before the bridge challenge $\alpha$. -/
  | bridge
  /-- Before the challenge of a fold round. -/
  | fold
  /-- Before the position draws of a Johnson level. -/
  | positions
  /-- Before the batching challenge that starts a level. -/
  | batch
  /-- Before the challenge of a closing round. -/
  | closing
  deriving DecidableEq, Repr

/-- The place of a proof-of-work step: its phase, its level and its round within the level.
Closing rounds use the number of levels as their level. Steps with one round per level use
round 0.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError::NonceShape` -/
structure Site where
  /-- The phase of the step. -/
  phase : Phase
  /-- The level of the step, counted from 0. -/
  level : Nat
  /-- The round of the step within its level, counted from 0. -/
  round : Nat
  deriving DecidableEq, Repr

/-- The proof-of-work steps of an opening in transcript order, each with its difficulty. Steps
of difficulty 0 are left out. The order starts with the bridge step. Each level then adds its
batching step, fold rounds and position step. The closing rounds come last.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites` -/
def Schedule.grindSites (schedule : Schedule) : List (Site × Nat) :=
  let rounds (phase : Phase) (level : Nat) (difficulties : Array Nat) :=
    difficulties.toList.zipIdx.map fun (bits, round) => ((⟨phase, level, round⟩ : Site), bits)
  let levels := schedule.levels.toList.zipIdx.flatMap fun (level, i) =>
    (⟨.batch, i, 0⟩, schedule.batchBits i) ::
      rounds .fold i level.foldBits ++ [(⟨.positions, i, 0⟩, level.positionBits)]
  let closing := rounds .closing schedule.levels.size schedule.closingBits
  ((⟨.bridge, 0, 0⟩, schedule.bridgeBits) :: levels ++ closing).filter fun site => site.2 ≠ 0

end BinaryJoltQed.Verifier.Whir
