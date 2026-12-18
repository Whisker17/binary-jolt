import BinaryJoltQed.Verifier.Transcript.Duplex
import BinaryJoltQed.Verifier.Transcript.Encode

/-!
# Transcript programs

A verifier stage is a program of the free monad `FS`: it absorbs messages, draws `F128`
challenges and checks proofs of work. Two interpreters run a program: `FS.runDuplex` on the Keccak
duplex, and `FS.runReplay` on a list of draws. `FS.runReplay_of_runDuplex` relates the two, and
`FS.mapError` relabels a program's errors. The interpreters work as follows:

- `FS.runDuplex` runs it on the Keccak duplex and records every drawn vector in draw order;
- `FS.runReplay` ignores absorbs, takes the draws from a list, and checks only the shape of each
  proof of work.

`FS.runReplay_of_runDuplex` says that a program the duplex accepts also accepts on the replay of
the challenges the duplex drew, with the same result. The initial duplex state of a verifier run
is the checked preamble (`preamble`, `Session.lean`); stage programs start after it.

Rust draws through `FieldTranscript::challenge_vector` and `challenge_powers`
(`crates/jolt-transcript/src/transcript.rs::challenge_powers`,
`upstream/crates/jolt-transcript/src/transcript.rs::FieldTranscript::challenge_vector`,
`crates/jolt-transcript/src/transcript.rs::draw`), with the length cap `MAX_CHALLENGE_BYTES`
(`crates/jolt-transcript/src/challenge.rs::MAX_CHALLENGE_BYTES`,
`crates/jolt-transcript/src/challenge.rs::message_bytes`) and the plain little-endian decoding of
each 16-byte group (`crates/jolt-algebra/src/binary/f128.rs::from_bytes_le_checked`). The proof of
work is `check_submitted_public_grind`
(`crates/jolt-transcript/src/transcript.rs::check_submitted_public_grind`) over `SpongePow`
(`crates/jolt-transcript/src/pow.rs::nonce_word`, `crates/jolt-transcript/src/pow.rs::SpongePow`,
`crates/jolt-transcript/src/pow.rs::SpongePow::new`,
`crates/jolt-transcript/src/pow.rs::SpongePow::accepts`).

Both interpreters are defined by structural pattern matching: a direct use of `FS.rec` fails code
generation.
-/

namespace BinaryJoltQed.Verifier.Transcript

/-- The largest challenge message, in bytes: `MAX_CHALLENGE_BYTES`
(`crates/jolt-transcript/src/challenge.rs::MAX_CHALLENGE_BYTES`). -/
def maxChallengeBytes : Nat := 2 ^ 24

/-- The length check of a draw of `n` field elements, `message_bytes`
(`crates/jolt-transcript/src/challenge.rs::message_bytes`): its bytes, `challenge_bytes` of `n` (the
count times `NUM_BYTES`, rounded up to a word of `WORD_BYTES = 8`, `challenge.rs::binary_codec` and
`crates/jolt-transcript/src/codec.rs::WORD_BYTES`), which is `16 n` since `F128` has `NUM_BYTES =
16` (`crates/jolt-algebra/src/binary/f128.rs::NUM_BYTES`), are at most `maxChallengeBytes`. Both
interpreters test it before a draw. Cost: O(1). -/
abbrev drawFits (n : Nat) : Prop := 16 * n ≤ maxChallengeBytes

/-- The largest proof-of-work difficulty, `MAX_POW_BITS`
(`crates/jolt-transcript/src/grind_bits.rs::MAX_POW_BITS`). -/
def maxPowBits : Nat := 57

/-- A transcript failure, as opposed to a stage's own error. -/
inductive TranscriptError where
  /-- A draw of more than `maxChallengeBytes` bytes. -/
  | challengeTooLong
  /-- A proof of work with a nonce at difficulty 0, without one at a positive difficulty, with
  one above $2^{\mathrm{bits}+7}-1$, or at a difficulty above `maxPowBits`. -/
  | grindShape
  /-- A proof of work whose check word fails the difficulty. -/
  | grindRejected
  /-- A replay that runs out of recorded challenges. -/
  | replayExhausted
  deriving DecidableEq, Repr

/-- The failure of a transcript program: a stage error or a transcript error. -/
inductive Failure (ε : Type) where
  | stage (e : ε)
  | transcript (e : TranscriptError)
  deriving DecidableEq, Repr

/-- A transcript program with stage errors `ε` and result `α`. -/
inductive FS (ε α : Type) where
  | pure : α → FS ε α
  | fail : ε → FS ε α
  /-- Absorb one message, then continue. -/
  | absorb : Msg → FS ε α → FS ε α
  /-- Draw `n` field elements, then continue with them. -/
  | draw : (n : Nat) → (Vector F128 n → FS ε α) → FS ε α
  /-- Check a proof of work at difficulty `bits` with an optional nonce, then continue. -/
  | grind : (bits : Nat) → Option UInt64 → FS ε α → FS ε α

namespace FS

variable {ε α β : Type}

/-- Sequencing, by structural recursion on the first program. -/
def bind : FS ε α → (α → FS ε β) → FS ε β
  | .pure a, f => f a
  | .fail e, _ => .fail e
  | .absorb m k, f => .absorb m (bind k f)
  | .draw n k, f => .draw n fun v => bind (k v) f
  | .grind bits nonce k, f => .grind bits nonce (bind k f)

/-- Relabel the stage errors of a program, for running a scheme's programs inside a verifier
whose errors wrap the scheme's (Rust's `BinaryJoltVerifierError::Opening`). -/
def mapError {ε' : Type} (f : ε → ε') : FS ε α → FS ε' α
  | .pure a => .pure a
  | .fail e => .fail (f e)
  | .absorb m k => .absorb m (mapError f k)
  | .draw n k => .draw n fun v => mapError f (k v)
  | .grind bits nonce k => .grind bits nonce (mapError f k)

instance : Monad (FS ε) where
  pure := FS.pure
  bind := FS.bind

end FS

/-! ## Operations -/

/-- Absorb one message. -/
def absorbMsg {ε : Type} (m : Msg) : FS ε Unit := .absorb m (.pure ())

/-- Draw `n` field elements. -/
def drawF {ε : Type} (n : Nat) : FS ε (Vector F128 n) := .draw n .pure

/-- Draw one field element. -/
def challenge {ε : Type} : FS ε F128 := .draw 1 fun v => .pure v[0]

/-- `1, γ, …, γ^(n-1)` (`challenge_powers`,
`crates/jolt-transcript/src/transcript.rs::challenge_powers`).
-/
def powers (γ : F128) (n : Nat) : Array F128 :=
  (List.range n).foldl (fun (acc : Array F128 × F128) _ => (acc.1.push acc.2, acc.2 * γ))
    (#[], 1) |>.1

/-- Draw one element `γ`, even at `n = 0`, and return `1, γ, …, γ^(n-1)`. -/
def challengePowers {ε : Type} (n : Nat) : FS ε (Array F128) :=
  .draw 1 fun v => .pure (powers v[0] n)

/-- Check a proof of work. -/
def checkGrind {ε : Type} (bits : Nat) (nonce : Option UInt64) : FS ε Unit :=
  .grind bits nonce (.pure ())

/-- Fail with a stage error. -/
def failWith {ε α : Type} (e : ε) : FS ε α := .fail e

/-! ## The proof of work -/

/-- The shape of a proof of work, which replay checks: no nonce at difficulty 0, or a
difficulty in `1..=maxPowBits` with a nonce at most $2^{\mathrm{bits}+7}-1$ (`SpongePow::new` and
`last_nonce`, `crates/jolt-transcript/src/pow.rs::SpongePow::new`,
`crates/jolt-transcript/src/pow.rs::last_nonce`). -/
def grindShape (bits : Nat) (nonce : Option UInt64) : Bool :=
  match nonce with
  | none => bits == 0
  | some n => 1 ≤ bits && bits ≤ maxPowBits && n.toNat ≤ 2 ^ (bits + 7) - 1

/-- `SpongePow::accepts` (`crates/jolt-transcript/src/pow.rs::accepts`): there are exactly
`CHECK_BYTES` $=8$ check bytes (`crates/jolt-transcript/src/pow.rs::CHECK_BYTES`), and the low
`bits` bits of their little-endian word are zero. -/
def powAccepts (bits : Nat) (check : ByteArray) : Bool :=
  check.size == 8 && readLE check 0 8 % 2 ^ bits == 0

/-- The hash check of a nonce
(`crates/jolt-transcript/src/transcript.rs::check_submitted_public_grind`): absorb it as one
little-endian word, squeeze eight bytes and test them. Returns the verdict and the state after,
which Rust's transcript keeps even when the check fails. Cost: one absorb and one squeeze, O(1)
permutations.
-/
def powCheck (bits : Nat) (n : UInt64) (d : Duplex) : Bool × Duplex :=
  let (check, d') := (d.absorb (le64 n)).squeeze 8
  (powAccepts bits check, d')

/-- The proof-of-work check on the duplex: at difficulty 0 the state is unchanged; otherwise
`powCheck` of the nonce. -/
def grindDuplex (bits : Nat) (nonce : Option UInt64) (d : Duplex) :
    Except TranscriptError Duplex :=
  if grindShape bits nonce then
    match nonce with
    | none => .ok d
    | some n =>
      let (ok, d') := powCheck bits n d
      if ok then .ok d' else .error .grindRejected
  else .error .grindShape

/-! ## Draws on the duplex -/

/-- Decode `n` field elements from `16 n` squeezed bytes. -/
def decodeFields (out : ByteArray) (n : Nat) : Vector F128 n :=
  Vector.ofFn fun i => ofLE128 out (16 * i.val)

/-- One draw of `n` elements on the duplex: one squeeze of `16 n` bytes. A zero-length draw
squeezes nothing, so it leaves the state unchanged. -/
def drawDuplex (n : Nat) (d : Duplex) : Except TranscriptError (Vector F128 n × Duplex) :=
  if drawFits n then
    let (out, d') := d.squeeze (16 * n)
    .ok (decodeFields out n, d')
  else .error .challengeTooLong

/-! ## Interpreters -/

namespace FS

variable {ε α : Type}

/-- Run a program on the duplex after the draws `acc`, returning the result, the final state
and `acc` followed by every element drawn, in draw order. Appending to the accumulator keeps a
run linear in the number of draws. -/
def runDuplexFrom : FS ε α → Duplex → Array F128 → Except (Failure ε) (α × Duplex × Array F128)
  | .pure a, d, acc => .ok (a, d, acc)
  | .fail e, _, _ => .error (.stage e)
  | .absorb m k, d, acc => runDuplexFrom k (d.absorb m.encode) acc
  | .draw n k, d, acc =>
    match drawDuplex n d with
    | .error e => .error (.transcript e)
    | .ok (v, d') => runDuplexFrom (k v) d' (acc ++ v.toArray)
  | .grind bits nonce k, d, acc =>
    match grindDuplex bits nonce d with
    | .error e => .error (.transcript e)
    | .ok d' => runDuplexFrom k d' acc

/-- Run a program on the duplex, returning the result, the final state and every drawn
element in draw order. -/
def runDuplex (p : FS ε α) (d : Duplex) : Except (Failure ε) (α × Duplex × Array F128) :=
  runDuplexFrom p d #[]

/-- Run a program on a recorded challenge list, returning the result and the unused rest. A
draw of `n` takes the first `n` elements, so a run is linear in the length of the list. -/
def runReplay : FS ε α → List F128 → Except (Failure ε) (α × List F128)
  | .pure a, cs => .ok (a, cs)
  | .fail e, _ => .error (.stage e)
  | .absorb _ k, cs => runReplay k cs
  | .draw n k, cs =>
    if drawFits n then
      let taken := cs.take n
      if h : taken.length = n then
        runReplay (k ⟨taken.toArray, by simp [h]⟩) (cs.drop n)
      else .error (.transcript .replayExhausted)
    else .error (.transcript .challengeTooLong)
  | .grind bits nonce k, cs =>
    if grindShape bits nonce then runReplay k cs else .error (.transcript .grindShape)

theorem grindShape_of_grindDuplex {bits : Nat} {nonce : Option UInt64} {d d' : Duplex}
    (h : grindDuplex bits nonce d = .ok d') : grindShape bits nonce = true := by
  unfold grindDuplex at h
  split at h
  · assumption
  · cases h

/-- The accumulator form of `runReplay_of_runDuplex`: a run from `acc` appends the drawn
elements to `acc`, and replaying them, followed by any further list, gives the same result. -/
theorem runReplay_of_runDuplexFrom (p : FS ε α) {d d' : Duplex} {a : α} {acc cs : Array F128}
    (rest : List F128) (h : p.runDuplexFrom d acc = .ok (a, d', cs)) :
    ∃ out, cs = acc ++ out ∧ p.runReplay (out.toList ++ rest) = .ok (a, rest) := by
  induction p generalizing d acc with
  | pure b =>
    simp only [runDuplexFrom, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, -, rfl⟩ := h
    exact ⟨#[], by simp, by simp [runReplay]⟩
  | fail e => simp [runDuplexFrom] at h
  | absorb m k ih =>
    simp only [runDuplexFrom] at h
    obtain ⟨out, hcs, hr⟩ := ih h
    exact ⟨out, hcs, by simpa [runReplay] using hr⟩
  | draw n k ih =>
    simp only [runDuplexFrom] at h
    split at h
    · cases h
    · rename_i v d₁ hdraw
      have hcap : drawFits n := by
        unfold drawDuplex at hdraw
        split at hdraw
        · assumption
        · cases hdraw
      obtain ⟨out, hcs, hr⟩ := ih v h
      refine ⟨v.toArray ++ out, by simp [hcs, Array.append_assoc], ?_⟩
      obtain ⟨arr, harr⟩ := v
      have hl : arr.toList.length = n := by simp [harr]
      have e : (Vector.toArray ⟨arr, harr⟩ ++ out).toList ++ rest =
          arr.toList ++ (out.toList ++ rest) := by simp
      have ht : List.take n (arr.toList ++ (out.toList ++ rest)) = arr.toList :=
        List.take_left' hl
      have hv : ∀ h', (Vector.mk (List.take n (arr.toList ++ (out.toList ++ rest))).toArray h' :
          Vector F128 n) = ⟨arr, harr⟩ := by
        intro h'
        apply Vector.toArray_inj.mp
        simp [ht]
      rw [e, runReplay, ite_eq_left hcap]
      simp only [ht, hl, dite_true]
      rw [List.drop_left' hl]
      simpa using hr
  | grind bits nonce k ih =>
    simp only [runDuplexFrom] at h
    split at h
    · cases h
    · rename_i d₁ hg
      obtain ⟨out, hcs, hr⟩ := ih h
      exact ⟨out, hcs, by simp [runReplay, grindShape_of_grindDuplex hg, hr]⟩

/-- A program the duplex accepts accepts on the replay of the drawn challenges, with the same
result, followed by any further list. -/
theorem runReplay_of_runDuplex (p : FS ε α) {d d' : Duplex} {a : α} {cs : Array F128}
    (rest : List F128) (h : p.runDuplex d = .ok (a, d', cs)) :
    p.runReplay (cs.toList ++ rest) = .ok (a, rest) := by
  obtain ⟨out, rfl, hr⟩ := runReplay_of_runDuplexFrom p rest h
  simpa using hr

/-- Replay of a sequence: replay the first program, then the continuation on what it left. -/
theorem runReplay_bind {β : Type} (p : FS ε α) (f : α → FS ε β) (cs : List F128) :
    (p >>= f).runReplay cs =
      match p.runReplay cs with
      | .ok (a, rest) => (f a).runReplay rest
      | .error e => .error e := by
  show (p.bind f).runReplay cs = _
  induction p generalizing cs with
  | pure a => rfl
  | fail e => rfl
  | absorb m k ih => exact ih cs
  | draw n k ih =>
    simp only [bind, runReplay]
    split
    · split
      · exact ih _ _
      · rfl
    · rfl
  | grind bits nonce k ih =>
    simp only [bind, runReplay]
    split
    · exact ih cs
    · rfl

end FS

end BinaryJoltQed.Verifier.Transcript
