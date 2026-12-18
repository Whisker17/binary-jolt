import BinaryJoltQed.Verifier.Grinding
import CompPoly.Fields.Binary.BF128Ghash.Impl

/-!
# The generic compressed sum-check verifier

Rust's verifier of compressed clear sum-check rounds of one public degree $d \ge 1$
(`upstream/crates/jolt-sumcheck/src/verifier.rs::SumcheckVerifier::verify_compressed_scheduled_borrowed`,
with a uniform scheduled-width schedule). A compressed round carries every coefficient of its
polynomial except the linear one, `[c0, c2, …, cd]`. The `ScheduledWidth` arm absorbs the
coefficients as one private message (`upstream/crates/jolt-sumcheck/src/round_proof.rs:31`). The verifier recovers the
linear coefficient from the running claim, so that $p(0) + p(1)$ equals the claim by construction
(`decompress_endpoints`). Each round absorbs the coefficients, checks the round's proof of work,
draws one challenge $r$ and sets the claim to $p(r)$ (`eval_round_wire`,
`crates/jolt-poly/src/compressed_univariate.rs::eval_round_wire`,
`crates/jolt-poly/src/compressed_univariate.rs::horner_above_constant`,
`crates/jolt-poly/src/compressed_univariate.rs::recover_compressed_terms`); `decompress` does the
recovery. The round's difficulty is `roundPowBits`, Rust's `round_pow_bits`
(`crates/jolt-sumcheck/src/pow.rs::round_pow_bits`), through `grindBitsForLoss`
(`crates/jolt-transcript/src/grind_bits.rs::grind_bits_for_loss`). `NonceSchedule.ofList` makes
Rust's nonce count check (`RoundNonces::scheduled`,
`crates/jolt-sumcheck/src/pow.rs::RoundNonces::scheduled`, which on a uniform schedule is the check
of `RoundNonces::new`) and the decoder's range check. `rounds`, the only public entry, runs the
rounds at the schedule's difficulty, and `rounds_chain` gives the chain of claims of a replay that
accepts. This note ends with the two boundaries where Lean accepts less than Rust or leaves a check
to the wire decoder.

- `roundPowBits` is `round_pow_bits` (`crates/jolt-sumcheck/src/pow.rs::round_pow_bits`) for `F128`,
  whose challenge set has $2^{128}$ elements: `grind_bits_for_loss`
  (`crates/jolt-transcript/src/grind_bits.rs::target`,
  `crates/jolt-transcript/src/grind_bits.rs::grind_bits_for_loss`) at 128 security bits.
- `NonceSchedule n d` holds the nonces of `n` rounds of degree `d`: none at difficulty 0, otherwise
  one per round, each of the shape the transcript checks (`grindShape`: at most
  $2^{\mathrm{bits}+7} - 1$). `NonceSchedule.ofList` makes Rust's count check (`RoundNonces::new`,
  `pow.rs::RoundNonces::new`) and the range check of the native nonce decoder.
- `rounds` runs the rounds; `rounds_chain` says that a replay that accepts produces a chain of
  claims from the input claim to the output claim, each the sum of its round polynomial on
  $\{0, 1\}$ and each next one that polynomial at the round's challenge. `rounds` is the only
  public entry: the one-round step and its recursion take a difficulty as an argument and are
  private, so every caller runs at the difficulty of a `NonceSchedule`, `roundPowBits d`.

Rust's run-time shape checks (`validate_compressed_scheduled`,
`verifier.rs::SumcheckVerifier::validate_compressed_scheduled`, through `compressed_nonces` at
`verifier.rs::SumcheckVerifier::compressed_nonces`,
`verifier.rs::SumcheckVerifier::check_compressed_width`: the round count and every round's width)
are type facts here: the rounds are a `Vector` of `n` rounds of `d` coefficients each. The degree is
positive, because a round of degree 0 carries no coefficient and every constant polynomial has
$p(0) + p(1) = 0$ in characteristic two.

Two boundaries differ from Rust's. Both only narrow what Lean accepts or belong to another layer:
- The schedule accepts every difficulty `roundPowBits` gives, up to 57 bits, as Rust's generic
  pricing does (`MAX_POW_BITS`, `grind_bits.rs::MAX_POW_BITS`): at degree $2^{25} + 1$ it is 26
  bits. Rust's native proof format prices the rounds of a batch from its largest degree
  (`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::native`). The pricing function
  rejects a difficulty above `MAX_GRINDING_BITS = 25`
  (`grinding.rs::phase_bits`,
  `crates/binary-jolt-keccak/src/nonce.rs::MAX_GRINDING_BITS`,
  `crates/binary-jolt-keccak/src/nonce.rs::GrindBits::new`). The decoder reads each round's nonce
  as one little-endian `u64` below $2^{\mathrm{bits}+7}$, after the round's coefficients
  (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::read_round`,
  `crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce`,
  `crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound`). Those checks belong to the
  wire decoder (`Decode.lean`), not to this reducer.
- With zero rounds Rust prices nothing: `RoundNonces::scheduled` maps over an empty degree list
  (`crates/jolt-sumcheck/src/pow.rs::RoundNonces::scheduled`). `rounds` still needs a
  `NonceSchedule`, whose `bits_eq` requires a degree with a difficulty, so Lean rejects zero rounds
  of a degree above $2^{57}$, which Rust accepts.
-/

namespace BinaryJoltQed.Verifier.Sumcheck

open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Grinding

/-! ## Round difficulty -/

/-- `SECURITY_BITS` (`crates/jolt-transcript/src/grind_bits.rs::SECURITY_BITS`). -/
def securityBits : Nat := 128

/-- `MAX_SECURITY_BITS` (`crates/jolt-transcript/src/grind_bits.rs::MAX_SECURITY_BITS`). -/
def maxSecurityBits : Nat := 192

/-- The size of the `F128` challenge set, $2^{128}$ (`ChallengeCodec::challenge_set_size`, checked
by Rust in `crates/jolt-transcript/src/grind_bits.rs::binary_codecs_count_their_fields`). -/
def challengeSetSize : Nat := 2 ^ 128

/-- `grind_bits_for_loss` (`crates/jolt-transcript/src/grind_bits.rs::grind_bits_for_loss`): the
least difficulty $b \le 57$ (`MAX_POW_BITS`, `grind_bits.rs::MAX_POW_BITS`) with $|C| \cdot 2^b \ge
L \cdot 2^\lambda$. Rust starts from the difference of the bit widths and adds one bit when the
challenge set is below `target`, $\lceil L \cdot 2^\lambda / 2^b \rceil$ (`grind_bits.rs::target`);
for an integer $|C|$ that comparison is $|C| \cdot 2^b < L \cdot 2^\lambda$. `none` is any of Rust's
errors. -/
def grindBitsForLoss (loss challengeSet security : Nat) : Option Nat :=
  if loss = 0 ∨ maxSecurityBits < security then none
  else
    let available := bitWidth challengeSet
    let bits := bitWidth loss + security - available
    if available = 0 ∨ maxPowBits < bits then none
    else
      let bits := if challengeSet * 2 ^ bits < loss * 2 ^ security then bits + 1 else bits
      if maxPowBits < bits then none else some bits

/-- `round_pow_bits` (`crates/jolt-sumcheck/src/pow.rs::round_pow_bits`): the difficulty of a round
of degree at most `degree`, priced at a loss of `max degree 1`. `none` is
`SumcheckError::PowDifficulty`. -/
def roundPowBits (degree : Nat) : Option Nat :=
  grindBitsForLoss (max degree 1) challengeSetSize securityBits

/-! ## Compressed rounds -/

/-- Horner evaluation of the polynomial with coefficients `cs`, constant first. -/
def evalList (cs : List F128) (x : F128) : F128 := cs.foldr (fun a acc => a + x * acc) 0

/-- Evaluation of a coefficient vector, constant first. -/
def eval {k : Nat} (cs : Vector F128 k) (x : F128) : F128 := evalList cs.toList x

/-- A compressed round of degree `d`: the coefficients `c0, c2, …, cd`. -/
structure CompressedRound (d : Nat) where
  coeffs : Vector F128 d

namespace CompressedRound

variable {d : Nat} [NeZero d]

/-- The constant coefficient. -/
def constant (p : CompressedRound d) : F128 := p.coeffs[0]'(Nat.pos_of_neZero d)

/-- The coefficients of degree 2 and above. -/
def higher (p : CompressedRound d) : List F128 := p.coeffs.toList.tail

/-- The linear coefficient recovered from the claim `c` (`recover_compressed_terms`,
`crates/jolt-poly/src/compressed_univariate.rs::recover_compressed_terms`): `c - c0 - c0 - c2 - … -
cd`. -/
def linear (c : F128) (p : CompressedRound d) : F128 :=
  c - p.constant - p.constant - p.higher.sum

end CompressedRound

open CompressedRound in
/-- The round polynomial of claim `c`: the constant, the recovered linear coefficient and the
higher coefficients. -/
def decompress {d : Nat} [NeZero d] (c : F128) (p : CompressedRound d) : Vector F128 (d + 1) :=
  ⟨(p.constant :: linear c p :: p.higher).toArray, by
    have := Nat.pos_of_neZero d
    simp [higher]
    omega⟩

/-- A coefficient list evaluates to its constant term at zero. -/
theorem evalList_zero (a : F128) (cs : List F128) : evalList (a :: cs) 0 = a := by
  simp [evalList]

/-- A coefficient list evaluates to the sum of its coefficients at one. -/
theorem evalList_one (cs : List F128) : evalList cs 1 = cs.sum := by
  simp only [evalList, one_mul, List.sum_eq_foldr]

/-- The decompressed polynomial sums to the claim on $\{0, 1\}$. -/
theorem decompress_endpoints {d : Nat} [NeZero d] (c : F128) (p : CompressedRound d) :
    eval (decompress c p) 0 + eval (decompress c p) 1 = c := by
  simp only [eval, decompress, Vector.toList_mk, evalList_zero,
    evalList_one, List.sum_cons, CompressedRound.linear]
  ring

/-! ## Nonces -/

/-- The errors of the nonce schedule. -/
inductive SumcheckError where
  /-- `PowDifficulty`: no supported difficulty reaches the target at this degree. -/
  | powDifficulty (degree : Nat)
  /-- `WrongNumberOfPowNonces` (`crates/jolt-sumcheck/src/pow.rs::RoundNonces::new`). -/
  | wrongNumberOfPowNonces (expected got : Nat)
  /-- A nonce above $2^{\mathrm{bits}+7} - 1$, at its position in the list: the range check of
  the native nonce decoder (`readNonce`). -/
  | nonceOutOfRange (index : Nat)
  deriving DecidableEq, Repr

/-- The round nonces of `n` rounds of degree `d`: their difficulty, and no nonce at difficulty
0 or one per round, each of the shape `grindShape` accepts. -/
structure NonceSchedule (n d : Nat) where
  bits : Nat
  bits_eq : roundPowBits d = some bits
  nonces : List UInt64
  count : nonces.length = if bits = 0 then 0 else n
  range : ∀ x ∈ nonces, grindShape bits (some x) = true

namespace NonceSchedule

variable {n d : Nat}

/-- The schedule of a nonce list, with Rust's count check (`RoundNonces::new`) and the decoder's
range check. The range check is the Boolean `List.all`, which evaluates in one pass over the
list. -/
def ofList (n d : Nat) (nonces : List UInt64) : Except SumcheckError (NonceSchedule n d) :=
  match h : roundPowBits d with
  | none => .error (.powDifficulty d)
  | some bits =>
    if hc : nonces.length = if bits = 0 then 0 else n then
      match hr : nonces.all fun x => grindShape bits (some x) with
      | true => .ok ⟨bits, h, nonces, hc, fun x hx => List.all_eq_true.mp hr x hx⟩
      | false => .error (.nonceOutOfRange (nonces.findIdx fun x => !grindShape bits (some x)))
    else .error (.wrongNumberOfPowNonces (if bits = 0 then 0 else n) nonces.length)

end NonceSchedule

/-! ## Rounds -/

/-- One round
(`crates/jolt-sumcheck/src/verifier.rs::SumcheckVerifier::verify_compressed_scheduled_borrowed`):
absorb the compressed coefficients, check the proof of work, draw the challenge $r$, and return the next
claim $p(r)$ with $r$. -/
private def round {ε : Type} {d : Nat} [NeZero d] (bits : Nat) (c : F128)
    (p : CompressedRound d) (nonce : Option UInt64) : FS ε (F128 × F128) := do
  absorbMsg (.fields p.coeffs.toArray)
  checkGrind bits nonce
  let r ← challenge
  pure (eval (decompress c p) r, r)

/-- The rounds left, `m` of them, from round `n - m`
(`SumcheckVerifier::verify_compressed_scheduled_borrowed`,
`crates/jolt-sumcheck/src/verifier.rs::SumcheckVerifier::verify_compressed_scheduled_borrowed`, one
walk over the rounds): the claim `c`, the nonces of the rounds left `ns`, and the challenges so far
`acc`. Each round reads `ps[n - m]` by index, takes the head of `ns` as its nonce (none once `ns` is
empty, as at difficulty 0) and pushes its challenge onto `acc`, so it costs one round, one indexed
read, one list tail and one push. -/
private def roundsFrom {ε : Type} {d n : Nat} [NeZero d] (bits : Nat)
    (ps : Vector (CompressedRound d) n) :
    (m : Nat) → m ≤ n → List UInt64 → F128 → Vector F128 (n - m) →
      FS ε (F128 × Vector F128 n)
  | 0, _, _, c, acc => pure (c, acc.cast (Nat.sub_zero n))
  | m + 1, h, ns, c, acc => do
    let x ← round bits c (ps[n - (m + 1)]'(by omega)) ns.head?
    roundsFrom bits ps m (by omega) ns.tail x.1 ((acc.push x.2).cast (by omega))

/-- The verifier of `n` compressed rounds of degree `d` from `claim`: the output claim and the
`n` challenges. The difficulty is the schedule's, `roundPowBits d`, and round `i` checks the
schedule's `i`-th nonce, none at difficulty 0. Beyond the `n` rounds it costs $O(n)$: one walk
over the rounds by index, one over the nonce list and one push per challenge, as Rust's walk over
the rounds
(`crates/jolt-sumcheck/src/verifier.rs::SumcheckVerifier::verify_compressed_scheduled_borrowed`)
and its indexed nonce lookup (`RoundNonces::check`,
`crates/jolt-sumcheck/src/pow.rs::RoundNonces::check`). -/
def rounds {ε : Type} (n d : Nat) [NeZero d] (claim : F128) (ps : Vector (CompressedRound d) n)
    (ns : NonceSchedule n d) : FS ε (F128 × Vector F128 n) :=
  roundsFrom ns.bits ps n le_rfl ns.nonces claim (#v[].cast (Nat.sub_self n).symm)

/-- A replay of one round that accepts returns the round polynomial at the drawn challenge. -/
private theorem round_replay {ε : Type} {d : Nat} [NeZero d] {bits : Nat} {c : F128}
    {p : CompressedRound d} {nonce : Option UInt64} {cs rest : List F128} {x : F128 × F128}
    (h : (round (ε := ε) bits c p nonce).runReplay cs = .ok (x, rest)) :
    x.1 = eval (decompress c p) x.2 := by
  simp only [round, absorbMsg, checkGrind, challenge, FS.runReplay_bind, FS.runReplay] at h
  by_cases hg : grindShape bits nonce = true
  · by_cases hd : drawFits 1
    · simp only [hg, hd, ite_true] at h
      split at h
      · simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
        rw [← h.1]
      · cases h
    · simp [hg, hd] at h
  · simp [hg] at h

/-- A replay of `roundsFrom` that accepts keeps the challenges so far and gives a chain of claims
over the rounds left, each next one the round polynomial at the round's challenge. -/
private theorem roundsFrom_chain {ε : Type} {d n : Nat} [NeZero d] {bits : Nat}
    {ps : Vector (CompressedRound d) n} :
    ∀ (m : Nat) (hm : m ≤ n) (ns : List UInt64) (c₀ c' : F128) (acc : Vector F128 (n - m))
      (rs : Vector F128 n) (cs rest : List F128),
      (roundsFrom (ε := ε) bits ps m hm ns c₀ acc).runReplay cs = .ok ((c', rs), rest) →
      (∀ i (hi : i < n - m), rs[i] = acc[i]) ∧
      ∃ c : Nat → F128, c (n - m) = c₀ ∧ c n = c' ∧
        ∀ i (hi : i < n), n - m ≤ i → c (i + 1) = eval (decompress (c i) ps[i]) rs[i]
  | 0, _, ns, c₀, c', acc, rs, cs, rest, h => by
    simp only [roundsFrom, pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    refine ⟨fun i hi => by simp, fun _ => c₀, rfl, rfl, fun i hi hle => by omega⟩
  | m + 1, hm, ns, c₀, c', acc, rs, cs, rest, h => by
    simp only [roundsFrom] at h
    rw [FS.runReplay_bind] at h
    split at h
    · rename_i x cs₁ hx
      obtain ⟨hpre, c, h0, hl, hc⟩ := roundsFrom_chain m (by omega) _ _ _ _ _ _ _ h
      have hr := round_replay hx
      have hk : n - (m + 1) < n - m := by omega
      have hrk : rs[n - (m + 1)] = x.2 := by
        rw [hpre _ hk]
        simp
      refine ⟨fun i hi => ?_, fun i => if i = n - (m + 1) then c₀ else c i, by simp, ?_, ?_⟩
      · rw [hpre i (by omega)]
        simp [Vector.getElem_push_lt hi]
      · simp only [show n ≠ n - (m + 1) by omega, ite_false]
        exact hl
      · intro i hi hle
        by_cases he : i = n - (m + 1)
        · subst he
          simp only [show n - (m + 1) + 1 ≠ n - (m + 1) by omega, ite_false, ite_true]
          rw [show n - (m + 1) + 1 = n - m by omega, h0, hr, hrk]
        · simp only [he, show i + 1 ≠ n - (m + 1) by omega, ite_false]
          exact hc i hi (by omega)
    · cases h

/-- A replay of the rounds that accepts gives a chain of claims from the input claim to the
output claim: each is the sum of its round polynomial on $\{0, 1\}$, and the next is that
polynomial at the round's challenge. At `n = 0` the output claim is the input claim. -/
theorem rounds_chain {ε : Type} {n d : Nat} [NeZero d] {c₀ c' : F128}
    {ps : Vector (CompressedRound d) n} {ns : NonceSchedule n d} {rs : Vector F128 n}
    {cs rest : List F128}
    (h : (rounds (ε := ε) n d c₀ ps ns).runReplay cs = .ok ((c', rs), rest)) :
    ∃ c : Fin (n + 1) → F128, c 0 = c₀ ∧ c (Fin.last n) = c' ∧
      ∀ i : Fin n, eval (decompress (c i.castSucc) ps[i]) 0
          + eval (decompress (c i.castSucc) ps[i]) 1 = c i.castSucc ∧
        c i.succ = eval (decompress (c i.castSucc) ps[i]) rs[i] := by
  obtain ⟨-, c, h0, hl, hc⟩ := roundsFrom_chain n le_rfl _ _ _ _ _ _ _ h
  refine ⟨fun i => c i, by simpa using h0, hl, fun i => ⟨decompress_endpoints _ _, ?_⟩⟩
  simpa using hc i i.isLt (by omega)

end BinaryJoltQed.Verifier.Sumcheck
