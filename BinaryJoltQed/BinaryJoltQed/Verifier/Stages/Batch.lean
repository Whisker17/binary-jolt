import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Verifier.Sumcheck

/-!
# What the stages share

The pieces of the stage theorem of `docs/executable-layer/verifier.md` ("Theorems > Stages")
that do not depend on a stage: `StageError` (a `tau` schedule rejection, Rust's
terminal mismatch, or Rust's `FinalPcNotHalt` from `memory.bytecode`), `theta`
($\theta = X$), `claimChain` with `Chain` and `rounds_claimChain` (an accepting replay of
`Sumcheck.rounds` ends at the last claim of `claimChain`), the member window `inWindow`, and the
member's part of the batch point `slice`. `slice` is zero past the batch, so it is exact only
when the window fits, `m.offset + m.rounds ≤ n`, as `slice_getElem` states and
`Batches.place_fits` gives for a placed batch. The rest are `pointIds`, `ev`, and
`runReplay_bind_ok`, which splits an accepting replay of a sequence. Paths are under `crates/`
unless they say otherwise.

- `StageError` holds the errors a stage program raises besides the transcript's.
- `theta` is $\theta = X$, the field element Rust fixes (`theta_power`,
  `binary-jolt-arith/src/rows/lane.rs::theta_power`); `EvalContext.θ` must equal it.
- `claimChain c₀ ps rs` is the chain of round claims from `c₀`: each next claim is the round
  polynomial, decompressed at the current claim, at the round's challenge. `Chain` states the two
  facts the stage theorem records for each round, and `chain_claimChain` proves them for
  `claimChain`. `rounds_claimChain` says that a replay of `Sumcheck.rounds` that accepts returns
  the last claim of `claimChain`, so the chain of `Sumcheck.rounds_chain` is `claimChain`.
- `inWindow m j` says that batch round `j` binds a variable of member `m`, and `slice m r` is the
  member's part of the batch point (`Member.offset` and `Member.rounds`,
  `Protocol/Catalogue/Batches.lean:36-53`). `slice` reads 0 outside the batch rather than
  failing, so it is exact only when the window fits, `m.offset + m.rounds ≤ n`, which
  `Batches.place_fits` proves for every member of a placed batch; `slice_getElem` gives the
  entries under that condition. `pointIds m` lists the openings whose points member
  `m` derives: its outputs and the aliased side of its alias pairs.
- `runReplay_bind_ok` splits an accepting replay of a sequence into its two parts.
- `ev ctx e o` evaluates a catalogue expression at the opening values `o` with the challenges
  and derived values of `ctx`.
- `readStage` reads a batch's part of the execution stream: each round's coefficients followed by
  its nonce, then the values; `absorbValues` absorbs the output values, one message each (`append_output_values`,
  `binary-jolt-verifier/src/stages/mod.rs::append_output_values`); `filter_not_inWindow` says
  that a member at offset 0 that spans the batch has no round outside its window, so its scale is
  the empty product.
-/

namespace BinaryJoltQed.Verifier.Stages

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Grinding
open BinaryJoltQed.Verifier.Sumcheck BinaryJoltQed.Verifier.Decode

/-- The errors of a stage program. The transcript's own errors (`TranscriptError`) are the
other half of `Failure`. -/
inductive StageError where
  /-- The native phase or its nonce failed validation
  (`crates/binary-jolt-verifier/src/grinding/vector.rs::GrindingError`). -/
  | grinding (e : GrindingError)
  /-- The reduced claim differs from the expected final claim
  (`BinaryJoltVerifierError::TerminalMismatch` from the batch driver,
  `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`, or
  `VerifierError::StageClaimOutputMismatch { stage }` from the upstream driver of `router.slots`
  and `memory.image`, `jolt-verifier-derive/src/lib.rs::expand`). -/
  | outputMismatch (stage : Nat)
  /-- The final row of a public program is not the halt that the panic bit claims
  (`BinaryJoltVerifierError::FinalPcNotHalt`,
  `binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`). -/
  | finalPcNotHalt
  deriving Repr

/-- $\theta = X$: the coefficient vector with only bit 1 set. -/
def theta : F128 := BF128Ghash.ofBitVec 2#128

/-- A replay of a sequence that accepts splits into a replay of the first program that accepts
and a replay of the continuation that accepts. -/
theorem runReplay_bind_ok {ε α β : Type} {p : FS ε α} {f : α → FS ε β} {cs rest : List F128}
    {b : β} (h : (p >>= f).runReplay cs = .ok (b, rest)) :
    ∃ a cs', p.runReplay cs = .ok (a, cs') ∧ (f a).runReplay cs' = .ok (b, rest) := by
  rw [FS.runReplay_bind] at h
  split at h
  · rename_i a cs' hp
    exact ⟨a, cs', hp, h⟩
  · cases h

/-! ## Decoding -/

/-- A batch of `n` compressed rounds of degree `d` and `v` values from offset `off`, with the
offset after them. Each round is its `d` coefficients, 16 bytes each, followed by its eight-byte
nonce when the batch degree has a positive difficulty (`bitsFor d`); the values follow the last
round (`Stream::round` and `Stream::values`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::values`). A shortfall anywhere in the
batch is `Truncated`, which this reader raises before it reads any nonce; Rust reads round by
round, so it raises an earlier round's nonce error first. Every 16-byte string is an `F128`
(`ofLE128`). The nonce count and range checks of `NonceSchedule.ofList` follow the reads. One
linear read of $n(16d + 8) + 16v$ bytes. -/
def readStage (n d v : Nat) (b : ByteArray) (off : Nat) :
    Except DecodeError (Vector (CompressedRound d) n × NonceSchedule n d × Vector F128 v × Nat) := do
  let g ← match bitsFor d with
    | .ok g => pure g
    | .error _ => throw .proofShape
  let stride := 16 * d + if g.isSome then nonceBytes else 0
  let at_ := off + stride * n
  if b.size < at_ + 16 * v then throw .truncated
  let rounds := Vector.ofFn fun i : Fin n =>
    (⟨Vector.ofFn fun k : Fin d => ofLE128 b (off + stride * i.val + 16 * k.val)⟩ :
      CompressedRound d)
  let nonces ← match g with
    | none => pure []
    | some g => (List.range n).mapM fun i => do
      let (x, _) ← readNonce b g (off + stride * i + 16 * d)
      pure x.toUInt64
  let schedule ← (NonceSchedule.ofList n d nonces).mapError fun _ => .proofShape
  pure (rounds, schedule, Vector.ofFn fun k : Fin v => ofLE128 b (at_ + 16 * k.val), at_ + 16 * v)

/-- Absorbs the output values, one message each, in order (`append_output_values`,
`binary-jolt-verifier/src/stages/mod.rs::append_output_values`): one 16-byte absorb per value. -/
def absorbValues {ε : Type} : List F128 → FS ε Unit
  | [] => pure ()
  | x :: xs => do
    absorbMsg (.fields #[x])
    absorbValues xs

/-! ## The round chain -/

section Chain

variable {n d : Nat} [NeZero d]

/-- The claims of `n` rounds from the claim `c₀`: claim `i + 1` is round `i`'s polynomial,
decompressed at claim `i`, evaluated at challenge `i`. -/
def claimChain (c₀ : F128) (ps : Vector (CompressedRound d) n) (rs : Vector F128 n) :
    Fin (n + 1) → F128 :=
  Fin.induction c₀ fun i c => eval (decompress c ps[i]) rs[i]

/-- The round facts of a claim chain: each round polynomial sums to its claim on $\{0, 1\}$, and
the next claim is that polynomial at the round's challenge. -/
def Chain (claims : Fin (n + 1) → F128) (ps : Vector (CompressedRound d) n)
    (rs : Vector F128 n) : Prop :=
  ∀ i : Fin n, eval (decompress (claims i.castSucc) ps[i]) 0
      + eval (decompress (claims i.castSucc) ps[i]) 1 = claims i.castSucc ∧
    claims i.succ = eval (decompress (claims i.castSucc) ps[i]) rs[i]

/-- The claim chain starts at the input claim. -/
@[simp] theorem claimChain_zero (c₀ : F128) (ps : Vector (CompressedRound d) n)
    (rs : Vector F128 n) : claimChain c₀ ps rs 0 = c₀ := by
  simp [claimChain]

/-- Each step of the claim chain evaluates the decompressed round at its challenge. -/
theorem claimChain_succ (c₀ : F128) (ps : Vector (CompressedRound d) n) (rs : Vector F128 n)
    (i : Fin n) :
    claimChain c₀ ps rs i.succ = eval (decompress (claimChain c₀ ps rs i.castSucc) ps[i]) rs[i] := by
  simp [claimChain, Fin.induction_succ]

/-- `claimChain` is a chain. -/
theorem chain_claimChain (c₀ : F128) (ps : Vector (CompressedRound d) n) (rs : Vector F128 n) :
    Chain (claimChain c₀ ps rs) ps rs :=
  fun i => ⟨decompress_endpoints _ _, claimChain_succ c₀ ps rs i⟩

/-- A replay of `Sumcheck.rounds` that accepts returns the last claim of `claimChain`. -/
theorem rounds_claimChain {ε : Type} {c₀ c' : F128} {ps : Vector (CompressedRound d) n}
    {ns : NonceSchedule n d} {rs : Vector F128 n} {cs rest : List F128}
    (h : (rounds (ε := ε) n d c₀ ps ns).runReplay cs = .ok ((c', rs), rest)) :
    claimChain c₀ ps rs (Fin.last n) = c' := by
  obtain ⟨c, h0, hl, hc⟩ := rounds_chain h
  have : ∀ j, c j = claimChain c₀ ps rs j := by
    intro j
    induction j using Fin.induction with
    | zero => rw [h0, claimChain_zero]
    | succ i ih => rw [(hc i).2, ih, claimChain_succ]
  rw [← this, hl]

end Chain

/-! ## Member windows -/

/-- Batch round `j` binds a variable of member `m`: `m.offset ≤ j < m.offset + m.rounds`. -/
abbrev inWindow (m : Member) {n : Nat} (j : Fin n) : Prop :=
  m.offset ≤ j.val ∧ j.val < m.offset + m.rounds

/-- Member `m`'s part of the batch point `r`: the entries at `m.offset + i`.

`slice` is meaningful only when the member's window fits the batch, `m.offset + m.rounds ≤ n`;
then `slice_getElem` gives every entry. It does not check the fit: an index at or past `n`
reads 0. A stage must therefore pass only a member of the batch whose `rounds` is `n`, for which
`Batches.place_fits` (`Protocol/Catalogue/Batches.lean:141`) proves the fit. -/
def slice (m : Member) {n : Nat} (r : Vector F128 n) : Vector F128 m.rounds :=
  Vector.ofFn fun i => r.toArray.getD (m.offset + i.val) 0

/-- When member `m`'s window fits the batch, entry `i` of its slice is entry `m.offset + i` of
the batch point. -/
theorem slice_getElem {m : Member} {n : Nat} (r : Vector F128 n) (h : m.offset + m.rounds ≤ n)
    (i : Nat) (hi : i < m.rounds) : (slice m r)[i] = r[m.offset + i] := by
  simp [slice, Array.getD_eq_getD_getElem?, show m.offset + i < n by omega]

/-- A member at offset 0 that spans the batch takes the whole batch point. -/
theorem slice_whole {m : Member} {n : Nat} (r : Vector F128 n) (h0 : m.offset = 0)
    (hn : m.rounds = n) : (slice m r).toArray = r.toArray := by
  subst hn
  apply Array.ext
  · simp [slice]
  · intro i _ _
    simp [slice, h0, Array.getD_eq_getD_getElem?]

/-- A member at offset 0 that spans the batch has no round outside its window, so its output
scale is the empty product. -/
theorem filter_not_inWindow {m : Member} {n : Nat} (h0 : m.offset = 0) (hn : m.rounds = n) :
    Finset.univ.filter (fun j : Fin n => ¬ inWindow m j) = ∅ := by
  refine Finset.filter_false_of_mem fun j _ => ?_
  simp only [inWindow, h0, hn, not_not]
  omega

/-- The openings whose points member `m` derives: its outputs, then the aliased side of each of
its alias pairs. -/
def pointIds (m : Member) : List OpeningId :=
  m.output.openings ++ m.aliases.map Prod.fst

/-- The value of expression `e` at the opening values `o`, with the challenges and derived values
of `ctx`. -/
def ev (ctx : EvalContext F128) (e : Expr OpeningId DerivedId ChallengeId)
    (o : OpeningId → F128) : F128 :=
  Expr.eval e o (ChallengeId.value ctx) (DerivedId.value ctx)

end BinaryJoltQed.Verifier.Stages
