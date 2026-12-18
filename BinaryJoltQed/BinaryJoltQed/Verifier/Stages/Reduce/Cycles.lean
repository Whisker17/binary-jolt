import BinaryJoltQed.Verifier.Stages.Reduce.Terms
import BinaryJoltQed.Verifier.Commitment.Interface

/-!
# The `reduce/cycles` stage

Batch `reduce.cycles`, the last sum-check batch: four members over $t$ rounds of degree
$D = \max(3, 1 + m_{\rm bc}, 1 + m_{\rm ram})$, which reduce the committed and chunk openings of
the earlier stages to the 256 column values at one cycle point $r_6$. Rust paths are under
`crates/binary-jolt-verifier/src/` unless they say otherwise; the stage is
`stages/reduce/cycles/verify.rs::verify_stream` with the batch
`stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks`.
`docs/executable-layer/stages/reduce-cycles.md` holds the design.

**Message.** `ReductionMessage logT widths` is the stage's part of the decoded proof: the $t$
compressed rounds of degree $D$, their nonces and the 256 column values
(`BatchProof<BitsColumns>`, `proof/values.rs::BitsColumns`). It depends only on the trace length
and the chunk partition, so `DecodedProof` holds it before admission, and `Msg adm` is the same
type at the values that admission derives. This module reads no bytes.

**Program.** `run` follows `stages/reduce/cycles/verify.rs::verify_stream`, the batch's own
`draw_challenges` (`stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks::draw_challenges`) and
the batch driver (`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin` and
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`):
1. draw $\delta$ (five), $\gamma$ (two) and $\mu$ ($N$, one per chunk), one scalar draw each;
2. draw the four batching coefficients $\beta$ before reading any round. Rust reads and checks each round and its nonce only when the round runs
   (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`,
   `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`), because
   `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` passes `begin` no round evidence; the four input claims (`inputClaims`) are derived, so the
   stage absorbs none of them (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`);
3. run the $t$ rounds of `Sumcheck.rounds` from $\sum_k \beta_k \mathrm{in}_k$;
4. project the chunk openings from the column values (`output`, `Reduce.projections`);
5. compare the reduced claim with `expected`; a mismatch is
   `TerminalMismatch { batch: "reduce.cycles" }`, here `outputMismatch 6`;
6. absorb the 256 column values, one message each
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`).

Rust also projects the chunks after the rounds and before the terminal check:
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` reads the column
values after `hosted::reduce_stream` and then calls `expand_columns`.

**Theorems.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for the four
members of `Batches.reduceCycles` (`members_reduceCycles`). Every member spans the batch, so every
scale is the empty product and every slice of the batch point is the whole point. `run_chunks`
links the chunk openings of `Out.openings` to the spec: if the column values are the spec's
column openings at $r_6$, every chunk opening is the spec's opening of its chunk table.

**Costs.** With $N = m_{\rm bc} + m_{\rm ram} + 2 \le a + b + 2$: $11 + N$ scalar draws, each
`challenges` a linear chain of draws; the input claims, $O(a + b)$ field operations; the rounds,
$O(tD)$ field operations and $O(tD)$ permutations; the projections, $O(\sum_c 2^{k_c}) =
O(256 + N)$, since different chunks use different columns (`Layout.chunkColumn_injective`); the
terminal, five $O(t)$ point passes and $O(256 + N)$ for the four sums, plus the width-list walks
for the two chunk products, $O(m_{\rm bc}^2 + m_{\rm bc} m_{\rm ram} + m_{\rm ram}^2)$ steps,
since `Out.openings` walks the bytecode list for a bytecode chunk and both lists for a RAM chunk;
and 256 column absorbs. The chunk list is one walk over the widths (`Reduce.chunkList`).
Admission caps each width list at 12 chunks, so the quadratic term is a constant. That is
$O(tD + a + b)$ field operations and $O(tD + a + b)$ permutations, the bound of Rust's stage.

**Differences from Rust.** Rust's dimension checks in `from_upstream`, in the member constructors
and in `expand`, and
the round widths that `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window` checks as each round runs, are type facts here: every point
is a `Vector` of its length and the message holds 256 column values. A chunk column past 256 would
be Rust's `MissingColumn`; on an admissible layout none is (`Reduce.chunk_column_lt`). Rust opens
`mirrorFlip c` at $(1 + m_c, r_6)$; Lean keys it at $(m_c, r_6)$, because the spec's `mirrorFlip`
table already complements the digit.
-/

namespace BinaryJoltQed.Verifier.Stages.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Grinding
open BinaryJoltQed.Verifier.Sumcheck BinaryJoltQed.Exec BinaryJoltQed.Verifier.Stages.Reduce

/-- The degree $D$ of every round polynomial of the final Sum-check for the chunk partition
`widths`: $D = \max(3, 1 + m_{\rm bc}, 1 + m_{\rm ram})$, where $m_{\rm bc}$ and $m_{\rm ram}$
are the numbers of chunks of a program-table index and of a RAM address. A product over the
chunks of one address with a cycle weight has one factor per chunk and one for the weight.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks` -/
abbrev degreeFor (widths : Layout.ChunkWidths) : Nat :=
  max 3 (max (1 + widths.bytecode.length) (1 + widths.ram.length))

/-- The degree of the final Sum-check for the chunk partition that admission chose. -/
abbrev degree (admission : Admitted) : Nat := degreeFor admission.widths

/-- The catalogue gives the round count and degree used by the stage on every admitted layout. -/
theorem rounds_degree_eq_catalogue (adm : Admitted) :
    (Batches.reduceCycles adm.logT adm.widths).rounds = adm.logT ∧
      (Batches.reduceCycles adm.logT adm.widths).degree = degree adm :=
  Batches.rounds_reduceCycles adm.logT adm.widths

/-- Every chunk partition gives a positive degree, so each compressed round polynomial
has a constant coefficient. -/
instance (widths : Layout.ChunkWidths) : NeZero (degreeFor widths) :=
  ⟨by unfold degreeFor; omega⟩

/-- The number of chunks $N$ in `Layout::chunks()` order: two list lengths and two additions,
$O(m_{\rm bc} + m_{\rm ram})$ steps. -/
abbrev chunkCount (adm : Admitted) : Nat := Batches.chunkCount adm.widths

/-! ## The types -/

/-- The prover's message in the final Sum-check for a trace of $2^{\mathrm{logT}}$ cycles and
the chunk partition `widths`, which fixes the degree `degreeFor widths`. The type depends only
on these two values, so a decoded proof can hold it before admission, and admission yields a
message of the stage's type `Msg` when it derives the same two values. Rust reads it from the proof stream
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`), with the shape of
`crates/binary-jolt-verifier/src/proof.rs::BatchProof` over
`crates/binary-jolt-verifier/src/proof/values.rs::BitsColumns`. -/
structure ReductionMessage (logT : Nat) (widths : Layout.ChunkWidths) where
  /-- One round polynomial per cycle bit, given by its $D$ coefficients other than the linear
  one, which the verifier recovers from the claimed sum. Each round stores all $D$ of them,
  including those that are zero. Rust field `rounds` of
  `crates/binary-jolt-verifier/src/proof.rs::BatchProof`. -/
  rounds : Vector (CompressedRound (degreeFor widths)) logT
  /-- The proof-of-work nonces of the rounds: none when the degree needs no proof of work,
  else one per round below the bound the degree fixes. The nonces sit inside the Rust field
  `rounds` of `crates/binary-jolt-verifier/src/proof.rs::BatchProof`. -/
  nonces : NonceSchedule logT (degreeFor widths)
  /-- The evaluations of the 256 committed trace columns at the final challenge point, in
  column order. Rust field `values` of `crates/binary-jolt-verifier/src/proof.rs::BatchProof`. -/
  columns : Vector F128 256

/-- The stage's message at the trace length and chunk partition of an admitted proof. -/
abbrev Msg (admission : Admitted) : Type := ReductionMessage admission.logT admission.widths

/-- The eight input claims, from the stages before. -/
structure Claims where
  /-- `memory.bytecode`'s address claim. -/
  addressClaim : F128
  /-- `ram_ra` of `memory.read`. -/
  ramRaRead : F128
  /-- `ram_ra` of `memory.value`. -/
  ramRaVal : F128
  /-- `variant_bits` of `router.cycles`. -/
  variantBits : F128
  /-- `pos_ra_0` of `router.cycles`. -/
  posRa0 : F128
  /-- `pos_ra_1` of `router.cycles`. -/
  posRa1 : F128
  /-- `should_branch` of `router.cycles`. -/
  shouldBranch : F128
  /-- `inc` of `memory.value`'s registers member. -/
  inc : F128

/-- The stage's input: the claims, the points of the earlier stages and the five bytecode folds
of `memory.bytecode` in `CycleWeight` order. -/
structure In (adm : Admitted) where
  /-- The input claims. -/
  claims : Claims
  /-- $x$, from `router.slots`. -/
  x : Vector F128 17
  /-- $r_3$, from `router.cycles`. -/
  r₃ : Vector F128 adm.logT
  /-- $r_4$, from `memory.read`. -/
  r₄ : Vector F128 adm.logT
  /-- $r_5$, from `memory.value`. -/
  r₅ : Vector F128 adm.logT
  /-- $a_{\rm ram}$, from `memory.read`. -/
  aRam : Vector F128 adm.logKRam
  /-- $a_{\rm bc}$, from `memory.bytecode`. -/
  aBc : Vector F128 adm.logKBytecode
  /-- The bytecode folds $h_w$, from `memory.bytecode`. -/
  folds : Vector F128 5

/-- The stage's draws. -/
structure Draws (adm : Admitted) where
  /-- $\delta$: Variant, `Pos₀`, `Pos₁`, ShouldBranch, Inc. -/
  δ : Vector F128 5
  /-- $\gamma_{\rm read}$, $\gamma_{\rm val}$. -/
  γ : Vector F128 2
  /-- $\mu_c$, one per chunk. -/
  μ : Vector F128 (chunkCount adm)
  /-- The batching coefficients, in member order. -/
  β : Vector F128 4
  /-- The round challenges, the point $r_6$. -/
  rounds : Vector F128 adm.logT

/-- The stage's output: the column values, $r_6$, the digit points and the chunk openings
(Rust's `Output`, `stages/reduce/cycles/verify.rs::Output`, holds only the point). -/
structure Out (adm : Admitted) where
  /-- The column values. -/
  columns : Vector F128 256
  /-- $r_6$. -/
  r₆ : Vector F128 adm.logT
  /-- The digit point of every chunk, in `Layout::chunks()` order. -/
  points : List (List F128)
  /-- The two openings of every chunk, the chunk and its flip, in the same order. -/
  chunks : Array (F128 × F128)

/-- The commitment opening of an output, with the column coordinates `ρ` that the opening step
draws: the geometry of $t$ row variables, `ρ`, $r_6$ and the columns
(`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`). Four fields and
no field operations: `Vector.toArray` returns the underlying array. -/
def Out.opening {adm : Admitted} (o : Out adm) (ρ : Array F128) : BitsOpening :=
  ⟨⟨adm.logT⟩, ρ, o.r₆.toArray, o.columns.toArray⟩

/-- The openings of chunk `c`, zero past the last chunk. One read. -/
def Out.chunk {adm : Admitted} (o : Out adm) (c : Nat) : F128 × F128 := o.chunks.getD c (0, 0)

/-- The opening values of an output: the chunk openings, the bytecode chunks first and the RAM
chunks after them; the column values; zero elsewhere. One match and one array read; a bytecode or
RAM chunk also takes the length of one or both width lists, $O(m_{\rm bc} + m_{\rm ram})$
steps. -/
def Out.openings {adm : Admitted} (o : Out adm) : OpeningId → F128
  | ⟨.virtual (.bytecodeRaChunk c), .bytecodeReadCycle⟩ =>
      if c < adm.widths.bytecode.length then (o.chunk c).1 else 0
  | ⟨.virtual (.ramRaChunk c), .ramRaProduct⟩ =>
      if c < adm.widths.ram.length then (o.chunk (adm.widths.bytecode.length + c)).1 else 0
  | ⟨.committed (.column y), .bitsReduction⟩ => colAt o.columns y
  | ⟨.virtual (.mirrorChunk c), .chunkMirror⟩ =>
      if h : c < chunkCount adm then
        (o.chunk ((certifiedIndices (Layout.constraintChunks adm.widths))[c]'h).val).1
      else 0
  | ⟨.virtual (.mirrorFlip c), .chunkMirror⟩ =>
      if h : c < chunkCount adm then
        (o.chunk ((certifiedIndices (Layout.constraintChunks adm.widths))[c]'h).val).2
      else 0
  | _ => 0

/-- The opening points at the digit points `pts` and the round point `r`: each valid chunk at
its digit point then `r`, each committed column at `r`
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction::derive_opening_points`).
A column takes one match and one comparison. A chunk also uses width-list lengths and at most
one `chunkPoint`, taking $O(m_{\rm bc} + m_{\rm ram} + N + |u| + |r|)$ steps for a selected
digit list `u`, where $N = m_{\rm bc} + m_{\rm ram} + 2$ bounds the index used to find `u`
in `pts`. For `pts` from `digitPointsOf`, $|u|$ is the selected chunk's width. -/
def pointAt (w : Layout.ChunkWidths) (pts : List (List F128)) :
    OpeningId → Array F128 → Option (Array F128)
  | ⟨.virtual (.bytecodeRaChunk c), .bytecodeReadCycle⟩, r =>
      if c < w.bytecode.length then some (chunkPoint pts c r) else none
  | ⟨.virtual (.ramRaChunk c), .ramRaProduct⟩, r =>
      if c < w.ram.length then some (chunkPoint pts (w.bytecode.length + c) r) else none
  | ⟨.committed (.column y), .bitsReduction⟩, r =>
      if y < Layout.width then some r else none
  | ⟨.virtual (.mirrorChunk c), .chunkMirror⟩, r
  | ⟨.virtual (.mirrorFlip c), .chunkMirror⟩, r =>
      if h : c < Batches.chunkCount w then
        some (chunkPoint pts ((certifiedIndices (Layout.constraintChunks w))[c]'h).val r)
      else none
  | _, _ => none

/-- The opening point of an output, one `pointAt` at its digit points and $r_6$. Only the proofs
use it. -/
def Out.point {adm : Admitted} (o : Out adm) (q : OpeningId) : Option (Array F128) :=
  pointAt adm.widths o.points q o.r₆.toArray

/-- Every committed column opens at the reduction point $r_6$. -/
theorem Out.point_column {adm : Admitted} (o : Out adm) (y : Fin Layout.width) :
    o.point ⟨.committed (.column y.val), .bitsReduction⟩ = some o.r₆.toArray := by
  simp [Out.point, pointAt, y.isLt]

/-! ## The program -/

/-- `n` scalar draws after the draws in `acc`, toward a vector of `m` draws, one `challenge` each.
The recursive call is the whole continuation of each draw, so a run takes $n$ draws, $n$ pushes and
one cast, with no bind left to traverse. -/
def challengesFrom {ε : Type} (m : Nat) : (n : Nat) → {k : Nat} → k + n = m → Vector F128 k →
    FS ε (Vector F128 m)
  | 0, _, h, acc => pure (acc.cast (by omega))
  | n + 1, _, h, acc => do
    let a ← challenge
    challengesFrom m n (by omega) (acc.push a)

/-- `n` scalar draws, one `challenge` each, in order: $n$ draws and $n$ pushes. -/
def challenges {ε : Type} (n : Nat) : FS ε (Vector F128 n) := challengesFrom n n (by omega) #v[]

/-- The digit points of the input, one `Reduce.digitPoints` of $a_{\rm bc}$, $a_{\rm ram}$ and
$x$: $b + a + 6$ reads and $O(N)$ list steps. -/
def digitPointsOf {adm : Admitted} (i : In adm) : List (List F128) :=
  digitPoints adm.widths i.aBc.toArray i.aRam.toArray i.x.toArray

/-- The four input claims in member order (`derive_input_term` of each member): the address
claim; $\gamma_{\rm read}\,\mathrm{ram\_ra}_{\rm read} + \gamma_{\rm val}\,\mathrm{ram\_ra}_{\rm
val}$; the five weighted router and Inc claims with $\delta_0 z_0 + \delta_1 z_1$; the mirror
input. Two `eqIndex` calls over three coordinates, one `digitPointsOf` and one `mirrorInput`:
$O(a + b)$ field operations. -/
def inputClaims {adm : Admitted} (i : In adm) (δ : Vector F128 5) (γ : Vector F128 2)
    (μ : Vector F128 (chunkCount adm)) : Vector F128 4 :=
  let x := i.x.toArray
  let cl := i.claims
  #v[cl.addressClaim,
    γ[0] * cl.ramRaRead + γ[1] * cl.ramRaVal,
    δ[0] * cl.variantBits + δ[1] * cl.posRa0 + δ[2] * cl.posRa1 + δ[3] * cl.shouldBranch +
      δ[4] * cl.inc + δ[1] * eqIndex (slicePt x 6 3) 0 + δ[2] * eqIndex (slicePt x 9 3) 0,
    mirrorInput (certifiedPoints (Layout.constraintChunks adm.widths) (digitPointsOf i)) μ.toArray]

/-- $\sum_k \beta_k v_k$: four products. -/
def batched (β v : Vector F128 4) : F128 := β[0] * v[0] + β[1] * v[1] + β[2] * v[2] + β[3] * v[3]

/-- The output of an accepting run at the round point `r₆`: the message's columns, the digit
points and the chunk projections. One `digitPointsOf` and one `projections`, whose points have
their chunks' widths: $O(a + b)$ reads and $O(256 + N)$ field operations. -/
def output {adm : Admitted} (i : In adm) (m : Msg adm) (r₆ : Vector F128 adm.logT) : Out adm :=
  let pts := digitPointsOf i
  ⟨m.columns, r₆, pts, projections m.columns adm.widths pts⟩

/-- The expected final claim $\sum_k \beta_k \mathrm{out}_k$ (`derive_output_term` of each
member, every scale 1): the five cycle weights $e_3$, $e_4$, $e_5$, $\mathrm{eq}(r_6, 0)$ and
$\mathrm{next}(r_3, r_6)$ once each, $O(t)$; the two chunk products, $m_{\rm bc} + m_{\rm ram}$
products. Each `Out.openings` call also walks the bytecode width list, and for a RAM chunk the
RAM list too, so the list walks, with the two length reads that bound the products, take
$m_{\rm bc}^2 + m_{\rm bc} m_{\rm ram} + m_{\rm ram}^2 + m_{\rm bc} + m_{\rm ram}$ steps, at most
$3 \cdot 12^2 + 24$ on an admitted layout; the variant end, one read of the RAM list length and
one walk over the RAM widths; the 256 column weights from $e_3$ and $e_5$, $O(256)$;
and the mirror sum, $O(N)$. -/
def expected {adm : Admitted} (i : In adm) (δ : Vector F128 5) (γ : Vector F128 2)
    (μ : Vector F128 (chunkCount adm)) (β : Vector F128 4) (o : Out adm) : F128 :=
  let r₆ := o.r₆.toArray
  let e₃ := eqPts i.r₃.toArray r₆
  let e₄ := eqPts i.r₄.toArray r₆
  let e₅ := eqPts i.r₅.toArray r₆
  let bcProd := ((List.range adm.widths.bytecode.length).map fun c =>
    o.openings ⟨.virtual (.bytecodeRaChunk c), .bytecodeReadCycle⟩).prod
  let ramProd := ((List.range adm.widths.ram.length).map fun c =>
    o.openings ⟨.virtual (.ramRaChunk c), .ramRaProduct⟩).prod
  let vEnd := (Widths.ofChunkWidths adm.widths).variantEnd
  let bc := (i.folds[0]'(by decide) * e₃ + i.folds[1]'(by decide) * e₄ +
    i.folds[2]'(by decide) * e₅ + i.folds[3]'(by decide) * eqIndex r₆ 0 +
    i.folds[4]'(by decide) * nextFast i.r₃.toList o.r₆.toList) * bcProd
  let ram := (γ[0]'(by decide) * e₄ + γ[1]'(by decide) * e₅) * ramProd
  let bits := ((List.range Layout.width).map fun y =>
    columnWeight i.x.toArray vEnd δ e₃ e₅ y *
      o.openings ⟨.committed (.column y), .bitsReduction⟩).sum
  let mirror := ((List.range (chunkCount adm)).map fun c =>
    e₃ * μ.toArray.getD c 0 * o.openings ⟨.virtual (.mirrorChunk c), .chunkMirror⟩ *
      o.openings ⟨.virtual (.mirrorFlip c), .chunkMirror⟩).sum
  β[0]'(by decide) * bc + β[1]'(by decide) * ram + β[2]'(by decide) * bits + β[3]'(by decide) * mirror

/-- The coefficient draws that open the stage: $\delta$, $\gamma$ and $\mu$, $7 + N$ draws. -/
def drawCoefficients (adm : Admitted) :
    FS StageError (Vector F128 5 × Vector F128 2 × Vector F128 (chunkCount adm)) := do
  let δ ← challenges 5
  let γ ← challenges 2
  let μ ← challenges (chunkCount adm)
  pure (δ, γ, μ)

/-- The batched sum-check from the input claims `cl`, which it does not absorb: the four
batching draws $\beta$, and the $t$ rounds of `Sumcheck.rounds` from `batched`, each a $16D$-byte absorb, a
nonce check and a draw. Returns $\beta$, the final claim and the round point. -/
def sumcheck (adm : Admitted) (cl : Vector F128 4) (m : Msg adm) :
    FS StageError (Vector F128 4 × F128 × Vector F128 adm.logT) := do
  let β ← challenges 4
  let (c, r₆) ← rounds adm.logT (degree adm) (batched β cl) m.rounds m.nonces
  pure (β, c, r₆)

/-- The stage program: `drawCoefficients`; one `inputClaims`; `sumcheck`; one `output`; one
`expected` and one comparison; and 256 16-byte absorbs. -/
def run (adm : Admitted) (i : In adm) (m : Msg adm) : FS StageError (Draws adm × Out adm) := do
  let (δ, γ, μ) ← drawCoefficients adm
  let (β, c, r₆) ← sumcheck adm (inputClaims i δ γ μ) m
  let o := output i m r₆
  unless c = expected i δ γ μ β o do failWith (.outputMismatch 6)
  absorbValues m.columns.toList
  pure (⟨δ, γ, μ, β, r₆⟩, o)

/-- The round claims of an accepting run, from the batched input claims: one `inputClaims`, one
`batched` and one `claimChain`, whose claim $i$ takes $i$ decompressions and evaluations,
$O(iD)$ field operations. Only the proofs use it. -/
def claims {adm : Admitted} (i : In adm) (m : Msg adm) (c : Draws adm) :
    Fin (adm.logT + 1) → F128 :=
  claimChain (batched c.β (inputClaims i c.δ c.γ c.μ)) m.rounds c.rounds

/-- What an accepting replay of `run` gives: the rounds accept from the batched input claims at
the drawn challenges with the expected final claim, and the output is `output` at the round
point. -/
theorem run_replay {adm : Admitted} {i : In adm} {m : Msg adm} {c : Draws adm} {o : Out adm}
    {cs rest : List F128} (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    (∃ cs₁ cs₂, (rounds (ε := StageError) adm.logT (degree adm)
        (batched c.β (inputClaims i c.δ c.γ c.μ)) m.rounds m.nonces).runReplay cs₁ =
          .ok ((expected i c.δ c.γ c.μ c.β (output i m c.rounds), c.rounds), cs₂)) ∧
      o = output i m c.rounds := by
  unfold run at h
  obtain ⟨⟨δ, γ, μ⟩, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨β, c', r⟩, _, hs, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    unfold sumcheck at hs
    obtain ⟨β', cs₄, -, hs⟩ := runReplay_bind_ok hs
    obtain ⟨⟨c'', xs⟩, cs₅, hr, hs⟩ := runReplay_bind_ok hs
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at hs
    obtain ⟨⟨rfl, rfl, rfl⟩, -⟩ := hs
    exact ⟨⟨cs₄, cs₅, he ▸ hr⟩, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

end BinaryJoltQed.Verifier.Stages.Reduce.Cycles
