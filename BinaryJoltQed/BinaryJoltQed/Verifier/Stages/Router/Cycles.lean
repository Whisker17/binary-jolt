import BinaryJoltQed.Exec.DerivedFolds
import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# The `router/cycles` stage

The program of batch `router.cycles` and its stage theorem: the batch reduces the five router
folds of `router.slots` to openings at the cycle point $r_3$.

The batch has five members, one per router in the order Variant, Shift, Memory, Compare, Branch,
each $t = \log T$ rounds at offset 0, of degrees 3, 5, 4, 5 and 4, so every round has degree 5.
Rust paths are under `crates/binary-jolt-verifier/src/` unless they say otherwise; the stage is
`verifier/lanes.rs::RouterSession::cycle_batch`, which `RouterSession::read_cycles` calls, and the
members are
`stages/router/cycles/router_cycle.rs::RouterCycleVariant` and its four siblings.
See `docs/executable-layer/verifier.md`.

**Message.** `Msg` is the stage's part of the decoded proof: the $t$ compressed rounds of degree
5, their nonces and the 18 wire values (`Values`, the field order of
`proof/router_cycle.rs::RouterCycleValues` without its optional cells). A conversion from the
wire bytes, outside this module, produces it; this module reads no bytes.

**Program.** `run` follows `verifier/lanes.rs::RouterSession::cycle_batch` with no hosted member:
`stages/router/cycles/verify.rs::draw_links` consumes no challenge on this path, because with no
link group it calls `stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks::draw_challenges`,
which finds no binary link, and the five routers draw no challenge. Then
`stages/hosted.rs::reduce_stream` runs the batch driver
(`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin` and
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`):
1. read no round before the batching draws. Rust reads and checks each round and its nonce only when the round runs
   (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`,
   `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`), because
   `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` passes `begin` no round evidence. The five input
   claims are the slot folds, which `router.slots` already absorbed, so the stage absorbs none
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`);
2. draw the five batching coefficients $\beta_k$, one per member
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin` draws them);
3. run the $t$ compressed rounds of degree 5 from $\sum_k \beta_k \mathrm{fold}_k$
   (`Sumcheck.rounds`);
4. compare the reduced claim with $\sum_k \beta_k \mathrm{out}_k$ (`expected`); every member
   spans the batch, so every scale is 1. A mismatch is
   `TerminalMismatch { batch: "router.cycles" }`, here `outputMismatch 3`;
5. absorb the 18 values, one message each, in wire order, which is also their absorb order
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`, over
   `stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks::opening_values`).

The routers draw no challenge and the stage absorbs no tag.

**Theorem.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for the five
members `member logT k`, the members of `Batches.routerCycles logT` (`members_routerCycles`).
Each spans all $t$ rounds, so its scale is the empty product and its slice of the batch point is
the whole point. The ten aliased openings read their canonical values (`Out.openings` reads
every cycle opening by its polynomial alone), so the alias clause holds by definition.
`routerCyclePoint_eq` shows that the point map is the spec's point of every cycle opening
(`Exec.routerCyclePoint`) once $x$ and $r_3$ agree with the context.

**Differences from Rust.** Rust's `Output::r_1`, `from_upstream` and `CycleGeometry::new` check
the lengths of the outer point, $r_1$ and $x$ and the word-slot indices before the transcript;
here the lengths are in the types of `In` and the indices are constants. Rust's
`BatchPrelude::try_new_scheduled` and `DegreeSchedule::batched` check the batch's degrees, windows
and padding exponents; here the batch is the fixed `Batches.routerCycles`. Rust's
round reader (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`),
`validate_output_claims` and `validate_aliases` check shapes and alias equalities at run time; here they are in the types of `Msg` and `Out.openings`. Rust computes
$\mathrm{eq}(r_1, r_3)$ once per member; `expected` computes it once.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Grinding
open BinaryJoltQed.Exec (eqPts eqIndex slicePt)

/-! ## The message -/

/-- The 18 wire values of the stage in wire order (`proof/router_cycle.rs::RouterCycleValues`;
`capture`, `advice`, `exit` and the link cells are absent on `RV64I` with no family). -/
structure Values where
  /-- Variant's `rs1_value`. -/
  rs1 : F128
  /-- Variant's `rs2_value`. -/
  rs2 : F128
  /-- Variant's `rd_pre_value`. -/
  rdPre : F128
  /-- Variant's `imm`. -/
  imm : F128
  /-- Variant's `fall_through_pc`. -/
  fallThroughPC : F128
  /-- Variant's `pc_plus_imm`. -/
  pcPlusImm : F128
  /-- Variant's `pc`. -/
  pc : F128
  /-- Variant's `next_pc`. -/
  nextPC : F128
  /-- Variant's `variant_bits`. -/
  variantBits : F128
  /-- Variant's selector `variant`. -/
  variant : F128
  /-- Shift's `shift_kind`. -/
  shiftKind : F128
  /-- Shift's `pos_ra_0`. -/
  pos0 : F128
  /-- Shift's `pos_ra_1`. -/
  pos1 : F128
  /-- Memory's `ram_read_value`. -/
  ramRead : F128
  /-- Memory's `access_kind`. -/
  accessKind : F128
  /-- Compare's `key_kind`. -/
  keyKind : F128
  /-- Branch's `branch`. -/
  branch : F128
  /-- Branch's `should_branch`. -/
  shouldBranch : F128

/-- The values in wire order, which is the order the stage absorbs them in: 18 conses. -/
def Values.toList (v : Values) : List F128 :=
  [v.rs1, v.rs2, v.rdPre, v.imm, v.fallThroughPC, v.pcPlusImm, v.pc, v.nextPC, v.variantBits,
    v.variant, v.shiftKind, v.pos0, v.pos1, v.ramRead, v.accessKind, v.keyKind, v.branch,
    v.shouldBranch]

/-- The values of 18 field elements in wire order: 18 reads. -/
def Values.ofVector (v : Vector F128 18) : Values :=
  ⟨v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13],
    v[14], v[15], v[16], v[17]⟩

/-- The value of polynomial `p` in every cycle member that opens it, zero for a polynomial no
cycle member opens: one match. -/
def Values.at (v : Values) : PolynomialId → F128
  | .virtual .rs1Value => v.rs1
  | .virtual .rs2Value => v.rs2
  | .virtual .rdPreValue => v.rdPre
  | .virtual .imm => v.imm
  | .virtual .fallThroughPC => v.fallThroughPC
  | .virtual .pcPlusImm => v.pcPlusImm
  | .virtual .pc => v.pc
  | .virtual .nextPC => v.nextPC
  | .committed .variantBits => v.variantBits
  | .virtual .variant => v.variant
  | .virtual .shiftKind => v.shiftKind
  | .committed .posRa0 => v.pos0
  | .committed .posRa1 => v.pos1
  | .virtual .ramReadValue => v.ramRead
  | .virtual .accessKind => v.accessKind
  | .virtual .keyKind => v.keyKind
  | .virtual .branch => v.branch
  | .committed .shouldBranch => v.shouldBranch
  | _ => 0

/-- The stage's message: the $t$ compressed rounds of degree 5, their nonces and the values. -/
structure Msg (logT : Nat) where
  /-- The compressed rounds, five coefficients each. -/
  rounds : Vector (CompressedRound 5) logT
  /-- The round nonces at the difficulty of degree 5. -/
  nonces : NonceSchedule logT 5
  /-- The wire values. -/
  values : Values

/-! ## The program -/

/-- The stage's input: the five folds of `router.slots` in member order, its point $x$, and the
cycle point $r_1$ of `spartan.outer`. -/
structure In (logT : Nat) where
  /-- The router folds, Variant to Branch. -/
  folds : Vector F128 5
  /-- The short slot point $x$. -/
  x : Vector F128 17
  /-- The cycle point $r_1$. -/
  r₁ : Vector F128 logT

/-- The stage's draws. -/
structure Draws (logT : Nat) where
  /-- The batching coefficients, one per member. -/
  β : Vector F128 5
  /-- The round challenges, the point $r_3$. -/
  rounds : Vector F128 logT

/-- The stage's output: the wire values, the point $x$ they open at with $r_3$, and $r_3$
(`Output`, `stages/router/cycles/verify.rs::Output`). -/
structure Out (logT : Nat) where
  /-- The wire values. -/
  values : Values
  /-- The short slot point $x$. -/
  x : Vector F128 17
  /-- The cycle point $r_3$. -/
  r₃ : Vector F128 logT

/-- The batch's initial claim $\sum_k \beta_k \mathrm{fold}_k$: five products. -/
def initialClaim (β folds : Vector F128 5) : F128 :=
  β[0] * folds[0] + β[1] * folds[1] + β[2] * folds[2] + β[3] * folds[3] + β[4] * folds[4]

/-- The expected final claim $\sum_k \beta_k \mathrm{out}_k$, with $e = \mathrm{eq}(r_1, r_3)$
factored out (`stages/router/cycles/router_cycle.rs::CycleGeometry::term` for the derived terms):
one `eqPts` pass over $t$ coordinates, which computes less-than beside equality at three products
per coordinate (`Exec.ltEqFast`); the 15 word weights, each one `eqIndex` over a `slicePt` of at
most four coordinates of $x$; the Variant one weight, one `eqIndex` over ten coordinates; the
Compare one weight, two `eqIndex` calls (over six and two coordinates) and one product; and 32
products outside the weights and $e$. -/
def expected {logT : Nat} (x : Vector F128 17) (r₁ r₃ : Vector F128 logT) (β : Vector F128 5)
    (v : Values) : F128 :=
  let xa := x.toArray
  let e := eqPts r₁.toArray r₃.toArray
  let wV := fun n => eqIndex (slicePt xa 6 4) n
  let wM := fun n => eqIndex (slicePt xa 9 1) n
  let wC := fun n => eqIndex (slicePt xa 12 2) n
  let wB := fun n => eqIndex (slicePt xa 6 1) n
  let oV := eqIndex (slicePt xa 0 10) 768
  let oC := eqIndex (slicePt xa 0 6) 0 * eqIndex (slicePt xa 12 2) 3
  e * (β[0] * ((wV 0 * v.rs1 + wV 1 * v.rs2 + wV 2 * v.rdPre + wV 3 * v.imm +
        wV 4 * v.fallThroughPC + wV 5 * v.pcPlusImm + wV 6 * v.pc + wV 7 * v.nextPC +
        v.variantBits + oV) * v.variant) +
    β[1] * (v.rs2 * v.shiftKind * v.pos0 * v.pos1) +
    β[2] * ((wM 0 * v.ramRead + wM 1 * v.rdPre) * v.accessKind * v.pos0) +
    β[3] * ((wC 0 * v.rs1 + wC 1 * v.rs2 + wC 2 * v.imm + oC) * v.keyKind * v.pos0 * v.pos1) +
    β[4] * ((wB 0 * v.fallThroughPC + wB 1 * v.pcPlusImm) * v.branch * v.shouldBranch))

/-- The stage program: five draws before the rounds, with no absorb; the $t$ rounds of
`Sumcheck.rounds`, each an 80-byte absorb, a nonce check and a draw; one `initialClaim` and one
`expected`, and one comparison of its value with the final claim; and eighteen 16-byte
absorbs. -/
def run (adm : Admitted) (i : In adm.logT) (m : Msg adm.logT) :
    FS StageError (Draws adm.logT × Out adm.logT) := do
  let β₀ ← challenge
  let β₁ ← challenge
  let β₂ ← challenge
  let β₃ ← challenge
  let β₄ ← challenge
  let β : Vector F128 5 := #v[β₀, β₁, β₂, β₃, β₄]
  let (c, r₃) ← rounds adm.logT 5 (initialClaim β i.folds) m.rounds m.nonces
  unless c = expected i.x i.r₁ r₃ β m.values do failWith (.outputMismatch 3)
  absorbValues m.values.toList
  pure (⟨β, r₃⟩, ⟨m.values, i.x, r₃⟩)

/-! ## The stage theorem -/

/-- The member specs in batch order, Variant to Branch: one match, which returns a catalogue
member of fixed size. -/
def spec (logT : Nat) : Fin 5 → Batches.MemberSpec
  | 0 => Batches.routerCycleVariantMember logT
  | 1 => Batches.routerCycleShiftMember logT
  | 2 => Batches.routerCycleMemoryMember logT
  | 3 => Batches.routerCycleCompareMember logT
  | 4 => Batches.routerCycleBranchMember logT

/-- Member `k`: spec `k` placed in a batch of $t$ rounds. One `spec` and one
`MemberSpec.place`, a match and at most one subtraction. -/
def member (logT : Nat) (k : Fin 5) : Member := (spec logT k).place logT

/-- The five members are the members of batch `router.cycles`. -/
theorem members_routerCycles (logT : Nat) :
    (Batches.routerCycles logT).members = List.ofFn (member logT) := by
  simp [Batches.routerCycles, Batches.place, Batches.maxRounds, member, spec, List.ofFn_succ,
    Batches.routerCycleVariantMember, Batches.routerCycleShiftMember,
    Batches.routerCycleMemoryMember, Batches.routerCycleCompareMember,
    Batches.routerCycleBranchMember]

/-- Each `router/cycles` member starts at round 0. -/
theorem member_offset (logT : Nat) (k : Fin 5) : (member logT k).offset = 0 := by
  fin_cases k <;> simp [member, spec, Batches.MemberSpec.place, Batches.routerCycleVariantMember,
    Batches.routerCycleShiftMember, Batches.routerCycleMemoryMember,
    Batches.routerCycleCompareMember, Batches.routerCycleBranchMember]

/-- Each `router/cycles` member has $t$ rounds. -/
theorem member_rounds (logT : Nat) (k : Fin 5) : (member logT k).rounds = logT := by
  fin_cases k <;> rfl

/-- The point of the cycle opening of polynomial `q` at the slot point `x` and the cycle point
`r`: the slots of `x` the member reads, then `r` (`CycleGeometry::opening_point` and
`CycleGeometry::factor_point`,
`stages/router/cycles/router_cycle.rs::CycleGeometry::opening_point`,
`stages/router/cycles/router_cycle.rs::CycleGeometry::factor_point`; the slots as in
`Exec.routerCyclePoint`); the empty point for a polynomial no cycle member opens. One match, one
`slicePt` of at most ten reads and one append of `r`, so $O(|r|)$. -/
def cyclePoint (x : Array F128) (q : PolynomialId) (r : Array F128) : Array F128 :=
  match q with
  | .virtual .rs1Value | .virtual .rs2Value | .virtual .rdPreValue | .virtual .ramReadValue
  | .virtual .nextPC | .virtual .pc | .virtual .imm | .virtual .fallThroughPC
  | .virtual .pcPlusImm => slicePt x 0 6 ++ r
  | .virtual .variant => slicePt x 10 6 ++ r
  | .virtual .shiftKind => slicePt x 12 3 ++ r
  | .virtual .accessKind => slicePt x 11 4 ++ r
  | .virtual .keyKind => slicePt x 14 3 ++ r
  | .virtual .branch | .committed .shouldBranch => r
  | .committed .variantBits => slicePt x 0 10 ++ r
  | .committed .posRa0 => slicePt x 6 3 ++ r
  | .committed .posRa1 => slicePt x 9 3 ++ r
  | _ => #[]

/-- Under the agreements on $x$ and $r_3$, `cyclePoint` is the spec's point of every polynomial
that a cycle member opens (`Exec.routerCyclePoint`, the point formula of `Exec.pointOf` for the
five cycle relations). -/
theorem routerCyclePoint_eq (ctx : EvalContext F128) {n : Nat} {x : Vector F128 17}
    {r : Vector F128 n} (hx : List.ofFn ctx.x = x.toList) (hr : List.ofFn ctx.r₃ = r.toList)
    (q : PolynomialId) (hq : (Exec.routerCyclePoint ctx q).isSome) :
    Exec.routerCyclePoint ctx q = some (cyclePoint x.toArray q r.toArray) := by
  have ha : x.toArray = Array.ofFn ctx.x := by
    rw [← List.toArray_ofFn, hx, Vector.toArray_toList]
  have h3 : r.toArray = Array.ofFn ctx.r₃ := by
    rw [← List.toArray_ofFn, hr, Vector.toArray_toList]
  obtain ⟨hv, hs, hacc, hk⟩ := ctx.factorPoint_eq_slice
  rw [ha, h3]
  unfold Exec.routerCyclePoint at hq ⊢
  split at hq <;>
    simp only [cyclePoint, Exec.twoPart, Exec.slicePt_ofFn, hv, hs, hacc, hk, EvalContext.p,
      EvalContext.posPoint, Option.isSome_none, Bool.false_eq_true] at hq ⊢ <;> rfl

/-- The point at `x` and the cycle point `s` for an output or aliased opening of
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks`.
A scan of the five members' fixed opening lists and at most one `cyclePoint`, so $O(k)$ steps. -/
def pointMap (x : Vector F128 17) {k : Nat} (q : OpeningId) (s : Vector F128 k) :
    Option (Array F128) :=
  if Exec.isRouterCycleOpening k q then
    some (cyclePoint x.toArray q.polynomial s.toArray)
  else none

/-- A member's opening is at its cycle point: `cyclePoint` of $x$, its polynomial and $s$. -/
theorem pointMap_of_mem {logT : Nat} (x : Vector F128 17) (s : Vector F128 logT)
    (k : Fin 5) {q : OpeningId} (hq : q ∈ pointIds (member logT k)) :
    pointMap x q s = some (cyclePoint x.toArray q.polynomial s.toArray) := by
  have hm : member logT k ∈ (Batches.routerCycles logT).members := by
    rw [members_routerCycles]
    exact List.mem_ofFn.mpr ⟨k, rfl⟩
  have h : Exec.isRouterCycleOpening logT q := by
    unfold Exec.isRouterCycleOpening
    exact List.any_eq_true.mpr ⟨_, hm, List.contains_iff_mem.mpr hq⟩
  simp only [pointMap, h, ↓reduceIte]

/-- The opening values of an output: every cycle opening reads its polynomial's wire value, so an
aliased opening reads its canonical one; zero for any other relation. One match and one
`Values.at`. -/
def Out.openings {logT : Nat} (o : Out logT) (q : OpeningId) : F128 :=
  match q.relation with
  | .routerCycleVariant | .routerCycleShift | .routerCycleMemory | .routerCycleCompare
  | .routerCycleBranch => o.values.at q.polynomial
  | _ => 0

/-- The opening point of an output: `pointMap` at $x$ and $r_3$, one `pointMap`, so $O(t)$. -/
def Out.point {logT : Nat} (o : Out logT) (q : OpeningId) : Option (Array F128) :=
  pointMap o.x q o.r₃

/-- The input opening map: fold `r` of `routerShort`, zero elsewhere. One match and one read. -/
def resolve (_adm : Admitted) {logT : Nat} (i : In logT) : OpeningId → F128
  | ⟨.virtual (.routerFold .variant), .routerShort⟩ => i.folds[0]
  | ⟨.virtual (.routerFold .shift), .routerShort⟩ => i.folds[1]
  | ⟨.virtual (.routerFold .memory), .routerShort⟩ => i.folds[2]
  | ⟨.virtual (.routerFold .compare), .routerShort⟩ => i.folds[3]
  | ⟨.virtual (.routerFold .branch), .routerShort⟩ => i.folds[4]
  | _ => 0

/-- `S.InputAgrees`: the input's $x$ and $r_1$ are those of `ctx`. -/
def InputAgrees (_adm : Admitted) (ctx : EvalContext F128) {logT : Nat} (i : In logT) : Prop :=
  List.ofFn ctx.x = i.x.toList ∧ List.ofFn ctx.r₁ = i.r₁.toList

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, $\theta = X$, and $r_3$ is the
round point. The batching coefficients are not fields of `ctx`. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) {logT : Nat} (c : Draws logT) :
    Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\theta = X$. -/
  θ : ctx.θ = theta
  /-- $r_3$ is the round point. -/
  point : List.ofFn ctx.r₃ = c.rounds.toList

/-- `S.CarriedOut.Agrees`: the stage hands on wire values and its own point. -/
def CarriedOut.Agrees {logT : Nat} (_ctx : EvalContext F128) (_o : Out logT) : Prop := True

/-- The round claims of an accepting run, from the initial claim: one `initialClaim` and one
`claimChain` over the $t$ rounds. Only the proofs use it. -/
def claims {logT : Nat} (i : In logT) (m : Msg logT) (c : Draws logT) :
    Fin (logT + 1) → F128 :=
  claimChain (initialClaim c.β i.folds) m.rounds c.rounds

/-- What an accepting replay of `run` gives: the rounds accept from the initial claim at the
drawn challenges with the expected final claim, and the output holds the message's values, the
input's $x$ and the round point. -/
theorem run_replay {adm : Admitted} {i : In adm.logT} {m : Msg adm.logT} {c : Draws adm.logT}
    {o : Out adm.logT} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    (∃ cs₁ cs₂, (rounds (ε := StageError) adm.logT 5 (initialClaim c.β i.folds) m.rounds
        m.nonces).runReplay cs₁ =
          .ok ((expected i.x i.r₁ c.rounds c.β m.values, c.rounds), cs₂)) ∧
      o.values = m.values ∧ o.x = i.x ∧ o.r₃ = c.rounds := by
  unfold run at h
  obtain ⟨β₀, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₁, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₂, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₃, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₄, cs₅, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨c', xs⟩, cs₆, hr, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    exact ⟨⟨cs₅, cs₆, he ▸ hr⟩, rfl, rfl, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

/-! ## The spec side -/

/-- Agreement of the base-path derived values, with straddle counts and out-of-range word
weights both set to zero in this model. -/
theorem derived_routerCycle (ctx : EvalContext F128) (r : Router) (d : RouterCycleDerived) :
    DerivedId.value ctx (.routerCycle r d) = RouterCycleDerived.value ctx r d := by
  cases d with
  | eqCycle => cases r <;> rfl
  | oneWeight => cases r <;> rfl
  | countWeight _ => rfl
  | wordWeight n =>
    unfold DerivedId.value
    by_cases h : n < 8
    · have hm : DerivedId.modelled ctx.widths (.routerCycle r (.wordWeight n)) = true := by
        cases r <;> simp [DerivedId.modelled, h]
      simp only [hm, ↓reduceIte]
      rfl
    · have hm : DerivedId.modelled ctx.widths (.routerCycle r (.wordWeight n)) = false := by
        cases r <;> simp [DerivedId.modelled, h]
      simp [hm, RouterCycleDerived.value, h]

/-- Member `k`'s input expression is fold `k`. -/
theorem ev_input (adm : Admitted) {logT : Nat} (ctx : EvalContext F128) (i : In logT)
    (k : Fin 5) : ev ctx (member logT k).input (resolve adm i) = i.folds[k] := by
  fin_cases k <;>
    simp only [ev, member, spec, Batches.MemberSpec.place, Batches.routerCycleVariantMember,
      Batches.routerCycleShiftMember, Batches.routerCycleMemoryMember,
      Batches.routerCycleCompareMember, Batches.routerCycleBranchMember, Batches.routerFoldInput,
      Batches.expr, Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons,
      List.sum_nil, List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, resolve, one_mul,
      mul_one, add_zero] <;> rfl

/-- The spec's terminal sum at the agreeing context, in the factored form of `expected`. -/
theorem ev_output_sum {logT : Nat} (ctx : EvalContext F128) (o : Out logT) (β : Vector F128 5) :
    ∑ k : Fin 5, β[k] * ev ctx (member logT k).output o.openings =
      eq ctx.r₁ ctx.r₃ * (β[0] * ((ctx.wordWeight .variant 0 * o.values.rs1 +
          ctx.wordWeight .variant 1 * o.values.rs2 + ctx.wordWeight .variant 2 * o.values.rdPre +
          ctx.wordWeight .variant 3 * o.values.imm +
          ctx.wordWeight .variant 4 * o.values.fallThroughPC +
          ctx.wordWeight .variant 5 * o.values.pcPlusImm +
          ctx.wordWeight .variant 6 * o.values.pc + ctx.wordWeight .variant 7 * o.values.nextPC +
          o.values.variantBits + ctx.oneWeight .variant) * o.values.variant) +
        β[1] * (o.values.rs2 * o.values.shiftKind * o.values.pos0 * o.values.pos1) +
        β[2] * ((ctx.wordWeight .memory 0 * o.values.ramRead +
          ctx.wordWeight .memory 1 * o.values.rdPre) * o.values.accessKind * o.values.pos0) +
        β[3] * ((ctx.wordWeight .compare 0 * o.values.rs1 +
          ctx.wordWeight .compare 1 * o.values.rs2 + ctx.wordWeight .compare 2 * o.values.imm +
          ctx.oneWeight .compare) * o.values.keyKind * o.values.pos0 * o.values.pos1) +
        β[4] * ((ctx.wordWeight .branch 0 * o.values.fallThroughPC +
          ctx.wordWeight .branch 1 * o.values.pcPlusImm) * o.values.branch *
            o.values.shouldBranch)) := by
  simp only [Fin.sum_univ_five, ev, member, spec, Batches.MemberSpec.place,
    Batches.routerCycleVariantMember, Batches.routerCycleShiftMember,
    Batches.routerCycleMemoryMember, Batches.routerCycleCompareMember,
    Batches.routerCycleBranchMember, Batches.expr, Batches.virt, Batches.comm, Expr.eval,
    Term.eval, List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, List.cons_append,
    List.nil_append, List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil, Source.eval,
    Nat.cast_one, derived_routerCycle, RouterCycleDerived.value, Out.openings, Values.at]
  norm_num
  ring

/-- Under the agreements, `expected` at the run's values is the spec's terminal sum. -/
theorem expected_eq {adm : Admitted} {ctx : EvalContext F128} {i : In adm.logT}
    {c : Draws adm.logT} {o : Out adm.logT} (hin : InputAgrees adm ctx i)
    (hctx : Agrees ctx adm c) :
    expected i.x i.r₁ c.rounds c.β o.values =
      ∑ k : Fin 5, c.β[k] * ev ctx (member adm.logT k).output o.openings := by
  have ha : i.x.toArray = Array.ofFn ctx.x := by
    rw [← List.toArray_ofFn, hin.1, Vector.toArray_toList]
  have h1 : i.r₁.toArray = Array.ofFn ctx.r₁ := by
    rw [← List.toArray_ofFn, hin.2, Vector.toArray_toList]
  have h3 : c.rounds.toArray = Array.ofFn ctx.r₃ := by
    rw [← List.toArray_ofFn, hctx.point, Vector.toArray_toList]
  rw [ev_output_sum]
  simp only [expected, ha, h1, h3, Exec.slicePt_ofFn, Exec.eqIndex_ofFn, Exec.eqPts_ofFn,
    EvalContext.wordWeight, EvalContext.oneWeight, EvalContext.p]
  norm_num

/-- **The stage theorem.** If `run` accepts on the replay of `cs`, then at the drawn challenges
the round claims form a chain from $\sum_k \beta_k$ times member `k`'s input expression to
$\sum_k \beta_k$ times its output expression at the wire values; every member spans the batch,
so every scale is the empty product; every alias pair reads equal values; every opening of a
member opens at `pointMap` of $x$ and the member's slice of the round point; and the stage hands
on no carried value. -/
theorem run_sound (adm : Admitted) (i : In adm.logT) (m : Msg adm.logT) (ctx : EvalContext F128)
    {c : Draws adm.logT} {o : Out adm.logT} {cs rest : List F128}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims i m c) m.rounds c.rounds ∧
    claims i m c 0 = ∑ k : Fin 5, c.β[k] * ev ctx (member adm.logT k).input (resolve adm i) ∧
    claims i m c (Fin.last _) = ∑ k : Fin 5, c.β[k] *
        (∏ j ∈ Finset.univ.filter (fun j : Fin adm.logT => ¬ inWindow (member adm.logT k) j),
          (1 + c.rounds[j])) *
        ev ctx (member adm.logT k).output o.openings ∧
    (∀ k, ∀ p ∈ (member adm.logT k).aliases, o.openings p.1 = o.openings p.2) ∧
    (∀ k, ∀ q ∈ pointIds (member adm.logT k),
      o.point q = pointMap i.x q (slice (member adm.logT k) c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨⟨cs₁, cs₂, hr⟩, hv, hx, hp⟩ := run_replay h
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, ?_, trivial⟩
  · simp only [claims, claimChain_zero, ev_input, Fin.sum_univ_five, initialClaim]
    rfl
  · simp only [filter_not_inWindow (member_offset _ _) (member_rounds _ _), Finset.prod_empty,
      mul_one]
    rw [claims, rounds_claimChain hr, ← expected_eq hin hctx, hv]
  · intro k p hp
    fin_cases k <;>
      simp [member, spec, Batches.MemberSpec.place, Batches.routerCycleVariantMember,
        Batches.routerCycleShiftMember, Batches.routerCycleMemoryMember,
        Batches.routerCycleCompareMember, Batches.routerCycleBranchMember,
        Batches.aliasOf] at hp <;>
      rcases hp with rfl | rfl | rfl | rfl | rfl <;> rfl
  · intro k q _
    simp only [Out.point, pointMap, hx, hp, slice_whole _ (member_offset _ k) (member_rounds _ k),
      member_rounds adm.logT k]

end BinaryJoltQed.Verifier.Stages.Router.Cycles
