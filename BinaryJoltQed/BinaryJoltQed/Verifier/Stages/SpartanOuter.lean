import BinaryJoltQed.Exec.Kernels
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# The Spartan outer stage

The Spartan outer stage, batch `spartan.outer`: Spartan's outer Sum-check, the zero-check
`SpartanOuter` over the 64 constraint rows and $T = 2^t$ cycles, $6 + t$ rounds of degree 3 with no
input claim (Rust `crates/binary-jolt-verifier/src/stages/spartan/lane/`, the relation in
`spartan_outer.rs` and the stage in `verify.rs`). This module gives the wire types `Values` and
`Msg`; `decode`, which reads the rounds with their nonces and then the values from the execution
stream; and the program `run` in Rust's transcript order: $\tau$ at site `F2`, β, the $6 + t$
rounds, the final-claim check and the three values. `run_sound`
says that an accepting replay gives the chain of round claims from zero to β times the output
expression of `Batches.spartanOuterMember` (`members_spartanOuter`) at the values and the round
point, which `Agrees` binds to $(\rho_1, r_1)$ of the context. Paths are under
`crates/binary-jolt-verifier/src/` unless they say otherwise.

**Wire.** The stage's part of the execution stream follows the `F2` tau nonce
(`verifier/outer.rs::verify_outer_stream`): $6 + t$ rounds, each the three coefficients
`c0, c2, c3` of 16 bytes each followed by the round's eight-byte nonce at the difficulty that
`phase_bits` (`grinding.rs::phase_bits`) gives the batch degree 3
(`proof/stream.rs::Stream::round`), then the values `az`, `bz`, `cz`, 16 bytes each (`LaneValues`,
`stages/spartan/lane/verify.rs::LaneValues`). The tau nonce belongs to the vector schedule, which
reaches the stage in `In.vectors`. `decode` reads the stage's part and returns the message and the
offset after it.

**Program.** `run` follows `verify_outer_stream` (`verifier/outer.rs::verify_outer_stream`), which runs the
batch driver with no hosted member
(`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`):
1. draw $\tau$, $6 + t$ coordinates, at the `F2` site of the vector schedule (`from_log_T`,
   `verify.rs::from_log_T`);
2. draw the batching coefficient β without absorbing the member's derived input claim, zero
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`); `SpartanOuter` draws no
   challenges;
3. run the $6 + t$ compressed rounds from the claim $\beta \cdot 0$ (`Sumcheck.rounds`);
4. compare the reduced claim with the expected final claim
   $\beta \cdot 1 \cdot (\mathrm{eq}(\tau, r) \cdot az \cdot bz + \mathrm{eq}(\tau, r) \cdot cz)$,
   where the member's padding scale is 1 because it spans the batch, and the expression is the
   output expression of `SpartanOuterSymbolic` (`claims/spartan_outer.rs::output_expression`,
   evaluated at `stages/spartan/lane/spartan_outer.rs::expected_output`,
   `stages/spartan/lane/spartan_outer.rs::derive_output_term`); a mismatch is
   `TerminalMismatch { batch: "spartan.outer" }`
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
   `verifier/outer.rs::verify_outer_stream`);
5. absorb `az`, `bz` and `cz`, one message each (`append_output_values`,
   `stages/mod.rs::append_output_values`).

The outputs are the three values at the round point $r = (\rho_1, r_1)$
(`derive_opening_points`, `spartan_outer.rs::derive_opening_points`).

**Theorem.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for one
member, `member`, which is `Batches.spartanOuterMember` placed in the batch
(`members_spartanOuter`). The member spans all $6 + t$ rounds, so no round lies outside its
window, its scale is the empty product, and its slice of the batch point is the whole point.

**Differences from Rust.** Rust's `SpartanOuter::new` rejects a `log_T` outside `1..=LOG_T_MAX`, with
`LOG_T_MAX = 31` (`crates/binary-jolt-verifier/src/statement.rs::LOG_T_MAX`), or a `tau`
of the wrong length (`spartan_outer.rs::new`); here `log_T` comes from `Admitted` and the length of
$\tau$ is in its type. Rust reads and checks each round, its width and its nonce only when the
round runs (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`, through
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`), because
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` passes `begin` no round evidence. Here the round count and
widths are in the type of `Msg`, and `decode` reads the whole stage, with the nonce range checks of
`NonceSchedule.ofList`, before `run` starts. Both reject the same proofs, but on a malformed round
Lean reports the decode error before any transcript event, where Rust first runs the earlier
rounds.
-/

namespace BinaryJoltQed.Verifier.Stages.SpartanOuter

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Decode
open BinaryJoltQed.Verifier.Grinding BinaryJoltQed.Verifier.Sumcheck

/-! ## Wire types -/

/-- The three wire values, `SpartanOuterOutputClaims<F128>`
(`stages/spartan/lane/verify.rs::LaneValues`).
-/
structure Values where
  /-- $A$ at $(\rho_1, r_1)$. -/
  az : F128
  /-- $B'$ at $(\rho_1, r_1)$. -/
  bz : F128
  /-- $C''$ at $(\rho_1, r_1)$. -/
  cz : F128
  deriving Repr

/-- The stage's message for trace exponent `logT`: the compressed rounds, their nonces and the
wire values (`BatchProof<LaneValues>`, `crates/binary-jolt-verifier/src/proof.rs::BatchProof`). -/
structure Msg (logT : Nat) where
  /-- The $6 + t$ compressed rounds of degree 3. -/
  rounds : Vector (CompressedRound 3) (6 + logT)
  /-- The round nonces. -/
  nonces : NonceSchedule (6 + logT) 3
  /-- `az`, `bz`, `cz`. -/
  values : Values

/-! ## Decoding -/

/-- The stage's message from offset `off` (`Stages.readStage` at $6 + t$ rounds of degree 3 and
three values), with the offset after it (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`). -/
def decode (logT : Nat) (b : ByteArray) (off : Nat) : Except DecodeError (Msg logT × Nat) := do
  let (rounds, ns, vs, stop) ← readStage (6 + logT) 3 3 b off
  pure (⟨rounds, ns, ⟨vs[0], vs[1], vs[2]⟩⟩, stop)

/-! ## The program -/

/-- The stage's input: the `tau` vector schedule, at the `F2` site. The member has no input
claim, reads no earlier point and receives no carried value. -/
structure In where
  /-- The vector schedule (`VectorChallenges`), passed from stage to stage. -/
  vectors : VectorVerifier

/-- The stage's draws. -/
structure Draws (logT : Nat) where
  /-- $\tau$, row coordinates first. -/
  τ : Vector F128 (6 + logT)
  /-- The batching coefficient of the one member. -/
  β : F128
  /-- The round challenges, the point $(\rho_1, r_1)$. -/
  rounds : Vector F128 (6 + logT)

/-- The stage's output: the three values at the round point and the point (`Output`,
`stages/spartan/lane/verify.rs::Output`), and the vector schedule after the `F2` site, which Rust
advances in place through the mutable `vectors` (`stages/spartan/lane/verify.rs::from_log_T`,
`verifier/outer.rs::verify_outer_stream`; the cursor steps at
`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseCursor::complete`). -/
structure Out (logT : Nat) where
  /-- `az`, `bz`, `cz`. -/
  values : Values
  /-- $(\rho_1, r_1)$, the round challenges. -/
  outerPoint : Vector F128 (6 + logT)
  /-- The vector schedule for the next stage. -/
  vectors : VectorVerifier

/-- The opening `az` of `SpartanOuter`. -/
def azId : OpeningId := ⟨.virtual .az, .spartanOuter⟩

/-- The opening `bz` of `SpartanOuter`. -/
def bzId : OpeningId := ⟨.virtual .bz, .spartanOuter⟩

/-- The opening `cz` of `SpartanOuter`. -/
def czId : OpeningId := ⟨.virtual .cz, .spartanOuter⟩

/-- The member's input claim: its input expression is empty. -/
def inputClaim : F128 := 0

/-- $\mathrm{eq}(\tau, r)$ in one pass, the second half of `Exec.ltEqFast` (Rust `eq`,
`crates/binary-jolt-verifier/src/points.rs::eq`, called by `derive_output_term`,
`stages/spartan/lane/spartan_outer.rs::derive_output_term`). -/
def eqPoint {n : Nat} (τ r : Vector F128 n) : F128 := (Exec.ltEqFast τ.toList r.toList).2

/-- The expected final claim: β times the scale 1 times the output expression
$\mathrm{eq} \cdot az \cdot bz + \mathrm{eq} \cdot cz$ (the relation's output expression,
`claims/spartan_outer.rs::output_expression`, evaluated by `expected_output`,
`stages/spartan/lane/spartan_outer.rs::expected_output`). -/
def expected {n : Nat} (β : F128) (τ r : Vector F128 n) (v : Values) : F128 :=
  let w := eqPoint τ r
  β * (w * v.az * v.bz + w * v.cz)

/-- The stage program. -/
def run (adm : Admitted) (i : In) (m : Msg adm.logT) :
    FS StageError (Draws adm.logT × Out adm.logT) := do
  let (τ, vectors) ← i.vectors.draw .grinding .f2 (6 + adm.logT)
  let β ← challenge
  let (c, rs) ← rounds (6 + adm.logT) 3 (β * inputClaim) m.rounds m.nonces
  unless c = expected β τ rs m.values do failWith (.outputMismatch 1)
  absorbMsg (.fields #[m.values.az])
  absorbMsg (.fields #[m.values.bz])
  absorbMsg (.fields #[m.values.cz])
  pure (⟨τ, β, rs⟩, ⟨m.values, rs, vectors⟩)

/-! ## The stage theorem -/

/-- The member: `Batches.spartanOuterMember` placed in a batch of $6 + t$ rounds. -/
def member (logT : Nat) : Member := (Batches.spartanOuterMember logT).place (6 + logT)

/-- `member` is the one member of batch `spartan.outer`. -/
theorem members_spartanOuter (logT : Nat) :
    (Batches.spartanOuter logT).members = [member logT] := by
  simp [Batches.spartanOuter, Batches.place, Batches.maxRounds, member,
    Batches.spartanOuterMember, Batches.laneRowVariables]

/-- The Spartan outer member starts at round 0. -/
theorem member_offset (logT : Nat) : (member logT).offset = 0 := by
  simp [member, Batches.MemberSpec.place, Batches.spartanOuterMember, Batches.laneRowVariables]

/-- The Spartan outer member has $6 + t$ rounds. -/
theorem member_rounds (logT : Nat) : (member logT).rounds = 6 + logT := by
  simp [member, Batches.MemberSpec.place, Batches.spartanOuterMember, Batches.laneRowVariables]

/-- The opening values of an output: `az`, `bz`, `cz` at their ids, zero elsewhere. -/
def Out.openings {n : Nat} (o : Out n) (q : OpeningId) : F128 :=
  if q = azId then o.values.az
  else if q = bzId then o.values.bz
  else if q = czId then o.values.cz
  else 0

/-- The opening point of an output: the round point at the three ids, empty elsewhere. -/
def Out.point {n : Nat} (o : Out n) (q : OpeningId) : Array F128 :=
  if q = azId ∨ q = bzId ∨ q = czId then o.outerPoint.toArray else #[]

/-- The member's point map (`derive_opening_points`,
`stages/spartan/lane/spartan_outer.rs::derive_opening_points`): every output opens at the member's
slice of the batch point. -/
def pointMap {k : Nat} (_q : OpeningId) (s : Vector F128 k) : Array F128 := s.toArray

/-- The input opening map: the member reads no opening. -/
def resolve (_adm : Admitted) (_i : In) : OpeningId → F128 := fun _ => 0

/-- `S.InputAgrees`: the input carries no point, draw or carried value. -/
def InputAgrees (_adm : Admitted) (_ctx : EvalContext F128) (_i : In) : Prop := True

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, $\theta = X$, and the stage's
draws are the fields of `ctx` they name: $\tau$, and the round point $(\rho_1, r_1)$. The points
are compared as lists, which also forces `ctx.logT = adm.logT`. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) (c : Draws adm.logT) : Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\theta = X$. -/
  θ : ctx.θ = theta
  /-- $\tau$. -/
  τ : List.ofFn ctx.τ = c.τ.toList
  /-- $(\rho_1, r_1)$ is the round point. -/
  point : List.ofFn ctx.ρ₁ ++ List.ofFn ctx.r₁ = c.rounds.toList

/-- `S.CarriedOut.Agrees`: the stage hands on no carried value. -/
def CarriedOut.Agrees {n : Nat} (_ctx : EvalContext F128) (_o : Out n) : Prop := True

/-- The round claims of an accepting run, from β times the input claim. -/
def claims {n : Nat} (m : Msg n) (c : Draws n) : Fin (6 + n + 1) → F128 :=
  claimChain (c.β * inputClaim) m.rounds c.rounds

/-- What an accepting replay of `run` gives: the rounds accept from β times the input claim at
the drawn challenges with the expected final claim, and the output holds the message's values at
the round point. -/
theorem run_replay {adm : Admitted} {i : In} {m : Msg adm.logT} {c : Draws adm.logT}
    {o : Out adm.logT} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    (∃ cs₁ cs₂, (rounds (ε := StageError) (6 + adm.logT) 3 (c.β * inputClaim) m.rounds
        m.nonces).runReplay cs₁ = .ok ((expected c.β c.τ c.rounds m.values, c.rounds), cs₂)) ∧
      o.values = m.values ∧ o.outerPoint = c.rounds := by
  unfold run at h
  obtain ⟨⟨τ, v⟩, cs₂, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β, cs₄, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨c', rs⟩, cs₅, hr, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    exact ⟨⟨cs₄, cs₅, he ▸ hr⟩, rfl, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

/-- The member's input expression is zero. -/
theorem ev_input (ctx : EvalContext F128) (o : OpeningId → F128) (logT : Nat) :
    ev ctx (member logT).input o = inputClaim := by
  simp [ev, member, Batches.MemberSpec.place, Batches.spartanOuterMember, Batches.expr,
    Expr.eval, inputClaim]

/-- The derived value `EqTau` is `OuterDerived.value`: it is modelled at every layout
(`DerivedId.modelled`, `Protocol/Catalogue/Scope.lean`). -/
theorem derived_eqTau (ctx : EvalContext F128) :
    DerivedId.value ctx (.spartanOuter .eqTau) = OuterDerived.value ctx .eqTau := rfl

/-- The `az` opening is the value `az`. -/
theorem openings_az {n : Nat} (o : Out n) :
    o.openings ⟨.virtual .az, .spartanOuter⟩ = o.values.az := by
  simp [Out.openings, azId]

/-- The `bz` opening is the value `bz`. -/
theorem openings_bz {n : Nat} (o : Out n) :
    o.openings ⟨.virtual .bz, .spartanOuter⟩ = o.values.bz := by
  simp [Out.openings, azId, bzId]

/-- The `cz` opening is the value `cz`. -/
theorem openings_cz {n : Nat} (o : Out n) :
    o.openings ⟨.virtual .cz, .spartanOuter⟩ = o.values.cz := by
  simp [Out.openings, azId, bzId, czId]

/-- The member's output expression: $\mathrm{eqTau} \cdot az \cdot bz + \mathrm{eqTau} \cdot cz$. -/
theorem ev_output (ctx : EvalContext F128) {n : Nat} (o : Out n) (logT : Nat) :
    ev ctx (member logT).output o.openings =
      OuterDerived.value ctx .eqTau * o.values.az * o.values.bz +
        OuterDerived.value ctx .eqTau * o.values.cz := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.spartanOuterMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, derived_eqTau, openings_az,
    openings_bz, openings_cz]
  ring

/-- The openings whose points the member derives. -/
theorem pointIds_member (logT : Nat) : pointIds (member logT) = [azId, bzId, czId] := by
  rfl

/-- Under `Agrees`, $\mathrm{eq}(\tau, (\rho_1, r_1))$ is `eqPoint` of the draws. -/
theorem eqTau_eq {ctx : EvalContext F128} {adm : Admitted} {c : Draws adm.logT}
    (hctx : Agrees ctx adm c) : OuterDerived.value ctx .eqTau = eqPoint c.τ c.rounds := by
  rw [OuterDerived.value, eqPoint, ← hctx.τ, ← hctx.point, ← List.ofFn_fin_append,
    Exec.ltEqFast_eq]

/-- **The stage theorem.** If `run` accepts on the replay of `cs`, then at the drawn challenges
the round claims form a chain from β times the member's input claim (zero) to β times the
member's output expression at the wire values; no round lies outside the member's window, so the
scale is the empty product; the member has no alias; every output opens at the member's slice of
the round point; and the stage hands on no carried value. With one member the sums of the
general statement have one term. -/
theorem run_sound (adm : Admitted) (i : In) (m : Msg adm.logT) (ctx : EvalContext F128)
    {c : Draws adm.logT} {o : Out adm.logT} {cs rest : List F128}
    (_hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims m c) m.rounds c.rounds ∧
    claims m c 0 = c.β * ev ctx (member adm.logT).input (resolve adm i) ∧
    claims m c (Fin.last _) = c.β *
        (∏ j ∈ Finset.univ.filter (fun j : Fin (6 + adm.logT) => ¬ inWindow (member adm.logT) j),
          (1 + c.rounds[j])) *
        ev ctx (member adm.logT).output o.openings ∧
    (∀ p ∈ (member adm.logT).aliases, o.openings p.1 = o.openings p.2) ∧
    (∀ q ∈ pointIds (member adm.logT),
      o.point q = pointMap q (slice (member adm.logT) c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨⟨cs₁, cs₂, hr⟩, hv, hp⟩ := run_replay h
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, ?_, trivial⟩
  · rw [claims, claimChain_zero, ev_input]
  · rw [filter_not_inWindow (member_offset _) (member_rounds _), claims, rounds_claimChain hr,
      Finset.prod_empty, ev_output, hv, eqTau_eq hctx, expected]
    ring
  · intro p hp
    simp [member, Batches.MemberSpec.place, Batches.spartanOuterMember] at hp
  · intro q hq
    rw [pointIds_member] at hq
    have hq' : q = azId ∨ q = bzId ∨ q = czId := by simpa using hq
    simp only [Out.point, hq', ↓reduceIte]
    rw [pointMap, slice_whole _ (member_offset _) (member_rounds _), hp]

end BinaryJoltQed.Verifier.Stages.SpartanOuter
