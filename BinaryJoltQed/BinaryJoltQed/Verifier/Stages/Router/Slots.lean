import BinaryJoltQed.Verifier.Stages.SpartanOuter
import BinaryJoltQed.Verifier.Stages.Router.Weights.Points

/-!
# The `router/slots` stage

Batch `router.slots`: the one member `RouterShort`
(`stages/router/slots/mod.rs::RouterSlotsBatchSumchecks`), 17 rounds of degree 2
(`claims/router_short_lane.rs::RouterShortLaneSymbolic::rounds`,
`claims/router_short_lane.rs::RouterShortLaneSymbolic::degree`) over the short slot point $x$, which
reduces the `spartan.outer` values `az`, `bz`, `cz` at $(\rho_1, r_1)$ to the five router folds.
Rust paths are under `crates/binary-jolt-verifier/src/` unless they say otherwise; the stage is
`bitz/bridge/slots/stream.rs::verify_stream` and the relation
`stages/router/slots/lane.rs::RouterShortLane`. See `docs/executable-layer/verifier.md`.

**Wire.** The stage's part of the execution stream follows the `spartan.outer` values
(`bitz/bridge/slots/stream.rs::verify_stream`): 17 rounds, each the two coefficients $c_0, c_2$ of
16 bytes each followed by the round's eight-byte nonce at the difficulty that `bitsFor 2` gives
degree 2 (`grinding.rs::phase_bits`, `proof/stream.rs::Stream::round`), then the five folds of
16 bytes each, in the order Variant, Shift, Memory, Compare, Branch, the field order of
`RouterShortOutputClaims` (`claims/router_short.rs::RouterShortOutputClaims`): 760 bytes.

`decode` reads them with the shared reader `readStage` of `Batch.lean`.

**Program.** `run` follows `bitz/bridge/slots/stream.rs::verify_stream` and
`bitz/bridge/slots/stream.rs::verify_inputs` with no gather:
1. draw the lane coefficients $c_A$, then $c_B$, the batch's own challenges
   (`bitz/bridge/slots/stream.rs::verify_inputs`);
2. draw the batching coefficient β, and no gather weight since public `RV64I` has no gather
   (`bitz/bridge/slots.rs::draw_mix`), without absorbing the derived input claim
   $c_{\mathrm{in}} = c_A \cdot az + c_B \cdot bz + cz + \mathrm{ControlOne}$
   (`stages/router/slots/lane.rs::derive_input_term`);
3. run the 17 compressed rounds from $\beta \cdot c_{\mathrm{in}}$ (`Sumcheck.rounds`);
4. compare the reduced claim with $\beta \sum_r W_r(x) \cdot \mathrm{fold}_r$
   (`stages/router/slots/lane.rs::derive_output_term`); the member spans the batch, so its scale
   is 1. A
   mismatch is `StageClaimOutputMismatch { stage: 3 }`, here `outputMismatch 3`;
5. absorb the five folds, one message each (`stages/mod.rs::append_output_values`).

The route weights are the evaluator `Weights.weight`, over shared tables built once
(`Weights.tables`), with the powers $\theta^k$ as the constants `ofBitVec (Lane.theta k)`.

**Theorem.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for the one
member, `member`, which is `Batches.routerShortMember` placed in the batch (`members_routerSlots`).
The member spans all 17 rounds, so no round lies outside its window, its scale is the empty
product, and its slice of the batch point is the whole point. Fold $r$ opens at the source slots
of $r$, then its selector slots (`public/routes.rs::restriction_for`).

**Differences from Rust.** Rust's `from_upstream` checks the point dimensions and the route
tensors' domain before the transcript; here they are type facts. Rust's round reader
(`sumcheck/stream.rs::Channel::reduce_window`, through
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`) and the
`validate_output_claims` call in `bitz/bridge/slots/stream.rs::verify_inputs` check the round and
fold shapes at run time; here they are in the type of `Msg`. `decode` reads the whole stage,
with the nonce range checks of `NonceSchedule.ofList`, before `run` starts; Rust reads and checks each round and its nonce as the round runs. Rust builds
the route tensors of the layout (`RouteTensors`) and sums them; here `Weights.weight` sums the
canonical routes in closed form, and `Weights.routeWeights_eq` proves the two equal.
-/

namespace BinaryJoltQed.Verifier.Stages.Router.Slots

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Decode
open BinaryJoltQed.Verifier.Grinding BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Exec (slotPoint sourceSlots selectSlots)
open BF128Ghash (ofBitVec)

/-- The number of rounds, `SHORT_VARIABLES` (`public/routes.rs::SHORT_VARIABLES`). -/
abbrev rounds17 : Nat := 17

/-! ## Wire types -/

/-- The stage's message: the compressed rounds, their nonces and the five folds in the order
Variant, Shift, Memory, Compare, Branch (`BatchProof<RouterFoldValues>`). -/
structure Msg where
  /-- The 17 compressed rounds of degree 2. -/
  rounds : Vector (CompressedRound 2) rounds17
  /-- The round nonces. -/
  nonces : NonceSchedule rounds17 2
  /-- The router folds. -/
  folds : Vector F128 5

/-- The fold of router `r`: one vector read. -/
def foldOf (folds : Vector F128 5) : Router → F128
  | .variant => folds[0]
  | .shift => folds[1]
  | .memory => folds[2]
  | .compare => folds[3]
  | .branch => folds[4]

/-! ## Decoding -/

/-- The stage's message from offset `off` (`Stages.readStage` at 17 rounds of degree 2 and five
folds), with the offset after it: one read of 760 bytes with its 17 round records and two passes
over the 17 nonces in `NonceSchedule.ofList`. -/
def decode (b : ByteArray) (off : Nat) : Except DecodeError (Msg × Nat) := do
  let (rounds, ns, folds, stop) ← readStage rounds17 2 5 b off
  pure (⟨rounds, ns, folds⟩, stop)

/-! ## The program -/

/-- The stage's input: the `spartan.outer` values and the outer point $(\rho_1, r_1)$. -/
structure In (logT : Nat) where
  /-- `az`, `bz`, `cz`. -/
  values : SpartanOuter.Values
  /-- $(\rho_1, r_1)$. -/
  outerPoint : Vector F128 (6 + logT)

/-- The row point $\rho_1$: the first six coordinates of the outer point. Six reads. -/
def rowPoint {logT : Nat} (i : In logT) : Array F128 :=
  Array.ofFn fun k : Fin 6 => i.outerPoint[k.val]

/-- The stage's draws. -/
structure Draws where
  /-- $c_A$. -/
  laneA : F128
  /-- $c_B$. -/
  laneB : F128
  /-- The batching coefficient of the one member. -/
  β : F128
  /-- The round challenges, the point $x$. -/
  rounds : Vector F128 rounds17

/-- The stage's output: the five folds and the point $x$ (`Output`,
`stages/router/slots/verify.rs::Output`). -/
structure Out where
  /-- The router folds. -/
  folds : Vector F128 5
  /-- $x$, the round challenges. -/
  x : Vector F128 rounds17

/-- The powers $\theta^k = X^k$ as constants: one shift and one conversion per call. -/
def thetaPow (k : Nat) : F128 := ofBitVec (Lane.theta k)

/-- The input claim $c_A \cdot az + c_B \cdot bz + cz + \mathrm{ControlOne}$
(`RouterShortLane::derive_input_term`): 8 products and 8 additions, with `Weights.controlOne`. -/
def inputClaim (laneA laneB : F128) (ρ₁ : Array F128) (v : SpartanOuter.Values) : F128 :=
  laneA * v.az + laneB * v.bz + v.cz + Weights.controlOne (thetaPow 4) ρ₁

/-- The route weight of router `r` at the point `x`, over the tables `T` that the caller supplies:
the cost of one `Weights.weight`. `expected` builds `T` once for the five routers. -/
def routeWeight (adm : Admitted) (T : Weights.Tables F128) (x : Array F128) (r : Router) :
    F128 :=
  Weights.weight T x adm.widths adm.lowestAddress.toNat r

/-- The expected final claim $\beta \sum_r W_r(x) \cdot \mathrm{fold}_r$ over the routers in
the order Variant, Shift, Memory, Compare, Branch (`RouterShortLane::derive_output_term`): the
shared tables once, five route weights, six products and four additions. -/
def expected (adm : Admitted) (laneA laneB : F128) (ρ₁ : Array F128) (β : F128)
    (x : Vector F128 rounds17) (folds : Vector F128 5) : F128 :=
  let T := Weights.tables x.toArray ρ₁ laneA laneB thetaPow
  let w := routeWeight adm T x.toArray
  β * (w .variant * foldOf folds .variant + w .shift * foldOf folds .shift +
    w .memory * foldOf folds .memory + w .compare * foldOf folds .compare +
    w .branch * foldOf folds .branch)

/-- The stage program: three draws before the rounds; two `rowPoint` constructions of six reads each, one for
`inputClaim` and one for `expected`; the product $\beta \cdot c_{\rm in}$ that starts the rounds;
the 17 rounds of `Sumcheck.rounds`, each a 32-byte absorb, a nonce check and a draw; one
`expected`, which builds the route tables once, and one comparison of its value with the final
claim; and five 16-byte absorbs. -/
def run (adm : Admitted) (i : In adm.logT) (m : Msg) : FS StageError (Draws × Out) := do
  let laneA ← challenge
  let laneB ← challenge
  let cin := inputClaim laneA laneB (rowPoint i) i.values
  let β ← challenge
  let (c, xs) ← rounds rounds17 2 (β * cin) m.rounds m.nonces
  unless c = expected adm laneA laneB (rowPoint i) β xs m.folds do failWith (.outputMismatch 3)
  absorbValues m.folds.toList
  pure (⟨laneA, laneB, β, xs⟩, ⟨m.folds, xs⟩)

/-! ## The stage theorem -/

/-- The member: `Batches.routerShortMember` placed in a batch of 17 rounds. -/
def member : Member := Batches.routerShortMember.place 17

/-- `member` is the one member of batch `router.slots`. -/
theorem members_routerSlots : Batches.routerSlots.members = [member] := rfl

/-- The `router/slots` member starts at round 0. -/
theorem member_offset : member.offset = 0 := rfl

/-- The `router/slots` member has 17 rounds. -/
theorem member_rounds : member.rounds = rounds17 := rfl

/-- The opening of the fold of router `r`: a constant. -/
def foldId (r : Router) : OpeningId := ⟨.virtual (.routerFold r), .routerShort⟩

/-- The opening point of fold `r` at the point `x`: the source slots of `r`, then its selector
slots (`public/routes.rs::restriction_for`). One read per slot, 17 reads at most. -/
def foldPoint (x : Array F128) (r : Router) : Array F128 :=
  slotPoint x (sourceSlots r) ++ slotPoint x (selectSlots r)

/-- The opening values of an output: the fold of `r` at `foldId r`, zero elsewhere. One match
and one read. -/
def Out.openings (o : Out) : OpeningId → F128
  | ⟨.virtual (.routerFold r), .routerShort⟩ => foldOf o.folds r
  | _ => 0

/-- The member's point map: fold `r` opens at `foldPoint` of the member's slice of the batch
point, every other opening at the empty point. One match and one `foldPoint`. -/
def pointMap {k : Nat} : OpeningId → Vector F128 k → Array F128
  | ⟨.virtual (.routerFold r), .routerShort⟩, s => foldPoint s.toArray r
  | _, _ => #[]

/-- The opening point of an output: `pointMap` at the round point, one `pointMap`. -/
def Out.point (o : Out) (q : OpeningId) : Array F128 := pointMap q o.x

/-- The input opening map: `az`, `bz`, `cz` of `spartan.outer`, zero elsewhere. One match and
one read. -/
def resolve (_adm : Admitted) {logT : Nat} (i : In logT) : OpeningId → F128
  | ⟨.virtual .az, .spartanOuter⟩ => i.values.az
  | ⟨.virtual .bz, .spartanOuter⟩ => i.values.bz
  | ⟨.virtual .cz, .spartanOuter⟩ => i.values.cz
  | _ => 0

/-- `S.InputAgrees`: the outer point of the input is $(\rho_1, r_1)$ of `ctx`. -/
def InputAgrees (_adm : Admitted) (ctx : EvalContext F128) {logT : Nat} (i : In logT) : Prop :=
  List.ofFn ctx.ρ₁ ++ List.ofFn ctx.r₁ = i.outerPoint.toList

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, $\theta = X$, the lane
coefficients are the draws, and $x$ is the round point. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) (c : Draws) : Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\theta = X$. -/
  θ : ctx.θ = theta
  /-- $c_A$. -/
  laneA : ctx.laneA = c.laneA
  /-- $c_B$. -/
  laneB : ctx.laneB = c.laneB
  /-- $x$ is the round point. -/
  point : List.ofFn ctx.x = c.rounds.toList

/-- `S.CarriedOut.Agrees`: the folds are wire values and `Agrees` binds $x$. -/
def CarriedOut.Agrees (_ctx : EvalContext F128) (_o : Out) : Prop := True

/-- The round claims of an accepting run, from β times the input claim: one `inputClaim`, one
product and one `claimChain` over the 17 rounds. Only the proofs use it. -/
def claims {logT : Nat} (i : In logT) (m : Msg) (c : Draws) : Fin (rounds17 + 1) → F128 :=
  claimChain (c.β * inputClaim c.laneA c.laneB (rowPoint i) i.values) m.rounds c.rounds

/-- What an accepting replay of `run` gives: the rounds accept from β times the input claim at
the drawn challenges with the expected final claim, and the output holds the message's folds at
the round point. -/
theorem run_replay {adm : Admitted} {i : In adm.logT} {m : Msg} {c : Draws} {o : Out}
    {cs rest : List F128} (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    (∃ cs₁ cs₂, (rounds (ε := StageError) rounds17 2
        (c.β * inputClaim c.laneA c.laneB (rowPoint i) i.values) m.rounds m.nonces).runReplay
        cs₁ = .ok ((expected adm c.laneA c.laneB (rowPoint i) c.β c.rounds m.folds, c.rounds),
          cs₂)) ∧
      o.folds = m.folds ∧ o.x = c.rounds := by
  unfold run at h
  obtain ⟨laneA, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨laneB, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β, cs₄, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨c', xs⟩, cs₅, hr, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    exact ⟨⟨cs₄, cs₅, he ▸ hr⟩, rfl, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

/-! ## The spec side -/

/-- The lane-A coefficient is the `laneA` draw. -/
theorem challenge_laneA (ctx : EvalContext F128) :
    ChallengeId.value ctx (.routerShort .laneA) = ctx.laneA := rfl

/-- The lane-B coefficient is the `laneB` draw. -/
theorem challenge_laneB (ctx : EvalContext F128) :
    ChallengeId.value ctx (.routerShort .laneB) = ctx.laneB := rfl

/-- The derived `controlOne` value is `RouterShortDerived.value` at `controlOne`. -/
theorem derived_controlOne (ctx : EvalContext F128) :
    DerivedId.value ctx (.routerShort .controlOne) = RouterShortDerived.value ctx .controlOne :=
  rfl

/-- The derived route weight of router `r` is the route weight of its lane. -/
theorem derived_routeWeight (ctx : EvalContext F128) (r : Router) :
    DerivedId.value ctx (.routerShort (.routeWeight r)) = ctx.routeWeight r.toLane := by
  cases r <;> rfl

/-- The member's input expression: $c_A \cdot az + c_B \cdot bz + cz + \mathrm{ControlOne}$. -/
theorem ev_input (adm : Admitted) {logT : Nat} (ctx : EvalContext F128) (i : In logT) :
    ev ctx member.input (resolve adm i) =
      ctx.laneA * i.values.az + ctx.laneB * i.values.bz + i.values.cz +
        RouterShortDerived.value ctx .controlOne := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.routerShortMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, challenge_laneA, challenge_laneB,
    derived_controlOne, resolve]
  ring

/-- The member's output expression: $\sum_r W_r \cdot \mathrm{fold}_r$. -/
theorem ev_output (ctx : EvalContext F128) (o : Out) :
    ev ctx member.output o.openings =
      ctx.routeWeight Router.variant.toLane * foldOf o.folds .variant +
        ctx.routeWeight Router.shift.toLane * foldOf o.folds .shift +
        ctx.routeWeight Router.memory.toLane * foldOf o.folds .memory +
        ctx.routeWeight Router.compare.toLane * foldOf o.folds .compare +
        ctx.routeWeight Router.branch.toLane * foldOf o.folds .branch := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.routerShortMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, derived_routeWeight, Out.openings]
  ring

/-- The openings whose points the member derives: the five folds. -/
theorem pointIds_member :
    pointIds member = [foldId .variant, foldId .shift, foldId .memory, foldId .compare,
      foldId .branch] := rfl

/-- `Stages.theta` is `Encoding.theta`. -/
theorem theta_eq : theta = Encoding.theta :=
  congrArg ofBitVec (by decide)

/-- Under `InputAgrees`, `rowPoint` is $\rho_1$. -/
theorem rowPoint_eq {adm : Admitted} {ctx : EvalContext F128} {logT : Nat} {i : In logT}
    (hin : InputAgrees adm ctx i) : rowPoint i = Array.ofFn ctx.ρ₁ := by
  unfold rowPoint
  refine congrArg Array.ofFn (funext fun k => ?_)
  have h := congrArg (fun l : List F128 => l[k.val]?) hin
  simp only [List.getElem?_append_left (by simp : k.val < (List.ofFn ctx.ρ₁).length),
    List.getElem?_ofFn, Vector.getElem?_toList] at h
  simpa [Vector.getElem?_eq_getElem (by omega : k.val < 6 + logT)] using h.symm

/-- The stage's input claim is the member's input expression. -/
theorem inputClaim_eq {adm : Admitted} {ctx : EvalContext F128} {logT : Nat} {i : In logT}
    {c : Draws} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c) :
    inputClaim c.laneA c.laneB (rowPoint i) i.values = ev ctx member.input (resolve adm i) := by
  have h4 : thetaPow 4 = ctx.θ ^ 4 := by
    rw [hctx.θ, theta_eq]
    exact Encoding.ofBitVec_theta_pow ⟨4, by decide⟩
  rw [ev_input, inputClaim, rowPoint_eq hin, ← hctx.laneA, ← hctx.laneB,
    Weights.controlOne_eq ctx h4]

/-- The points of the route weights: $\theta = X$, $x$, $\rho_1$ and the lane coefficients, every
other field empty. Only the proofs use it. -/
def points (x ρ₁ : Array F128) (laneA laneB : F128) : Exec.Points F128 where
  θ := Encoding.theta
  τ := #[]
  ρ₁ := ρ₁
  r₁ := #[]
  x := x
  r₃ := #[]
  τOut := #[]
  aRam := #[]
  r₄ := #[]
  r₅ := #[]
  aBc := #[]
  r₆ := #[]
  laneA := laneA
  laneB := laneB
  γRead := fun _ => 0
  γProtect := 0
  γRamVal := fun _ => 0
  γBc := fun _ => 0
  γRamRa := fun _ => 0
  δ := fun _ => 0
  μ := #[]

/-- Under the agreements, the stage's route weight of every router is the spec's. -/
theorem routeWeight_eq {adm : Admitted} {ctx : EvalContext F128} {logT : Nat} {i : In logT}
    {c : Draws} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c) (r : Router) :
    routeWeight adm (Weights.tables c.rounds.toArray (rowPoint i) c.laneA c.laneB thetaPow)
        c.rounds.toArray r = ctx.routeWeight r.toLane := by
  have hx : c.rounds.toArray = Array.ofFn ctx.x := by
    rw [← List.toArray_ofFn, hctx.point, Vector.toArray_toList]
  have hr : Exec.RoutesAre (Protocol.Routes.canonical ⟨adm.widths, adm.lowestAddress.toNat⟩)
      ctx := by
    rw [Exec.RoutesAre, hctx.pub.widths, hctx.pub.lowestAddress, UInt64.toNat_toBitVec]
  have h := Weights.routeWeights_eq (points c.rounds.toArray (rowPoint i) c.laneA c.laneB) rfl
    adm.widths adm.lowestAddress.toNat r
  refine h.trans (Weights.routeWeight_points (routes := Protocol.Routes.canonical _) hx
    (rowPoint_eq hin) hctx.laneA.symm hctx.laneB.symm ?_ hr r)
  rw [hctx.θ, theta_eq]
  rfl

/-- **The stage theorem.** If `run` accepts on the replay of `cs`, then at the drawn challenges
the round claims form a chain from β times the member's input expression to β times its output
expression at the wire folds; the member spans the batch, so the scale is the empty product; the
member has no alias; fold `r` opens at `foldPoint` of the round point; and the stage hands on no
carried value. With one member the sums of the general statement have one term. -/
theorem run_sound (adm : Admitted) (i : In adm.logT) (m : Msg) (ctx : EvalContext F128)
    {c : Draws} {o : Out} {cs rest : List F128}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims i m c) m.rounds c.rounds ∧
    claims i m c 0 = c.β * ev ctx member.input (resolve adm i) ∧
    claims i m c (Fin.last _) = c.β *
        (∏ j ∈ Finset.univ.filter (fun j : Fin rounds17 => ¬ inWindow member j),
          (1 + c.rounds[j])) *
        ev ctx member.output o.openings ∧
    (∀ p ∈ member.aliases, o.openings p.1 = o.openings p.2) ∧
    (∀ q ∈ pointIds member, o.point q = pointMap q (slice member c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨⟨cs₁, cs₂, hr⟩, hv, hp⟩ := run_replay h
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, ?_, trivial⟩
  · rw [claims, claimChain_zero, inputClaim_eq hin hctx]
  · rw [filter_not_inWindow member_offset member_rounds, claims, rounds_claimChain hr,
      Finset.prod_empty, ev_output, hv]
    simp only [expected, routeWeight_eq hin hctx]
    ring
  · intro p hp
    simp [member, Batches.MemberSpec.place, Batches.routerShortMember] at hp
  · intro q hq
    rw [pointIds_member] at hq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl | rfl | rfl | rfl <;>
      simp only [Out.point, foldId, pointMap, slice_whole _ member_offset member_rounds, hp]

end BinaryJoltQed.Verifier.Stages.Router.Slots
