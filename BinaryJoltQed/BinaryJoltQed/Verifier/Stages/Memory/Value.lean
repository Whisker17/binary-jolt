import BinaryJoltQed.Exec.DerivedFolds
import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Verifier.Stages.Batch
import BinaryJoltQed.Verifier.Stages.Memory.Words

/-!
# The `memory/value` stage

Batch `memory.value`: two members of $t$ rounds of degree 4, `RegistersValEvaluation` then
`RamValEvaluation`, both at offset 0, which reduce the value claims of `memory.read` to the
write address, store flag and increment of the registers and the RAM address of each cycle at the
cycle point $r_5$. Rust paths are under `crates/binary-jolt-verifier/src/` unless they say
otherwise; the stage is `stages/memory/value/verify.rs::verify_stream` and the
relations are `stages/memory/value/val_evaluation.rs::RegistersValEvaluation` and
`stages/memory/value/val_evaluation.rs::RamValEvaluation`.
See `docs/executable-layer/verifier.md`.

**Message.** `Msg logT` is the typed message: the $t$ compressed rounds of degree 4, their nonces
and the four wire values `rd_wa`, `store`, `inc`, `ram_ra` (`ValEvaluationValues`). This file
reads no bytes; the test reads Rust's proof bytes with readers of its own.

**Program.** `run` follows `verify_stream` and the batch driver it runs through
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream`
(`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::begin` and
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`):
1. draw $\gamma_v$, then $\gamma_f$, the RAM member's challenges
   (`stages/memory/value/mod.rs::MemoryValueBatchSumchecks::draw_ordered_challenges`); the
   registers member draws nothing and uses $\mathrm{val} = 1$, $\mathrm{final} = 0$, the branch of
   its override without a final value
   (`stages/memory/value/val_evaluation.rs::RegistersValEvaluation::draw_challenges`);
2. draw $\beta_R$, then $\beta_M$, before reading any round. Rust reads and checks each round and its nonce only when the round runs
   (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`,
   `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`,
   `crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`), because
   `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` passes `begin` no round evidence. The input claims $\mathrm{in}_R = \mathrm{RegistersVal}$ and
   $\mathrm{in}_M = \gamma_v (\mathrm{RamVal} + \iota) + \gamma_f (\mathrm{RamFinal} + \iota)$,
   with $\iota$ the input evaluation `memory/read` hands on plus the image evaluation
   `ramInitialImage`, are derived, so the stage absorbs neither
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`);
3. run the $t$ compressed rounds from $\beta_R \mathrm{in}_R + \beta_M \mathrm{in}_M$
   (`Sumcheck.rounds`);
4. compare the reduced claim with $\beta_R \mathrm{out}_R + \beta_M \mathrm{out}_M$
   (`expected`), where, with $\ell = \mathrm{lt}(r_5, r_4)$,
   $\mathrm{out}_R = \ell \cdot \mathrm{RdWa} \cdot \mathrm{Inc} + \ell \cdot \mathrm{RdWa} \cdot
   \mathrm{Store} \cdot \mathrm{Inc}$ and
   $\mathrm{out}_M = \gamma_v \ell \cdot \mathrm{RamRa} \cdot \mathrm{Store} \cdot \mathrm{Inc} +
   \gamma_f \mathrm{RamRa} \cdot \mathrm{Store} \cdot \mathrm{Inc} + \gamma_v w \cdot
   \mathrm{eq}(r_4, r_5) \cdot \mathrm{Store} \cdot \mathrm{Inc}$, with $w$ the protection weight
   `memory/read` hands on (`stages/memory/value/verify.rs::from_upstream_with_evaluators`, which
   applies it on every proof,
   `crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_protection`).
   Both members span the batch,
   so both scales are 1. A mismatch is `TerminalMismatch { batch: "memory.value" }`, here
   `outputMismatch 5`;
5. absorb the four wire values, one message each (`stages/mod.rs::append_output_values`).

**Theorem.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for the two
members `memberR` and `memberM`, the members of `Batches.memoryValue` (`members_memoryValue`).
The RAM member's `store` and `inc` alias the registers member's, and `Out.openings` reads both
from the one wire value, so the alias clause holds by definition. `image_opening` shows that the
image value `resolve` supplies is the spec's `ramInitialImage` opening at $(a_{\rm ram}, p)$, and
`point_pointOf` that the six output points are the spec's `pointOf`.

**Differences from Rust.** Rust reads the input evaluation that `memory.read` recorded and
evaluates the image with `evaluate_words`; here the input evaluation is a field of `In`, which
`InputAgrees` binds to the spec's, and `ramInitialImage` folds over the admitted image. The
dimension checks of `from_upstream_with_evaluators`, the round widths that `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window` checks as each round runs and the
alias check of `validate_aliases` are type or definition facts here. Rust evaluates $\ell$ in
each member; here `expected` evaluates it once.
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.Value

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Grinding BinaryJoltQed.Verifier.Sumcheck

/-! ## Wire types -/

/-- The four wire values, in wire order: the registers member's write address, store flag and
increment, then the RAM member's address. Rust declares `ValEvaluationValues` in
`crates/binary-jolt-verifier/src/proof.rs::ValEvaluationValues` and reads the values in
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream`. -/
structure Values where
  /-- `rd_wa` at $(a_{\rm reg}, r_5)$. -/
  rdWa : F128
  /-- `store` at $r_5$. -/
  store : F128
  /-- `inc` at $(p, r_5)$. -/
  inc : F128
  /-- `ram_ra` at $(a_{\rm ram}, r_5)$. -/
  ramRa : F128

/-- The values in wire order, the order `run` absorbs them: four list cells. -/
def Values.toList (v : Values) : List F128 := [v.rdWa, v.store, v.inc, v.ramRa]

/-- The values from four field elements in wire order: four reads. -/
def Values.ofVector (v : Vector F128 4) : Values := ⟨v[0], v[1], v[2], v[3]⟩

/-- The stage's message (`BatchProof<ValEvaluationValues>`). -/
structure Msg (logT : Nat) where
  /-- The $t$ compressed rounds of degree 4. -/
  rounds : Vector (CompressedRound 4) logT
  /-- The round nonces. -/
  nonces : NonceSchedule logT 4
  /-- The wire values. -/
  values : Values

/-! ## The program -/

/-- The stage's input, which `memory/read` hands on: its three value claims, the input
evaluation at $(a_{\rm ram}, p)$, the protection weight and the points $a_{\rm ram}$, $p$ and
$r_4$. -/
structure In (a logT : Nat) where
  /-- `registers_val` of `RegistersReadChecking`. -/
  registersVal : F128
  /-- `ram_val` of `RamReadChecking`. -/
  ramVal : F128
  /-- `ram_final` of `RamOutputCheck`. -/
  ramFinal : F128
  /-- The input words' evaluation at $(a_{\rm ram}, p)$. -/
  ramInitialInput : F128
  /-- The protection weight $\gamma\,C(a_{\rm ram})$ of `memory/read`. -/
  protectionWeight : F128
  /-- The RAM address point $a_{\rm ram}$. -/
  aRam : Vector F128 a
  /-- The bit point $p$. -/
  p : Vector F128 6
  /-- The cycle point $r_4$. -/
  r₄ : Vector F128 logT

/-- The stage's draws. -/
structure Draws (logT : Nat) where
  /-- $\gamma_v$. -/
  γv : F128
  /-- $\gamma_f$. -/
  γf : F128
  /-- The registers member's batching coefficient. -/
  βR : F128
  /-- The RAM member's batching coefficient. -/
  βM : F128
  /-- The round challenges, the point $r_5$. -/
  rounds : Vector F128 logT

/-- The stage's output (`stages/memory/value/verify.rs::Output`): the wire values and the points
they open at. -/
structure Out (a logT : Nat) where
  /-- The wire values. -/
  values : Values
  /-- $a_{\rm ram}$. -/
  aRam : Vector F128 a
  /-- $p$. -/
  p : Vector F128 6
  /-- $r_5$, the round challenges. -/
  r₅ : Vector F128 logT

/-- The image evaluation at $(a_{\rm ram}, p)$, following
`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::evaluate`.
For $n_I$ image words it costs $O(2^{\lceil a/2\rceil}+n_I)$ field operations and
$O(2^{\lceil a/2\rceil}+2048)$ extra space for the address and lift tables. -/
def ramInitialImage (adm : Admitted) {a logT : Nat} (i : In a logT) : F128 :=
  (WordEvaluation.new i.aRam.toArray i.p.toArray).image adm.program.image

/-- The RAM member's input claim
$\gamma_v (\mathrm{RamVal} + \iota) + \gamma_f (\mathrm{RamFinal} + \iota)$ with
$\iota = \mathrm{RamInitialInput} + \mathrm{RamInitialImage}$, from the image evaluation `img`: two products
and four additions. -/
def ramInput {a logT : Nat} (i : In a logT) (img γv γf : F128) : F128 :=
  let ι := i.ramInitialInput + img
  γv * (i.ramVal + ι) + γf * (i.ramFinal + ι)

/-- The expected final claim $\beta_R \mathrm{out}_R + \beta_M \mathrm{out}_M$, with
$\ell = \mathrm{lt}(r_5, r_4)$ by two vector-to-list conversions and one `Exec.ltFast` pass, $O(t)$,
$\mathrm{eq}(r_4, r_5)$ by one `Exec.eqPts` pass, $O(t)$, then eighteen products and four
additions. -/
def expected {logT : Nat} (γv γf βR βM pw : F128) (r₅ r₄ : Vector F128 logT) (v : Values) :
    F128 :=
  let ℓ := Exec.ltFast r₅.toList r₄.toList
  βR * (ℓ * v.rdWa * v.inc + ℓ * v.rdWa * v.store * v.inc) +
    βM * (γv * ℓ * v.ramRa * v.store * v.inc + γf * v.ramRa * v.store * v.inc +
      γv * pw * Exec.eqPts r₄.toArray r₅.toArray * v.store * v.inc)

/-- The stage program: four draws, one `ramInitialImage`, a constant number of
field operations for the input claims and the starting claim, the $t$ rounds of
`Sumcheck.rounds` (each a 64-byte absorb, a nonce check and a draw; the driver walks the rounds
once, so $O(t)$ in all), one `expected` and one comparison, and four 16-byte absorbs. In all,
$O(t + 2^{\lceil a/2\rceil} + n_I)$ field operations and $O(t)$ permutations for $n_I$ image
words. -/
def run (adm : Admitted) (i : In adm.logKRam adm.logT) (m : Msg adm.logT) :
    FS StageError (Draws adm.logT × Out adm.logKRam adm.logT) := do
  let image := ramInitialImage adm i
  let γv ← challenge
  let γf ← challenge
  let inR := i.registersVal
  let inM := ramInput i image γv γf
  let βR ← challenge
  let βM ← challenge
  let (c, r₅) ← rounds adm.logT 4 (βR * inR + βM * inM) m.rounds m.nonces
  unless c = expected γv γf βR βM i.protectionWeight r₅ i.r₄ m.values do
    failWith (.outputMismatch 5)
  absorbValues m.values.toList
  pure (⟨γv, γf, βR, βM, r₅⟩, ⟨m.values, i.aRam, i.p, r₅⟩)

/-! ## The stage theorem -/

/-- The registers member, placed in the batch: one `place` of a fixed member, constant cost. -/
def memberR (logT : Nat) : Member :=
  (Batches.registersValEvaluationMember logT).place (Batches.memoryValue logT).rounds

/-- The RAM member, placed in the batch: one `place` of a fixed member, constant cost. -/
def memberM (logT : Nat) : Member :=
  (Batches.ramValEvaluationMember logT).place (Batches.memoryValue logT).rounds

/-- `memberR` and `memberM` are the members of batch `memory.value`, in order. -/
theorem members_memoryValue (logT : Nat) :
    (Batches.memoryValue logT).members = [memberR logT, memberM logT] := rfl

/-- The registers member starts at round 0. -/
theorem memberR_offset (logT : Nat) : (memberR logT).offset = 0 := by
  simp [memberR, Batches.MemberSpec.place, Batches.registersValEvaluationMember,
    (Batches.rounds_memoryValue logT).1]

/-- The RAM member starts at round 0. -/
theorem memberM_offset (logT : Nat) : (memberM logT).offset = 0 := by
  simp [memberM, Batches.MemberSpec.place, Batches.ramValEvaluationMember,
    (Batches.rounds_memoryValue logT).1]

/-- The registers member has $t$ rounds. -/
theorem memberR_rounds (logT : Nat) : (memberR logT).rounds = logT := rfl

/-- The RAM member has $t$ rounds. -/
theorem memberM_rounds (logT : Nat) : (memberM logT).rounds = logT := rfl

/-- The opening values of an output: each wire value at its opening, the RAM member's `store` and
`inc` at the registers member's values, zero elsewhere. One match and one read. -/
def Out.openings {a logT : Nat} (o : Out a logT) : OpeningId → F128
  | ⟨.virtual .rdWa, .registersValEvaluation⟩ => o.values.rdWa
  | ⟨.virtual .store, .registersValEvaluation⟩ => o.values.store
  | ⟨.committed .inc, .registersValEvaluation⟩ => o.values.inc
  | ⟨.virtual .ramRa, .ramValEvaluation⟩ => o.values.ramRa
  | ⟨.virtual .store, .ramValEvaluation⟩ => o.values.store
  | ⟨.committed .inc, .ramValEvaluation⟩ => o.values.inc
  | _ => 0

/-- The point map of both members: `rd_wa` at $(a_{\rm reg}, s)$, `ram_ra` at
$(a_{\rm ram}, s)$, `store` at $s$ and `inc` at $(p, s)$, for the member's slice $s$ of the batch
point (`RegistersValEvaluation::derive_opening_points`,
`RamValEvaluation::derive_opening_points`); every other opening at the empty point. The register
point $a_{\rm reg}$ is the last five coordinates of $a_{\rm ram}$ (`EvalContext.aReg`). One
match and at most one concatenation, after a five-coordinate extraction for `rd_wa`; $O(a + t)$. -/
def pointMap {k : Nat} (aRam p : Array F128) : OpeningId → Vector F128 k → Array F128
  | ⟨.virtual .rdWa, .registersValEvaluation⟩, s => aRam.extract (aRam.size - 5) aRam.size ++ s.toArray
  | ⟨.virtual .ramRa, .ramValEvaluation⟩, s => aRam ++ s.toArray
  | ⟨.virtual .store, .registersValEvaluation⟩, s => s.toArray
  | ⟨.virtual .store, .ramValEvaluation⟩, s => s.toArray
  | ⟨.committed .inc, .registersValEvaluation⟩, s => p ++ s.toArray
  | ⟨.committed .inc, .ramValEvaluation⟩, s => p ++ s.toArray
  | _, _ => #[]

/-- The opening point of an output: one `pointMap` at $r_5$. -/
def Out.point {a logT : Nat} (o : Out a logT) (q : OpeningId) : Array F128 :=
  pointMap o.aRam.toArray o.p.toArray q o.r₅

/-- The input opening map: the three value claims of `memory.read` and the image evaluation,
zero elsewhere. One match, and one `ramInitialImage` at the image key. -/
def resolve (adm : Admitted) {a logT : Nat} (i : In a logT) : OpeningId → F128
  | ⟨.virtual .registersVal, .registersReadChecking⟩ => i.registersVal
  | ⟨.virtual .ramVal, .ramReadChecking⟩ => i.ramVal
  | ⟨.virtual .ramFinal, .ramOutputCheck⟩ => i.ramFinal
  | ⟨.virtual .ramInitialImage, .imageInitEval⟩ => ramInitialImage adm i
  | _ => 0

/-- `S.InputAgrees`: the points of the input are $a_{\rm ram}$, $p$ and $r_4$ of `ctx`, and its
input evaluation and protection weight are the spec's. -/
structure InputAgrees (ctx : EvalContext F128) {a logT : Nat} (i : In a logT) : Prop where
  /-- $a_{\rm ram}$. -/
  aRam : List.ofFn ctx.aRam = i.aRam.toList
  /-- $p$. -/
  p : List.ofFn ctx.p = i.p.toList
  /-- $r_4$. -/
  r₄ : List.ofFn ctx.r₄ = i.r₄.toList
  /-- The input evaluation. -/
  ramInitialInput : i.ramInitialInput = RamValEvaluationDerived.value ctx .ramInitialInput
  /-- The protection weight. -/
  protectionWeight : i.protectionWeight = RamValEvaluationDerived.value ctx .protectionWeight

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, the RAM member's coefficients are
the draws, and $r_5$ is the round point. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) {logT : Nat} (c : Draws logT) :
    Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\gamma_v$. -/
  γv : ctx.γRamVal .val = c.γv
  /-- $\gamma_f$. -/
  γf : ctx.γRamVal .final = c.γf
  /-- $r_5$ is the round point. -/
  point : List.ofFn ctx.r₅ = c.rounds.toList

/-- `S.CarriedOut.Agrees`: the values are wire values and `Agrees` binds $r_5$. -/
def CarriedOut.Agrees {a logT : Nat} (_ctx : EvalContext F128) (_o : Out a logT) : Prop := True

/-- The round claims of an accepting run, from $\beta_R \mathrm{in}_R + \beta_M \mathrm{in}_M$:
one `ramInitialImage`, a constant number of field operations and one `claimChain` over the $t$
rounds. Only the proofs use it. -/
def claims (adm : Admitted) {a logT : Nat} (i : In a logT) (m : Msg logT) (c : Draws logT) :
    Fin (logT + 1) → F128 :=
  claimChain (c.βR * i.registersVal + c.βM * ramInput i (ramInitialImage adm i) c.γv c.γf) m.rounds
    c.rounds

/-- What an accepting replay of `run` gives: the rounds accept from the starting claim at the
drawn challenges with the expected final claim, and the output holds the message's values at the
input's points and the round point. -/
theorem run_replay {adm : Admitted} {i : In adm.logKRam adm.logT} {m : Msg adm.logT}
    {c : Draws adm.logT} {o : Out adm.logKRam adm.logT} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    (∃ cs₁ cs₂, (rounds (ε := StageError) adm.logT 4
        (c.βR * i.registersVal + c.βM * ramInput i (ramInitialImage adm i) c.γv c.γf) m.rounds
        m.nonces).runReplay cs₁ =
          .ok ((expected c.γv c.γf c.βR c.βM i.protectionWeight c.rounds i.r₄ m.values,
            c.rounds), cs₂)) ∧
      o = ⟨m.values, i.aRam, i.p, c.rounds⟩ := by
  unfold run at h
  obtain ⟨γv, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨γf, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨βR, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨βM, cs₄, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨c', xs⟩, cs₅, hr, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    exact ⟨⟨cs₄, cs₅, he ▸ hr⟩, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

/-! ## The spec side -/

/-- The registers `val` coefficient is 1. -/
theorem challenge_regVal (ctx : EvalContext F128) :
    ChallengeId.value ctx (.registersValEvaluation .val) = 1 := rfl

/-- The registers `final` coefficient is 0. -/
theorem challenge_regFinal (ctx : EvalContext F128) :
    ChallengeId.value ctx (.registersValEvaluation .final) = 0 := rfl

/-- Each RAM value coefficient is its `γRamVal` draw. -/
theorem challenge_ramVal (ctx : EvalContext F128) (c : RamValChallenge) :
    ChallengeId.value ctx (.ramValEvaluation c) = ctx.γRamVal c := by
  cases c <;> rfl

/-- Each registers derived value is `ValEvaluationDerived.value`. -/
theorem derived_reg (ctx : EvalContext F128) (d : ValEvaluationDerived) :
    DerivedId.value ctx (.registersValEvaluation d) = ValEvaluationDerived.value ctx d := by
  cases d <;> rfl

/-- Each RAM derived value is `RamValEvaluationDerived.value`. -/
theorem derived_ram (ctx : EvalContext F128) (d : RamValEvaluationDerived) :
    DerivedId.value ctx (.ramValEvaluation d) = RamValEvaluationDerived.value ctx d := by
  cases d <;> rfl

/-- The registers member's input expression: $\mathrm{RegistersVal}$. -/
theorem ev_inputR (adm : Admitted) {a logT : Nat} (ctx : EvalContext F128) (i : In a logT) :
    ev ctx (memberR logT).input (resolve adm i) = i.registersVal := by
  simp only [ev, Batches.MemberSpec.place, Batches.expr, Batches.virt, Batches.comm, Expr.eval,
    Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons,
    List.prod_nil, Source.eval, Nat.cast_one, memberR, Batches.registersValEvaluationMember,
    challenge_regVal, challenge_regFinal, derived_reg, ValEvaluationDerived.value, resolve]
  ring

/-- The RAM member's input expression:
$\gamma_v (\mathrm{RamVal} + \mathrm{RamInitialInput} + I) + \gamma_f (\mathrm{RamFinal} +
\mathrm{RamInitialInput} + I)$, with $I$ the image value of `resolve`. -/
theorem ev_inputM (adm : Admitted) {a logT : Nat} (ctx : EvalContext F128) (i : In a logT) :
    ev ctx (memberM logT).input (resolve adm i) =
      ctx.γRamVal .val * (i.ramVal + RamValEvaluationDerived.value ctx .ramInitialInput +
          ramInitialImage adm i) +
        ctx.γRamVal .final * (i.ramFinal + RamValEvaluationDerived.value ctx .ramInitialInput +
          ramInitialImage adm i) := by
  simp only [ev, Batches.MemberSpec.place, Batches.expr, Batches.virt, Batches.comm, Expr.eval,
    Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons,
    List.prod_nil, Source.eval, Nat.cast_one, memberM, Batches.ramValEvaluationMember,
    challenge_ramVal, derived_ram, resolve]
  ring

/-- The registers member's output expression:
$\ell \cdot \mathrm{RdWa} \cdot \mathrm{Inc} + \ell \cdot \mathrm{RdWa} \cdot \mathrm{Store}
\cdot \mathrm{Inc}$. -/
theorem ev_outputR {a logT : Nat} (ctx : EvalContext F128) (o : Out a logT) :
    ev ctx (memberR logT).output o.openings =
      Protocol.lt ctx.r₅ ctx.r₄ * o.values.rdWa * o.values.inc +
        Protocol.lt ctx.r₅ ctx.r₄ * o.values.rdWa * o.values.store * o.values.inc := by
  simp only [ev, Batches.MemberSpec.place, Batches.expr, Batches.virt, Batches.comm, Expr.eval,
    Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons,
    List.prod_nil, Source.eval, Nat.cast_one, memberR, Batches.registersValEvaluationMember,
    challenge_regVal, challenge_regFinal, derived_reg, ValEvaluationDerived.value, Out.openings]
  ring

/-- The RAM member's output expression:
$\gamma_v \ell \cdot \mathrm{RamRa} \cdot \mathrm{Store} \cdot \mathrm{Inc} +
\gamma_f \mathrm{RamRa} \cdot \mathrm{Store} \cdot \mathrm{Inc} + \gamma_v w \cdot
\mathrm{eq}(r_4, r_5) \cdot \mathrm{Store} \cdot \mathrm{Inc}$, with $w$ the spec's protection
weight. -/
theorem ev_outputM {a logT : Nat} (ctx : EvalContext F128) (o : Out a logT) :
    ev ctx (memberM logT).output o.openings =
      ctx.γRamVal .val * Protocol.lt ctx.r₅ ctx.r₄ * o.values.ramRa * o.values.store *
          o.values.inc +
        ctx.γRamVal .final * o.values.ramRa * o.values.store * o.values.inc +
        ctx.γRamVal .val * RamValEvaluationDerived.value ctx .protectionWeight *
          Protocol.eq ctx.r₄ ctx.r₅ * o.values.store * o.values.inc := by
  simp only [ev, Batches.MemberSpec.place, Batches.expr, Batches.virt, Batches.comm, Expr.eval,
    Term.eval, List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, memberM,
    Batches.ramValEvaluationMember, challenge_ramVal, derived_ram, RamValEvaluationDerived.value,
    Out.openings]
  ring

/-- The `ofFn` vector of a list equation. -/
theorem toArray_eq_ofFn {n k : Nat} {f : Fin n → F128} {v : Vector F128 k}
    (h : List.ofFn f = v.toList) : v.toArray = Array.ofFn f := by
  rw [← List.toArray_ofFn, h, Vector.toArray_toList]

/-- **The image opening.** Under the agreements, the image value that `resolve` supplies is the
spec's `ramInitialImage` opening at $(a_{\rm ram}, p)$. -/
theorem image_opening (adm : Admitted) (ctx : EvalContext F128) {a logT : Nat} (i : In a logT)
    (hin : InputAgrees ctx i) (hpub : ctx.PublicAgrees adm)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → F128) :
    Exec.specOpening (VirtualPolynomial.table ctx B .ramInitialImage)
        (Array.ofFn ctx.aRam ++ Array.ofFn ctx.p) =
      some (resolve adm i ⟨.virtual .ramInitialImage, .imageInitEval⟩) := by
  rw [imageEval_wordsEval adm ctx hpub B]
  simp only [resolve, ramInitialImage, toArray_eq_ofFn hin.aRam, toArray_eq_ofFn hin.p,
    WordEvaluation.image_eq_wordsEval, Admitted.imageWords]

/-- The register point: the last five coordinates of $a_{\rm ram}$ are `EvalContext.aReg`. -/
theorem aReg_extract (ctx : EvalContext F128) {a : Nat} (v : Vector F128 a) (h5 : 5 ≤ a)
    (h : List.ofFn ctx.aRam = v.toList) :
    v.toArray.extract (v.toArray.size - 5) v.toArray.size = Array.ofFn ctx.aReg := by
  have hn : Tables.logKRam ctx.widths = a := by
    simpa using congrArg List.length h
  have hv := toArray_eq_ofFn h
  rw [hv]
  apply Array.ext
  · simp; omega
  · intro j h₁ h₂
    simp only [Array.size_ofFn] at h₂
    simp only [Array.getElem_extract, Array.getElem_ofFn, Array.size_ofFn, EvalContext.aReg,
      EvalContext.slice, EvalContext.coord]
    simp only [show Tables.logKRam ctx.widths - 5 + j < Tables.logKRam ctx.widths by omega,
      ↓reduceDIte]

/-- The six opening points of the output are the spec's `pointOf` at the context, when the
context's $a_{\rm ram}$, $p$ and $r_5$ are the output's. -/
theorem point_pointOf (ctx : EvalContext F128) {a logT : Nat} (o : Out a logT) (h5 : 5 ≤ a)
    (ha : List.ofFn ctx.aRam = o.aRam.toList) (hp : List.ofFn ctx.p = o.p.toList)
    (hr : List.ofFn ctx.r₅ = o.r₅.toList) :
    ∀ q ∈ pointIds (memberR logT) ++ pointIds (memberM logT), Exec.pointOf ctx q = some (o.point q) := by
  have key : ∀ q ∈ [⟨.virtual .rdWa, .registersValEvaluation⟩,
      ⟨.virtual .store, .registersValEvaluation⟩, ⟨.committed .inc, .registersValEvaluation⟩,
      ⟨.virtual .ramRa, .ramValEvaluation⟩, ⟨.virtual .store, .ramValEvaluation⟩,
      ⟨.committed .inc, .ramValEvaluation⟩], Exec.pointOf ctx q = some (o.point q) := by
    intro q hq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl | rfl | rfl | rfl | rfl <;>
      simp only [Exec.pointOf, Out.point, pointMap, Exec.twoPart, toArray_eq_ofFn ha,
        toArray_eq_ofFn hp, toArray_eq_ofFn hr, ← aReg_extract ctx o.aRam h5 ha]
  intro q hq
  apply key
  simp only [pointIds, memberR, memberM, Batches.MemberSpec.place,
    Batches.registersValEvaluationMember, Batches.ramValEvaluationMember, Batches.expr,
    Batches.virt, Batches.comm, Batches.aliasOf, Expr.openings] at hq
  simp [Source.opening?] at hq
  simp only [List.mem_cons, List.not_mem_nil, or_false]
  aesop

/-- **The stage theorem.** If `run` accepts on the replay of `cs`, then at the drawn challenges
the round claims form a chain from $\beta_R$ and $\beta_M$ times the members' input expressions
to $\beta_R$ and $\beta_M$ times their output expressions at the wire values; both members span
the batch, so both scales are the empty product; the RAM member's aliases hold; every output and
alias opening opens at `pointMap` of the member's slice of the round point; and the stage hands
on no carried value. -/
theorem run_sound (adm : Admitted) (i : In adm.logKRam adm.logT) (m : Msg adm.logT)
    (ctx : EvalContext F128) {c : Draws adm.logT} {o : Out adm.logKRam adm.logT}
    {cs rest : List F128} (hin : InputAgrees ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims adm i m c) m.rounds c.rounds ∧
    claims adm i m c 0 = c.βR * ev ctx (memberR adm.logT).input (resolve adm i) +
      c.βM * ev ctx (memberM adm.logT).input (resolve adm i) ∧
    claims adm i m c (Fin.last _) =
      c.βR * (∏ j ∈ Finset.univ.filter (fun j : Fin adm.logT => ¬ inWindow (memberR adm.logT) j),
          (1 + c.rounds[j])) * ev ctx (memberR adm.logT).output o.openings +
        c.βM * (∏ j ∈ Finset.univ.filter
            (fun j : Fin adm.logT => ¬ inWindow (memberM adm.logT) j), (1 + c.rounds[j])) *
          ev ctx (memberM adm.logT).output o.openings ∧
    (∀ p ∈ (memberR adm.logT).aliases ++ (memberM adm.logT).aliases,
      o.openings p.1 = o.openings p.2) ∧
    (∀ q ∈ pointIds (memberR adm.logT),
      o.point q = pointMap i.aRam.toArray i.p.toArray q (slice (memberR adm.logT) c.rounds)) ∧
    (∀ q ∈ pointIds (memberM adm.logT),
      o.point q = pointMap i.aRam.toArray i.p.toArray q (slice (memberM adm.logT) c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨⟨cs₁, cs₂, hr⟩, rfl⟩ := run_replay h
  have hℓ : Exec.ltFast c.rounds.toList i.r₄.toList = Protocol.lt ctx.r₅ ctx.r₄ := by
    rw [← hctx.point, ← hin.r₄, Exec.ltFast_eq]
  have he : Exec.eqPts i.r₄.toArray c.rounds.toArray = Protocol.eq ctx.r₄ ctx.r₅ := by
    rw [toArray_eq_ofFn hin.r₄, toArray_eq_ofFn hctx.point, Exec.eqPts_ofFn]
  have hR : (slice (memberR adm.logT) c.rounds).toArray = c.rounds.toArray :=
    slice_whole _ (memberR_offset _) (memberR_rounds _)
  have hM : (slice (memberM adm.logT) c.rounds).toArray = c.rounds.toArray :=
    slice_whole _ (memberM_offset _) (memberM_rounds _)
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, ?_, ?_, trivial⟩
  · rw [claims, claimChain_zero, ev_inputR, ev_inputM, hctx.γv, hctx.γf, ← hin.ramInitialInput,
      ramInput]
    ring
  · rw [filter_not_inWindow (memberR_offset _) (memberR_rounds _),
      filter_not_inWindow (memberM_offset _) (memberM_rounds _), claims,
      rounds_claimChain hr, Finset.prod_empty, ev_outputR, ev_outputM,
      hctx.γv, hctx.γf, expected, ← hin.protectionWeight]
    simp only [hℓ, he]
    ring
  · intro p hp
    simp only [memberR, memberM, Batches.MemberSpec.place, Batches.registersValEvaluationMember,
      Batches.ramValEvaluationMember, Batches.aliasOf, List.nil_append, List.mem_cons,
      List.not_mem_nil, or_false] at hp
    rcases hp with rfl | rfl <;> rfl
  · intro q _
    have hs : slice (memberR adm.logT) c.rounds = c.rounds := Vector.toArray_inj.mp hR
    simp only [Out.point, hs]; rfl
  · intro q _
    have hs : slice (memberM adm.logT) c.rounds = c.rounds := Vector.toArray_inj.mp hM
    simp only [Out.point, hs]; rfl

end BinaryJoltQed.Verifier.Stages.Memory.Value
