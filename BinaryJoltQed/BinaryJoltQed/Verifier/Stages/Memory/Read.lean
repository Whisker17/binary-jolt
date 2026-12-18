import BinaryJoltQed.Exec.DerivedFolds
import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Verifier.Stages.Batch
import BinaryJoltQed.Verifier.Stages.Memory.Words

/-!
# The `memory/read` stage

The program of batch `memory.read` and its stage theorem: the batch reduces the four read claims
of `router.cycles` to openings of the register and RAM read-checking polynomials and of the final
RAM, at the address point $a_{\rm ram}$ and the cycle point $r_4$.

The batch has three members, all of degree 3 (`Batches.memoryRead`): `registersReadChecking`,
$5 + t$ rounds at offset $a - 5$; `ramReadChecking`, the whole $a + t$ rounds; and
`ramOutputCheck`, the first $a$ rounds, with $a = \log K_{\rm ram} \ge 5$ and $t = \log T$.
Rust paths are under `crates/binary-jolt-verifier/src/` unless they say otherwise; the stage is
`stages/memory/read/verify.rs::verify_stream`, with `from_upstream` and
`RamProtection` in the same file, and it runs the batch driver
(`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`).
See `docs/executable-layer/verifier.md`.

**Message.** `Msg` is the stage's part of the decoded proof: the $a + t$ compressed rounds of
degree 3, their nonces and the seven wire values (`Values`, the order of
`proof/values.rs::ReadCheckingValues`). A conversion from the wire bytes, outside this module,
produces it; this module reads no bytes. The `Output` nonce belongs to the vector schedule in
`In.vectors`.

**Program.** `run` follows `stages/memory/read/verify.rs::verify_stream`:
1. draw $\tau$, $a$ coordinates, at the `Output` site of the vector schedule
   (`VectorVerifier.draw`);
2. enter the zero-bit `RegisterRead` phase and draw $\gamma_1, \gamma_2, \gamma_3$, the registers
   member's challenges;
3. draw the protection coefficient $\gamma$
   (`stages/memory/read/verify.rs::RamProtection::draw`; with no port writer, `RV64I` draws no
   address point `q`);
4. read no round before the batching draws. Rust reads and checks each round and its nonce only when the round runs
   (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`,
   `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`), because
   `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` passes `begin` no round evidence. The three input
   claims, $\gamma_1 \mathrm{rs1} + \gamma_2 \mathrm{rs2} + \gamma_3 \mathrm{rdPre}$,
   `ram_read_value` and zero, are derived, so the stage absorbs none of them
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`);
5. draw the batching coefficients $\beta_R, \beta_M, \beta_O$;
6. run the $a + t$ rounds of degree 3 from $\beta_R \mathrm{in}_R + \beta_M \mathrm{ramRead}$
   (`Sumcheck.rounds`), whose challenges are $(a_{\rm ram}, r_4)$;
7. compare the reduced claim with `expected`; a mismatch is
   `TerminalMismatch { batch: "memory.read" }`
   (`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError::TerminalMismatch`,
   from `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`),
   here `outputMismatch 4`;
8. absorb the seven values in wire order.

The output carries the protection weight $\gamma\,C(a_{\rm ram})$, with $C$ the protected-word
mask of `Admitted.protectedWords` (`Exec.protectionMask`,
`stages/memory/read/verify.rs::RamProtection::output`), which `memory/value` reads. With no port
family, the RAM read member's terms do not change.

**Theorem.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for the
three members `member adm k`, the members of `Batches.memoryRead` (`members_memoryRead`). The
registers scale is $\prod_{j < a - 5}(1 + r_j)$, the RAM read scale 1 and the output check's
$\prod_{i < t}(1 + (r_4)_i)$ (`scale_registers`, `scale_ramOutput`). `expected_eq` carries the
terminal check to the spec's terms: `ioMaskEval_eq` for `IoMask` and `valIoEval_eq` for `ValIo`,
whose disjointness premise is `Admitted.outputWord_eq_zero`. The stage hands on the input part of
`ValIo` and the protection weight: `CarriedOut.Agrees` states that `Out.ramInitialInput` and
`Out.protectionWeight` are the spec's `RamValEvaluationDerived.value ctx .ramInitialInput`
(`inputEval_eq`) and `RamValEvaluationDerived.value ctx .protectionWeight`
(`Exec.protectionMask_eq`). `pointOf_eq` shows that
`Out.point` is the spec's point (`Exec.pointOf`) of every output opening.

**Differences from Rust.** Rust's point checks in `from_upstream`
(`stages/memory/read/verify.rs::from_upstream`), the geometry checks of
`stages/memory/read/mod.rs::MemoryReadBatchSumchecks::new_with_output` and
the round widths that `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window` checks as each round runs
are type facts here, or the admission facts `ExponentRange` and `Admitted.maskEnd_le`. Rust's I/O
validation (`public/io.rs::validate_output_io`) runs after the `Output` draw; on an admitted
statement it cannot fail (`Admitted.word_inMask`, `Admitted.maskStart_le_maskEnd`). Rust computes
$\mathrm{eq}(r_3, r_4)$ once per read member
(`stages/memory/read/registers_read_checking.rs::derive_output_term`,
`stages/memory/read/ram_read_checking.rs::derive_output_term`); `expected` computes it once.
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.Read

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Grinding
open BinaryJoltQed.Exec (eqPts)

/-! ## The message -/

/-- The seven wire values of the stage in wire order (`proof/values.rs::ReadCheckingValues`;
`ram_final` is present because the role has no output). -/
structure Values where
  /-- `rs1_ra`. -/
  rs1Ra : F128
  /-- `rs2_ra`. -/
  rs2Ra : F128
  /-- `rd_wa`. -/
  rdWa : F128
  /-- `registers_val`. -/
  registersVal : F128
  /-- `ram_ra`. -/
  ramRa : F128
  /-- `ram_val`. -/
  ramVal : F128
  /-- `ram_final`. -/
  ramFinal : F128

/-- The values in wire order, which is the order the stage absorbs them in: seven conses. -/
def Values.toList (v : Values) : List F128 :=
  [v.rs1Ra, v.rs2Ra, v.rdWa, v.registersVal, v.ramRa, v.ramVal, v.ramFinal]

/-- The values of seven field elements in wire order: seven reads. -/
def Values.ofVector (v : Vector F128 7) : Values := ⟨v[0], v[1], v[2], v[3], v[4], v[5], v[6]⟩

/-- The stage's message at $a$ address and $t$ cycle variables: the $a + t$ compressed rounds of
degree 3, their nonces and the values. -/
structure Msg (a logT : Nat) where
  /-- The compressed rounds, three coefficients each. -/
  rounds : Vector (CompressedRound 3) (a + logT)
  /-- The round nonces at the difficulty of degree 3. -/
  nonces : NonceSchedule (a + logT) 3
  /-- The wire values. -/
  values : Values

/-! ## The program -/

/-- The stage's input: the four read claims of `router.cycles`, the bit point
$p = x_{0:6}$ of `router.slots`, the cycle point $r_3$ of `router.cycles`, and the vector
schedule after the `F2` site. -/
structure In (logT : Nat) where
  /-- `rs1_value` of `routerCycleVariant`. -/
  rs1Value : F128
  /-- `rs2_value` of `routerCycleVariant`. -/
  rs2Value : F128
  /-- `rd_pre_value` of `routerCycleVariant`. -/
  rdPreValue : F128
  /-- `ram_read_value` of `routerCycleMemory`. -/
  ramReadValue : F128
  /-- The bit point $p$. -/
  p : Vector F128 6
  /-- The cycle point $r_3$. -/
  r₃ : Vector F128 logT
  /-- The vector schedule (`VectorChallenges`), passed from stage to stage. -/
  vectors : VectorVerifier

/-- The stage's draws. -/
structure Draws (a logT : Nat) where
  /-- $\tau$ of the output check. -/
  τ : Vector F128 a
  /-- $\gamma_1, \gamma_2, \gamma_3$ (`rs1`, `rs2`, `rd`). -/
  γ : Vector F128 3
  /-- The protection coefficient $\gamma$ of `RamProtection::draw`. -/
  γp : F128
  /-- The batching coefficients, one per member. -/
  β : Vector F128 3
  /-- The round challenges, the point $(a_{\rm ram}, r_4)$. -/
  rounds : Vector F128 (a + logT)

/-- The stage's output: the wire values, the bit point, $a_{\rm ram}$, $r_4$, the input part of
`ValIo`, the protection weight, and the vector schedule after the `RegisterRead` phase. In Rust,
`stages/memory/read/verify.rs::Output` holds the claims, points and protection weight,
`stages/memory/read/verify.rs::VerifiedRead` carries the input evaluation, and
`stages/memory/read/verify.rs::verify_stream` advances the vector verifier through
its `&mut V` argument. -/
structure Out (a logT : Nat) where
  /-- The wire values. -/
  values : Values
  /-- The bit point $p$. -/
  p : Vector F128 6
  /-- The address point $a_{\rm ram}$. -/
  aRam : Vector F128 a
  /-- The cycle point $r_4$. -/
  r₄ : Vector F128 logT
  /-- The input words' evaluation at $(a_{\rm ram}, p)$, which `memory/value` reads. -/
  ramInitialInput : F128
  /-- The protection weight $\gamma\,C(a_{\rm ram})$, which `memory/value` reads. -/
  protectionWeight : F128
  /-- The vector schedule for the next stage. -/
  vectors : VectorVerifier

/-- The first $a$ round challenges, $a_{\rm ram}$: $a$ reads. -/
def addressPart {a logT : Nat} (rs : Vector F128 (a + logT)) : Vector F128 a :=
  Vector.ofFn fun j => rs[j.val]

/-- The last $t$ round challenges, $r_4$: $t$ reads. -/
def cyclePart {a logT : Nat} (rs : Vector F128 (a + logT)) : Vector F128 logT :=
  Vector.ofFn fun j => rs[a + j.val]

/-- The registers member's input claim $\gamma_1 \mathrm{rs1} + \gamma_2 \mathrm{rs2} + \gamma_3
\mathrm{rdPre}$ (`claims/registers_read_checking.rs::RegistersReadCheckingSymbolic`, its input
expression): three products. -/
def registersClaim {logT : Nat} (γ : Vector F128 3) (i : In logT) : F128 :=
  γ[0] * i.rs1Value + γ[1] * i.rs2Value + γ[2] * i.rdPreValue

/-- The batch's initial claim $\beta_R \mathrm{in}_R + \beta_M \mathrm{ramRead}$; the output
check's claim is zero. Two products and one `registersClaim`. -/
def initialClaim {logT : Nat} (γ β : Vector F128 3) (i : In logT) : F128 :=
  β[0] * registersClaim γ i + β[1] * i.ramReadValue

/-- The admitted mask ends with no segment (`Exec.IoMemory`), the input of `Exec.ioMaskEval`,
which reads no segment: two reads. -/
def ioMemory (adm : Admitted) : Exec.IoMemory := ⟨adm.io.maskStart, adm.io.maskEnd, #[]⟩

/-- The registers scale $\prod_{j < a - 5}(1 + (a_{\rm ram})_j)$: $a$ additions and $a - 5$
products. -/
def registersScale {a : Nat} (aRam : Vector F128 a) : F128 :=
  ((List.ofFn fun j : Fin a => 1 + aRam[j]).take (a - 5)).prod

/-- The output check's scale $\prod_{i < t}(1 + (r_4)_i)$: $t$ additions and $t$ products. -/
def outputScale {logT : Nat} (r₄ : Vector F128 logT) : F128 :=
  (List.ofFn fun j : Fin logT => 1 + r₄[j]).prod

/-- The expected final claim $\beta_R s_R \mathrm{out}_R + \beta_M \mathrm{out}_M + \beta_O s_O
\mathrm{out}_O$ (`check_terminal`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
with the scales of `crates/jolt-sumcheck/src/batch.rs::BatchMember::output_scale`). With
$e = \mathrm{eq}(r_3, r_4)$ the terms are $e (\gamma_1 \mathrm{Rs1Ra} + \gamma_2 \mathrm{Rs2Ra} +
\gamma_3 \mathrm{RdWa}) \mathrm{RegistersVal}$, $e \cdot \mathrm{RamRa} \cdot \mathrm{RamVal}$ and
$\mathrm{eq}(\tau, a_{\rm ram}) \widetilde{\mathrm{IoMask}}(a_{\rm ram}) (\mathrm{RamFinal} +
\widetilde{\mathrm{ValIo}}(a_{\rm ram}, p))$
(`stages/memory/read/registers_read_checking.rs::derive_output_term`,
`stages/memory/read/ram_read_checking.rs::derive_output_term`,
`stages/memory/read/ram_output_check.rs::derive_output_term`). Given `valIo`, this costs
$O(a+t)$ field operations for the equality weights, scales, mask and final sum. -/
private def expectedAtIo {a logT : Nat} (adm : Admitted) (r₃ : Vector F128 logT)
    (τ : Vector F128 a) (γ β : Vector F128 3) (aRam : Vector F128 a) (r₄ : Vector F128 logT)
    (valIo : F128) (v : Values) : F128 :=
  let e := eqPts r₃.toArray r₄.toArray
  let mask := Exec.ioMaskEval aRam.toArray (ioMemory adm)
  β[0] * registersScale aRam * (e * (γ[0] * v.rs1Ra + γ[1] * v.rs2Ra + γ[2] * v.rdWa) *
      v.registersVal) +
    β[1] * (e * v.ramRa * v.ramVal) +
    β[2] * outputScale r₄ * (eqPts τ.toArray aRam.toArray * mask * (v.ramFinal + valIo))

/-- The expected final claim given the input evaluation. The output segment costs
$O(2^{\lceil a/2\rceil}+W)$ field operations for $W$ output words and
$O(2^{\lceil a/2\rceil}+2048)$ extra space for its tables. The claim costs another
$O(a+t)$ field operations. -/
def expected {a logT : Nat} (adm : Admitted) (p : Vector F128 6) (r₃ : Vector F128 logT)
    (τ : Vector F128 a) (γ β : Vector F128 3) (aRam : Vector F128 a) (r₄ : Vector F128 logT)
    (ramInitialInput : F128) (v : Values) : F128 :=
  let eval := WordEvaluation.new aRam.toArray p.toArray
  let outputEval := eval.segment adm.io.outputIndex adm.statement.outputs
  expectedAtIo adm r₃ τ γ β aRam r₄ (ramInitialInput + outputEval) v

/-- The stage program: the `Output` site, an eight-byte nonce absorb, its proof of work and a
draw of $a$ field elements; the three register draws; the protection draw and the three batching
draws, with no absorb between them; the $a + t$ rounds of
`Sumcheck.rounds`, each a 48-byte absorb, a nonce check and a draw; the split of the round
point, $O(a + t)$; both I/O segment evaluations, $O(2^{\lceil a/2\rceil}+W)$ field operations
for $W$ total words with $O(2^{\lceil a/2\rceil}+2048)$ extra space for the shared tables, as in
`crates/binary-jolt-verifier/src/public/io.rs::val_io_with_first_segment`; one
`protectionMask`, $O(a)$ per protected interval; one $O(a+t)$ final claim and one comparison;
and seven 16-byte absorbs. -/
def run (adm : Admitted) (i : In adm.logT) (m : Msg adm.logKRam adm.logT) :
    FS StageError (Draws adm.logKRam adm.logT × Out adm.logKRam adm.logT) := do
  let (τ, vectors) ← i.vectors.draw .grinding .output adm.logKRam
  let (γ, vectors) ← vectors.registerRead .grinding
  let γp ← challenge
  let β₀ ← challenge
  let β₁ ← challenge
  let β₂ ← challenge
  let β : Vector F128 3 := #v[β₀, β₁, β₂]
  let (c, rs) ← rounds (adm.logKRam + adm.logT) 3 (initialClaim γ β i) m.rounds m.nonces
  let aRam := addressPart rs
  let r₄ := cyclePart rs
  let eval := WordEvaluation.new aRam.toArray i.p.toArray
  let ramInitialInput := eval.segment adm.io.inputIndex adm.statement.inputs
  let outputEval := eval.segment adm.io.outputIndex adm.statement.outputs
  unless c = expectedAtIo adm i.r₃ τ γ β aRam r₄ (ramInitialInput + outputEval) m.values do
    failWith (.outputMismatch 4)
  absorbValues m.values.toList
  let pw := γp * Exec.protectionMask aRam.toArray adm.protectedWords
  pure (⟨τ, γ, γp, β, rs⟩, ⟨m.values, i.p, aRam, r₄, ramInitialInput, pw, vectors⟩)

/-! ## The members -/

/-- The member specs in batch order: one match, which returns a catalogue member of fixed
size. The RAM members' round counts sum the RAM chunk widths (`Tables.logKRam`): $O(d_r)$ for $d_r$
RAM chunks. -/
def spec (logT : Nat) (widths : Layout.ChunkWidths) : Fin 3 → Batches.MemberSpec
  | 0 => Batches.registersReadCheckingMember logT
  | 1 => Batches.ramReadCheckingMember logT widths
  | 2 => Batches.ramOutputCheckMember widths

/-- Member `k`: spec `k` placed in a batch of $a + t$ rounds. One `spec`, one sum of the $d_r$ RAM
chunk widths for $a$, and one `MemberSpec.place`, a match and at most one subtraction: $O(d_r)$. -/
def member (adm : Admitted) (k : Fin 3) : Member :=
  (spec adm.logT adm.widths k).place (adm.logKRam + adm.logT)

/-- The three members are the members of batch `memory.read`, since $a \ge 5$. -/
theorem members_memoryRead (adm : Admitted) :
    (Batches.memoryRead adm.logT adm.widths).members = List.ofFn (member adm) := by
  have h5 : 5 ≤ adm.logKRam := adm.dims.ram.1
  have hmax : Batches.maxRounds [Batches.registersReadCheckingMember adm.logT,
      Batches.ramReadCheckingMember adm.logT adm.widths, Batches.ramOutputCheckMember adm.widths] =
      adm.logKRam + adm.logT := by
    show max (5 + adm.logT) (max (adm.logKRam + adm.logT) (max adm.logKRam 0)) = _
    omega
  simp only [Batches.memoryRead, Batches.place, hmax, List.ofFn_succ, List.ofFn_zero, List.map_cons,
    List.map_nil, member, spec]
  rfl

/-- The registers member sits at offset $a - 5$ with $5 + t$ rounds. -/
theorem member_registers (adm : Admitted) :
    (member adm 0).offset = adm.logKRam - 5 ∧ (member adm 0).rounds = 5 + adm.logT := by
  refine ⟨?_, rfl⟩
  show adm.logKRam + adm.logT - (5 + adm.logT) = adm.logKRam - 5
  omega

/-- The RAM read member spans the batch. -/
theorem member_ramRead (adm : Admitted) :
    (member adm 1).offset = 0 ∧ (member adm 1).rounds = adm.logKRam + adm.logT := by
  simp [member, spec, Batches.MemberSpec.place, Batches.ramReadCheckingMember]

/-- The output check takes the first $a$ rounds. -/
theorem member_ramOutput (adm : Admitted) :
    (member adm 2).offset = 0 ∧ (member adm 2).rounds = adm.logKRam := by
  simp [member, spec, Batches.MemberSpec.place, Batches.ramOutputCheckMember]

/-- The opening values of an output: each of the seven openings reads its wire value, zero for
any other opening. One match. -/
def Out.openings {a logT : Nat} (o : Out a logT) (q : OpeningId) : F128 :=
  match q.relation, q.polynomial with
  | .registersReadChecking, .virtual .rs1Ra => o.values.rs1Ra
  | .registersReadChecking, .virtual .rs2Ra => o.values.rs2Ra
  | .registersReadChecking, .virtual .rdWa => o.values.rdWa
  | .registersReadChecking, .virtual .registersVal => o.values.registersVal
  | .ramReadChecking, .virtual .ramRa => o.values.ramRa
  | .ramReadChecking, .virtual .ramVal => o.values.ramVal
  | .ramOutputCheck, .virtual .ramFinal => o.values.ramFinal
  | _, _ => 0

/-- The opening point of an output, with $a_{\rm reg} = (a_{\rm ram})_{a-5:a}$: the register
addresses at $(a_{\rm reg}, r_4)$, `registers_val` at $(a_{\rm reg}, p, r_4)$, `ram_ra` at
$(a_{\rm ram}, r_4)$, `ram_val` at $(a_{\rm ram}, p, r_4)$ and `ram_final` at
$(a_{\rm ram}, p)$ (`stages/memory/read/registers_read_checking.rs::derive_opening_points`,
`stages/memory/read/ram_read_checking.rs::derive_opening_points`,
`stages/memory/read/ram_output_check.rs::derive_opening_points`); the empty point for any other
opening. One match, one `slicePt` of five reads and at most two appends, $O(a + t)$. -/
def Out.point {a logT : Nat} (o : Out a logT) (q : OpeningId) : Array F128 :=
  let aReg := Exec.slicePt o.aRam.toArray (a - 5) 5
  match q.relation, q.polynomial with
  | .registersReadChecking, .virtual .rs1Ra | .registersReadChecking, .virtual .rs2Ra
  | .registersReadChecking, .virtual .rdWa => aReg ++ o.r₄.toArray
  | .registersReadChecking, .virtual .registersVal => aReg ++ o.p.toArray ++ o.r₄.toArray
  | .ramReadChecking, .virtual .ramRa => o.aRam.toArray ++ o.r₄.toArray
  | .ramReadChecking, .virtual .ramVal => o.aRam.toArray ++ o.p.toArray ++ o.r₄.toArray
  | .ramOutputCheck, .virtual .ramFinal => o.aRam.toArray ++ o.p.toArray
  | _, _ => #[]

/-- The members' point map: opening `q` at the member's slice `s` of the batch point, with the
bit point $p$ placed after the first 5 coordinates of the registers slice and after the first
$a$ of the RAM read slice, and after the output check's whole slice. One match, at most two sums
of the $d_r$ RAM chunk widths for $a$ (the `ramVal` branch reads $a$ twice), two extracts and at
most two appends: $O(k + d_r)$ for a slice of length $k$. -/
def pointMap (adm : Admitted) (p : Vector F128 6) {k : Nat} (q : OpeningId) (s : Vector F128 k) :
    Array F128 :=
  match q.relation, q.polynomial with
  | .registersReadChecking, .virtual .rs1Ra | .registersReadChecking, .virtual .rs2Ra
  | .registersReadChecking, .virtual .rdWa => s.toArray
  | .registersReadChecking, .virtual .registersVal =>
      s.toArray.extract 0 5 ++ p.toArray ++ s.toArray.extract 5 k
  | .ramReadChecking, .virtual .ramRa => s.toArray
  | .ramReadChecking, .virtual .ramVal =>
      s.toArray.extract 0 adm.logKRam ++ p.toArray ++ s.toArray.extract adm.logKRam k
  | .ramOutputCheck, .virtual .ramFinal => s.toArray ++ p.toArray
  | _, _ => #[]

/-- The input opening map: the three Variant reads and the Memory read of `router.cycles`, zero
elsewhere. One match and one read. -/
def resolve (_adm : Admitted) {logT : Nat} (i : In logT) : OpeningId → F128
  | ⟨.virtual .rs1Value, .routerCycleVariant⟩ => i.rs1Value
  | ⟨.virtual .rs2Value, .routerCycleVariant⟩ => i.rs2Value
  | ⟨.virtual .rdPreValue, .routerCycleVariant⟩ => i.rdPreValue
  | ⟨.virtual .ramReadValue, .routerCycleMemory⟩ => i.ramReadValue
  | _ => 0

/-- `S.InputAgrees`: the input's $p$ and $r_3$ are those of `ctx`. -/
def InputAgrees (_adm : Admitted) (ctx : EvalContext F128) {logT : Nat} (i : In logT) : Prop :=
  List.ofFn ctx.p = i.p.toList ∧ List.ofFn ctx.r₃ = i.r₃.toList

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, $\theta = X$, and the stage's
draws are the fields of `ctx` they name: $\tau_{\rm out}$, the three read challenges, the
protection coefficient, and the round point $(a_{\rm ram}, r_4)$. The batching coefficients are
not fields of `ctx`. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) (c : Draws adm.logKRam adm.logT) :
    Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\theta = X$. -/
  θ : ctx.θ = theta
  /-- $\tau_{\rm out}$. -/
  τ : List.ofFn ctx.τOut = c.τ.toList
  /-- $\gamma_1$. -/
  γ₁ : ctx.γRead .rs1 = c.γ[0]
  /-- $\gamma_2$. -/
  γ₂ : ctx.γRead .rs2 = c.γ[1]
  /-- $\gamma_3$. -/
  γ₃ : ctx.γRead .rd = c.γ[2]
  /-- The protection coefficient. -/
  γp : ctx.γProtect = c.γp
  /-- $(a_{\rm ram}, r_4)$ is the round point. -/
  point : List.ofFn ctx.aRam ++ List.ofFn ctx.r₄ = c.rounds.toList

/-- `S.CarriedOut.Agrees`: the input part of `ValIo` and the protection weight that the stage
hands on are the spec's input evaluation at $(a_{\rm ram}, p)$ and protection weight at
$a_{\rm ram}$, which `memory/value` reads. -/
def CarriedOut.Agrees {a logT : Nat} (ctx : EvalContext F128) (o : Out a logT) : Prop :=
  o.ramInitialInput = RamValEvaluationDerived.value ctx .ramInitialInput ∧
    o.protectionWeight = RamValEvaluationDerived.value ctx .protectionWeight

/-- The round claims of an accepting run, from the initial claim. The query at index $j$ costs one
`initialClaim` and $j$ round decompressions and evaluations of `claimChain`, $O(j)$. Only the
proofs use it. -/
def claims {a logT : Nat} (i : In logT) (m : Msg a logT) (c : Draws a logT) :
    Fin (a + logT + 1) → F128 :=
  claimChain (initialClaim c.γ c.β i) m.rounds c.rounds

/-- What an accepting replay of `run` gives: the phase cursor accepts `Output` and `RegisterRead`
with the point $\tau$ and the three register coefficients; the rounds accept from the initial claim at the drawn challenges with the
expected final claim; and the output holds the message's values, the input's $p$, the split of
the round point, the input words' evaluation there, and the protection weight. -/
theorem run_replay {adm : Admitted} {i : In adm.logT} {m : Msg adm.logKRam adm.logT}
    {c : Draws adm.logKRam adm.logT} {o : Out adm.logKRam adm.logT} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    (∃ cs₀ cs₁ cs₂ v, (i.vectors.draw (ε := StageError) .grinding .output adm.logKRam).runReplay cs₀ =
        .ok ((c.τ, v), cs₁) ∧ (v.registerRead (ε := StageError) .grinding).runReplay cs₁ =
        .ok ((c.γ, o.vectors), cs₂)) ∧
    (∃ cs₁ cs₂, (rounds (ε := StageError) (adm.logKRam + adm.logT) 3 (initialClaim c.γ c.β i)
        m.rounds m.nonces).runReplay cs₁ =
          .ok ((expected adm i.p i.r₃ c.τ c.γ c.β (addressPart c.rounds) (cyclePart c.rounds)
            o.ramInitialInput m.values, c.rounds), cs₂)) ∧
      o.values = m.values ∧ o.p = i.p ∧ o.aRam = addressPart c.rounds ∧
      o.r₄ = cyclePart c.rounds ∧
      o.ramInitialInput = wordsEval adm.inputWords o.aRam.toArray i.p.toArray ∧
      o.protectionWeight = c.γp * Exec.protectionMask o.aRam.toArray adm.protectedWords := by
  unfold run at h
  obtain ⟨⟨τ, v⟩, cs₁, hd, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨γ, v'⟩, cs₂, hg, h⟩ := runReplay_bind_ok h
  obtain ⟨γp, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₀, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₁, _, -, h⟩ := runReplay_bind_ok h
  obtain ⟨β₂, cs₅, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨c', rs⟩, cs₆, hr, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    rw [he] at hr
    exact ⟨⟨cs, cs₁, cs₂, v, hd, hg⟩, ⟨cs₅, cs₆, hr⟩, rfl, rfl, rfl, rfl,
      WordEvaluation.segment_eq_wordsEval _ _ _ _, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

/-! ## The spec side -/

section Spec

variable (ctx : EvalContext F128)

/-- The registers member's `eqCycle` is $\mathrm{eq}(r_3, r_4)$. -/
theorem derived_registers :
    DerivedId.value ctx (.registersReadChecking .eqCycle) = eq ctx.r₃ ctx.r₄ := rfl

/-- The RAM read member's `eqCycle` is $\mathrm{eq}(r_3, r_4)$. -/
theorem derived_ramRead : DerivedId.value ctx (.ramReadChecking .eqCycle) = eq ctx.r₃ ctx.r₄ :=
  rfl

/-- The output check's derived values are `OutputCheckDerived.value`. -/
theorem derived_ramOutput (d : OutputCheckDerived) :
    DerivedId.value ctx (.ramOutputCheck d) = OutputCheckDerived.value ctx d := by
  cases d <;> rfl

/-- The base register read challenges are `ctx.γRead`. -/
theorem challenge_registers (γ : RegistersReadChallenge)
    (hγ : ChallengeId.modelled (.registersReadChecking γ) = true) :
    ChallengeId.value ctx (.registersReadChecking γ) = ctx.γRead γ := by
  cases γ <;> first | rfl | contradiction

end Spec

/-- The members' input expressions: the registers claim at `ctx`'s read challenges, the RAM read
value, and zero. -/
theorem ev_input_sum (adm : Admitted) (ctx : EvalContext F128) {logT : Nat} (i : In logT)
    (β : Vector F128 3) :
    ∑ k : Fin 3, β[k] * ev ctx (member adm k).input (resolve adm i) =
      β[0] * (ctx.γRead .rs1 * i.rs1Value + ctx.γRead .rs2 * i.rs2Value +
        ctx.γRead .rd * i.rdPreValue) + β[1] * i.ramReadValue := by
  simp only [Fin.sum_univ_three, ev, member, spec, Batches.MemberSpec.place,
    Batches.registersReadCheckingMember, Batches.ramReadCheckingMember,
    Batches.ramOutputCheckMember, Batches.expr, Batches.virt, Expr.eval, Term.eval, List.map_cons,
    List.map_nil, List.sum_cons, List.sum_nil, List.prod_cons, List.prod_nil, Source.eval,
    Nat.cast_one, resolve, challenge_registers ctx .rs1 rfl, challenge_registers ctx .rs2 rfl,
    challenge_registers ctx .rd rfl, Fin.getElem_fin, Fin.val_zero, Fin.val_one,
    Fin.val_two]
  ring

/-- The spec's terminal terms of the three members at the wire values. -/
theorem ev_output (adm : Admitted) (ctx : EvalContext F128) {a logT : Nat} (o : Out a logT) :
    ev ctx (member adm 0).output o.openings =
        eq ctx.r₃ ctx.r₄ * (ctx.γRead .rs1 * o.values.rs1Ra + ctx.γRead .rs2 * o.values.rs2Ra +
          ctx.γRead .rd * o.values.rdWa) * o.values.registersVal ∧
      ev ctx (member adm 1).output o.openings = eq ctx.r₃ ctx.r₄ * o.values.ramRa * o.values.ramVal ∧
      ev ctx (member adm 2).output o.openings =
        OutputCheckDerived.value ctx .eqTau * OutputCheckDerived.value ctx .ioMask *
          (o.values.ramFinal + OutputCheckDerived.value ctx .valIo) := by
  refine ⟨?_, ?_, ?_⟩ <;>
    simp only [ev, member, spec, Batches.MemberSpec.place, Batches.registersReadCheckingMember,
      Batches.ramReadCheckingMember, Batches.ramOutputCheckMember, Batches.expr, Batches.virt,
      Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, Out.openings,
      challenge_registers ctx .rs1 rfl, challenge_registers ctx .rs2 rfl, challenge_registers ctx .rd rfl,
      derived_registers, derived_ramRead, derived_ramOutput] <;>
    ring

/-- The registers member's scale is the product over the first $a - 5$ round challenges. -/
theorem scale_registers (adm : Admitted) (rs : Vector F128 (adm.logKRam + adm.logT)) :
    ∏ j ∈ Finset.univ.filter (fun j : Fin (adm.logKRam + adm.logT) => ¬ inWindow (member adm 0) j),
        (1 + rs[j]) = registersScale (addressPart rs) := by
  obtain ⟨ho, hr⟩ := member_registers adm
  have h5 : 5 ≤ adm.logKRam := adm.dims.ram.1
  rw [Finset.prod_filter, Fin.prod_univ_add, registersScale, List.prod_take_ofFn,
    Finset.prod_filter]
  refine Eq.trans (congrArg₂ (· * ·) (Finset.prod_congr rfl fun j _ => ?_)
    (Finset.prod_eq_one fun j _ => ?_)) (mul_one _)
  · simp only [inWindow, ho, hr, Fin.val_castAdd, addressPart, Fin.getElem_fin,
      Vector.getElem_ofFn]
    split_ifs <;> first | rfl | omega
  · simp only [inWindow, ho, hr, Fin.val_natAdd]
    split_ifs <;> first | rfl | omega

/-- The output check's scale is the product over the last $t$ round challenges. -/
theorem scale_ramOutput (adm : Admitted) (rs : Vector F128 (adm.logKRam + adm.logT)) :
    ∏ j ∈ Finset.univ.filter (fun j : Fin (adm.logKRam + adm.logT) => ¬ inWindow (member adm 2) j),
        (1 + rs[j]) = outputScale (cyclePart rs) := by
  obtain ⟨ho, hr⟩ := member_ramOutput adm
  rw [Finset.prod_filter, Fin.prod_univ_add, outputScale, List.prod_ofFn]
  refine Eq.trans (congrArg₂ (· * ·) (Finset.prod_eq_one fun j _ => ?_)
    (Finset.prod_congr rfl fun j _ => ?_)) (one_mul _)
  · simp only [inWindow, ho, hr, Fin.val_castAdd]
    split_ifs <;> first | rfl | omega
  · simp only [inWindow, ho, hr, Fin.val_natAdd, cyclePart, Fin.getElem_fin, Vector.getElem_ofFn]
    split_ifs <;> first | rfl | omega

/-! ## The bridges -/

/-- The round point is $a_{\rm ram}$ followed by $r_4$. -/
theorem addressPart_append {a logT : Nat} (rs : Vector F128 (a + logT)) :
    (addressPart rs).toList ++ (cyclePart rs).toList = rs.toList := by
  unfold addressPart cyclePart
  apply List.ext_getElem (by simp)
  intro j h₁ h₂
  rw [List.getElem_append]
  simp only [Vector.toList_ofFn, List.getElem_ofFn, List.length_ofFn, Vector.getElem_toList]
  split_ifs with hj
  · rfl
  · congr 1
    omega

/-- Under `Agrees`, $a_{\rm ram}$ and $r_4$ of `ctx` are the two parts of the round point. -/
theorem Agrees.parts {ctx : EvalContext F128} {adm : Admitted} {c : Draws adm.logKRam adm.logT}
    (hctx : Agrees ctx adm c) :
    (addressPart c.rounds).toArray = Array.ofFn ctx.aRam ∧
      (cyclePart c.rounds).toArray = Array.ofFn ctx.r₄ := by
  have h := hctx.point
  rw [← addressPart_append] at h
  have hl : (List.ofFn ctx.aRam).length = (addressPart c.rounds).toList.length := by
    simp [hctx.pub.widths]
  obtain ⟨h₁, h₂⟩ := List.append_inj h hl
  exact ⟨by rw [← List.toArray_ofFn, h₁, Vector.toArray_toList],
    by rw [← List.toArray_ofFn, h₂, Vector.toArray_toList]⟩

/-- `IoMask` through `Exec.ioMaskEval` on the admitted mask is the spec's term. -/
theorem ioMask_eq (adm : Admitted) (ctx : EvalContext F128) (hpub : ctx.PublicAgrees adm) :
    Exec.ioMaskEval (Array.ofFn ctx.aRam) (ioMemory adm) =
      OutputCheckDerived.value ctx .ioMask := by
  rw [Exec.ioMaskEval_eq _ _ adm.maskStart_le_maskEnd]
  simp only [OutputCheckDerived.value, ioMemory]
  obtain ⟨-, hw, -, hp, -⟩ := hpub
  cases ctx
  dsimp only at hw hp ⊢
  subst hw
  cases eq_of_heq hp
  congr 1
  funext k
  simp only [Tables.ioMask, Admitted.pub, Admitted.pubAt, Admitted.ioMask, Tables.ofBool]
  by_cases hk : adm.io.maskStart ≤ k.val ∧ k.val < adm.io.maskEnd <;> simp [hk]

/-- Under the agreements, `expected` at the run's values is the spec's weighted terminal sum, with
the registers and output check scales of `registersScale` and `outputScale`. -/
theorem expected_eq {adm : Admitted} {ctx : EvalContext F128} {i : In adm.logT}
    {c : Draws adm.logKRam adm.logT} {o : Out adm.logKRam adm.logT}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (hie : o.ramInitialInput = wordsEval adm.inputWords (addressPart c.rounds).toArray i.p.toArray) :
    expected adm i.p i.r₃ c.τ c.γ c.β (addressPart c.rounds) (cyclePart c.rounds) o.ramInitialInput
        o.values =
      c.β[0] * registersScale (addressPart c.rounds) * ev ctx (member adm 0).output o.openings +
        c.β[1] * ev ctx (member adm 1).output o.openings +
        c.β[2] * outputScale (cyclePart c.rounds) * ev ctx (member adm 2).output o.openings := by
  obtain ⟨hA, hR⟩ := hctx.parts
  have hP : i.p.toArray = Array.ofFn ctx.p := by
    rw [← List.toArray_ofFn, hin.1, Vector.toArray_toList]
  have h3 : i.r₃.toArray = Array.ofFn ctx.r₃ := by
    rw [← List.toArray_ofFn, hin.2, Vector.toArray_toList]
  have hT : c.τ.toArray = Array.ofFn ctx.τOut := by
    rw [← List.toArray_ofFn, hctx.τ, Vector.toArray_toList]
  have hV : o.ramInitialInput + (WordEvaluation.new (addressPart c.rounds).toArray i.p.toArray).segment
      adm.io.outputIndex adm.statement.outputs =
      OutputCheckDerived.value ctx .valIo := by
    rw [WordEvaluation.segment_eq_wordsEval, hie, hA, hP]
    exact valIoEval_eq adm ctx hctx.pub fun _ hk => adm.outputWord_eq_zero hk
  obtain ⟨h0, h1, h2⟩ := ev_output adm ctx o
  rw [h0, h1, h2]
  simp only [expected, expectedAtIo, hV]
  rw [hA, hR, hT, h3, Exec.eqPts_ofFn, Exec.eqPts_ofFn, ioMask_eq adm ctx hctx.pub, hctx.γ₁,
    hctx.γ₂, hctx.γ₃]
  rfl

/-- `CarriedOut.Agrees` from the replay's values: `inputEval_eq`
(`Verifier/Stages/Memory/Words.lean`) and `Exec.protectionMask_eq` at the agreeing context. -/
theorem carriedOut_agrees {adm : Admitted} {ctx : EvalContext F128} {i : In adm.logT}
    {c : Draws adm.logKRam adm.logT} {o : Out adm.logKRam adm.logT}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (hie : o.ramInitialInput = wordsEval adm.inputWords (addressPart c.rounds).toArray i.p.toArray)
    (hpw : o.protectionWeight =
      c.γp * Exec.protectionMask (addressPart c.rounds).toArray adm.protectedWords) :
    CarriedOut.Agrees ctx o := by
  have hP : i.p.toArray = Array.ofFn ctx.p := by
    rw [← List.toArray_ofFn, hin.1, Vector.toArray_toList]
  refine ⟨?_, ?_⟩
  · rw [hie, hctx.parts.1, hP, inputEval_eq adm ctx hctx.pub]
  · rw [hpw, hctx.parts.1, Exec.protectionMask_eq, ← hctx.γp, ← hctx.pub.protectedWords]
    rfl

/-! ## Points -/

/-- The register addresses and `registers_val` of `registersReadChecking`. -/
theorem pointIds_registers (adm : Admitted) :
    pointIds (member adm 0) =
      [⟨.virtual .rs1Ra, .registersReadChecking⟩, ⟨.virtual .registersVal, .registersReadChecking⟩,
        ⟨.virtual .rs2Ra, .registersReadChecking⟩, ⟨.virtual .rdWa, .registersReadChecking⟩] := by
  rfl

/-- `ram_ra` and `ram_val` of `ramReadChecking`. -/
theorem pointIds_ramRead (adm : Admitted) :
    pointIds (member adm 1) =
      [⟨.virtual .ramRa, .ramReadChecking⟩, ⟨.virtual .ramVal, .ramReadChecking⟩] := by
  rfl

/-- `ram_final` of `ramOutputCheck`. -/
theorem pointIds_ramOutput (adm : Admitted) :
    pointIds (member adm 2) = [⟨.virtual .ramFinal, .ramOutputCheck⟩] := by
  rfl

/-- The registers member's slice is $(a_{\rm reg}, r_4)$. -/
theorem slice_registers (adm : Admitted) (rs : Vector F128 (adm.logKRam + adm.logT)) :
    (slice (member adm 0) rs).toArray =
      Exec.slicePt (addressPart rs).toArray (adm.logKRam - 5) 5 ++ (cyclePart rs).toArray := by
  obtain ⟨ho, hr⟩ := member_registers adm
  have h5 : 5 ≤ adm.logKRam := adm.dims.ram.1
  apply Array.ext
  · simp [hr, Exec.slicePt]
  · intro j h₁ h₂
    simp only [Vector.size_toArray, hr] at h₁
    simp only [slice, Vector.toArray_ofFn, Array.getElem_ofFn, ho, Array.getElem_append,
      Exec.slicePt, Array.size_ofFn, addressPart, cyclePart, Array.getD_eq_getD_getElem?]
    split_ifs with hj
    · simp [show adm.logKRam - 5 + j < adm.logKRam + adm.logT by omega,
        show adm.logKRam - 5 + j < adm.logKRam by omega]
    · simp [show adm.logKRam - 5 + j < adm.logKRam + adm.logT by omega]
      congr 1
      omega

/-- The RAM read member's slice is $(a_{\rm ram}, r_4)$. -/
theorem slice_ramRead (adm : Admitted) (rs : Vector F128 (adm.logKRam + adm.logT)) :
    (slice (member adm 1) rs).toArray = (addressPart rs).toArray ++ (cyclePart rs).toArray := by
  rw [slice_whole _ (member_ramRead adm).1 (member_ramRead adm).2, ← Vector.toArray_toList,
    ← addressPart_append]
  simp
  rfl

/-- The output check's slice is $a_{\rm ram}$. -/
theorem slice_ramOutput (adm : Admitted) (rs : Vector F128 (adm.logKRam + adm.logT)) :
    (slice (member adm 2) rs).toArray = (addressPart rs).toArray := by
  obtain ⟨ho, hr⟩ := member_ramOutput adm
  apply Array.ext
  · simp [hr, addressPart]
  · intro j h₁ h₂
    simp only [Vector.size_toArray, hr] at h₁
    simp [slice, ho, addressPart, Array.getD_eq_getD_getElem?,
      show j < adm.logKRam + adm.logT by omega]

/-- The point clause of each member: `Out.point` is `pointMap` at the member's slice. -/
theorem point_slice {adm : Admitted} {o : Out adm.logKRam adm.logT} {p : Vector F128 6}
    {rs : Vector F128 (adm.logKRam + adm.logT)} (hp : o.p = p) (ha : o.aRam = addressPart rs)
    (hr : o.r₄ = cyclePart rs) (k : Fin 3) (q : OpeningId) (hq : q ∈ pointIds (member adm k)) :
    o.point q = pointMap adm p q (slice (member adm k) rs) := by
  have hA : (Exec.slicePt (addressPart rs).toArray (adm.logKRam - 5) 5).size = 5 := by
    simp [Exec.slicePt]
  have hAR : (addressPart rs).toArray.size = adm.logKRam := by simp
  have hR : (cyclePart rs).toArray.size = adm.logT := by simp
  subst hp
  match k, hq with
  | 0, hq =>
    rw [pointIds_registers] at hq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl | rfl | rfl <;>
      simp [Out.point, pointMap, slice_registers, ha, hr, hA, hR, Array.append_assoc,
        (member_registers adm).2, Array.extract_empty_of_size_le_start,
        Array.extract_eq_self_of_le]
  | 1, hq =>
    rw [pointIds_ramRead] at hq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
    rcases hq with rfl | rfl <;> simp [Out.point, pointMap, slice_ramRead, ha, hr, hAR, hR,
      Array.append_assoc, (member_ramRead adm).2, Array.extract_empty_of_size_le_start,
      Array.extract_eq_self_of_le]
  | 2, hq =>
    rw [pointIds_ramOutput] at hq
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hq
    subst hq
    simp [Out.point, pointMap, slice_ramOutput, ha]

/-- Under the agreements, `Out.point` of every output opening of an accepting run is the spec's
point `Exec.pointOf`. -/
theorem pointOf_eq {adm : Admitted} {i : In adm.logT} {m : Msg adm.logKRam adm.logT}
    {ctx : EvalContext F128} {c : Draws adm.logKRam adm.logT} {o : Out adm.logKRam adm.logT}
    {cs rest : List F128} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) (k : Fin 3) (q : OpeningId)
    (hq : q ∈ pointIds (member adm k)) : Exec.pointOf ctx q = some (o.point q) := by
  obtain ⟨-, -, -, hp, ha, h4, -, -⟩ := run_replay h
  obtain ⟨hA, hR⟩ := hctx.parts
  have hP : o.p.toArray = Array.ofFn ctx.p := by
    rw [hp, ← List.toArray_ofFn, hin.1, Vector.toArray_toList]
  have hReg : Exec.slicePt o.aRam.toArray (adm.logKRam - 5) 5 = Array.ofFn ctx.aReg := by
    rw [ha, hA, Exec.slicePt_ofFn, EvalContext.aReg]
    exact congrArg (fun l => Array.ofFn (EvalContext.slice ctx.aRam l 5))
      (congrArg (· - 5) (congrArg Tables.logKRam hctx.pub.widths).symm)
  rw [ha, hA] at hReg
  have hq' : q ∈ pointIds (member adm 0) ∨ q ∈ pointIds (member adm 1) ∨
      q ∈ pointIds (member adm 2) := by
    match k with
    | 0 => exact .inl hq
    | 1 => exact .inr (.inl hq)
    | 2 => exact .inr (.inr hq)
  rw [pointIds_registers, pointIds_ramRead, pointIds_ramOutput] at hq'
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hq'
  rcases hq' with (rfl | rfl | rfl | rfl) | (rfl | rfl) | rfl <;>
    simp [Exec.pointOf, Exec.twoPart, Out.point, ha, h4, hA, hR, hP, hReg, Array.append_assoc]

/-! ## The stage theorem -/

/-- **The stage theorem.** If `run` accepts on the replay of `cs`, then at the drawn challenges
the round claims form a chain from $\sum_k \beta_k$ times member `k`'s input expression to
$\sum_k \beta_k s_k$ times its output expression at the wire values, where $s_k$ is the product
over the rounds outside member `k`'s window; no member has an alias; every opening of a member
opens at `pointMap` of $p$ and the member's slice of the round point; and the input evaluation
and the protection weight the stage hands on are the spec's. -/
theorem run_sound (adm : Admitted) (i : In adm.logT) (m : Msg adm.logKRam adm.logT)
    (ctx : EvalContext F128) {c : Draws adm.logKRam adm.logT} {o : Out adm.logKRam adm.logT}
    {cs rest : List F128} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims i m c) m.rounds c.rounds ∧
    claims i m c 0 = ∑ k : Fin 3, c.β[k] * ev ctx (member adm k).input (resolve adm i) ∧
    claims i m c (Fin.last _) = ∑ k : Fin 3, c.β[k] *
        (∏ j ∈ Finset.univ.filter
            (fun j : Fin (adm.logKRam + adm.logT) => ¬ inWindow (member adm k) j),
          (1 + c.rounds[j])) *
        ev ctx (member adm k).output o.openings ∧
    (∀ k, ∀ p ∈ (member adm k).aliases, o.openings p.1 = o.openings p.2) ∧
    (∀ k, ∀ q ∈ pointIds (member adm k),
      o.point q = pointMap adm i.p q (slice (member adm k) c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨-, ⟨cs₁, cs₂, hr⟩, hv, hp, ha, h4, hie, hpw⟩ := run_replay h
  rw [ha] at hie hpw
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, fun k q hq => point_slice hp ha h4 k q hq,
    carriedOut_agrees hin hctx hie hpw⟩
  · rw [claims, claimChain_zero, ev_input_sum, initialClaim, registersClaim, hctx.γ₁, hctx.γ₂,
      hctx.γ₃]
  · rw [Fin.sum_univ_three, scale_registers, scale_ramOutput,
      filter_not_inWindow (member_ramRead adm).1 (member_ramRead adm).2, Finset.prod_empty,
      claims, rounds_claimChain hr, ← hv, expected_eq hin hctx hie]
    simp only [Fin.getElem_fin, Fin.val_zero, Fin.val_one, Fin.val_two, mul_one]
  · intro k p hp
    fin_cases k <;>
      simp [member, spec, Batches.MemberSpec.place, Batches.registersReadCheckingMember,
        Batches.ramReadCheckingMember, Batches.ramOutputCheckMember] at hp

end BinaryJoltQed.Verifier.Stages.Memory.Read
