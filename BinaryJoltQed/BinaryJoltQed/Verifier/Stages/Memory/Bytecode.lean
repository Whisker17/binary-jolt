import BinaryJoltQed.Protocol.BytecodeHost
import BinaryJoltQed.Verifier.Fetched
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode.Halt
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode.Folds

/-!
# The `memory/bytecode` stage

Batch `memory.bytecode`: the one member `BytecodeReadAddress`, $b$ rounds of degree 2 over the
bytecode address point $a_{\mathrm{bc}}$, which reduces 15 claims of `router.cycles`,
`memory.read` and `memory.value` to the address claim and the static bytecode columns at
$a_{\mathrm{bc}}$. Rust paths are under `crates/binary-jolt-verifier/src/` unless they say
otherwise; the driver calls `stages/memory/bytecode/verify.rs::draw_host_challenges`,
`stages/memory/bytecode/verify.rs::Inputs::reduce_stream` and
`stages/memory/bytecode/verify.rs::Inputs::finish_stream`. The
relation is `stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress`.
See `docs/executable-layer/verifier.md`. The scope is a public
`RV64I` program: no consumer or capture coefficient, no halt tag, and the 256 columns computed
from the public rows rather than read from the wire. `run_sound` is the stage theorem, with the
folds and the columns equal to the spec's, and `run_halts` gives `FinalRowHalts` from an
accepting replay of Lean's `run`.

**Program.** `run` follows the design's "Transcript order":
1. the halt check (`check_public_halt`, `stages/memory/bytecode/verify.rs::check_public_halt`), as
   `haltCheck` of `Bytecode/Halt.lean`, at Rust's position before the draws
   (`stages/memory/bytecode/verify.rs::draw_host_challenges`); a failure is
   `StageError.finalPcNotHalt`;
2. 17 draws, the 16 coefficients $\gamma$ and then $\kappa$, in `BytecodeChallenge` order
   (`crates/binary-jolt-verifier/src/ids/challenges.rs::BytecodeChallenge`, the field order of
   `claims/bytecode_read.rs::BytecodeReadAddressChallenges`), drawn one at a time
   (`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::draw_challenges`);
3. draw the batching coefficient β before reading any round. Rust reads and checks each round and its nonce only when the round runs
   (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_rounds`,
   `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`), because
   `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` passes `begin` no round evidence; the input claim $c_{\mathrm{in}}$ (`inputClaim`) is derived, so the
   stage does not absorb it (`crates/binary-jolt-verifier/src/stages/hosted.rs::begin`);
4. run the $b$ compressed rounds from $\beta \cdot c_{\mathrm{in}}$ (`Sumcheck.rounds`; the batch
   driver weights the member's input claim by its β);
5. compute the 256 static columns at $a_{\mathrm{bc}}$ (`Exec.openStaticAll`, Rust's
   `public/bytecode.rs::packed_bytecode_columns`);
6. compare the reduced claim with $\beta (\mathrm{addr} + \kappa \cdot \mathrm{eq}(a_{\mathrm{bc}},
   f) \cdot \sum_{y < 45} \mathrm{col}_y)$: `expected_output` gives the unweighted member term
   (`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::expected_output`), and
   `check_terminal` multiplies it by β
   (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`).
   A mismatch is `outputMismatch 6` (see `docs/executable-layer/verifier.md`).
7. absorb the address claim alone; the verifier computes the 256 columns, so it does not absorb
   them (`transcript_outputs`,
   `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::transcript_outputs`, after
   the terminal check);
8. derive the five bytecode folds from the opened columns and the geometric PC and FT lifts
   (`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns`), with no
   transcript effect.

**Theorem.** `run_sound` is the stage theorem of `docs/executable-layer/verifier.md` for the one
member, `member adm`, which is `Batches.bytecodeReadAddressMember` placed in the batch
(`members_memoryBytecode`). The member spans all $b$ rounds, so its scale is the empty product and
its slice of the batch point is the whole point. `CarriedOut.Agrees` says that `o.folds` is the
vector of the five `EvalContext.bytecodeFolds` values in `CycleWeight` order and that every column
is the spec's static opening at $a_{\mathrm{bc}}$. `run_halts` says that an accepting replay of
`run` passed `haltCheck`, so `FinalRowHalts` holds by `haltCheck_sound`; that Rust's check agrees
is a fact about Rust that no lemma here states.

No theorem here needs $32 \cdot 2^t <$ `USize.size`, the premise of `Exec.Inputs.Represents`
that no admitted fact gives: the fold and column lemmas are restated under `RowsAgree`
(`Bytecode/Folds.lean`), which does not mention the committed table. The column lemma needs
$2^b <$ `USize.size`, which `Admitted.bytecodeFits` gives.

**Differences from Rust.** Rust checks the point dimensions with
`BytecodeReadPoints::validate_for` (`public/bytecode.rs::BytecodeReadPoints::validate_for`) at
three sites. Two run before the first draw: `BytecodeReadPoints::configured`
(`public/bytecode.rs::BytecodeReadPoints::configured`), called by `from_upstream`
(`stages/memory/bytecode/verify.rs::from_upstream`), and
`BytecodeReadAddress::for_geometry`
(`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::for_geometry`), called through
`BytecodeReadAddress::new` by `batch_from_points`
(`stages/memory/bytecode/verify.rs::batch_from_points`). The third runs after the output absorb:
`finish` (`stages/memory/bytecode/verify.rs::finish`) calls `BytecodeReadAddress::public_weights`
(`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::public_weights`), which calls
`BytecodeWeights::with_lift` (`public/bytecode.rs::BytecodeWeights::with_lift`). Each site
requires $r_4$ and $r_5$ to have as many coordinates as $r_3$, and `batch_from_points` requires
$r_3$ to have $t$. `derive_opening_points` checks the round point's length. On $x$,
$a_{\mathrm{ram}}$, $r_3$ and the round point these checks are type facts here, as are
the round widths that `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window` checks as each round runs. The checks on $r_4$ and $r_5$ have no counterpart, since `In`
does not carry them. `packed_bytecode_columns` rejects $b > 28$; admission bounds $b$ by 28, so Lean
has no such check. Rust passes $r_4$ and $r_5$ into the member's input points. The stage uses $r_3$
for its input claim.
-/

namespace BinaryJoltQed.Verifier.Stages.Memory.Bytecode

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Exec (liftTables liftFast slicePt eqIndex openStaticAll bytecodeFolds specOpening)
open Tables (PublicRows logKRam logKBytecode)

/-! ## The stage's types -/

/-- The 15 input claims, in the field order of `BytecodeReadAddressInputClaims`
(`claims/bytecode_read.rs::BytecodeReadAddressInputClaims`). -/
structure Claims where
  /-- `Imm` of `router.cycles` (Variant). -/
  imm : F128
  /-- `FallThroughPC` of `router.cycles` (Variant). -/
  fallThroughPC : F128
  /-- `PCPlusImm` of `router.cycles` (Variant). -/
  pcPlusImm : F128
  /-- `PC` of `router.cycles` (Variant). -/
  pc : F128
  /-- `NextPC` of `router.cycles` (Variant). -/
  nextPC : F128
  /-- `Variant` of `router.cycles` (Variant). -/
  variant : F128
  /-- `ShiftKind` of `router.cycles` (Shift). -/
  shiftKind : F128
  /-- `AccessKind` of `router.cycles` (Memory). -/
  accessKind : F128
  /-- `KeyKind` of `router.cycles` (Compare). -/
  keyKind : F128
  /-- `Branch` of `router.cycles` (Branch). -/
  branch : F128
  /-- `Rs1Ra` of `memory.read`. -/
  rs1Ra : F128
  /-- `Rs2Ra` of `memory.read`. -/
  rs2Ra : F128
  /-- `RdWa` of `memory.read`. -/
  rdWaRead : F128
  /-- `RdWa` of `memory.value` (registers). -/
  rdWaWrite : F128
  /-- `Store` of `memory.value` (registers). -/
  store : F128

/-- The stage's message: the $b$ compressed rounds and their nonces
(`crates/binary-jolt-verifier/src/proof.rs::BatchProof`) and the address claim
(`proof/values.rs::BytecodeAddressValues` without columns). -/
structure Msg (b : Nat) where
  /-- The $b$ compressed rounds of degree 2. -/
  rounds : Vector (CompressedRound 2) b
  /-- The round nonces. -/
  nonces : NonceSchedule b 2
  /-- The address claim. -/
  addressClaim : F128

/-- The stage's input: the 15 claims, the slot point $x$ of `router.slots`, the RAM address point
$a_{\mathrm{ram}}$ of `memory.read` and the cycle point $r_3$ of `router.cycles`. -/
structure In (a logT : Nat) where
  /-- The input claims. -/
  values : Claims
  /-- $x$. -/
  x : Vector F128 17
  /-- $a_{\mathrm{ram}}$. -/
  aRam : Vector F128 a
  /-- $r_3$. -/
  r₃ : Vector F128 logT

/-- The stage's draws. -/
structure Draws (b : Nat) where
  /-- The 17 coefficients in draw order: the 16 coefficients $\gamma$, then $\kappa$. The input
  claim has 17 terms besides $\kappa$, since $\gamma_{\mathrm{next}}$ weighs both `NextPC` and
  `FinalPc`. -/
  γ : Vector F128 17
  /-- The batching coefficient of the one member. -/
  β : F128
  /-- The round challenges, the point $a_{\mathrm{bc}}$. -/
  rounds : Vector F128 b

/-- The stage's output: the address claim, the 256 columns, the point $a_{\mathrm{bc}}$ and the
five folds in `CycleWeight` order (`stages/memory/bytecode/verify.rs::Output`). -/
structure Out (b : Nat) where
  /-- The address claim. -/
  addressClaim : F128
  /-- The static columns at $a_{\mathrm{bc}}$, lane by lane. -/
  columns : Vector F128 256
  /-- $a_{\mathrm{bc}}$. -/
  aBc : Vector F128 b
  /-- The folds: router, read, value, entry, next. -/
  folds : Vector F128 5

/-- The coefficient of a challenge in the 17 draws: one match and one read; zero for the
consumer and capture coefficients, which a public `RV64I` program does not draw. -/
def coeff (γ : Vector F128 17) : BytecodeChallenge → F128
  | .imm => γ[0]
  | .fallThroughPC => γ[1]
  | .pcPlusImm => γ[2]
  | .pc => γ[3]
  | .variant => γ[4]
  | .shiftKind => γ[5]
  | .accessKind => γ[6]
  | .keyKind => γ[7]
  | .branch => γ[8]
  | .rs1Ra => γ[9]
  | .rs2Ra => γ[10]
  | .rdWaRead => γ[11]
  | .rdWaWrite => γ[12]
  | .store => γ[13]
  | .entry => γ[14]
  | .next => γ[15]
  | .kappa => γ[16]
  | .consumer _ => 0
  | .capture => 0

/-- The coefficients of the draws by name: one `coeff`, a constant number of operations. -/
abbrev Draws.γBc {b : Nat} (c : Draws b) : BytecodeChallenge → F128 := coeff c.γ

/-! ## The program -/

/-- `n` draws of one element each, in order: $n$ draws. The binds nest to the left. Building the
program takes $O(n)$ steps, since `FS.bind` stops at the first draw; running it takes $O(n^2)$
continuation steps, since each draw's continuation passes back through up to $n$ nested binds.
The stage calls it at $n = 17$, a constant. -/
def challenges {ε : Type} : (n : Nat) → FS ε (Vector F128 n)
  | 0 => pure #v[]
  | n + 1 => do
    let xs ← challenges n
    let x ← challenge
    pure (xs.push x)

/-- The halt check: no transcript effect, one `haltCheck`. -/
def checkHalt (adm : Admitted) : FS StageError Unit :=
  if haltCheck adm then pure () else failWith .finalPcNotHalt

-- CHECK: crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points
-- uses the program's entry PC for the first-cycle claim.
/-- The input claim (`BytecodeReadAddressSymbolic::input_expression`,
`claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression`, with the derived terms of
`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::derive_input_term`):
$\sum_u \gamma_u v_u + \gamma_{\mathrm{entry}} \mathrm{lift}(\mathrm{entry}, p) +
\gamma_{\mathrm{next}} (\prod_i r_{3,i}) \mathrm{lift}(\mathrm{final}, p) + \kappa$ with $p =
x_{0:6}$, the terms in the order of `Batches.bytecodeReadAddressMember`. One set of lift tables
(`liftTables`: the 64-entry `eq` table of $p$, then 8 byte tables of 2,040 additions, a
constant), two lifts of 8 lookups and 7 additions each, one product of $t$ factors, 18 further
products and 17 additions: $O(t)$. -/
def inputClaim (adm : Admitted) {a logT : Nat} (i : In a logT) (γ : BytecodeChallenge → F128) :
    F128 :=
  let tab := liftTables (slicePt i.x.toArray 0 6)
  let v := i.values
  γ .imm * v.imm + γ .fallThroughPC * v.fallThroughPC + γ .pcPlusImm * v.pcPlusImm +
    γ .pc * v.pc + γ .variant * v.variant + γ .shiftKind * v.shiftKind +
    γ .accessKind * v.accessKind + γ .keyKind * v.keyKind + γ .branch * v.branch +
    γ .rs1Ra * v.rs1Ra + γ .rs2Ra * v.rs2Ra + γ .rdWaRead * v.rdWaRead +
    γ .rdWaWrite * v.rdWaWrite + γ .store * v.store + γ .next * v.nextPC +
    γ .entry * liftFast tab adm.program.entryPc +
    γ .next * (i.r₃.toList.prod * liftFast tab adm.finalPc) + γ .kappa

/-- The points of the two executable helpers: $x$, $a_{\mathrm{ram}}$, $a_{\mathrm{bc}}$ and the
coefficients, every other field empty or zero. Neither helper reads the others. A constant
number of operations: the arrays are shared, not copied. -/
def points (x aRam aBc : Array F128) (γ : BytecodeChallenge → F128) : Exec.Points F128 where
  θ := theta
  τ := #[]
  ρ₁ := #[]
  r₁ := #[]
  x := x
  r₃ := #[]
  τOut := #[]
  aRam := aRam
  r₄ := #[]
  r₅ := #[]
  aBc := aBc
  r₆ := #[]
  laneA := 0
  laneB := 0
  γRead := fun _ => 0
  γProtect := 0
  γRamVal := fun _ => 0
  γBc := γ
  γRamRa := fun _ => 0
  δ := fun _ => 0
  μ := #[]

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc
-- supplies the same program address to the executable helper and the input claim.
/-- The executable inputs of the stage: the admitted rows without RAM data, built as
`Admitted.pubAt` builds them (`BytecodeRows.withRam`), the widths, the lowest address and the
stage's points, with an empty committed table, which neither helper reads. A constant number of
operations: `withRam` shares the row arrays. -/
def execInputs (adm : Admitted) (x aRam aBc : Array F128) (γ : BytecodeChallenge → F128) :
    Exec.Inputs F128 where
  logT := adm.logT
  widths := Exec.Widths.ofChunkWidths adm.widths
  lowestAddress := adm.lowestAddress
  committed := ⟨ByteArray.empty⟩
  pub := adm.program.rows.withRam adm.program.pcBase #[] default adm.program.entryPc adm.finalPc
  inputWords := #[]
  protectedWords := []
  points := points x aRam aBc γ

/-- The 256 columns at `u`: one `openStaticAll`, $O(2^b)$ (one pass over the $2^b$ rows, two `eq`
tables of $2^{\lfloor b/2 \rfloor}$ and $2^{\lceil b/2 \rceil}$ entries, and
$256 \cdot 2^{\lceil b/2 \rceil}$ products), then 256 reads. -/
def columnsAt (inp : Exec.Inputs F128) (u : Array F128) : Vector F128 256 :=
  let a := (openStaticAll inp u).getD #[]
  Vector.ofFn fun y => a[y.val]!

/-- The five row-based folds in `CycleWeight` order. The replay theorem uses this row-based
calculation, which makes five multilinear evaluations over the $2^b$ rows and costs $O(2^b)$. -/
def foldsOf (inp : Exec.Inputs F128) : Vector F128 5 :=
  let a := bytecodeFolds inp
  Vector.ofFn fun e => a[e.val]!

/-- The final row $f = (\mathrm{final} - \mathrm{pc}_{\rm base})/4$ of `check_final_pc`
(`binary-jolt-verifier/src/statement.rs::check_final_pc`), which admission checked: a constant
number of operations. -/
def finalIndex (adm : Admitted) : Nat := (adm.finalPc.toNat - adm.program.pcBase.toNat) / 4

/-- Column `y`, zero past 256: one read. -/
def column (cols : Vector F128 256) (y : Nat) : F128 := cols.toArray.getD y 0

/-- The sum of the 45 variant columns: 45 reads and additions. -/
def laneSum (cols : Vector F128 256) : F128 :=
  ((List.range Batches.variantLanes).map (column cols)).sum

/-- The expected final claim
$\beta (\mathrm{addr} + \kappa \cdot \mathrm{eq}(a_{\mathrm{bc}}, f) \cdot \sum_{y < 45}
\mathrm{col}_y)$ (`BytecodeReadAddress::expected_output`,
`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::expected_output`, which gives the
unweighted member term; `eq_final`,
`stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::eq_final`; the factor β is the
member's batching coefficient, which `check_terminal` applies,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`): one
`eqIndex`, read off `ltEqFast` with at most three products per coordinate, one `laneSum` and three
products: $O(b)$. -/
def expected (adm : Admitted) {b : Nat} (κ β addr : F128) (aBc : Vector F128 b)
    (cols : Vector F128 256) : F128 :=
  β * (addr + κ * eqIndex aBc.toArray (finalIndex adm) * laneSum cols)

/-- Rust checks the public halt before any host challenge
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`). -/
def drawHostChallenges (adm : Admitted) : FS StageError (Vector F128 17) := do
  checkHalt adm
  challenges 17

/-- Verify the prepared Bytecode batch. On public RV64I the native address claim is the
only wire value and the 256 columns come from the public rows. The batch takes $b$ rounds,
one output absorb and one pass over the rows. -/
def verifyPrepared (adm : Admitted) (i : In adm.logKRam adm.logT) (m : Msg adm.logKBytecode)
    (γ : Vector F128 17) : FS StageError (Draws adm.logKBytecode × Out adm.logKBytecode) := do
  let cin := inputClaim adm i (coeff γ)
  let β ← challenge
  let (c, rs) ← rounds adm.logKBytecode 2 (β * cin) m.rounds m.nonces
  let inp := execInputs adm i.x.toArray i.aRam.toArray rs.toArray (coeff γ)
  let cols := columnsAt inp rs.toArray
  unless c = expected adm (coeff γ .kappa) β m.addressClaim rs cols do
    failWith (.outputMismatch 6)
  absorbValues [m.addressClaim]
  pure (⟨γ, β, rs⟩, ⟨m.addressClaim, cols, rs, foldsFromColumns inp (fun y => cols[y])⟩)

/-- Between these calls Rust assembles the hosted list in batch order, including
the M members prepared before Read (`crates/binary-jolt-verifier/src/verifier/memory.rs::BytecodeHosts::members`,
`verifier/memory/stream.rs::verify`). Public RV64I has no hosted members. Total cost is $O(t + 2^b)$ field operations. -/
def run (adm : Admitted) (i : In adm.logKRam adm.logT) (m : Msg adm.logKBytecode) :
    FS StageError (Draws adm.logKBytecode × Out adm.logKBytecode) := do
  let γ ← drawHostChallenges adm
  verifyPrepared adm i m γ

/-! ## The stage theorem -/

/-- The member: `Batches.bytecodeReadAddressMember` placed in a batch of $b$ rounds. Only the
theorems use it; building it is a constant number of operations (an input expression of 18
terms and an output expression of 46). -/
def member (adm : Admitted) : Member :=
  (Batches.bytecodeReadAddressMember adm.widths).place adm.logKBytecode

/-- `member adm` is the one member of batch `memory.bytecode`. -/
theorem members_memoryBytecode (adm : Admitted) :
    (Batches.memoryBytecode adm.widths).members = [member adm] := by
  simp [Batches.memoryBytecode, Batches.place, Batches.maxRounds, member,
    Batches.bytecodeReadAddressMember]

/-- The bytecode member starts at round 0. -/
theorem member_offset (adm : Admitted) : (member adm).offset = 0 := by
  simp [member, Batches.MemberSpec.place, Batches.bytecodeReadAddressMember]

/-- The bytecode member has $b$ rounds. -/
theorem member_rounds (adm : Admitted) : (member adm).rounds = adm.logKBytecode := rfl

/-- The executable inputs of a run with draws `c`. Only the proofs use it; building it is one
`execInputs`, a constant number of operations. -/
abbrev Draws.inputs (adm : Admitted) {b : Nat} (i : In adm.logKRam adm.logT) (c : Draws b) :
    Exec.Inputs F128 :=
  execInputs adm i.x.toArray i.aRam.toArray c.rounds.toArray c.γBc

/-- The opening values of an output: the address claim, column `y` at `bytecodeColumn y`, zero
elsewhere. One match and one read. -/
def Out.openings {b : Nat} (o : Out b) : OpeningId → F128
  | ⟨.virtual .bytecodeAddressClaim, .bytecodeReadAddress⟩ => o.addressClaim
  | ⟨.static (.bytecodeColumn y), .bytecodeReadAddress⟩ => column o.columns y
  | _ => 0

/-- The address claim and each static column registered by
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::wire_output_openings`.
One match and at most one comparison. -/
def isOutput : OpeningId → Bool
  | ⟨.virtual .bytecodeAddressClaim, .bytecodeReadAddress⟩ => true
  | ⟨.static (.bytecodeColumn y), .bytecodeReadAddress⟩ => decide (y < Layout.width)
  | _ => false

/-- The address claim and registered static columns open at the member's slice of the batch
point. One `isOutput` and a constant-time `Vector.toArray`. -/
def pointMap {k : Nat} (q : OpeningId) (s : Vector F128 k) : Option (Array F128) :=
  if isOutput q then some s.toArray else none

/-- The opening point of an output, one `pointMap` at $a_{\mathrm{bc}}$. -/
def Out.point {b : Nat} (o : Out b) (q : OpeningId) : Option (Array F128) := pointMap q o.aBc

/-- The address claim opens at $a_{\mathrm{bc}}$. -/
theorem Out.point_addressClaim {b : Nat} (o : Out b) :
    o.point ⟨.virtual .bytecodeAddressClaim, .bytecodeReadAddress⟩ = some o.aBc.toArray := rfl

/-- Every bytecode column opens at $a_{\mathrm{bc}}$. -/
theorem Out.point_column {b : Nat} (o : Out b) (y : Fin Layout.width) :
    o.point ⟨.static (.bytecodeColumn y.val), .bytecodeReadAddress⟩ = some o.aBc.toArray := by
  simp [Out.point, pointMap, isOutput, y.isLt]

/-- The input opening map: each of the 15 claims at its catalogue opening, zero elsewhere. One
match and one read. -/
def resolve (_adm : Admitted) {a logT : Nat} (i : In a logT) : OpeningId → F128
  | ⟨.virtual .imm, .routerCycleVariant⟩ => i.values.imm
  | ⟨.virtual .fallThroughPC, .routerCycleVariant⟩ => i.values.fallThroughPC
  | ⟨.virtual .pcPlusImm, .routerCycleVariant⟩ => i.values.pcPlusImm
  | ⟨.virtual .pc, .routerCycleVariant⟩ => i.values.pc
  | ⟨.virtual .nextPC, .routerCycleVariant⟩ => i.values.nextPC
  | ⟨.virtual .variant, .routerCycleVariant⟩ => i.values.variant
  | ⟨.virtual .shiftKind, .routerCycleShift⟩ => i.values.shiftKind
  | ⟨.virtual .accessKind, .routerCycleMemory⟩ => i.values.accessKind
  | ⟨.virtual .keyKind, .routerCycleCompare⟩ => i.values.keyKind
  | ⟨.virtual .branch, .routerCycleBranch⟩ => i.values.branch
  | ⟨.virtual .rs1Ra, .registersReadChecking⟩ => i.values.rs1Ra
  | ⟨.virtual .rs2Ra, .registersReadChecking⟩ => i.values.rs2Ra
  | ⟨.virtual .rdWa, .registersReadChecking⟩ => i.values.rdWaRead
  | ⟨.virtual .rdWa, .registersValEvaluation⟩ => i.values.rdWaWrite
  | ⟨.virtual .store, .registersValEvaluation⟩ => i.values.store
  | _ => 0

/-- `S.InputAgrees`: $x$, $a_{\mathrm{ram}}$ and $r_3$ of the input are those of `ctx`. -/
structure InputAgrees (_adm : Admitted) (ctx : EvalContext F128) {a logT : Nat} (i : In a logT) :
    Prop where
  /-- $x$. -/
  x : List.ofFn ctx.x = i.x.toList
  /-- $a_{\mathrm{ram}}$. -/
  aRam : List.ofFn ctx.aRam = i.aRam.toList
  /-- $r_3$. -/
  r₃ : List.ofFn ctx.r₃ = i.r₃.toList

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, $\theta = X$, the modelled
coefficients are the draws, and $a_{\mathrm{bc}}$ is the round point. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) {b : Nat} (c : Draws b) : Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\theta = X$. -/
  θ : ctx.θ = theta
  /-- The 17 coefficients. -/
  γBc : ∀ k, ChallengeId.modelled (.bytecodeReadAddress k) → ctx.γBc k = c.γBc k
  /-- $a_{\mathrm{bc}}$ is the round point. -/
  point : List.ofFn ctx.aBc = c.rounds.toList

/-- `S.CarriedOut.Agrees`: `o.folds` is the vector of the five `EvalContext.bytecodeFolds` values
in `CycleWeight` order, and every column is the spec's opening of its static column at
$a_{\mathrm{bc}}$. -/
structure CarriedOut.Agrees (ctx : EvalContext F128) {b : Nat} (o : Out b) : Prop where
  /-- The folds. -/
  folds : o.folds = #v[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read,
    ctx.bytecodeFolds .value, ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next]
  /-- The columns. -/
  columns : ∀ y : Fin 256,
    specOpening (StaticPolynomial.table ctx (.bytecodeColumn y.val)) (Array.ofFn ctx.aBc) =
      some o.columns[y]

/-- The round claims of an accepting run, from β times the input claim: one `inputClaim`, one
product and one `claimChain` over the $b$ rounds. Only the proofs use it. -/
def claims (adm : Admitted) (i : In adm.logKRam adm.logT) (m : Msg adm.logKBytecode)
    (c : Draws adm.logKBytecode) : Fin (adm.logKBytecode + 1) → F128 :=
  claimChain (c.β * inputClaim adm i c.γBc) m.rounds c.rounds

/-- A replay of `checkHalt` that accepts passed the halt check. -/
theorem haltCheck_of_replay {adm : Admitted} {cs rest : List F128} {u : Unit}
    (h : (checkHalt adm).runReplay cs = .ok (u, rest)) : haltCheck adm = true := by
  unfold checkHalt at h
  split at h
  · assumption
  · cases h

/-- What an accepting replay of `run` gives: the halt check passed; the rounds accept from β times
the input claim at the drawn challenges with the expected final claim; and the output holds the
message's address claim, the computed columns and folds, and the round point. -/
private theorem run_replay_columns {adm : Admitted} {i : In adm.logKRam adm.logT} {m : Msg adm.logKBytecode}
    {c : Draws adm.logKBytecode} {o : Out adm.logKBytecode} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    haltCheck adm = true ∧
    (∃ cs₁ cs₂, (rounds (ε := StageError) adm.logKBytecode 2 (c.β * inputClaim adm i c.γBc)
        m.rounds m.nonces).runReplay cs₁ =
        .ok ((expected adm (c.γBc .kappa) c.β m.addressClaim c.rounds
          (columnsAt (c.inputs adm i) c.rounds.toArray), c.rounds), cs₂)) ∧
      o.addressClaim = m.addressClaim ∧ o.columns = columnsAt (c.inputs adm i) c.rounds.toArray ∧
      o.aBc = c.rounds ∧
      o.folds = foldsFromColumns (c.inputs adm i)
        (fun y => (columnsAt (c.inputs adm i) c.rounds.toArray)[y]) := by
  unfold run at h
  obtain ⟨γ, _, hd, h⟩ := runReplay_bind_ok h
  unfold drawHostChallenges at hd
  obtain ⟨_, _, hh, -⟩ := runReplay_bind_ok hd
  unfold verifyPrepared at h
  obtain ⟨β, cs₄, -, h⟩ := runReplay_bind_ok h
  obtain ⟨⟨c', xs⟩, cs₅, hr, h⟩ := runReplay_bind_ok h
  dsimp only at h
  split at h
  · rename_i he
    obtain ⟨_, _, -, h⟩ := runReplay_bind_ok h
    simp only [pure, FS.runReplay, Except.ok.injEq, Prod.mk.injEq] at h
    obtain ⟨⟨rfl, rfl⟩, -⟩ := h
    exact ⟨haltCheck_of_replay hh, ⟨cs₄, cs₅, he ▸ hr⟩, rfl, rfl, rfl, rfl⟩
  · obtain ⟨_, _, hf, -⟩ := runReplay_bind_ok h
    cases hf

/-- **The halt check.** An accepting replay of `run` passed the halt check, so the final row is
the halt that the panic bit claims. -/
theorem run_halts {adm : Admitted} {i : In adm.logKRam adm.logT} {m : Msg adm.logKBytecode}
    {c : Draws adm.logKBytecode} {o : Out adm.logKBytecode} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    FinalRowHalts adm.widths adm.pub adm.statement.panic :=
  haltCheck_sound (run_replay_columns h).1

/-! ## The spec side -/

section Spec

variable {adm : Admitted} {ctx : EvalContext F128}

/-- A bytecode challenge is its coefficient when the model draws it, and zero otherwise. -/
theorem challenge_value (k : BytecodeChallenge) :
    ChallengeId.value ctx (.bytecodeReadAddress k) =
      if ChallengeId.modelled (.bytecodeReadAddress k) then ctx.γBc k else 0 := rfl

/-- The derived entry-PC value lifts the entry row at $p$. -/
theorem derived_entryPc :
    DerivedId.value ctx (.bytecodeReadAddress .entryPc) = lift ctx.pub.entry ctx.p := rfl

/-- The derived final-PC value is the product of $r_3$ times the final row lifted at $p$. -/
theorem derived_finalPc :
    DerivedId.value ctx (.bytecodeReadAddress .finalPc) =
      (∏ j, ctx.r₃ j) * lift ctx.pub.final ctx.p := rfl

/-- The derived `eqFinal` value is `BytecodeAddressDerived.value` at `eqFinal`. -/
theorem derived_eqFinal :
    DerivedId.value ctx (.bytecodeReadAddress .eqFinal) =
      BytecodeAddressDerived.value ctx .eqFinal := rfl

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc
-- reads the metadata of the program whose rows determine the PC base.
/-- Under `PublicAgrees`, the entry PC, the final PC and the PC base of `ctx` are the admitted
ones. -/
theorem pub_words (hp : ctx.PublicAgrees adm) :
    ctx.pub.entry = adm.program.entryPc.toBitVec ∧ ctx.pub.final = adm.finalPc.toBitVec ∧
      ctx.pub.pcBase = adm.program.pcBase.toBitVec := by
  obtain ⟨-, hw, -, hp, -⟩ := hp
  cases ctx
  dsimp only at hw hp ⊢
  subst hw
  cases eq_of_heq hp
  exact ⟨rfl, rfl, rfl⟩

-- CHECK: crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points
-- keeps the program's entry and the proof's final PC when restricting the public rows.
/-- Under `PublicAgrees`, the stage's rows are the rows of `ctx` once their RAM fields are
replaced: the premise `RowsAgree.pub`. -/
theorem toRows_withRam (hp : ctx.PublicAgrees adm) :
    (adm.program.rows.withRam adm.program.pcBase #[] default adm.program.entryPc
        adm.finalPc).toRows (logKRam ctx.widths) (logKBytecode ctx.widths) =
      (withRam ctx ((adm.program.rows.withRam adm.program.pcBase #[] default
        adm.program.entryPc adm.finalPc).toRows (logKRam ctx.widths)
          (logKBytecode ctx.widths))).pub := by
  obtain ⟨-, hw, -, hp, -⟩ := hp
  cases ctx
  dsimp only at hw hp ⊢
  subst hw
  cases eq_of_heq hp
  rfl

/-- Under `PublicAgrees`, the checked final row of `ctx` is `finalIndex adm`. -/
theorem finalRow_eq (hp : ctx.PublicAgrees adm) :
    ∃ h : finalIndex adm < 2 ^ logKBytecode ctx.widths,
      ctx.pub.finalRow = some ⟨finalIndex adm, h⟩ := by
  obtain ⟨-, hf, hb⟩ := pub_words hp
  obtain ⟨h₁, h₂, h₃⟩ := adm.finalChecked
  have hlt : finalIndex adm < 2 ^ logKBytecode ctx.widths := by
    rw [hp.widths, adm.bytecode]
    exact h₃
  refine ⟨hlt, ?_⟩
  unfold PublicRows.finalRow
  split
  · simp only [hf, hb, UInt64.toNat_toBitVec, finalIndex]
  · rename_i hn
    exact absurd (by simpa only [hf, hb, UInt64.toNat_toBitVec] using ⟨h₁, h₂, hlt⟩) hn

/-- Under `PublicAgrees`, $\mathrm{eq}(a_{\mathrm{bc}}, f)$ at the runtime final index is the
spec's `eqFinal`. -/
theorem eqAt_finalIndex (hp : ctx.PublicAgrees adm) :
    EvalContext.eqAt ctx.aBc (finalIndex adm) = BytecodeAddressDerived.value ctx .eqFinal := by
  obtain ⟨hlt, hf⟩ := finalRow_eq hp
  simp only [BytecodeAddressDerived.value, hf, EvalContext.eqAt, Nat.mod_eq_of_lt hlt]

/-- The member's input expression. -/
theorem ev_input (adm : Admitted) {a logT : Nat} (ctx : EvalContext F128) (i : In a logT) :
    ev ctx (member adm).input (resolve adm i) =
      ctx.γBc .imm * i.values.imm + ctx.γBc .fallThroughPC * i.values.fallThroughPC +
        ctx.γBc .pcPlusImm * i.values.pcPlusImm + ctx.γBc .pc * i.values.pc +
        ctx.γBc .variant * i.values.variant + ctx.γBc .shiftKind * i.values.shiftKind +
        ctx.γBc .accessKind * i.values.accessKind + ctx.γBc .keyKind * i.values.keyKind +
        ctx.γBc .branch * i.values.branch + ctx.γBc .rs1Ra * i.values.rs1Ra +
        ctx.γBc .rs2Ra * i.values.rs2Ra + ctx.γBc .rdWaRead * i.values.rdWaRead +
        ctx.γBc .rdWaWrite * i.values.rdWaWrite + ctx.γBc .store * i.values.store +
        ctx.γBc .next * i.values.nextPC + ctx.γBc .entry * lift ctx.pub.entry ctx.p +
        ctx.γBc .next * ((∏ j, ctx.r₃ j) * lift ctx.pub.final ctx.p) + ctx.γBc .kappa := by
  simp only [ev, member, Batches.MemberSpec.place,
    Batches.bytecodeReadAddressMember, Batches.expr, Batches.virt, Expr.eval, Term.eval,
    List.map_cons, List.map_nil, List.cons_append, List.nil_append, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, resolve, challenge_value,
    ChallengeId.modelled, ↓reduceIte, derived_entryPc, derived_finalPc]
  ring

/-- The member's output expression: the address claim plus $\kappa \cdot \mathrm{eqFinal}$ times
the sum of the 45 variant columns. -/
theorem ev_output (adm : Admitted) (ctx : EvalContext F128) {b : Nat} (o : Out b) :
    ev ctx (member adm).output o.openings =
      o.addressClaim +
        ctx.γBc .kappa * BytecodeAddressDerived.value ctx .eqFinal * laneSum o.columns := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.bytecodeReadAddressMember,
    Batches.expr, Expr.eval, List.map_cons, List.map_map, List.sum_cons]
  congr 1
  · simp [Term.eval, Batches.virt, Source.eval, Out.openings]
  · rw [laneSum, ← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun y _ => ?_)
    simp only [Function.comp_apply, Term.eval, Batches.stat, List.map_cons, List.map_nil,
      List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, Out.openings, challenge_value,
      ChallengeId.modelled, ↓reduceIte, derived_eqFinal]
    ring

/-- Under the agreements, the stage's input claim is the member's input expression. -/
theorem inputClaim_eq {i : In adm.logKRam adm.logT} {c : Draws adm.logKBytecode}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c) :
    inputClaim adm i c.γBc = ev ctx (member adm).input (resolve adm i) := by
  have hx : i.x.toArray = Array.ofFn ctx.x := by
    rw [← List.toArray_ofFn, hin.x, Vector.toArray_toList]
  have hl : ∀ U : UInt64,
      liftFast (liftTables (slicePt i.x.toArray 0 6)) U = lift U.toBitVec ctx.p := by
    intro U
    rw [hx, Exec.slicePt_ofFn]
    exact Exec.liftFast_eq _ U
  have hr : i.r₃.toList.prod = ∏ j, ctx.r₃ j := by rw [← hin.r₃, List.prod_ofFn]
  obtain ⟨he, hf, -⟩ := pub_words hctx.pub
  have hγ : ∀ k, ChallengeId.modelled (.bytecodeReadAddress k) = true → c.γBc k = ctx.γBc k :=
    fun k hk => (hctx.γBc k hk).symm
  rw [ev_input, inputClaim]
  simp only [hl, hr, he, hf, hγ .imm rfl, hγ .fallThroughPC rfl, hγ .pcPlusImm rfl, hγ .pc rfl,
    hγ .variant rfl, hγ .shiftKind rfl, hγ .accessKind rfl, hγ .keyKind rfl, hγ .branch rfl,
    hγ .rs1Ra rfl, hγ .rs2Ra rfl, hγ .rdWaRead rfl, hγ .rdWaWrite rfl, hγ .store rfl,
    hγ .entry rfl, hγ .next rfl, hγ .kappa rfl]

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc
-- fixes the entry used by the stage rows in `toRows_withRam`.
/-- The rows the stage builds, with the RAM fields of `ctx` replaced by theirs. Only the proofs
use it; building it is a constant number of operations, since `BytecodeRows.withRam` shares the
arrays and `PublicData.toRows` builds a record of functions. -/
abbrev stageRows (adm : Admitted) (ctx : EvalContext F128) :
    PublicRows (logKRam ctx.widths) (logKBytecode ctx.widths) :=
  (adm.program.rows.withRam adm.program.pcBase #[] default adm.program.entryPc
    adm.finalPc).toRows (logKRam ctx.widths) (logKBytecode ctx.widths)

/-- Under the agreements, the stage's executable inputs agree with `ctx`, once its RAM rows are
the stage's: the premise of the fold and column lemmas. -/
theorem rowsAgree {i : In adm.logKRam adm.logT} {c : Draws adm.logKBytecode}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c) :
    RowsAgree (c.inputs adm i) (withRam ctx (stageRows adm ctx)) where
  widths := hctx.pub.widths.symm
  lowestAddress := hctx.pub.lowestAddress.symm
  pub := toRows_withRam (ctx := ctx) hctx.pub
  x := by
    show i.x.toArray = Array.ofFn ctx.x
    rw [← List.toArray_ofFn, hin.x, Vector.toArray_toList]
  aRam := by
    show i.aRam.toArray = Array.ofFn ctx.aRam
    rw [← List.toArray_ofFn, hin.aRam, Vector.toArray_toList]
  aBc := by
    show c.rounds.toArray = Array.ofFn ctx.aBc
    rw [← List.toArray_ofFn, hctx.point, Vector.toArray_toList]
  γBc := fun k hk => (hctx.γBc k hk).symm

/-- The stage's columns are the entries of `openStaticAll`. -/
theorem columnsAt_spec {inp : Exec.Inputs F128} {u : Array F128}
    (hu : u.size = inp.widths.logKBytecode) (y : Fin 256) :
    (openStaticAll inp u).map (·[y.val]!) = some (columnsAt inp u)[y] := by
  unfold columnsAt
  cases h : openStaticAll inp u with
  | none =>
    unfold openStaticAll at h
    rw [ite_eq_left hu] at h
    cases h
  | some a => simp

end Spec

/-- The columns of the runtime sheet are the spec's static openings. -/
private theorem columnsAt_opening {inp : Exec.Inputs F128} {ctx : EvalContext F128}
    {u : Array F128} (h : RowsAgree inp ctx) (hb : Exec.BytecodeFits ctx.widths)
    (hu : u = Array.ofFn ctx.aBc) (y : Fin 256) :
    specOpening (StaticPolynomial.table ctx (.bytecodeColumn y.val)) (Array.ofFn ctx.aBc) =
      some (columnsAt inp u)[y] := by
  rw [← hu, ← openStaticAll_spec h hb]
  exact columnsAt_spec (by rw [hu, Array.size_ofFn, h.logKBytecode]) y

/-- The points, draws and admitted bytecode rows of a replay. The replay proof only uses the
bytecode fields. Building the context takes a constant number of operations. -/
private def replayContext (adm : Admitted) (i : In adm.logKRam adm.logT)
    (c : Draws adm.logKBytecode) : EvalContext F128 where
  logT := adm.logT
  widths := adm.widths
  dims := adm.dims
  pub := (c.inputs adm i).pub.toRows adm.logKRam adm.logKBytecode
  inputRam _ := 0
  protectedWords := []
  lowestAddress := adm.lowestAddress.toBitVec
  encoded := ⟨adm.encoded.invalid, adm.encoded.kinds, adm.encoded.registers,
    adm.encoded.target, adm.encoded.window⟩
  pcRange := ⟨adm.pcRange.aligned, adm.pcRange.fits⟩
  θ := theta
  τ _ := 0
  ρ₁ _ := 0
  r₁ _ := 0
  x j := i.x[j]
  r₃ j := i.r₃[j]
  τOut _ := 0
  aRam j := i.aRam[j]
  r₄ _ := 0
  r₅ _ := 0
  aBc j := c.rounds[j]
  r₆ _ := 0
  laneA := 0
  laneB := 0
  γRead _ := 0
  γProtect := 0
  γRamVal _ := 0
  γBc := c.γBc
  γRamRa _ := 0
  δ _ := 0
  μ _ := 0

private theorem replay_folds_agree (adm : Admitted) (i : In adm.logKRam adm.logT)
    (c : Draws adm.logKBytecode) :
    foldsFromColumns (c.inputs adm i) (fun y => (columnsAt (c.inputs adm i) c.rounds.toArray)[y]) =
      foldsOf (c.inputs adm i) := by
  let ctx := replayContext adm i c
  have array_eq {n : Nat} (v : Vector F128 n) :
      v.toArray = Array.ofFn (fun j : Fin n => v[j]) :=
    (congrArg Vector.toArray (Vector.ofFn_getElem (xs := v))).symm
  have hR : RowsAgree (c.inputs adm i) ctx :=
    { widths := Exec.Widths.toChunkWidths_ofChunkWidths _
      lowestAddress := rfl
      pub := rfl
      x := array_eq i.x
      aRam := array_eq i.aRam
      aBc := array_eq c.rounds
      γBc := fun _ _ => rfl }
  let cols := columnsAt (c.inputs adm i) c.rounds.toArray
  have hc (y : Fin 256) :
      cols[y] = EvalContext.mleAt ctx.aBc (fun k => sheetRow ctx.lowestAddress ctx.pub k y) :=
    Option.some.inj ((columnsAt_opening hR adm.bytecodeFits hR.aBc y).symm.trans
      (bytecodeColumn_specOpening ctx y))
  have hf := foldsFromColumns_eq hR (fun y => cols[y]) hc
  apply Vector.ext
  intro j hj
  rw [foldsOf, Vector.getElem_ofFn, ← hf, getElem!_pos]
  rfl

/-- An accepting replay passed the halt check and the rounds, and its carried folds equal the
row-based folds at the round point. -/
theorem run_replay {adm : Admitted} {i : In adm.logKRam adm.logT} {m : Msg adm.logKBytecode}
    {c : Draws adm.logKBytecode} {o : Out adm.logKBytecode} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    haltCheck adm = true ∧
    (∃ cs₁ cs₂, (rounds (ε := StageError) adm.logKBytecode 2 (c.β * inputClaim adm i c.γBc)
        m.rounds m.nonces).runReplay cs₁ =
        .ok ((expected adm (c.γBc .kappa) c.β m.addressClaim c.rounds
          (columnsAt (c.inputs adm i) c.rounds.toArray), c.rounds), cs₂)) ∧
      o.addressClaim = m.addressClaim ∧ o.columns = columnsAt (c.inputs adm i) c.rounds.toArray ∧
      o.aBc = c.rounds ∧ o.folds = foldsOf (c.inputs adm i) := by
  obtain ⟨hh, hr, ha, hcols, hp, hf⟩ := run_replay_columns h
  exact ⟨hh, hr, ha, hcols, hp, hf.trans (replay_folds_agree adm i c)⟩

/-- **The stage theorem.** If `run` accepts on the replay of `cs`, then at the drawn challenges
the round claims form a chain from β times the member's input expression to β times its output
expression at the wire address claim and the computed columns; the member spans the batch, so the
scale is the empty product; the member has no alias; the address claim and every column open at
the round point; and the folds and columns are the spec's (`CarriedOut.Agrees`). With one member
the sums of the general statement have one term. No premise bounds `USize.size` beyond what
admission gives. -/
theorem run_sound (adm : Admitted) (i : In adm.logKRam adm.logT) (m : Msg adm.logKBytecode)
    (ctx : EvalContext F128) {c : Draws adm.logKBytecode} {o : Out adm.logKBytecode}
    {cs rest : List F128} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims adm i m c) m.rounds c.rounds ∧
    claims adm i m c 0 = c.β * ev ctx (member adm).input (resolve adm i) ∧
    claims adm i m c (Fin.last _) = c.β *
        (∏ j ∈ Finset.univ.filter (fun j : Fin adm.logKBytecode => ¬ inWindow (member adm) j),
          (1 + c.rounds[j])) *
        ev ctx (member adm).output o.openings ∧
    (∀ p ∈ (member adm).aliases, o.openings p.1 = o.openings p.2) ∧
    (∀ q ∈ pointIds (member adm), o.point q = pointMap q (slice (member adm) c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨-, ⟨cs₁, cs₂, hr⟩, ha, hcol, hp, hf⟩ := run_replay h
  have hR := rowsAgree hin hctx
  have hb : Exec.BytecodeFits ctx.widths := by
    rw [hctx.pub.widths]
    exact adm.bytecodeFits
  have hu : c.rounds.toArray = Array.ofFn ctx.aBc := by
    rw [← List.toArray_ofFn, hctx.point, Vector.toArray_toList]
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, ?_, ⟨?_, ?_⟩⟩
  · rw [claims, claimChain_zero, inputClaim_eq hin hctx]
  · rw [filter_not_inWindow (member_offset adm) (member_rounds adm), claims,
      rounds_claimChain hr, Finset.prod_empty, ev_output, ha, hcol, expected, hu,
      Exec.eqIndex_ofFn, eqAt_finalIndex hctx.pub, hctx.γBc .kappa rfl]
    ring
  · intro p hp
    simp [member, Batches.MemberSpec.place, Batches.bytecodeReadAddressMember] at hp
  · intro q _
    simp only [Out.point, pointMap, hp, slice_whole _ (member_offset adm) (member_rounds adm)]
  · rw [hf, foldsOf, bytecodeFolds_eq hR, bytecodeFolds_withRam]
    ext k hk
    simp only [Vector.getElem_ofFn]
    interval_cases k <;> rfl
  · intro y
    rw [← hu, ← table_withRam ctx (stageRows adm ctx), ← openStaticAll_spec hR hb, hcol]
    exact columnsAt_spec (by simp [Draws.inputs, execInputs]; rfl) y

/-- Every registered static column of an accepting run opens at the round challenges. -/
theorem run_column_point {adm : Admitted} {i : In adm.logKRam adm.logT} {m : Msg adm.logKBytecode}
    {c : Draws adm.logKBytecode} {o : Out adm.logKBytecode} {cs rest : List F128}
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) (y : Fin Layout.width) :
    o.point ⟨.static (.bytecodeColumn y.val), .bytecodeReadAddress⟩ = some c.rounds.toArray := by
  obtain ⟨_, _, _, _, hp, _⟩ := run_replay h
  rw [o.point_column y, hp]

end BinaryJoltQed.Verifier.Stages.Memory.Bytecode
