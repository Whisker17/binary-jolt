import BinaryJoltQed.Exec.Defs.Chunks
import BinaryJoltQed.Exec.Defs.Routers
import BinaryJoltQed.Exec.Defs.SparseIo

/-!
# Derived values, bytecode folds and challenge values

The runtime values the verifier computes from the points, the draws and the public data, over any
type with the core arithmetic classes and with no Mathlib: the five bytecode folds `bytecodeFolds`
(one `mle` pass per `CycleWeight` over the public rows, with the selector factors read through `eq`
tables of slices of $x$), the router-cycle weights `wordWeight` and `oneWeight`, the bytecode-cycle
weight `cycleWeight`, the bit-reduction weight `bitsColumnWeight`, the sparse RAM evaluations,
the mirror input `mirrorInput`, `derivedValue` and `challengeValue`. `derivedValue`
is zero on every id outside the base path, and its fold ids read the folds that the caller computes
once. The RAM evaluations use a closed form for the I/O mask and sparse sums for the public
I/O and input words. The verifier stages use split address weights in
`Verifier/Stages/Memory/Words.lean`, as in
`crates/binary-jolt-verifier/src/public/ram_init.rs::SplitAddressWeights::new`.
`Exec/Derived.lean` and
`Exec/DerivedFolds.lean` prove each definition equal to the spec under `Inputs.Represents`.

In detail:

- `eqPts`, `eqIndex`, `slicePt`: $\mathrm{eq}(u,v)$ in one pass (`ltEqFast`), $\mathrm{eq}(u,k)$
  at the low-first bits of an integer `k` (Rust `points::eq_index`,
  `crates/binary-jolt-verifier/src/points.rs::eq_index`), and the slice $u_{l:l+w}$ zero past the
  end of `u`.
- `bytecodeFolds inp`: the five public bytecode folds $h_e=H_e(a_{\rm bc})$ in Rust's
  `CycleWeight` order (router, read, value, entry, next;
  `crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`), the argument `openBytecodeClaim` takes.
- `derivedValue inp routes folds d`: the value of every derived id, zero on the ids outside the
  base path, as `DerivedId.value` is. The fold ids read the carried `folds`, which the caller
  computes once as `bytecodeFolds inp`.
- `challengeValue pts c`: the coefficient of every challenge id, zero on the ids outside the base
  path, as `ChallengeId.value` is.

The extensions over the $2^b$ bytecode rows use the fold `mle`, whose correctness needs only
$2^n\le$ `USize.size`; the `eq`-table kernels need $2^n<$ `USize.size`.

The RAM values `IoMask`, `ValIo` and `RamInitialInput` read the public I/O and the input words in
Rust's sparse form (`PublicData.io`, `Inputs.inputWords` in `Exec/Defs/Input.lean`; Rust's
`crates/jolt-program/src/preprocess/public_io.rs::PublicIoMemory`,
`crates/jolt-program/src/preprocess/public_io.rs::PublicMemorySegment` and
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`) through
`ioMaskEval`, `valIoEval` and `inputWordsEval` of `Exec/Defs/SparseIo.lean`: the mask in closed
form from the two interval ends, and the words as sums over the words with the weight
$\mathrm{eq}(a_{\rm ram},k)$ as `eqIndex`, with no table over the $2^a$ RAM words. That module
states their cost.

This module imports only core and the generated id enums, through `Exec/Defs/Fetched.lean`,
`Exec/Defs/Routers.lean` and `Exec/Defs/SparseIo.lean`.
-/

namespace BinaryJoltQed.Exec

open Protocol

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-! ## Points -/

/-- The slice $u_{l:l+w}$, zero past the end of `u` (`EvalContext.slice`). -/
def slicePt (u : Array α) (l w : Nat) : Array α := Array.ofFn (n := w) fun i => u.getD (l + i.val) 0

/-- The low-first bits of `k`, `n` coordinates, as field elements. -/
def bitPoint (n k : Nat) : List α := List.ofFn (n := n) fun i => if k.testBit i.val then 1 else 0

/-- $\mathrm{eq}(u,v)=\prod_i(1+u_i+v_i)$ in one pass (Rust `points::eq`,
`crates/binary-jolt-verifier/src/points.rs::eq`). -/
def eqPts (u v : Array α) : α := (ltEqFast u.toList v.toList).2

/-- $\mathrm{eq}(u,k)$ at the low-first bits of `k` below $2^{|u|}$ (Rust `points::eq_index`,
`crates/binary-jolt-verifier/src/points.rs::eq_index`, which rejects a larger `k`; the spec's
`EvalContext.eqAt` reads `k` modulo $2^{|u|}$, and so does this). -/
def eqIndex (u : Array α) (k : Nat) : α := (ltEqFast u.toList (bitPoint u.size k)).2

/-! ## The bytecode folds -/

/-- The five public bytecode folds $h_e=\sum_k\mathrm{eq}(a_{\rm bc},k)H_e[k]$ in Rust's
`CycleWeight` order (router, read, value, entry, next;
`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`). Each row combines, under the draws `γBc`,
the word lifts at $p=x_{0:6}$ (through one set of byte tables), the kind selectors at the
kind-factor slices $x_{10:16}$, $x_{12:15}$, $x_{11:15}$, $x_{14:17}$, the register selectors at
$a_{\rm reg}=(a_{\rm ram})_{a-5:a}$ and the flags. Rust: `BytecodeWeights::from_columns`
(`crates/binary-jolt-verifier/src/public/bytecode.rs::from_columns`). -/
def bytecodeFolds (inp : Inputs α) : Array α :=
  let pts := inp.points
  let d := inp.pub
  let γ := pts.γBc
  let tab := liftTables (slicePt pts.x 0 6)
  let eV := eqTable (slicePt pts.x 10 6)
  let eS := eqTable (slicePt pts.x 12 3)
  let eA := eqTable (slicePt pts.x 11 4)
  let eK := eqTable (slicePt pts.x 14 3)
  let eR := eqTable (slicePt pts.aRam (inp.widths.logKRam - 5) 5)
  let fold (row : Nat → α) : α :=
    mle pts.aBc (Array.ofFn (n := 2 ^ inp.widths.logKBytecode) fun k => row k.val)
  let word (a : Array UInt64) (k : Nat) : α := liftFast tab (a.getD k 0)
  let sel (e : Array α) (a : Array UInt64) (k : Nat) : α := mleBool e (bitOf (a.getD k 0))
  let flag (k q : Nat) : α := if flagOf (d.flags.getD k 0) q then 1 else 0
  #[fold (fun k =>
      γ .imm * word d.imm k + γ .fallThroughPC * liftFast tab (rowPc d k + 4) +
        γ .pcPlusImm * word d.pcImm k + γ .pc * liftFast tab (rowPc d k) +
        γ .variant * sel eV d.variant k + γ .shiftKind * sel eS d.shiftKind k +
        γ .accessKind * sel eA d.accessKind k + γ .keyKind * sel eK d.keyKind k +
        γ .branch * flag k 0),
    fold (fun k =>
      γ .rs1Ra * sel eR d.rs1Ra k + γ .rs2Ra * sel eR d.rs2Ra k + γ .rdWaRead * sel eR d.rdWa k),
    fold (fun k => γ .rdWaWrite * sel eR d.rdWa k + γ .store * flag k 1),
    fold (fun k => γ .entry * liftFast tab (rowPc d k)),
    fold (fun k => γ .next * liftFast tab (rowPc d k))]

/-- The index of a cycle weight in `CycleWeight` order. -/
def cycleIdx : CycleWeight → Nat
  | .router => 0
  | .read => 1
  | .val => 2
  | .entry => 3
  | .next => 4

/-! ## Derived values -/

section Derived

variable (inp : Inputs α)

/-- The router-cycle word weight $\mathrm{eq}(x_{\rm word},n)$ (Rust `CycleGeometry::new`,
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::new`;
`EvalContext.wordWeight`). The word slots $x_{\rm word}$ (`word_slots_for`,
`crates/binary-jolt-verifier/src/public/routes.rs::word_slots_for`) start above the six bit slots
and the `Pos` digits the router reads (`word_start`, `public/routes.rs::pos_start`,
`public/routes.rs::word_start`), three slots per digit (`Layout::POS_RA`,
`crates/binary-jolt-arith/src/layout.rs::POS_RA`). They are `VARIANT_WORD_BITS = 4` wide for the
variant router and otherwise the bit width of the router's source-word count (`word_bits`,
`public/routes.rs::VARIANT_WORD_BITS`, `public/routes.rs::word_bits`; the words at
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for`). -/
def wordWeight (r : Router) (n : Nat) : α :=
  let x := inp.points.x
  match r with
  | .variant => eqIndex (slicePt x 6 4) n
  | .shift => 0
  | .memory => if n < 2 then eqIndex (slicePt x 9 1) n else 0
  | .compare => if n < 3 then eqIndex (slicePt x 12 2) n else 0
  | .branch => if n < 2 then eqIndex (slicePt x 6 1) n else 0

/-- The router-cycle constant-one weight (`CycleGeometry::new`,
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::new`;
`EvalContext.oneWeight`). The variant router reads it at source index `VARIANT_ONE_SOURCE = 768`
over its ten source slots
(`crates/binary-jolt-verifier/src/public/routes/source_list.rs::VARIANT_ONE_SOURCE`), and the
compare router at bit 0 of word 3, the `One` word (`source_list.rs::source_words_for`). -/
def oneWeight : Router → α
  | .variant => eqIndex (slicePt inp.points.x 0 10) 768
  | .shift => 0
  | .memory => 0
  | .compare => eqIndex (slicePt inp.points.x 0 6) 0 * eqIndex (slicePt inp.points.x 12 2) 3
  | .branch => 0

/-- The cycle weight $E_e(r_6)$ (Rust `BytecodeReadCycle::weight`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bytecode_read_cycle.rs::weight`;
`EvalContext.cycleWeight`). -/
def cycleWeight : CycleWeight → α
  | .router => eqPts inp.points.r₃ inp.points.r₆
  | .read => eqPts inp.points.r₄ inp.points.r₆
  | .val => eqPts inp.points.r₅ inp.points.r₆
  | .entry => eqIndex inp.points.r₆ 0
  | .next => nextFast inp.points.r₃.toList inp.points.r₆.toList

/-- The checked final row $(\mathrm{final}-\mathrm{pc}_{\rm base})/4$, or `none` when
$\mathrm{final}$ is misaligned, below the base or past $2^b$ rows (Rust `check_final_pc`,
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`; `PublicRows.finalRow`). -/
def finalRow (d : PublicData) (b : Nat) : Option Nat :=
  let f := d.final.toNat
  let s := d.pcBase.toNat
  if f % 4 = 0 ∧ s ≤ f ∧ (f - s) / 4 < 2 ^ b then some ((f - s) / 4) else none

/-- The committed-functional weight of column `y` (Rust `BitsReduction::column_weights`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::column_weights`;
`EvalContext.bitsColumnWeight`). The Variant columns end at `variantEnd`, the column after the
last RAM chunk (`Widths.variantEnd`), the position chunks start at $66+7d$ and `ShouldBranch` is
column 64. -/
def bitsColumnWeight (y : Nat) : α :=
  let pts := inp.points
  let cycle₃ := eqPts pts.r₃ pts.r₆
  let pos (d : Nat) (c : BitsReductionChallenge) : α :=
    let s := 66 + 7 * d
    if s ≤ y ∧ y < s + 7 then
      pts.δ c * cycle₃ *
        (eqIndex (slicePt pts.x (6 + 3 * d) 3) (y + 1 - s) + eqIndex (slicePt pts.x (6 + 3 * d) 3) 0)
    else 0
  (if y < inp.widths.variantEnd then
      pts.δ .variantBits * cycle₃ * eqIndex (slicePt pts.x 0 10) (512 + y) else 0) +
    pos 0 .posRa0 + pos 1 .posRa1 +
    (if y = 64 then pts.δ .shouldBranch * cycle₃ else 0) +
    (if y < 64 then pts.δ .inc * eqPts pts.r₅ pts.r₆ * eqIndex (slicePt pts.x 0 6) y else 0)

/-- Consecutive slices of `u` of widths `ws` from offset `o`, zero past the end of `u`
(`EvalContext.chunkPoints`). -/
def chunkPointsAt (u : Array α) : List Nat → Nat → List (List α)
  | [], _ => []
  | w :: ws, o => ((List.range w).map fun i => u.getD (o + i) 0) :: chunkPointsAt u ws (o + w)

/-- The mirror input $\sum_c\mu_c\prod_h u_h(1+u_h)$ over the chunks in constraint order:
bytecode chunks at the slices of $a_{\rm bc}$, RAM chunks at the slices of $a_{\rm ram}$, then
$p_0=x_{6:9}$ and $p_1=x_{9:12}$ (Rust `ChunkMirror::mirror_input`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::mirror_input`;
`EvalContext.mirrorInput`). -/
def mirrorInput : α :=
  let pts := inp.points
  let points := chunkPointsAt pts.aBc inp.widths.bytecode 0 ++
    chunkPointsAt pts.aRam inp.widths.ram 0 ++
    [(slicePt pts.x 6 3).toList, (slicePt pts.x 9 3).toList]
  ((certifiedPoints inp.widths.constraintChunks points).zipIdx.map fun (u, c) =>
    pts.μ.getD c 0 * (u.map fun a => a * (1 + a)).prod).sum

/-- The value of a derived id: the formula of `DerivedId.value` on the base-path ids, through
the kernels, and zero on every other id. `routes r` are the route entries of router `r`, which
the caller passes as `Routes.canonical` of the layout and lowest address (`RoutesAre`). `folds`
are the five bytecode folds in `CycleWeight` order, which the caller computes once as
`bytecodeFolds inp`: Rust computes them in `memory.bytecode`
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish`) and passes them to
`reduce.cycles` (`stages/reduce/cycles/verify.rs::from_upstream`). Rust
computes each value in the `derive_input_term` and `derive_output_term` of its relation
(`crates/binary-jolt-verifier/src/stages/*/*/*.rs`). The `IoMask` arm costs $O(a)$. The `ValIo`
and `RamInitialInput` arms build the byte tables of $x_{0:6}$ with `liftTables` (2048 entries, a fixed
cost) and then cost $O((a+1)W+S)$ and $O((a+1)W)$ for $W$ words in $S$ segments, as
`Exec/Defs/SparseIo.lean` states. The `ProtectionWeight` arm costs $O(aP)$ for $P$ protected
intervals (`protectionMask`, two `maskBelow` passes per interval) and one multiplication, and the
`EqReadCycle` arm costs $O(t)$ (one `eqPts` pass over $r_4$ and $r_5$). -/
def derivedValue (routes : Router → List Routes.Entry) (folds : Array α) : DerivedId → α
  | .spartanOuter .eqTau => eqPts inp.points.τ (inp.points.ρ₁ ++ inp.points.r₁)
  | .routerShort (.routeWeight r) => routeWeight inp.points r (routes r)
  | .routerShort .controlOne => columnWeight inp.points (eqTable inp.points.ρ₁) Lane.controlResidualColumn
  | .routerCycle _ .eqCycle => eqPts inp.points.r₁ inp.points.r₃
  | .routerCycle r (.wordWeight n) => if n < 8 then wordWeight inp r n else 0
  | .routerCycle r .oneWeight => oneWeight inp r
  | .routerCycle _ (.countWeight _) => 0
  | .registersReadChecking .eqCycle => eqPts inp.points.r₃ inp.points.r₄
  | .registersReadChecking .rs1Domain => 0
  | .registersReadChecking .portTargets => 0
  | .registersReadChecking .portProtect => 0
  | .ramReadChecking .eqCycle => eqPts inp.points.r₃ inp.points.r₄
  | .ramReadChecking .rs1Domain => 0
  | .ramReadChecking .portTargets => 0
  | .ramReadChecking .portProtect => 0
  | .ramOutputCheck .eqTau => eqPts inp.points.τOut inp.points.aRam
  | .ramOutputCheck .ioMask => ioMaskEval inp.points.aRam inp.pub.io
  | .ramOutputCheck .valIo =>
    valIoEval inp.widths.logKRam (eqIndex inp.points.aRam) (liftTables (slicePt inp.points.x 0 6))
      inp.pub.io
  | .registersValEvaluation .lt => ltFast inp.points.r₅.toList inp.points.r₄.toList
  | .registersValEvaluation .registersInitial => 0
  | .registersValEvaluation .registersFinal => 0
  | .ramValEvaluation .lt => ltFast inp.points.r₅.toList inp.points.r₄.toList
  | .ramValEvaluation .ramInitialInput =>
    inputWordsEval inp.widths.logKRam (eqIndex inp.points.aRam)
      (liftTables (slicePt inp.points.x 0 6)) inp.inputWords
  | .ramValEvaluation .protectionWeight =>
    inp.points.γProtect * protectionMask inp.points.aRam inp.protectedWords
  | .ramValEvaluation .eqReadCycle => eqPts inp.points.r₄ inp.points.r₅
  | .ramValEvaluation _ => 0
  | .bytecodeReadAddress .entryPc => liftFast (liftTables (slicePt inp.points.x 0 6)) inp.pub.entry
  | .bytecodeReadAddress .finalPc =>
    inp.points.r₃.toList.prod * liftFast (liftTables (slicePt inp.points.x 0 6)) inp.pub.final
  | .bytecodeReadAddress .eqFinal =>
    match finalRow inp.pub inp.widths.logKBytecode with
    | some f => eqIndex inp.points.aBc f
    | none => 0
  | .bytecodeReadAddress (.haltCoefficient _) => 0
  | .bytecodeReadAddress .straddleFold => 0
  | .bytecodeReadCycle (.bytecodeFold w) => folds.getD (cycleIdx w) 0
  | .bytecodeReadCycle (.weight w) => cycleWeight inp w
  | .bytecodeReadCycle _ => 0
  | .ramRaProduct .eqRead => eqPts inp.points.r₄ inp.points.r₆
  | .ramRaProduct .eqVal => eqPts inp.points.r₅ inp.points.r₆
  | .bitsReduction (.posZero i) =>
    if i < 2 then eqIndex (slicePt inp.points.x (6 + 3 * i) 3) 0 else 0
  | .bitsReduction (.columnWeight y) => if y < 256 then bitsColumnWeight inp y else 0
  | .bitsReduction .straddleColumns => 0
  | .imageInitEval _ => 0
  | .chunkMirror .mirrorInput => mirrorInput inp
  | .chunkMirror .eqCycle => eqPts inp.points.r₃ inp.points.r₆
  | .chunkMirror (.mirrorWeight c) =>
    if c < (certifiedIndices inp.widths.constraintChunks).length then inp.points.μ.getD c 0
    else 0
  | .linkCycleGf _ => 0
  | .linkCycleCl _ => 0

end Derived

/-! ## Challenge values -/

/-- The coefficient of a challenge id: the runtime draw it names on the base-path ids, the
Single-mode register value coefficients $(1,0)$ (Rust
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::draw_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RegistersValEvaluation::derive_input_term`),
and zero on every other id, as `ChallengeId.value` is. -/
def challengeValue (pts : Points α) : ChallengeId → α
  | .routerShort .laneA => pts.laneA
  | .routerShort .laneB => pts.laneB
  | .registersReadChecking .rs1 => pts.γRead .rs1
  | .registersReadChecking .rs2 => pts.γRead .rs2
  | .registersReadChecking .rd => pts.γRead .rd
  | .registersReadChecking .rs1Hi | .registersReadChecking .rs2Hi | .registersReadChecking .rdHi => 0
  | .ramValEvaluation c => pts.γRamVal c
  | .bytecodeReadAddress (.consumer _) => 0
  | .bytecodeReadAddress .capture => 0
  | .bytecodeReadAddress c => pts.γBc c
  | .ramRaProduct c => pts.γRamRa c
  | .bitsReduction .incLink => 0
  | .bitsReduction .bridge => 0
  | .bitsReduction c => pts.δ c
  | .registersValEvaluation .val => 1
  | .registersValEvaluation .final => 0
  | .linkCycleGf _ => 0
  | .linkCycleCl _ => 0
  | .linkCycleKeccak _ => 0

end BinaryJoltQed.Exec
