import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Exec.Defs.Derived
import BinaryJoltQed.Tests.Protocol.BytecodeFolds

/-!
# Runtime derived values against Rust and the spec

Seven `#guard` tests of the runtime derived values. Three are against Rust: the runtime
`bytecodeFolds` and `eqFinal` on tables `B`, `C` and `D` of `Tests/Protocol/BytecodeFolds.lean`,
at the same seeded points and coefficients, give the values Rust gives there:
`BytecodeWeights::from_columns` after `BytecodeReadAddress::public_weights`
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish`) and `eq_final`
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::eq_final`). The public
rows reach the executable as the packed `PublicData` masks that `pubOf` builds from the generated
rows. Four are against the spec, on table `C` with every point and coefficient seeded, seeded RAM
data with the I/O and input words in Rust's sparse form (described at `maskS` below; the segments
of `crates/jolt-program/src/preprocess/public_io.rs::PublicIoMemory` and the pairs of
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`) and a seeded
entry PC. The first checks that the compared ids are modelled and the
sample of unmodelled ids is not, and the second that the spec is zero on exactly the expected
ids, so that the seeds are not degenerate. The third checks that the runtime `derivedValue`
(with the canonical routes) agrees with `DerivedId.value` on every modelled id but the five
bytecode folds, which the Rust tests cover, and the five route weights, whose dense spec sum is
too slow for the interpreter, and on a sample of unmodelled ids. The fourth checks that
`challengeValue` agrees with `ChallengeId.value` on every modelled challenge id and a sample of
unmodelled ones. These are the executable instances of `derivedValue_eq` and
`challengeValue_eq`.

The module reads no fixture. `Tests/Exec/RouteWeights.lean` checks the runtime route weights
against Rust's. `fixtures/derived_values.json` records Rust's other derived values, and
`Tests/Verifier/DerivedValues.lean` reads it and checks the shape of its records.
`Tests/Exec/SparseIoValues.lean` compares the runtime `IoMask`, `ValIo` and `RamInitialInput` with
Rust's values there; no test compares the other values with `derivedValue` yet.
-/

namespace BinaryJoltQed.Tests.Exec.Derived

open BinaryJoltQed BinaryJoltQed.Exec BinaryJoltQed.Protocol BF128Ghash
open BinaryJoltQed.Tests.Protocol.Bytecode

/-! ## Inputs from a spec context -/

/-- The bit mask of an optional digit. -/
def digitMask : Option Nat → UInt64
  | some s => 1 <<< s.toUInt64
  | none => 0

/-- The bit mask of one name of a valid row, zero on an invalid row. -/
def nameMask (r : Row) (n : Nat) : UInt64 := if r.valid then 1 <<< n.toUInt64 else 0

/-- The packed public data of a table with these rows, base and final PC, and RAM columns. -/
def pubOf (pcBase final : BitVec 64) (rows : List Row) (io : IoMemory := default)
    (entry : BitVec 64 := 0) : PublicData where
  pcBase := .ofBitVec pcBase
  imm := (rows.map fun r => UInt64.ofBitVec r.imm).toArray
  pcImm := (rows.map fun r => UInt64.ofBitVec r.pcImm).toArray
  variant := (rows.map fun r => nameMask r r.selector.val).toArray
  shiftKind := (rows.map fun r => digitMask r.shift).toArray
  accessKind := (rows.map fun r => digitMask r.access).toArray
  keyKind := (rows.map fun r => digitMask r.key).toArray
  rs1Ra := (rows.map fun r => nameMask r r.rs1.val).toArray
  rs2Ra := (rows.map fun r => nameMask r r.rs2.val).toArray
  rdWa := (rows.map fun r => nameMask r r.rd.val).toArray
  flags := (rows.map fun r =>
    (if r.branch then 1 else 0) ||| (if r.store then 2 else 0) ||| (if r.valid then 4 else 0)).toArray
  initialRam := #[]
  io
  entry := .ofBitVec entry
  final := .ofBitVec final

/-- The points and coefficients of a spec context, as the decoder would read them. -/
def pointsOf (ctx : EvalContext F) : Points F where
  θ := ctx.θ
  τ := Array.ofFn ctx.τ
  ρ₁ := Array.ofFn ctx.ρ₁
  r₁ := Array.ofFn ctx.r₁
  x := Array.ofFn ctx.x
  r₃ := Array.ofFn ctx.r₃
  τOut := Array.ofFn ctx.τOut
  aRam := Array.ofFn ctx.aRam
  r₄ := Array.ofFn ctx.r₄
  r₅ := Array.ofFn ctx.r₅
  aBc := Array.ofFn ctx.aBc
  r₆ := Array.ofFn ctx.r₆
  laneA := ctx.laneA
  laneB := ctx.laneB
  γRead := ctx.γRead
  γProtect := ctx.γProtect
  γRamVal := ctx.γRamVal
  γBc := ctx.γBc
  γRamRa := ctx.γRamRa
  δ := ctx.δ
  μ := Array.ofFn (n := (certifiedIndices (Layout.constraintChunks ctx.widths)).length) fun c => ctx.μ c.val

/-- The inputs of a spec context with public data `pub` and input words `inputWords`. -/
def inputsOf (ctx : EvalContext F) (pub : PublicData)
    (inputWords : Array (UInt64 × UInt64) := #[]) : Inputs F where
  logT := ctx.logT
  widths := .ofChunkWidths ctx.widths
  lowestAddress := .ofBitVec ctx.lowestAddress
  committed := ⟨.empty⟩
  pub
  inputWords
  protectedWords := ctx.protectedWords
  points := pointsOf ctx

/-- The canonical routes of the inputs' own layout and lowest address. -/
def routesOf (inp : Inputs F) (r : Router) : List Routes.Entry :=
  Routes.canonical ⟨inp.widths.toChunkWidths, inp.lowestAddress.toNat⟩ r.toLane

/-- The runtime values of the five fold ids in Rust's `CycleWeight` order and of `eqFinal` of a
table, as 128-bit words. The fold ids read `bytecodeFolds` through `derivedValue`, so the guards
below also check the `cycleIdx` dispatch. -/
def foldsAndFinal (ctx : EvalContext F) (pub : PublicData) : List (BitVec 128) :=
  let inp := inputsOf ctx pub
  let folds := bytecodeFolds inp
  (([.router, .read, .val, .entry, .next] : List CycleWeight).map fun w =>
      DerivedId.bytecodeReadCycle (.bytecodeFold w)) ++ [DerivedId.bytecodeReadAddress .eqFinal] |>.map
    fun d => (derivedValue inp (routesOf inp) folds d).toBitVec

/-! ## Against Rust -/

-- keep: (c) the runtime fold ids of table `B` and its `eqFinal` at row 13 against Rust;
-- mutation: swapping the `.rs1Ra` and `.rs2Ra` coefficients in `bytecodeFolds`, or the `.read`
-- and `.val` indices of `cycleIdx`, fails this guard.
#guard foldsAndFinal ctxB (pubOf tableB.pcBase tableB.final rowsB) ==
  [0x97fd73e4c9ab423f89206463c6e1f1b9#128, 0xc8a034df592b93623a7b9b663094802f#128,
   0xe92de73fc282a054c8cba05972227d05#128, 0x924db118b375002b2a56590a6980c64c#128,
   0x510077585db9425841c2cd877a74a002#128, 0xba9fa74925ab2999ff569554b1df4868#128]

-- keep: (c) table `C`, whose base wraps below zero, against Rust; mutation: replacing
-- `rowPc d k + 4` by `rowPc d k` in the router fold fails this guard.
#guard foldsAndFinal ctxC (pubOf tableC.pcBase tableC.final rowsC) ==
  [0x7298c5442dd2c1a7577968d17feca2e0#128, 0xde7b81f55965cf848a9a21c9239cd6e7#128,
   0x3800ce2e3dba7db555c45c415c7865c8#128, 0xdb748da04d503ceeb9025dd9872bf5db#128,
   0x9a59d9febbe4cd68355fe42e749f6c04#128, 0x7186d8ae672772d168b351f16091c524#128]

-- keep: (c) table `D`, with branch and store rows, against Rust; mutation: reading the store
-- flag at bit 0 instead of bit 1 fails this guard.
#guard foldsAndFinal ctxD (pubOf tableD.pcBase tableD.final rowsD) ==
  [0xfc1e19311b07d205632802307190e1df#128, 0x84746d08c0895dcc8336d3161b0e5188#128,
   0xa9e1a4dcce72efd33b35c69616a056b4#128, 0xa4e0ef52b4b70e08e8712298372f8e6b#128,
   0xce465121f59741ca853a832b9813c6c9#128, 0xd4912c1aa88acd2862d5a9cb13a447c0#128]

/-! ## Against the spec -/

/-- A seeded field element: `i + 1` times an odd 128-bit constant. -/
def seed (i : Nat) : F :=
  ofBitVec (BitVec.ofNat 128 ((i + 1) * 0x9e3779b97f4a7c15f39cc0605cedc835))

/-- A seeded point of `n` coordinates from offset `o`. -/
def seedPt (o n : Nat) : Fin n → F := fun i => seed (o + i.val)

/-- A seeded coefficient family over a type with `Repr`. -/
def seedFam {α : Type} [Repr α] (o : Nat) (c : α) : F := seed (o + (toString (repr c)).hash.toNat)

/-! The seeded RAM data of table `C`, which has $2^6$ RAM words. The I/O mask runs from word 2 to
the end of RAM, so `maskBelow` takes its constant-one branch at the mask end. The three I/O
segments hold words 3 to 12, 20 to 34 and 60 to 67, so the last one runs four words past the end
of RAM. The input words sit at every index below 50 that is 1 modulo 4, plus one word at index
100, past the end of RAM. Rust's `validate_io`
(`crates/binary-jolt-verifier/src/public/io.rs::validate_io`) and `InputEvaluation::evaluate`
(`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::evaluate`) reject the last
segment and that word; the seed checks that Lean's sums use only the words below $2^6$, as the
spec's extension does. The spec side reads the dense functions `ioMaskS`, `valIoS` and
`inputS`; the runtime reads `ioS` and `inputWordsS`. -/

/-- The seeded I/O mask interval. -/
def maskS : Nat × Nat := (2, 64)
/-- The seeded I/O segments, as (start, length). -/
def segmentsS : List (Nat × Nat) := [(3, 10), (20, 15), (60, 8)]
/-- The seeded I/O word at index `k`, inside a segment. -/
def segWordS (k : Nat) : UInt64 := .ofNat (k * 0x0123456789abcdef + 7)
/-- The seeded public I/O in the runtime's sparse form. -/
def ioS : IoMemory :=
  ⟨maskS.1, maskS.2, (segmentsS.map fun (s, n) =>
    (⟨s, ((List.range n).map fun j => segWordS (s + j)).toArray⟩ : IoSegment)).toArray⟩
/-- The dense I/O mask. -/
def ioMaskS (k : Nat) : Bool := maskS.1 ≤ k && k < maskS.2
/-- The dense I/O words. -/
def valIoS (k : Nat) : BitVec 64 :=
  if segmentsS.any fun (s, n) => s ≤ k && k < s + n then (segWordS k).toBitVec else 0
/-- The dense input words. -/
def inputS (k : Nat) : BitVec 64 :=
  if k % 4 = 1 ∧ k < 50 then BitVec.ofNat 64 ((k + 5) * 0x0fedcba987654321) else 0
/-- The seeded input words in the runtime's sparse form. -/
def inputWordsS : Array (UInt64 × UInt64) :=
  (((List.range 50).filter (· % 4 = 1)).map fun k => (k.toUInt64, UInt64.ofBitVec (inputS k))
    ).toArray.push (100, 0x1234)

/-- A seeded entry PC. -/
def entryS : BitVec 64 := 0xffffffffffffffe8#64

/-- Table `C` with the seeded RAM columns and entry PC. -/
def tableS : Tables.PublicRows (Tables.logKRam layoutC) (Tables.logKBytecode layoutC) :=
  { tableC with ioMask := fun k => ioMaskS k.val, valIo := fun k => valIoS k.val,
                 entry := entryS }

/-- The context of table `C` with every point and coefficient seeded. -/
def ctxS : EvalContext F :=
  { ctxC with
    pub := tableS
    inputRam := fun k => inputS k.val
    encoded := ⟨tableC_encoded.invalid, tableC_encoded.kinds, tableC_encoded.registers,
      tableC_encoded.target, tableC_encoded.window⟩
    pcRange := ⟨by decide, by decide⟩
    θ := seed 1
    τ := seedPt 100 _
    ρ₁ := seedPt 200 _
    r₁ := seedPt 300 _
    τOut := seedPt 400 _
    r₆ := seedPt 500 _
    laneA := seed 2
    laneB := seed 3
    γRead := seedFam 600
    γProtect := seed 1100
    protectedWords := [(1, 3), (6, 9)]
    γRamVal := seedFam 700
    γRamRa := seedFam 800
    δ := seedFam 900
    μ := fun c => seed (1000 + c) }

/-- The inputs of `ctxS`. -/
def inpS : Inputs F :=
  inputsOf ctxS (pubOf tableC.pcBase tableC.final rowsC ioS entryS) inputWordsS

/-- Every modelled derived id of table `C` but the five bytecode folds and the five route
weights. The spec's route weight is a dense sum that takes minutes per router in the
interpreter; `routeWeight_eq` (`Exec/Routers.lean`) proves the runtime one equal to it, and
`Tests/Exec/RouteWeights.lean` checks the runtime one against Rust's route weights. -/
def derivedIds : List DerivedId :=
  [.spartanOuter .eqTau, .routerShort .controlOne] ++
  ([Router.variant, .shift, .memory, .compare, .branch].flatMap fun r =>
    [DerivedId.routerCycle r .eqCycle, .routerCycle r .oneWeight] ++
      (List.range 8).map fun i => DerivedId.routerCycle r (.wordWeight i)) ++
  [.registersReadChecking .eqCycle, .ramReadChecking .eqCycle,
   .ramOutputCheck .eqTau, .ramOutputCheck .ioMask, .ramOutputCheck .valIo,
   .registersValEvaluation .lt, .registersValEvaluation .registersInitial, .registersValEvaluation .registersFinal,
   .ramValEvaluation .lt, .ramValEvaluation .ramInitialInput, .ramValEvaluation .protectionWeight,
   .ramValEvaluation .eqReadCycle,
   .bytecodeReadAddress .entryPc, .bytecodeReadAddress .finalPc, .bytecodeReadAddress .eqFinal] ++
  ([.router, .read, .val, .entry, .next].map fun w => DerivedId.bytecodeReadCycle (.weight w)) ++
  [.ramRaProduct .eqRead, .ramRaProduct .eqVal,
   .bitsReduction (.posZero 0), .bitsReduction (.posZero 1)] ++
  ((List.range 256).map fun y => DerivedId.bitsReduction (.columnWeight y)) ++
  [.chunkMirror .mirrorInput, .chunkMirror .eqCycle] ++
  ((List.range (certifiedIndices (Layout.constraintChunks layoutC)).length).map fun c =>
    DerivedId.chunkMirror (.mirrorWeight c))

/-- A sample of unmodelled derived ids, on which both sides are zero. -/
def unmodelledIds : List DerivedId :=
  [.registersReadChecking .rs1Domain, .ramReadChecking .rs1Domain, .ramValEvaluation .ramInitialSnapshot,
   .bytecodeReadAddress (.haltCoefficient 0), .bytecodeReadCycle .captureFold,
   .imageInitEval .shiftEq, .linkCycleGf (.code 0), .linkCycleCl (.code 0)]

/-- The derived ids whose runtime value differs from the spec's on `ctxS`. -/
def derivedMismatches : List DerivedId :=
  let folds := bytecodeFolds inpS
  (derivedIds ++ unmodelledIds).filter fun d =>
    derivedValue inpS (routesOf inpS) folds d != DerivedId.value ctxS d

-- keep: (c) the comparison list is the modelled ids and the sample is not; mutation: moving
-- `.bytecodeReadCycle .captureFold` into `derivedIds` fails this guard.
#guard derivedIds.all (DerivedId.modelled ctxS.widths) &&
  !unmodelledIds.any (DerivedId.modelled ctxS.widths)

/-- The ids of `derivedIds` that are zero on `ctxS`: the router-cycle weights that the spec
defines as zero (every Shift weight, the Memory, Compare and Branch word weights past their word
counts, and the Memory and Branch one weights), the Single-mode register boundaries, and the
column weights past the variant columns (95 to 255), which no chunk or variant lane reaches. -/
def zeroIds : List DerivedId :=
  ([(Router.shift, true, 0), (.memory, true, 2), (.compare, false, 3), (.branch, true, 2)].flatMap
    fun (r, one, n) => (if one then [DerivedId.routerCycle r .oneWeight] else []) ++
      (List.range' n (8 - n)).map fun i => DerivedId.routerCycle r (.wordWeight i)) ++
  [.registersValEvaluation .registersInitial, .registersValEvaluation .registersFinal] ++
  (List.range' 95 161).map fun y => .bitsReduction (.columnWeight y)

-- keep: (c) the seeded values are not degenerate: the spec is zero on `ctxS` exactly at
-- `zeroIds`; mutation: seeding `δ` with zero makes every column weight zero and fails this
-- guard.
#guard (derivedIds.filter fun d => DerivedId.value ctxS d == 0) == zeroIds

-- keep: (c) the runtime derived values against the spec on every id above; mutation: dropping
-- the `+ 1` of `y + 1 - s` in `bitsColumnWeight` fails this guard.
#guard derivedMismatches == []

/-- Every modelled challenge id. -/
def challengeIds : List ChallengeId :=
  [.routerShort .laneA, .routerShort .laneB,
   .registersReadChecking .rs1, .registersReadChecking .rs2, .registersReadChecking .rd,
   .ramValEvaluation .val, .ramValEvaluation .final,
   .registersValEvaluation .val] ++
  ([.imm, .fallThroughPC, .pcPlusImm, .pc, .variant, .shiftKind, .accessKind, .keyKind, .branch,
    .rs1Ra, .rs2Ra, .rdWaRead, .rdWaWrite, .store, .entry, .next, .kappa].map
      ChallengeId.bytecodeReadAddress) ++
  ([.read, .val].map ChallengeId.ramRaProduct) ++
  ([.variantBits, .posRa0, .posRa1, .shouldBranch, .inc].map ChallengeId.bitsReduction)

-- keep: (c) the runtime challenge coefficients against the spec, modelled or not; mutation:
-- returning `1` for `registersValEvaluation .final` fails this guard.
#guard (challengeIds ++ ([.registersValEvaluation .final, .bytecodeReadAddress .capture,
    .bitsReduction .incLink, .linkCycleGf .rs1, .linkCycleKeccak 0] : List ChallengeId)).all fun c =>
  challengeValue inpS.points c == ChallengeId.value ctxS c

end BinaryJoltQed.Tests.Exec.Derived
