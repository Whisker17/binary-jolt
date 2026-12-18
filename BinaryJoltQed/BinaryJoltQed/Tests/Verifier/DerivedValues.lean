import BinaryJoltQed.Protocol.Catalogue.Batches
import BinaryJoltQed.Tests.Verifier.RouteWeights

/-!
# Rust's derived values

`fixtures/derived_values.json` records, for two admitted test programs at seeded points, every
derived term of the base path except the route weights and `ControlOne`, each computed by its
relation's own `derive_input_term` or `derive_output_term` (`ConcreteSumcheck`,
`crates/jolt-verifier/src/stages/relations.rs::ConcreteSumcheck`) under `Configuration::RV64I`. The
generator lowers the counting loop at $b=4$, $a=5$ and $t=3$, and the byte copy at $b=a=6$ and
$t=4$, where Rust's default chunking gives two chunks of each address. Each record holds what those
relations read: the widths, the public rows and statement words, the input words, the points and the
challenges; the five bytecode folds in `CycleWeight` order
(`crates/binary-jolt-verifier/src/ids/relations.rs::CycleWeight`); and the derived values, each named by the
Rust `Debug` form of its `DerivedId`. This module embeds the file and reads its records (`records`).
It checks the shape of the records and compares nothing with Lean. `Tests/Exec/SparseIoValues.lean`
compares the runtime `IoMask`, `ValIo` and `RamInitialInput` with the file, and
`Tests/Verifier/Stages/Memory/Words.lean` compares `wordsEval` of the input and I/O words with
`RamInitialInput` and `ValIo`; no test compares the other derived values yet. The reader rejects a record
whose program, trace exponent, ordered chunk widths or sparse memory counts differ from `specs`, any
array whose length disagrees with the record's exponents and widths, sparse memory indices that are
not strictly increasing or lie outside RAM or the I/O mask, an I/O mask that is not a range of RAM
words, RAM that Rust does not emit (`checkRam`: initial RAM inside the I/O mask other than the input
words, or an input word that is zero or differs from its I/O word), a selector mask or flag with a
bit past its width (in `Fixtures.rows`), and derived ids other than the exact inventory
`derivedIds`. A `#guard` checks that the reader accepts the file and rejects 36 corruptions of it.

The file's `source` field names the Rust call behind every value and the sum-check point each
relation is evaluated at. Its `gaps` field lists the values that only pass a constructor
argument through, the recorded inputs that enter no value, and the ids not recorded.
-/

namespace BinaryJoltQed.Tests.Verifier.DerivedValues

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures
open BinaryJoltQed.Tests.Verifier.RouteWeights (fieldVector widthList)

/-- `fixtures/derived_values.json`. -/
def text : String := include_str "../../../fixtures/derived_values.json"

/-- The public rows and statement words of a record, in Rust's stored form. -/
structure PublicData where
  /-- The PC of row 0. -/
  pcBase : UInt64
  /-- The bytecode rows, in the form of `initialized.json`. -/
  rows : BytecodeRows
  /-- `ProverPreprocessing::initial_ram`: the nonzero initial RAM words, as (word index, word). -/
  initialRam : Array (UInt64 × UInt64)
  /-- The I/O mask, the word indices `[io_mask_start, io_mask_end)` of `PublicIoMemory`. -/
  ioMask : UInt64 × UInt64
  /-- The words of the public I/O segments, as (word index, word); zero elsewhere. -/
  valIo : Array (UInt64 × UInt64)
  /-- The entry PC. -/
  entry : UInt64
  /-- The declared final PC. -/
  final : UInt64

/-- The seeded points of a record at trace exponent `logT`, RAM exponent `a` and bytecode exponent
`b`, low variable first. -/
structure Points (logT a b : Nat) where
  tau : Vector F128 (6 + logT)
  rho1 : Vector F128 6
  r1 : Vector F128 logT
  x : Vector F128 17
  r3 : Vector F128 logT
  tauOut : Vector F128 a
  aRam : Vector F128 a
  r4 : Vector F128 logT
  r5 : Vector F128 logT
  aBc : Vector F128 b
  r6 : Vector F128 logT
  laneA : F128
  laneB : F128

/-- The seeded challenges of a record with `chunks` mirror chunks. -/
structure Challenges (chunks : Nat) where
  /-- `RegistersReadCheckingChallenges`: Rs1, Rs2, Rd. -/
  gammaRead : Vector F128 3
  /-- `RamValEvaluationChallenges`: Val, Final. -/
  gammaRamVal : Vector F128 2
  /-- The seventeen native `BytecodeChallenge`s in tag order. -/
  gammaBc : Vector F128 17
  /-- `RamRaProductChallenges`: Read, Val. -/
  gammaRamRa : Vector F128 2
  /-- `BitsReductionChallenges`: VariantBits, PosRa0, PosRa1, ShouldBranch, Inc. -/
  delta : Vector F128 5
  /-- `ChunkMirrorChallenges::mu`, one per chunk of `Layout::certified_chunks`. -/
  mu : Vector F128 chunks
  /-- The RAM protection challenge $\gamma$ that `RamProtection::draw` draws
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`); the
  generator's `RamValEvaluation(ProtectionWeight)` is $\gamma$ times the protected-word mask at
  $a_{\rm ram}$. -/
  gammaProtect : F128

/-- One record. -/
structure Record where
  /-- The test program's name in the prover's test support. -/
  program : String
  /-- The trace exponent $t$. -/
  logT : Nat
  /-- The lowest RAM address. -/
  lowestAddress : UInt64
  /-- The chunk widths of Rust's layout, least significant first. -/
  widths : Layout.ChunkWidths
  /-- The public rows and statement words. -/
  publicData : PublicData
  /-- `CheckedInputs::input_words`: the nonzero input words, as (word index, word). -/
  inputRam : Array (UInt64 × UInt64)
  /-- The points, at $a$ and $b$ the sums of the widths. -/
  points : Points logT widths.ram.sum widths.bytecode.sum
  /-- The challenges. -/
  challenges : Challenges (Batches.chunkCount widths)
  /-- The five bytecode folds in `CycleWeight` order: Router, Read, Val, Entry, Next. -/
  bytecodeFolds : Vector F128 5
  /-- The derived values, each id in Rust's `Debug` form, in `derivedIds` order. -/
  derived : Array (String × F128)

/-- An array field of (index, word) pairs. -/
def wordPairs (j : Json) (k : String) : Except String (Array (UInt64 × UInt64)) := do
  (← arr j k).mapM fun e => do
    let ws ← words e
    if h : ws.size = 2 then pure (ws[0], ws[1]) else throw s!"an entry of {k} is not a pair"

/-- The Rust `Debug` names of the five routers, in `Router::index` order. -/
def routers : List String := ["Variant", "Shift", "Memory", "Compare", "Branch"]

/-- The Rust `Debug` names of the five cycle weights, in `CycleWeight` order. -/
def cycleWeights : List String := ["Router", "Read", "Val", "Entry", "Next"]

/-- The number of `BitsReduction` column weights, `BitsReduction::columns`
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::columns`); the
`committedOpenings` guards of `Tests/Protocol/Flow.lean` give the same 256 at every sample
layout. -/
def bitsColumns : Nat := 256

/-- The derived ids the generator records, in its order, for `chunks` mirror chunks: the
base-path ids without the route weights and `ControlOne`. -/
def derivedIds (chunks : Nat) : List String :=
  ["SpartanOuter(EqTau)"] ++
  routers.flatMap (fun r => [s!"RouterCycle({r}, EqCycle)"] ++
    (List.range 8).map (s!"RouterCycle({r}, WordWeight({·}))") ++
    [s!"RouterCycle({r}, OneWeight)"]) ++
  ["RegistersReadChecking(EqCycle)", "RamReadChecking(EqCycle)",
    "RamOutputCheck(EqTau)", "RamOutputCheck(IoMask)", "RamOutputCheck(ValIo)",
    "RegistersValEvaluation(Lt)", "RegistersValEvaluation(RegistersInitial)",
    "RegistersValEvaluation(RegistersFinal)", "RamValEvaluation(Lt)",
    "RamValEvaluation(ProtectionWeight)", "RamValEvaluation(EqReadCycle)",
    "RamValEvaluation(RamInitialInput)",
    "BytecodeReadAddress(EntryPc)", "BytecodeReadAddress(FinalPc)",
    "BytecodeReadAddress(EqFinal)"] ++
  cycleWeights.map (s!"BytecodeReadCycle(BytecodeFold({·}))") ++
  cycleWeights.map (s!"BytecodeReadCycle(Weight({·}))") ++
  ["RamRaProduct(EqRead)", "RamRaProduct(EqVal)",
    "BitsReduction(PosZero(0))", "BitsReduction(PosZero(1))"] ++
  (List.range bitsColumns).map (s!"BitsReduction(ColumnWeight({·}))") ++
  ["ChunkMirror(MirrorInput)", "ChunkMirror(EqCycle)"] ++
  (List.range chunks).map (s!"ChunkMirror(MirrorWeight({·}))")

/-- One record the generator writes: the program, the trace exponent, the exact chunk widths of
Rust's layout and the number of entries of each sparse memory array. -/
structure Spec where
  program : String
  logT : Nat
  ramWidths : List Nat
  bytecodeWidths : List Nat
  initialRam : Nat
  valIo : Nat
  inputRam : Nat

/-- The records the generator writes, in its order (`SPECS`,
`BinaryJoltQed/scripts/fixtures/generator/src/derived.rs::SPECS`). The widths are Rust's default
chunking of the exponents ($a = 5$, $b = 4$ and $a = b = 6$); the sparse counts are those of the two
programs' statements. -/
def specs : List Spec := [
  ⟨"counting_loop", 3, [5], [4], 5, 1, 1⟩,
  ⟨"byte_copy", 4, [3, 3], [3, 3], 11, 2, 1⟩]

/-- `r` matches spec `s`. -/
def Record.fits (r : Record) (s : Spec) : Bool :=
  r.program == s.program && r.logT == s.logT && r.widths.ram == s.ramWidths &&
    r.widths.bytecode == s.bytecodeWidths && r.publicData.initialRam.size == s.initialRam &&
    r.publicData.valIo.size == s.valIo && r.inputRam.size == s.inputRam

/-- Sparse words `entries`, as (word index, word): fail unless the indices are strictly
increasing and lie in `[lo, hi)`. -/
def checkSparse (what : String) (entries : Array (UInt64 × UInt64)) (lo hi : Nat) :
    Except String Unit := do
  let ixs := entries.toList.map (·.1.toNat)
  unless ixs.all (fun i => lo ≤ i ∧ i < hi) do throw s!"an index of {what} is out of range"
  unless (ixs.zip ixs.tail).all (fun (i, k) => i < k) do
    throw s!"the indices of {what} are not strictly increasing"

/-- Fail unless the RAM data is RAM that Rust emits. The I/O mask holds every I/O segment
(`PublicIoMemory`, `crates/jolt-program/src/preprocess/public_io.rs::PublicIoMemory`), so `val_io`
lies in it; the input words are the nonzero words of the first segment
(`CheckedInputs::input_words`, `crates/binary-jolt-verifier/src/statement.rs::input_words`), so each
is nonzero and equals the I/O word at its index; and the initial RAM is the input words followed by
the image (`ProverPreprocessing::initial_ram_words`,
`crates/binary-jolt-prover/src/prover.rs::initial_ram_words`), so its entries inside the mask are
exactly the input words. -/
def checkRam (program : String) (mask : UInt64 × UInt64)
    (initialRam valIo inputRam : Array (UInt64 × UInt64)) (ramWords : Nat) :
    Except String Unit := do
  checkSparse "initial_ram" initialRam 0 ramWords
  checkSparse "val_io" valIo mask.1.toNat mask.2.toNat
  checkSparse "input_ram" inputRam mask.1.toNat mask.2.toNat
  unless inputRam.all fun e => e.2 ≠ 0 ∧ valIo.contains e do
    throw s!"an input word of {program} is zero or differs from its I/O word"
  unless initialRam.filter (fun e => mask.1 ≤ e.1 ∧ e.1 < mask.2) == inputRam do
    throw s!"the initial RAM of {program} inside the I/O mask is not its input words"

/-- The record of one program. -/
def record (j : Json) : Except String Record := do
  let program ← str j "program"
  let logT ← nat j "log_T"
  let widths : Layout.ChunkWidths :=
    ⟨← widthList j "ram_widths", ← widthList j "bytecode_widths"⟩
  let pj ← get j "public"
  let rs ← rows pj
  unless [rs.imm.size, rs.pcImm.size, rs.variant.size, rs.shiftKind.size, rs.accessKind.size,
      rs.keyKind.size, rs.rs1Ra.size, rs.rs2Ra.size, rs.rdWa.size, rs.flags.size].all
      (· = 2 ^ widths.bytecode.sum) do
    throw s!"the rows of {program} are not 2^{widths.bytecode.sum} long"
  let ioMask ← words (← get pj "io_mask")
  let some mask := (if h : ioMask.size = 2 then some (ioMask[0], ioMask[1]) else none)
    | throw "io_mask is not a pair"
  unless mask.1 ≤ mask.2 ∧ mask.2.toNat ≤ 2 ^ widths.ram.sum do
    throw s!"the I/O mask of {program} is not a range of RAM words"
  let publicData : PublicData := {
    pcBase := ← word pj "pc_base", rows := rs, initialRam := ← wordPairs pj "initial_ram",
    ioMask := mask, valIo := ← wordPairs pj "val_io", entry := ← word pj "entry",
    final := ← word pj "final" }
  let q ← get j "points"
  let points : Points logT widths.ram.sum widths.bytecode.sum := {
    tau := ← fieldVector q "tau" (6 + logT), rho1 := ← fieldVector q "rho_1" 6,
    r1 := ← fieldVector q "r_1" logT, x := ← fieldVector q "x" 17,
    r3 := ← fieldVector q "r_3" logT, tauOut := ← fieldVector q "tau_out" widths.ram.sum,
    aRam := ← fieldVector q "a_ram" widths.ram.sum, r4 := ← fieldVector q "r_4" logT,
    r5 := ← fieldVector q "r_5" logT, aBc := ← fieldVector q "a_bc" widths.bytecode.sum,
    r6 := ← fieldVector q "r_6" logT, laneA := ← field (← str q "lane_a"),
    laneB := ← field (← str q "lane_b") }
  let c ← get j "challenges"
  let challenges : Challenges (Batches.chunkCount widths) := {
    gammaRead := ← fieldVector c "gamma_read" 3,
    gammaRamVal := ← fieldVector c "gamma_ram_val" 2,
    gammaBc := ← fieldVector c "gamma_bc" 17, gammaRamRa := ← fieldVector c "gamma_ram_ra" 2,
    delta := ← fieldVector c "delta" 5, mu := ← fieldVector c "mu" (Batches.chunkCount widths),
    gammaProtect := ← field (← str c "gamma_protect") }
  let derived ← (← arr j "derived").mapM fun e => do
    let p ← e.getArr?
    if h : p.size = 2 then pure (← p[0].getStr?, ← field (← p[1].getStr?))
    else throw "a derived entry is not a pair"
  unless derived.toList.map (·.1) = derivedIds (Batches.chunkCount widths) do
    throw s!"the derived ids of {program} are not the base-path inventory"
  let inputRam ← wordPairs j "input_ram"
  checkRam program mask publicData.initialRam publicData.valIo inputRam (2 ^ widths.ram.sum)
  pure {
    program, logT, lowestAddress := ← word j "lowest_address", widths, publicData, inputRam,
    points, challenges, bytecodeFolds := ← fieldVector j "bytecode_folds" 5, derived }

/-- The records of a parsed file body; fail unless they match `specs` one to one. -/
def recordsOf (fixtures : Json) : Except String (Array Record) := do
  let rs ← (← arr fixtures "records").mapM record
  unless rs.size = specs.length ∧ (rs.toList.zip specs).all fun (r, s) => r.fits s do
    throw s!"the records {rs.toList.map (·.program)} do not match the specs"
  pure rs

/-- The records of the file, in the generator's order. -/
def records : Except String (Array Record) := do
  recordsOf (← body text)

/-- `j` with `f` applied to the value at path `path`. -/
def modifyAt (j : Json) (f : Json → Except String Json) : List String → Except String Json
  | [] => f j
  | k :: path => do pure (j.setObjVal! k (← modifyAt (← get j k) f path))

/-- `b` with `f` applied to the value at `path` of record `i`. -/
def editAt (b : Json) (i : Nat) (path : List String) (f : Json → Except String Json) :
    Except String Json := do
  let rs ← arr b "records"
  let some r := rs[i]? | throw s!"no record {i}"
  pure (b.setObjVal! "records" (Json.arr (rs.set! i (← modifyAt r f path))))

/-- The file body with `f` applied to the value at `path` of record `i`. -/
def edited (i : Nat) (path : List String) (f : Json → Except String Json) :
    Except String Json := do
  editAt (← body text) i path f

/-- An array without its last entry. -/
def dropOne (j : Json) : Except String Json := do pure (Json.arr (← j.getArr?).pop)

/-- An array in reverse order. -/
def reversed (j : Json) : Except String Json := do pure (Json.arr (← j.getArr?).reverse)

/-- An array of numbers with `n` added to its first entry. -/
def addFirst (n : Nat) (j : Json) : Except String Json := do
  let a ← j.getArr?
  let some x := a[0]? | throw "an empty array"
  pure (Json.arr (a.set! 0 (toJson ((← x.getNat?) + n))))

/-- A sparse array with `f` applied to the (index, word) pair of entry `k`. -/
def setEntry (k : Nat) (f : Nat × Nat → Nat × Nat) (j : Json) : Except String Json := do
  let a ← j.getArr?
  let some e := a[k]? | throw s!"no entry {k}"
  let p ← e.getArr?
  let (some i, some w) := (p[0]?, p[1]?) | throw "an entry is not a pair"
  let (i, w) := f (← i.getNat?, ← w.getNat?)
  pure (Json.arr (a.set! k (toJson [i, w])))

/-- The edit succeeded and `recordsOf` rejects the edited body; an edit that fails, such as one
at a missing path, does not count as a rejection. -/
def rejects : Except String Json → Bool
  | .ok b => !(recordsOf b).toBool
  | .error _ => false

/-- Counting loop's first input word changed to `w` in each array of `arrays`. -/
def inputWord (w : Nat → Nat) (arrays : List (List String)) : Except String Json := do
  arrays.foldlM (fun b path => editAt b 0 path (setEntry 0 fun (i, v) => (i, w v))) (← body text)

-- keep: (a) the reader accepts the file and rejects each corruption: a truncated derived value,
-- fold, point, challenge, bytecode row or sparse memory array, a dropped record, other ordered
-- widths with the same sums, reversed initial RAM, an inverted I/O mask, a flag past a byte, a
-- bit past a flag's or a shift selector's width, an image word moved inside the I/O mask, a
-- zeroed initial input word, a zero input word and an input word that differs from its I/O word
#guard records.toBool &&
  [["derived"], ["bytecode_folds"], ["points", "r_6"], ["points", "a_bc"],
    ["points", "tau_out"], ["challenges", "mu"], ["challenges", "delta"],
    ["public", "rows", "imm"], ["public", "rows", "flags"], ["input_ram"],
    ["public", "initial_ram"], ["public", "val_io"]].all
    (fun path => [0, 1].all fun i => rejects (edited i path dropOne)) &&
  rejects (do modifyAt (← body text) dropOne ["records"]) &&
  rejects (edited 1 ["ram_widths"] fun _ => pure (toJson [4, 2])) &&
  rejects (edited 1 ["ram_widths"] fun _ => pure (toJson [0, 6])) &&
  rejects (edited 0 ["public", "initial_ram"] reversed) &&
  rejects (edited 0 ["public", "io_mask"] reversed) &&
  rejects (edited 0 ["public", "rows", "flags"] (addFirst 256)) &&
  rejects (edited 0 ["public", "rows", "flags"] (addFirst 8)) &&
  rejects (edited 0 ["public", "rows", "shift_kind"] (addFirst 256)) &&
  rejects (edited 0 ["public", "initial_ram"] (setEntry 1 fun (_, w) => (1, w))) &&
  rejects (inputWord (fun _ => 0) [["public", "initial_ram"]]) &&
  rejects (inputWord (fun _ => 0)
    [["public", "initial_ram"], ["input_ram"], ["public", "val_io"]]) &&
  rejects (inputWord (· + 1) [["public", "initial_ram"], ["input_ram"]]) &&
  !rejects (edited 0 ["public", "no_such_field"] dropOne)

end BinaryJoltQed.Tests.Verifier.DerivedValues
