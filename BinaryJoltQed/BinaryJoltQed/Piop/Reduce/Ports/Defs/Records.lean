import BinaryJoltQed.Piop.Reduce.Ports.Defs.Pointers

/-!
# Committed straddle records, public pointer reads and record columns

Each occupied straddle family commits a table of $2^m$ record rows in the bits table: the flags
$F_h$, the two old words $M_0, M_1$, the source word $S$ of a store, and the committed bits of
the cycle pointer $\sigma$ and of the RAM-base pointer $A$. The members of `reduce.ports` read
these rows through *columns*: public affine functions of a row, such as a flag, a word lift, or
a pointer read at a public point. This file defines the rows, the pointer reads, the columns
and the record equations, and says when a row *decodes* to a record of the constraint model
`BinaryJoltQed.Rv64i.StraddleRecord`.

The cycle and RAM pointers use the affine encodings of `Defs.Pointers`. A decoding compares
the stored bits with the canonical indicators of the record's two indices. It imposes no
equations on how the verifier evaluates those bits.

## Main definitions

* `Vertex`, `vertexPoint`, `tableExtension`: Boolean points and multilinear extensions of tables.
* `RecordRow`, `PortTables`: the committed record rows of the two families.
* `resultForm`, `valueForm`, `deltaForm`, `oldWordForm`: the word forms of the record
  equations.
* `cycleProduct`, `headValue`, `selectorSum`: the cycle read, the RAM head read and the record
  selector of a row.
* `Decodes`, `TableDecodes`, `decodedAt`: a decoding of a family's table into records.
* `recordKey`, `writeShare`: what the link table and the protection check read.

## Main results

The statements are in `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i
open BinaryJoltQed.Verifier.Transcript (F128)

/-- A Boolean point of `n` coordinates, as Sum-check sums over it (`Hosted.cubeSum`). -/
abbrev Vertex (n : ℕ) : Type := Fin n → Fin 2

/-- The field point of a Boolean point. -/
def vertexPoint {n : ℕ} (vertex : Vertex n) : Fin n → F128 :=
  fun coordinate => (![0, 1] : Fin 2 → F128) (vertex coordinate)

/-- The number whose bits, least significant first, are the coordinates of a Boolean point. -/
def vertexIndex {n : ℕ} (vertex : Vertex n) : ℕ :=
  ∑ coordinate : Fin n, (vertex coordinate : ℕ) * 2 ^ (coordinate : ℕ)

/-- **The multilinear extension of a table** over the Boolean cube: the unique multilinear
polynomial that takes the value `table v` at every Boolean point `v`. -/
def tableExtension {n : ℕ} (table : Vertex n → F128) : MvPolynomial (Fin n) F128 :=
  ∑ vertex, MvPolynomial.C (table vertex) * equalityPolynomial (vertexPoint vertex)

/-- **A committed record row** of a family: its flags $F_h$, its old words $M_0, M_1$, its
source word $S$ (committed by the store family only; the load family's rows carry zero here),
and the committed bits of its cycle and base pointers. Every field is a committed bit of the
bits table.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
structure RecordRow (family : StraddleFamily) {logCycles : ℕ} (shape : StraddleShape logCycles)
    where
  /-- The flag $F_h$ of each pair. -/
  flag : Fin family.flagCount → Bool
  /-- The old words $M_0$ and $M_1$. -/
  oldWord : Fin 2 → BitVec 64
  /-- The source word $S$ of a store. -/
  source : BitVec 64
  /-- The committed bits of the cycle pointer. -/
  cycleAux : Fin shape.cycleAuxWidth → Bool
  /-- The committed bits of the RAM-base pointer. -/
  baseAux : Fin shape.baseAuxWidth → Bool

/-- **The committed record tables** of the two straddle families: a row for each of the $2^m$
records of each family. The members read only the tables of occupied families. -/
abbrev PortTables (geometry : PortGeometry) : Type :=
  (family : StraddleFamily) → Vertex (geometry.recordBits family) →
    RecordRow family (geometry.shape family)

variable {geometry : PortGeometry} {family : StraddleFamily}

/-- The flag $F_h$ of a row as a field element. -/
def RecordRow.flagValue {logCycles : ℕ} {shape : StraddleShape logCycles}
    (row : RecordRow family shape) (flag : Fin family.flagCount) : F128 :=
  bitValue (row.flag flag)

/-- **The record selector** $s_P = \sum_h F_h$ of a row: $1$ on a record with one flag set and
$0$ on an inactive record. -/
def RecordRow.selectorSum {logCycles : ℕ} {shape : StraddleShape logCycles}
    (row : RecordRow family shape) : F128 :=
  ∑ flag, row.flagValue flag

/-- Bit `index` of the old pair $B = M_0 \| M_1$ of a row, as `StraddleRecord.oldPair` lays it
out. -/
def RecordRow.oldPairBit {logCycles : ℕ} {shape : StraddleShape logCycles}
    (row : RecordRow family shape) (index : ℕ) : Bool :=
  (row.oldWord 1 ++ row.oldWord 0).getLsbD index

/-- **The load result form** $R_h$ at the word-bit point $b$: $\sum_z \mathrm{eq}(b, z)$ times
the old-pair bit that `resultBit` names for bit $z$, and zero where it names none.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_word` -/
def resultForm {logCycles : ℕ} {shape : StraddleShape logCycles} (pair : StraddlePair)
    (bitPoint : Fin 6 → F128) (row : RecordRow family shape) : F128 :=
  ∑ bit : Fin 64, equalityWeight bitPoint (indexPoint 6 bit) *
    match resultBit pair bit with
    | some index => bitValue (row.oldPairBit index)
    | none => 0

/-- Whether the pair of a flag has a value form: every store pair, and every load pair whose
kind does not discard its result.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::value_form` at `9780f8d31a` -/
abbrev StraddleFamily.hasValue (family : StraddleFamily) (flag : Fin family.flagCount) : Prop :=
  Straddle.Family.hasValue family flag

instance (family : StraddleFamily) (flag : Fin family.flagCount) :
    Decidable (family.hasValue flag) := by
  unfold StraddleFamily.hasValue; infer_instance

/-- **The value form** $Q_h$ of a flag at the word-bit point $b$: the load result form $R_h$
for a load and the source lift $\mathrm{lift}_b(S)$ for a store.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::value_form` at `9780f8d31a` -/
def valueForm {logCycles : ℕ} {shape : StraddleShape logCycles} (flag : Fin family.flagCount)
    (bitPoint : Fin 6 → F128) (row : RecordRow family shape) : F128 :=
  match family, flag with
  | StraddleFamily.load, flag => resultForm (StraddleFamily.load.pair flag) bitPoint row
  | StraddleFamily.store, _ => wordLift bitPoint row.source

/-- **The increment form** $D_h[\ell]$ of a store flag at the word-bit point $b$:
$\sum_z \mathrm{eq}(b, z) (M_\ell[z] \oplus S[v])$ over the bits $z$ for which `deltaBit` names a
source bit $v$, and zero elsewhere.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_words` -/
def deltaForm {logCycles : ℕ} {shape : StraddleShape logCycles} (pair : StraddlePair)
    (lane : Fin 2) (bitPoint : Fin 6 → F128) (row : RecordRow family shape) : F128 :=
  ∑ bit : Fin 64, equalityWeight bitPoint (indexPoint 6 bit) *
    match deltaBit pair lane bit with
    | some sourceBit => bitValue (row.oldWord lane |>.getLsbD bit) +
        bitValue (row.source.getLsbD sourceBit)
    | none => 0

/-- **The old word form** $\mathrm{lift}_b(M_\ell)$ of lane $\ell$, the value that the RAM read
check compares (`OldWord::CompareInput`).
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::word_reads` -/
def oldWordForm {logCycles : ℕ} {shape : StraddleShape logCycles} (lane : Fin 2)
    (bitPoint : Fin 6 → F128) (row : RecordRow family shape) : F128 :=
  wordLift bitPoint (row.oldWord lane)

/-- **The cycle read** $\Phi_r$ of a row at the cycle point $r$: the product of the reads of
its cycle digits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleRead` -/
def cycleProduct (reads : PointerReads geometry family) (point : Fin geometry.logCycles → F128)
    (row : RecordRow family (geometry.shape family)) : F128 :=
  ∏ chunk, (reads.cycleRead point chunk).apply row.cycleAux

/-- **The RAM head** $H_\ell$ of a row at the address point $a$, for lane $\ell$: the sum of the
products of its head factors.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::head_terms` -/
def headValue (reads : PointerReads geometry family) (address : Fin geometry.logRamWords → F128)
    (lane : Fin 2) (row : RecordRow family (geometry.shape family)) : F128 :=
  ∑ term, ∏ factor, (reads.headFactor address term factor lane).apply row.baseAux

/-- A live row encodes the record's selected pair, its cycle and RAM indices, and its words.
Both lanes must fit in RAM because the verifier checks overflow of the second word.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
structure Decodes (_reads : PointerReads geometry family)
    (row : RecordRow family (geometry.shape family)) (record : StraddleRecord) : Prop where
  /-- The record's pair is a pair of the family. -/
  listed : (⟨record.kind, record.offset⟩ : StraddlePair) ∈ family.pairs
  /-- Exactly the flag of the record's pair is set. -/
  flag : ∀ flag, row.flag flag = decide (family.pair flag = ⟨record.kind, record.offset⟩)
  /-- The record's cycle is a cycle of the trace. -/
  cycleBound : record.cycle < 2 ^ geometry.logCycles
  /-- Both consecutive words belong to the RAM window. -/
  baseBound : record.baseWord + 1 < 2 ^ geometry.logRamWords
  /-- The cycle indicators store precisely the nonzero digits of the cycle index. -/
  cycle : row.cycleAux = encodedPointer geometry.logCycles record.cycle
  /-- The RAM indicators store precisely the nonzero digits of the first word index. -/
  base : row.baseAux = encodedPointer geometry.logRamWords record.baseWord
  /-- The first old word is the record's $M_0$. -/
  oldLow : row.oldWord 0 = record.oldLow
  /-- The second old word is the record's $M_1$. -/
  oldHigh : row.oldWord 1 = record.oldHigh
  /-- A store row's source word is the record's source. -/
  source : family = StraddleFamily.store → row.source = record.source

/-- Each live slot encodes one record. An inactive slot has all flags and both pointers zero.
Its words do not enter any sum because each word term contains a flag.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
def TableDecodes (reads : PointerReads geometry family)
    (table : Vertex (geometry.recordBits family) → RecordRow family (geometry.shape family))
    (decoded : Vertex (geometry.recordBits family) → Option StraddleRecord) : Prop :=
  ∀ slot, match decoded slot with
    | none => (∀ flag, (table slot).flag flag = false) ∧
        (∀ column, (table slot).cycleAux column = false) ∧
        ∀ column, (table slot).baseAux column = false
    | some record => Decodes reads (table slot) record

/-- The record slots of a decoding whose record names cycle `cycle`. -/
def decodedAt {m : ℕ} (decoded : Vertex m → Option StraddleRecord) (cycle : ℕ) :
    Finset (Vertex m) :=
  Finset.univ.filter fun slot => ∃ record, decoded slot = some record ∧ record.cycle = cycle

/-- **The link key of a row** at the word-bit point $b$: for the set flag $h$, the kind code
$c_{k_h}$, the address lift $\mathrm{lift}_b(o_h) + \mathrm{lift}_b(8A)$ and the value lift
$Q_h$; zero on an inactive row. The link table combines the three with the weights
$\alpha_K, \alpha_A, \alpha_V$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_link_table` at `9780f8d31a` -/
def recordKey (reads : PointerReads geometry family) (bitPoint : Fin 6 → F128)
    (row : RecordRow family (geometry.shape family)) : F128 × F128 × F128 :=
  (∑ flag, row.flagValue flag * kindCode (family.pair flag).kind,
    ∑ flag, row.flagValue flag *
      (wordLift bitPoint (BitVec.ofNat 64 (family.pair flag).offset) +
        (reads.baseRead bitPoint).apply row.baseAux),
    ∑ flag, if family.hasValue flag then row.flagValue flag * valueForm flag bitPoint row else 0)

/-- **The write share of a store table** at the address point $a$, word-bit point $b$ and cycle
point $r$: $\sum_{g, \ell} \sum_h F_h D_h[\ell](b) \Phi_r H_\ell(a)$, the multilinear function
that the port write claim $\mathrm{WA}_P$ reads.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def writeShare (reads : PointerReads geometry StraddleFamily.store)
    (table : Vertex (geometry.recordBits StraddleFamily.store) →
      RecordRow StraddleFamily.store (geometry.shape StraddleFamily.store))
    (address : Fin geometry.logRamWords → F128) (bitPoint : Fin 6 → F128)
    (point : Fin geometry.logCycles → F128) : F128 :=
  ∑ slot, ∑ lane : Fin 2, ∑ flag, (table slot).flagValue flag *
    deltaForm (StraddleFamily.store.pair flag) lane bitPoint (table slot) *
    cycleProduct reads point (table slot) * headValue reads address lane (table slot)

end BinaryJoltQed.Piop.Reduce.Ports
