import BinaryJoltQed.Piop.Integer.Defs.Records
import BinaryJoltQed.Piop.Integer.Records.Defs.Record

/-!
# The integer classes of the thirteen M opcodes

Each M opcode has an *integer class*: a list of views of the record, rank-one integer equations
$A \cdot B = C$ whose sides are linear forms in slices of the views, an optional comparison and an
optional sign-extension check. The equations go to the integer argument; the comparison and the
sign extension go to the sparse prologue. This file transcribes Rust's classes
(`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::class`) and the checks they define.

## Main definitions

* `Operand`, `FormTerm`, `LinearForm`: Rust's linear forms, sums of scaled and shifted slices of
  views and constants (`crates/binary-jolt-arith/src/integer/form.rs::LinearForm`), with their
  value `LinearForm.eval`, constant `LinearForm.constantTerm` and per-bit coefficient
  `LinearForm.bitCoefficient`.
* `RankOneEquation`, `Comparison`, `IntegerClass`: a class.
* `Shape.integerClass`, `MOpcode.integerClass`: the class of each opcode.
* `MRecord.logicalValue`, `MRecord.logicalBit`: the record's logical bits, its views
  concatenated.
* `ClassEquationsHold`, `Comparison.Holds`, `SignExtended`, `SparseChecksHold`, `MRecordChecks`:
  what a class asks of a record.
* `defectBits`: the integer bound $D_c$ of each class.

## Main statements

This file states no theorems. The statements are in `Piop/Integer/Records/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer.Records

open scoped BigOperators

/-- The operand of a form term: bits `lo` to `lo + len - 1` of view `view`, or the constant one.
`crates/binary-jolt-arith/src/integer/form.rs::Operand` -/
inductive Operand
  /-- A slice of a view. -/
  | slice (view lo len : ℕ)
  /-- The constant one. -/
  | one
  deriving DecidableEq, Repr

/-- A term $s \cdot 2^h \cdot x$ of a form, for an operand $x$.
`crates/binary-jolt-arith/src/integer/form.rs::FormTerm` -/
structure FormTerm where
  /-- The scale $s$. -/
  scale : ℤ
  /-- The shift $h$. -/
  shift : ℕ
  /-- The operand $x$. -/
  operand : Operand

/-- The integer coefficient $s \cdot 2^h$ of a term.
`crates/binary-jolt-arith/src/integer/form.rs::FormTerm::coefficient` -/
def FormTerm.coefficient (term : FormTerm) : ℤ :=
  term.scale * 2 ^ term.shift

/-- **A linear form**: a sum of terms. `crates/binary-jolt-arith/src/integer/form.rs::LinearForm` -/
structure LinearForm where
  /-- The terms of the form. -/
  terms : List FormTerm

namespace LinearForm

/-- The form with no term. -/
instance : Zero LinearForm := ⟨⟨[]⟩⟩

/-- The sum of two forms: their terms concatenated. -/
instance : Add LinearForm := ⟨fun left right => ⟨left.terms ++ right.terms⟩⟩

/-- The negation of a form: every scale negated. -/
instance : Neg LinearForm := ⟨fun form => ⟨form.terms.map fun term => { term with scale := -term.scale }⟩⟩

/-- The difference of two forms. -/
instance : Sub LinearForm := ⟨fun left right => left + -right⟩

/-- The slice of `len` bits of view `view` from bit `lo`.
`crates/binary-jolt-arith/src/integer/form.rs::LinearForm::slice` -/
def slice (view lo len : ℕ) : LinearForm :=
  ⟨[⟨1, 0, .slice view lo len⟩]⟩

/-- The constant $s \cdot 2^h$. `crates/binary-jolt-arith/src/integer/form.rs::LinearForm::constant` -/
def constant (scale : ℤ) (shift : ℕ) : LinearForm :=
  ⟨[⟨scale, shift, .one⟩]⟩

/-- The form times $2^k$. `crates/binary-jolt-arith/src/integer/form.rs::LinearForm::shl` -/
def shl (form : LinearForm) (k : ℕ) : LinearForm :=
  ⟨form.terms.map fun term => { term with shift := term.shift + k }⟩

/-- The value of a form on the view values `values`: each slice reads
$\lfloor v / 2^{lo} \rfloor \bmod 2^{len}$ of its view value $v$. -/
def eval (form : LinearForm) (values : ℕ → ℕ) : ℤ :=
  (form.terms.map fun term =>
    term.coefficient *
      match term.operand with
      | .slice view lo len => ((values view / 2 ^ lo % 2 ^ len : ℕ) : ℤ)
      | .one => 1).sum

/-- The constant of a form: the sum of the coefficients of its constant terms.
`crates/binary-jolt-arith/src/integer/form.rs::LinearForm::constant_term` -/
def constantTerm (form : LinearForm) : ℤ :=
  (form.terms.map fun term =>
    match term.operand with
    | .slice .. => 0
    | .one => term.coefficient).sum

/-- The coefficient of logical bit `bit` in a form, for views starting at the logical offsets
`offset`: a slice term of view $v$ at `lo` gives bit `offset v + lo + j` the coefficient
$s \cdot 2^{h + j}$, and the coefficients of all terms add.
`crates/binary-jolt-arith/src/integer/form.rs::LinearForm::visit_bits` -/
def bitCoefficient (form : LinearForm) (offset : ℕ → ℕ) (bit : ℕ) : ℤ :=
  (form.terms.map fun term =>
    match term.operand with
    | .slice view lo len =>
        if offset view + lo ≤ bit ∧ bit < offset view + lo + len then
          term.coefficient * 2 ^ (bit - (offset view + lo))
        else 0
    | .one => 0).sum

end LinearForm

/-- A rank-one equation $A \cdot B = C$. `crates/binary-jolt-arith/src/integer/form.rs::Equation` -/
structure RankOneEquation where
  /-- The left form $A$. -/
  left : LinearForm
  /-- The right form $B$. -/
  right : LinearForm
  /-- The output form $C$. -/
  output : LinearForm

/-- The form of one side of an equation. -/
def RankOneEquation.side (equation : RankOneEquation) : FormSide → LinearForm
  | .left => equation.left
  | .right => equation.right
  | .output => equation.output

/-- A key of a comparison: a word view or a complement view.
`crates/binary-jolt-arith/src/integer/class.rs::Key` -/
inductive ComparisonKey
  /-- A truncated word. -/
  | word (word : RecordWord)
  /-- A complemented word. -/
  | complement (word sign : RecordWord)
  deriving DecidableEq, Repr

/-- The view of a key. -/
def ComparisonKey.view : ComparisonKey → ViewKind
  | .word source => .word source
  | .complement source sign => .complement source sign

/-- The target of a comparison: whether the left key must be below the right key.
`crates/binary-jolt-arith/src/integer/class.rs::LessThan` -/
inductive LessThanTarget
  /-- The remainder is below the divisor unless the divisor is zero. -/
  | divisor
  /-- The signed remainder is below the divisor's magnitude unless the divisor is zero; a
  negative divisor compares against its complement. -/
  | signedDivisor
  deriving DecidableEq, Repr

/-- The value of a target on a record: $\neg z$ for `divisor`, and
$\neg z \wedge (\neg \mathrm{sign}(rs_2) \vee K)$ for `signedDivisor`.
`crates/binary-jolt-arith/src/integer/class.rs::LessThan::value` -/
def LessThanTarget.value (width : ℕ) (record : MRecord) : LessThanTarget → Bool
  | .divisor => !record.zeroDivisor
  | .signedDivisor =>
      !record.zeroDivisor && (!signOf width record.rs2.toNat || record.keysDiffer)

/-- A comparison of two keys against a target.
`crates/binary-jolt-arith/src/integer/class.rs::Comparison` -/
structure Comparison where
  /-- The left key $L$. -/
  left : ComparisonKey
  /-- The right key $R$. -/
  right : ComparisonKey
  /-- The target. -/
  target : LessThanTarget

/-- **A comparison holds on a record.** With $d = L \oplus R$: when $K = 0$ the keys are equal
and the target is false; when $K = 1$ the highest set bit of $d$ is bit $k$ and bit $k$ of $R$ is
the target. `crates/binary-jolt-arith/src/integer/class.rs::Comparison::holds` -/
def Comparison.Holds (comparison : Comparison) (width : ℕ) (record : MRecord) : Prop :=
  let left := comparison.left.view.value width record
  let right := comparison.right.view.value width record
  let target := comparison.target.value width record
  if record.keysDiffer then
    (left ^^^ right) / 2 ^ (record.position : ℕ) = 1 ∧
      right.testBit record.position = target
  else left ^^^ right = 0 ∧ target = false

/-- **The sign extension of a word from bit `signBit`**: shifting it left by $63 - $ `signBit`
and back arithmetically gives it back.
`crates/binary-jolt-arith/src/integer/class.rs::SignExtension::holds` -/
def SignExtended (signBit : ℕ) (rd : Rv64i.Word) : Prop :=
  (rd <<< (63 - signBit)).sshiftRight (63 - signBit) = rd

/-- **An integer class**: the width, the views, the rank-one equations, the comparison and the
sign bit of the sign extension. `crates/binary-jolt-arith/src/integer/class.rs::IntegerClass` -/
structure IntegerClass where
  /-- The width $w$. -/
  width : ℕ
  /-- The views, in logical order. -/
  views : List ViewKind
  /-- The rank-one equations. -/
  equations : List RankOneEquation
  /-- The comparison, for the divisions. -/
  comparison : Option Comparison
  /-- The sign bit $w - 1$ of the sign extension, for the W forms. -/
  signExtension : Option ℕ

namespace IntegerClass

variable (cls : IntegerClass)

/-- The logical offset of each view: the bit widths of the views before it.
`crates/binary-jolt-arith/src/integer/class.rs::IntegerClass::new` -/
def viewOffset (view : ℕ) : ℕ :=
  ((cls.views.take view).map (ViewKind.bitWidth cls.width)).sum

/-- The number of logical bits: the sum of the views' bit widths.
`crates/binary-jolt-arith/src/integer/class.rs::IntegerClass::logical_bits` -/
def logicalBits : ℕ :=
  (cls.views.map (ViewKind.bitWidth cls.width)).sum

/-- The value of each view on a record, and zero past the last view. -/
def viewValues (record : MRecord) (view : ℕ) : ℕ :=
  match cls.views[view]? with
  | some kind => kind.value cls.width record
  | none => 0

/-- The coefficient of logical bit `bit` in side `side` of equation `equation`, zero past the
last equation. -/
def bitCoefficient (equation : ℕ) (side : FormSide) (bit : ℕ) : ℤ :=
  match cls.equations[equation]? with
  | some eq => (eq.side side).bitCoefficient cls.viewOffset bit
  | none => 0

/-- The constant of side `side` of equation `equation`, zero past the last equation.
`crates/binary-jolt-verifier/src/bitz/piop/claims.rs::block_constant` -/
def formConstant (equation : ℕ) (side : FormSide) : ℤ :=
  match cls.equations[equation]? with
  | some eq => (eq.side side).constantTerm
  | none => 0

end IntegerClass

/-- **The class of a shape at width $w$**, transcribed from Rust. With `word v` the low $w$ bits
of view $v$, `bit v b` its bit $b$, `signed v = word v - 2^w bit(v, w-1)`, `low v` its low
$w - 1$ bits, `magnitude v = low v + bit(v, w-1)`, $m = 2^w$ and $z$ the zero-divisor flag:
* `mul`: views $(a, b, o, W)$; $a \cdot b = o + 2^w W$.
* `mulhu`: $a \cdot b = W + 2^w o$.
* `mulh`: $a_s \cdot b_s = W + 2^w o_s$.
* `mulhsu`: $a_s \cdot b = W + 2^w o_s$.
* `divu`, `remu`: views $(a, b, o, W, z)$ with quotient $Q$ and remainder $R$ ($Q = o$, $R = W$
  for `divu` and the reverse for `remu`); $b \cdot Q = a - R$ and $z (Q - (m - 1)) = 0$;
  comparison of $R$ against $b$ with target `divisor`.
* `div`: views $(a, b, o, \bar W, z, v)$, $\bar W$ the advice complemented under the sign of
  $a$ and $v$ the overflow flag; $b_s \cdot o_s = a_s - \bar W + 2^w s_a - s_a + 2^w v$,
  $z \cdot b = 0$, $z (o - (m - 1)) = 0$, $v (b_s + 1) = 0$; comparison of $W$ against $b$
  complemented under its sign, with target `signedDivisor`.
* `rem`: views $(\hat a, \hat b, \hat o, Q, G)$, the tagged words, the quotient and the gap;
  with $u, v, t$ the magnitudes of $\hat a, \hat b, \hat o$ and $z$ = bit $w - 1$ of $G$:
  $v \cdot Q = u - t$, $(1 - z)(v - t - 1) = \mathrm{low}(G)$, $z \cdot v = 0$ and
  $(\mathrm{sign}\,\hat o - \mathrm{sign}\,\hat a) \cdot t = 0$.
Every class of width below 64 checks the sign extension of $rd$ from bit $w - 1$.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Shape::class` -/
def Shape.integerClass (shape : Shape) (w : ℕ) : IntegerClass :=
  let word := fun view => LinearForm.slice view 0 w
  let bit := fun view b => LinearForm.slice view b 1
  let signed := fun view => word view - (bit view (w - 1)).shl w
  let low := fun view => if 1 < w then LinearForm.slice view 0 (w - 1) else 0
  let magnitude := fun view => low view + bit view (w - 1)
  let one := LinearForm.constant 1 0
  let mMinusOne := LinearForm.constant 1 w - one
  let signExtension := if w < 64 then some (w - 1) else none
  let words : List ViewKind := [.word .rs1, .word .rs2, .word .rd, .word .advice]
  let product := fun equation : RankOneEquation =>
    ({ width := w, views := words, equations := [equation], comparison := none,
       signExtension := signExtension } : IntegerClass)
  match shape with
  | .mul => product ⟨word 0, word 1, word 2 + (word 3).shl w⟩
  | .mulhu => product ⟨word 0, word 1, word 3 + (word 2).shl w⟩
  | .mulh => product ⟨signed 0, signed 1, word 3 + (signed 2).shl w⟩
  | .mulhsu => product ⟨signed 0, word 1, word 3 + (signed 2).shl w⟩
  | .divu =>
      { width := w, views := words ++ [.flag .zeroDivisor],
        equations := [⟨word 1, word 2, word 0 - word 3⟩, ⟨bit 4 0, word 2 - mMinusOne, 0⟩],
        comparison := some ⟨.word .advice, .word .rs2, .divisor⟩,
        signExtension := signExtension }
  | .remu =>
      { width := w, views := words ++ [.flag .zeroDivisor],
        equations := [⟨word 1, word 3, word 0 - word 2⟩, ⟨bit 4 0, word 3 - mMinusOne, 0⟩],
        comparison := some ⟨.word .rd, .word .rs2, .divisor⟩,
        signExtension := signExtension }
  | .div =>
      let signA := bit 0 (w - 1)
      { width := w,
        views := [.word .rs1, .word .rs2, .word .rd, .complement .advice .rs1,
          .flag .zeroDivisor, .flag .overflow],
        equations :=
          [⟨signed 1, signed 2, signed 0 - word 3 + signA.shl w - signA + (bit 5 0).shl w⟩,
            ⟨bit 4 0, word 1, 0⟩,
            ⟨bit 4 0, word 2 - mMinusOne, 0⟩,
            ⟨bit 5 0, signed 1 + one, 0⟩],
        comparison := some ⟨.word .advice, .complement .rs2 .rs2, .signedDivisor⟩,
        signExtension := signExtension }
  | .rem =>
      let z := bit 4 (w - 1)
      { width := w,
        views := [.tagged .rs1, .tagged .rs2, .tagged .rd, .quotient, .gapWithZero],
        equations :=
          [⟨magnitude 1, word 3, magnitude 0 - magnitude 2⟩,
            ⟨one - z, magnitude 1 - magnitude 2 - one, low 4⟩,
            ⟨z, magnitude 1, 0⟩,
            ⟨bit 2 (w - 1) - bit 0 (w - 1), magnitude 2, 0⟩],
        comparison := none,
        signExtension := signExtension }

/-- The class of an opcode: its shape's class at its width.
`crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::class` -/
def MOpcode.integerClass (op : MOpcode) : IntegerClass :=
  op.shape.integerClass op.width

/-- The value of a record's logical bits read as one number: view $v$ occupies the bits from
its offset, $\sum_v \mathrm{value}_v \cdot 2^{\mathrm{offset}_v}$. Each view value is below
$2^{\mathrm{width}_v}$, so the views do not overlap. -/
def MRecord.logicalValue (op : MOpcode) (record : MRecord) : ℕ :=
  ((List.range op.integerClass.views.length).map fun view =>
    op.integerClass.viewValues record view * 2 ^ op.integerClass.viewOffset view).sum

/-- **Logical bit $t$ of a record**: bit $t$ of its views concatenated. These are the bits the
integer argument commits for the record.
`crates/binary-jolt-arith/src/integer/class.rs::IntegerClass::logical_bits` -/
def MRecord.logicalBit (op : MOpcode) (record : MRecord) (bit : ℕ) : Bool :=
  (record.logicalValue op).testBit bit

/-- **The integer equations of a record's class hold**: every equation, evaluated on the
record's view values, holds over $\mathbb{Z}$. -/
def ClassEquationsHold (op : MOpcode) (record : MRecord) : Prop :=
  ∀ equation ∈ op.integerClass.equations,
    equation.left.eval (op.integerClass.viewValues record) *
        equation.right.eval (op.integerClass.viewValues record) =
      equation.output.eval (op.integerClass.viewValues record)

/-- **The sparse checks of a record's class hold**: the comparison, if any, and the sign
extension of $rd$, if any. `crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def SparseChecksHold (op : MOpcode) (record : MRecord) : Prop :=
  (∀ comparison ∈ op.integerClass.comparison, comparison.Holds op.width record) ∧
    ∀ signBit ∈ op.integerClass.signExtension, SignExtended signBit record.rd

/-- **Every check of a record's class holds**: the integer equations and the sparse checks. -/
def MRecordChecks (op : MOpcode) (record : MRecord) : Prop :=
  ClassEquationsHold op record ∧ SparseChecksHold op record

/-- The integer bound $D_c$ of a class, in bits: 128 for the 64-bit classes and 64 for the W
forms. `crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::ClassDescriptor` (`defect_bits`) -/
def defectBits (op : MOpcode) : ℕ :=
  2 * op.width

end BinaryJoltQed.Piop.Integer.Records
