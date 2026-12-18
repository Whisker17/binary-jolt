import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.Straddle.Defs.Columns
import BinaryJoltQed.Protocol.Tables.Succinct
import BinaryJoltQed.Spec.Defs.Admission

/-!
# The two straddle port families and their geometry

Under RV64IM_Zicclsm every load or store that straddles two RAM words has a record in one of two
*port families*: `StraddleLoad` for loads and `StraddleStore` for stores. Each family commits a
table of $2^m$ records. A record has one *flag* per straddling pair of access kind and byte
offset (the record's *pair*), at most one of which is set; an inactive record has every flag
zero. The batch `reduce.ports` authenticates these records. This file fixes the catalogue of
pairs, the public numbers that size each family (its *shape*), and the public functions the
members read: the equality polynomial, the word lift $\mathrm{lift}_b$ and the bit maps of the
record equations.

Only the two straddle families occur under this configuration: the Keccak, Xbigint and generic
port-call families need `Configuration::ap`, which needs Xgf128 or port calls.

## Main definitions

* `StraddleFamily`, `StraddlePair`, `StraddleFamily.pairs`, `StraddleFamily.flagCount`: the
  families and their flag catalogue.
* `kindCode`: the field code $c_k$ of an access kind.
* `PortGeometry.ofAdmitted`, `occupiedFamilies`: the families and sizes in the admitted header.
* `pointerWidths`, `digitStart`, `digitColumn`: the digits of both affine pointers in a record.
* `equalityPolynomial`, `equalityWeight`, `indexPoint`, `wordLift`: public multilinear helpers.
* `resultBit`, `deltaBit`: the bit maps of the load result and of the store increment.

## Main results

The statements are in `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Verifier.Transcript (F128)

/-- The exponent byte in the header belongs to the corresponding router family. -/
def StraddleFamily.headerFamily : StraddleFamily → Spec.StraddleFamily
  | .load => .load
  | .store => .store

/-- The position of the kind in the router catalogue, or zero if it cannot straddle.
`crates/binary-jolt-arith/src/straddle.rs::kind_code` -/
abbrev kindCodeNumber := Straddle.kindCode

/-- The link table and the router use the same field element for each kind.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::kind_projection` -/
abbrev kindCode := Straddle.kindCodeField

/-- The three coefficients of the router link, in kind, address and value order.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws` -/
abbrev LinkCoefficients := Straddle.LinkCoefficients

/-- The number of digits in a pointer with `bits` bits. Each digit has at most four bits.
`crates/binary-jolt-verifier/src/statement/straddle.rs::straddle_geometry` -/
def pointerChunks (bits : ℕ) : ℕ := (bits + 3) / 4

/-- The widths of the pointer digits, with the wider digits on the low bits.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine` -/
def pointerWidths (bits : ℕ) : List ℕ :=
  Protocol.Layout.balancedWidths bits (pointerChunks bits)

/-- The number of bits in digit `chunk`, or zero past the last digit. -/
def digitWidth (bits chunk : ℕ) : ℕ := (pointerWidths bits)[chunk]?.getD 0

/-- The first bit of digit `chunk` in the pointer, counting from the low end. -/
def digitStart (bits chunk : ℕ) : ℕ := ((pointerWidths bits).take chunk).sum

/-- The first stored column of digit `chunk`, relative to the pointer segments. Only nonzero
indicators occupy columns. Rust numbers them after three reserved columns in its scratch array.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine_digits` -/
def digitColumn (bits chunk : ℕ) : ℕ :=
  (((pointerWidths bits).take chunk).map Protocol.Layout.indicators).sum

/-- The number of indicator columns the record commits for a pointer. -/
def pointerWidth (bits : ℕ) : ℕ := Spec.pointerCells bits (pointerChunks bits)

/-- The public sizes of one record table in a trace of $2^t$ cycles, where $t$ is `logCycles`.
Both pointer layouts follow from these sizes.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs::straddle_family` -/
structure StraddleShape (logCycles : ℕ) where
  /-- The family has $2^m$ records for $m$ record coordinates. -/
  recordBits : ℕ
  /-- The number of bits in a relative RAM word index. -/
  logRamWords : ℕ

namespace StraddleShape

variable {logCycles : ℕ}

/-- The number of digits in the cycle pointer. -/
abbrev cycleChunks (_shape : StraddleShape logCycles) : ℕ := pointerChunks logCycles

/-- The number of digits in the RAM word pointer. -/
abbrev baseChunks (shape : StraddleShape logCycles) : ℕ := pointerChunks shape.logRamWords

/-- Every cycle digit wider than one bit needs a mirrored read. A single stored bit already
determines a one-hot pair.
`crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror` -/
def cycleMirrored (shape : StraddleShape logCycles) (chunk : Fin shape.cycleChunks) : Bool :=
  digitWidth logCycles chunk != 1

/-- The RAM word digits use the same mirror rule as the cycle digits.
`crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror` -/
def baseMirrored (shape : StraddleShape logCycles) (chunk : Fin shape.baseChunks) : Bool :=
  digitWidth shape.logRamWords chunk != 1

/-- The number of committed cycle indicators in one record. -/
abbrev cycleAuxWidth (_shape : StraddleShape logCycles) : ℕ := pointerWidth logCycles

/-- The number of committed RAM word indicators in one record. -/
abbrev baseAuxWidth (shape : StraddleShape logCycles) : ℕ := pointerWidth shape.logRamWords

end StraddleShape

/-- The sizes and occupied families that determine the port reductions.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortFamilies` -/
structure PortGeometry where
  /-- The trace has $2^t$ cycles for $t$ cycle coordinates. -/
  logCycles : ℕ
  /-- RAM has $2^a$ words for $a$ address coordinates. -/
  logRamWords : ℕ
  /-- The declared record capacity of each family, zero when the family is absent. -/
  recordCapacity : StraddleFamily → ℕ
  /-- A positive capacity denotes an occupied family. -/
  occupied : StraddleFamily → Bool

/-- The record coordinates of a family: the capacity rounded up to a power of two.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment::log_size` -/
def PortGeometry.recordExponent (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  Nat.clog 2 (geometry.recordCapacity family)

/-- The public sizes in the admitted header. An absent family has capacity zero and is not
occupied.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records` -/
def PortGeometry.ofAdmitted {registration : Spec.Registration} {logT : ℕ}
    (configured : Spec.Admitted registration logT) : PortGeometry :=
  { logCycles := logT
    logRamWords := configured.header.logKRam.toNat
    recordCapacity := fun family => configured.header.familySlots family.headerFamily
    occupied := fun family => configured.header.familySlots family.headerFamily != 0 }

/-- The table of each family uses the trace and RAM dimensions of the same header. -/
abbrev PortGeometry.shape (geometry : PortGeometry) (family : StraddleFamily) :
    StraddleShape geometry.logCycles :=
  ⟨geometry.recordExponent family, geometry.logRamWords⟩

/-- The number $m$ of record coordinates of a family. -/
abbrev PortGeometry.recordBits (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  (geometry.shape family).recordBits

-- NOTE: Rust also handles Keccak, Xbigint and generic port-call families here
-- (`stages/reduce/ports/family.rs::PortFamily`); under RV64IM_Zicclsm `Configuration::ap` is
-- false, so only the two straddle families can be occupied.
/-- The occupied families in key order: `StraddleLoad`, then `StraddleStore`. -/
def occupiedFamilies (geometry : PortGeometry) : List StraddleFamily :=
  [StraddleFamily.load, StraddleFamily.store].filter geometry.occupied

-- NOTE: Rust protects a family when it writes and `fields.read_writers > 0`
-- (`stages/reduce/ports/members.rs::PortFamily::parameters`). Under RV64IM_Zicclsm the only
-- writer is `StraddleStore`, and `read_writers > 0` exactly when it is occupied, so a family in
-- the batch is protected exactly when it is the store family. No straddle family has an
-- increment residual (`FamilyLowering::increment_residual` is false), so $\mu'$ is never drawn.
/-- Whether a family's write member carries the protection share and draws $\mu$: exactly the
store family. -/
def PortGeometry.protects (_geometry : PortGeometry) (family : StraddleFamily) : Bool :=
  family == StraddleFamily.store

/-- The field element of a bit: `1` for `true`, `0` for `false`. -/
def bitValue (bit : Bool) : F128 :=
  if bit then 1 else 0

/-- The Boolean point of the number `index` in `n` coordinates, least significant bit first. -/
def indexPoint (n index : ℕ) : Fin n → F128 :=
  Protocol.bits ⟨index % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩

/-- **The equality polynomial** $\mathrm{eq}(p, X) = \prod_i (p_i X_i + (1 - p_i)(1 - X_i))$ at
the point $p$ = `point`: at a Boolean point it is $1$ there and $0$ at every other Boolean
point. -/
def equalityPolynomial {n : ℕ} (point : Fin n → F128) : MvPolynomial (Fin n) F128 :=
  Protocol.eq (fun coordinate => MvPolynomial.C (point coordinate)) MvPolynomial.X

/-- The value $\mathrm{eq}(p, v)$ of the equality polynomial at the point $p$ = `point`, taken at
the point $v$ = `vertex`. -/
def equalityWeight {n : ℕ} (point vertex : Fin n → F128) : F128 :=
  Protocol.eq point vertex

/-- **The word lift** $\mathrm{lift}_b(V) = \sum_z \mathrm{eq}(b, z) V[z]$ of a 64-bit word $V$ at
the word-bit point $b$ of six coordinates: the multilinear extension of the bits of $V$, read at
$b$. It is injective on words when it holds for every $b$.
`crates/binary-jolt-verifier/src/points.rs::WordLift` -/
def wordLift (bitPoint : Fin 6 → F128) (word : BitVec 64) : F128 :=
  Protocol.lift word bitPoint

/-- **The bit of the old pair $B = M_0 \| M_1$ that bit $z$ of the load result $R_h$ copies**:
$B(8o + z)$ for $z < 8w$, the sign bit $B(8o + 8w - 1)$ above that for `LH` and `LW`, and none
otherwise or for a discard kind. This is the load result equation of the straddle record
(`docs/book/src/04-families.md`).
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_bit` -/
def resultBit (pair : StraddlePair) (bit : ℕ) : Option ℕ :=
  if pair.kind.discards then none
  else if bit < 8 * pair.kind.width then some (8 * pair.offset + bit)
  else if pair.kind.signExtends then some (8 * pair.offset + 8 * pair.kind.width - 1)
  else none

/-- **The source bit that bit $z$ of lane $\ell$ of the increment $D_h$ reads**: $v = 64\ell + z -
8o$ inside the store mask $0 \le v < 8w$, and none outside it. With it the increment equation of the
straddle record (`docs/book/src/04-families.md`) reads $D_h[\ell, z] = M_\ell[z] \oplus S[v]$ inside
the mask and $0$ outside.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_bit` -/
def deltaBit (pair : StraddlePair) (lane : Fin 2) (bit : ℕ) : Option ℕ :=
  if 8 * pair.offset ≤ 64 * lane.val + bit ∧
      64 * lane.val + bit - 8 * pair.offset < 8 * pair.kind.width then
    some (64 * lane.val + bit - 8 * pair.offset)
  else none

end BinaryJoltQed.Piop.Reduce.Ports
