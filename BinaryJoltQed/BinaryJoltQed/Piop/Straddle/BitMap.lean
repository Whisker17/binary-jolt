import BinaryJoltQed.Piop.Straddle.Defs.Family
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

/-!
# Bit maps of crossing loads and stores

A crossing record of class $h = (k, o)$ reads the two words $M_0, M_1$ at $A$ and $A + 1$ before
its cycle. Write $B$ for their concatenation, so bit $i$ of $B$ is bit $i \bmod 64$ of
$M_{\lfloor i/64 \rfloor}$. Every output bit of a crossing either copies one bit of $B$ or is
zero:

* bit $z$ of the load result $R_h$ copies $B(8o + z)$ for $z < 8w$, the sign bit $B(8o + 8w - 1)$
  above that for `LH` and `LW`, and nothing otherwise or for a discard kind;
* bit $z$ of lane $\ell$ of the store increment $D_h$ reads source bit $v = 64\ell + z - 8o$
  inside the mask $0 \le v < 8w$, and is zero outside it.

Epoch 1 commits neither $B$ nor the store source. The verifier instead tests a weighted sum of
each record's bit equations, $O + R_h(B) = 0$ for a load with output $O$ and
$D_h + \mathrm{mask}\cdot(B + S) = 0$ for a store with source $S$. Under coefficients $w_i$ on
the output bits, that sum is linear in the trace word ($O$ or $S$) and in $B$. Its transpose
sends each output weight to the input it copies. Sign extension sends many output weights to the
same input bit, and the transpose adds them.

The forward maps take an arbitrary commutative ring, with the bits of the trace word and of $B$
as ring elements. Over a field of characteristic two with Boolean inputs, a vanishing forward
value is the bit equation itself.

## Main definitions

* `resultBit`, `deltaBit`: the bit maps of a load result and a store increment.
* `resultWord`, `deltaWord`: the forward word maps.
* `Family.valueBits`, `Family.outputWidth`: the bit coordinates of a family's value point.
* `forward`: the value of one output bit's equation as a ring element.
* `backTrace`, `backWord`: the transpose, as the verifier tabulates it.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Bytecode
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)

/-- The bit of $B$ that bit `z` of the load result copies: $8o + z$ below the width $8w$, the
sign bit $8o + 8w - 1$ above it for `LH` and `LW`, and none otherwise or for a discard kind.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_bit` -/
def resultBit (pair : StraddlePair) (z : ℕ) : Option ℕ :=
  if pair.kind.discards then none
  else if z < 8 * pair.kind.width then some (8 * pair.offset + z)
  else if pair.kind.signExtends then some (8 * pair.offset + 8 * pair.kind.width - 1)
  else none

/-- The source bit $v = 64\ell + z - 8o$ that bit `z` of lane `lane` of the store increment
reads, inside the mask $0 \le v < 8w$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_bit` -/
def deltaBit (pair : StraddlePair) (lane z : ℕ) : Option ℕ :=
  if 8 * pair.offset ≤ 64 * lane + z ∧ 64 * lane + z - 8 * pair.offset < 8 * pair.kind.width then
    some (64 * lane + z - 8 * pair.offset)
  else none

/-- The load result $R_h(B)$ of the old pair $B$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_word` -/
def resultWord (pair : StraddlePair) (old : BitVec 128) : BitVec 64 :=
  BitVec.ofFnLE fun z : Fin 64 => (resultBit pair z.val).elim false old.getLsbD

/-- Lane `lane` of the store increment $D_h(B, S)$: bit `z` is $B(64\ell + z) \oplus S(v)$ inside
the mask and zero outside it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_words` -/
def deltaWord (pair : StraddlePair) (old : BitVec 128) (source : BitVec 64) (lane : ℕ) :
    BitVec 64 :=
  BitVec.ofFnLE fun z : Fin 64 =>
    (deltaBit pair lane z.val).elim false fun v => old.getLsbD (64 * lane + z.val) ^^ source.getLsbD v

/-- The number of bit coordinates of a family's value point: six for a load and seven for a
store, whose high coordinate selects the lane.
`crates/binary-jolt-verifier/src/admission/descriptor/soundness.rs::Certificate::straddle_value_width` -/
def Family.valueBits : Family → ℕ
  | .load => 6
  | .store => 7

/-- The output bits of one record: the 64 bits of the load result, or the 128 bits of both
increment lanes. -/
def Family.outputWidth (family : Family) : ℕ := 2 ^ family.valueBits

variable {F : Type} [CommRing F]

/-- The value of output bit `i` of one record's equation, linear in the trace word bits `S` and
the old pair bits `M lane z`. For a load it is $O_i + R_h[i]$ with $O$ = `S`. For a store it is
the masked part $B(i) + S(v)$ of $D_h[i]$, to which the committed increment adds separately. It
is zero from the family's output width on.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::result_word`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_words` -/
def forward (family : Family) (pair : StraddlePair) (S : ℕ → F) (M : ℕ → ℕ → F) (i : ℕ) : F :=
  match family with
  | .load => if i < 64 then S i + (resultBit pair i).elim 0 (fun j => M (j / 64) (j % 64)) else 0
  | .store =>
    if i < 128 then (deltaBit pair (i / 64) (i % 64)).elim 0 (fun v => M (i / 64) (i % 64) + S v)
    else 0

/-- The transposed weight on bit `v` of the trace word. A load copies its output weights. A store
adds the weights of every masked output bit that reads source bit `v`.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::backwards` -/
def backTrace (family : Family) (pair : StraddlePair) (bits : ℕ → F) (v : ℕ) : F :=
  match family with
  | .load => if v < 64 then bits v else 0
  | .store => ∑ i ∈ Finset.range 128, if deltaBit pair (i / 64) (i % 64) = some v then bits i else 0

/-- The transposed weight on bit `z` of old word `lane`. A load adds the weights of every output
bit that copies bit $64\ell + z$ of $B$, so all sign copies meet at the sign bit. A store keeps
the weight of the masked output bit $64\ell + z$.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::backwards` -/
def backWord (family : Family) (pair : StraddlePair) (bits : ℕ → F) (lane z : ℕ) : F :=
  if z < 64 then
    match family with
    | .load => ∑ o ∈ Finset.range 64, if resultBit pair o = some (64 * lane + z) then bits o else 0
    | .store => if (deltaBit pair lane z).isSome then bits (64 * lane + z) else 0
  else 0

/-- A Boolean as a ring element. -/
def boolF (b : Bool) : F := if b then 1 else 0

/-- The bits of a word as ring elements. -/
def wordBits (w : BitVec 64) : ℕ → F := fun z => boolF (w.getLsbD z)

/-- The bits of the old pair as ring elements, by lane and bit. -/
def pairBits (old : BitVec 128) : ℕ → ℕ → F := fun lane z => boolF (old.getLsbD (64 * lane + z))

-- The 26 load and 11 store classes.
#guard Family.load.pairs.length == 26 && Family.store.pairs.length == 11

-- `LH` at offset 7 reads byte 7 of M₀ and byte 0 of M₁ and extends the sign of the second.
-- `SD` at offset 1 shifts the source up one byte across the boundary.
#guard resultWord ⟨.LH, 7⟩ ((0x80#128 <<< 64) ||| (0xFF#128 <<< 56)) == 0xFFFFFFFFFFFF80FF#64 &&
  deltaWord ⟨.SD, 1⟩ 0 0x1122334455667788#64 0 == 0x2233445566778800#64 &&
  deltaWord ⟨.SD, 1⟩ 0 0x1122334455667788#64 1 == 0x11#64

-- Every load class copies only bits of the 128-bit pair, and every store class reads only
-- source bits below 64.
#guard Family.load.pairs.all fun p => (List.range 64).all fun z => (resultBit p z).all (· < 128)
#guard Family.store.pairs.all fun p =>
  (List.range 2).all fun lane => (List.range 64).all fun z => (deltaBit p lane z).all (· < 64)

-- The transpose identity on integer weights and inputs, for all 37 classes.
#guard [Family.load, Family.store].all fun family => family.pairs.all fun p =>
  let bits : ℕ → ℤ := fun i => (i : ℤ) * 3 - 50
  let S : ℕ → ℤ := fun v => (v : ℤ) * v % 11 - 4
  let M : ℕ → ℕ → ℤ := fun lane z => ((64 * lane + z : ℕ) : ℤ) % 7 + 2
  (∑ i ∈ Finset.range family.outputWidth, bits i * forward family p S M i) ==
    ∑ v ∈ Finset.range 64, backTrace family p bits v * S v +
      ∑ lane ∈ Finset.range 2, ∑ z ∈ Finset.range 64, backWord family p bits lane z * M lane z

end BinaryJoltQed.Piop.Straddle
