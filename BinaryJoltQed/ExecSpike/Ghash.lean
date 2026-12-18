/-!
# Spike only: a stand-in two-limb GF(2^128) multiply

A measurement stand-in for the zero-import GHASH kernel that CompPoly is gaining. It is not part
of the executable layer and has no proofs. It exists so that the core-only spike executable has
field arithmetic of roughly the speed the CompPoly kernel will have, and it is deleted once that
kernel is released. `ExecSpike/MathlibMain.lean` checks it against `ConcreteBF128Ghash.mul`.

Elements are polynomials over GF(2) modulo `X^128 + X^7 + X^2 + X + 1` in the polynomial basis:
bit `i` of `lo` is the coefficient of `X^i`, bit `i` of `hi` that of `X^(64+i)`, the layout of
CompPoly's `ConcreteBF128Ghash.toBitVec`. The 64-bit carry-less product uses integer
multiplication on bit-sliced operands with holes (four residues mod 4), as in BearSSL's
`ghash_ctmul64.c`.
-/

namespace ExecSpike

/-- A GF(2^128) element as two 64-bit limbs. -/
structure G where
  lo : UInt64
  hi : UInt64
  deriving BEq, Inhabited

/-- The low 64 bits of the carry-less product of two 64-bit words. -/
@[inline] def bmul64 (x y : UInt64) : UInt64 :=
  let m1 : UInt64 := 0x1111111111111111
  let m2 : UInt64 := 0x2222222222222222
  let m4 : UInt64 := 0x4444444444444444
  let m8 : UInt64 := 0x8888888888888888
  let x0 := x &&& m1
  let x1 := x &&& m2
  let x2 := x &&& m4
  let x3 := x &&& m8
  let y0 := y &&& m1
  let y1 := y &&& m2
  let y2 := y &&& m4
  let y3 := y &&& m8
  let z0 := (x0 * y0) ^^^ (x1 * y3) ^^^ (x2 * y2) ^^^ (x3 * y1)
  let z1 := (x0 * y1) ^^^ (x1 * y0) ^^^ (x2 * y3) ^^^ (x3 * y2)
  let z2 := (x0 * y2) ^^^ (x1 * y1) ^^^ (x2 * y0) ^^^ (x3 * y3)
  let z3 := (x0 * y3) ^^^ (x1 * y2) ^^^ (x2 * y1) ^^^ (x3 * y0)
  (z0 &&& m1) ||| (z1 &&& m2) ||| (z2 &&& m4) ||| (z3 &&& m8)

/-- Bit reversal of a 64-bit word. -/
@[inline] def rev64 (x : UInt64) : UInt64 :=
  let x := ((x &&& 0x5555555555555555) <<< 1) ||| ((x >>> 1) &&& 0x5555555555555555)
  let x := ((x &&& 0x3333333333333333) <<< 2) ||| ((x >>> 2) &&& 0x3333333333333333)
  let x := ((x &&& 0x0F0F0F0F0F0F0F0F) <<< 4) ||| ((x >>> 4) &&& 0x0F0F0F0F0F0F0F0F)
  let x := ((x &&& 0x00FF00FF00FF00FF) <<< 8) ||| ((x >>> 8) &&& 0x00FF00FF00FF00FF)
  let x := ((x &&& 0x0000FFFF0000FFFF) <<< 16) ||| ((x >>> 16) &&& 0x0000FFFF0000FFFF)
  (x <<< 32) ||| (x >>> 32)

/-- The high 64 bits of the carry-less product of two 64-bit words. -/
@[inline] def bmul64hi (x y : UInt64) : UInt64 :=
  rev64 (bmul64 (rev64 x) (rev64 y)) >>> 1

/-- Multiplication: Karatsuba over the limbs, then reduction by `X^128 = X^7 + X^2 + X + 1`. -/
@[inline] def G.mul (a b : G) : G :=
  let l0 := bmul64 a.lo b.lo
  let l1 := bmul64hi a.lo b.lo
  let h0 := bmul64 a.hi b.hi
  let h1 := bmul64hi a.hi b.hi
  let sa := a.lo ^^^ a.hi
  let sb := b.lo ^^^ b.hi
  let m0 := bmul64 sa sb ^^^ l0 ^^^ h0
  let m1 := bmul64hi sa sb ^^^ l1 ^^^ h1
  let p0 := l0
  let p1 := l1 ^^^ m0
  let p2 := h0 ^^^ m1
  let p3 := h1
  let o := (p3 >>> 63) ^^^ (p3 >>> 62) ^^^ (p3 >>> 57)
  let r0 := p0 ^^^ p2 ^^^ (p2 <<< 1) ^^^ (p2 <<< 2) ^^^ (p2 <<< 7) ^^^
    o ^^^ (o <<< 1) ^^^ (o <<< 2) ^^^ (o <<< 7)
  let r1 := p1 ^^^ p3 ^^^ ((p3 <<< 1) ||| (p2 >>> 63)) ^^^ ((p3 <<< 2) ||| (p2 >>> 62)) ^^^
    ((p3 <<< 7) ||| (p2 >>> 57))
  ⟨r0, r1⟩

instance : Add G := ⟨fun a b => ⟨a.lo ^^^ b.lo, a.hi ^^^ b.hi⟩⟩
instance : Mul G := ⟨G.mul⟩
instance : Zero G := ⟨⟨0, 0⟩⟩
instance : One G := ⟨⟨1, 0⟩⟩

end ExecSpike
