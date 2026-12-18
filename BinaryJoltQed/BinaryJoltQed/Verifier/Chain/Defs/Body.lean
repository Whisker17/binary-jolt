import BinaryJoltQed.Verifier.Commitment.Transparent
import BinaryJoltQed.Verifier.Stages.Memory
import BinaryJoltQed.Verifier.Stages.Router.Slots

/-!
# Native proof body

The decoder reads the execution stream after the commitment in Rust's order and returns the seven
typed messages and the opening. Each point nonce sits right before its draw and each round nonce
right after its round's coefficients (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream`,
driven by `crates/binary-jolt-verifier/src/verifier.rs::verify_body`). On the admitted public
`RV64I` path every read's size follows from the admitted dimensions, so the decoder reads the
whole body before any stage runs.
-/

namespace BinaryJoltQed.Verifier.Decode

open Grinding Stages Sumcheck

/-- The admitted dimensions fix every message size on the public path. -/
structure Body (a : Admitted) where
  vectors : VectorVerifier
  outer : SpartanOuter.Msg a.logT
  slots : Router.Slots.Msg
  cycles : Router.Cycles.Msg a.logT
  memory : Memory.Msg a
  reduce : Reduce.Cycles.Msg a
  opening : Exec.Committed

/-- The nonce of a point draw of `width` coordinates at `off`, none when the width's difficulty
is zero (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce`). -/
private def site (b : ByteArray) (off width : Nat) : Except DecodeError (List UInt64 × Nat) :=
  match bitsFor width with
  | .ok (some g) => do
    let (x, stop) ← readNonce b g off
    pure ([x.toUInt64], stop)
  | .ok none => .ok ([], off)
  | .error _ => .error .proofShape

/-- The opening is exactly the committed rows and ends the proof
(`TransparentOpening::read_stream`,
`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentOpening::read_stream`, then
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::finish`). -/
private def opening (a : Admitted) (b : ByteArray) (p : Nat) :
    Except DecodeError Exec.Committed := do
  let stop := p + 32 * 2 ^ a.logT
  if b.size < stop then throw .truncated
  if stop < b.size then throw .trailingBytes
  let some rows := Transparent.readOpening (b.extract p stop) ⟨a.logT⟩
    | throw .proofShape
  pure rows

/-- The decoder consumes the entire stream after the commitment: the `F2` nonce, the three
front-end batches, the `Output` nonce, the four later batches and the opening.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def body (a : Admitted) (b : ByteArray) (off : Nat) : Except DecodeError (Body a) := do
  let (tau, p) ← site b off (6 + a.logT)
  let (outer, p) ← SpartanOuter.decode a.logT b p
  let (slots, p) ← Router.Slots.decode b p
  let (cr, cn, cv, p) ← readStage a.logT 5 18 b p
  let (out, p) ← site b p a.logKRam
  let (rr, rn, rv, p) ← readStage (a.logKRam + a.logT) 3 7 b p
  let (vr, vn, vv, p) ← readStage a.logT 4 4 b p
  let (br, bn, bv, p) ← readStage a.logKBytecode 2 1 b p
  let (dr, dn, dv, p) ← readStage a.logT (Reduce.Cycles.degree a) 256 b p
  let rows ← opening a b p
  pure {
    vectors := { nonces := tau ++ out, plan := nativePlan a.logT a.logKRam }
    outer := outer
    slots := slots
    cycles := ⟨cr, cn, Router.Cycles.Values.ofVector cv⟩
    memory := ⟨⟨rr, rn, Memory.Read.Values.ofVector rv⟩,
      ⟨vr, vn, Memory.Value.Values.ofVector vv⟩, ⟨br, bn, bv[0]⟩⟩
    reduce := ⟨dr, dn, dv⟩
    opening := rows }

end BinaryJoltQed.Verifier.Decode
