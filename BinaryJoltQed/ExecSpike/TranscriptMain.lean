import BinaryJoltQed.Verifier.Transcript.Program

/-!
# Transcript interpreter overhead

Runs `R` rounds of "absorb three field elements, draw one" three ways: as an `FS` program under
`runDuplex`, as the same duplex calls made directly (`Duplex.absorb` of the encoded message,
then `drawDuplex`, recording every drawn element), and as the program under `runReplay` on the
drawn list, which does no Keccak work. The direct loop does the same encoding, decoding and
recording as the interpreter, so the difference between the first two is the free monad's
overhead. The executable fails unless the two duplex runs agree on the result, the final state
and the drawn list, and replay returns the same result with nothing left over. Usage:
`lake exe exec-spike-transcript [rounds]`.
-/

open BinaryJoltQed.Verifier.Transcript

def prog (fields : Array F128) : Nat → FS Unit F128
  | 0 => challenge
  | n + 1 => do
    absorbMsg (.fields fields)
    let _ ← challenge
    prog fields n

def direct (fields : Array F128) :
    Nat → Duplex → Array F128 → Except TranscriptError (F128 × Duplex × Array F128)
  | 0, d, acc => do
    let (v, d) ← drawDuplex 1 d
    pure (v[0], d, acc ++ v.toArray)
  | n + 1, d, acc => do
    let d := d.absorb (Msg.fields fields).encode
    let (v, d) ← drawDuplex 1 d
    direct fields n d (acc ++ v.toArray)

/-- Evaluate `f ()` between two clock reads; `f` is a closure, so the work happens inside. -/
def timed {β : Type} (f : Unit → β) (force : β → Bool) : IO (β × Nat) := do
  let t0 ← IO.monoNanosNow
  let r ← IO.lazyPure f
  if force r then pure () else IO.println "(forced)"
  let t1 ← IO.monoNanosNow
  return (r, t1 - t0)

def main (args : List String) : IO UInt32 := do
  let rounds := (args.head? >>= String.toNat?).getD 2000
  let seed := args.length.toUInt8
  let d₀ := Duplex.init ⟨#[seed, 1, 2, 3, 4, 5, 6, 7]⟩
  let fields : Array F128 := #[ofLE128 ⟨Array.replicate 16 (seed + 9)⟩ 0, 1, 0]
  let (r₁, tFS) ← timed (fun _ => (prog fields rounds).runDuplex d₀)
    fun | .ok (_, d, _) => d.absorbed == 0 | .error _ => false
  let (r₂, tDirect) ← timed (fun _ => direct fields rounds d₀ #[])
    fun | .ok (_, d, _) => d.absorbed == 0 | .error _ => false
  let (a₁, d₁, cs₁, a₂, d₂, cs₂) ← match r₁, r₂ with
    | .ok (a₁, d₁, cs₁), .ok (a₂, d₂, cs₂) => pure (a₁, d₁, cs₁, a₂, d₂, cs₂)
    | _, _ => throw (IO.userError "a duplex run failed")
  let list ← IO.lazyPure fun _ => cs₁.toList
  if list.length != cs₁.size then throw (IO.userError "the drawn list has the wrong length")
  let (r₃, tReplay) ← timed (fun _ => (prog fields rounds).runReplay list)
    fun | .ok (_, rest) => rest.isEmpty | .error _ => false
  let replayOk := match r₃ with | .ok (a, rest) => a == a₁ && rest.isEmpty | .error _ => false
  let agree := a₁ == a₂ && d₁ == d₂ && cs₁ == cs₂ && replayOk
  IO.println s!"runDuplex = direct duplex (result, state, draws), runReplay = runDuplex: {agree}"
  let ops := 2 * rounds + 1
  IO.println s!"rounds {rounds}, transcript operations {ops}"
  IO.println s!"runDuplex: {tFS / 1000} us, {tFS / ops} ns per operation"
  IO.println s!"direct duplex: {tDirect / 1000} us, {tDirect / ops} ns per operation"
  IO.println s!"runReplay: {tReplay / 1000} us, {tReplay / ops} ns per operation"
  return if agree then 0 else 1
