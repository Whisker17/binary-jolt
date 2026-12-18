import BinaryJoltQed.Verifier.Chain.Defs.Body

/-!
# Public RV64I verification

The verifier runs seven batches on one duplex. It draws the column point after reduction and checks the transparent opening.
-/

namespace BinaryJoltQed.Verifier

open Stages Transcript Grinding

namespace Chain

/-- Each pair records the draws and output of one batch, in replay order. -/
structure Trace (a : Admitted) where
  outer : SpartanOuter.Draws a.logT × SpartanOuter.Out a.logT
  slots : Router.Slots.Draws × Router.Slots.Out
  cycles : Router.Cycles.Draws a.logT × Router.Cycles.Out a.logT
  read : Memory.Read.Draws a.logKRam a.logT × Memory.Read.Out a.logKRam a.logT
  value : Memory.Value.Draws a.logT × Memory.Value.Out a.logKRam a.logT
  bytecode : Memory.Bytecode.Draws a.logKBytecode × Memory.Bytecode.Out a.logKBytecode
  reduce : Reduce.Cycles.Draws a × Reduce.Cycles.Out a

/-- The `router/slots` input: the Spartan outer values and outer point. -/
def slotsIn {t : Nat} (o : SpartanOuter.Out t) : Router.Slots.In t :=
  ⟨o.values, o.outerPoint⟩

/-- The `router/cycles` input: the `router/slots` folds and point $x$, and the cycle part of
the Spartan outer point, its coordinates from 6 on. -/
def cyclesIn {t : Nat} (o : SpartanOuter.Out t) (s : Router.Slots.Out) : Router.Cycles.In t :=
  ⟨s.folds, s.x, Vector.ofFn fun j => o.outerPoint[6 + j.val]'(by omega)⟩

/-- Reduction uses the two RAM address claims at distinct cycle points.
See `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`. -/
def reduceIn (a : Admitted) (c : Router.Cycles.Out a.logT)
    (r : Memory.Read.Out a.logKRam a.logT) (v : Memory.Value.Out a.logKRam a.logT)
    (b : Memory.Bytecode.Out a.logKBytecode) : Reduce.Cycles.In a :=
  ⟨⟨b.addressClaim, r.values.ramRa, v.values.ramRa, c.values.variantBits,
    c.values.pos0, c.values.pos1, c.values.shouldBranch, v.values.inc⟩,
    c.x, c.r₃, r.r₄, v.r₅, r.aRam, b.aBc, b.folds⟩

/-- The verifier passes only stage outputs and decoded messages to the next batch. -/
def run (a : Admitted) (m : Decode.Body a) : FS StageError (Trace a) := do
  let o ← SpartanOuter.run a ⟨m.vectors⟩ m.outer
  let s ← Router.Slots.run a (slotsIn o.2) m.slots
  let c ← Router.Cycles.run a (cyclesIn o.2 s.2) m.cycles
  let r ← Memory.Read.run a (.fromRouter c.2 o.2.vectors) m.memory.read
  let v ← Memory.Value.run a (.fromRead r.2) m.memory.value
  let b ← Memory.Bytecode.run a (.fromUpstream c.2 r.2 v.2) m.memory.bytecode
  let d ← Reduce.Cycles.run a (reduceIn a c.2 r.2 v.2 b.2) m.reduce
  pure ⟨o, s, c, r, v, b, d⟩

/-- On a single sheet the verifier draws the eight column coordinates from the state after
reduction, with no absorb before them: `SheetFold::new` draws no sheet challenge for one sheet
(`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new`), and
`challenge_vector(LOG_SHEET_COLUMNS)` draws the coordinates
(`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`). -/
def finish {a : Admitted} (st : Transparent.State) (m : Decode.Body a) (t : Trace a) :
    FS Transparent.TransparentError Unit := do
  let ρ ← drawF 8
  Transparent.verifyOpening () st (t.reduce.2.opening ρ.toArray) m.opening

/-- The detailed result distinguishes failures that the public error type groups under proof shape. -/
inductive Error where
  | front (e : VerifierError)
  | batch (e : Failure StageError)
  | scheme (e : Failure Transparent.TransparentError)
  deriving Repr

/-- The commitment binds the initial duplex before the stage prefix runs. -/
def check (s : Statement) (proof : ByteArray) : Except Error Unit := do
  let (h, off) ← (Decode.fixtureHeader proof).mapError fun e => .front (.decode e)
  let a ← (admitChecks s h).mapError fun e => .front (.admission e)
  let m ← (Decode.body a proof off).mapError fun e => .front (.decode e)
  let g : BitsGeometry := ⟨a.logT⟩
  let some cm := Transparent.readCommitment h.commitment g | throw (.front (.decode .proofShape))
  let init ← a.preamble.mapError .front
  let (st, start, _) ← ((Transparent.verifyCommit () g .publicTrace cm).runDuplex init).mapError
    .scheme
  let (t, after, _) ← ((run a m).runDuplex start).mapError .batch
  let _ ← ((finish st m t).runDuplex after).mapError .scheme
  t.read.2.vectors.finish.mapError fun e => .batch (.stage (.grinding e))

end Chain

/-- The public verifier retains front-end errors. Call `Chain.check` for batch and opening diagnostics. -/
def verify (s : Statement) (proof : ByteArray) : Except VerifierError Unit :=
  (Chain.check s proof).mapError fun
    | .front e => e
    | .batch _ | .scheme _ => .decode .proofShape

end BinaryJoltQed.Verifier
