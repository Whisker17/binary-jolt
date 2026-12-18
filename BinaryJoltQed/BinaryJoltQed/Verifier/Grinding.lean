import BinaryJoltQed.Verifier.Decode
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# Native challenge phases

The public RV64I plan has three phases. Spartan draws the F2 point. Read draws the Output
point and then three register coefficients as separate scalars. RegisterRead shares the
Output proof of work and takes no nonce. With no port writers, the verifier draws the RAM
protection scalar directly after its tag.

Rust builds this plan in `crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::native`,
`grinding.rs::PhaseTable::insert_read_phases` and `grinding.rs::PhaseTable::planned_phases`.
The linear group has loss one. Joining it to Output leaves the price unchanged
(`grinding.rs::PlanEntry::append_tail`). The statement fixes both point lengths. Lean stores
the lengths and computes their prices on entry. Only a positive price consumes a nonce
(`grinding/vector.rs::VectorVerifier::grind`). `grindShape_of_precheck` shows that the
transcript can then reject only on the hash test.

A failed proof of work gives the transcript error `grindRejected` and an oversized draw gives
`challengeTooLong`. Rust reports `PredicateFailed` in both cases. A failure ends the Lean
program. Rust also marks its cursor as failed. Family phases and replanning are out of scope.
-/

namespace BinaryJoltQed.Verifier.Grinding

open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Decode

/-- `usize::bit_width`: the number of bits of `x`, zero for zero. -/
def bitWidth (x : Nat) : Nat := if x = 0 then 0 else x.log2 + 1

/-- The difficulty of a vector of `length` elements is the saturating bit width of `length - 1`
(`crates/binary-jolt-verifier/src/grinding.rs::phase_bits`). Zero gives `none`, a site without a nonce. A width above
`maxGrindBits` is an error carrying the width (`GrindBits.new?`,
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::new`). -/
def bitsFor (length : Nat) : Except Nat (Option GrindBits) :=
  let bits := bitWidth (length - 1)
  if bits = 0 then .ok none
  else
    match GrindBits.new? bits with
    | some g => .ok (some g)
    | none => .error bits

/-- The two native point draws. -/
inductive TauSite where
  | f2
  | output
  deriving DecidableEq, Repr

/-- A point of a planned length or a linear group of three scalar draws. -/
inductive Phase where
  | point (site : TauSite) (length : Nat)
  | registerRead
  deriving DecidableEq, Repr

/-- The statement determines the point lengths before the first draw. -/
def nativePlan (logT logKRam : Nat) : List Phase :=
  [.point .f2 (6 + logT), .point .output logKRam, .registerRead]

/-- The errors of the vector verifier (`GrindingError`,
`crates/binary-jolt-verifier/src/grinding/vector.rs::GrindingError`). `site` is the position of the
site in the plan. `Exhausted` is the prover's and `PredicateFailed` is a transcript error here (see
the module note). -/
inductive GrindingError where
  /-- `NonceOutOfRange`: the nonce is not below `GrindBits.bound`. -/
  | nonceOutOfRange (site : Nat)
  /-- `MissingNonce`: a site of positive difficulty has no nonce. -/
  | missingNonce (site : Nat)
  /-- `LeftoverNonces`: the plan ended with unused nonces. -/
  | leftoverNonces
  /-- `PlanMismatch`: the site is not the next one of the plan, or its difficulty is above
  `maxGrindBits`. -/
  | planMismatch (site : Nat)
  /-- `PlanNotExhausted`: `finish` before every planned site was met. -/
  | planNotExhausted
  deriving DecidableEq, Repr

/-- The unconsumed phase nonces, in wire order, and the next planned phase
(`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseCursor`,
`grinding/vector.rs::PhaseNonces`). -/
structure VectorVerifier where
  nonces : List UInt64
  plan : List Phase
  next : Nat := 0
  deriving DecidableEq, Repr

namespace VectorVerifier

/-- Check one nonce against the difficulty and the exclusive bound
(`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound`). -/
def nonceCheck (pos : Nat) : Option GrindBits → Option UInt64 → Except GrindingError Nat
  | some g, some n => if g.bound ≤ n.toNat then .error (.nonceOutOfRange pos) else .ok g.bits
  | some _, none => .error (.missingNonce pos)
  | none, some _ => .error .leftoverNonces
  | none, none => .ok 0

/-- Select a nonce only for a positive difficulty. -/
def nonce (v : VectorVerifier) (price : Option GrindBits) : Option UInt64 :=
  if price.isSome then v.nonces.head? else none

/-- Check the next point site and its planned price before touching the transcript. -/
def precheck (v : VectorVerifier) (site : TauSite) (len : Nat) :
    Except GrindingError (Nat × Option UInt64) := do
  unless v.plan[v.next]? = some (.point site len) do throw (.planMismatch v.next)
  let price ← (bitsFor len).mapError fun _ => .planMismatch v.next
  let bits ← nonceCheck v.next price (v.nonce price)
  pure (bits, v.nonce price)

/-- Check the proof of work for the planned point. Only positive prices consume a nonce. -/
def protect {ε : Type} (lift : GrindingError → ε) (v : VectorVerifier) (site : TauSite)
    (len : Nat) : FS ε VectorVerifier :=
  match v.precheck site len with
  | .error e => failWith (lift e)
  | .ok (bits, n) => do
    checkGrind bits n
    pure { v with next := v.next + 1, nonces := if n.isSome then v.nonces.tail else v.nonces }

/-- Rust checks the planned site and nonce before checking the requested point length
(`crates/binary-jolt-verifier/src/grinding/vector.rs::PhaseDraws::point`). -/
def draw {ε : Type} (lift : GrindingError → ε) (v : VectorVerifier) (site : TauSite)
    (len : Nat) : FS ε (Vector F128 len × VectorVerifier) := do
  let some (.point _ planned) := v.plan[v.next]? | failWith (lift (.planMismatch v.next))
  let v' ← protect lift v site planned
  unless len = planned do failWith (lift (.planMismatch v.next))
  let values ← drawF len
  pure (values, v')

/-- The zero-bit tail of Output. RV64I has no reflected high halves
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::finish_read`,
`grinding/vector.rs::PhaseDraws::linear_scalars`). -/
def registerRead {ε : Type} (lift : GrindingError → ε) (v : VectorVerifier) :
    FS ε (Vector F128 3 × VectorVerifier) := do
  unless v.plan[v.next]? = some .registerRead do failWith (lift (.planMismatch v.next))
  let rs1 ← challenge
  let rs2 ← challenge
  let rd ← challenge
  pure (#v[rs1, rs2, rd], { v with next := v.next + 1 })

/-- Check phase exhaustion before nonce exhaustion
(`crates/binary-jolt-verifier/src/grinding/vector.rs::VectorVerifier::finish`). -/
def finish (v : VectorVerifier) : Except GrindingError Unit := do
  unless v.next = v.plan.length do throw .planNotExhausted
  unless v.nonces.isEmpty do throw .leftoverNonces

/-- `nonceCheck` implies the shape the transcript checks. -/
theorem grindShape_of_nonceCheck {pos bits : Nat} {b : Option GrindBits} {nonce : Option UInt64}
    (h : nonceCheck pos b nonce = .ok bits) : grindShape bits nonce = true := by
  match b, nonce with
  | some g, some n =>
    simp only [nonceCheck] at h
    split at h
    · cases h
    · rename_i hlt
      cases h
      have hp := g.pos
      have hl := g.le
      simp only [grindShape, maxPowBits, GrindBits.bound, maxGrindBits, Bool.and_eq_true,
        decide_eq_true_eq] at *
      exact ⟨⟨hp, decide_eq_true (by omega)⟩, by omega⟩
  | some _, none => cases h
  | none, some _ => cases h
  | none, none =>
    cases h
    rfl

/-- `precheck` implies the shape the transcript checks (`grindShape`), so after `precheck`
passes, the proof of work of `protect` fails only on the hash test. -/
theorem grindShape_of_precheck {v : VectorVerifier} {site : TauSite} {degree bits : Nat}
    {n : Option UInt64} (h : v.precheck site degree = .ok (bits, n)) :
    grindShape bits n = true := by
  unfold precheck at h
  by_cases hs : v.plan[v.next]? = some (.point site degree)
  · cases hb : bitsFor degree with
    | error e => simp [hs, hb, Except.mapError, bind, Except.bind] at h
    | ok b =>
      cases hc : nonceCheck v.next b (v.nonce b) with
      | error e => simp [hs, hb, hc, Except.mapError, bind, Except.bind] at h
      | ok k =>
        simp [hs, hb, hc, Except.mapError, bind, Except.bind, pure, Except.pure] at h
        obtain ⟨rfl, rfl⟩ := h
        exact grindShape_of_nonceCheck hc
  · simp [hs, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h

end VectorVerifier

end BinaryJoltQed.Verifier.Grinding
