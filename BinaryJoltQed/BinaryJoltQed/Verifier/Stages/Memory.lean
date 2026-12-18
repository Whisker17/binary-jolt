import BinaryJoltQed.Verifier.Stages.Router.Cycles
import BinaryJoltQed.Verifier.Stages.Memory.Read
import BinaryJoltQed.Verifier.Stages.Memory.Value
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode
import BinaryJoltQed.Verifier.Stages.Reduce.Cycles

/-!
# Memory batches on the public RV64I path

`run` takes the router output through Read, Value and Bytecode on one transcript and
returns the input of `reduce.cycles` (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`stages/reduce/cycles/verify.rs::from_upstream`). Read and Value accept only native members.
Rust prepares Xbigint and M reductions before Read
(`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`). The M members join the Bytecode
batch after Value (`crates/binary-jolt-verifier/src/verifier/memory.rs::BytecodeHosts::members`). Public RV64I has no family members and draws no committed column point.
-/

namespace BinaryJoltQed.Verifier.Stages.Memory

open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Grinding

/-- The public memory sections in wire order. -/
structure Msg (adm : Admitted) where
  read : Read.Msg adm.logKRam adm.logT
  value : Value.Msg adm.logT
  bytecode : Bytecode.Msg adm.logKBytecode

/-- The read claims and the low six slot coordinates. -/
def Read.In.fromRouter {t : Nat} (c : Router.Cycles.Out t) (vectors : VectorVerifier) : Read.In t :=
  ⟨c.values.rs1, c.values.rs2, c.values.rdPre, c.values.ramRead,
    Vector.ofFn fun j : Fin 6 => c.x[j.val], c.r₃, vectors⟩

/-- The two RAM evaluations use the same address and bit point as the output check. -/
def Value.In.fromRead {a t : Nat} (r : Read.Out a t) : Value.In a t :=
  ⟨r.values.registersVal, r.values.ramVal, r.values.ramFinal, r.ramInitialInput,
    r.protectionWeight, r.aRam, r.p, r.r₄⟩

/-- Bytecode uses the read and write selectors from distinct native batches. -/
def Bytecode.In.fromUpstream {a t : Nat} (c : Router.Cycles.Out t) (r : Read.Out a t)
    (v : Value.Out a t) : Bytecode.In a t :=
  let u := c.values
  ⟨⟨u.imm, u.fallThroughPC, u.pcPlusImm, u.pc, u.nextPC, u.variant, u.shiftKind, u.accessKind,
    u.keyKind, u.branch, r.values.rs1Ra, r.values.rs2Ra, r.values.rdWa, v.values.rdWa,
    v.values.store⟩, c.x, r.aRam, c.r₃⟩

/-- Public programs proceed directly to Reduce after the address and column absorbs.
The stage costs add, with constant work for the handoffs. -/
def run (adm : Admitted) (c : Router.Cycles.Out adm.logT) (vectors : VectorVerifier)
    (m : Msg adm) : FS StageError (Reduce.Cycles.In adm × VectorVerifier) := do
  let (_, r) ← Read.run adm (.fromRouter c vectors) m.read
  let (_, v) ← Value.run adm (.fromRead r) m.value
  let (_, b) ← Bytecode.run adm (.fromUpstream c r v) m.bytecode
  let claims : Reduce.Cycles.Claims :=
    ⟨b.addressClaim, r.values.ramRa, v.values.ramRa, c.values.variantBits,
      c.values.pos0, c.values.pos1, c.values.shouldBranch, v.values.inc⟩
  pure (⟨claims, c.x, c.r₃, r.r₄, v.r₅, r.aRam, b.aBc, b.folds⟩, r.vectors)

end BinaryJoltQed.Verifier.Stages.Memory
