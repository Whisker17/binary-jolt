import BinaryJoltQed.Verifier.Chain.Defs.Run
import BinaryJoltQed.Verifier.Stages.Reduce.Sound

/-!
# Context and replay prefixes

The context reads public data from admission and all challenges from the seven draws.
A prefix constrains only the completed batches. Later draws may have any values.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

/-- The context splits both concatenated round points in low-coordinate order.
The verifier never draws coefficients for extension members on this path. -/
def ctxOf (t : Trace a) : EvalContext F128 where
  logT := a.logT
  widths := a.widths
  dims := a.dims
  pub := a.pub
  inputRam := a.inputRam
  protectedWords := a.protectedWords
  lowestAddress := a.lowestAddress.toBitVec
  encoded := a.encoded
  pcRange := a.pcRange
  θ := theta
  τ := t.outer.1.τ.get
  ρ₁ := (Memory.Read.addressPart t.outer.1.rounds).get
  r₁ := (Memory.Read.cyclePart t.outer.1.rounds).get
  x := t.slots.1.rounds.get
  r₃ := t.cycles.1.rounds.get
  τOut := t.read.1.τ.get
  aRam := (Memory.Read.addressPart t.read.1.rounds).get
  r₄ := (Memory.Read.cyclePart t.read.1.rounds).get
  r₅ := t.value.1.rounds.get
  aBc := t.bytecode.1.rounds.get
  r₆ := t.reduce.1.rounds.get
  laneA := t.slots.1.laneA
  laneB := t.slots.1.laneB
  γRead
    | .rs1 => t.read.1.γ[0]
    | .rs2 => t.read.1.γ[1]
    | .rd => t.read.1.γ[2]
    | _ => 0
  γProtect := t.read.1.γp
  γRamVal
    | .val => t.value.1.γv
    | .final => t.value.1.γf
  γBc := t.bytecode.1.γBc
  γRamRa
    | .read => t.reduce.1.γ[0]
    | .val => t.reduce.1.γ[1]
  δ
    | .variantBits => t.reduce.1.δ[0]
    | .posRa0 => t.reduce.1.δ[1]
    | .posRa1 => t.reduce.1.δ[2]
    | .shouldBranch => t.reduce.1.δ[3]
    | .inc => t.reduce.1.δ[4]
    | _ => 0
  μ := fun k => t.reduce.1.μ.toArray.getD k 0

/-- The challenge lists at successive batch boundaries record one continuous replay. -/
structure Cuts where
  start : List F128
  outer : List F128
  slots : List F128
  cycles : List F128
  read : List F128
  value : List F128
  bytecode : List F128
  reduce : List F128

/-- Each reached batch starts with the challenges left by its predecessor. -/
structure Prefix (m : Decode.Body a) (t : Trace a) (n : Nat) (cs : Cuts) : Prop where
  outer : 0 < n → (SpartanOuter.run a ⟨m.vectors⟩ m.outer).runReplay
    cs.start = .ok (t.outer, cs.outer)
  slots : 1 < n → (Router.Slots.run a (slotsIn t.outer.2) m.slots).runReplay
    cs.outer = .ok (t.slots, cs.slots)
  cycles : 2 < n → (Router.Cycles.run a (cyclesIn t.outer.2 t.slots.2) m.cycles).runReplay
    cs.slots = .ok (t.cycles, cs.cycles)
  read : 3 < n → (Memory.Read.run a (.fromRouter t.cycles.2 t.outer.2.vectors) m.memory.read).runReplay
    cs.cycles = .ok (t.read, cs.read)
  value : 4 < n → (Memory.Value.run a (.fromRead t.read.2) m.memory.value).runReplay
    cs.read = .ok (t.value, cs.value)
  bytecode : 5 < n → (Memory.Bytecode.run a (.fromUpstream t.cycles.2 t.read.2 t.value.2) m.memory.bytecode).runReplay
    cs.value = .ok (t.bytecode, cs.bytecode)
  reduce : 6 < n → (Reduce.Cycles.run a (reduceIn a t.cycles.2 t.read.2 t.value.2 t.bytecode.2) m.reduce).runReplay
    cs.bytecode = .ok (t.reduce, cs.reduce)

/-- Every reached batch uses the context's points, public values and challenges. -/
structure Agrees (m : Decode.Body a) (t : Trace a) (n : Nat) : Prop where
  outer : 0 < n → SpartanOuter.InputAgrees a (ctxOf t) ⟨m.vectors⟩ ∧
    SpartanOuter.Agrees (ctxOf t) a t.outer.1
  slots : 1 < n → Router.Slots.InputAgrees a (ctxOf t) (slotsIn t.outer.2) ∧
    Router.Slots.Agrees (ctxOf t) a t.slots.1
  cycles : 2 < n → Router.Cycles.InputAgrees a (ctxOf t) (cyclesIn t.outer.2 t.slots.2) ∧
    Router.Cycles.Agrees (ctxOf t) a t.cycles.1
  read : 3 < n → Memory.Read.InputAgrees a (ctxOf t) (.fromRouter t.cycles.2 t.outer.2.vectors) ∧
    Memory.Read.Agrees (ctxOf t) a t.read.1
  value : 4 < n → Memory.Value.InputAgrees (ctxOf t) (.fromRead t.read.2) ∧
    Memory.Value.Agrees (ctxOf t) a t.value.1
  bytecode : 5 < n → Memory.Bytecode.InputAgrees a (ctxOf t) (.fromUpstream t.cycles.2 t.read.2 t.value.2) ∧
    Memory.Bytecode.Agrees (ctxOf t) a t.bytecode.1
  reduce : 6 < n → Reduce.Cycles.InputAgrees a (ctxOf t) (reduceIn a t.cycles.2 t.read.2 t.value.2 t.bytecode.2) ∧
    Reduce.Cycles.Agrees (ctxOf t) a t.reduce.1

/-- The conclusion of a local stage theorem includes the weighted endpoints, all rounds, aliases, points and carried values. -/
def Conclusion {I G R P : Prop} (_ : I → G → R → P) : Prop := P

/-- The chain establishes each local conclusion in the same context, with no agreement premises left. -/
structure Sound (m : Decode.Body a) (t : Trace a) (n : Nat) (cs : Cuts) : Prop where
  outer : 0 < n → Conclusion
    (SpartanOuter.run_sound a ⟨m.vectors⟩ m.outer (ctxOf t)
      (c := t.outer.1) (o := t.outer.2) (cs := cs.start) (rest := cs.outer))
  slots : 1 < n → Conclusion
    (Router.Slots.run_sound a (slotsIn t.outer.2) m.slots (ctxOf t)
      (c := t.slots.1) (o := t.slots.2) (cs := cs.outer) (rest := cs.slots))
  cycles : 2 < n → Conclusion
    (Router.Cycles.run_sound a (cyclesIn t.outer.2 t.slots.2) m.cycles (ctxOf t)
      (c := t.cycles.1) (o := t.cycles.2) (cs := cs.slots) (rest := cs.cycles))
  read : 3 < n → Conclusion
    (Memory.Read.run_sound a (.fromRouter t.cycles.2 t.outer.2.vectors) m.memory.read (ctxOf t)
      (c := t.read.1) (o := t.read.2) (cs := cs.cycles) (rest := cs.read))
  value : 4 < n → Conclusion
    (Memory.Value.run_sound a (.fromRead t.read.2) m.memory.value (ctxOf t)
      (c := t.value.1) (o := t.value.2) (cs := cs.read) (rest := cs.value))
  bytecode : 5 < n → Conclusion
    (Memory.Bytecode.run_sound a (.fromUpstream t.cycles.2 t.read.2 t.value.2) m.memory.bytecode (ctxOf t)
      (c := t.bytecode.1) (o := t.bytecode.2) (cs := cs.value) (rest := cs.bytecode))
  reduce : 6 < n → Conclusion
    (Reduce.Cycles.run_sound a (reduceIn a t.cycles.2 t.read.2 t.value.2 t.bytecode.2) m.reduce (ctxOf t)
      (c := t.reduce.1) (o := t.reduce.2) (cs := cs.bytecode) (rest := cs.reduce))

end BinaryJoltQed.Verifier.Chain
