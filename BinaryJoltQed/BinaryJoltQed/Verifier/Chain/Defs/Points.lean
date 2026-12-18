import BinaryJoltQed.Verifier.Chain.Defs.Context
import BinaryJoltQed.Protocol.Catalogue.Flow

/-!
# Opening handoffs

The output maps use the producer's recorded output. The input maps read the consumer's stage input and the retained points of earlier claims.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

open Exec

/-- Each base relation belongs to one batch. The image evaluation has no producer. -/
def origin : RelationId → Option Nat
  | .spartanOuter => some 0
  | .routerShort => some 1
  | .routerCycleVariant | .routerCycleShift | .routerCycleMemory
  | .routerCycleCompare | .routerCycleBranch => some 2
  | .registersReadChecking | .ramReadChecking | .ramOutputCheck => some 3
  | .registersValEvaluation | .ramValEvaluation => some 4
  | .bytecodeReadAddress => some 5
  | .bytecodeReadCycle | .ramRaProduct | .bitsReduction | .chunkMirror => some 6
  | _ => none

/-- The producer emits the point in its output record. -/
def sent (t : Trace a) (batch : Nat) (q : OpeningId) : Option (Array F128) :=
  match batch with
  | 0 => some (t.outer.2.point q)
  | 1 => some (t.slots.2.point q)
  | 2 => t.cycles.2.point q
  | 3 => some (t.read.2.point q)
  | 4 => some (t.value.2.point q)
  | 5 => t.bytecode.2.point q
  | 6 => t.reduce.2.point q
  | _ => none

/-- The bytecode stage retains the cycle point of each selector while using only its address in the fold. -/
def bytecodePoint (t : Trace a) (q : OpeningId) : Array F128 :=
  let i := Memory.Bytecode.In.fromUpstream t.cycles.2 t.read.2 t.value.2
  match q.relation with
  | .registersReadChecking => slicePt i.aRam.toArray (a.logKRam - 5) 5 ++ t.read.2.r₄.toArray
  | .registersValEvaluation => Memory.Value.pointMap i.aRam.toArray t.read.2.p.toArray q t.value.2.r₅
  | _ => Router.Cycles.cyclePoint i.x.toArray q.polynomial i.r₃.toArray

def reducePoint (i : Reduce.Cycles.In a) (q : OpeningId) : Array F128 :=
  match q.relation with
  | .bytecodeReadAddress => i.aBc.toArray
  | .ramReadChecking => i.aRam.toArray ++ i.r₄.toArray
  | .ramValEvaluation => i.aRam.toArray ++ i.r₅.toArray
  | .registersValEvaluation => slicePt i.x.toArray 0 6 ++ i.r₅.toArray
  | _ => Router.Cycles.cyclePoint i.x.toArray q.polynomial i.r₃.toArray

/-- The consumer reads the coordinates of its input claim before the next sum-check. -/
def received (t : Trace a) (batch : Nat) (q : OpeningId) : Option (Array F128) :=
  match batch with
  | 1 => some (slotsIn t.outer.2).outerPoint.toArray
  | 2 => some (Router.Slots.pointMap q (cyclesIn t.outer.2 t.slots.2).x)
  | 3 =>
    let i := Memory.Read.In.fromRouter t.cycles.2 t.outer.2.vectors
    some (i.p.toArray ++ i.r₃.toArray)
  | 4 =>
    let i := Memory.Value.In.fromRead t.read.2
    let addr := if q.relation = .registersReadChecking then
      slicePt i.aRam.toArray (a.logKRam - 5) 5 else i.aRam.toArray
    let head := addr ++ i.p.toArray
    some (if q.relation = .ramOutputCheck then head else head ++ i.r₄.toArray)
  | 5 => some (bytecodePoint t q)
  | 6 => some (reducePoint (reduceIn a t.cycles.2 t.read.2 t.value.2 t.bytecode.2) q)
  | _ => none

/-- The consumer's resolver reads the actual scalar supplied by the chain. -/
def inputValue (t : Trace a) (batch : Nat) : OpeningId → F128 :=
  match batch with
  | 1 => Router.Slots.resolve a (slotsIn t.outer.2)
  | 2 => Router.Cycles.resolve a (cyclesIn t.outer.2 t.slots.2)
  | 3 => Memory.Read.resolve a (.fromRouter t.cycles.2 t.outer.2.vectors)
  | 4 => Memory.Value.resolve a (.fromRead t.read.2)
  | 5 => Memory.Bytecode.resolve a (.fromUpstream t.cycles.2 t.read.2 t.value.2)
  | 6 => Reduce.Cycles.resolve a (reduceIn a t.cycles.2 t.read.2 t.value.2 t.bytecode.2)
  | _ => fun _ => 0

def outputValue (t : Trace a) (batch : Nat) : OpeningId → F128 :=
  match batch with
  | 0 => t.outer.2.openings
  | 1 => t.slots.2.openings
  | 2 => t.cycles.2.openings
  | 3 => t.read.2.openings
  | 4 => t.value.2.openings
  | 5 => t.bytecode.2.openings
  | 6 => t.reduce.2.openings
  | _ => fun _ => 0

end BinaryJoltQed.Verifier.Chain
