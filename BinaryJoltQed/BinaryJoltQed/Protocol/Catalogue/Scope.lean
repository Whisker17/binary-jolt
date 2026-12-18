import BinaryJoltQed.Protocol.Mirror
import BinaryJoltQed.Protocol.Catalogue.Ids
import BinaryJoltQed.Protocol.Tables.Layout

/-! # The base-path scope of derived ids and challenges

`DerivedId.modelled` and `ChallengeId.modelled` say which derived ids and challenges the trusted
semantics models: the base-path ones, at the indices Rust accepts. Guards at the end of this file
check the classifications against the generated base-path tags. `Semantics.lean` imports this
file and gates `DerivedId.value` and `ChallengeId.value` on these classifications, so an
unmodelled id has value zero.

The guards at the end compare each classification with the generated `ctorTags` and `basePathTags`
of `Protocol/Catalogue/Ids.lean`: for every outer constructor, every inner constructor, and every
`Router` and `CycleWeight` payload that occurs inside a `DerivedId`, an id is modelled exactly when
all of its constructor tags are base-path tags. Natural-number payloads are sampled at 0; the index
bounds in `DerivedId.modelled` are separate. The derived-id checks give the same result at every
layout (`derivedChecks_layout`): the only layout-dependent sample is `mirrorWeight 0`, and every
layout has at least the two position chunks. Every `match` names every constructor, so a new
generated constructor breaks the build here until it is classified.
-/

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)

/-- Whether a derived id is modelled at layout `widths`: its outer and inner constructors are in
`basePathTags` (the guards of this file check this per constructor and per `Router` and
`CycleWeight` payload), at an index the base path uses
(`wordWeight n` for $n<8$, `posZero i` for $i<2$, `columnWeight y` for $y<256$,
`mirrorWeight c` for a chunk of `widths`). No base-path expression uses another id, though Rust
still computes some of them: `derive_output_term` of `BytecodeReadAddress` accepts
`HaltCoefficient` (`stages/memory/bytecode/bytecode_read.rs::derive_output_term`). -/
def DerivedId.modelled (widths : ChunkWidths) : DerivedId → Bool
  | .spartanOuter .eqTau => true
  | .routerShort (.routeWeight _r) => true
  | .routerShort .controlOne => true
  | .routerCycle _r .eqCycle => true
  | .routerCycle _r (.wordWeight n) => decide (n < 8)
  | .routerCycle _r .oneWeight => true
  | .routerCycle _r (.countWeight _) => false
  | .registersReadChecking .eqCycle => true
  | .registersReadChecking .rs1Domain => false
  | .registersReadChecking .portTargets => false
  | .registersReadChecking .portProtect => false
  | .ramReadChecking .eqCycle => true
  | .ramReadChecking .rs1Domain => false
  | .ramReadChecking .portTargets => false
  | .ramReadChecking .portProtect => false
  | .ramOutputCheck .eqTau => true
  | .ramOutputCheck .ioMask => true
  | .ramOutputCheck .valIo => true
  | .registersValEvaluation .lt => true
  | .registersValEvaluation .registersInitial => true
  | .registersValEvaluation .registersFinal => true
  | .ramValEvaluation .lt => true
  | .ramValEvaluation .ramInitialInput => true
  | .ramValEvaluation .ramInitialSnapshot => false
  | .ramValEvaluation .ramFinalSnapshot => false
  | .ramValEvaluation .protectionWeight => true
  | .ramValEvaluation .eqReadCycle => true
  | .bytecodeReadAddress .entryPc => true
  | .bytecodeReadAddress .finalPc => true
  | .bytecodeReadAddress .eqFinal => true
  | .bytecodeReadAddress (.haltCoefficient _i) => false
  | .bytecodeReadAddress .straddleFold => false
  | .bytecodeReadCycle (.bytecodeFold _w) => true
  | .bytecodeReadCycle (.weight _w) => true
  | .bytecodeReadCycle .captureFold => false
  | .bytecodeReadCycle .captureWeight => false
  | .bytecodeReadCycle .addressFold => false
  | .bytecodeReadCycle .addressWeight => false
  | .ramRaProduct .eqRead => true
  | .ramRaProduct .eqVal => true
  | .bitsReduction (.posZero i) => decide (i < 2)
  | .bitsReduction (.columnWeight y) => decide (y < Layout.width)
  | .bitsReduction .straddleColumns => false
  | .imageInitEval _d => false
  | .chunkMirror .mirrorInput => true
  | .chunkMirror .eqCycle => true
  | .chunkMirror (.mirrorWeight c) => decide (c < (certifiedIndices (Layout.constraintChunks widths)).length)
  | .linkCycleGf _d => false
  | .linkCycleCl _d => false

/-- Whether a challenge id is modelled: its outer and inner constructors are in `basePathTags`
(the guards of this file check this per constructor). The bytecode consumer and capture
coefficients, `incLink`, `bridge` and the link challenges are outside the base path. -/
def ChallengeId.modelled : ChallengeId → Bool
  | .routerShort .laneA => true
  | .routerShort .laneB => true
  | .registersReadChecking .rs1 => true
  | .registersReadChecking .rs2 => true
  | .registersReadChecking .rd => true
  | .registersReadChecking .rs1Hi | .registersReadChecking .rs2Hi | .registersReadChecking .rdHi => false
  | .ramValEvaluation .val => true
  | .ramValEvaluation .final => true
  | .bytecodeReadAddress .imm => true
  | .bytecodeReadAddress .fallThroughPC => true
  | .bytecodeReadAddress .pcPlusImm => true
  | .bytecodeReadAddress .pc => true
  | .bytecodeReadAddress .variant => true
  | .bytecodeReadAddress .shiftKind => true
  | .bytecodeReadAddress .accessKind => true
  | .bytecodeReadAddress .keyKind => true
  | .bytecodeReadAddress .branch => true
  | .bytecodeReadAddress .rs1Ra => true
  | .bytecodeReadAddress .rs2Ra => true
  | .bytecodeReadAddress .rdWaRead => true
  | .bytecodeReadAddress .rdWaWrite => true
  | .bytecodeReadAddress .store => true
  | .bytecodeReadAddress .entry => true
  | .bytecodeReadAddress .next => true
  | .bytecodeReadAddress .kappa => true
  | .bytecodeReadAddress (.consumer _i) => false
  | .bytecodeReadAddress .capture => false
  | .ramRaProduct .read => true
  | .ramRaProduct .val => true
  | .bitsReduction .variantBits => true
  | .bitsReduction .posRa0 => true
  | .bitsReduction .posRa1 => true
  | .bitsReduction .shouldBranch => true
  | .bitsReduction .inc => true
  | .bitsReduction .incLink => false
  | .bitsReduction .bridge => false
  | .registersValEvaluation .val => true
  | .registersValEvaluation .final => true
  | .linkCycleGf _c => false
  | .linkCycleCl _c => false
  | .linkCycleKeccak _i => false

namespace Guard

/-- The constructor name of a value, from its derived `Repr`: the last `.`-component of the
first token of `repr`. -/
def tag {α : Type} [Repr α] (a : α) : String :=
  (((repr a).pretty.takeWhile fun c : Char => !c.isWhitespace).toString.splitOn ".").getLastD ""

/-- Every `Router`, in declaration order. -/
def routers : List Router := [.variant, .shift, .memory, .compare, .branch]

/-- Every `CycleWeight`, in declaration order. -/
def cycleWeights : List CycleWeight := [.router, .read, .val, .entry, .next]

/-- Whether a router is a base-path constructor of `Router`. -/
def routerBase (r : Router) : Bool := Router.basePathTags.contains (tag r)

/-- Whether a cycle weight is a base-path constructor of `CycleWeight`. -/
def cycleBase (w : CycleWeight) : Bool := CycleWeight.basePathTags.contains (tag w)

/-- One family of nested ids under one outer constructor: the outer tag of the first sample,
and whether the inner tags of the samples, without repeats, are exactly `inner`, and each sample
is modelled exactly when its outer tag is in `outerBase`, its inner tag is in `innerBase` and
its `Router` and `CycleWeight` payloads are base-path constructors (`payloadBase`). -/
def family {α β : Type} [Repr β] (wrap : α → β) (samples : List α) (innerTag : α → String)
    (payloadBase : α → Bool) (modelled : β → Bool) (inner innerBase outerBase : List String) :
    String × Bool :=
  ((samples.head?.map fun a => tag (wrap a)).getD "",
    (samples.map innerTag).eraseDups == inner && samples.all fun a =>
      modelled (wrap a) ==
        (outerBase.contains (tag (wrap a)) && innerBase.contains (innerTag a) && payloadBase a))

/-- A `family` with one sample per inner constructor and no `Router` or `CycleWeight` payload. -/
def nested {α β : Type} [Repr α] [Repr β] (wrap : α → β) (samples : List α)
    (modelled : β → Bool) (inner innerBase outerBase : List String) : String × Bool :=
  family wrap samples tag (fun _ => true) modelled inner innerBase outerBase

/-- An outer constructor with a non-enum payload, at one sample: its tag, and whether it is
modelled exactly when the tag is in `outerBase`. -/
def leaf {β : Type} [Repr β] (b : β) (modelled : β → Bool) (outerBase : List String) :
    String × Bool :=
  (tag b, modelled b == outerBase.contains (tag b))

/-- The `RouterShortDerived` samples: `routeWeight r` for every router, and `controlOne`. -/
def routerShortSamples : List RouterShortDerived :=
  routers.map .routeWeight ++ [.controlOne]

/-- Whether the `Router` payload of a `RouterShortDerived` is a base-path router. -/
def RouterShortDerived.payloadBase : RouterShortDerived → Bool
  | .routeWeight r => routerBase r
  | .controlOne => true

/-- The `routerCycle` samples: every router with one sample per `RouterCycleDerived`
constructor. -/
def routerCycleSamples : List (Router × RouterCycleDerived) :=
  routers.flatMap fun r => [.eqCycle, .wordWeight 0, .oneWeight, .countWeight 0].map fun d => (r, d)

/-- The `BytecodeCycleDerived` samples: `bytecodeFold w` and `weight w` for every cycle weight,
and the four capture and address constructors. -/
def bytecodeCycleSamples : List BytecodeCycleDerived :=
  cycleWeights.map .bytecodeFold ++ cycleWeights.map .weight ++
    [.captureFold, .captureWeight, .addressFold, .addressWeight]

/-- Whether the `CycleWeight` payload of a `BytecodeCycleDerived` is a base-path weight. -/
def BytecodeCycleDerived.payloadBase : BytecodeCycleDerived → Bool
  | .bytecodeFold w => cycleBase w
  | .weight w => cycleBase w
  | .captureFold => true
  | .captureWeight => true
  | .addressFold => true
  | .addressWeight => true

/-- The check of every `DerivedId` constructor at layout `widths`, in declaration order. -/
def derivedChecks (widths : ChunkWidths) : List (String × Bool) :=
  let m := DerivedId.modelled widths
  let o := DerivedId.basePathTags
  [nested .spartanOuter [.eqTau] m OuterDerived.ctorTags OuterDerived.basePathTags o,
    family .routerShort routerShortSamples tag RouterShortDerived.payloadBase m
      RouterShortDerived.ctorTags RouterShortDerived.basePathTags o,
    family (fun p => .routerCycle p.1 p.2) routerCycleSamples (fun p => tag p.2)
      (fun p => routerBase p.1) m RouterCycleDerived.ctorTags RouterCycleDerived.basePathTags o,
    nested .registersReadChecking [.eqCycle, .rs1Domain, .portTargets, .portProtect] m
      ReadCheckingDerived.ctorTags ReadCheckingDerived.basePathTags o,
    nested .ramReadChecking [.eqCycle, .rs1Domain, .portTargets, .portProtect] m
      ReadCheckingDerived.ctorTags
      ReadCheckingDerived.basePathTags o,
    nested .ramOutputCheck [.eqTau, .ioMask, .valIo] m OutputCheckDerived.ctorTags
      OutputCheckDerived.basePathTags o,
    nested .registersValEvaluation [.lt, .registersInitial, .registersFinal] m ValEvaluationDerived.ctorTags
      ValEvaluationDerived.basePathTags o,
    nested .ramValEvaluation [.lt, .ramInitialInput, .ramInitialSnapshot, .ramFinalSnapshot, .protectionWeight,
      .eqReadCycle] m RamValEvaluationDerived.ctorTags RamValEvaluationDerived.basePathTags o,
    nested .bytecodeReadAddress [.entryPc, .finalPc, .eqFinal, .haltCoefficient 0, .straddleFold] m
      BytecodeAddressDerived.ctorTags BytecodeAddressDerived.basePathTags o,
    family .bytecodeReadCycle bytecodeCycleSamples tag BytecodeCycleDerived.payloadBase m
      BytecodeCycleDerived.ctorTags BytecodeCycleDerived.basePathTags o,
    nested .ramRaProduct [.eqRead, .eqVal] m RamRaProductDerived.ctorTags
      RamRaProductDerived.basePathTags o,
    nested .bitsReduction [.posZero 0, .columnWeight 0, .straddleColumns] m
      BitsReductionDerived.ctorTags
      BitsReductionDerived.basePathTags o,
    nested .imageInitEval [.shiftEq, .wordWeight 0] m ImageInitDerived.ctorTags
      ImageInitDerived.basePathTags o,
    nested .chunkMirror [.mirrorInput, .eqCycle, .mirrorWeight 0] m ChunkMirrorDerived.ctorTags
      ChunkMirrorDerived.basePathTags o,
    nested .linkCycleGf [.code 0] m LinkDerived.ctorTags LinkDerived.basePathTags o,
    nested .linkCycleCl [.code 0] m LinkDerived.ctorTags LinkDerived.basePathTags o]

/-- The `nested` or `leaf` check of every `ChallengeId` constructor, in declaration order.
`ChallengeId.modelled` does not depend on the layout, and no challenge has a `Router` or
`CycleWeight` payload. -/
def challengeChecks : List (String × Bool) :=
  let m := ChallengeId.modelled
  let o := ChallengeId.basePathTags
  let linkSamples : List LinkChallenge := [.rs1, .rs2, .out, .lane, .code, .a1, .b1, .e]
  [nested .routerShort [.laneA, .laneB] m RouterShortChallenge.ctorTags
      RouterShortChallenge.basePathTags o,
    nested .registersReadChecking [.rs1, .rs2, .rd, .rs1Hi, .rs2Hi, .rdHi] m RegistersReadChallenge.ctorTags
      RegistersReadChallenge.basePathTags o,
    nested .ramValEvaluation [.val, .final] m RamValChallenge.ctorTags
      RamValChallenge.basePathTags o,
    nested .bytecodeReadAddress [.imm, .fallThroughPC, .pcPlusImm, .pc, .variant, .shiftKind,
      .accessKind, .keyKind, .branch, .rs1Ra, .rs2Ra, .rdWaRead, .rdWaWrite, .store, .entry,
      .next, .kappa, .consumer 0, .capture] m BytecodeChallenge.ctorTags
      BytecodeChallenge.basePathTags o,
    nested .ramRaProduct [.read, .val] m RamRaChallenge.ctorTags RamRaChallenge.basePathTags o,
    nested .bitsReduction [.variantBits, .posRa0, .posRa1, .shouldBranch, .inc, .incLink,
      .bridge] m BitsReductionChallenge.ctorTags BitsReductionChallenge.basePathTags o,
    nested .registersValEvaluation [.val, .final] m RegistersValChallenge.ctorTags
      RegistersValChallenge.basePathTags o,
    nested .linkCycleGf linkSamples m LinkChallenge.ctorTags LinkChallenge.basePathTags o,
    nested .linkCycleCl linkSamples m LinkChallenge.ctorTags LinkChallenge.basePathTags o,
    leaf (ChallengeId.linkCycleKeccak 0) m o]

/-- Every layout has at least the two position chunks. -/
theorem two_le_certifiedIndices_length (widths : ChunkWidths) : 2 ≤
    (certifiedIndices (Layout.constraintChunks widths)).length := by
  have len (cs : List (Nat × Nat)) :
      (certifiedIndices cs).length = (cs.filter fun p => p.2 != 1).length := by
    have hm : (List.finRange cs.length).map (fun i => cs[i]) = cs := by
      apply List.ext_getElem <;> simp
    have hf := congrArg (List.filter (fun p : Nat × Nat => p.2 != 1)) hm
    rw [List.filter_map] at hf
    simpa only [certifiedIndices, Function.comp_def, List.length_map] using congrArg List.length hf
  rw [len]
  simp [Layout.constraintChunks, List.filter_append]
  omega

/-- The derived-id checks do not depend on the layout. -/
theorem derivedChecks_layout
    (widths widths' : ChunkWidths) : derivedChecks widths = derivedChecks widths' := by
  have mirror (layout : ChunkWidths) :
      decide (0 < (certifiedIndices (Layout.constraintChunks layout)).length) = true :=
    decide_eq_true (lt_of_lt_of_le (by decide : 0 < 2) (two_le_certifiedIndices_length layout))
  simp only [derivedChecks, nested, family, routerShortSamples, routerCycleSamples,
    bytecodeCycleSamples, routers, cycleWeights, List.all_append, List.all_flatMap,
    List.all_map, Function.comp_apply, List.all_cons, List.all_nil, DerivedId.modelled, mirror]

end Guard

open Guard

#guard routers.map tag == Router.ctorTags
#guard cycleWeights.map tag == CycleWeight.ctorTags

/-- The derived-id guards run at the layout with no read-address chunks; by
`derivedChecks_layout` the result is the same at every layout. -/
def noChunks : ChunkWidths := ⟨[], []⟩

#guard (derivedChecks noChunks).map Prod.fst == DerivedId.ctorTags
#guard (derivedChecks noChunks).all Prod.snd
#guard challengeChecks.map Prod.fst == ChallengeId.ctorTags
#guard challengeChecks.all Prod.snd

end BinaryJoltQed.Protocol
