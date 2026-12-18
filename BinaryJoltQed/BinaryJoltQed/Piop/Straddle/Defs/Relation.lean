import BinaryJoltQed.Piop.Straddle.Defs.Protocol

/-!
# Output languages and completeness relations of the Zicclsm port protocols

The input language of each Sum-check protocol is ArkLib's `Summand.language` of its summand: the
summand sums to the claimed value over the cube. The protection address draw takes ArkLib's
zero-check language `Summand.zeroCheckLanguage` and returns the weighted language of
`Summand.eqWeighted`. This file gives the output languages of the three Sum-check protocols, whose
claims are that the reported openings are the columns' values at the final point, and the
completeness relations, which pair a language with the empty prover state.

## Main definitions

* `linkOutputLanguage`, `readOutputLanguage`, `valueOutputLanguage`: the true output claims.
* `linkDrawInputLanguage`, `linkDrawOutputLanguage`, `comparisonLanguage`,
  `readFoldInputLanguage`, `readFoldOutputLanguage`: the true claims
  before and after each challenge phase.
* `valueInputLanguage`, `valueCoefficientLanguage`: the RAM claims before and after folding.
* `withoutWitness`: a language as a relation with the empty prover state.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open Interactive Sumcheck Verifier.Transcript

/-- The true output claims of `straddleLink`: each reported opening agrees with its column at
the final cycle point. A store makes no claim about the native increment. -/
def linkOutputLanguage (logT : ℕ) (family : Family) :
    Set ((FixedPoint logT 0 × LinkWire family) × (LinkColumn → Fin (2 ^ logT) → F128)) :=
  {output | output.1.2 = linkWireAt family output.1.1 output.2}

/-- The true output claims of `portAwareRead`: the reported openings are the read columns'
values at the final point $(a_{\rm ram}, r_4)$. -/
def readOutputLanguage (shape : ReadShape) :
    Set ((FixedPoint (shape.addressBits + shape.cycleBits) 0 ×
        ReadOpenings shape.ports shape.writers) ×
      (ReadColumn shape.ports shape.writers →
        Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128)) :=
  {output | output.1.2 = readOpeningsAt shape output.1.1 output.2}

/-- The true output claims of `portAwareValue`: the reported openings are the value columns'
values at the final cycle point $r_5$. -/
def valueOutputLanguage (logT writers : ℕ) :
    Set ((FixedPoint logT 0 × ValueOpenings writers) × (ValueColumn writers → Fin (2 ^ logT) → F128)) :=
  {output | output.1.2 = valueOpeningsAt output.1.1 output.2}

variable {config : PortConfig}

/-- Before the link phase, every family satisfies the link identity at every choice of its
coefficients and record point. The bit point has already been drawn. -/
def linkDrawInputLanguage (config : PortConfig) :
    Set ((Fin 6 → F128) × config.Oracle.Data) :=
  {input | ∀ (port : config.Port) (coefficients : LinkCoefficients)
      (point : Fin (config.width port) → F128),
    LinkIdentityAt (config.plan.family port) (config.cycles input.2)
      ((config.trace input.2).records port) coefficients input.1 point}

/-- The link targets that the prover reported agree with the record side. This claim remains
pending until the record reduction.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def LinkInput.RecordTargets (claims : LinkInput config) (data : config.Oracle.Data) : Prop :=
  ∀ port, claims.targets port = linkTargets config claims.bitPoint claims.links data port

/-- Each reported link target must equal both the weighted record sum and the sum over
cycles. The router checks the cycle sum first. The record sum remains pending.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def linkDrawOutputLanguage (config : PortConfig) : Set (LinkInput config × config.Oracle.Data) :=
  {output | output.1.RecordTargets output.2 ∧
    ∀ port, ((output.1.targets port, FixedPoint.initial config.logT), output.2) ∈
      (output.1.linkMember port).language ![0, 1] config.logT}

/-- After the link Sum-check the record targets and the reported openings still require checks.
The condition on native stores rules out a second increment on a port cycle. -/
def RouterClaims.Pending (claims : RouterClaims config) (data : config.Oracle.Data) : Prop :=
  (config.trace data).PortCyclesQuiet ∧ claims.toLinkInput.RecordTargets data ∧
    ∀ port, ((claims.cycle, claims.openings port), claims.toLinkInput.columns data port) ∈
      linkOutputLanguage config.logT (config.plan.family port)

/-- The comparison at one position uses the history and records from the same oracle. -/
def RouterClaims.comparisonAt (claims : RouterClaims config) (data : config.Oracle.Data)
    (port : config.Port) : ComparisonStatement config.shape (config.width port) :=
  ⟨(config.trace data).history, (config.trace data).records port, claims.bitPoint⟩

/-- Before protection, the native read claim holds and the joint residual vanishes at every
address. Without a port writer this just tests the native residual. -/
def RouterClaims.NativeAndProtection (claims : RouterClaims config) (data : config.Oracle.Data) :
    Prop :=
  let trace := config.trace data
  nativeReadSum trace claims.bitPoint claims.cycle.point = claims.ramRead ∧
    (FixedPoint.initial config.logK,
      protectionColumnsOf trace config.protectedWords claims.bitPoint claims.cycle.point) ∈
      (protectionSummand config.logK config.protectedWords).zeroCheckLanguage config.logK

/-- After `count` comparisons, both sides of each completed comparison equal its reported
target. Each remaining comparison still holds at every draw. Successive comparisons use this
same language at their common boundary. -/
def comparisonLanguage (config : PortConfig) (count : ℕ) :
    Set (ComparisonPrefix config count × config.Oracle.Data) :=
  {input | input.1.router.Pending input.2 ∧ input.1.router.NativeAndProtection input.2 ∧
    ∀ port : config.Port,
      let statement := input.1.router.comparisonAt input.2 port
      if hDone : port.val < count then
        let report := input.1.reports port hDone
        report.2 = portReadTarget statement.records report.1 statement.bitPoint ∧
          statement.readSide report.1 = report.2
      else ∀ draw, statement.HoldsAt draw}

/-- The protection phase starts with the last comparison's output language. -/
abbrev readFoldInputLanguage (config : PortConfig) :=
  comparisonLanguage config config.plan.readers

/-- The record reduction must still check every comparison target, including a target equal
to the read side but different from the recorded old words. -/
def ReadInput.Pending (input : ReadInput config) (data : config.Oracle.Data) : Prop :=
  input.claims.router.Pending data ∧ ∀ port,
    comparisonTargets input.claims port = portReadTarget ((config.trace data).records port)
      (comparisonDraws input.claims port) input.claims.router.bitPoint

/-- The protection output is the read member's input on its projected columns, together with
the claims that the reduction of the records and the router openings must still verify. -/
def readFoldOutputLanguage (config : PortConfig) : Set (ReadInput config × config.Oracle.Data) :=
  {output | output.1.Pending output.2 ∧
    ((output.1.target, FixedPoint.initial (config.logK + config.logT)), output.2) ∈
      output.1.readMember.language ![0, 1] (config.logK + config.logT)}

/-- The RAM evaluation before the given cycle, at the actual address and bit points. At the
trace length this is the final state. -/
def ValueInput.memoryAt (input : ValueInput config) (data : config.Oracle.Data) (cycle : ℕ) : F128 :=
  ∑ word : Fin (2 ^ config.logK), Protocol.eq input.address (Protocol.bits word) *
    Protocol.lift ((config.trace data).history cycle word) input.read.claims.router.bitPoint

/-- At entry to the value phase the reported read openings and final RAM must
all be correct. No correctness premise restricts the public input type. -/
def valueInputLanguage (config : PortConfig) : Set (ValueInput config × config.Oracle.Data) :=
  {input | input.1.read.Pending input.2 ∧
    ((input.1.point, input.1.openings), input.1.read.columns input.2) ∈
      readOutputLanguage config.shape ∧
    input.1.ramFinal = input.1.memoryAt input.2 (2 ^ config.logT)}

/-- The obligations outside the two terms of the value fold. In particular, changing the
reported protected value cannot repair a false address opening or a false record target. -/
def ValueInput.Pending (input : ValueInput config) (data : config.Oracle.Data) : Prop :=
  let actual := readOpeningsAt config.shape input.point (input.read.columns data)
  input.read.Pending data ∧
    input.openings.ramRa = actual.ramRa ∧ input.openings.portRa = actual.portRa ∧
    input.openings.portWa = actual.portWa

/-- After the native coefficient draw the two RAM claims become the value Sum-check input.
The read address, port openings and earlier claims remain pending. -/
def valueCoefficientLanguage (config : PortConfig) :
    Set ((ValueInput config × (Fin 2 → F128)) × config.Oracle.Data) :=
  {output | let input := output.1.1
    let coefficients := output.1.2
    input.Pending output.2 ∧
      ((input.target coefficients, FixedPoint.initial config.logT), output.2) ∈
        (input.valueMember coefficients).language ![0, 1] config.logT}

/-- The obligations after value Sum-check. The record reduction checks the write openings at
the new point as well as the claims that were pending before the value fold. -/
def valueMemberOutputLanguage (config : PortConfig) :
    Set (ValueOutput config × config.Oracle.Data) :=
  {output | output.1.input.Pending output.2 ∧
    ((output.1.cycle, output.1.openings), output.1.input.columns output.2) ∈
      valueOutputLanguage config.logT config.plan.writers}

/-- The language `language` as a relation whose prover state is empty: a pair is in the relation
exactly when its claim is in the language. ArkLib's completeness takes relations of this form. -/
def withoutWitness {Claim : Type} (language : Set Claim) : Set (Claim × Unit) :=
  {pair | pair.1 ∈ language}

end BinaryJoltQed.Piop.Straddle
