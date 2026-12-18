import BinaryJoltQed.Piop.Straddle.Defs.Interface
import BinaryJoltQed.Piop.Straddle.Defs.Summand
import BinaryJoltQed.Verifier.Sumcheck
import BinaryJoltQed.Verifier.Stages.Memory.Read
import BinaryJoltQed.Verifier.Stages.Memory.Value

/-!
# The Rust verifier's final formulas for the Zicclsm port protocols

`Verifier/` has no executable stage for the port protocols: its `memory.read` and `memory.value`
stages (`Verifier.Stages.Memory.Read.run`, `Verifier.Stages.Memory.Value.run`) run the RV64I path
without ports, and its cycle router hosts no straddle member. This file transcribes the Rust
verifier's port code with the executable kernels of `Exec/` (`Exec.eqPts`, `Exec.ltFast`,
`Exec.protectionMask`) and the executable Sum-check verifier `Verifier.Sumcheck.rounds`:

* the hosted link members that `StraddleValues::members` builds from the router's wire values;
* the final formulas of the link, read and value checks;
* standalone replays of each member: its Sum-check rounds and final check, and the link,
  comparison, protection and value coefficient phases.

The refinement statements compare these replays with the protocols. The replays stand in for the
port-aware stages that `Verifier/` lacks; once those stages exist, the refinements must be
restated against them. Without ports, the read and value formulas reduce to the RAM terms of the
executable stages' `expected`.

## Main definitions

* `LinkSource`, `linkTerms`, `evaluateLink`: the link terms of a family and their evaluation.
* `linkOutputSlots`: one family's hosted output claims in order.
* `straddleWireCounts` and `straddleWireValues` project the early counts and late link fields.
* `HostedLinkMember`, `straddleMembers`, `hostedLinkOutputs`: the hosted link members.
* `compressedRoundTranscript`: a protocol transcript from compressed round messages.
* `linkDrawReplay`, `comparisonReplay`, `valueCoefficientReplay`: the draws and reported targets.
* `straddleLinkReplay`, `protectionPhaseReplay`, `portAwareReadReplay`,
  `portAwareValueReplay`: the standalone executable members.
* `portAwareReadExpected`: the read check's final formula with ports.
* `portAwareValueExpected`: the value check's final formula with port writers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open Interactive Interaction Sumcheck
open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages (StageError)

/-- A cell that a link term reads.
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::LinkSource` -/
inductive LinkSource where
  /-- The shared kind code cell. -/
  | code
  /-- The shared relative address cell. -/
  | address
  /-- The native old destination value `RdPre`. -/
  | rdPre
  /-- The native increment `Inc`. -/
  | inc
  deriving DecidableEq, Repr

/-- The value of each link source among the reported openings. -/
def LinkOpenings.source (openings : LinkOpenings) : LinkSource → F128
  | .code => openings.code
  | .address => openings.address
  | .rdPre => openings.rdPre
  | .inc => openings.inc

/-- The link terms of a family, as coefficient and source: $\alpha_K$ on the code, $\alpha_A$ on
the address, $\alpha_V$ on `RdPre`, and for a load also $\alpha_V$ on `Inc`. Every term reads the
family's one weight.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms` -/
def linkTerms (family : Family) (α : LinkCoefficients) : List (F128 × LinkSource) :=
  [(α.kind, .code), (α.address, .address), (α.value, .rdPre)] ++
    match family with
    | .load => [(α.value, .inc)]
    | .store => []

/-- The evaluation of link terms that share one weight: the weight times the sum of each
coefficient times its source.
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::evaluate_link` -/
def evaluateLink (terms : List (F128 × LinkSource)) (weight : F128)
    (source : LinkSource → F128) : F128 :=
  weight * (terms.map fun term => term.1 * source term.2).sum

/-- One family's hosted output claims in order: the shared code and address cells for the first
occupied family only, then the family's weight. A load reuses the native increment as its
last claim.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::output_slots`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::link_outputs` at `9780f8d31a` -/
def linkOutputSlots (family : Family) (first : Bool) (openings : LinkOpenings) : List F128 :=
  (if first then [openings.code, openings.address] else []) ++ [openings.weight] ++
    match family with
    | .load => [openings.inc]
    | .store => []

/-- One family's values on the router's wire: the count, the link input claim and the weight.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleFamilyValues` -/
structure StraddleFamilyWire where
  /-- The family's straddle count $\mathrm{Cnt}_P(r)$. -/
  count : F128
  /-- The family's link input claim $z_P$. -/
  link : F128
  /-- The family's link weight $W_P(r)$. -/
  weight : F128

/-- The router's straddle values: the shared cells when some family is occupied, and each
occupied family's values.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues` -/
structure StraddleWire where
  /-- The shared code and address cells. -/
  cells : Option RouterCells
  /-- Each family's values, `none` when it is unoccupied. -/
  families : Family → Option StraddleFamilyWire

/-- Variant reports each occupied family's count after the optional Advice cell, loads first.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native` -/
def straddleWireCounts (wire : StraddleWire) : List F128 :=
  [Family.load, Family.store].filterMap fun family =>
    (wire.families family).map StraddleFamilyWire.count

/-- After the gather, the verifier reads the shared code and address once if either family
is occupied, then one weight per occupied family, loads first.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_straddle` -/
def straddleWireValues (wire : StraddleWire) : List F128 :=
  (match wire.cells with
    | some cells => [cells.code, cells.address]
    | none => []) ++
  [Family.load, Family.store].filterMap fun family =>
    (wire.families family).map StraddleFamilyWire.weight

/-- One hosted member of the cycle router: its family, input claim, output claims and the final
claim its Sum-check must reach.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleCycleMember` -/
structure HostedLinkMember where
  /-- The member's family. -/
  family : Family
  /-- The input claim $z_P$. -/
  input : F128
  /-- The hosted output claims. -/
  outputs : List F128
  /-- The expected final claim. -/
  terminal : F128

/-- The hosted member of family `family`, given whether it is the first occupied family. A load
needs the native increment; a store reads the increment as zero. -/
def straddleMember (family : Family) (first : Bool) (cells : RouterCells)
    (values : StraddleFamilyWire) (α : LinkCoefficients) (inc : Option F128) (rdPre : F128) :
    Option HostedLinkMember := do
  let familyInc ← match family with
    | .load => inc
    | .store => some 0
  let openings : LinkOpenings := ⟨cells.code, cells.address, values.weight, rdPre, familyInc⟩
  pure ⟨family, values.link, linkOutputSlots family first openings,
    evaluateLink (linkTerms family α) values.weight openings.source⟩

/-- The hosted link members of the occupied families, loads first, or `none` when the draws or
the cells disagree with the occupied families or a load lacks the native increment.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def straddleMembers (wire : StraddleWire) (links : Family → Option LinkCoefficients)
    (inc : Option F128) (rdPre : F128) : Option (List HostedLinkMember) :=
  let occupied := fun family => (wire.families family).isSome
  if (links .load).isSome = occupied .load ∧ (links .store).isSome = occupied .store ∧
      wire.cells.isSome = (occupied .load || occupied .store) then
    match wire.cells with
    | none => some []
    | some cells =>
      Prod.fst <$> [Family.load, Family.store].foldlM (init := ([], true))
        fun (members, first) family =>
          match wire.families family, links family with
          | some values, some α => do
            let member ← straddleMember family first cells values α inc rdPre
            pure (members ++ [member], false)
          | _, _ => pure (members, first)
  else none

/-- The hosted output claims of all occupied families in order: the shared cells once, then each
family's weight, and the native increment `inc` after a load's weight. -/
def hostedLinkOutputs (wire : StraddleWire) (inc : Option F128) : List F128 :=
  (match wire.cells with
    | some cells => [cells.code, cells.address]
    | none => []) ++
  ([Family.load, Family.store].flatMap fun family =>
    match wire.families family with
    | some values => values.weight :: loadIncrementSlot family inc
    | none => [])
where
  /-- The native increment slot of a load, none for a store. -/
  loadIncrementSlot : Family → Option F128 → List F128
    | .load, inc => inc.toList
    | .store, _ => []

/-- The transcript of $n$ Sum-check rounds with `Codec.omitCoeff 1` from the executable
verifier's compressed round messages and its challenges: round $i$ is message $i$ followed by
challenge $i$.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def compressedRoundTranscript {d : ℕ} : (n : ℕ) → (Fin n → CompressedRound d) → (Fin n → F128) →
    OracleTranscript ((Codec.omitCoeff 1 : Codec F128 d).sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      compressedRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- **The standalone link member.** It verifies the $t$ compressed rounds of degree two from the
input claim, then checks the final claim against Rust's link evaluation of the wire values, a
store reading the increment as zero. It returns the round challenges. -/
def straddleLinkReplay (logT : ℕ) (family : Family) (α : LinkCoefficients) (claim : F128)
    (messages : Vector (CompressedRound 2) logT) (nonces : NonceSchedule logT 2)
    (wire : LinkWire family) :
    FS StageError (Vector F128 logT) := do
  let (finalClaim, point) ← rounds logT 2 claim messages nonces
  unless finalClaim = evaluateLink (linkTerms family α) wire.weight
      wire.memberOpenings.source do
    failWith (.outputMismatch 1)
  pure point

/-- Replay the link draws in plan order. For each family the three coefficients precede
its record point.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def linkVectorReplay : (count : ℕ) → (width : Fin count → ℕ) →
    FS StageError ((port : Fin count) → (Fin 3 → F128) × (Fin (width port) → F128))
  | 0, _ => pure (fun port => Fin.elim0 port)
  | count + 1, width => do
    let coefficients ← drawF 3
    let point ← drawF (width 0)
    let remaining ← linkVectorReplay count (Fin.tail width)
    pure (Fin.cons ((fun index => coefficients[index]), (fun index => point[index])) remaining)

/-- Replay the straddle part of the link phase. After the draws, the host absorbs the
reported targets in member order before sampling the batching coefficients. The replay
returns the actual targets, including any that differ from the honest record sums.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def linkDrawReplay (config : PortConfig) (bitPoint : Fin 6 → F128)
    (targets : config.Port → F128) : FS StageError (LinkInput config) := do
  let links ← linkVectorReplay config.plan.readers config.width
  Verifier.Stages.absorbValues (List.ofFn targets)
  pure ⟨bitPoint, links, targets⟩

/-- Replay one comparison, absorbing the supplied target before the next family can draw.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::draw_comparisons` at `9780f8d31a` -/
def comparisonReplay (recordBits : ℕ) (target : F128) :
    FS StageError (ComparisonVector recordBits × F128) := do
  let point ← drawF (recordBits + 1)
  let coefficient ← challenge
  absorbMsg (.fields #[target])
  pure ((fun index => point[index], coefficient), target)

/-- The first two challenges of `Verifier.Stages.Memory.Value.run`, in order.
`crates/binary-jolt-verifier/src/stages/memory/value/mod.rs::MemoryValueBatchSumchecks::draw_ordered_challenges` -/
def valueCoefficientReplay : FS StageError (Fin 2 → F128) := do
  let valueCoefficient ← challenge
  let finalCoefficient ← challenge
  pure ![valueCoefficient, finalCoefficient]

/-- With no writer, the verifier skips the address draw entirely. -/
def protectionCoordinates : (count : ℕ) → FS StageError (Fin count → F128)
  | 0 => pure Fin.elim0
  | count + 1 => do
    let address ← drawF (count + 1)
    pure (fun index => address[index])

-- NOTE: Rust absorbs the protection tag and checks a nonce when the phase requires grinding.
-- The tag and grinding belong to the Fiat–Shamir layer.
/-- Replay the protection phase in Rust order, including the reader-only case.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
def protectionPhaseReplay (plan : Occupancy) (logK : ℕ) :
    FS StageError (ProtectionVector plan logK) := do
  let address ← protectionCoordinates (plan.addressBits logK)
  let coefficient ← challenge
  let folds ← drawF plan.readers
  pure (address, coefficient, fun index => folds[index])

/-- The read check's final formula with ports, at the point $(a_{\rm ram}, r_4)$:
$\mathrm{EqCycle}\cdot\mathrm{RamRa}\cdot Z+\sum_P\mathrm{RA}_P\cdot Z+\mathrm{EqCycle}\cdot
\mathrm{PortProtect}\cdot\sum_P\mathrm{WA}_P$ with $\mathrm{EqCycle}=\mathrm{eq}(r_3,r_4)$ and
$\mathrm{PortProtect}=\gamma\,\mathrm{eq}(q,a_{\rm ram})\tilde C(a_{\rm ram})$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::output_expression`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def portAwareReadExpected (shape : ReadShape) (protectedWords : List (ℕ × ℕ))
    (challenges : ReadChallenges shape) (point : Fin (shape.addressBits + shape.cycleBits) → F128)
    (openings : ReadOpenings shape.ports shape.writers) : F128 :=
  let addressPoint := Array.ofFn (readAddressPoint shape point)
  let eqCycle := Exec.eqPts (Array.ofFn challenges.readCycle)
    (Array.ofFn (readCyclePoint shape point))
  let portProtect := challenges.protectCoefficient *
    Exec.eqPts (Array.ofFn challenges.protectAddress) addressPoint *
    Exec.protectionMask addressPoint protectedWords
  eqCycle * openings.ramRa * openings.value +
    (∑ port, openings.portRa port) * openings.value +
    eqCycle * portProtect * ∑ writer, openings.portWa writer

-- The value check retains native protection (`docs/arklib-model/mask3-ports.md`, item 6).
/-- The value check's final formula with port writers, at the cycle point $r_5$:
$\gamma_V\ell\,\mathrm{RamRa}\,\mathrm{Store}\,\mathrm{Inc}+\gamma_F\mathrm{RamRa}\,\mathrm{Store}\,
\mathrm{Inc}+(\gamma_V\ell+\gamma_F)\sum_P\mathrm{WA}_P+\gamma_V w\,\mathrm{eq}(r_4,r_5)\mathrm{Store}
\,\mathrm{Inc}$ with $\ell=\mathrm{lt}(r_5,r_4)$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def portAwareValueExpected {logT writers : ℕ} (challenges : ValueChallenges logT)
    (point : Fin logT → F128) (openings : ValueOpenings writers) : F128 :=
  let γv := challenges.valueCoefficient
  let γf := challenges.finalCoefficient
  let ℓ := Exec.ltFast (List.ofFn point) (List.ofFn challenges.readCycle)
  γv * ℓ * openings.ramRa * openings.store * openings.inc +
      γf * openings.ramRa * openings.store * openings.inc +
    (γv * ℓ + γf) * (∑ writer, openings.portWa writer) +
    γv * challenges.protectionWeight *
      Exec.eqPts (Array.ofFn challenges.readCycle) (Array.ofFn point) * openings.store *
      openings.inc

/-- **The standalone read member.** It verifies the $a+t$ compressed rounds of degree three from
the input claim, then checks the final claim against Rust's read formula. It returns the round
challenges, address coordinates first. -/
def portAwareReadReplay (shape : ReadShape) (protectedWords : List (ℕ × ℕ))
    (challenges : ReadChallenges shape) (claim : F128)
    (messages : Vector (CompressedRound 3) (shape.addressBits + shape.cycleBits))
    (nonces : NonceSchedule (shape.addressBits + shape.cycleBits) 3)
    (openings : ReadOpenings shape.ports shape.writers) :
    FS StageError (Vector F128 (shape.addressBits + shape.cycleBits)) := do
  let (finalClaim, point) ← rounds (shape.addressBits + shape.cycleBits) 3 claim messages nonces
  unless finalClaim = portAwareReadExpected shape protectedWords challenges
      (fun index => point[index]) openings do
    failWith (.outputMismatch 1)
  pure point

/-- **The standalone value member.** It verifies the $t$ compressed rounds of degree four from the
input claim, then checks the final claim against Rust's value formula. It returns the round
challenges. -/
def portAwareValueReplay {logT writers : ℕ} (challenges : ValueChallenges logT) (claim : F128)
    (messages : Vector (CompressedRound 4) logT) (nonces : NonceSchedule logT 4)
    (openings : ValueOpenings writers) : FS StageError (Vector F128 logT) := do
  let (finalClaim, point) ← rounds logT 4 claim messages nonces
  unless finalClaim = portAwareValueExpected challenges (fun index => point[index]) openings do
    failWith (.outputMismatch 1)
  pure point

end BinaryJoltQed.Piop.Straddle
