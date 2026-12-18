import BinaryJoltQed.Piop.Memory.Value.Defs.Summand

/-!
# Input and output languages of the value evaluation

The input claims of the value evaluation are three history identities over the Boolean cycles,
at the fixed points $a_{\rm ram}$, $p$ and $r_4$ of the input record. The output claims are that
the reported values are the true openings at the fresh cycle point $r_5$. On an interface record,
each language also asks that a carried predicate of the record and the oracle data holds: the
claims, deferred residuals and checks of earlier batches that this batch passes through.

## Main definitions

* `RegisterIdentity`: the register value claim is the sum of the earlier register writes.
* `RamValueIdentity`: the protected RAM value claim is the initial memory plus the earlier RAM
  writes and port writes, plus the protection term.
* `RamFinalIdentity`: the final RAM claim is the initial memory plus all RAM writes and port
  writes.
* `inputLanguage`: the three identities.
* `outputLanguage`: the reported values are the true openings.
* `portRamValTable`, `portRamFinalTable`: the RAM value tables with the port writes added.
* `recordInputLanguage`, `recordOutputLanguage`: the languages on interface records, with a
  carried predicate.

## Main statements

The statements relating these languages to the machine tables are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The register member's identity
$\mathrm{RegistersVal} = \sum_j \mathrm{lt}(j, r_4) \cdot \mathrm{RdWa}(a_{\rm reg}, j)
(1 + \mathrm{Store}(j)) \mathrm{Inc}(p, j)$ over the Boolean cycles $j$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic` -/
def RegisterIdentity (config : ValueConfig) (input : ValueInput config)
    (witness : config.Oracle.Data) : Prop :=
  input.registersVal = ∑ cycle, beforeTable input.r₄ cycle *
    writeAddressTable config witness input.aRam cycle * (1 + storeTable config witness cycle) *
    incrementTable config witness input.p cycle

-- See `docs/arklib-model/mask3-ports.md`, item 6, for the native protection term.
/-- The RAM value identity $\mathrm{RamVal} + \iota = \sum_j \mathrm{lt}(j, r_4)
(\mathrm{RamRa}(a_{\rm ram}, j) \mathrm{Store}(j) \mathrm{Inc}(p, j) +
\sum_P \mathrm{WA}_P(a_{\rm ram}, p, j)) + w \, \mathrm{eq}(r_4, j) \mathrm{Store}(j)
\mathrm{Inc}(p, j)$ over the Boolean cycles $j$, with $\iota = \tilde M_0(a_{\rm ram}, p)$ and
$w = \gamma_p \tilde C(a_{\rm ram})$. The claim is about the protected value table, so the
protection term stays in the identity.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
def RamValueIdentity (config : ValueConfig) (input : ValueInput config)
    (witness : config.Oracle.Data) : Prop :=
  input.ramVal + initialMemoryAt config input.aRam input.p =
    ∑ cycle, (beforeTable input.r₄ cycle *
        (ramAddressTable config witness input.aRam cycle * storeTable config witness cycle *
            incrementTable config witness input.p cycle +
          portWriteTable config witness input.aRam input.p cycle) +
      protectionWeightAt config input.γp input.aRam * equalityTable input.r₄ cycle *
        storeTable config witness cycle * incrementTable config witness input.p cycle)

/-- The final RAM identity $\mathrm{RamFinal} + \iota = \sum_j (\mathrm{RamRa}(a_{\rm ram}, j)
\mathrm{Store}(j) \mathrm{Inc}(p, j) + \sum_P \mathrm{WA}_P(a_{\rm ram}, p, j))$ over the Boolean
cycles $j$, with $\iota = \tilde M_0(a_{\rm ram}, p)$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
def RamFinalIdentity (config : ValueConfig) (input : ValueInput config)
    (witness : config.Oracle.Data) : Prop :=
  input.ramFinal + initialMemoryAt config input.aRam input.p =
    ∑ cycle, (ramAddressTable config witness input.aRam cycle * storeTable config witness cycle *
        incrementTable config witness input.p cycle +
      portWriteTable config witness input.aRam input.p cycle)

/-- The true input claims of the value evaluation: the three identities hold on the attached
oracle data. The value evaluation binds only fresh cycle coordinates, so this language carries
no deferred residual. On an interface record, `recordInputLanguage` adds the carried claims. -/
def inputLanguage (config : ValueConfig) : Set (ValueInput config × config.Oracle.Data) :=
  {claim | RegisterIdentity config claim.1 claim.2 ∧ RamValueIdentity config claim.1 claim.2 ∧
    RamFinalIdentity config claim.1 claim.2}

/-- The true output claims of the value evaluation: the four native values and the port write
values are the true openings of the attached oracle data at $(a_{\rm ram}, p, r_5)$
(`nativeValuesAt`, `portValuesAt`). -/
def outputLanguage (config : ValueConfig) : Set (ValueOutput config × config.Oracle.Data) :=
  {claim | claim.1.values = nativeValuesAt config claim.1.aRam claim.1.p claim.1.r₅ claim.2 ∧
    claim.1.portValues = portValuesAt config claim.1.aRam claim.1.p claim.1.r₅ claim.2}

/-- **The protected RAM value table with port writes**,
$\mathrm{RamVal}[k, i, j] + \gamma_p C[k] \mathrm{Store}[j] \mathrm{Inc}[i, j] +
\sum_{l < j} \sum_P \mathrm{WA}_P[k, i, l]$: `Tables.protectedRamVal` plus the strict-prefix sum of
the port writes, so a port write is visible from the next cycle. Without ports it is
`Tables.protectedRamVal`.
`docs/arklib-model/mask3-ports.md` (memory identities) -/
def portRamValTable (config : ValueConfig) (γp : F128) (witness : config.Oracle.Data)
    (word : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) : F128 :=
  Tables.protectedRamVal config.widths (config.trace witness) config.pub config.protectedWords γp
      word bit cycle +
    ∑ earlier : Fin (2 ^ config.logT), (if earlier < cycle then 1 else 0) *
      ∑ port, config.portWrite port witness word bit earlier

/-- **The final RAM table with port writes**, $\mathrm{RamFinal}[k, i] +
\sum_l \sum_P \mathrm{WA}_P[k, i, l]$. Without ports it is `Tables.ramFinal`. -/
def portRamFinalTable (config : ValueConfig) (witness : config.Oracle.Data)
    (word : Fin (2 ^ config.logKRam)) (bit : Fin 64) : F128 :=
  Tables.ramFinal config.widths (config.trace witness) config.pub word bit +
    ∑ cycle : Fin (2 ^ config.logT), ∑ port, config.portWrite port witness word bit cycle

/-- **The true input claims on an interface record**: the projected input satisfies
`inputLanguage`, and the carried predicate `Carried` of the whole record and the oracle data holds.
`Carried` stands for every pending claim, deferred residual and check of earlier batches that the
value evaluation does not consume (`docs/reader-path.md`). -/
def recordInputLanguage (config : ValueConfig) {R : Type} (view : UpstreamView config R)
    (Carried : R → config.Oracle.Data → Prop) : Set (R × config.Oracle.Data) :=
  {claim | (projectInput view claim.1, claim.2) ∈ inputLanguage config ∧ Carried claim.1 claim.2}

/-- **The true output claims on an updated interface record**: the claims the batch appended are
the true openings at the record's points (`pendingOutput` in `outputLanguage`), and the carried
predicate of the preceding record still holds. -/
def recordOutputLanguage (config : ValueConfig) {R : Type} (view : UpstreamView config R)
    (Carried : R → config.Oracle.Data → Prop) :
    Set ((R × ValueClaims config) × config.Oracle.Data) :=
  {claim | (pendingOutput view claim.1, claim.2) ∈ outputLanguage config ∧
    Carried claim.1.1 claim.2}

end BinaryJoltQed.Piop.Memory.Value
