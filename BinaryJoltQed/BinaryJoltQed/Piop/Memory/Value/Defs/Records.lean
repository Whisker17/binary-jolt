import BinaryJoltQed.Piop.WitnessOracle
import BinaryJoltQed.Protocol.Catalogue.Semantics
import BinaryJoltQed.Verifier.Stages.Memory.Value

/-!
# Configuration and records of the value evaluation

The value evaluation reads three value claims of `memory.read`, its round point
$(a_{\rm ram}, r_4)$, the bit point $p$ and the protection draw $\gamma_p$. It returns four native
values and one value for each port write table, at the points $(a_{\rm ram}, p, r_5)$. This file
defines the configuration the batch is parameterized by, its input and output records, the
derived values that the records do not store, and the maps from and to the interface records.

A record holds only primitive data: opening values, each point once and the draws that derived
values read. The initial-memory evaluation $\tilde M_0(a_{\rm ram}, p)$ and the protection weight
$\gamma_p \tilde C(a_{\rm ram})$ are functions of the record (`initialMemoryAt`,
`protectionWeightAt`), so a false opening cannot be offset by a stored derived value.

## Main definitions

* `ValueConfig`: the public data the batch reads and its oracle bundle, with projections to the
  native trace columns and to the port write tables.
* `ValueConfig.native`: the RV64I configuration of an admitted statement, the witness table with
  no port write tables.
* `ValueInput`, `ValueOutput`: the input and output records of the protocol.
* `ValueInput.aReg`: the register point, the last five coordinates of $a_{\rm ram}$.
* `initialMemoryAt`, `protectionWeightAt`: the derived values.
* `UpstreamView`, `projectInput`: what the batch reads from any preceding interface record, and
  the projection to `ValueInput`.
* `ValueClaims`, `updateOutput`: the claims the batch appends to the whole preceding record.
* `pendingOutput`: the output record that an updated interface record asserts.

## Main statements

This file states no theorem. The statements about the value evaluation are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

-- CHECK: Rust's continuation boundaries (`with_snapshots`, the register boundaries of
-- `with_boundaries`) and advised RAM (`with_advice_eval`) are not modeled: the configuration
-- describes a single proof of a public program, where both are absent. Rust's reflected register
-- write (`with_pair_writes`) needs the Xgf128 pair family, which neither RV64I nor mask 3
-- configures (`docs/executable-layer/mask3-events.md`).
/-- **The configuration of the value evaluation**: the public data it reads and its oracle bundle.
* `logT`, `widths`, `pub` and `protectedWords` are the public data: the trace length exponent,
  the chunk widths of the native layout, the public program and RAM rows, and the protected word
  intervals.
* `Oracle` is the committed data, and `trace` reads the 256 native trace columns of the base
  sheet from it. Under mask 3 the bundle is the configured table with its family sheets, and
  possibly an auxiliary table (`docs/executable-layer/mask3-events.md`).
* `portCount` is the number of occupied port write tables, and `portWrite P` reads the table
  $\mathrm{WA}_P[k, b, j]$ over RAM word $k$, bit $b$ and cycle $j$ from the bundle. A port write
  at cycle $j$ adds $\mathrm{WA}_P[k, \cdot, j]$ to RAM word $k$.

`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators`,
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
structure ValueConfig where
  /-- The trace length exponent $t$. -/
  logT : ℕ
  /-- The chunk widths of the native layout. -/
  widths : Layout.ChunkWidths
  /-- The public program and RAM rows. -/
  pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)
  /-- The protected word intervals (`Tables.protectedMask`). -/
  protectedWords : List (ℕ × ℕ)
  /-- The committed data. -/
  Oracle : OracleBundle
  /-- The native trace columns of the committed data, read as field elements. -/
  trace : Oracle.Data → Fin (2 ^ logT) → Fin 256 → F128
  /-- The number of port write tables. -/
  portCount : ℕ
  /-- The port write table $\mathrm{WA}_P$ of the committed data. -/
  portWrite : Fin portCount → Oracle.Data → Fin (2 ^ Tables.logKRam widths) → Fin 64 →
    Fin (2 ^ logT) → F128

/-- The number $a$ of RAM address variables of a configuration. -/
abbrev ValueConfig.logKRam (config : ValueConfig) : ℕ := Tables.logKRam config.widths

/-- **The RV64I configuration of an admitted statement**: its public data, the witness table as
the oracle bundle, the table's bits as the trace columns, and no port write table. The RV64I
value evaluation is `Value.protocol (ValueConfig.native admitted)`. -/
@[reducible]
def ValueConfig.native (admitted : Admitted) : ValueConfig where
  logT := admitted.logT
  widths := admitted.widths
  pub := admitted.pub
  protectedWords := admitted.protectedWords
  Oracle := bitsOracle admitted
  trace := fieldTable
  portCount := 0
  portWrite := Fin.elim0

/-- The claims and points that the value evaluation reads, as primitive data:
* the value claims `RegistersVal` at $(a_{\rm reg}, p, r_4)$, `RamVal` at $(a_{\rm ram}, p, r_4)$
  and `RamFinal` at $(a_{\rm ram}, p)$, with `RamVal` the protected value table
  (`Tables.protectedRamVal`) that `memory.read` checks;
* the address point $a_{\rm ram}$, the bit point $p$ and the cycle point $r_4$;
* the protection draw $\gamma_p$ of `memory.read`.

`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
structure ValueInput (config : ValueConfig) where
  /-- The claimed value of `RegistersVal` at $(a_{\rm reg}, p, r_4)$. -/
  registersVal : F128
  /-- The claimed value of the protected `RamVal` at $(a_{\rm ram}, p, r_4)$. -/
  ramVal : F128
  /-- The claimed value of `RamFinal` at $(a_{\rm ram}, p)$. -/
  ramFinal : F128
  /-- The RAM address point $a_{\rm ram}$. -/
  aRam : Fin config.logKRam → F128
  /-- The bit point $p$. -/
  p : Fin 6 → F128
  /-- The cycle point $r_4$. -/
  r₄ : Fin config.logT → F128
  /-- The protection draw $\gamma_p$ of `memory.read`. -/
  γp : F128

/-- The register point $a_{\rm reg}$, the last five coordinates of the address point, as
`EvalContext.aReg` takes it.
`crates/binary-jolt-verifier/src/stages/memory/read/registers_read_checking.rs::derive_opening_points` -/
def registerPoint (config : ValueConfig) (aRam : Fin config.logKRam → F128) : Fin 5 → F128 :=
  EvalContext.slice aRam (config.logKRam - 5) 5

/-- The register point $a_{\rm reg}$ of an input record (`registerPoint`). -/
def ValueInput.aReg {config : ValueConfig} (input : ValueInput config) : Fin 5 → F128 :=
  registerPoint config input.aRam

/-- The initial-memory evaluation $\iota = \tilde M_0(a_{\rm ram}, p)$, where $M_0$ is the public
initial RAM (for an admitted statement, $\mathrm{imageRam} \oplus \mathrm{inputRam}$). In
characteristic two this is the sum `RamInitialInput + RamInitialImage` that Rust adds to both RAM
claims, because the image and input supports are disjoint.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression` -/
def initialMemoryAt (config : ValueConfig) (aRam : Fin config.logKRam → F128)
    (p : Fin 6 → F128) : F128 :=
  EvalContext.mleAt aRam fun k => lift (config.pub.initialRam k) p

/-- The protection weight $w = \gamma_p \tilde C(a_{\rm ram})$, where $C$ is the indicator of the
protected word intervals (`Tables.protectedMask`).
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_protection` -/
def protectionWeightAt (config : ValueConfig) (γp : F128) (aRam : Fin config.logKRam → F128) :
    F128 :=
  γp * EvalContext.mleAt aRam (Tables.protectedMask config.protectedWords)

/-- The output of the value evaluation: the four native values and the port write values, with
the points they open at.
* `values.rdWa` is `RdWa` at $(a_{\rm reg}, r_5)$, `values.store` is `Store` at $r_5$,
  `values.inc` is `Inc` at $(p, r_5)$ and `values.ramRa` is `RamRa` at $(a_{\rm ram}, r_5)$;
* `portValues P` is $\mathrm{WA}_P$ at $(a_{\rm ram}, p, r_5)$.

`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::Output`,
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationOutputClaims` -/
structure ValueOutput (config : ValueConfig) where
  /-- The RAM address point $a_{\rm ram}$. -/
  aRam : Fin config.logKRam → F128
  /-- The bit point $p$. -/
  p : Fin 6 → F128
  /-- The fresh cycle point $r_5$ of the round challenges. -/
  r₅ : Fin config.logT → F128
  /-- The four native values in wire order. -/
  values : Verifier.Stages.Memory.Value.Values
  /-- The port write values in port order. -/
  portValues : Fin config.portCount → F128

/-- **What the value evaluation reads from a preceding interface record** of any type `R`: the
three value claims of `memory.read`, its round point $(a_{\rm ram}, r_4)$ (address coordinates
first), the router point $x$ of `router.slots` and the protection draw $\gamma_p$. The composer
supplies one view for its record type. The batch reads nothing else and keeps the rest. -/
structure UpstreamView (config : ValueConfig) (R : Type) where
  /-- The claimed value of `RegistersVal` from `memory.read`. -/
  registersVal : R → F128
  /-- The claimed value of the protected `RamVal` from `memory.read`. -/
  ramVal : R → F128
  /-- The claimed value of `RamFinal` from `memory.read`. -/
  ramFinal : R → F128
  /-- The round point of `memory.read`, $a_{\rm ram}$ then $r_4$. -/
  readPoint : R → Fin (config.logKRam + config.logT) → F128
  /-- The router point $x$ of `router.slots`. -/
  routerPoint : R → Fin 17 → F128
  /-- The protection draw $\gamma_p$ of `memory.read`. -/
  γp : R → F128

/-- The projection of a preceding interface record to the input of the value evaluation. The
address point is the first $a$ coordinates of the round point of `memory.read` and $r_4$ the last
$t$ (`Verifier.Stages.Memory.Read.addressPart`, `Verifier.Stages.Memory.Read.cyclePart`). The bit
point $p$ is the first six coordinates of the router point $x$, which Rust checks against the
bit part of `memory.read`'s final point.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def projectInput {config : ValueConfig} {R : Type} (view : UpstreamView config R) (record : R) :
    ValueInput config where
  registersVal := view.registersVal record
  ramVal := view.ramVal record
  ramFinal := view.ramFinal record
  aRam index := view.readPoint record (Fin.castAdd config.logT index)
  p index := view.routerPoint record (Fin.castLE (by decide) index)
  r₄ index := view.readPoint record (Fin.natAdd config.logKRam index)
  γp := view.γp record

/-- The claims that the value evaluation appends to the interface record: the fresh cycle point
$r_5$, the four native values and the port write values. The points $a_{\rm ram}$ and $p$ are
already in the record, so they are not stored again. -/
structure ValueClaims (config : ValueConfig) where
  /-- The fresh cycle point $r_5$. -/
  r₅ : Fin config.logT → F128
  /-- The four native values in wire order. -/
  values : Verifier.Stages.Memory.Value.Values
  /-- The port write values in port order. -/
  portValues : Fin config.portCount → F128

/-- The update of the interface record with the output of the value evaluation: the whole
preceding record, unchanged, with this batch's claims appended. `memory.bytecode` reads `rdWa` and
`store`, and `reduce/cycles` reads `inc`, `ramRa` and the earlier claims it needs from the
record. -/
def updateOutput {config : ValueConfig} {R : Type} (record : R) (output : ValueOutput config) :
    R × ValueClaims config :=
  (record, ⟨output.r₅, output.values, output.portValues⟩)

/-- The output record that an updated interface record asserts: the points $a_{\rm ram}$ and $p$
projected from the preceding record, with the appended claims. -/
def pendingOutput {config : ValueConfig} {R : Type} (view : UpstreamView config R)
    (record : R × ValueClaims config) : ValueOutput config :=
  ⟨(projectInput view record.1).aRam, (projectInput view record.1).p, record.2.r₅,
    record.2.values, record.2.portValues⟩

end BinaryJoltQed.Piop.Memory.Value
