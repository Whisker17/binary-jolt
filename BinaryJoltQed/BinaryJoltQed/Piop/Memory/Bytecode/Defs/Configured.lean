import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Mirror
import BinaryJoltQed.Piop.Straddle.Defs.Columns

/-!
# The bytecode read-address batch for a native configuration

Under mask 3, batch `memory.bytecode` reads the configured public rows and has more native claims
and coefficients than on RV64I (`docs/executable-layer/mask3-events.md`). The variant lanes
follow `Configuration::variants`: mask 3 has `ADVICE` at selector 44 and `SUCCESS` at 45, and
`Configured.variantCount` is $45 + \mathrm{adv}$. The `Advice` consumer is present whenever M is
configured (`Configuration::adv`), and a straddle coefficient follows when some straddle family is
occupied. Each adds a term to the input claim and a term to the router fold, which the router cycle
weight $\mathrm{eq}(r_3, j)$ multiplies. The `Advice` coefficient is drawn even when the `Advice`
family is empty; its claim is then absent and counts as zero.

`configuredProtocol` is the batch for a native configuration `native` (the configuration and its
encoded public rows) and a family occupancy `occupancy`. The input statement holds each added claim
exactly when its producer exists (`AddedClaim`), so the protocol needs no presence check. The halt
check, the five folds, the membership term and the terminal value are computed from the configured
rows (`configuredHaltCheck`, `configuredFoldTable`, `configuredLaneSumTable`,
`configuredTerminalValue`).

At the base configuration (`NativeConfiguration.base`, `Occupancy.base`) the specification is
`bytecodeProtocolSpec` by `rfl` (`configuredProtocolSpec_zero`), and `ConfiguredBaseAgrees` and
`ConfiguredFoldsAtBase` in `Statements.lean` state that the protocol, its tables and its languages
are those of `protocol` with the mirror residuals. The statement types differ, so the two protocols
cannot be equal by `rfl`.

## Main definitions

* `NativeConfiguration`, `Occupancy`, `AddedClaim`: the native configuration, the family occupancy
  and the claims present exactly when their producers are.
* `ConfiguredInput`, `ConfiguredOutput`: the input and output statements with the added claims and
  coefficients.
* `rowVariant`, `adviceRowTable`, `straddleRowTable`: the row values of the added consumers.
* `configuredHaltCheck`, `configuredFoldTable`, `configuredLaneSumTable`: the halt check, the folds
  and the membership lane sum on the configured rows.
* `configuredInputClaim`, `configuredSummand`, `configuredTerminalValue`: the native claim, summand
  and terminal value after the coefficient draw, the boundary at which hosted members attach.
* `configuredAddressClaimAt`, `configuredProtocol`: the address claim and the batch.
* `configuredInputLanguage`, `configuredOutputLanguage` and their relations.

## Implementation notes

`Defs/Hosted.lean` attaches the ordered record and port reductions to the native batch.
The committed-program path is outside the public-program protocol.

-- CHECK: `Verifier.Admitted` and `EvalContext` require RV64I encodings. Until the catalogue takes
-- configured rows, read the configured openings directly from `Tables` at the catalogue points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Bytecode (Configuration Variant)
open Protocol.Tables (BytecodeGroup)

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc obtains
-- the initial PC from the same program as the bytecode rows.
/-- The configured bytecode fields with the admitted program's PC base and entry PC
and the header's final PC. Only the row arrays vary with the codec. In particular, the selectors
may differ from RV64I even when the row names the same instruction.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points` -/
def configuredRows (admitted : Admitted) (rows : BytecodeRows) :
    Tables.PublicRows admitted.logKRam admitted.logKBytecode :=
  { (rows.withRam admitted.program.pcBase #[] default admitted.program.entryPc
      admitted.header.finalPc).toRows admitted.logKRam admitted.logKBytecode with
    initialRam := admitted.initialRam, ioMask := admitted.ioMask, valIo := admitted.valIo }

/-- The public bytecode table for the configured codec. Its size and PC range fix the address
domain on which the verifier checks the final row.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::new` -/
structure NativeConfiguration (admitted : Admitted) where
  /-- The configuration of the codec. -/
  configuration : Configuration
  /-- The program's bytecode fields in the configured encoding. -/
  rows : BytecodeRows
  /-- Each array covers the admitted bytecode domain. -/
  sized : rows.Sized admitted.program.logKBytecode
  /-- The rows satisfy the packed-row identities of `configuration`. -/
  encoded : Protocol.Configured.RowsEncoded configuration admitted.lowestAddress.toBitVec
    (configuredRows admitted rows)
  /-- The PC base is aligned and the address range does not wrap. -/
  pcRange : (configuredRows admitted rows).PcRangeFits

/-- The public rows that the halt check, input claim and packed columns all read. -/
def NativeConfiguration.pub {admitted : Admitted} (native : NativeConfiguration admitted) :
    Tables.PublicRows admitted.logKRam admitted.logKBytecode :=
  configuredRows admitted native.rows

/-- The base native configuration uses the admitted RV64I arrays. -/
def NativeConfiguration.base (admitted : Admitted) : NativeConfiguration admitted :=
  ⟨.rv64i, admitted.program.rows, admitted.program.sized,
    (Protocol.rowsEncoded_iff _ _).mp admitted.encoded, admitted.pcRange⟩

/-- The family occupancy that this batch reads.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::FamilyOccupancy` -/
structure Occupancy where
  /-- Some advice family has a record, so `router.cycles` makes the `Advice` claim. -/
  advice : Bool
  /-- Some straddle family is occupied, so `router.cycles` makes the shared straddle cells and
  the straddle coefficient is drawn. -/
  straddle : Bool

/-- The base occupancy: every family empty. -/
def Occupancy.base : Occupancy := ⟨false, false⟩

/-- A claim that is present exactly when `present` holds: a field element, or nothing. -/
def AddedClaim : Bool → Type
  | true => F128
  | false => Unit

/-- The value of an added claim, zero when it is absent, as Rust omits the term. -/
def AddedClaim.value : {present : Bool} → AddedClaim present → F128
  | true, value => value
  | false, _ => 0

/-- Whether the `Advice` claim is present: the family is occupied and the consumer exists
(`Configuration::adv`).
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::present` -/
def advicePresent {admitted : Admitted} (native : NativeConfiguration admitted)
    (occupancy : Occupancy) : Bool :=
  occupancy.advice && native.configuration.adv

/-- The number of coefficients drawn after the 17 native ones: the `Advice` coefficient when the
consumer exists, then the straddle coefficient when some straddle family is occupied.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressChallenges` -/
def addedDraws {admitted : Admitted} (native : NativeConfiguration admitted)
    (occupancy : Occupancy) : ℕ :=
  native.configuration.adv.toNat + occupancy.straddle.toNat

/-- The input statement of the configured batch: the base input statement and the added claims,
each present exactly when its producer is.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
structure ConfiguredInput (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) where
  /-- The 15 fetched-field claims and their points. -/
  base : InputStatement admitted
  /-- The `Advice` claim of `router.cycles` at $r_3$. -/
  adviceClaim : AddedClaim (advicePresent native occupancy)
  /-- The straddle value, the first shared straddle cell of `router.cycles` (`with_straddle`). -/
  straddleValue : AddedClaim occupancy.straddle

/-- The output statement of the configured batch: as `OutputStatement`, with the 17 native
coefficients followed by the added ones. The added coefficients pass to batch `reduce.cycles`. -/
structure ConfiguredOutput (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) where
  /-- The points of the earlier batches. -/
  points : Points admitted
  /-- The 17 native coefficients, then the added ones. -/
  coefficients : Fin (17 + addedDraws native occupancy) → F128
  /-- The bytecode address point $a_{\mathrm{bc}}$. -/
  aBc : Fin admitted.logKBytecode → F128
  /-- The address claim $z_{\mathrm{bc}}$. -/
  addressClaim : F128

/-- The 17 native coefficients of a configured draw, its first 17 entries. -/
def nativeCoefficients {added : ℕ} (coefficients : Fin (17 + added) → F128) : Fin 17 → F128 :=
  fun i => coefficients (Fin.castAdd added i)

/-- The added coefficient at position `i` after the 17 native ones, zero past the end. -/
def addedCoefficient {added : ℕ} (coefficients : Fin (17 + added) → F128) (i : ℕ) : F128 :=
  if h : 17 + i < 17 + added then coefficients ⟨17 + i, h⟩ else 0

/-- The `Advice` coefficient, the first added coefficient when the consumer exists, else zero. -/
def adviceCoefficient {admitted : Admitted} (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (coefficients : Fin (17 + addedDraws native occupancy) → F128) :
    F128 :=
  if native.configuration.adv then addedCoefficient coefficients 0 else 0

/-- The straddle coefficient, after the `Advice` coefficient when that is drawn, zero when no
straddle family is occupied. -/
def straddleCoefficient {admitted : Admitted} (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (coefficients : Fin (17 + addedDraws native occupancy) → F128) :
    F128 :=
  if occupancy.straddle then addedCoefficient coefficients native.configuration.adv.toNat else 0

/-- The variant of bytecode row `k`: the configured variant at the first set selector, none on a
row with no set selector (an invalid row, by `Configured.RowsEncoded.invalid`). -/
def rowVariant {admitted : Admitted} (native : NativeConfiguration admitted)
    (k : Fin (2 ^ admitted.logKBytecode)) : Option Variant :=
  (List.finRange (2 ^ 6)).findSome? fun q =>
    if native.pub.variant k q then Protocol.Configured.variantAt native.configuration q.val
    else none

/-- The `Advice` row value at row `k`: one when the row's variant is `ADVICE`, zero elsewhere.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::row_value` -/
def adviceRowTable {admitted : Admitted} (native : NativeConfiguration admitted) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => Tables.ofBool (decide (rowVariant native k = some .ADVICE))

/-- The field tag of a variant's straddle kind, zero for a nonstraddling kind or an invalid row.
The row lookup and the reconstruction from variant columns use the router's `Straddle.kindCodeField`.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::with_lift` -/
def straddleTag (configuration : Configuration) (variant : Option Variant) : F128 :=
  match variant.bind fun selected => (selected.lineFor configuration).access.bind (·.kind) with
  | some kind => Straddle.kindCodeField kind
  | none => 0

/-- The straddle tag of the variant selected by each configured row. -/
def straddleRowTable {admitted : Admitted} (native : NativeConfiguration admitted) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => straddleTag native.configuration (rowVariant native k)

/-- The added router fold terms at row `k`: the `Advice` coefficient times the `Advice` row value
when the consumer exists, plus the straddle coefficient times the straddle row value when some
straddle family is occupied.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts` -/
def routerAddedTable {admitted : Admitted} (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (coefficients : Fin (17 + addedDraws native occupancy) → F128) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => adviceCoefficient native occupancy coefficients * adviceRowTable native k +
    straddleCoefficient native occupancy coefficients * straddleRowTable native k

/-- `Configured.SelectsVariant` is decided by a scan of the 64 selector positions. -/
local instance {cfg : Configuration} {w : Layout.ChunkWidths}
    (pub : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w))
    (k : Fin (2 ^ Tables.logKBytecode w)) (v : Variant) :
    Decidable (Protocol.Configured.SelectsVariant cfg w pub k v) := by
  unfold Protocol.Configured.SelectsVariant; infer_instance

/-- The halt check on the configured rows: the checked final row exists, selects the configured
selector of `haltVariant panic` (`SUCCESS` at selector 45 under mask 3), has zero low 32 immediate
bits, and its two source register indicators have equal XORs. This is
`Verifier.Stages.Memory.Bytecode.haltCheck` with `Configured.SelectsVariant`.
`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor::columns` -/
def configuredHaltCheck (admitted : Admitted) (native : NativeConfiguration admitted) : Bool :=
  match native.pub.finalRow with
  | none => false
  | some f =>
    decide (Protocol.Configured.SelectsVariant native.configuration admitted.widths native.pub f
        (haltVariant admitted.statement.panic)) &&
      decide ((native.pub.imm f).setWidth 32 = 0#32) &&
      decide (registerXor (native.pub.rs1Ra f) = registerXor (native.pub.rs2Ra f))

/-- The public fold table $H_e$ of group `e` at row `k` on the configured rows: the row function of
`EvalContext.bytecodeFolds` with the native coefficients, read on `native.pub`, plus the added
router fold terms (`routerAddedTable`) in the router group. The kind selectors are read at the
kind-factor points and the register selectors at $a_{\mathrm{reg}}$ of the batch's points.
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts` and
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::fold_pc` -/
def configuredFoldTable (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) (e : BytecodeGroup) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k =>
    let context := bytecodeContext admitted points (nativeCoefficients coefficients) (fun _ => 0)
    let pub := native.pub
    let p := context.p
    let γ := bytecodeCoefficient (nativeCoefficients coefficients)
    let sel {n : ℕ} (u : Fin n → F128) (f : Fin (2 ^ n) → Bool) : F128 :=
      EvalContext.mleAt u fun q => Tables.ofBool (f q)
    match e with
    | .router =>
        γ .imm * lift (pub.imm k) p + γ .fallThroughPC * lift (pub.ft k) p +
          γ .pcPlusImm * lift (pub.pcImm k) p + γ .pc * lift (pub.pc k) p +
          γ .variant * sel (context.factorPoint .variant) (pub.variant k) +
          γ .shiftKind * sel (context.factorPoint .shiftKind) (pub.shiftKind k) +
          γ .accessKind * sel (context.factorPoint .accessKind) (pub.accessKind k) +
          γ .keyKind * sel (context.factorPoint .keyKind) (pub.keyKind k) +
          γ .branch * Tables.ofBool (pub.branch k) +
          routerAddedTable native occupancy coefficients k
    | .read =>
        γ .rs1Ra * sel context.aReg (pub.rs1Ra k) + γ .rs2Ra * sel context.aReg (pub.rs2Ra k) +
          γ .rdWaRead * sel context.aReg (pub.rdWa k)
    | .value =>
        γ .rdWaWrite * sel context.aReg (pub.rdWa k) + γ .store * Tables.ofBool (pub.store k)
    | .entry => γ .entry * lift (pub.pc k) p
    | .next => γ .next * lift (pub.pc k) p

/-- Column `y` of the configured packed bytecode sheet as a table over the bytecode rows
(`Configured.packedSheet`). -/
def configuredColumnTable (admitted : Admitted) (native : NativeConfiguration admitted)
    (y : Fin 256) : Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => Tables.ofBool
    (Protocol.Configured.packedSheet native.configuration admitted.lowestAddress.toBitVec
      native.pub k y)

/-- The configured variant lane `y` as a sheet column: lanes $0, \ldots, 44 + \mathrm{adv}$. -/
def variantLane (cfg : Configuration) (y : Fin (Protocol.Configured.variantCount cfg)) :
    Fin 256 :=
  Fin.castLE (le_trans (Protocol.Configured.variantCount_le cfg) (by decide)) y

/-- The sum of the configured variant columns at row `k`, over the `Configured.variantCount`
lanes of `LaneLayout::new(cfg).variant`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::expected_output` -/
def configuredLaneSumTable (admitted : Admitted) (native : NativeConfiguration admitted) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => ∑ y, configuredColumnTable admitted native (variantLane native.configuration y) k

/-- The input claim of the configured batch after the coefficient draw: `inputClaimOf` the
configured rows with the native coefficients, plus the `Advice` coefficient times the `Advice`
claim and the straddle coefficient times the straddle value, an absent claim counting as zero.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression` -/
def configuredInputClaim (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (record : ConfiguredInput admitted native occupancy)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) : F128 :=
  inputClaimOf native.pub record.base (nativeCoefficients coefficients) +
    adviceCoefficient native occupancy coefficients * record.adviceClaim.value +
    straddleCoefficient native occupancy coefficients * record.straddleValue.value

/-- The factors of the configured summand: for a group `e`, $\beta H_e$ on the configured rows
(`configuredFoldTable`) and $R_e$; for the membership term (`none`),
$\beta \kappa \, \mathrm{eq}(k, f)$ at the configured final row and the configured lane sum. -/
def configuredFactors (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) (β : F128)
    (bits : BitTable admitted) :
    Option BytecodeGroup → (Fin (2 ^ admitted.logKBytecode) → F128) ×
      (Fin (2 ^ admitted.logKBytecode) → F128)
  | some e => (fun k => β * configuredFoldTable admitted native occupancy points coefficients e k,
      readTable admitted points bits e)
  | none => (fun k => β * bytecodeCoefficient (nativeCoefficients coefficients) .kappa *
      eqFinalOf native.pub (Protocol.bits k), configuredLaneSumTable admitted native)

/-- The summand of the configured batch, `productSummand` of `configuredFactors`. -/
def configuredSummand (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) (β : F128) :
    Summand F128 2 :=
  productSummand admitted (configuredFactors admitted native occupancy points coefficients β)

/-- The value that the last round claim must take, on the configured rows: `terminalValueOf` with
$\mathrm{eq}(a_{\mathrm{bc}}, f)$ at the configured final row and the configured variant columns
at $a_{\mathrm{bc}}$.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::output_value` -/
def configuredTerminalValue (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (β addressClaim : F128) (aBc : Fin admitted.logKBytecode → F128) : F128 :=
  terminalValueOf (nativeCoefficients coefficients) β addressClaim (eqFinalOf native.pub aBc)
    (∑ y, EvalContext.mleAt aBc
      (configuredColumnTable admitted native (variantLane native.configuration y)))

/-- The true address claim of the configured batch at `aBc`:
$\sum_e \tilde H_e(a_{\mathrm{bc}}) \tilde R_e(a_{\mathrm{bc}})$ with the configured folds. Batch
`reduce.cycles` later checks it.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleInputClaims` -/
def configuredAddressClaimAt (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (aBc : Fin admitted.logKBytecode → F128) (bits : BitTable admitted) : F128 :=
  ∑ e, EvalContext.mleAt aBc
      (configuredFoldTable admitted native occupancy points coefficients e) *
    EvalContext.mleAt aBc (readTable admitted points bits e)

/-- **Batch `memory.bytecode` for the native configuration `native` and occupancy `occupancy`.**
The moves are those of `protocol`:

1. The verifier checks that the configured final row is a halt row (`configuredHaltCheck`).
2. The verifier draws the 17 native coefficients, then the `Advice` coefficient when the consumer
   exists and the straddle coefficient when some straddle family is occupied, as one challenge.
3. The verifier draws the batching coefficient $\beta$.
4. Sum-check runs for $b$ rounds over `configuredSummand` from $\beta c_{\mathrm{in}}$
   (`configuredInputClaim`).
5. The prover sends the address claim $z_{\mathrm{bc}}$ (`configuredAddressClaimAt`).
6. The verifier checks the last round claim against `configuredTerminalValue`.

This is the specialization without hosted members. The host draws one joint coefficient
vector after preparing the ports.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def configuredProtocol (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) :
    Choreo.OracleScript (ConfiguredInput admitted native occupancy) (bitsOracle admitted)
      (ConfiguredOutput admitted native occupancy) (bitsOracle admitted)
      (configuredProtocolSpec (addedDraws native occupancy) admitted.logKBytecode) Unit Unit :=
  protocol
    input record
    verifier checks "final row halts" : configuredHaltCheck admitted native = true
    verifier sends challenge γ : Fin (17 + addedDraws native occupancy) → F128
    verifier sends challenge β : F128
    run (c, a_bc), oracles bits ← fun _ =>
      (configuredSummand admitted native occupancy record.base.points γ β).sumcheckWith ![0, 1]
        quadraticCodec admitted.logKBytecode Unit
        (β * configuredInputClaim admitted native occupancy record γ, initialCoordinates admitted)
    prover sends z_bc : F128 :=
      configuredAddressClaimAt admitted native occupancy record.base.points γ (addressPoint a_bc)
        bits
    verifier checks "bytecode read address" :
      c = configuredTerminalValue admitted native occupancy γ β z_bc (addressPoint a_bc)
    output ⟨record.base.points, γ, addressPoint a_bc, z_bc⟩, oracles bits

/-- The identity that the configured protocol tests: for every choice of the coefficients, the
configured input claim equals the sum over the bytecode rows of the configured summand with
$\beta = 1$. Each side is affine in the coefficients, so it says that each claim, the `Advice`
claim and the straddle value included, is the fetched value of its field
(`ConfiguredAddedClaimsFetched`), and that the entry and membership terms match. -/
def ConfiguredReadAddressIdentity (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (record : ConfiguredInput admitted native occupancy)
    (bits : BitTable admitted) : Prop :=
  ∀ coefficients : Fin (17 + addedDraws native occupancy) → F128,
    configuredInputClaim admitted native occupancy record coefficients =
      ∑ k, ∑ term,
        (configuredFactors admitted native occupancy record.base.points coefficients 1 bits
          term).1 k *
        (configuredFactors admitted native occupancy record.base.points coefficients 1 bits
          term).2 k

/-- The input language of the configured batch: the configured final row halts, the tested
identity holds for every choice of coefficients, and the mirror residuals of the covered bytecode
chunks vanish at $r_3$. -/
def configuredInputLanguage (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) :
    Set (ConfiguredInput admitted native occupancy × (bitsOracle admitted).Data) :=
  {input | configuredHaltCheck admitted native = true ∧
    ConfiguredReadAddressIdentity admitted native occupancy input.1 input.2 ∧
    BytecodeMirrorsVanish admitted input.2 input.1.base.points.r₃}

/-- The output language of the configured batch: the address claim is the true configured address
claim at the output's address point, and the mirror residuals vanish at the output's $r_3$ and
address point. -/
def configuredOutputLanguage (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) :
    Set (ConfiguredOutput admitted native occupancy × (bitsOracle admitted).Data) :=
  {output | output.1.addressClaim = configuredAddressClaimAt admitted native occupancy
      output.1.points output.1.coefficients output.1.aBc output.2 ∧
    BytecodeMirrorsVanishAt admitted output.2 output.1.points.r₃ output.1.aBc}

/-- `configuredInputLanguage` as a relation with an empty witness. -/
def configuredInputRelation (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) :
    Set ((ConfiguredInput admitted native occupancy × (bitsOracle admitted).Data) × Unit) :=
  {input | input.1 ∈ configuredInputLanguage admitted native occupancy}

/-- `configuredOutputLanguage` as a relation with an empty witness. -/
def configuredOutputRelation (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) :
    Set (OracleVerifier.Output (ConfiguredOutput admitted native occupancy)
      (bitsOracle admitted) × Unit) :=
  {output | output.1 ∈ configuredOutputLanguage admitted native occupancy}

end BinaryJoltQed.Piop.Memory.Bytecode
