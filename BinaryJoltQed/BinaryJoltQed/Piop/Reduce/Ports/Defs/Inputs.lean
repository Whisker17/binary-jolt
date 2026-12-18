import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured
import BinaryJoltQed.Piop.Reduce.Ports.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Straddle.Defs.Executable

/-!
# Inputs of the straddle port reductions

The router draws a separate link for each family. The memory stages supply the comparison
and write claims before the verifier draws the bytecode coefficients.

## Main definitions

* `FamilyUpstream` and `PortInput` collect the claims at the shared points.
* `AfterBytecode.portInput` projects those claims from the record after the bytecode draws.

## Main results

See `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Verifier.Transcript

/-- **The shared points** of the port members, from earlier stages.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
structure SharedPoints (geometry : PortGeometry) where
  /-- The link point $r_3$ of the router's straddle values
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddlePoint::Link`). -/
  link : Fin geometry.logCycles → F128
  /-- The cycle point $r_4$ of the RAM read check (`read_claims.cycle`). -/
  read : Fin geometry.logCycles → F128
  /-- The cycle point $r_5$ of the RAM value evaluation (`ram_val_evaluation.cycle`). -/
  value : Fin geometry.logCycles → F128
  /-- The address point $a_{\mathrm{ram}}$ of the RAM read check. -/
  address : Fin geometry.logRamWords → F128
  /-- The word-bit point $b$ of the word lifts (`points.rs::WordLift`). -/
  wordBits : Fin 6 → F128

/-- **The write claims of the store family** from the RAM read and value stages.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::write` -/
structure StoreWriteClaims where
  /-- $\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_5)$, the port share of the RAM value evaluation
  (`value.claims.ram_val_evaluation.port_wa`). -/
  written : F128
  /-- $\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_4)$, the port share of the protection check
  (`read_claims.port_wa`). -/
  protectedShare : F128

/-- The write claims of a family: none for loads. -/
def WriteClaims : StraddleFamily → Type
  | StraddleFamily.load => Unit
  | StraddleFamily.store => StoreWriteClaims

/-- The comparison draws and claims supplied by the RAM read and value arguments.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::FamilyBound` -/
structure FamilyMemory (geometry : PortGeometry) (family : StraddleFamily) where
  /-- The read target $z_{0,P}$ of the compared old words (`RamPortRead::target`). -/
  readTarget : F128
  /-- The fold $\gamma_{0,P}$ of the compared part of the access (`RamPortRead::fold`). -/
  readFold : F128
  /-- The weight $\beta$ of the family's one compared port (`RamPortRead::betas`). -/
  readWeight : F128
  /-- The read point $\rho$ over the lane and the records (`RamPortRead::rho`). -/
  readPoint : Fin (geometry.recordBits family + 1) → F128
  /-- The access claim $\mathrm{RA}_P(a_{\mathrm{ram}}, r_4)$ (`read_claims.port_ra`). -/
  accessClaim : F128
  /-- The write claims, for the store family. -/
  writeClaims : WriteClaims family

-- NOTE: For a straddle load, `linkValue` includes the cycle's increment `Inc` with the same
-- coefficient as the old register value.
-- `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms`
/-- **The inputs of one family** from earlier stages: the router's straddle values at the link
point $r_3$ and the RAM read check's port claims.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
structure FamilyUpstream (geometry : PortGeometry) (family : StraddleFamily)
    extends FamilyMemory geometry family where
  /-- The three coefficients the router drew for this family alone. -/
  link : Straddle.LinkCoefficients
  /-- The router's record point $u_P$ (`LinkDraws::u`). -/
  linkPoint : Fin (geometry.recordBits family) → F128
  /-- The link weight claim $W_P(r_3)$ (`StraddleBound::weights`). -/
  linkWeight : F128
  /-- The link count claim $\mathrm{Cnt}_P(r_3)$ (`StraddleBound::count`). -/
  linkCount : F128
  /-- The link table claim $z_P$ (`StraddleBound::link`). -/
  linkValue : F128

/-- The inputs the port members read after the bytecode draws. The families share the
router cells and the word-bit point. Each family has its own link coefficients.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
structure PortInput (geometry : PortGeometry) where
  /-- The points shared by the router and the memory arguments. -/
  shared : SharedPoints geometry
  /-- The kind and relative address cells when at least one family is present. -/
  cells : Option Straddle.RouterCells
  /-- Only the occupied families contribute claims. -/
  family : (family : StraddleFamily) → FamilyUpstream geometry family

/-- The accumulated record after the bytecode coefficients and before the port parameters.
The router wire supplies the shared cells and the three claims of each occupied family.
The coefficient vector includes the configured consumer and straddle draws.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
structure AfterBytecode (geometry : PortGeometry) {admitted : Verifier.Admitted}
    (native : Memory.Bytecode.NativeConfiguration admitted)
    (occupancy : Memory.Bytecode.Occupancy) where
  /-- The earlier points and claims of the native bytecode member. -/
  bytecode : Memory.Bytecode.ConfiguredInput admitted native occupancy
  /-- The comparison and write claims of the two memory stages. -/
  memory : (family : StraddleFamily) → FamilyMemory geometry family
  /-- The router and port members use the same cycle coordinates. -/
  cycles : geometry.logCycles = admitted.logT
  /-- The read and port members use the same RAM address coordinates. -/
  ram : geometry.logRamWords = admitted.logKRam
  /-- The router's straddle cells and claims. -/
  wire : Straddle.StraddleWire
  /-- The independent draws of the occupied families. -/
  links : StraddleFamily → Option Straddle.LinkCoefficients
  /-- The record point drawn alongside each triple. -/
  points : (family : StraddleFamily) → Fin (geometry.recordBits family) → F128
  /-- The native bytecode coefficients followed by the configured additions. -/
  coefficients : Fin (17 + Memory.Bytecode.addedDraws native occupancy) → F128
  /-- The bytecode draw includes the straddle coefficient exactly for a nonempty plan. -/
  straddle : occupancy.straddle = !(occupiedFamilies geometry).isEmpty
  /-- Shared cells accompany the straddle coefficient. -/
  cellsPresent : wire.cells.isSome = occupancy.straddle
  /-- The bytecode straddle claim is the shared router kind cell. -/
  kind : bytecode.straddleValue.value = (wire.cells.map Straddle.RouterCells.code).getD 0
  /-- Only occupied families send claims and draw coefficients. -/
  present : ∀ family, (wire.families family).isSome = geometry.occupied family ∧
    (links family).isSome = geometry.occupied family

/-- Project the router claims and draws by family. Unoccupied entries are never read.
The accumulated record keeps the bytecode coefficients for the native member.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def AfterBytecode.portInput {geometry : PortGeometry} {admitted : Verifier.Admitted}
    {native : Memory.Bytecode.NativeConfiguration admitted} {occupancy : Memory.Bytecode.Occupancy}
    (record : AfterBytecode geometry native occupancy) : PortInput geometry where
  shared :=
    let points := record.bytecode.base.points
    { link := points.r₃ ∘ Fin.cast record.cycles
      read := points.r₄ ∘ Fin.cast record.cycles
      value := points.r₅ ∘ Fin.cast record.cycles
      address := points.aRam ∘ Fin.cast record.ram
      wordBits := fun bit => points.x (Fin.castLE (by decide) bit) }
  cells := record.wire.cells
  family family :=
    let claims := (record.wire.families family).getD ⟨0, 0, 0⟩
    { toFamilyMemory := record.memory family
      link := (record.links family).getD ⟨0, 0, 0⟩
      linkPoint := record.points family
      linkWeight := claims.weight
      linkCount := claims.count
      linkValue := claims.link }

end BinaryJoltQed.Piop.Reduce.Ports
