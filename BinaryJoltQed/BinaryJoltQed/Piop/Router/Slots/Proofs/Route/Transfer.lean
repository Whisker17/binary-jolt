import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Core

/-!
# Lifting configured route evaluations from the prime field

Ring homomorphisms between rings of characteristic two preserve the routed witness and the
crossing correction.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

open Constraints.Run

variable {R S : Type} [CommRing R] [CommRing S] [CharP R 2] [CharP S 2] (φ : R →+* S)
  {T : ℕ} (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The additional record increments are sums of embedded bits. -/
private theorem increment_map (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    φ (recordIncrement widths records k i j) = recordIncrement widths records k i j := by
  simp only [recordIncrement, map_list_sum, List.map_map, Function.comp_def, Tables.map_ofBool]

/-- Mapping the RAM history commutes with the prefix sum of record increments. -/
private theorem read_map (i : Fin 64) (j : Fin T) :
    ramRead widths (Tables.mapTable φ bits) records pub i j =
      φ (ramRead widths bits records pub i j) := by
  simp only [ramRead, ramVal, map_sum, map_mul, map_add, Tables.ramRa_map, Tables.ramVal_map,
    Tables.map_indicator, increment_map]

/-- The configured sources commute with a change of characteristic-two field. -/
private theorem source_map (z occ : Bool) (r : LaneRouter)
    (s : Fin (2 ^ Constraints.Run.sourceBits z r)) (j : Fin T) :
    source widths (Tables.mapTable φ bits) records pub z occ r s j =
      φ (source widths bits records pub z occ r s j) := by
  cases r with
  | variant =>
    simp only [source, map_add, apply_ite φ, familyCount, map_natCast, map_zero]
    rw [Tables.source_map φ widths bits pub .variant s j]
  | memory =>
    simp only [source, apply_ite φ, read_map, Tables.rdPre_map, Tables.incTable_map, map_zero]
  | shift => exact Tables.source_map φ widths bits pub .shift s j
  | compare => exact Tables.source_map φ widths bits pub .compare s j
  | branch => exact Tables.source_map φ widths bits pub .branch s j

/-- Map the five dense sums, including the fixed control correction. -/
theorem witness_map {cfg : Configuration} (routes : ConfiguredRoutes cfg) (c : Fin 448) (j : Fin T) :
    routedWitness widths (Tables.mapTable φ bits) records pub routes c j =
      φ (routedWitness widths bits records pub routes c j) := by
  simp only [routedWitness, map_sum, map_mul, map_add, Tables.map_ofBool, source_map,
    Tables.select_map, Tables.map_indicator]

/-- The crossing correction consists solely of embedded bits and natural counts. -/
theorem correction_map (cfg : Configuration) (B : Fin T → Fin 256 → Bool) (c : Fin 448) (j : Fin T) :
    φ (if c.val = crossingColumn then crossingCorrection cfg B widths records pub j else 0) =
      if c.val = crossingColumn then crossingCorrection cfg B widths records pub j else 0 := by
  simp only [crossingCorrection, familyCount, apply_ite φ, map_add, Tables.map_ofBool,
    map_natCast, map_zero]

end

end BinaryJoltQed.Piop.Router.Slots.Routing
