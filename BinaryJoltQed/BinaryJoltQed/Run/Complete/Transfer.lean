import BinaryJoltQed.Run.Complete.Entries
import BinaryJoltQed.Protocol.Routes.Correct.Matches

/-!
# Completeness: from $\mathbb{F}_2$ to a field of characteristic two

`RoutedWitnessMatches` on the embedding of a Boolean table into a field `F` of characteristic
two follows from the same statement over $\mathbb{F}_2$ (`routedWitnessMatchesWith_embed`). The
embedding into `F` is the image of the $\mathbb{F}_2$ table under the ring hom `Tables.bitHom`
(`Tables.embed_eq_mapTable`), and the routed witness commutes with every ring hom
(`Tables.routedWitness_map`), which fixes the embedded lane-witness bits. On honest tables this
is `routedWitnessMatches_honestBits`, and `honestComplete_of_routes_two` derives
`HonestComplete` from `RoutedWitnessMatches` on the honest tables over $\mathbb{F}_2$ alone.
`honestComplete_of_rows` takes instead `RoutedWitnessMatches` over $\mathbb{F}_2$ on every
Boolean table with one-hot chunks and stored fetched rows, and discharges those conditions on the
honest table. `Protocol.Routes.routedWitnessMatches_of_rows` proves that hypothesis, which
gives `honestComplete : HonestComplete`.
-/

namespace BinaryJoltQed.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Bytecode (BytecodeRow)
open BinaryJoltQed.Protocol (StoresRow)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- **Transfer of the routed witness.** If `RoutedWitnessMatchesWith` holds on the
$\mathbb{F}_2$ embedding of a Boolean table, it holds on its embedding into every field of
characteristic two. -/
theorem routedWitnessMatchesWith_embed {F : Type*} [Field F] [CharP F 2] {T : ℕ}
    (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64)
    (route : Protocol.Tables.RouteTensor)
    (h : Protocol.RoutedWitnessMatchesWith widths
      (fun j y => (Protocol.Tables.ofBool (boolBits j y) : ZMod 2)) pub lowestAddress route) :
    Protocol.RoutedWitnessMatchesWith widths
      (fun j y => (Protocol.Tables.ofBool (boolBits j y) : F)) pub lowestAddress route := by
  obtain ⟨B, hB, hc⟩ := h
  obtain rfl := Protocol.boolBits_eq_of_embed (R := ZMod 2) hB
  refine ⟨boolBits, fun _ _ => rfl, fun c hcol j => ?_⟩
  rw [Protocol.Tables.embed_eq_mapTable, Protocol.Tables.routedWitness_map]
  exact (congrArg _ (hc c hcol j)).trans (Protocol.Tables.map_ofBool _ _)

/-- `RoutedWitnessMatches` on the honest table over $\mathbb{F}_2$ gives it over every field of
characteristic two. -/
theorem routedWitnessMatches_honestBits (F : Type*) [Field F] [CharP F 2] {logT : ℕ}
    (widths : ChunkWidths) (pcBase : Word) (prog : Program) (w : Window (2 ^ logKRam widths))
    (σ₀ : State (2 ^ logKRam widths)) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : BitVec 64)
    (h : Protocol.RoutedWitnessMatches widths
      (honestBits (ZMod 2) (logT := logT) widths pcBase prog w σ₀) pub lowestAddress) :
    Protocol.RoutedWitnessMatches widths
      (honestBits F (logT := logT) widths pcBase prog w σ₀) pub lowestAddress :=
  routedWitnessMatchesWith_embed widths _ pub lowestAddress _ h

/-- **Completeness up to the routed witness over $\mathbb{F}_2$.** If `RoutedWitnessMatches`
holds on the honest table over $\mathbb{F}_2$ of every run that satisfies `HonestPremises`, then
`HonestComplete` holds. -/
theorem honestComplete_of_routes_two
    (hroutes : ∀ (logT : ℕ) (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (prog : Program)
      (w : Window (2 ^ logKRam widths)) (panic : Bool) (σ : State (2 ^ logKRam widths)),
      HonestPremises (logT := logT) widths pub prog w panic σ →
        Protocol.RoutedWitnessMatches widths
          (honestBits (ZMod 2) (logT := logT) widths pub.pcBase prog w (initialState pub)) pub
          w.lowestAddress) :
    HonestComplete :=
  honestComplete_of_routes fun F _ _ logT widths pub prog w panic σ hP =>
    routedWitnessMatches_honestBits F widths pub.pcBase prog w _ pub w.lowestAddress
      (hroutes logT widths pub prog w panic σ hP)

/-- **Completeness from the routed witness of decoded rows.** `HonestComplete` follows from
`RoutedWitnessMatches` over $\mathbb{F}_2$ on every Boolean table whose chunks are one-hot and
whose fetched row at every cycle stores some bytecode row, for an admissible layout. Every
cycle of the honest table, the cycles after the halt included, meets both conditions
(`CycleFacts.oneHot`, `CycleFacts.bytecodeIndex_eq`, `CycleFacts.storesRow`). -/
theorem honestComplete_of_rows
    (hroutes : ∀ {T : ℕ} (widths : ChunkWidths)
      (pub : PublicRows (logKRam widths) (logKBytecode widths)) (lowestAddress : BitVec 64),
      Protocol.Layout.Admissible widths → ∀ boolBits : Fin T → Fin 256 → Bool,
      (∀ j, ∀ c ∈ Protocol.Layout.constraintChunks widths,
        Protocol.Tables.OneHot (boolBits j) c.1 c.2) →
      (∀ j, ∃ (k : Fin (2 ^ logKBytecode widths)) (row : BytecodeRow),
        Protocol.Layout.bytecodeIndex widths (boolBits j) = k.val ∧ StoresRow pub k row) →
      Protocol.RoutedWitnessMatches widths
        (fun j y => (Protocol.Tables.ofBool (boolBits j y) : ZMod 2)) pub lowestAddress) :
    HonestComplete :=
  honestComplete_of_routes_two fun _ widths pub _ w _ _ hP =>
    hroutes widths pub w.lowestAddress hP.admissible _
      (fun ⟨_, hn⟩ => by
        obtain ⟨_, _, _, _, _, _, h⟩ := cycleFacts hP hn
        exact h.oneHot hP)
      (fun ⟨_, hn⟩ => by
        obtain ⟨_, _, _, k, _, _, h⟩ := cycleFacts hP hn
        exact ⟨k, _, h.bytecodeIndex_eq hP, h.storesRow⟩)

/-- **`HonestComplete`.** Under `HonestPremises`, the honest table of the run satisfies every
constraint entry, over every field of characteristic two. -/
theorem honestComplete : HonestComplete :=
  honestComplete_of_rows fun widths pub lowestAddress _ =>
    Protocol.Routes.routedWitnessMatches_of_rows widths pub lowestAddress

end BinaryJoltQed.Run
