import BinaryJoltQed.Run.Sail.Lift
import BinaryJoltQed.Run.Protection
import BinaryJoltQed.Refinement.Store.Step

/-!
`storesRefineOfProtection` discharges the store hypothesis of the Sail lift. The RAM history
of every protected word stays constant, and the mask covers all code bytes in the window.
-/

namespace BinaryJoltQed.Run.Sail

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol (boolTable wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables
open Sound (ramAt)

/-- The committed table's RAM history is the image of the history on its Boolean rows.
The lane constraints ensure that reading back the committed entries recovers those rows. -/
private theorem history_map {F : Type} [Field F] [CharP F 2] [DecidableEq F]
    {logT : ℕ} {widths : ChunkWidths} {bits : Fin (2 ^ logT) → Fin 256 → F}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)} {lo : Word}
    {panic : Bool} {prog : Program} (hs : SoundPremises widths bits pub lo panic prog)
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (n : ℕ) :
    bitHom (ramAt widths (boolTable (boolOf bits)) pub k i n) =
      ramAt widths bits pub k i n := by
  obtain ⟨_, _, hc⟩ := hs.constraints
  obtain ⟨B, hB, -⟩ := hc.spartanOuter.laneRows
  have he : bits = fun j c => (ofBool (B j c) : F) := funext fun j => funext (hB j)
  rw [he, Sound.boolOf_embed, embed_eq_mapTable]
  simp only [ramAt, initialRam, map_add, map_sum, map_mul, Protocol.Tables.map_indicator,
    map_wordBit, ramRa_map, store_map, incTable_map]

/-- Every step from a reachable state preserves the selected words if the trace does.
After the trace ends, all successful steps repeat its final halt. -/
private theorem keeps_reachable {a b T : ℕ} {prog : Program} {w : Window (2 ^ a)}
    {pub : PublicRows a b} {panic : Bool} {σ : Fin (T + 1) → State (2 ^ a)}
    (ht : TraceRuns prog w pub panic σ) {keep : Fin (2 ^ a) → Prop}
    (hk : ∀ j : Fin T, KeepsWords keep (σ j.castSucc) (σ j.succ))
    (n : ℕ) (s t : State (2 ^ a)) (hr : run prog w n (σ 0) = some s)
    (hs : step prog w s = some t) : KeepsWords keep s t := by
  by_cases hn : n < T
  · let j : Fin T := ⟨n, hn⟩
    have e : s = σ j.castSucc := Option.some.inj (hr.symm.trans (run_prefix ht j.castSucc))
    subst s
    have e' := Option.some.inj (hs.symm.trans (ht.steps j))
    subst t
    exact hk j
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt hn)
    rw [run_add_cycles, Sound.runOfTraceRuns _ _ _ _ _ _ _ _ ht, Option.bind_eq_bind,
      Option.bind_some] at hr
    have hh : (haltInstr panic).isHalt = true := by cases panic <;> rfl
    have eq : s = σ (Fin.last T) := by
      clear hn
      induction d with
      | zero => exact (Option.some.inj hr).symm
      | succ d ih =>
        rw [run] at hr
        cases he : step prog w (σ (Fin.last T)) with
        | none => simp [he] at hr
        | some u =>
          rw [he, Option.bind_eq_bind, Option.bind_some, step_halt ht.halts hh he] at hr
          exact ih hr
    subst s
    rw [step_halt ht.halts hh hs]
    exact fun _ _ => rfl

/-- Every reachable store refines Sail because the protected mask includes every listed
instruction byte in the window. -/
theorem storesRefineOfProtection : StoresRefineOfProtection := by
  intro F _ _ _ logT widths bits pub lo panic prog ha hf ws image hs hp n s t i hr hi hst he u hu
  let w := windowOf _ lo ha hf
  have ht := Sound.extract_sound F logT widths bits pub lo panic prog ha hf hs
  obtain ⟨_, _, hc⟩ := hs.constraints
  have hist := (protectedStoresKeep_iff ws hc.routerCycles.ramAccess).mp hp.keep
  have inv := Sound.inv_stateAt (w := w) (Sound.boolPremises_of_sound hs)
  apply stepRefinesStore _ _ _ _ _ _ _ _ hu hi hst he
  refine keeps_reachable ht ?_ n s t hr he
  intro j k hcode
  obtain ⟨pc, instr, hpc, b, hb, hw⟩ := hcode
  obtain ⟨r, rfl, hrow⟩ := hp.rows pc instr hpc
  have hk := hp.code r b k hrow.valid hb hw
  simp only [extract, Fin.val_succ, Fin.val_castSucc]
  rw [(inv (j.val + 1) j.isLt).ram k, (inv _ j.isLt.le).ram k]
  refine congrArg wordOf (funext fun i => Sound.bitHom_injective (F := F) ?_)
  rw [history_map hs, history_map hs]
  exact hist j k hk i

end BinaryJoltQed.Run.Sail
