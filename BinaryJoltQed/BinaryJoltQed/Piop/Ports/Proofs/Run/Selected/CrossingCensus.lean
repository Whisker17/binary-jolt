import BinaryJoltQed.Piop.Ports.Proofs.Run.CrossingCensus
import BinaryJoltQed.Run.Complete.Entries

/-!
# Crossing counts on the represented prefix at selected widths

A retired Sail access supplies the instruction and the checked address. Its class
forces Zicclsm and fixes the pair that a live record must carry. The cycle pointer
of a class-local rank then covers that step of the given prefix.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (boolTable laneParts)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool bitHom mapTable)
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Spec (accessOf fetchedInstruction registerValue sailPc)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader classCount classType classType_straddlePair
  straddleClassOf straddlePairOf straddleType_eq_some_iff)
open BinaryJoltQed.Verifier.Transcript (F128)
open private locatedOffset from BinaryJoltQed.Spec.Proofs.Counts
open private crossingCountOf from BinaryJoltQed.Spec.Proofs.Counts.Epoch1
open private recordOfPair rankOfRecord countCoveredClass from
  BinaryJoltQed.Piop.Ports.Proofs.Run.CrossingCensus
open private replayFetch replayObligations replayPc from
  BinaryJoltQed.Piop.Ports.Proofs.Run.ReplayStep

/-- The checked Sail read fixes the same byte offset as the represented register.
Without Zicclsm the window requires alignment, so no fetch can have a crossing class. -/
private theorem representedCrossing {K : ℕ} {src : Program} {image : ℕ → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s : SailState} {i : Instr}
    (rep : Represents src image w σ s) (hf : src σ.pc = some i)
    (inside : Machine.Run.AccessInWindow w s i)
    {family : Family} {h : Fin family.flagCount}
    (hit : straddleClassOf src s = some (classType family h)) :
    crossingPair w σ i = some (family.pair h) ∧ w.zicclsm = true := by
  have fetch : fetchedInstruction src s = some i := by
    simp only [fetchedInstruction, sailPc, rep.pc, Option.bind_some, hf]
  rw [straddleClassOf, Option.bind_eq_some_iff] at hit
  obtain ⟨p, pair, classified⟩ := hit
  have same : p = family.pair h := Option.some.inj
    (((straddleType_eq_some_iff _ _).mp classified).symm.trans (classType_straddlePair family h))
  subst p
  have agree : straddlePairOf src s = crossingPair w σ i ∧
      ((crossingPair w σ i).isSome → w.zicclsm = true) := by
    simp only [straddlePairOf, fetch, Option.bind_eq_bind, Option.bind_some]
    cases i <;> try exact ⟨rfl, by simp [crossingPair]⟩
    all_goals
      obtain ⟨v, read, ok⟩ := inside
      rw [rep.read] at read
      cases read
      obtain ⟨_, loc, enabled⟩ := locatedOffset (by
        first | cases ‹LoadOp› <;> simp [LoadOp.width] | cases ‹StoreOp› <;> simp [StoreOp.width])
        ok
      simp only [accessOf, registerValue rep, Option.bind_some, crossingPair, loc]
      constructor
      · cases Rv64i.Instr.accessKind _ <;> simp
      · split
        · exact fun _ => enabled (by assumption)
        · simp
  rw [agree.1] at pair
  exact ⟨pair, agree.2 (Option.isSome_of_eq_some pair)⟩

/-- The load and store cases of the epoch-1 census on the supplied Sail states.
Only pre-states of the first `n` steps count. Each one in a crossing class has a
rank in that class's public tile, even if several records share a cycle.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class`
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles` -/
theorem crossingCensusAtSelected (f : PlacedHeader) (sheets : f.Sheets)
    (src : Program) (W : Window (2 ^ logKRam f.widths))
    (P : PublicRows (logKRam f.widths) (logKBytecode f.widths))
    (scope : f.registration.configuration.InScope = true)
    (flag : W.zicclsm = f.registration.configuration.zicclsm)
    (admitted : ValidInstance f.registration.configuration f.logT f.widths P W.lowestAddress src)
    (F : Type) [Field F] [CharP F 2] [DecidableEq F]
    (cycles : ℕ → LinkCycle) (selector : ℕ → Bool)
    {image : ℕ → Option (BitVec 8)} {panic : Bool} {keep : Fin (2 ^ logKRam f.widths) → Prop}
    {n : ℕ} (hn : n ≤ 2 ^ f.logT) {states : Fin (n + 1) → SailState}
    (run : Machine.Run.AdmissibleSailRun src image W P panic keep n states) :
    let cfg := f.registration.configuration
    let B := sheets ⟨0, Nat.two_pow_pos _⟩
    let bits := fun j c => (ofBool (B j c) : F)
    let tables := f.decodeTable sheets
    let rows := (tables .load).live ++ (tables .store).live
    let σ := extract (logT := f.logT) cfg f.widths bits rows P
    (∀ j, Represents src image W (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) →
    Protocol.ChunksOneHot f.widths bits →
    Protocol.EntryPc f.widths bits P →
    LaneRowsHold cfg f.widths bits rows P W.lowestAddress →
    (∀ j : Fin (2 ^ f.logT), cycles j.val =
      linkCycleOf cfg (laneRow cfg B f.widths P j) (laneBase rows B f.widths P j)
        (laneParts B f.widths j)) →
    (∀ family, (tables family).Valid) →
    (∀ family, ∀ g < (tables family).census.live,
      ((tables family).row g).baseWord + 1 < 2 ^ logKRam f.widths) →
    (∀ family α x u, TableKeyLinkAt f.logT (tables family) (fun n => (cycles n).key) α x u) →
    (∀ family, ∃ view v,
      ValueReads (tables family) view cycles (scanPairs B f.widths P rows (tables family)) v ∧
      ValueHolds (tables family) view v) →
    (∀ j : Fin (2 ^ f.logT), selector j.val =
      (laneRow cfg B f.widths P j).crossesWord cfg ((laneParts B f.widths j).pos.toNat % 8)) →
    CoverageHolds F128 f.logT selector [(tables .load).records, (tables .store).records] →
    (∀ p, classCount src states (.straddleLoad p) ≤
      f.header.records.liveCount (.straddleLoad p)) ∧
    (∀ p, classCount src states (.straddleStore p) ≤
      f.header.records.liveCount (.straddleStore p)) := by
  intro cfg B bits tables rows σ reps chunks entry laneRows decoded valid inside key values
    control coverage
  have embed : ∀ j c, bits j c = ofBool (B j c) := fun _ _ => rfl
  have hot := hot_of_embed B f.widths embed chunks
  have ramExp : logKRam f.widths ≤ 61 := by
    have := admitted.dims.ram.2
    omega
  obtain ⟨⟨straddling, _, C, ec, deltas, _⟩, checked⟩ :=
    straddleRecordsHold_of_liveTables B f.widths P rows cfg admitted.encoded admitted.lists
      ramExp hot cycles decoded bits embed tables rfl valid inside key values selector control coverage
  obtain ⟨D, ed, lanes⟩ := laneRows
  cases embedded_unique embed ec
  cases embedded_unique embed ed
  have ordinary : cfg.ap = false := Piop.Router.Slots.Routing.no_expansion _ scope
  have first : Protocol.EntryPc f.widths (boolTable B) P := by
    have mapped : bits = mapTable bitHom (boolTable B) := Protocol.Tables.embed_eq_mapTable B
    intro i
    apply Run.Sound.bitHom_injective (F := F)
    rw [← Protocol.Tables.pc_map, ← mapped, Protocol.Tables.map_wordBit, entry]
  have last : ∃ k, P.finalRow = some k ∧ P.valid k = true := by
    obtain ⟨k, _, pc, _, stored⟩ := admitted.rows _ _ run.halts.2.2
    exact ⟨k, BinaryJoltQed.Run.finalRow_of_pc admitted.pcRange pc, stored.valid⟩
  have back : Run.boolOf bits = B := Run.Sound.boolOf_embed (F := F) B
  have bound (family : Family) (h : Fin family.flagCount) :
      classCount src states (classType family h) ≤ (tables family).census.count h := by
    have step (j : Fin n) (hit : straddleClassOf src (states j.castSucc) =
        some (classType family h)) :
        let state := stateAt B f.widths P rows cfg j.val
        ∃ i, src state.pc = some i ∧ crossingPair W state i = some (family.pair h) ∧
          cfg.zicclsm = true := by
      intro state
      have rep : Represents src image W state (states j.castSucc) := by
        have atStep := reps j.castSucc
        change Represents src image W (stateAt (Run.boolOf bits) f.widths P rows cfg j.val)
          (states j.castSucc) at atStep
        rw [back] at atStep
        exact atStep
      obtain ⟨pc, i, hp, _, hi, _, _, access⟩ := run.fetches j
      have eq : state.pc = pc := Option.some.inj (rep.pc.symm.trans hp)
      subst pc
      obtain ⟨pair, on⟩ := representedCrossing rep hi access hit
      exact ⟨i, hi, pair, flag.symm.trans on⟩
    rw [crossingCountOf (Option.isSome_of_eq_some (classType_straddlePair family h))]
    by_cases enabled : cfg.zicclsm = true
    · apply countCoveredClass (tables family) h
      intro j hj
      obtain ⟨i, fetched, pair, _⟩ := step j (Finset.mem_filter.mp hj).2
      let t : Fin (2 ^ f.logT) := ⟨j.val, j.isLt.trans_le hn⟩
      obtain ⟨instr, fetch, lower, _⟩ := (replayFetch (w := W) admitted hot lanes t).2
      rw [← replayPc cfg rows first _ t.isLt.le] at fetch lower
      have eq : instr = i := Option.some.inj (fetch.symm.trans fetched)
      subst instr
      have ob := replayObligations (w := W) admitted ordinary hot last lanes straddling deltas t
      obtain ⟨r, mem, matchPair⟩ := recordOfPair (cfg := cfg) (w := W)
        ⟨enabled, ordinary⟩ (flag.trans enabled) lower ob
        ((Lane.holds_witness_iff _).mp (lanes t)) (checked t) pair
      exact rankOfRecord tables rfl mem family h matchPair
    · have empty : (Finset.univ.filter fun j : Fin n =>
          straddleClassOf src (states j.castSucc) = some (classType family h)) = ∅ := by
        apply Finset.filter_eq_empty_iff.mpr
        intro j _ hit
        obtain ⟨_, _, _, on⟩ := step j hit
        exact enabled on
      rw [empty, Finset.card_empty]
      exact Nat.zero_le _
  constructor
  · intro p
    exact bound .load (p.cast (by decide))
  · intro p
    exact bound .store (p.cast (by decide))

end BinaryJoltQed.Constraints.Run.Epoch1
