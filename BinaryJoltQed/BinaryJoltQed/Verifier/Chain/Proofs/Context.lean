import BinaryJoltQed.Verifier.Chain.Defs.Context

/-!
# Agreement across batch boundaries

The prefix proof uses the read and bytecode terminal theorems for the values that later batches need.
It applies to arbitrary challenge lists, including the challenges of a successful duplex run.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

variable {m : Decode.Body a} {t : Trace a} {cs : Cuts} {n : Nat}

theorem public_agrees (t : Trace a) : (ctxOf t).PublicAgrees a :=
  ⟨rfl, rfl, rfl, HEq.rfl, HEq.rfl, rfl⟩

theorem list_get {k : Nat} (v : Vector F128 k) : List.ofFn v.get = v.toList := by
  apply List.ext_getElem (by simp)
  intro i hi hj
  rw [List.getElem_ofFn, Vector.getElem_toList]
  rfl

private theorem parts {p q : Nat} (v : Vector F128 (p + q)) :
    List.ofFn (Memory.Read.addressPart v).get ++ List.ofFn (Memory.Read.cyclePart v).get =
      v.toList := by
  rw [list_get, list_get, Memory.Read.addressPart_append]

private theorem bitPoint (t : Trace a) :
    List.ofFn (ctxOf t).p = (Vector.ofFn fun j : Fin 6 => t.slots.1.rounds[j.val]).toList := by
  rw [Vector.toList_ofFn]
  apply congrArg List.ofFn
  funext j
  simp only [EvalContext.p, EvalContext.slice, EvalContext.coord, Nat.zero_add,
    show j.val < 17 by omega, ↓reduceDIte]
  rfl

private theorem reduction (t : Trace a) : Reduce.Cycles.Agrees (ctxOf t) a t.reduce.1 := by
  refine ⟨public_agrees t, rfl, ?_, ?_, ?_, list_get _⟩
  · ext i hi
    interval_cases i <;> rfl
  · ext i hi
    interval_cases i <;> rfl
  · intro k
    change t.reduce.1.μ.toArray.getD k.val 0 = _
    simp [Array.getD_eq_getD_getElem?, k.isLt]

/-- The verifier recovers the agreements of every stage from the replay up to its input. -/
theorem ctxOf_agrees (h : Prefix m t n cs) : Agrees m t n := by
  have hp := public_agrees t
  have ho : SpartanOuter.Agrees (ctxOf t) a t.outer.1 :=
    ⟨hp, rfl, list_get _, parts _⟩
  have hSlots (hn : 1 < n) : t.outer.2.outerPoint = t.outer.1.rounds :=
    (SpartanOuter.run_replay (h.outer (by omega))).2.2
  have hx (hn : 2 < n) : t.slots.2.x = t.slots.1.rounds :=
    (Router.Slots.run_replay (h.slots (by omega))).2.2
  have hc (hn : 3 < n) : t.cycles.2.x = t.slots.1.rounds ∧
      t.cycles.2.r₃ = t.cycles.1.rounds := by
    obtain ⟨_, _, x, r⟩ := Router.Cycles.run_replay (h.cycles (by omega))
    exact ⟨x.trans (hx (by omega)), r⟩
  have hr (hn : 3 < n) : Memory.Read.InputAgrees a (ctxOf t)
      (.fromRouter t.cycles.2 t.outer.2.vectors) ∧ Memory.Read.Agrees (ctxOf t) a t.read.1 := by
    refine ⟨?_, ⟨hp, rfl, list_get _, rfl, rfl, rfl, rfl, parts _⟩⟩
    unfold Memory.Read.InputAgrees Memory.Read.In.fromRouter
    rw [(hc hn).1, (hc hn).2]
    exact ⟨bitPoint t, list_get _⟩
  have hv (hn : 4 < n) : Memory.Value.InputAgrees (ctxOf t) (.fromRead t.read.2) := by
    have r := hr (by omega)
    have runR := h.read (by omega)
    have carried := (Memory.Read.run_sound a _ _ _ r.1 r.2 runR).2.2.2.2.2
    obtain ⟨_, _, _, p, addr, cycle, _⟩ := Memory.Read.run_replay runR
    refine ⟨?_, r.1.1.trans (congrArg Vector.toList p.symm), ?_, carried.1, carried.2⟩
    · exact (list_get _).trans (congrArg Vector.toList addr.symm)
    · exact (list_get _).trans (congrArg Vector.toList cycle.symm)
  have hb (hn : 5 < n) : Memory.Bytecode.InputAgrees a (ctxOf t)
      (.fromUpstream t.cycles.2 t.read.2 t.value.2) ∧
      Memory.Bytecode.Agrees (ctxOf t) a t.bytecode.1 := by
    have c := hc (by omega)
    exact ⟨⟨(list_get _).trans (congrArg Vector.toList c.1.symm), (hv (by omega)).aRam,
      (list_get _).trans (congrArg Vector.toList c.2.symm)⟩, hp, rfl, fun _ _ => rfl, list_get _⟩
  refine ⟨fun _ => ⟨trivial, ho⟩, ?_, ?_, hr, fun hn => ⟨hv hn, hp, rfl, rfl, list_get _⟩, hb, ?_⟩
  · intro hn
    exact ⟨ho.point.trans (congrArg Vector.toList (hSlots hn).symm),
      hp, rfl, rfl, rfl, list_get _⟩
  · intro hn
    refine ⟨?_, hp, rfl, list_get _⟩
    unfold Router.Cycles.InputAgrees cyclesIn
    rw [hx hn, hSlots (by omega)]
    exact ⟨list_get _, list_get _⟩
  · intro hn
    have b := hb (by omega)
    have runB := h.bytecode (by omega)
    have carried := (Memory.Bytecode.run_sound a _ _ _ b.1 b.2 runB).2.2.2.2.2
    obtain ⟨_, _, _, _, addr, _⟩ := Memory.Bytecode.run_replay runB
    have v := (Memory.Value.run_replay (h.value (by omega))).2
    refine ⟨⟨b.1.x, b.1.r₃, (hv (by omega)).r₄, ?_, b.1.aRam,
      (list_get _).trans (congrArg Vector.toList addr.symm), carried.folds⟩, reduction t⟩
    change _ = t.value.2.r₅.toList
    rw [v]
    exact list_get _

/-- Every completed stage satisfies its catalogue equations at the shared context. -/
theorem run_sound_prefix (h : Prefix m t n cs) : Sound m t n cs := by
  have g := ctxOf_agrees h
  constructor
  · intro hn
    exact SpartanOuter.run_sound a _ _ _ (g.outer hn).1 (g.outer hn).2 (h.outer hn)
  · intro hn
    exact Router.Slots.run_sound a _ _ _ (g.slots hn).1 (g.slots hn).2 (h.slots hn)
  · intro hn
    exact Router.Cycles.run_sound a _ _ _ (g.cycles hn).1 (g.cycles hn).2 (h.cycles hn)
  · intro hn
    exact Memory.Read.run_sound a _ _ _ (g.read hn).1 (g.read hn).2 (h.read hn)
  · intro hn
    exact Memory.Value.run_sound a _ _ _ (g.value hn).1 (g.value hn).2 (h.value hn)
  · intro hn
    exact Memory.Bytecode.run_sound a _ _ _ (g.bytecode hn).1 (g.bytecode hn).2 (h.bytecode hn)
  · intro hn
    exact Reduce.Cycles.run_sound a _ _ _ (g.reduce hn).1 (g.reduce hn).2 (h.reduce hn)

/-- An accepting stage program splits into seven consecutive replays. -/
theorem prefix_of_run {start rest : List F128}
    (h : (run a m).runReplay start = .ok (t, rest)) :
    ∃ cuts : Cuts, cuts.start = start ∧ cuts.reduce = rest ∧ Prefix m t 7 cuts := by
  unfold run at h
  obtain ⟨x0, cs0, h0, h⟩ := runReplay_bind_ok h
  obtain ⟨x1, cs1, h1, h⟩ := runReplay_bind_ok h
  obtain ⟨x2, cs2, h2, h⟩ := runReplay_bind_ok h
  obtain ⟨x3, cs3, h3, h⟩ := runReplay_bind_ok h
  obtain ⟨x4, cs4, h4, h⟩ := runReplay_bind_ok h
  obtain ⟨x5, cs5, h5, h⟩ := runReplay_bind_ok h
  obtain ⟨x6, cs6, h6, h⟩ := runReplay_bind_ok h
  change Except.ok (ε := Failure StageError) (Trace.mk x0 x1 x2 x3 x4 x5 x6, cs6) = Except.ok (t, rest) at h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h)
  exact ⟨⟨start, cs0, cs1, cs2, cs3, cs4, cs5, cs6⟩, rfl, rfl,
    fun _ => h0, fun _ => h1, fun _ => h2, fun _ => h3, fun _ => h4, fun _ => h5, fun _ => h6⟩

/-- The duplex challenges yield all seven stage conclusions, with no unused challenge. -/
theorem run_sound {start stop : Duplex} {draws : Array F128}
    (h : (run a m).runDuplex start = .ok (t, stop, draws)) :
    ∃ cuts : Cuts, cuts.start = draws.toList ∧ cuts.reduce = [] ∧ Prefix m t 7 cuts ∧ Sound m t 7 cuts := by
  obtain ⟨cuts, hs, he, hp⟩ := prefix_of_run (FS.runReplay_of_runDuplex _ [] h)
  exact ⟨cuts, hs.trans (List.append_nil _), he, hp, run_sound_prefix hp⟩

/-- The external image claim uses the public image at the actual RAM and bit points. -/
theorem image_input (h : Prefix m t n cs) (hn : 4 < n)
    (B : Fin (2 ^ a.logT) → Fin 256 → F128) :
    Exec.specOpening (VirtualPolynomial.table (ctxOf t) B .ramInitialImage)
        (Array.ofFn (ctxOf t).aRam ++ Array.ofFn (ctxOf t).p) =
      some (Memory.Value.resolve a (.fromRead t.read.2) ⟨.virtual .ramInitialImage, .imageInitEval⟩) :=
  Memory.Value.image_opening a _ _ ((ctxOf_agrees h).value hn).1 (public_agrees t) B

end BinaryJoltQed.Verifier.Chain
