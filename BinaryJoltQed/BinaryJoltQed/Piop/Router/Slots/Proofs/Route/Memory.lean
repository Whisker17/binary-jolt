import BinaryJoltQed.Piop.Router.Slots.Proofs.Route.Core

/-!
# Memory forms and configured source words

The Memory router computes the load result and store increment from the configured sources,
including the extra word for crossing loads.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

/-- Memory word two is available only for occupied crossing loads. -/
private def available (inc : Bool) : Source → Bool
  | .RamReadValue | .RdPreValue => true
  | .Inc => inc
  | _ => false

/-- Every wire fits one word and its source is available at this position. -/
private def usable (inc : Bool) (f : Form) : Bool :=
  formWF f && f.all fun t => available inc t.source

/-- The configured form tables read Inc only at positions skipped without StraddleLoad. -/
private theorem table_check (cfg : Configuration) (k : AccessKind) (pos : ℕ) (hp : pos < 8) :
    usable (Routes.Configured.skipsLoad cfg k pos) ((loadFormForTable cfg k).getD pos []) = true ∧
    usable (Routes.Configured.skipsLoad cfg k pos) ((storeFormForTable cfg k).getD pos []) = true := by
  suffices ∀ i : Fin 8,
      usable (Routes.Configured.skipsLoad cfg k i) ((loadFormForTable cfg k).getD i []) = true ∧
      usable (Routes.Configured.skipsLoad cfg k i) ((storeFormForTable cfg k).getD i []) = true from
    this ⟨pos, hp⟩
  unfold Routes.Configured.skipsLoad loadFormForTable storeFormForTable
  cases cfg.zicclsm <;> cases k <;> decide +kernel

/-- All Memory words lie below source 192, including the optional increment. -/
private theorem memory_form_block (cfg : Configuration) (ctx : Context) (base h : ℕ)
    (f : Form) (wf : formWF f = true) :
    Block 192 h (Routes.Configured.form cfg ctx .memory base h .NOOP f) := by
  refine blocks fun w hw e he => ?_
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp he
  refine ⟨?_, rfl⟩
  have hb := (formWires_lt wf hw).2
  change x < 192
  simp only [Routes.Configured.sources] at hx
  split at hx
  · rename_i n hn
    have hn' : n ≤ 2 := by
      generalize w.source = s at hn
      cases hz : cfg.zicclsm <;> cases s <;>
        simp [Routes.Configured.routerWord, routerWord, hz] at hn <;> omega
    split at hx
    · simp at hx
    · simp only [List.mem_singleton] at hx
      omega
  · simp at hx

/-- The two forms of an access share one packed selector. -/
private def forms (cfg : Configuration) (ctx : Context) (k : AccessKind) (pos : ℕ) : List Entry :=
  let h := pos + 8 * cfg.accessKinds.idxOf k
  Routes.Configured.form cfg ctx .memory rdResidual h .NOOP ((loadFormForTable cfg k).getD pos []) ++
    Routes.Configured.form cfg ctx .memory ramResidual h .NOOP ((storeFormForTable cfg k).getD pos [])

/-- A block belongs either to the base builder or to the crossing-load supplement. -/
private def part (cfg : Configuration) (ctx : Context) (extra : Bool) (k : AccessKind)
    (pos : ℕ) : List Entry :=
  if Routes.Configured.skipsLoad cfg k pos then
    if extra then forms cfg ctx k pos else []
  else if extra then [] else forms cfg ctx k pos

/-- The Memory entries for one of the two disjoint sets of positions. -/
private def entries (cfg : Configuration) (ctx : Context) (extra : Bool) : List Entry :=
  cfg.accessKinds.flatMap fun k => (List.range 8).flatMap (part cfg ctx extra k)

/-- Every included entry carries the packed kind and position. -/
private theorem part_block (cfg : Configuration) (ctx : Context) (extra : Bool) (k : AccessKind)
    (pos : ℕ) (hp : pos < 8) :
    Block 192 (pos + 8 * cfg.accessKinds.idxOf k) (part cfg ctx extra k pos) := by
  obtain ⟨hl, hs⟩ := table_check cfg k pos hp
  simp only [usable, Bool.and_eq_true] at hl hs
  have good : Block 192 (pos + 8 * cfg.accessKinds.idxOf k) (forms cfg ctx k pos) :=
    Block.append (memory_form_block _ _ _ _ _ hl.1)
      (memory_form_block _ _ _ _ _ hs.1)
  unfold part
  split_ifs <;> first | exact good | simp [Block]

/-- Both parts fit the fields of the entry code. -/
private theorem fits_entries (cfg : Configuration) (ctx : Context) (extra : Bool) :
    Fits (entries cfg ctx extra) := by
  intro e he
  obtain ⟨k, _, he⟩ := List.mem_flatMap.mp he
  obtain ⟨pos, hp, he⟩ := List.mem_flatMap.mp he
  have hp' := List.mem_range.mp hp
  obtain ⟨hs, hsel⟩ := part_block cfg ctx extra k pos hp' e he
  have : cfg.accessKinds.idxOf k ≤ 14 := List.idxOf_le_length.trans cfg.accessKinds_length_le
  constructor <;> omega

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool)

/-- Resolve a usable wire to the indicated bit of the configured lane source. -/
private theorem memory_bit (low : BitVec 64) (s : Source) (bit : ℕ) (hb : bit < 64)
    (ok : available (cfg.zicclsm && occupied) s = true) :
    ((Routes.Configured.sources cfg ⟨widths, low.toNat⟩ .memory .NOOP s bit).map
      (readSource B widths pub j records cfg occupied .memory)).sum =
      ofBool ((configuredSources B widths pub j records cfg low s).getLsbD bit) := by
  have h0 : bit < 2 ^ Constraints.Run.sourceBits cfg.zicclsm .memory := by
    cases cfg.zicclsm <;> simp [Constraints.Run.sourceBits] <;> omega
  have h1 : 64 + bit < 2 ^ Constraints.Run.sourceBits cfg.zicclsm .memory := by
    cases cfg.zicclsm <;> simp [Constraints.Run.sourceBits] <;> omega
  cases s <;> simp [available] at ok
  · obtain ⟨hz, ho⟩ := ok
    have h2 : 128 + bit < 256 := by omega
    simp only [Routes.Configured.sources, Routes.Configured.routerWord, hz, ↓reduceIte,
      reduceCtorEq, false_and, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
      readSource, natExt, Constraints.Run.sourceBits, Nat.reduceMul, Nat.reducePow, h2, ↓reduceDIte,
      Constraints.Run.source, show (128 + bit) / 64 = 2 by omega, ho, show (128 + bit) % 64 = bit by omega,
      configuredSources, Sources.fromParts, laneParts, getLsbD_boolWord' _ _ hb]
    simp [Tables.incTable, column_boolTable]
  · simp only [Routes.Configured.sources, Routes.Configured.routerWord, routerWord, reduceCtorEq,
      false_and, ↓reduceIte, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
      readSource, natExt, Nat.mul_zero, zero_add, h0, ↓reduceDIte, Constraints.Run.source,
      Nat.div_eq_of_lt hb, Nat.mod_eq_of_lt hb, configuredSources, Sources.fromParts,
      Constraints.Run.laneBase, ofBool_getLsbD_wordOf' _ _ hb]
  · simp only [Routes.Configured.sources, Routes.Configured.routerWord, routerWord, reduceCtorEq,
      false_and, ↓reduceIte, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
      readSource, natExt, Nat.mul_one, h1, ↓reduceDIte, Constraints.Run.source,
      show (64 + bit) / 64 = 1 by omega, show (64 + bit) % 64 = bit by omega,
      configuredSources, Sources.fromParts, Constraints.Run.laneBase, laneBase,
      ofBool_getLsbD_wordOf' _ _ hb]

/-- Evaluating the wires of one form agrees with its placed word. -/
private theorem memory_form (low : BitVec 64) (base h c : ℕ) {f : Form} {skip : Bool}
    (ok : usable skip f = true) (live : skip = true → (cfg.zicclsm && occupied) = true) :
    columnSum (readSource B widths pub j records cfg occupied .memory) c
        (Routes.Configured.form cfg ⟨widths, low.toNat⟩ .memory base h .NOOP f) =
      bitAt base (f.eval (configuredSources B widths pub j records cfg low)) c := by
  simp only [usable, Bool.and_eq_true] at ok
  let s := configuredSources B widths pub j records cfg low
  trans ((formWires f).map fun w => if base + w.out = c then
    (ofBool ((s w.source).getLsbD w.bit) : ZMod 2) else 0).sum
  · unfold Routes.Configured.form columnSum
    rw [List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun w hw => ?_)
    have ha : available (cfg.zicclsm && occupied) w.source = true := by
      obtain ⟨t, ht, htw⟩ := mem_formWires.mp hw
      obtain ⟨i, hi, rfl⟩ := mem_termWires.mp htw
      have hs := List.all_eq_true.mp ok.2 t ht
      change available (cfg.zicclsm && occupied) t.source = true
      generalize t.source = src at hs ⊢
      cases src <;> first | exact hs | exact live hs
    have he := memory_bit B widths pub j records cfg occupied low w.source w.bit
      (formWires_lt ok.1 hw).2 ha
    by_cases hc : base + w.out = c
    · simpa only [Function.comp_def, Routes.Configured.wire, List.map_map, hc, ↓reduceIte] using he
    · simp [Function.comp_def, Routes.Configured.wire, hc]
  · unfold bitAt
    split
    · rename_i hc
      rw [ofBool_getLsbD_form_eval _ f (c - base) (by omega)]
      refine congrArg List.sum (List.map_congr_left fun w _ => ?_)
      exact if_congr (by omega) rfl rfl
    · rename_i hc
      refine List.sum_eq_zero fun x hx => ?_
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hx
      have := (formWires_lt ok.1 hw).1
      simp only [show base + w.out ≠ c by omega, ↓reduceIte]

variable {k : Fin (2 ^ logKBytecode widths)}
  (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
    Tables.fetch widths (boolTable B) f j = f k)
  {row : BytecodeRow} (hs : Constraints.Run.StoresRow cfg pub k row)
  (hot₀ : Tables.OneHot (B j) (Layout.posChunkStart 0) 3)

include hf hs hot₀ in
/-- The packed selector reads the configured kind digit and the low position. -/
private theorem memory_selector {pos i : Nat} (hpos : pos < 8) (hi : i < 16) :
    selAt widths (boolTable B) pub .memory j (pos + 8 * i) =
      if pos = posDigit B j 0 ∧ row.variant.bind (Protocol.Configured.accessDigit cfg) = some i then 1 else 0 := by
  have hlt : pos + 8 * i < 2 ^ LaneRouter.selectBits .memory := by
    simp only [LaneRouter.selectBits]; omega
  rw [selAt, natExt, dite_eq_left_of_eq_true (eq_true hlt)]
  have hp₀ : ∀ w : Fin (2 ^ 3), Tables.posTable (boolTable B) 0 w j =
      if w.val = posDigit B j 0 then 1 else 0 :=
    posTable_oneHot (R := ZMod 2) B j 0 hot₀
  simp only [Tables.select, hp₀, Tables.accessKind, hf, hs.accessKind,
    Tables.slice, Nat.reducePow, Nat.div_one]
  have e₀ : (pos + 8 * i) % 8 = pos := by omega
  have e₁ : (pos + 8 * i) / 8 % 16 = i := by omega
  simp only [e₀, e₁]
  by_cases a₀ : pos = posDigit B j 0 <;>
    by_cases hD : row.variant.bind (Protocol.Configured.accessDigit cfg) = some i <;>
    simp [Tables.ofBool, a₀, hD]

include hf hs hot₀ in
/-- Each part contributes only the forms at the selected access kind and byte position. -/
private theorem selected_part (ctx : Context) (extra : Bool) (f : ℕ → ZMod 2) (c : ℕ)
    {v : Variant} (hv : row.variant = some v)
    (mem : ∀ a, (v.lineFor cfg).access.bind (·.kind) = some a → a ∈ cfg.accessKinds) :
    weighted f (selAt widths (boolTable B) pub .memory j) c (entries cfg ctx extra) =
      (((v.lineFor cfg).access.bind (·.kind)).map fun a =>
        columnSum f c (part cfg ctx extra a (posDigit B j 0))).getD 0 := by
  let value := fun a pos => columnSum f c (part cfg ctx extra a pos)
  have step (a : AccessKind) :
      weighted f (selAt widths (boolTable B) pub .memory j) c
          ((List.range 8).flatMap (part cfg ctx extra a)) =
        if row.variant.bind (Protocol.Configured.accessDigit cfg) = some (cfg.accessKinds.idxOf a)
        then value a (posDigit B j 0) else 0 := by
    have lt : cfg.accessKinds.idxOf a < 16 :=
      List.idxOf_le_length.trans_lt (lt_of_le_of_lt cfg.accessKinds_length_le (by decide))
    rw [weighted_flatMap]
    rw [List.map_congr_left fun pos hp => by
      rw [weighted_block _ _ _ (pos + 8 * cfg.accessKinds.idxOf a) _
        (fun e he => (part_block cfg ctx extra a pos (List.mem_range.mp hp) e he).2),
        memory_selector B widths pub j cfg hf hs hot₀ (List.mem_range.mp hp) lt]]
    exact sum_range_and_indicator _ _ (value a) (posDigit_lt B j 0)
  rw [entries, weighted_flatMap]
  simp only [step, hv, Option.bind_some, Protocol.Configured.accessDigit]
  cases ha : (v.lineFor cfg).access.bind (·.kind) with
  | none => simp
  | some a =>
    have hm := mem a ha
    simp only [Configuration.accessSelector, Option.bind_some, hm, ↓reduceIte, Option.some.injEq,
      Option.map_some, Option.getD_some]
    refine (congrArg List.sum (List.map_congr_left fun b _ => ?_)).trans
      (sum_list_indicator (fun b => value b (posDigit B j 0)) a cfg.accessKinds_nodup hm)
    simp [List.idxOf_inj hm, eq_comm]

/-- The configured variant's access digit belongs to the configured catalogue. -/
private theorem member (hap : cfg.ap = false) (v : Variant) (a : AccessKind)
    (ha : (v.lineFor cfg).access.bind (·.kind) = some a) : a ∈ cfg.accessKinds := by
  rw [Variant.lineFor_eq_withFlags cfg, hap] at ha
  rw [Configuration.mem_accessKinds_iff]
  generalize cfg.zicclsm = z at ha ⊢
  cases z
  · cases v <;> simp [Configuration.withFlags, Configuration.ap_eq, Variant.lineFor, Variant.line] at ha <;>
      subst a <;> decide
  · exact fun _ => rfl

/-- Omitted positions of the selected access are crossing loads, never stores. -/
private theorem skipped (hap : cfg.ap = false) (v : Variant) (a : AccessKind)
    (ha : (v.lineFor cfg).access.bind (·.kind) = some a) (pos : ℕ)
    (skip : Routes.Configured.skipsLoad cfg a pos = true) :
    cfg.zicclsm = true ∧
      (match v.line.access with
      | some access => cfg.zicclsm && straddles access.width pos
      | none => false) = true ∧ Routes.isStore v = false := by
  simp only [Routes.Configured.skipsLoad, Bool.and_eq_true, Bool.not_eq_true'] at skip
  obtain ⟨⟨hz, hs⟩, hc⟩ := skip
  rw [Variant.lineFor_eq_withFlags cfg, hap, hz] at ha
  refine ⟨hz, ?_⟩
  rw [hz]
  cases v <;> simp [Configuration.withFlags, Configuration.ap_eq, Variant.lineFor, Variant.line] at ha <;>
    subst a <;> first | exact ⟨hc, rfl⟩ | contradiction

/-- The route list contains precisely the base part and, when occupied, its supplement. -/
private theorem memory_dense (low : BitVec 64) (c : Fin 448) :
    let ctx : Context := ⟨widths, low.toNat⟩
    let f := readSource B widths pub j records cfg occupied .memory
    let g := selAt widths (boolTable B) pub .memory j
    contribution B widths pub j records cfg occupied low c .memory =
      weighted f g c.val (entries cfg ctx false) +
        if occupied then weighted f g c.val (entries cfg ctx true) else 0 := by
  intro ctx f g
  have he : Routes.Configured.memoryToggles cfg ctx = entries cfg ctx false := rfl
  have hx : crossingLoadToggles cfg ctx = entries cfg ctx true := rfl
  let L := entries cfg ctx false ++ if occupied then entries cfg ctx true else []
  have fits : Fits L := by
    intro e hm
    rcases List.mem_append.mp hm with hm | hm
    · exact fits_entries _ _ _ e hm
    · split at hm
      · exact fits_entries _ _ _ e hm
      · simp at hm
  have hL : routeEntries cfg ctx occupied .memory =
      cancelPairs (L.mergeSort fun a b => a.code ≤ b.code) := by
    unfold L
    cases occupied <;> simp [routeEntries, Routes.Configured.canonical,
      Routes.Configured.laneToggles, he, hx]
  trans weighted f g c.val L
  · unfold contribution
    simp only [canonicalRoutes]
    rw [show ({widths := widths, lowestAddress := low.toNat} : Context) = ctx from rfl, hL]
    exact dense _ _ c _ fits
  · unfold L weighted
    split <;> simp



/-- A selected position uses the base block or the supplement, exactly once. -/
private theorem merge (ctx : Context) (c : ℕ) (f : ℕ → ZMod 2) (a : AccessKind) (pos : ℕ)
    (live : Routes.Configured.skipsLoad cfg a pos = true → (cfg.zicclsm && occupied) = true) :
    columnSum f c (part cfg ctx false a pos) +
        (if occupied then columnSum f c (part cfg ctx true a pos) else 0) =
        columnSum f c (forms cfg ctx a pos) := by
  cases hh : Routes.Configured.skipsLoad cfg a pos with
  | false => simp [part, hh, columnSum]
  | true =>
    have ho := live hh
    simp only [Bool.and_eq_true] at ho
    rw [ite_eq_left ho.2]
    simp [part, hh, columnSum]

/-- A row and the store-binding wires use the same store flag. -/
private theorem store_flag (r : BytecodeRow) (v : Variant) (hl : r.variant = some v) :
    stores r = Routes.isStore v := by
  unfold stores
  rw [hl]
  cases v <;> rfl

include hf hs hot₀ in
/-- A selected access reads both configured forms, including the third word when required. -/
theorem memory_columns (hap : cfg.ap = false) (low : BitVec 64) (c : Fin 448)
    {v : Variant} (hv : row.variant = some v)
    (hl : (Constraints.Run.laneRow cfg B widths pub j).variant = some v)
    (admitLoads : Constraints.Run.CrossingLoadsAdmitted cfg occupied B widths pub) :
    contribution B widths pub j records cfg occupied low c .memory =
      bitAt 256 (loadOutput cfg v (configuredSources B widths pub j records cfg low)) c.val +
      bitAt 320 (storeInc cfg v (configuredSources B widths pub j records cfg low)) c.val := by
  let pos := posDigit B j 0
  have hp := posDigit_lt B j 0
  have he : (laneParts B widths j).pos.toNat % 8 = pos := by
    rw [laneParts_pos_toNat]
    unfold pos
    omega
  have hpos : (configuredSources B widths pub j records cfg low .Pos).toNat % 8 = pos := by
    simp only [configuredSources, Sources.fromParts, BitVec.zeroExtend_eq_setWidth,
      BitVec.toNat_setWidth]
    rw [Nat.mod_eq_of_lt (by have := laneParts_pos_lt B widths j; omega :
      (laneParts B widths j).pos.toNat < 2 ^ 64)]
    exact he
  let ctx : Context := ⟨widths, low.toNat⟩
  let f := readSource B widths pub j records cfg occupied .memory
  have pick (e : Bool) := selected_part B widths pub j cfg hf hs hot₀ ctx e f c.val hv
    (member cfg hap v)
  refine (memory_dense B widths pub j records cfg occupied low c).trans ?_
  change weighted f (selAt widths (boolTable B) pub .memory j) c.val (entries cfg ctx false) +
    (if occupied then weighted f (selAt widths (boolTable B) pub .memory j) c.val
      (entries cfg ctx true) else 0) = _
  rw [pick false, pick true]
  unfold loadOutput storeInc
  rw [hpos]
  cases ha : (v.lineFor cfg).access.bind (·.kind) with
  | none => simp
  | some a =>
    have live : Routes.Configured.skipsLoad cfg a pos = true → (cfg.zicclsm && occupied) = true := by
      intro skip
      obtain ⟨hz, cross, ns⟩ := skipped cfg hap v a ha pos skip
      cases ho : occupied
      · have hc := admitLoads ho j (by
          simp only [Constraints.Run.crossingBit, BytecodeRow.crossesWord, hl, Option.bind_some, he]
          exact cross)
        rw [store_flag _ _ hl, ns] at hc
        contradiction
      · simp [hz]
    obtain ⟨ld, st⟩ := table_check cfg a pos hp
    simp only [Option.map_some, Option.getD_some]
    rw [merge cfg occupied ctx _ f a pos live, forms, column_append,
      memory_form B widths pub j records cfg occupied low _ _ _ ld live,
      memory_form B widths pub j records cfg occupied low _ _ _ st live]
    rfl

end

end BinaryJoltQed.Piop.Router.Slots.Routing
