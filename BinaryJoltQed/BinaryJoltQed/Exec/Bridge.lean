import BinaryJoltQed.Exec.Defs.Input
import BinaryJoltQed.Protocol.Routes
import BinaryJoltQed.Protocol.Catalogue.Semantics

/-!
# The runtime inputs read as the spec's objects

The bridge from the runtime inputs of `Exec/Defs/Input.lean` to the spec, which reads each input
as a spec object. For the readers, `rd64_testBit` says that the word reader is little-endian, and
`bitOf_eq_getLsbD` and `flagOf_eq_getLsbD` read mask and flag bits. The committed rows stand for
the table `B` of `Committed.toBits`: `Committed.bit_eq_byte` puts column `y` of cycle `j` at bit
`y % 8` of byte `32 j + y / 8` (Rust's `BitsRow` layout), and `Committed.column_toBits` says
that the guarded read is `Tables.column`. The public rows are `PublicData.toRows` under
`PublicData.Sized`, with one lemma per selector field saying that the mask read `bitOf` is the
spec's indicator. The chunk widths are `Widths.toChunkWidths`, a bijection with
`Layout.ChunkWidths`. `Inputs.Represents inp ctx` relates the runtime inputs to an `EvalContext`,
and `RoutesAre` is the route premise, which `Inputs.Represents.routesAre` discharges with the
canonical routes of the input's own layout. Finally `BooleanTable.extension` and `specOpening`
are the values an opening claims, which every executable opening function is specified against,
with `BooleanTable.extension_ofOne` (a one-part table extends by `mleAt`) and
`BooleanTable.extension_ofTwo` (a two-part table extends part by part).
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout

/-! ## Readers -/

section Readers

theorem uget_eq (a : ByteArray) (i : USize) (h : i.toNat < a.size) : a.uget i h = a[i.toNat]! := by
  cases a
  simp [ByteArray.uget, getElem!_pos, h, ByteArray.getElem_eq_getElem_data]

theorem testBit_toUInt64_shl (x : UInt8) (s : UInt64) (hs : s.toNat ≤ 56) (n : Nat) :
    ((x.toUInt64 <<< s).toNat).testBit n =
      (decide (s.toNat ≤ n ∧ n < s.toNat + 8) && x.toNat.testBit (n - s.toNat)) := by
  rw [UInt64.toNat_shiftLeft, Nat.mod_eq_of_lt (by omega : s.toNat < 64), Nat.testBit_mod_two_pow,
    Nat.testBit_shiftLeft,
    UInt8.toNat_toUInt64]
  have hx := x.toNat_lt
  by_cases h1 : s.toNat ≤ n
  · by_cases h2 : n < s.toNat + 8
    · simp [h1, h2]
      omega
    · have : x.toNat.testBit (n - s.toNat) = false :=
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx (Nat.pow_le_pow_right (by decide) (by omega)))
      simp [h1, h2, this]
  · simp [h1]

theorem testBit_toUInt64 (x : UInt8) (n : Nat) :
    (x.toUInt64.toNat).testBit n = (decide (n < 8) && x.toNat.testBit n) := by
  rw [UInt8.toNat_toUInt64]
  by_cases h : n < 8
  · simp [h]
  · have : x.toNat.testBit n = false :=
      Nat.testBit_lt_two_pow
        (Nat.lt_of_lt_of_le x.toNat_lt (Nat.pow_le_pow_right (by decide) (by omega)))
    simp [h, this]

theorem uget_add_ofNat (a : ByteArray) (i : USize) (m : Nat) (hi : i.toNat + m < USize.size)
    (h : (i + USize.ofNat m).toNat < a.size) : a.uget (i + USize.ofNat m) h = a[i.toNat + m]! := by
  rw [uget_eq, USize.toNat_add, USize.toNat_ofNat_of_lt' (by omega), Nat.mod_eq_of_lt hi]

/-- `rd64` is little-endian: bit `l` of byte `k` of the word is bit `l` of byte `i + k`. -/
theorem rd64_testBit (a : ByteArray) (i : USize) (h : i.toNat + 8 ≤ a.size)
    (hi : i.toNat + 8 ≤ USize.size) (k l : Nat) (hk : k < 8) (hl : l < 8) :
    (rd64 a i).toNat.testBit (8 * k + l) = a[i.toNat + k]!.toNat.testBit l := by
  unfold rd64
  rw [dite_eq_left h]
  simp only [uget_add_ofNat a i _ (by omega : i.toNat + 1 < USize.size),
    uget_add_ofNat a i _ (by omega : i.toNat + 2 < USize.size),
    uget_add_ofNat a i _ (by omega : i.toNat + 3 < USize.size),
    uget_add_ofNat a i _ (by omega : i.toNat + 4 < USize.size),
    uget_add_ofNat a i _ (by omega : i.toNat + 5 < USize.size),
    uget_add_ofNat a i _ (by omega : i.toNat + 6 < USize.size),
    uget_add_ofNat a i _ (by omega : i.toNat + 7 < USize.size)]
  have byte (shift : UInt64) (small : shift.toNat ≤ 56) (aligned : shift.toNat % 8 = 0)
      (value : UInt8) :
      (value.toUInt64 <<< shift).toNat.testBit (8 * k + l) =
        (decide (k = shift.toNat / 8) && value.toNat.testBit l) := by
    rw [testBit_toUInt64_shl _ _ small]
    by_cases same : k = shift.toNat / 8
    · rw [show 8 * k + l - shift.toNat = l by omega]
      rw [decide_eq_true (show shift.toNat ≤ 8 * k + l ∧ 8 * k + l < shift.toNat + 8 by omega),
        decide_eq_true same]
    · simp [same, show ¬(shift.toNat ≤ 8 * k + l ∧ 8 * k + l < shift.toNat + 8) by omega]
  have first : 8 * k + l < 8 ↔ k = 0 := by omega
  simp only [UInt64.toNat_or, Nat.testBit_or, uget_eq, testBit_toUInt64, first,
    byte 8 (by decide) (by decide), byte 16 (by decide) (by decide),
    byte 24 (by decide) (by decide), byte 32 (by decide) (by decide),
    byte 40 (by decide) (by decide), byte 48 (by decide) (by decide), byte 56 (by decide) (by decide)]
  interval_cases k <;> simp

/-- The mask read is the spec's bit: bit `q` of a word, for `q < 64`. -/
theorem bitOf_eq_testBit (m : UInt64) (q : Nat) (hq : q < 64) : bitOf m q = m.toNat.testBit q := by
  have h1 : ((m >>> q.toUInt64) &&& 1).toNat = m.toNat / 2 ^ q % 2 := by
    rw [UInt64.toNat_and, UInt64.toNat_shiftRight, UInt64.toNat_one, Nat.and_one_is_mod,
      Nat.shiftRight_eq_div_pow, Nat.toUInt64_eq, UInt64.toNat_ofNat',
      Nat.mod_eq_of_lt (by omega : q < 2 ^ 64),
      Nat.mod_eq_of_lt hq]
  rw [Nat.testBit_eq_decide_div_mod_eq, bitOf]
  apply Bool.eq_iff_iff.mpr
  rw [beq_iff_eq, decide_eq_true_iff, ← UInt64.toNat_inj, h1, UInt64.toNat_one]

theorem bitOf_eq_getLsbD (m : UInt64) (q : Nat) (hq : q < 64) :
    bitOf m q = m.toBitVec.getLsbD q :=
  bitOf_eq_testBit m q hq

theorem flagOf_eq_getLsbD (f : UInt8) (q : Nat) (hq : q < 8) :
    flagOf f q = f.toBitVec.getLsbD q := by
  rw [flagOf, bitOf_eq_testBit _ _ (by omega), UInt8.toNat_toUInt64]
  rfl

end Readers

/-! ## Committed rows -/

section Committed

/-- The committed rows read as the spec's committed table `B` at trace exponent `logT`. -/
def Committed.toBits {R : Type} [CommRing R] (c : Committed) (logT : Nat) :
    Fin (2 ^ logT) → Fin 256 → R :=
  fun j y => ofBool (c.bit j.val y.val)

theorem Committed.bit_of_le (c : Committed) (j y : Nat) (hy : 256 ≤ y) : c.bit j y = false := by
  rw [Committed.bit, ite_eq_right (by omega)]

/-- Rust's `BitsRow` layout: column `y` of cycle `j` is bit `y % 8` of byte `32 j + y / 8`, for a
row inside the array. -/
theorem Committed.bit_eq_byte (c : Committed) (j y : Nat) (hy : y < 256)
    (hj : 32 * j + 32 ≤ c.words.size) (hs : 32 * j + 32 ≤ USize.size) :
    c.bit j y = c.words[32 * j + y / 8]!.toNat.testBit (y % 8) := by
  have hguard : y / 64 < 4 ∧ 32 * j + 8 * (y / 64) + 8 ≤ c.words.size ∧
      32 * j + 8 * (y / 64) + 8 ≤ USize.size := ⟨by omega, by omega, by omega⟩
  have hoff : (USize.ofNat (32 * j + 8 * (y / 64))).toNat = 32 * j + 8 * (y / 64) :=
    USize.toNat_ofNat_of_lt' (by omega)
  have hsplit : y % 64 = 8 * (y % 64 / 8) + y % 8 := by omega
  rw [Committed.bit, ite_eq_left hy, Committed.word, ite_eq_left hguard,
    bitOf_eq_testBit _ _ (Nat.mod_lt _ (by decide)), hsplit,
    rd64_testBit _ _ (by rw [hoff]; omega) (by rw [hoff]; omega) _ _ (by omega) (by omega), hoff,
    show 32 * j + 8 * (y / 64) + y % 64 / 8 = 32 * j + y / 8 by omega]

variable {R : Type} [CommRing R]

/-- The guarded column read is the spec's `Tables.column` of `toBits`, at every column. -/
theorem Committed.column_toBits (c : Committed) (logT : Nat) (j : Fin (2 ^ logT)) (y : Nat) :
    Tables.column (c.toBits logT) j y = (ofBool (c.bit j y) : R) := by
  unfold Tables.column Committed.toBits
  split_ifs with h
  · rfl
  · rw [Committed.bit_of_le c j y (by omega)]
    rfl

end Committed

/-! ## Public rows -/

section Public

/-- Every array of the public rows has its exact length, `2^b` per bytecode field and `2^a` for
the initial RAM, and the I/O mask starts at or before its end (Rust's `validate_io` rejects
`io_mask_start > io_mask_end`, `crates/binary-jolt-verifier/src/public/io.rs::validate_io`). The
decoder establishes this before it builds `Inputs`. -/
def PublicData.Sized (d : PublicData) (a b : Nat) : Prop :=
  d.imm.size = 2 ^ b ∧ d.pcImm.size = 2 ^ b ∧ d.variant.size = 2 ^ b ∧
    d.shiftKind.size = 2 ^ b ∧ d.accessKind.size = 2 ^ b ∧ d.keyKind.size = 2 ^ b ∧
    d.rs1Ra.size = 2 ^ b ∧ d.rs2Ra.size = 2 ^ b ∧ d.rdWa.size = 2 ^ b ∧ d.flags.size = 2 ^ b ∧
    d.initialRam.size = 2 ^ a ∧ d.io.maskStart ≤ d.io.maskEnd

/-- The runtime public rows read as the spec's `PublicRows a b`; out-of-range reads are zero.
Cost: building the record is $O(1)$. Each field read is one array read and a bit test, except
`ioMask k`, two comparisons, and `valIo k`, $O(S+W)$ through `IoMemory.wordAt`. The bridge
statements read these rows; `derivedValue` does not. -/
def PublicData.toRows (d : PublicData) (a b : Nat) : PublicRows a b where
  pcBase := d.pcBase.toBitVec
  imm k := (d.imm.getD k.val 0).toBitVec
  pcImm k := (d.pcImm.getD k.val 0).toBitVec
  variant k q := (d.variant.getD k.val 0).toBitVec.getLsbD q.val
  shiftKind k q := (d.shiftKind.getD k.val 0).toBitVec.getLsbD q.val
  accessKind k q := (d.accessKind.getD k.val 0).toBitVec.getLsbD q.val
  keyKind k q := (d.keyKind.getD k.val 0).toBitVec.getLsbD q.val
  branch k := (d.flags.getD k.val 0).toBitVec.getLsbD 0
  store k := (d.flags.getD k.val 0).toBitVec.getLsbD 1
  rs1Ra k u := (d.rs1Ra.getD k.val 0).toBitVec.getLsbD u.val
  rs2Ra k u := (d.rs2Ra.getD k.val 0).toBitVec.getLsbD u.val
  rdWa k u := (d.rdWa.getD k.val 0).toBitVec.getLsbD u.val
  valid k := (d.flags.getD k.val 0).toBitVec.getLsbD 2
  initialRam k := (d.initialRam.getD k.val 0).toBitVec
  ioMask k := decide (d.io.maskStart ≤ k.val ∧ k.val < d.io.maskEnd)
  valIo k := (d.io.wordAt k.val).toBitVec
  entry := d.entry.toBitVec
  final := d.final.toBitVec

variable (d : PublicData) {a b : Nat} (k : Fin (2 ^ b))

theorem PublicData.variant_toRows (q : Fin (2 ^ 6)) :
    (d.toRows a b).variant k q = bitOf (d.variant.getD k.val 0) q.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le q.isLt (by decide))).symm

theorem PublicData.shiftKind_toRows (q : Fin (2 ^ 3)) :
    (d.toRows a b).shiftKind k q = bitOf (d.shiftKind.getD k.val 0) q.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le q.isLt (by decide))).symm

theorem PublicData.accessKind_toRows (q : Fin (2 ^ 4)) :
    (d.toRows a b).accessKind k q = bitOf (d.accessKind.getD k.val 0) q.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le q.isLt (by decide))).symm

theorem PublicData.keyKind_toRows (q : Fin (2 ^ 3)) :
    (d.toRows a b).keyKind k q = bitOf (d.keyKind.getD k.val 0) q.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le q.isLt (by decide))).symm

theorem PublicData.rs1Ra_toRows (u : Fin (2 ^ 5)) :
    (d.toRows a b).rs1Ra k u = bitOf (d.rs1Ra.getD k.val 0) u.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le u.isLt (by decide))).symm

theorem PublicData.rs2Ra_toRows (u : Fin (2 ^ 5)) :
    (d.toRows a b).rs2Ra k u = bitOf (d.rs2Ra.getD k.val 0) u.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le u.isLt (by decide))).symm

theorem PublicData.rdWa_toRows (u : Fin (2 ^ 5)) :
    (d.toRows a b).rdWa k u = bitOf (d.rdWa.getD k.val 0) u.val :=
  (bitOf_eq_getLsbD _ _ (Nat.lt_of_lt_of_le u.isLt (by decide))).symm

theorem PublicData.branch_toRows : (d.toRows a b).branch k = flagOf (d.flags.getD k.val 0) 0 :=
  (flagOf_eq_getLsbD _ _ (by decide)).symm

theorem PublicData.store_toRows : (d.toRows a b).store k = flagOf (d.flags.getD k.val 0) 1 :=
  (flagOf_eq_getLsbD _ _ (by decide)).symm

theorem PublicData.valid_toRows : (d.toRows a b).valid k = flagOf (d.flags.getD k.val 0) 2 :=
  (flagOf_eq_getLsbD _ _ (by decide)).symm

theorem PublicData.ioMask_toRows (k : Fin (2 ^ a)) :
    (d.toRows a b).ioMask k = decide (d.io.maskStart ≤ k.val ∧ k.val < d.io.maskEnd) :=
  rfl

end Public

/-! ## Chunk widths -/

section Widths

/-- The runtime widths read as the spec's `ChunkWidths`. -/
def Widths.toChunkWidths (w : Widths) : ChunkWidths := ⟨w.ram, w.bytecode⟩

/-- The spec's widths in the runtime representation. -/
def Widths.ofChunkWidths (w : ChunkWidths) : Widths := ⟨w.ram, w.bytecode⟩

@[simp] theorem Widths.toChunkWidths_ofChunkWidths (w : ChunkWidths) :
    (Widths.ofChunkWidths w).toChunkWidths = w := rfl

@[simp] theorem Widths.ofChunkWidths_toChunkWidths (w : Widths) :
    Widths.ofChunkWidths w.toChunkWidths = w := rfl

theorem Widths.toChunkWidths_injective : Function.Injective Widths.toChunkWidths :=
  fun v w h => by rw [← Widths.ofChunkWidths_toChunkWidths v, h, Widths.ofChunkWidths_toChunkWidths]

@[simp] theorem Widths.logKRam_toChunkWidths (w : Widths) :
    Tables.logKRam w.toChunkWidths = w.logKRam := rfl

@[simp] theorem Widths.logKBytecode_toChunkWidths (w : Widths) :
    Tables.logKBytecode w.toChunkWidths = w.logKBytecode := rfl

end Widths

/-! ## Rust's width checks -/

/-- Rust's checks on one list of chunk widths (`Layout::from_widths`,
`crates/binary-jolt-arith/src/layout.rs::from_widths`): the list is nonempty, has at most
`MAX_CHUNKS = 12` entries, and every width is in `1..=MAX_EXECUTION_CHUNK_BITS = 6`
(`layout.rs::MAX_EXECUTION_CHUNK_BITS`, `layout.rs::MAX_CHUNKS`). Rust's other two checks, at most
as many chunks as address bits and widths summing to the exponent, hold here by construction: the
exponent is the sum (`Tables.logKRam`, `Tables.logKBytecode`), and `WidthList.length_le_sum` gives
the first. -/
def WidthList.Checked (ws : List Nat) : Prop :=
  ws ≠ [] ∧ ws.length ≤ 12 ∧ ∀ w ∈ ws, 1 ≤ w ∧ w ≤ 6

instance (ws : List Nat) : Decidable (WidthList.Checked ws) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

/-- With every width at least 1, there are at most as many chunks as address bits. -/
theorem WidthList.length_le_sum : ∀ ws : List Nat, (∀ w ∈ ws, 1 ≤ w) → ws.length ≤ ws.sum
  | [], _ => by simp
  | w :: ws, h => by
    have hw := h w (by simp)
    have := WidthList.length_le_sum ws fun x hx => h x (by simp [hx])
    simp only [List.length_cons, List.sum_cons]
    omega

/-- Rust's per-width checks on both lists, which `Layout.Admissible` (the single-sheet capacity)
does not imply. -/
def WidthsChecked (w : ChunkWidths) : Prop :=
  WidthList.Checked w.bytecode ∧ WidthList.Checked w.ram

instance (w : ChunkWidths) : Decidable (WidthsChecked w) := inferInstanceAs (Decidable (_ ∧ _))

/-- One RAM chunk of 7 bits fits one sheet but fails Rust's width cap. -/
example : Layout.Admissible ⟨[7], [1]⟩ ∧ ¬ WidthsChecked ⟨[7], [1]⟩ := by decide

/-! ## Inputs and the context -/

section Represents

variable {F : Type} [Field F] [CharP F 2]

/-- The runtime inputs stand for the context `ctx`. The decoder establishes the layout and size
facts: Rust's per-width checks (`widthsChecked`, from `Layout::from_widths`,
`crates/binary-jolt-arith/src/layout.rs::from_widths`), the single-sheet capacity
(`admissible`, `Layout.Admissible`) and the exact array lengths. The rest says that the
dimensions, public rows and input RAM agree after the bridges (the input RAM read from the sparse
input words by `Inputs.inputWordAt`), and that every point and every modelled challenge is
equal.

Two parts of `ctx` are left free. Challenge ids outside `ChallengeId.modelled` are
unconstrained, and `ChallengeId.value` reads them as zero. The runtime `μ` has exactly one entry
per certified chunk of `Layout.constraintChunks` (`μ_size`), but `ctx.μ` is a function on all of `ℕ`, so
its values from the chunk count on are unconstrained. The guarded catalogue never reads them:
`DerivedId.value` returns zero for a mirror weight whose chunk is not modelled. The ungated
`ChunkMirrorDerived.value` (`Protocol/Catalogue/Semantics.lean:670-673`) does read them, so a
theorem that uses it past the chunk count gets no value from `Represents`.

The committed table that goes with it is `inp.committed.toBits ctx.logT`. -/
structure Inputs.Represents (inp : Inputs F) (ctx : EvalContext F) : Prop where
  logT : inp.logT = ctx.logT
  widths : inp.widths.toChunkWidths = ctx.widths
  widthsChecked : WidthsChecked ctx.widths
  admissible : Layout.Admissible ctx.widths
  lowestAddress : inp.lowestAddress.toBitVec = ctx.lowestAddress
  committed_size : inp.committed.words.size = 32 * 2 ^ ctx.logT
  committed_lt : 32 * 2 ^ ctx.logT < USize.size
  sized : inp.pub.Sized (logKRam ctx.widths) (logKBytecode ctx.widths)
  pub : inp.pub.toRows (logKRam ctx.widths) (logKBytecode ctx.widths) = ctx.pub
  inputRam : ∀ k, (inp.inputWordAt k.val).toBitVec = ctx.inputRam k
  protectedWords : inp.protectedWords = ctx.protectedWords
  θ : inp.points.θ = ctx.θ
  τ : inp.points.τ = Array.ofFn ctx.τ
  ρ₁ : inp.points.ρ₁ = Array.ofFn ctx.ρ₁
  r₁ : inp.points.r₁ = Array.ofFn ctx.r₁
  x : inp.points.x = Array.ofFn ctx.x
  r₃ : inp.points.r₃ = Array.ofFn ctx.r₃
  τOut : inp.points.τOut = Array.ofFn ctx.τOut
  aRam : inp.points.aRam = Array.ofFn ctx.aRam
  r₄ : inp.points.r₄ = Array.ofFn ctx.r₄
  r₅ : inp.points.r₅ = Array.ofFn ctx.r₅
  aBc : inp.points.aBc = Array.ofFn ctx.aBc
  r₆ : inp.points.r₆ = Array.ofFn ctx.r₆
  laneA : inp.points.laneA = ctx.laneA
  laneB : inp.points.laneB = ctx.laneB
  γRead : ∀ c, ChallengeId.modelled (.registersReadChecking c) → inp.points.γRead c = ctx.γRead c
  γProtect : inp.points.γProtect = ctx.γProtect
  γRamVal : ∀ c, ChallengeId.modelled (.ramValEvaluation c) → inp.points.γRamVal c = ctx.γRamVal c
  γBc : ∀ c, ChallengeId.modelled (.bytecodeReadAddress c) → inp.points.γBc c = ctx.γBc c
  γRamRa : ∀ c, ChallengeId.modelled (.ramRaProduct c) → inp.points.γRamRa c = ctx.γRamRa c
  δ : ∀ c, ChallengeId.modelled (.bitsReduction c) → inp.points.δ c = ctx.δ c
  μ_size : inp.points.μ.size = (certifiedIndices (Layout.constraintChunks ctx.widths)).length
  μ : ∀ c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length, inp.points.μ.getD c 0 = ctx.μ c

/-- The route entries the executable uses, per router. -/
abbrev RouteEntries := LaneRouter → List Routes.Entry

/-- The route premise of every theorem that reads the routes: the entries are the spec's
`Routes.canonical` at the context's layout and lowest address, so `Routes.laneRoute`, and hence
`EvalContext.route`, is membership in them. -/
def RoutesAre (routes : RouteEntries) (ctx : EvalContext F) : Prop :=
  routes = Routes.canonical ⟨ctx.widths, ctx.lowestAddress.toNat⟩

variable {inp : Inputs F} {ctx : EvalContext F}

/-- The routes the executable computes from its own inputs satisfy the route premise. -/
theorem Inputs.Represents.routesAre (h : inp.Represents ctx) :
    RoutesAre (Routes.canonical ⟨inp.widths.toChunkWidths, inp.lowestAddress.toNat⟩) ctx := by
  rw [RoutesAre, h.widths, ← h.lowestAddress]
  rfl

/-- Under `Represents`, every column read of a cycle is the byte read of Rust's `BitsRow`
layout. -/
theorem Inputs.Represents.bit_eq_byte (h : inp.Represents ctx) (j : Fin (2 ^ ctx.logT)) {y : Nat}
    (hy : y < 256) :
    inp.committed.bit j y = inp.committed.words[32 * j.val + y / 8]!.toNat.testBit (y % 8) := by
  have hj : 32 * j.val + 32 ≤ 32 * 2 ^ ctx.logT := by have := j.isLt; omega
  exact Committed.bit_eq_byte _ _ _ hy (by rw [h.committed_size]; exact hj)
    (Nat.le_of_lt (Nat.lt_of_le_of_lt hj h.committed_lt))

end Represents

/-! ## Openings -/

section Openings

/- The extension below weights by `∏ᵢ (1 + xᵢ + yᵢ)`, which is `eq` only in characteristic two
(`Protocol/Tables/Succinct.lean:33`); over other fields the opening would not interpolate. Every
declaration here takes `[CharP F 2]` explicitly, since a definition would otherwise drop the
unused section instance. -/
variable {F : Type} [Field F]

/-- The extension of a Boolean table at a point, the value an opening claims. It lives in the
executable layer's bridge, not in `Semantics.lean`: the spec gives tables and `mleAt`, and this
reads one through the other with the spec's low-first index (`BooleanTable.index`). -/
def BooleanTable.extension [CharP F 2] (t : Protocol.BooleanTable F) (u : Fin t.arity → F) : F :=
  EvalContext.mleAt u fun k => t.eval (finFunctionFinEquiv.symm k)

/-- An opening read at a runtime point: `none` for a polynomial without a table and for a point
of the wrong length, otherwise the extension. Every executable opening function is specified
against this. -/
def specOpening [CharP F 2] (t : Option (Protocol.BooleanTable F)) (u : Array F) : Option F :=
  match t with
  | none => none
  | some t =>
    if h : u.size = t.arity then some (BooleanTable.extension t fun i => u[i.val]) else none

@[simp] theorem specOpening_none [CharP F 2] (u : Array F) : specOpening none u = none := rfl

theorem specOpening_ofFn [CharP F 2] (t : Protocol.BooleanTable F) (u : Fin t.arity → F) :
    specOpening (some t) (Array.ofFn u) = some (BooleanTable.extension t u) := by
  simp [specOpening]

theorem specOpening_of_size_ne [CharP F 2] (t : Protocol.BooleanTable F) (u : Array F) (h : u.size ≠ t.arity) :
    specOpening (some t) u = none := by
  simp [specOpening, h]


/-- Coordinate `i` of the bits of the integer of a Boolean vector `v` is `v i`. -/
theorem bits_finFunctionFinEquiv {n : ℕ} (v : Fin n → Fin 2) (i : Fin n) :
    (bits (finFunctionFinEquiv v) : Fin n → F) i = ((v i : ℕ) : F) := by
  have h := finFunctionFinEquiv_symm_apply_val (finFunctionFinEquiv v) i
  rw [Equiv.symm_apply_apply] at h
  unfold bits
  rw [Nat.testBit_eq_decide_div_mod_eq, ← h]
  rcases Fin.exists_fin_two.mp ⟨v i, rfl⟩ with h0 | h1
  · simp [h0]
  · simp [h1]

/-- The extension of a one-part table is `mleAt`. -/
theorem BooleanTable.extension_ofOne [CharP F 2] (n : ℕ) (f : Fin (2 ^ n) → F) (u : Fin n → F) :
    BooleanTable.extension (BooleanTable.ofOne n f) u = EvalContext.mleAt u f := by
  show EvalContext.mleAt u (fun k => f (BooleanTable.index (finFunctionFinEquiv.symm k))) = _
  simp only [BooleanTable.index, Equiv.apply_symm_apply]

/-- The extension of a two-part table at a two-part point $(x,y)$ extends the low part at `x`
of the extensions of the high part at `y`. -/
theorem BooleanTable.extension_ofTwo [CharP F 2] {m n : ℕ} (f : Fin (2 ^ m) → Fin (2 ^ n) → F)
    (x : Fin m → F) (y : Fin n → F) :
    BooleanTable.extension (BooleanTable.ofTwo m n f) (Fin.append x y) =
      EvalContext.mleAt x fun k => EvalContext.mleAt y (f k) := by
  show EvalContext.mleAt (n := m + n) (Fin.append x y) (fun k =>
      f (BooleanTable.index (BooleanTable.low (finFunctionFinEquiv.symm k)))
        (BooleanTable.index (BooleanTable.high (finFunctionFinEquiv.symm k)))) = _
  unfold EvalContext.mleAt
  rw [← finFunctionFinEquiv.sum_comp, ← (Fin.appendEquiv m n).sum_comp, Fintype.sum_prod_type,
    ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.mul_sum, ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun b _ => ?_
  have he : Fin.appendEquiv m n (a, b) = Fin.append a b := rfl
  have hl : BooleanTable.low (Fin.append a b) = a := funext fun i => Fin.append_left a b i
  have hh : BooleanTable.high (Fin.append a b) = b := funext fun i => Fin.append_right a b i
  simp only [Equiv.symm_apply_apply, BooleanTable.index, he, hl, hh]
  have hsplit : eq (Fin.append x y) (bits (finFunctionFinEquiv (Fin.append a b))) =
      eq x (bits (finFunctionFinEquiv a)) * eq y (bits (finFunctionFinEquiv b) : Fin n → F) := by
    unfold eq
    simp only [bits_finFunctionFinEquiv, Fin.prod_univ_add, Fin.append_left, Fin.append_right]
  rw [hsplit, mul_assoc]

/-- The point of two parts is the array of `Fin.append`. -/
theorem ofFn_append_ofFn {α : Type} {m n : ℕ} (x : Fin m → α) (y : Fin n → α) :
    Array.ofFn x ++ Array.ofFn y = Array.ofFn (Fin.append x y) := by
  rw [Array.ofFn_add]
  congr 2 <;> funext i
  · exact (Fin.append_left x y i).symm
  · exact (Fin.append_right x y i).symm

end Openings

end BinaryJoltQed.Exec
