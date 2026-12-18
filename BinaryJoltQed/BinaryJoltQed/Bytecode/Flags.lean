import BinaryJoltQed.Bytecode.Eval

/-!
# What the configuration tables encode

The generated module `Bytecode/Table/Configuration.lean` gives each configuration flag and
catalogue as a lookup by mask. This module states what those lookups encode: the flag formulas of
`Configuration::ap`, `Configuration::adv` and `Configuration::capture`
(`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::ap`,
`port.rs::Configuration::adv`, `port.rs::Configuration::capture`) and the catalogue filters of
`Configuration::variants` and `Configuration::access_kinds`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variants`,
`configuration.rs::Configuration::access_kinds`). Each is checked over the 64 masks, by cases on
the six add-on flags.

From these follow congruences in the flags: a configuration's lines, load and store forms and row
outputs depend only on `zicclsm` and `ap` (`Variant.lineFor_congr`, `loadFormForTable_congr`,
`storeFormForTable_congr`, `BytecodeRow.outputs_eq_of_flags`), its variants only on `adv`
(`Configuration.variants_congr`) and its access kinds only on `zicclsm`
(`Configuration.accessKinds_congr`). They cover these objects only. Other objects read more of the
configuration: the profile word is `1 + mask`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::profile_word`), and Rust admits an
`ADVICE` mode only in a configuration that contains its family (`Mode::admitted`,
`crates/binary-jolt-arith/src/bytecode/mode.rs::Mode::admitted`), so masks 1 (M) and 4 (Zbc) agree
on all three flags but not on these. The cycle proofs use `BytecodeRow.outputs_eq_of_flags` to state
their theorems for every configuration with the base lines.
-/

namespace BinaryJoltQed.Bytecode

namespace Configuration

/-- The masks `Configuration::from_mask` accepts
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::from_mask`): every mask below 64,
the domain of the profile encoding. On native builds (`#[cfg(not(target_os = "zkvm"))]`),
`ProgramMetadata::validate_words`
(`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::validate_words`) checks that the mask of
the metadata's typed configuration is one of these; it reads no wire word. When a key is read,
`ProgramKey::read_under` (`key.rs::ProgramKey::read_under`) compares the raw profile word on the
wire with `Configuration::profile_word` of the configuration it is given. Neither check decides
admission alone: each public constructor resolves a registered descriptor row
(`key/staged.rs::ProgramKey::new_descriptor`, `key/staged.rs::ProgramKey::from_bytes_descriptor`) and
checks the metadata against it (`key.rs::ProgramKey::new_under`). The proving enumeration
`Configuration::ALL` is the smaller list `Configuration.admitted`. Cost: a list of 64 entries. -/
def keyMasks : List Nat := List.range 64

/-- `Configuration.all` lists one configuration for each key mask, in mask order. -/
theorem all_masks : Configuration.all.map mask = keyMasks := by decide

/-- `Configuration.admitted` is Rust `Configuration::ALL`, the masks 0 through 31 in order
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::ALL`). -/
theorem admitted_eq : admitted = List.range 32 := by decide

/-- Every mask of `Configuration::ALL` is a key mask. -/
theorem admitted_subset_keyMasks : ∀ q ∈ admitted, q ∈ keyMasks := by decide

/-- Every configuration's mask is a key mask. -/
theorem mask_mem_keyMasks (c : Configuration) : c.mask ∈ keyMasks := by
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;> decide

/-- No configuration admits hidden registers
(`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::capture`,
`crates/binary-jolt-arith/src/configuration.rs::Configuration::register_count`). -/
theorem hid_eq_false (c : Configuration) : c.hid = false := by
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;> rfl

/-- `Configuration::ap` (`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::ap`),
with `capture` false and `port_calls` = Xkeccak or Xbigint
(`port.rs::Configuration::port_calls`). -/
theorem ap_eq (c : Configuration) : c.ap = (c.xgf128 || c.xkeccak || c.xbigint) := by
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;> rfl

/-- `Configuration::adv` (`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::adv`),
with `port_calls` = Xkeccak or Xbigint (`port.rs::Configuration::port_calls`). -/
theorem adv_eq (c : Configuration) :
    c.adv = (c.m || c.zbc || c.xgf128 || c.xkeccak || c.xbigint) := by
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;> rfl

/-- `ap` implies `adv`. -/
theorem adv_of_ap {c : Configuration} (h : c.ap = true) : c.adv = true := by
  rw [ap_eq] at h
  rw [adv_eq]
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases b <;> cases g <;> cases k <;> cases x <;> simp_all

end Configuration

/-- Whether the variant filter of `Configuration::variants`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variants`) keeps `v`, with
`capture` false: the 44 base variants, `ADVICE` when `adv` holds, and `SUCCESS`. Cost: one scan of
the 48-variant catalogue (`idxOf`), one comparison of its index with 44 and two equality tests. -/
def Variant.selected (adv : Bool) (v : Variant) : Bool :=
  decide (Variant.all.idxOf v < 44) || (v == .ADVICE && adv) || v == .SUCCESS

/-- Whether the access-kind filter of `Configuration::access_kinds`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::access_kinds`) keeps `k`: the 11
base kinds, and the three `LOAD*_X0` kinds when `zicclsm` holds. Cost: one scan of the 14-kind
catalogue (`idxOf`), one comparison of its index with 11 and up to three equality tests. -/
def AccessKind.selected (zicclsm : Bool) (k : AccessKind) : Bool :=
  decide (AccessKind.all.idxOf k < 11) ||
    ((k == .LOAD2_X0 || k == .LOAD4_X0 || k == .LOAD8_X0) && zicclsm)

namespace Configuration

/-- The generated catalogue agrees with RV64I without advice and with RV64IM otherwise.
The M flag alone selects between these two representative configurations. -/
private theorem variants_by_advice (config : Configuration) :
    config.variants = ({ rv64i with m := config.adv } : Configuration).variants := by
  obtain ⟨mul, alignment, carryless, field, keccak, bigint⟩ := config
  cases mul <;> cases alignment <;> cases carryless <;> cases field <;> cases keccak <;>
    cases bigint <;> rfl

/-- `Configuration::variants`
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::variants`): the catalogue
filtered by `Variant.selected`. -/
theorem variants_eq (c : Configuration) :
    c.variants = Variant.all.filter (Variant.selected c.adv) := by
  rw [variants_by_advice]
  cases c.adv <;> decide +kernel

/-- `Configuration::access_kinds`: the catalogue filtered by `AccessKind.selected`. -/
theorem accessKinds_eq (c : Configuration) :
    c.accessKinds = AccessKind.all.filter (AccessKind.selected c.zicclsm) := by
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;> decide

/-- Two configurations with the same `adv` have the same variants and dense selectors. -/
theorem variants_congr {c d : Configuration} (h : c.adv = d.adv) : c.variants = d.variants := by
  rw [variants_eq, variants_eq, h]

/-- Two configurations with the same `zicclsm` have the same access kinds. -/
theorem accessKinds_congr {c d : Configuration} (h : c.zicclsm = d.zicclsm) :
    c.accessKinds = d.accessKinds := by
  rw [accessKinds_eq, accessKinds_eq, h]

/-- The variants of a configuration without `adv` are those of RV64I. -/
theorem variants_of_adv {c : Configuration} (h : c.adv = false) :
    c.variants = rv64i.variants := variants_congr (by rw [h]; rfl)

/-- The access kinds of a configuration without `zicclsm` are those of RV64I. -/
theorem accessKinds_of_zicclsm {c : Configuration} (h : c.zicclsm = false) :
    c.accessKinds = rv64i.accessKinds := accessKinds_congr (by rw [h]; rfl)

/-- The table excludes both capability variants and includes `ADVICE` exactly when enabled. -/
theorem mem_variants_iff (c : Configuration) (v : Variant) :
    v ∈ c.variants ↔ v ≠ .CAPADDR ∧ v ≠ .CAPRET ∧ (v = .ADVICE → c.adv = true) := by
  rw [variants_by_advice]
  have listed : v ∈ Variant.all := by cases v <;> decide +kernel
  have membership : ∀ variant ∈ Variant.all,
      variant ∈ ({ rv64i with m := c.adv } : Configuration).variants ↔
        variant ≠ .CAPADDR ∧ variant ≠ .CAPRET ∧ (variant = .ADVICE → c.adv = true) := by
    cases c.adv <;> decide +kernel
  exact membership v listed

/-- Only the two-, four- and eight-byte loads to x0 require Zicclsm in the table. -/
theorem mem_accessKinds_iff (c : Configuration) (k : AccessKind) :
    k ∈ c.accessKinds ↔
      ((k = .LOAD2_X0 ∨ k = .LOAD4_X0 ∨ k = .LOAD8_X0) → c.zicclsm = true) := by
  rw [accessKinds_eq, List.mem_filter]
  cases c.zicclsm <;> cases k <;> decide

/-- Advice adds one variant to the 45 base variants. -/
theorem variants_length (c : Configuration) : c.variants.length = 45 + c.adv.toNat := by
  rw [variants_by_advice]
  cases c.adv <;> decide

/-- Zicclsm adds three access kinds to the base eleven. -/
theorem accessKinds_length (c : Configuration) :
    c.accessKinds.length = 11 + 3 * c.zicclsm.toNat := by
  rw [accessKinds_eq]
  cases c.zicclsm <;> decide

/-- Every configuration has at most 46 variants. -/
theorem variants_length_le (c : Configuration) : c.variants.length ≤ 46 := by
  rw [variants_length]
  cases c.adv <;> decide

/-- Every configuration has at most 14 access kinds. -/
theorem accessKinds_length_le (c : Configuration) : c.accessKinds.length ≤ 14 := by
  rw [accessKinds_length]
  cases c.zicclsm <;> decide

/-- The variants have no duplicates, so a dense selector names one variant. -/
theorem variants_nodup (c : Configuration) : c.variants.Nodup := by
  rw [variants_by_advice]
  cases c.adv <;> decide

/-- Each enabled access kind occurs exactly once. -/
theorem accessKinds_nodup (c : Configuration) : c.accessKinds.Nodup := by
  rw [accessKinds_eq]
  cases c.zicclsm <;> decide

/-- The configurations whose lines are the base lines `Variant.line`: no Zicclsm alignment rule
and no odd-PC expansion. These are exactly masks 0, 1, 4 and 5 (`baseLines_iff`). -/
def BaseLines (c : Configuration) : Prop := c.zicclsm = false ∧ c.ap = false

/-- RV64I uses the base lines. -/
theorem rv64i_baseLines : rv64i.BaseLines := ⟨rfl, rfl⟩

/-- `BaseLines` holds for exactly masks 0 (RV64I), 1 (M), 4 (Zbc) and 5 (M and Zbc). -/
theorem baseLines_iff (c : Configuration) : c.BaseLines ↔ c.mask ∈ [0, 1, 4, 5] := by
  unfold BaseLines
  obtain ⟨m, z, b, g, k, x⟩ := c
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;> decide

/-- A configuration with the given `zicclsm` and `ap`. Xgf128, Xkeccak and Xbigint each set `ap`
(`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::ap`); Xgf128 is the
representative. Cost: constant. -/
def withFlags (zicclsm ap : Bool) : Configuration :=
  { m := false, zicclsm, zbc := false, xgf128 := ap, xkeccak := false, xbigint := false }

/-- The representative preserves the requested Zicclsm flag. -/
theorem withFlags_zicclsm (z a : Bool) : (withFlags z a).zicclsm = z := rfl

/-- The representative preserves the requested `ap` flag. -/
theorem withFlags_ap (z a : Bool) : (withFlags z a).ap = a := by
  cases z <;> cases a <;> rfl

end Configuration

/-- `Variant::line_for` (`crates/binary-jolt-arith/src/variant.rs::Variant::line_for`) reads only
`zicclsm` and `ap`. -/
theorem Variant.lineFor_congr {c d : Configuration} (hz : c.zicclsm = d.zicclsm)
    (ha : c.ap = d.ap) (v : Variant) : v.lineFor c = v.lineFor d := by
  unfold Variant.lineFor
  rw [hz, ha]

/-- The line of `v` in `c` is its line in the representative configuration of `c`'s two flags. A
statement about lines quantified over every configuration thus reduces to four cases. -/
theorem Variant.lineFor_eq_withFlags (c : Configuration) (v : Variant) :
    v.lineFor c = v.lineFor (Configuration.withFlags c.zicclsm c.ap) :=
  Variant.lineFor_congr (Configuration.withFlags_zicclsm c.zicclsm c.ap).symm
    (Configuration.withFlags_ap c.zicclsm c.ap).symm v

/-- With both flags off, every variant has its base line. -/
theorem Variant.lineFor_of_baseLines {c : Configuration} (h : c.BaseLines) (v : Variant) :
    v.lineFor c = v.line := by
  unfold Variant.lineFor
  rw [h.1, h.2]

/-- Only the Zicclsm flag affects the load forms. -/
theorem loadFormForTable_congr {c d : Configuration} (hz : c.zicclsm = d.zicclsm) :
    loadFormForTable c = loadFormForTable d := by
  funext k
  simp only [loadFormForTable, hz]

/-- Only the Zicclsm flag affects the store forms. -/
theorem storeFormForTable_congr {c d : Configuration} (hz : c.zicclsm = d.zicclsm) :
    storeFormForTable c = storeFormForTable d := by
  funext k
  simp only [storeFormForTable, hz]

/-- Without Zicclsm the load forms are the base forms. -/
theorem loadFormForTable_of_zicclsm {c : Configuration} (h : c.zicclsm = false) :
    loadFormForTable c = loadFormTable := by
  funext k
  simp only [loadFormForTable, h, Bool.false_eq_true, ite_false]

/-- Without Zicclsm the store forms are the base forms. -/
theorem storeFormForTable_of_zicclsm {c : Configuration} (h : c.zicclsm = false) :
    storeFormForTable c = storeFormTable := by
  funext k
  simp only [storeFormForTable, h, Bool.false_eq_true, ite_false]

/-- The straddle correction vanishes in every configuration, since none sets `hid`. -/
theorem straddleOutput_eq_zero (c : Configuration) (v : Variant) (s : Sources) :
    straddleOutput c v s = 0#64 := by
  simp [straddleOutput, Configuration.hid_eq_false]

/-- Two configurations with the same `zicclsm` and `ap` give every row the same outputs. The
lines, the configured load and store forms and the Exit term read only these two flags, and the
straddle term vanishes in both. -/
theorem BytecodeRow.outputs_eq_of_flags {c d : Configuration} (hz : c.zicclsm = d.zicclsm)
    (ha : c.ap = d.ap) (row : BytecodeRow) (s : Sources) :
    row.outputs c s = row.outputs d s := by
  have hl := Variant.lineFor_congr hz ha
  unfold BytecodeRow.outputs shiftOutput loadOutput storeInc branchOutput exitOutput
  simp only [hl, loadFormForTable_congr hz, storeFormForTable_congr hz, straddleOutput_eq_zero,
    ha]

end BinaryJoltQed.Bytecode
