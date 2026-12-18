//! Renders `Tests/Protocol/Bytecode.lean` and `Tests/Protocol/BytecodeFolds.lean`, which compare
//! the Lean bytecode definitions with Rust on the tables of `bytecode_tables`:
//!
//! 1. `packedSheet` against `Codec::encode`, every bit of every row of every table, the codec
//!    fixture `W` included;
//! 2. `RowsEncoded` on the synthetic tables, proved by `decide +kernel` from per-row witnesses
//!    through `encoded_of`, whose hypotheses `ENCODED_FIELDS` lists one per field;
//! 3. `EvalContext.bytecodeFolds` against the verifier's `BytecodeWeights::from_columns`,
//!    and the derived value
//!    `eqFinal` against Rust's `EqFinal`, at seeded points on `ConcreteBF128Ghash`, on the
//!    synthetic tables of at most 16 rows (the Lean folds take about two seconds per eight rows in
//!    the interpreter, so the 128-row table `A` is left out);
//! 4. `PublicRows.finalRow` against `check_final_pc`, one guard per distinct final PC of the
//!    final-row cases and the halt cases;
//! 5. `FinalRowHalts` against Rust's `HaltSuccessor::row_value` at the final row, on the same
//!    tables as item 3: `row_value` is a packed value that the generator compares with 1, and a
//!    theorem states `FinalRowHalts …` where it is 1 and `¬ FinalRowHalts …` where it is not.
//!
//! Each table's Lean layout carries the chunk widths of Rust's `Layout::new` for the table.
//! The first file holds the shared definitions and the tables that the test does not fold
//! (`A` and `W`); the second imports it and holds the folded tables. One pass renders both, so
//! the seeded points are drawn in the same order as from one file.

use std::error::Error;
use std::fmt::Write as _;
use std::sync::OnceLock;

use binary_jolt_arith::{BitsRow, BytecodeRow, Chunk};
use jolt_field::F128;

use super::bytecode_tables::{
    check_halt, digits, final_cases, final_row, folds, halt_cases, stream, tables, Folds, Table,
    CHALLENGES,
};
use super::expr_tests::literal;
use super::layouts::HEADER;

/// The generated Lean file with the shared definitions and the unfolded tables, relative to
/// `BinaryJoltQed/`.
pub const PROTOCOL_BYTECODE_TESTS_PATH: &str = "BinaryJoltQed/Tests/Protocol/Bytecode.lean";

/// The generated Lean file with the folded tables, relative to `BinaryJoltQed/`.
pub const PROTOCOL_BYTECODE_FOLDS_TESTS_PATH: &str =
    "BinaryJoltQed/Tests/Protocol/BytecodeFolds.lean";

/// The largest synthetic table, in rows exponent, whose folds and halt cases the test checks.
const FOLDED_LOG_K: usize = 4;

/// One field of `RowsEncoded` (`Protocol/Bytecode.lean`): the hypothesis of `encoded_of`
/// that states it with the per-row witnesses `sel`, `r₁`, `r₂`, `rd` in place of its
/// existentials, and the field's value in the structure instance built from that hypothesis.
/// Each hypothesis is proved by one `decide +kernel` on a finite table, so a new field of
/// `RowsEncoded` needs one entry here.
struct EncodedField {
    /// The field name, also the name of the hypothesis.
    name: &'static str,
    /// The hypothesis type.
    hypothesis: &'static str,
    /// The field definition, after `name`, such as ` := invalid`.
    value: &'static str,
}

/// The fields of `RowsEncoded`, in declaration order.
const ENCODED_FIELDS: [EncodedField; 5] = [
    EncodedField {
        name: "invalid",
        hypothesis: "∀ k, pub.valid k = false →
      (∀ q, pub.variant k q = false) ∧ (∀ s, pub.shiftKind k s = false) ∧
      (∀ s, pub.accessKind k s = false) ∧ (∀ s, pub.keyKind k s = false) ∧
      pub.branch k = false ∧ pub.store k = false ∧ (∀ u, pub.rs1Ra k u = false) ∧
      (∀ u, pub.rs2Ra k u = false) ∧ (∀ u, pub.rdWa k u = false) ∧ pub.imm k = 0 ∧
      pub.pcImm k = 0",
        value: " := invalid",
    },
    EncodedField {
        name: "kinds",
        hypothesis: "∀ k, pub.valid k = true → ∃ v ∈ variantAt (sel k).val,
      (∀ q', pub.variant k q' = decide (q' = sel k)) ∧
      (∀ s, pub.shiftKind k s = decide (shiftDigit v = some s.val)) ∧
      (∀ s, pub.accessKind k s = decide (accessDigit v = some s.val)) ∧
      (∀ s, pub.keyKind k s = decide (keyDigit v = some s.val)) ∧
      pub.branch k = isBranch v ∧ pub.store k = isStore v ∧
      (hasAccess v = true → (pub.imm k + lowestAddress + 2048#64).toNat < 4096 ∧
        (highWord (pub.imm k) = upperWord lowestAddress ∨
          highWord (pub.imm k) = upperWord lowestAddress + 1#32)) ∧
      (hasAccess v = false → pub.imm k = ((pub.imm k).setWidth 32).signExtend 64)",
        value: " k hk := let ⟨v, hv, h⟩ := kinds k hk; ⟨sel k, v, hv, h⟩",
    },
    EncodedField {
        name: "registers",
        hypothesis: "∀ k, pub.valid k = true →
      (∀ u, pub.rs1Ra k u = decide (u = r₁ k)) ∧ (∀ u, pub.rs2Ra k u = decide (u = r₂ k)) ∧
      (∀ u, pub.rdWa k u = decide (u = rd k))",
        value: " k hk := ⟨r₁ k, r₂ k, rd k, registers k hk⟩",
    },
    EncodedField {
        name: "window",
        hypothesis: "∀ k, pub.valid k = true → ∃ d : Fin 4,
      highWord (pub.pcImm k) = pcWindow pub.pcBase d.val",
        value: " := window",
    },
    EncodedField {
        name: "target",
        hypothesis: "∀ k q, pub.valid k = true → pub.variant k q = true →
      pub.pcImm k = if (variantAt q.val).any readsTarget then pub.pc k + pub.imm k else pub.pc k",
        value: " := target",
    },
];

/// The theorem `encoded_of`, from `ENCODED_FIELDS`.
fn encoded_of() -> String {
    let mut out = String::from(
        "/-- `RowsEncoded` from a selector position and three register names per row. The \
         hypotheses\nare the fields of `RowsEncoded` with these witnesses in place of the \
         existentials over the\nselector position and the registers, so `decide +kernel` checks \
         each on a finite table. -/\n\
         theorem encoded_of {a b : ℕ} {lowestAddress : BitVec 64} {pub : PublicRows a b}\n    \
         (sel : Fin (2 ^ b) → Fin (2 ^ 6)) (r₁ r₂ rd : Fin (2 ^ b) → Fin (2 ^ 5))",
    );
    for field in &ENCODED_FIELDS {
        let _ = write!(out, "\n    ({} : {})", field.name, field.hypothesis);
    }
    out.push_str(" :\n    RowsEncoded lowestAddress pub where\n");
    for field in &ENCODED_FIELDS {
        let _ = writeln!(out, "  {}{}", field.name, field.value);
    }
    out
}

/// The Lean names of the five folds, in Rust's `CycleWeight` order.
const FOLDS: [&str; 5] = ["router", "read", "value", "entry", "next"];

const PREAMBLE: &str = r"/-! # The packed bytecode sheet, the bytecode folds, the final row and the halt check against Rust

Four synthetic bytecode tables and one codec-only fixture from the generator
(`crates/binary-jolt-lean-gen/src/protocol/bytecode_tables.rs::tables`), and Rust's values on them.
This file (139 `#guard` tests and 2 theorems) and `Tests/Protocol/BytecodeFolds.lean` (73 `#guard`
tests and 16 theorems) check five items, listed below: `packedSheet` against Rust's `Codec::encode`
on every bit of 164 rows, `RowsEncoded` proved on the four synthetic tables by `decide +kernel`, the
five bytecode folds and `eqFinal` against Rust, `finalRow` against `check_final_pc`, and
`FinalRowHalts` or its negation where Rust's packed value `HaltSuccessor::row_value` of the final
row is 1 or not (a rejected row can score above 1). Each table's layout has the chunk widths of
Rust's `Layout::new` for the table, and a guard checks that it fits in one sheet. The synthetic tables need only satisfy the fixture checks below. Every row of tables A through D stores `PCPlusImm` canonically (the target when a relation reads it, the PC
otherwise). The fixture `W` assigns four `PCPlusImm` targets directly in `JAL` rows, one per window
position, so it reaches position 3, which no normalized row reaches; none of its rows is canonical
(the position-1 target shares the canonical high word but not the low word). This file holds the
shared definitions and tables `A` and `W`, which the test does not fold.
`Tests/Protocol/BytecodeFolds.lean` holds the folded tables `B`, `C` and `D`.

1. `packedSheet` against Rust `Codec::encode` (`crates/binary-jolt-arith/src/codec.rs::encode`):
   one guard per row of every table, `W` included, comparing all 256 bits.
2. `RowsEncoded` on the synthetic tables: `tableA_encoded` to `tableD_encoded` prove it by
   `decide +kernel`, with the selector position and register names of each row as the
   witnesses (`encoded_of`).
3. `EvalContext.bytecodeFolds` against `BytecodeWeights::from_columns` applied to
   `packed_bytecode_columns` at $a_{\rm bc}$, after `BytecodeReadAddress::public_weights`
   (`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish`, called from
   `verify.rs::Inputs::finish_stream`). Both the verifier and this test's generator call
   `crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns` directly.
   The optional wrapper `public/bytecode.rs::BytecodeWeights::from_columns_with_capture`
   calls the same method and pairs its five folds with `None`. The test also compares the
   derived value `eqFinal` against Rust's `EqFinal` (`eq_final`,
   `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::eq_final`). Both
   comparisons run at seeded non-Boolean points and distinct seeded coefficients on
   `ConcreteBF128Ghash`, for tables `B`, `C` and `D`. The Lean folds take
   about two seconds per eight rows in the interpreter, so the 128-row table `A` is not folded.
4. `PublicRows.finalRow` against `check_final_pc`
   (`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`, called by
   `BytecodeReadAddress::new`): aligned, misaligned, below the base, at the last row, past it, and
   at the final PC of each halt case of item 5, one guard per distinct final PC. The generator
   checks that each Rust error is the one the case names.
5. `FinalRowHalts` against Rust at the final row, for tables `B`, `C` and `D`. The test oracle is
   `HaltSuccessor::row_value` (`public/bytecode/halt.rs::row_value`); the verifier's
   `check_public_halt` calls `HaltSuccessor::matches_encoded` on the packed row instead
   (`stages/memory/bytecode/verify.rs::check_public_halt`), which the generator does not call. The
   cases are `SUCCESS` with panic bit 0, `EBREAK` with panic bit 1, `SUCCESS` with panic bit 1, a
   valid row that is no halt, and an in-range hole, whose final PC passes `finalRow` and fails
   `FinalRowHalts`. `row_value` is a packed value that the generator compares with 1: where it is
   1 the theorem states `FinalRowHalts`, and where it is not, `¬ FinalRowHalts` (a rejected row
   can score above 1).

Each row lists the fields of `Tables.PublicRows` as Rust derives them: `valid`, the dense
selector position (`Configuration::selector`), the shift, access and key digits and the branch
and store flags (`Configuration::kind_digit`), the register names, `Imm` and `PCPlusImm`. An
invalid row is zero in every field. -/

namespace BinaryJoltQed.Tests.Protocol.Bytecode

open BinaryJoltQed BinaryJoltQed.Protocol BF128Ghash
open BinaryJoltQed.Protocol.Tables (PublicRows)

/-- The field Rust evaluates in. -/
abbrev F := ConcreteBF128Ghash

/-- The point of `n` coordinates whose coordinate `i` is `xs[i]`, low coordinate first. -/
def point (n : Nat) (xs : List (BitVec 128)) : Fin n → F :=
  fun i => ofBitVec (xs.getD i.val 0)

/-- One synthetic bytecode row in the fields of `Tables.PublicRows`. -/
structure Row where
  /-- $\mathrm{Valid}[k]$. -/
  valid : Bool
  /-- The dense selector position $v_k$ (Rust `Configuration::selector`). -/
  selector : Fin (2 ^ 6)
  /-- The shift kind digit (Rust `kind_digit(v, Shift)`). -/
  shift : Option Nat
  /-- The access kind digit (Rust `kind_digit(v, Access)`). -/
  access : Option Nat
  /-- The key kind digit (Rust `kind_digit(v, Key)`). -/
  key : Option Nat
  /-- Whether `kind_digit(v, Branch)` is present. -/
  branch : Bool
  /-- Whether `kind_digit(v, Store)` is present. -/
  store : Bool
  /-- $\mathrm{rs1}_k$. -/
  rs1 : Fin (2 ^ 5)
  /-- $\mathrm{rs2}_k$. -/
  rs2 : Fin (2 ^ 5)
  /-- $\mathrm{rd}_k$. -/
  rd : Fin (2 ^ 5)
  /-- `Imm`. -/
  imm : BitVec 64
  /-- `PCPlusImm`. -/
  pcImm : BitVec 64

/-- The invalid row: zero in every field. -/
def Row.invalid : Row := ⟨false, 0, none, none, none, false, false, 0, 0, 0, 0, 0⟩

/-- A valid row with these fields. -/
def row (selector : Fin (2 ^ 6)) (shift access key : Option Nat) (branch store : Bool)
    (rs1 rs2 rd : Fin (2 ^ 5)) (imm pcImm : BitVec 64) : Row :=
  ⟨true, selector, shift, access, key, branch, store, rs1, rs2, rd, imm, pcImm⟩

/-- Row `k` of a list, invalid past its end. -/
def rowAt (rows : List Row) (k : Nat) : Row := rows.getD k .invalid

/-- The public rows of a table with chunk widths `widths`, with base `pcBase` and final PC `final`; the RAM
fields and the entry PC are zero. -/
def table (widths : Layout.ChunkWidths) (pcBase final : BitVec 64) (rows : List Row) :
    PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths) where
  pcBase := pcBase
  imm k := (rowAt rows k.val).imm
  pcImm k := (rowAt rows k.val).pcImm
  variant k q := (rowAt rows k.val).valid && q == (rowAt rows k.val).selector
  shiftKind k s := (rowAt rows k.val).shift == some s.val
  accessKind k s := (rowAt rows k.val).access == some s.val
  keyKind k s := (rowAt rows k.val).key == some s.val
  branch k := (rowAt rows k.val).branch
  store k := (rowAt rows k.val).store
  rs1Ra k u := (rowAt rows k.val).valid && u == (rowAt rows k.val).rs1
  rs2Ra k u := (rowAt rows k.val).valid && u == (rowAt rows k.val).rs2
  rdWa k u := (rowAt rows k.val).valid && u == (rowAt rows k.val).rd
  valid k := (rowAt rows k.val).valid
  initialRam _ := 0
  ioMask _ := false
  valIo _ := 0
  entry := 0
  final := final

/-- Row `k` of the packed sheet as a 256-bit integer, lane `y` at bit `y` (zero past the
table). -/
def sheetRow {a b : ℕ} (lowestAddress : BitVec 64) (pub : PublicRows a b) (k : Nat) : Nat :=
  if h : k < 2 ^ b then
    (List.finRange 256).foldl
      (fun acc y => if packedSheet lowestAddress pub ⟨k, h⟩ y then acc + 2 ^ y.val else acc) 0
  else 0

/-- The checked final row of `pub` at final PC `final`, as a natural number. -/
def finalRowOf {a b : ℕ} (pub : PublicRows a b) (final : BitVec 64) : Option Nat :=
  ({ pub with final := final } : PublicRows a b).finalRow.map Fin.val

";

/// A Lean `BitVec 64` literal. Cost: one 16-digit hex format.
pub(super) fn word(value: u64) -> String {
    format!("0x{value:016x}#64")
}

/// A Lean `Option Nat` literal. Cost: one integer format.
pub(super) fn option(value: Option<usize>) -> String {
    value.map_or("none".to_owned(), |digit| format!("(some {digit})"))
}

/// The 256-bit integer of a packed row, lane `y` at bit `y`. Cost: one format of four 64-bit words.
pub(super) fn sheet_literal(bits: &BitsRow) -> String {
    let [w0, w1, w2, w3] = *bits;
    format!("0x{w3:016x}{w2:016x}{w1:016x}{w0:016x}")
}

/// A Lean list of the digit widths of `chunks`, least significant first. Cost: linear in the
/// chunks.
pub(super) fn widths(chunks: &[Chunk]) -> String {
    let items: Vec<String> = chunks
        .iter()
        .map(|chunk| chunk.bits().to_string())
        .collect();
    format!("[{}]", items.join(", "))
}

/// The Lean `Row` of a Rust row.
fn lean_row(row: &BytecodeRow) -> Result<String, String> {
    let Some(variant) = row.variant else {
        return Ok(".invalid".to_owned());
    };
    let d = digits(variant)?;
    Ok(format!(
        "row {} {} {} {} {} {} {} {} {} {} {}",
        d.selector,
        option(d.shift),
        option(d.access),
        option(d.key),
        d.branch,
        d.store,
        row.rs1,
        row.rs2,
        row.rd,
        word(row.imm),
        word(row.pc_plus_imm)
    ))
}

/// The definitions of one table: layout, lowest address, rows and `PublicRows`.
fn render_table(out: &mut String, table: &Table) -> Result<(), Box<dyn Error>> {
    let n = table.name;
    writeln!(
        out,
        "/-! ## Table `{n}`\n\n$2^{{{}}}$ rows from $\\mathrm{{pc}}_{{\\rm base}}={}$, lowest RAM \
         byte address {}.{} -/\n",
        table.log_k,
        word(table.pc_base),
        word(table.lowest),
        if table.admitted {
            ""
        } else {
            " A codec-only fixture with four directly assigned `PCPlusImm` targets, none \
             canonical, so only the packed sheet is compared."
        }
    )?;
    let layout = table.layout()?;
    writeln!(
        out,
        "/-- The layout of table `{n}`: RAM exponent {}, bytecode exponent {}, with the chunk \
         widths of\nRust `Layout::new({}, {}, {:#x})`. -/\n\
         def layout{n} : Layout.ChunkWidths := ⟨{}, {}⟩\n\n\
         #guard decide (Layout.Admissible layout{n})\n",
        table.log_ram,
        table.log_k,
        table.log_k,
        table.log_ram,
        table.lowest,
        widths(layout.ram_ra()),
        widths(layout.bytecode_ra())
    )?;
    writeln!(
        out,
        "/-- The lowest RAM byte address of table `{n}` (Rust `Codec::lowest_address`). -/\n\
         def lowestAddress{n} : BitVec 64 := {}\n",
        word(table.lowest)
    )?;
    writeln!(
        out,
        "/-- The rows of table `{n}`. -/\ndef rows{n} : List Row := ["
    )?;
    let count = table.rows.len();
    for (index, (row, label)) in table.rows.iter().zip(&table.labels).enumerate() {
        let comma = if index + 1 == count { "" } else { "," };
        writeln!(out, "  -- {index}: {label}\n  {}{comma}", lean_row(row)?)?;
    }
    writeln!(out, "]\n")?;
    writeln!(
        out,
        "/-- The public rows of table `{n}`, with the final PC at its last valid row. -/\n\
         def table{n} : PublicRows (Tables.logKRam layout{n}) (Tables.logKBytecode layout{n}) :=\n  \
         table layout{n} {} {} rows{n}\n",
        word(table.pc_base),
        word(table.pc(table.extent().saturating_sub(1)))
    )?;
    Ok(())
}

/// Item 1: one guard per row of the packed sheet.
fn render_sheet(out: &mut String, table: &Table) -> Result<(), Box<dyn Error>> {
    let n = table.name;
    writeln!(
        out,
        "/-! ### `packedSheet` of table `{n}` against `Codec::encode` -/\n"
    )?;
    for (index, bits) in table.sheet()?.iter().enumerate() {
        writeln!(
            out,
            "#guard sheetRow lowestAddress{n} table{n} {index} == {}",
            sheet_literal(bits)
        )?;
    }
    out.push('\n');
    Ok(())
}

/// Item 2: the `RowsEncoded` proof.
fn render_encoded(out: &mut String, table: &Table) -> Result<(), Box<dyn Error>> {
    let n = table.name;
    let witness = |field: &str| format!("(fun k => (rowAt rows{n} k.val).{field})");
    writeln!(
        out,
        "/-- Table `{n}` satisfies `RowsEncoded`, checked by `decide +kernel` row by row. -/\n\
         theorem table{n}_encoded : RowsEncoded lowestAddress{n} table{n} :=\n  \
         encoded_of {} {} {} {}\n    {}\n",
        witness("selector"),
        witness("rs1"),
        witness("rs2"),
        witness("rd"),
        vec!["(by decide +kernel)"; ENCODED_FIELDS.len()].join(" ")
    )?;
    Ok(())
}

/// Item 4: one final-row guard per distinct final PC of the final-row cases and, on a folded
/// table, of the halt cases, with a comment line per case at that PC. A halt case expects its
/// own row, which `check_halt` compares with Rust in `render_halt` before anything is written.
fn render_final(out: &mut String, table: &Table) -> Result<(), Box<dyn Error>> {
    let n = table.name;
    writeln!(
        out,
        "/-! ### `finalRow` of table `{n}` against `check_final_pc` -/\n"
    )?;
    let mut endpoints: Vec<(u64, Option<usize>, Vec<String>)> = Vec::new();
    let mut add = |final_pc: u64, expected: Option<usize>, label: String| {
        match endpoints.iter_mut().find(|(pc, ..)| *pc == final_pc) {
            Some((_, seen, labels)) if *seen == expected => labels.push(label),
            Some(_) => {
                return Err(format!(
                    "table {n} final PC {final_pc:#x}: two cases expect different rows"
                ))
            }
            None => endpoints.push((final_pc, expected, vec![label])),
        }
        Ok(())
    };
    for case in final_cases(table) {
        add(
            case.final_pc,
            final_row(table, &case)?,
            case.label.to_owned(),
        )?;
    }
    if folded(table) {
        for case in halt_cases(table) {
            add(
                case.final_pc,
                Some(case.index),
                format!("halt case {}", case.label),
            )?;
        }
    }
    for (final_pc, expected, labels) in endpoints {
        let value = expected.map_or("none".to_owned(), |index| format!("some {index}"));
        for label in labels {
            writeln!(out, "-- {label}")?;
        }
        writeln!(
            out,
            "#guard finalRowOf table{n} {} == {value}",
            word(final_pc)
        )?;
    }
    out.push('\n');
    Ok(())
}

/// A Lean list of field literals.
fn list(values: &[F128]) -> String {
    let items: Vec<String> = values.iter().map(|v| literal(*v)).collect();
    format!("[{}]", items.join(", "))
}

/// Item 3: the context of a table at seeded points and the five fold guards.
fn render_folds(out: &mut String, table: &Table, f: &Folds) -> Result<(), Box<dyn Error>> {
    let n = table.name;
    let [r_3, r_4, r_5] = &f.cycles;
    writeln!(
        out,
        "/-! ### `bytecodeFolds` of table `{n}` against `BytecodeWeights::from_columns` -/\n"
    )?;
    let gammas: Vec<String> = CHALLENGES
        .iter()
        .zip(f.challenges)
        .map(|(name, value)| format!("(.{name}, ofBitVec {})", literal(value)))
        .collect();
    writeln!(
        out,
        "/-- The seeded bytecode challenges of table `{n}`. -/\n\
         def gammas{n} : List (BytecodeChallenge × F) :=\n  [{}]\n",
        gammas.join(",\n   ")
    )?;
    writeln!(
        out,
        "/-- The context of table `{n}` at seeded points; the fields the folds do not read are \
         zero. -/\n\
         def ctx{n} : EvalContext F where\n  \
         logT := {}\n  widths := layout{n}\n  pub := table{n}\n  inputRam _ := 0\n  \
         protectedWords := []\n  lowestAddress := lowestAddress{n}\n  encoded := table{n}_encoded\n  \
         pcRange := ⟨by decide, by decide⟩\n  \
         dims := by decide\n  \
         θ := 0\n  τ _ := 0\n  ρ₁ _ := 0\n  r₁ _ := 0\n  x := point _ {}\n  r₃ := point _ {}\n  \
         τOut _ := 0\n  aRam := point _ {}\n  r₄ := point _ {}\n  r₅ := point _ {}\n  \
         aBc := point _ {}\n  r₆ _ := 0\n  laneA := 0\n  laneB := 0\n  γRead _ := 0\n  \
         γProtect := 0\n  γRamVal _ := 0\n  γBc c := (gammas{n}.lookup c).getD 0\n  γRamRa _ := 0\n  δ _ := 0\n  \
         μ _ := 0\n",
        r_3.len(),
        list(&f.x),
        list(r_3),
        list(&f.a_ram),
        list(r_4),
        list(r_5),
        list(&f.a_bc)
    )?;
    for (name, value) in FOLDS.iter().zip(f.values) {
        writeln!(
            out,
            "#guard (ctx{n}.bytecodeFolds .{name}).toBitVec ==\n  {}\n",
            literal(value)
        )?;
    }
    writeln!(
        out,
        "-- `EqFinal` at the final row {}\n\
         #guard (BytecodeAddressDerived.value ctx{n} .eqFinal).toBitVec ==\n  {}\n",
        word(table.pc(table.extent().saturating_sub(1))),
        literal(f.eq_final)
    )?;
    Ok(())
}

/// Item 5: one `FinalRowHalts` theorem per halt case, after Rust's verdict on it. An accepted
/// case gives the final row as the witness; a rejected case decides the existential over all
/// rows. The final row of each case has its guard in item 4.
fn render_halt(out: &mut String, table: &Table) -> Result<(), Box<dyn Error>> {
    let n = table.name;
    writeln!(
        out,
        "/-! ### `FinalRowHalts` of table `{n}` against `HaltSuccessor::row_value` -/\n"
    )?;
    for (number, case) in halt_cases(table).iter().enumerate() {
        check_halt(table, case)?;
        let (pc, index) = (word(case.final_pc), case.index);
        let public = format!("(table layout{n} {} {pc} rows{n})", word(table.pc_base));
        writeln!(
            out,
            "-- {}: `row_value` {}",
            case.label,
            if case.accepts { "is 1" } else { "is not 1" }
        )?;
        let (statement, proof) = if case.accepts {
            (
                format!("FinalRowHalts layout{n} {public} {}", case.panic),
                format!(
                    "exact ⟨⟨by decide +kernel, by decide +kernel⟩, {index}, by decide +kernel⟩"
                ),
            )
        } else {
            (
                format!("¬ FinalRowHalts layout{n} {public} {}", case.panic),
                "rintro ⟨-, h⟩\n  exact absurd h (by decide +kernel)".to_owned(),
            )
        };
        writeln!(
            out,
            "theorem table{n}_halt_{number} :\n    {statement} := by\n  \
             unfold FinalRowHalts SelectsVariant\n  {proof}\n"
        )?;
    }
    Ok(())
}

/// Whether the test checks the folds, `EqFinal` and halt cases of `table`.
fn folded(table: &Table) -> bool {
    table.admitted && table.log_k <= FOLDED_LOG_K
}

/// The preamble of `Tests/Protocol/BytecodeFolds.lean`.
const FOLDS_PREAMBLE: &str = r"/-! # The folded bytecode tables against Rust

73 `#guard` tests and 16 theorems on tables `B`, `C` and `D` of `Tests/Protocol/Bytecode.lean`,
whose preamble describes the five items, with the definitions of that file. For each table:
`packedSheet` against `Codec::encode` on every row, `RowsEncoded` proved by `decide +kernel`,
`finalRow` against `check_final_pc`, the five bytecode folds and `eqFinal` against Rust, and
`FinalRowHalts` or its negation where the packed value `HaltSuccessor::row_value` of the final
row is 1 or not. -/

namespace BinaryJoltQed.Tests.Protocol.Bytecode

open BinaryJoltQed BinaryJoltQed.Protocol BF128Ghash
open BinaryJoltQed.Protocol.Tables (PublicRows)

";

/// The bodies of the two bytecode test files, rendered in one pass over the tables: the
/// unfolded tables, then the folded ones. Later calls return the first result.
fn render_parts() -> Result<&'static (String, String), Box<dyn Error>> {
    static PARTS: OnceLock<Result<(String, String), String>> = OnceLock::new();
    let parts = PARTS.get_or_init(|| {
        let render = || -> Result<(String, String), Box<dyn Error>> {
            let mut rng = stream();
            let tables = tables(&mut rng)?;
            let mut unfolded = String::new();
            let mut folded_out = String::new();
            for table in &tables {
                let out = if folded(table) {
                    &mut folded_out
                } else {
                    &mut unfolded
                };
                render_table(out, table)?;
                render_sheet(out, table)?;
                if !table.admitted {
                    continue;
                }
                render_encoded(out, table)?;
                render_final(out, table)?;
                if folded(table) {
                    let values = folds(table, &mut rng)?;
                    render_folds(out, table, &values)?;
                    render_halt(out, table)?;
                }
            }
            Ok((unfolded, folded_out))
        };
        render().map_err(|error| error.to_string())
    });
    parts.as_ref().map_err(|error| error.clone().into())
}

/// Renders `Tests/Protocol/Bytecode.lean`: the shared definitions and the unfolded tables.
///
/// # Errors
///
/// Fails when Rust rejects a table row, a point or a final-row case behaves other than the
/// case states.
pub fn render_protocol_bytecode_tests() -> Result<String, Box<dyn Error>> {
    let (unfolded, _) = render_parts()?;
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Protocol.Catalogue.Semantics\nimport CompPoly.Fields.Binary.BF128Ghash.Impl\n\n",
    );
    out.push_str(PREAMBLE);
    out.push_str(&encoded_of());
    out.push('\n');
    out.push_str(unfolded);
    out.push_str("end BinaryJoltQed.Tests.Protocol.Bytecode\n");
    Ok(out)
}

/// Renders `Tests/Protocol/BytecodeFolds.lean`: the folded tables.
///
/// # Errors
///
/// Fails as `render_protocol_bytecode_tests` does.
pub fn render_protocol_bytecode_folds_tests() -> Result<String, Box<dyn Error>> {
    let (_, folded_out) = render_parts()?;
    let mut out = String::from(HEADER);
    out.push_str("\nimport BinaryJoltQed.Tests.Protocol.Bytecode\n\n");
    out.push_str(FOLDS_PREAMBLE);
    out.push_str(folded_out);
    out.push_str("end BinaryJoltQed.Tests.Protocol.Bytecode\n");
    Ok(out)
}
