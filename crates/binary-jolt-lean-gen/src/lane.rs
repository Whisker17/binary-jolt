//! The Lean lane router, generated from `rows/lane.rs`, and Rust lane vectors that check it
//! and the hand-written witness assembly.

use std::{error::Error, fmt::Write as _};

use binary_jolt_arith::column::{
    CONTROL_RESIDUAL, CONTROL_RESIDUAL_BITS, LESS_THAN, RIGHT_KEY_BIT,
};
use binary_jolt_arith::{
    lane_entry, BaseWords, BitsBuilder, Bytecode, CycleFacts, LaneBlock, LaneForm, LaneWitness,
    Layout, Variant, Words, LANE_COMPONENTS, LANE_ROWS, WORD_BYTES,
};
use binary_jolt_isa::decode_instruction;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{option, word, words, HEADER};

/// Generated lane router, relative to `BinaryJoltQed/`.
pub const LANE_TABLE_PATH: &str = "BinaryJoltQed/Lane/Table.lean";

/// Generated lane checks, relative to `BinaryJoltQed/`.
pub const LANE_VECTORS_PATH: &str = "BinaryJoltQed/Tests/Lane.lean";

/// A lane form and monomial component.
pub(crate) type Slot = (LaneForm, u8);

/// A maximal run of routed columns with one form and component.
pub(crate) enum Run {
    /// Bits `first..limit` of block `block`, each entering the row equal to its bit index.
    Rows {
        block: usize,
        first: usize,
        limit: usize,
    },
    /// One column entering row zero.
    Flag(usize),
}

/// Rust `lane_entry` over every witness column, as runs in column order.
pub(crate) fn runs() -> Result<Vec<(Slot, Run)>, Box<dyn Error>> {
    let mut runs: Vec<(Slot, Run)> = Vec::new();
    for column in 0..LaneWitness::COLUMNS {
        let Some(e) = lane_entry(column) else {
            continue;
        };
        let slot = (e.form, e.component);
        let (block, bit) = (column / LANE_ROWS, column % LANE_ROWS);
        if usize::from(e.row) == bit {
            if let Some((
                last,
                Run::Rows {
                    block: b, limit, ..
                },
            )) = runs.last_mut()
            {
                if *last == slot && *b == block && *limit == bit {
                    *limit += 1;
                    continue;
                }
            }
            if runs.iter().any(|(s, _)| *s == slot) {
                return Err(format!("lane slot {slot:?} has two runs").into());
            }
            runs.push((
                slot,
                Run::Rows {
                    block,
                    first: bit,
                    limit: bit + 1,
                },
            ));
        } else if e.row == 0 && runs.iter().all(|(s, _)| *s != slot) {
            runs.push((slot, Run::Flag(column)));
        } else {
            return Err(format!("column {column} has no Lean route shape").into());
        }
    }
    Ok(runs)
}

/// The Lean field name of a witness block.
fn field(block: LaneBlock) -> String {
    let name = format!("{block:?}");
    let mut chars = name.chars();
    chars.next().map_or_else(String::new, |c| {
        c.to_ascii_lowercase().to_string() + chars.as_str()
    })
}

/// The witness blocks, the small block's columns, and the router as runs of columns.
pub fn render_lane_table() -> Result<String, Box<dyn Error>> {
    let mut out = String::from(HEADER);
    let blocks = LaneBlock::ALL.len();
    let _ = write!(
        out,
        "\nmodule\n\n/-! The lane router of `crates/binary-jolt-arith/src/rows/lane.rs::lane_entry` as\n\
         Lean data: the `Witness` structure (one 64-bit field per `LaneBlock`), the small\n\
         block's flag and control columns, and Rust's `lane_entry` compressed into eight runs of\n\
         columns (`routes`). The file holds data only; `Lane/Relation.lean` says what a run\n\
         routes. -/\n\n\
         @[expose] public section\n\n\
         namespace BinaryJoltQed.Lane\n\n\
         /-- `LaneWitness`: {} columns in {blocks} blocks of 64 bits, \
         in `LaneBlock::ALL` order. -/\n\
         structure Witness where\n",
        LaneWitness::COLUMNS
    );
    for block in LaneBlock::ALL {
        let _ = writeln!(out, "  {} : BitVec 64", field(block));
    }
    out.push_str("  deriving DecidableEq, Repr\n\n/-- Block `b` of the witness, zero past the last block. -/\ndef Witness.word (z : Witness) : Nat → BitVec 64\n");
    for block in LaneBlock::ALL {
        let _ = writeln!(out, "  | {} => z.{}", block.index(), field(block));
    }
    let _ = write!(
        out,
        "  | _ => 0\n\ndef columns : Nat := {}\n\n/-! Columns of the small block, from `words::column`. -/\n\ndef rightKeyBitColumn : Nat := {RIGHT_KEY_BIT}\ndef lessThanColumn : Nat := {LESS_THAN}\ndef controlResidualColumn : Nat := {CONTROL_RESIDUAL}\ndef controlResidualBits : Nat := {CONTROL_RESIDUAL_BITS}\n\n/-- The paper’s forms `A`, `B′` and `C″`, in that order. `B′` includes the\nright key bit, and `C″` includes the residual and comparison terms. -/\ninductive Form | A | B | C\n  deriving DecidableEq, Repr\n\n/-- A run of routed columns: a whole block, one column entering row zero, or bits\n`first ≤ i < limit` of a block. Block bits enter the row equal to their bit index. -/\ninductive Geometry\n  | block (index : Nat)\n  | flag (column : Nat)\n  | window (index first : Nat) (limit : Fin 65)\n  deriving DecidableEq, Repr\n\n/-- Rust `lane_entry` as runs in column order, one per form and component. -/\ndef routes : List ((Form × Fin {LANE_COMPONENTS}) × Geometry) := [\n",
        LaneWitness::COLUMNS
    );
    let rendered = runs()?
        .into_iter()
        .map(|((form, component), run)| {
            let geometry = match run {
                Run::Rows {
                    block,
                    first: 0,
                    limit: LANE_ROWS,
                } => format!(".block {block}"),
                Run::Rows {
                    block,
                    first,
                    limit,
                } => {
                    format!(".window {block} {first} ⟨{limit}, by decide⟩")
                }
                Run::Flag(column) => format!(".flag {column}"),
            };
            format!("  ((.{form:?}, {component}), {geometry})")
        })
        .collect::<Vec<_>>();
    out.push_str(&rendered.join(",\n"));
    out.push_str("]\n\nend BinaryJoltQed.Lane\n");
    Ok(out)
}

const SEED: u64 = 0x6c61_6e65_7276_3634;

fn witness(z: LaneWitness) -> String {
    let blocks = LaneBlock::ALL.map(|block| word(z.block(block)));
    format!("⟨{}⟩", blocks.join(", "))
}

fn assembly(w: &Words) -> Result<(LaneWitness, String), Box<dyn Error>> {
    if w.right_key_bit > 1 || w.less_than > 1 || w.control_residual >> CONTROL_RESIDUAL_BITS != 0 {
        return Err("lane fixture flags or control residual exceed their Lean types".into());
    }
    let z = LaneWitness::assemble(w);
    let fixture = format!(
        "(⟨{}, {}, {}, {}, {}, {}, 0x{:x}#{CONTROL_RESIDUAL_BITS}, {}, {}⟩, {})",
        word(w.lane_a),
        word(w.lane_b),
        word(w.lane_c),
        word(w.rd_residual),
        word(w.ram_residual),
        word(w.next_pc_residual),
        w.control_residual,
        w.right_key_bit == 1,
        w.less_than == 1,
        witness(z),
    );
    Ok((z, fixture))
}

fn honest_vectors(out: &mut String) -> Result<(), Box<dyn Error>> {
    let lowest = 0x1000;
    let layout = Layout::new(6, 6, lowest)?;
    let profile = layout.configuration().source_profile();
    let pc = 0x40;
    out.push_str("/-- Rust lane inputs and assembled witnesses for twelve decoded honest cycles. -/\nprivate def honestTable : Array (LaneWords × Witness) := #[\n");
    let (a_logic, b_logic) = (0xf0f0_f0f0_f0f0_f0f0, 0xaaaa_aaaa_aaaa_aaaa);
    let (a_or, b_or) = (0x5555_5555_5555_5555, 0x3333_3333_3333_3333);
    let store_value = 0x0123_4567_89ab_cdef;
    let ram = 0xfedc_ba98_7654_3210;
    for (encoding, a, b, rd_post) in [
        (0x0020_81b3, u64::MAX, 1, 0),                        // ADD
        (0x4020_81b3, 0, 1, u64::MAX),                        // SUB
        (0x0020_81bb, 0x7fff_ffff, 1, 0xffff_ffff_8000_0000), // ADDW
        (0x0020_f1b3, a_logic, b_logic, a_logic & b_logic),   // AND
        (0x0020_e1b3, a_or, b_or, a_or | b_or),               // OR
        (0x0020_c1b3, a_logic, b_logic, a_logic ^ b_logic),   // XOR
        (0x0020_a1b3, 1 << 63, 0, 1),                         // SLT
        (0x0020_b1b3, 7, 7, 0),                               // SLTU
        (0x4020_81bb, 0, 1, u64::MAX),                        // SUBW
        (0x0000_b183, 0, 0x1008, ram),                        // LD
        (0x0020_b023, 0, 0x1010, store_value),                // SD
        (0x0020_e463, 0, 1, 0),                               // BLTU
    ] {
        let instruction = decode_instruction(encoding, pc, false, &profile)?;
        let bytecode = Bytecode::preprocess(&[instruction], &layout)?;
        let row = bytecode.decoded_rows().first().ok_or("no lane row")?;
        let variant = row.variant.ok_or("invalid lane row")?;
        let access = variant.access().is_some();
        let facts = CycleFacts {
            rs1_value: a,
            rs2_value: b,
            rd_pre_value: match variant {
                Variant::SD => store_value,
                Variant::BLTU => 0,
                _ => 0xdead_beef_1234_5678,
            },
            rd_post_value: rd_post,
            ram_word_index: if access { (b - lowest) / WORD_BYTES } else { 0 },
            ram_pre_value: if access { ram } else { 0 },
            // LD reads a full word. SD uses the rd slot for its store source.
            ram_post_value: if access { rd_post } else { 0 },
            next_pc: pc + if variant == Variant::BLTU { 8 } else { 4 },
            ..CycleFacts::default()
        };
        let bits = BitsBuilder::new(&layout, &bytecode)?.bits_row(&facts)?;
        let base = BaseWords::from_facts(&facts);
        let (z, fixture) = assembly(&Words::compute(&layout, row, &base, &bits))?;
        if !z.lane_values().holds() {
            return Err(format!("invalid honest lane fixture {variant:?}").into());
        }
        let _ = writeln!(out, "  {fixture}, -- {variant:?}");
    }
    out.push_str("]\n\n-- keep: (d) decoded honest cycles satisfy Holds and match Rust witness assembly\n#guard honestTable.all fun (w, z) => (w.witness == z) && decide (Holds w.witness)\n\n");
    Ok(())
}

/// Router columns, sampled and directed witnesses, and decoded honest cycles.
pub fn render_lane_vectors() -> Result<String, Box<dyn Error>> {
    let mut out = String::from(HEADER);
    out.push_str(
        "\nimport BinaryJoltQed.Lane.Relation\n\n\
         /-! 7 `#guard` tests of the lane router and the row residuals against Rust. One checks\n\
         `entry` against Rust's `lane_entry` on every column below 512, including unrouted\n\
         columns. On 16 seeded witnesses, three check every row's three form values and packed\n\
         field residual, `Holds` against Rust's `holds`, and the lane-word assembly against\n\
         `LaneWitness::assemble`. One checks that 12 honest witnesses of decoded cycles satisfy\n\
         `Holds` and match Rust's assembly. The last two use directed witnesses: `Holds` rejects\n\
         a lone residual on the last row, and a spare `Small` bit leaves `Holds` true while\n\
         `Witness.column` reads it and returns false past the last column. -/\n\
         \n\
         namespace BinaryJoltQed.Tests.Lane\n\nopen BinaryJoltQed.Lane\n\n\
         /-- Rust `lane_entry` for every column below 512, including unrouted columns. -/\n\
         private def entryTable : List (Option Entry) := [\n",
    );
    for column in 0..512 {
        let expected = option(lane_entry(column), |e| {
            format!("⟨.{:?}, {}, {}⟩", e.form, e.row, e.component)
        });
        let end_of_line = (column + 1).is_multiple_of(LANE_ROWS);
        let _ = write!(out, "{expected},{}", if end_of_line { '\n' } else { ' ' });
    }
    let _ = write!(out, "]\n\n-- keep: (d) entry agrees with Rust lane_entry for every column below 512\n#guard entryTable.zipIdx.all fun (e, c) => entry c == e\n\n/-- Bit `i` of Rust's coefficient word `k` is the coefficient of `x^k` at row `i`. -/\nprivate def packedRow (i : Fin {LANE_ROWS}) (coefficients : List (BitVec {LANE_ROWS})) : BitVec 128 :=\n  (BitVec.ofBoolListLE (coefficients.map (·.getLsbD i.val))).zeroExtend 128\n\n/-- Seeded witnesses with Rust Holds results, packed forms and residual, and reassembled words. -/\nprivate def seededTable : Array (Witness × Bool × List (List (BitVec {LANE_ROWS})) × (LaneWords × Witness)) := #[\n");
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    for index in 0..16 {
        let z = LaneWitness(std::array::from_fn(|_| rng.next_u64()));
        let values = z.lane_values();
        let residuals = values.residual();
        let packed = [values.a.as_slice(), &values.b, &values.c, &residuals];
        for row in 0..LANE_ROWS {
            let [a, b, c] = values.row(row).ok_or("lane row out of range")?;
            let raw = residuals.iter().enumerate().fold(0, |raw, (k, word)| {
                raw | (u128::from((word >> row) & 1) << k)
            });
            if raw != (a * b + c).to_raw() {
                return Err("packed lane residual differs from Rust field arithmetic".into());
            }
        }
        let forms = packed.map(|coefficients| words(coefficients.iter().copied()));
        let words = Words {
            lane_a: z.block(LaneBlock::LaneA),
            lane_b: z.block(LaneBlock::LaneB),
            lane_c: z.block(LaneBlock::LaneC),
            rd_residual: z.block(LaneBlock::RdResidual),
            ram_residual: z.block(LaneBlock::RamResidual),
            next_pc_residual: z.block(LaneBlock::NextPCResidual),
            control_residual: z.control_residual(),
            right_key_bit: u64::from(z.right_key_bit()),
            less_than: u64::from(z.less_than()),
            ..Words::default()
        };
        let (_, fixture) = assembly(&words)?;
        let _ = writeln!(
            out,
            "  ({}, {}, [{}], {fixture}), -- sample {index}",
            witness(z),
            values.holds(),
            forms.join(", ")
        );
    }
    let _ = writeln!(out, "]\n\n-- keep: (d) every seeded row matches Rust's three form values and packed field residual\n#guard seededTable.all fun (z, _, coefficients, _) => (List.finRange {LANE_ROWS}).all fun i =>\n  [value z .A i, value z .B i, value z .C i, (residual z i).toBitVec] == coefficients.map (packedRow i)\n\n-- keep: (d) Holds agrees with Rust holds for every seeded witness\n#guard seededTable.all fun (z, expected, _, _) => decide (Holds z) == expected\n\n-- keep: (d) seeded lane-word assembly agrees with Rust LaneWitness::assemble\n#guard seededTable.all fun (_, _, _, (w, z)) => w.witness == z\n");
    honest_vectors(&mut out)?;
    let last_residual = LaneWitness(
        LaneBlock::ALL.map(|b| u64::from(b == LaneBlock::NextPCResidual) << (LANE_ROWS - 1)),
    );
    let _ = writeln!(out, "-- keep: (e) Holds rejects a lone residual on the last row\n#guard decide (Holds {}) == {}\n",
        witness(last_residual), last_residual.lane_values().holds());
    let spare = LaneWitness(LaneBlock::ALL.map(|b| u64::from(b == LaneBlock::Small)));
    let end = LaneWitness::COLUMNS;
    let _ = writeln!(out, "-- keep: (c) a spare Small bit leaves Holds true, and (a) column reads it and returns false out of range\n#guard\n  let z : Witness := {}\n  decide (Holds z) == {} && z.column 0 == {} && z.column {end} == {}\n", witness(spare), spare.lane_values().holds(), spare.bit(0).unwrap_or(false), spare.bit(end).unwrap_or(false));
    out.push_str("end BinaryJoltQed.Tests.Lane\n");
    Ok(out)
}
