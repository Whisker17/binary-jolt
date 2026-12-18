//! The Rust side of `Tests/Protocol/Bytecode.lean`: four synthetic bytecode tables and one
//! codec-only fixture, Rust's packed sheet of each (`Codec::encode`), the five bytecode folds and
//! the final-row weight $\mathrm{eq}(f,a_{\rm bc})$ at seeded points (the
//! `BytecodeWeights::from_columns` call of
//! `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` and
//! `BytecodeReadAddress::eq_final`, `bytecode_read.rs::eq_final`), the checked final row at chosen
//! final PCs (`check_final_pc`, through `BytecodeReadAddress::new`), and the halt predicate at
//! the final row (`HaltSuccessor::row_value`, `public/bytecode/halt.rs::row_value`).
//!
//! Every row of tables `A` through `D` stores `PCPlusImm` canonically: $\mathrm{pc}+\mathrm{imm}$
//! when a relation reads it and $\mathrm{pc}$ otherwise (`Codec::reads_pc_plus_imm`). Table `A`
//! has 128 rows: a short program lowered by `Bytecode::preprocess` (with a load to `x0`), one
//! seeded row per `rv64i` variant, and invalid rows. Tables `B` (16 rows, base 0), `C` (8 rows
//! ending at $2^{64}$) and `D` (8 rows across $2^{32}$) are synthetic: they put the `PCPlusImm`
//! window and the PC geometry at both ends of the address space and at a carry across bit 32,
//! and `D` holds both halts. Canonical rows reach window positions 0, 1 and 2 there; no
//! normalized row reaches position 3 in these layouts, since a PC lies within $4\cdot2^b$ bytes
//! of the base and an offset is below $2^{31}$. The codec fixture `W` therefore assigns four
//! `PCPlusImm` targets directly, one per window position, in `JAL` rows that `Codec::encode`
//! accepts; it is a codec-only fixture, compared only through the packed sheet.

use std::error::Error;

use binary_jolt_arith::{
    BitsRow, Bytecode, BytecodeRow, Codec, Configuration, KindSelector, Layout, Variant,
};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::ids::{BytecodeAddressDerived, DerivedId};
use binary_jolt_verifier::public::bytecode::{packed_bytecode_columns, HaltSuccessor};
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, BytecodeReadAddressChallenges, BytecodeReadAddressOutputClaims,
    BytecodeReadPoints,
};
use jolt_field::F128;
use jolt_riscv::{
    NormalizedOperands, SourceInstruction, SourceInstructionKind as Kind, SourceInstructionRow,
};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::expr_tests::sample;

/// The ChaCha seed of the synthetic rows and the field points.
const PROTOCOL_BYTECODE_SEED: u64 = 0x6279_7465_636f_6465;

/// The base-path configuration.
const RV64I: Configuration = Configuration::RV64I;

/// The trace exponent of the cycle points that `BytecodeReadPoints` needs; the folds do not
/// read them.
const CYCLE_VARIABLES: usize = 3;

/// The coordinates of the slot point $x$ (Rust `SHORT_VARIABLES`).
const SLOT_VARIABLES: usize = 17;

/// The coordinates of the register point $a_{\rm reg}$ for `rv64i`.
const REGISTER_VARIABLES: usize = 5;

/// One public bytecode table and the codec parameters that encode it.
pub(crate) struct Table {
    /// The Lean name suffix of the table.
    pub(crate) name: &'static str,
    /// Rust `Codec::lowest_address`, the lowest RAM byte address $L$.
    pub(crate) lowest: u64,
    /// Rust `Codec::pc_base`, the PC of row 0.
    pub(crate) pc_base: u64,
    /// The bytecode exponent $b$; `rows` has $2^b$ entries.
    pub(crate) log_k: usize,
    /// The RAM exponent of the Lean layout of the table; the register point is its top five
    /// coordinates.
    pub(crate) log_ram: usize,
    /// Every row, invalid ones included, at PC `pc_base + 4k`.
    pub(crate) rows: Vec<BytecodeRow>,
    /// A short description of each row, for the Lean comments.
    pub(crate) labels: Vec<String>,
    /// Whether every row is canonical, so the table is a premise of an `EvalContext`; false for
    /// the codec fixture, which is compared only through the packed sheet.
    pub(crate) admitted: bool,
}

impl Table {
    /// Rust's layout of the table: `Layout::new` at its bytecode and RAM exponents and lowest
    /// address, which picks the chunk widths (`chunk_counts` and `balanced_widths`,
    /// `crates/binary-jolt-arith/src/layout.rs::new_with_configuration`).
    pub(crate) fn layout(&self) -> Result<Layout, Box<dyn Error>> {
        Ok(Layout::new(self.log_k, self.log_ram, self.lowest)?)
    }

    /// The codec of the table, as `stages/memory/bytecode/verify.rs::finish` builds it.
    pub(crate) fn codec(&self) -> Codec {
        Codec::for_configuration(RV64I, self.lowest, self.pc_base)
    }

    /// Rust's packed sheet: `Codec::encode` of every row, as `encode_bytecode` does
    /// (`crates/binary-jolt-verifier/src/program.rs::encode_bytecode`) through the `encode_rows!`
    /// loop, which calls `encode` on each row (`program.rs::encode_rows`).
    pub(crate) fn sheet(&self) -> Result<Vec<BitsRow>, Box<dyn Error>> {
        let codec = self.codec();
        self.rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                codec
                    .encode(row)
                    .map_err(|error| format!("table {} row {index}: {error}", self.name).into())
            })
            .collect()
    }

    /// The number of rows through the last valid one (Rust `Bytecode::extent`).
    pub(crate) fn extent(&self) -> u64 {
        self.rows
            .iter()
            .rposition(|row| row.variant.is_some())
            .map_or(0, |index| index as u64 + 1)
    }

    /// The PC of row `index`, modulo $2^{64}$.
    pub(crate) fn pc(&self, index: u64) -> u64 {
        self.pc_base.wrapping_add(4 * index)
    }

    /// Places `row` at `index`, with its PC and fall-through PC set from the geometry.
    fn put(&mut self, index: usize, mut row: BytecodeRow, label: String) -> Result<(), String> {
        let pc = self.pc(index as u64);
        row.pc = pc;
        row.fall_through_pc = pc.wrapping_add(4);
        let slot = self
            .rows
            .get_mut(index)
            .ok_or(format!("table {} has no row {index}", self.name))?;
        *slot = row;
        if let Some(text) = self.labels.get_mut(index) {
            *text = label;
        }
        Ok(())
    }
}

/// An empty table of $2^{b}$ invalid rows.
fn empty(name: &'static str, lowest: u64, pc_base: u64, log_k: usize, log_ram: usize) -> Table {
    Table {
        name,
        lowest,
        pc_base,
        log_k,
        log_ram,
        rows: vec![BytecodeRow::default(); 1 << log_k],
        labels: vec!["invalid".to_owned(); 1 << log_k],
        admitted: true,
    }
}

/// A row of `variant` at `pc` with these fields; `pc_plus_imm` is `pc + imm`, made canonical by
/// Rust's `BytecodeRow::canonicalize_pc_plus_imm`
/// (`crates/binary-jolt-arith/src/bytecode/row.rs::canonicalize_pc_plus_imm`), which stores `pc`
/// when no relation reads it.
fn row(variant: Variant, pc: u64, registers: [u8; 3], imm: u64) -> BytecodeRow {
    let [rs1, rs2, rd] = registers;
    let mut row = BytecodeRow {
        variant: Some(variant),
        pc,
        imm,
        fall_through_pc: pc.wrapping_add(4),
        pc_plus_imm: pc.wrapping_add(imm),
        rs1,
        rs2,
        rd,
        ..BytecodeRow::default()
    };
    row.canonicalize_pc_plus_imm(RV64I);
    row
}

/// The normalized immediate of an access at signed offset `raw` from address zero: `raw - L`.
fn access(raw: i64, lowest: u64) -> u64 {
    (raw as u64).wrapping_sub(lowest)
}

/// A seeded row of `variant`: seeded registers, an access offset in $[-2048,2048)$ for an access
/// variant and a seeded sign-extended 32-bit immediate otherwise.
fn seeded(rng: &mut ChaCha8Rng, variant: Variant, pc: u64, lowest: u64) -> BytecodeRow {
    let registers = [0; 3].map(|_| (rng.next_u32() % 32) as u8);
    let imm = if variant.line_for(RV64I).access.is_some() {
        access(i64::from(rng.next_u32() % 4096) - 2048, lowest)
    } else {
        rng.next_u32() as i32 as i64 as u64
    };
    row(variant, pc, registers, imm)
}

/// `row` with its `PCPlusImm` high word set to `high` and a seeded low word: a row that
/// `Codec::encode` accepts when `row` reads `PCPlusImm`, but not a normalized one.
fn windowed(rng: &mut ChaCha8Rng, mut row: BytecodeRow, high: u32) -> BytecodeRow {
    row.pc_plus_imm = u64::from(high) << 32 | u64::from(rng.next_u32() & !3);
    row
}

/// One source instruction at `pc`.
fn source(
    kind: Kind,
    pc: u64,
    [rd, rs1, rs2]: [Option<u8>; 3],
    imm: i128,
) -> Result<SourceInstruction, Box<dyn Error>> {
    Ok(SourceInstruction::new(
        kind,
        SourceInstructionRow {
            address: usize::try_from(pc)?,
            operands: NormalizedOperands { rs1, rs2, rd, imm },
            ..SourceInstructionRow::default()
        },
    ))
}

/// The program of table `A`, one instruction per word from `pc_base`, with a hole at word 8.
/// Its loads and stores put the access immediate's high word at $U$ and at $U+1$; `BNE` reads
/// `PCPlusImm` at window position 1 and `BEQ` at position 0. The `LD` to `x0` at word 18 lowers
/// to `LOAD8_X0`, which has no access-kind digit.
const PROGRAM: [(usize, Kind, [Option<u8>; 3], i128); 18] = [
    (0, Kind::ADDI, [Some(5), Some(0), None], 16),
    (1, Kind::LD, [Some(6), Some(5), None], 2047),
    (2, Kind::SD, [None, Some(5), Some(6)], -2048),
    (3, Kind::LBU, [Some(7), Some(5), None], 0),
    (4, Kind::SLLI, [Some(7), Some(7), None], 3),
    (5, Kind::SRAI, [Some(8), Some(7), None], 63 | 0x400),
    (6, Kind::SLTU, [Some(9), Some(7), Some(8)], 0),
    (7, Kind::BNE, [None, Some(9), Some(0)], -16),
    (9, Kind::LUI, [Some(10), None, None], -524_288 << 12),
    (10, Kind::AUIPC, [Some(11), None, None], 1 << 12),
    (11, Kind::JAL, [Some(1), None, None], 8),
    (12, Kind::JALR, [Some(0), Some(1), None], 0),
    (13, Kind::SW, [None, Some(5), Some(6)], 4),
    (14, Kind::BEQ, [None, Some(6), Some(7)], -4096),
    (15, Kind::ADDIW, [Some(12), Some(6), None], -1),
    (16, Kind::SRLW, [Some(13), Some(12), Some(6)], 0),
    (17, Kind::JoltSuccess, [None, None, None], 0),
    (18, Kind::LD, [Some(0), Some(5), None], -8),
];

/// The first row of table `A` after the program.
const SYNTHETIC_START: usize = 20;

/// Table `A`: $L=\mathtt{0x400}$, so $U=\mathtt{0xffffffff}$ and $U+1$ wraps to zero, and
/// $\mathrm{pc}_{\rm base}=2^{32}$, so window position 0 is high word 0. The seeded rows have
/// seeded register names, so they are encodable rows but not all normalized ones.
fn table_a(rng: &mut ChaCha8Rng) -> Result<Table, Box<dyn Error>> {
    let (lowest, pc_base) = (0x400, 1 << 32);
    let mut table = empty("A", lowest, pc_base, 7, 7);
    let instructions = PROGRAM
        .iter()
        .map(|&(word, kind, operands, imm)| source(kind, table.pc(word as u64), operands, imm))
        .collect::<Result<Vec<_>, _>>()?;
    let bytecode = Bytecode::preprocess(&instructions, &table.layout()?)?;
    if bytecode.pc_base() != pc_base {
        return Err("the program of table A does not start at its base".into());
    }
    for &(word, kind, ..) in &PROGRAM {
        let lowered = *bytecode.rows().get(word).ok_or("short table")?;
        table.put(word, lowered, format!("program: {}", kind.canonical_name()))?;
    }
    for (index, variant) in (SYNTHETIC_START..).zip(RV64I.variants()) {
        let pc = table.pc(index as u64);
        table.put(
            index,
            seeded(rng, variant, pc, lowest),
            format!("{variant:?}"),
        )?;
    }
    Ok(table)
}

/// Table `B`: $\mathrm{pc}_{\rm base}=0$, so window position 0 wraps to high word
/// `0xffffffff`, and $L=2^{32}+\mathtt{0x400}$, so $U=\mathtt{0xfffffffe}$.
fn table_b(rng: &mut ChaCha8Rng) -> Result<Table, Box<dyn Error>> {
    let lowest = (1 << 32) + 0x400;
    let mut t = empty("B", lowest, 0, 4, 6);
    let pc = |k: u64| 4 * k;
    t.put(
        0,
        row(Variant::JAL, pc(0), [0, 0, 1], (-8_i64) as u64),
        "JAL to -8: window position 0, wrapped".into(),
    )?;
    t.put(
        1,
        row(Variant::LD, pc(1), [5, 0, 6], access(2047, lowest)),
        "LD at offset 2047: U+1".into(),
    )?;
    t.put(
        3,
        row(Variant::SD, pc(3), [5, 6, 0], access(-2048, lowest)),
        "SD at offset -2048: U".into(),
    )?;
    t.put(
        4,
        row(Variant::ADD, pc(4), [0, 0, 7], u64::MAX),
        "ADD with immediate -1: sign_nonmem".into(),
    )?;
    t.put(
        5,
        row(Variant::BEQ, pc(5), [6, 7, 0], 8),
        "BEQ +8: window position 1".into(),
    )?;
    t.put(6, seeded(rng, Variant::SRA, pc(6), lowest), "SRA".into())?;
    t.put(
        8,
        row(Variant::AUIPC, pc(8), [0, 0, 2], 0x7fff_f000),
        "AUIPC +0x7ffff000: window position 1".into(),
    )?;
    t.put(
        9,
        row(Variant::BLTU, pc(9), [3, 4, 0], 8),
        "BLTU +8: window position 1".into(),
    )?;
    t.put(
        10,
        seeded(rng, Variant::SLTU, pc(10), lowest),
        "SLTU".into(),
    )?;
    t.put(
        11,
        row(Variant::LBU, pc(11), [0, 0, 9], access(0, lowest)),
        "LBU at address 0: U".into(),
    )?;
    t.put(
        13,
        row(Variant::SUCCESS, pc(13), [0, 0, 0], 0),
        "SUCCESS".into(),
    )?;
    Ok(t)
}

/// Table `C`: the eight rows end at $2^{64}$, so the high word is $H=\mathtt{0xffffffff}$,
/// window position 2 wraps to high word 0, and the last row's fall-through PC wraps to zero.
/// $L=2^{31}$, so $U=\mathtt{0xffffffff}$.
fn table_c(rng: &mut ChaCha8Rng) -> Result<Table, Box<dyn Error>> {
    let lowest = 1 << 31;
    let pc_base = 0_u64.wrapping_sub(32);
    let mut t = empty("C", lowest, pc_base, 3, 6);
    let pc = |k: u64| pc_base.wrapping_add(4 * k);
    t.put(
        0,
        row(Variant::JAL, pc(0), [0, 0, 1], 64),
        "JAL +64: window position 2, wrapped".into(),
    )?;
    t.put(
        1,
        row(Variant::BNE, pc(1), [1, 2, 0], (-4096_i64) as u64),
        "BNE -4096: window position 1".into(),
    )?;
    t.put(
        3,
        row(Variant::LW, pc(3), [5, 0, 6], access(-4, lowest)),
        "LW at offset -4: U".into(),
    )?;
    t.put(
        4,
        row(Variant::AUIPC, pc(4), [0, 0, 3], (-0x8000_0000_i64) as u64),
        "AUIPC -2^31: window position 1".into(),
    )?;
    t.put(
        5,
        row(Variant::BGE, pc(5), [3, 4, 0], 8),
        "BGE +8: window position 1, target at the last row".into(),
    )?;
    t.put(6, seeded(rng, Variant::SLL, pc(6), lowest), "SLL".into())?;
    t.put(
        7,
        row(Variant::SUCCESS, pc(7), [0, 0, 0], 0),
        "SUCCESS: fall-through PC wraps to 0".into(),
    )?;
    Ok(t)
}

/// Table `D`: $\mathrm{pc}_{\rm base}=2^{32}-16$, so the PC carries across bit 32 between
/// rows 3 and 4 (row 3's fall-through PC is $2^{32}$), a forward `JAL` reaches window position
/// 2 without wrapping, a backward `BNE` from above $2^{32}$ reads position 1, and row 2 is a
/// hole inside the extent. Rows 6 and 7 are the two halts, `EBREAK` and `SUCCESS`.
/// $L=\mathtt{0x400}$.
fn table_d(rng: &mut ChaCha8Rng) -> Result<Table, Box<dyn Error>> {
    let lowest = 0x400;
    let pc_base = (1_u64 << 32) - 16;
    let mut t = empty("D", lowest, pc_base, 3, 6);
    let pc = |k: u64| pc_base + 4 * k;
    t.put(
        0,
        row(Variant::BEQ, pc(0), [1, 2, 0], 8),
        "BEQ +8: window position 1".into(),
    )?;
    t.put(
        1,
        row(Variant::JAL, pc(1), [0, 0, 1], 16),
        "JAL +16: window position 2, across 2^32".into(),
    )?;
    t.put(
        3,
        row(Variant::ADD, pc(3), [4, 0, 5], (-2048_i64) as u64),
        "ADD with immediate -2048: fall-through PC 2^32".into(),
    )?;
    t.put(
        4,
        row(Variant::BNE, pc(4), [5, 6, 0], (-8_i64) as u64),
        "BNE -8 at 2^32: window position 1, below 2^32".into(),
    )?;
    t.put(5, seeded(rng, Variant::SW, pc(5), lowest), "SW".into())?;
    t.put(
        6,
        row(Variant::EBREAK, pc(6), [0, 0, 0], 0),
        "EBREAK".into(),
    )?;
    t.put(
        7,
        row(Variant::SUCCESS, pc(7), [0, 0, 0], 0),
        "SUCCESS".into(),
    )?;
    Ok(t)
}

/// The codec-only fixture `W`: four `JAL` rows at $\mathrm{pc}_{\rm base}=2^{32}$ whose
/// `PCPlusImm` targets are assigned directly, with window high word $H-1+d$ at position $d$ and a
/// seeded low word. Rust's codec compares only the high word with the window and writes the low
/// word as given (`crates/binary-jolt-arith/src/codec.rs::encode`), so it accepts all four rows.
/// None is canonical: the position-1 target shares the high word of $\mathrm{pc}+\mathrm{imm}$ but
/// not its low word.
fn table_w(rng: &mut ChaCha8Rng) -> Result<Table, Box<dyn Error>> {
    let pc_base = 1_u64 << 32;
    let mut t = empty("W", 0x400, pc_base, 2, 6);
    t.admitted = false;
    let high = (pc_base >> 32) as u32;
    for d in 0..4 {
        let pc = t.pc(u64::from(d));
        let jal = windowed(rng, row(Variant::JAL, pc, [0, 0, 1], 8), high - 1 + d);
        t.put(
            d as usize,
            jal,
            format!("JAL, PCPlusImm window position {d}"),
        )?;
    }
    Ok(t)
}

/// The tables, drawn from one seeded stream: the synthetic tables `A` through `D`, then the codec
/// fixture `W`.
pub(crate) fn tables(rng: &mut ChaCha8Rng) -> Result<[Table; 5], Box<dyn Error>> {
    Ok([
        table_a(rng)?,
        table_b(rng)?,
        table_c(rng)?,
        table_d(rng)?,
        table_w(rng)?,
    ])
}

/// The Lean fields of a valid row that Rust derives from its variant: the selector position
/// and the shift, access and key digits, and the branch and store flags
/// (`Configuration::selector`, `Configuration::kind_digit`).
pub(crate) struct Digits {
    pub(crate) selector: usize,
    pub(crate) shift: Option<usize>,
    pub(crate) access: Option<usize>,
    pub(crate) key: Option<usize>,
    pub(crate) branch: bool,
    pub(crate) store: bool,
}

/// The `Digits` of `variant` under `rv64i`. Cost: one `digits_for`.
pub(crate) fn digits(variant: Variant) -> Result<Digits, String> {
    digits_for(RV64I, variant)
}

/// The `Digits` of `variant` under `configuration`. Cost: one `Configuration::selector` (a scan of
/// the 48-variant catalogue); one `format!` of the error message, which `ok_or` builds even when
/// the selector exists; and five `Configuration::kind_digit` calls
/// (`crates/binary-jolt-arith/src/configuration.rs::Configuration::kind_digit`), each one line
/// construction from the fixed tables, plus a base-line lookup for the key digit
/// (`Variant::key_kind`) and for the store digit (`Variant::is_store`) and, for the access digit, a
/// scan of the at most 14 access kinds.
pub(crate) fn digits_for(configuration: Configuration, variant: Variant) -> Result<Digits, String> {
    Ok(Digits {
        selector: configuration
            .selector(variant)
            .ok_or(format!("{variant:?} is not a variant of {configuration:?}"))?,
        shift: configuration.kind_digit(variant, KindSelector::Shift),
        access: configuration.kind_digit(variant, KindSelector::Access),
        key: configuration.kind_digit(variant, KindSelector::Key),
        branch: configuration
            .kind_digit(variant, KindSelector::Branch)
            .is_some(),
        store: configuration
            .kind_digit(variant, KindSelector::Store)
            .is_some(),
    })
}

/// The Lean constructors of `BytecodeChallenge` that `rv64i` draws, in Rust's draw order.
pub(crate) const CHALLENGES: [&str; 17] = [
    "imm",
    "fallThroughPC",
    "pcPlusImm",
    "pc",
    "variant",
    "shiftKind",
    "accessKind",
    "keyKind",
    "branch",
    "rs1Ra",
    "rs2Ra",
    "rdWaRead",
    "rdWaWrite",
    "store",
    "entry",
    "next",
    "kappa",
];

/// Seeded points and challenges, and Rust's five folds of one table at them.
pub(crate) struct Folds {
    /// The slot point $x$.
    pub(crate) x: Vec<F128>,
    /// The RAM address point; its top five coordinates are $a_{\rm reg}$.
    pub(crate) a_ram: Vec<F128>,
    /// The cycle points $r_3,r_4,r_5$.
    pub(crate) cycles: [Vec<F128>; 3],
    /// The bytecode address point $a_{\rm bc}$.
    pub(crate) a_bc: Vec<F128>,
    /// The challenges, in `CHALLENGES` order.
    pub(crate) challenges: [F128; 17],
    /// Router, read, val, entry and next folds (`CycleWeight` order).
    pub(crate) values: [F128; 5],
    /// The final-row weight $\mathrm{eq}(f,a_{\rm bc})$ at the last valid row's PC, Rust's
    /// `EqFinal` derived value.
    pub(crate) eq_final: F128,
}

/// `n` seeded field elements.
fn point(rng: &mut ChaCha8Rng, n: usize) -> Vec<F128> {
    (0..n).map(|_| sample(rng)).collect()
}

/// The `BytecodeReadPoints` of `x`, the register point and the cycle points.
fn read_points(
    x: &[F128],
    a_reg: &[F128],
    [r_3, r_4, r_5]: &[Vec<F128>; 3],
) -> Result<BytecodeReadPoints<F128>, Box<dyn Error>> {
    Ok(BytecodeReadPoints::new(
        x,
        a_reg.to_vec(),
        r_3.clone(),
        r_4.clone(),
        r_5.clone(),
    )?)
}

/// The final PC the fold relation is built with: the last valid row.
fn last_valid_pc(table: &Table) -> u64 {
    table.pc(table.extent().saturating_sub(1))
}

/// Rust's five folds of `table` at seeded points, as
/// `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::reduce_stream`
/// and `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::finish` compute
/// them: the packed columns at $a_{\rm bc}$ (`packed_bytecode_columns`), then
/// `BytecodeReadAddress::public_weights` and the folds. Both this generator and the verifier
/// call `crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns`.
pub(crate) fn folds(table: &Table, rng: &mut ChaCha8Rng) -> Result<Folds, Box<dyn Error>> {
    let x = point(rng, SLOT_VARIABLES);
    let a_ram = point(rng, table.log_ram);
    let a_reg = a_ram
        .get(table.log_ram - REGISTER_VARIABLES..)
        .ok_or("the RAM point is shorter than the register point")?;
    let cycles = [0; 3].map(|_| point(rng, CYCLE_VARIABLES));
    let a_bc = point(rng, table.log_k);
    let challenges: [F128; 17] = [0; 17].map(|_| sample(rng));
    let [imm, fall_through_pc, pc_plus_imm, pc, variant, shift_kind, access_kind, key_kind, branch, rs1_ra, rs2_ra, rd_wa_read, rd_wa_write, store, entry, next, kappa] =
        challenges;
    let coefficients = BytecodeReadAddressChallenges {
        imm,
        fall_through_pc,
        pc_plus_imm,
        pc,
        variant,
        shift_kind,
        access_kind,
        key_kind,
        branch,
        rs1_ra,
        rs2_ra,
        rd_wa_read,
        rd_wa_write,
        store,
        entry,
        next,
        kappa,
        exit: None,
        family: Vec::new(),
        capture: None,
        straddle: None,
    };
    let relation = BytecodeReadAddress::new(
        table.pc_base,
        table.log_k,
        read_points(&x, a_reg, &cycles)?,
        table.pc_base,
        last_valid_pc(table),
        RV64I,
        table.extent(),
    )?;
    let weights = relation.public_weights(&coefficients)?;
    let columns = packed_bytecode_columns(&table.sheet()?, &a_bc, RV64I)?;
    let values = weights.from_columns(&columns, &table.codec(), &a_bc)?;
    let eq_final = relation.derive_output_term(
        &DerivedId::BytecodeReadAddress(BytecodeAddressDerived::EqFinal),
        &Default::default(),
        &BytecodeReadAddressOutputClaims {
            address_claim: a_bc.clone(),
            columns: vec![a_bc.clone()],
        },
        &coefficients,
    )?;
    Ok(Folds {
        x,
        a_ram,
        cycles,
        a_bc,
        challenges,
        values,
        eq_final,
    })
}

/// The outcome a final-row case expects of `check_final_pc`.
#[derive(Clone, Copy)]
pub(crate) enum Expect {
    /// The checked row index.
    Row(usize),
    /// `FinalPcMisaligned`.
    Misaligned,
    /// `FinalPcBelowBase`.
    BelowBase,
    /// `FinalPcPastRange`.
    PastRange,
}

/// One final-row case: a description, the final PC and the expected outcome.
pub(crate) struct FinalCase {
    pub(crate) label: &'static str,
    pub(crate) final_pc: u64,
    pub(crate) expect: Expect,
}

/// The final-row cases of `table`: aligned at the last valid row, misaligned, below the base
/// (or, when the base is 0, the largest aligned PC), at the last row, and one row past it
/// (which wraps to 0 when the rows end at $2^{64}$).
pub(crate) fn final_cases(table: &Table) -> Vec<FinalCase> {
    let rows = 1_u64 << table.log_k;
    let last = table.extent().saturating_sub(1);
    let mut cases = vec![
        FinalCase {
            label: "aligned, at the last valid row",
            final_pc: table.pc(last),
            expect: Expect::Row(last as usize),
        },
        FinalCase {
            label: "misaligned",
            final_pc: table.pc(last).wrapping_add(2),
            expect: Expect::Misaligned,
        },
        FinalCase {
            label: "at the last row",
            final_pc: table.pc(rows - 1),
            expect: Expect::Row(rows as usize - 1),
        },
    ];
    cases.push(if table.pc_base == 0 {
        FinalCase {
            label: "the largest aligned PC, past the last row",
            final_pc: u64::MAX - 3,
            expect: Expect::PastRange,
        }
    } else {
        FinalCase {
            label: "one row below the base",
            final_pc: table.pc_base - 4,
            expect: Expect::BelowBase,
        }
    });
    let past = table.pc(rows);
    cases.push(FinalCase {
        label: if past < table.pc_base {
            "one row past the last row, which wraps to 0, below the base"
        } else {
            "one row past the last row"
        },
        final_pc: past,
        expect: if past < table.pc_base {
            Expect::BelowBase
        } else {
            Expect::PastRange
        },
    });
    cases
}

/// Rust's checked final row of `final_pc` on `table`: `BytecodeReadAddress::new` (aperture and
/// `check_final_pc`), then `final_index`.
fn rust_final_index(
    table: &Table,
    final_pc: u64,
) -> Result<Result<usize, BinaryJoltVerifierError>, Box<dyn Error>> {
    Bytecode::check_aperture(table.pc_base, table.extent(), table.log_k, RV64I)?;
    let mut rng = ChaCha8Rng::seed_from_u64(PROTOCOL_BYTECODE_SEED);
    let x = point(&mut rng, SLOT_VARIABLES);
    let a_reg = point(&mut rng, REGISTER_VARIABLES);
    let cycles = [0; 3].map(|_| point(&mut rng, CYCLE_VARIABLES));
    let outcome = BytecodeReadAddress::new(
        table.pc_base,
        table.log_k,
        read_points(&x, &a_reg, &cycles)?,
        table.pc_base,
        final_pc,
        RV64I,
        table.extent(),
    );
    Ok(match outcome {
        Ok(relation) => Ok(relation.final_index()?),
        Err(error) => Err(error),
    })
}

/// Rust's checked final row of `case` on `table`: `Some` index, or `None` with the error
/// text. Fails unless the outcome is the one the case expects.
pub(crate) fn final_row(table: &Table, case: &FinalCase) -> Result<Option<usize>, Box<dyn Error>> {
    let (final_pc, pc_base) = (case.final_pc, table.pc_base);
    let expected = match case.expect {
        Expect::Row(index) => Ok(index),
        Expect::Misaligned => Err(BinaryJoltVerifierError::FinalPcMisaligned { final_pc }),
        Expect::BelowBase => Err(BinaryJoltVerifierError::FinalPcBelowBase { final_pc, pc_base }),
        Expect::PastRange => Err(BinaryJoltVerifierError::FinalPcPastRange {
            final_pc,
            pc_base,
            log_K_bytecode: table.log_k,
        }),
    };
    match (rust_final_index(table, final_pc)?, expected) {
        (Ok(index), Ok(expected)) if index == expected => Ok(Some(index)),
        (Err(error), Err(expected)) if error.to_string() == expected.to_string() => Ok(None),
        (actual, expected) => Err(format!(
            "table {} final PC {final_pc:#x} ({}): Rust gives {actual:?}, the case expects \
             {expected:?}",
            table.name, case.label
        )
        .into()),
    }
}

/// One halt case: a description, the final PC, the panic bit, and whether the case expects
/// Rust to accept the final row as the halt the panic bit claims.
pub(crate) struct HaltCase {
    pub(crate) label: String,
    pub(crate) final_pc: u64,
    pub(crate) panic: bool,
    pub(crate) accepts: bool,
    /// The checked final row, which every case has: the cases differ only in the halt check.
    pub(crate) index: usize,
}

/// The halt cases of a synthetic table, at in-range aligned final PCs: the first `SUCCESS` row
/// with panic bit 0 and with panic bit 1, the first `EBREAK` row with panic bit 1, the first
/// valid row that is no halt with panic bit 0, and the first invalid row inside the extent
/// (an in-range hole) with panic bit 0. A table lacks the cases whose row it lacks.
pub(crate) fn halt_cases(table: &Table) -> Vec<HaltCase> {
    let extent = usize::try_from(table.extent()).unwrap_or(usize::MAX);
    let first = |wanted: fn(Option<Variant>) -> bool| {
        table
            .rows
            .iter()
            .take(extent)
            .position(|row| wanted(row.variant))
    };
    let mut cases = Vec::new();
    let mut push = |index: Option<usize>, panic: bool, accepts: bool, label: &str| {
        if let Some(index) = index {
            cases.push(HaltCase {
                label: format!("{label}, row {index}, panic bit {}", u8::from(panic)),
                final_pc: table.pc(index as u64),
                panic,
                accepts,
                index,
            });
        }
    };
    let success = first(|v| v == Some(Variant::SUCCESS));
    push(success, false, true, "success: the SUCCESS row");
    push(success, true, false, "wrong halt kind: the SUCCESS row");
    push(
        first(|v| v == Some(Variant::EBREAK)),
        true,
        true,
        "panic: the EBREAK row",
    );
    push(
        first(|v| v.is_some_and(|v| !matches!(v, Variant::SUCCESS | Variant::EBREAK))),
        false,
        false,
        "wrong halt row: a valid row that is no halt",
    );
    push(
        first(|v| v.is_none()),
        false,
        false,
        "in-range hole: an invalid row inside the extent",
    );
    cases
}

/// Checks a halt case against Rust: the final PC passes `check_final_pc` at the case's row, and
/// `HaltSuccessor::row_value` of that row, the test oracle, is 1 exactly when the case accepts.
/// The verifier's `check_public_halt` calls `HaltSuccessor::matches_encoded` on the packed row
/// instead (`stages/memory/bytecode/verify.rs::check_public_halt`), which this check does not call.
pub(crate) fn check_halt(table: &Table, case: &HaltCase) -> Result<(), Box<dyn Error>> {
    let index = rust_final_index(table, case.final_pc)?.map_err(|error| {
        format!(
            "table {} ({}): check_final_pc rejects: {error}",
            table.name, case.label
        )
    })?;
    let row = table.rows.get(index).ok_or("final index past the table")?;
    let accepts = HaltSuccessor::row_value(row, case.panic) == 1;
    if index != case.index || accepts != case.accepts {
        return Err(format!(
            "table {} ({}): Rust gives row {index}, halt {accepts}; the case expects row {}, \
             halt {}",
            table.name, case.label, case.index, case.accepts
        )
        .into());
    }
    Ok(())
}

/// A fresh stream at the seed of this test file.
pub(crate) fn stream() -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(PROTOCOL_BYTECODE_SEED)
}
