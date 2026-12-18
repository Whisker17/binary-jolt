//! Direct `TraceView` evaluation of canonical RV64I outer lane rows.

use crate::error::BinaryJoltProverError;
use crate::plane::DigitWord;
use binary_jolt_arith::bytecode::BytecodeRow;
use binary_jolt_arith::column::CONTROL_RESIDUAL_BITS;
use binary_jolt_arith::decode::{
    eval, load_form_for, shift_form, store_form_for, Rails, SourceParts, Sources, BRANCH_FORM,
};
use binary_jolt_arith::rows::LaneValues as ArithLaneValues;
use binary_jolt_arith::variant::Variant;
use binary_jolt_arith::{BaseWords, Configuration};
use binary_jolt_kernels::outer::lane_rows::{
    irregular_rows, IrregularRows, LaneSplit, IRREGULAR, LESS_THAN, RIGHT_KEY_BIT,
};
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_kernels::source::layout::{PackedFields, TraceLayout};
use rayon::prelude::*;

const CONTROL_MASK: u64 = (1_u64 << CONTROL_RESIDUAL_BITS) - 1;

#[derive(Clone, Copy)]
pub(super) struct FastRow {
    pub(super) fall_through_pc: u64,
    pub(super) imm: u64,
    pub(super) pc_plus_imm: u64,
    pub(super) variant: Variant,
    pub(super) exit_branch: bool,
}

#[derive(Clone, Copy)]
struct TraceChunkCols<'a> {
    rs1: &'a [u64],
    rs2: &'a [u64],
    rd_pre: &'a [u64],
    inc: &'a [u64],
    ram_read: &'a [u64],
    next_pc: &'a [u64],
}

#[inline(always)]
fn adder_lanes(l: u64, r: u64, s: u64) -> [u64; 3] {
    let carry = l ^ r ^ s;
    let carry_step = (carry & (u64::MAX >> 1)) ^ (carry >> 1) ^ ((carry & 1) << 63);
    [(r ^ s) & (u64::MAX >> 1), l ^ s, carry_step]
}

/// Fast path for regular cycles of common RV64I variants: reads only the
/// columns and digit fields needed by `row.variant` and verifies the exact same
/// residuals and regularity predicates as the general `Sources`/`eval` path.
/// Returns `None` on any irregular, straddling, or uncommon cycle so the caller
/// falls back to the general evaluator.
#[inline(always)]
fn fast_regular_lane<const ZICCLSM: bool, D: DigitWord>(
    offset: usize,
    digit: D,
    packed: PackedFields<'_, D>,
    cols: &TraceChunkCols<'_>,
    row: &FastRow,
    ap: bool,
) -> Option<([u64; 3], u8)> {
    const SIGN: u64 = 1_u64 << 63;
    let fields = packed.fields();
    let next_pc = cols.next_pc[offset];
    let ft = row.fall_through_pc;
    let imm = row.imm;

    match row.variant {
        Variant::ADD | Variant::SUB | Variant::ADDW | Variant::SUBW => {
            if next_pc != ft {
                return None;
            }
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            if matches!(row.variant, Variant::ADDW | Variant::SUBW) && rd != (rd as i32) as u64 {
                return None;
            }
            let rs1 = cols.rs1[offset];
            let rs2 = cols.rs2[offset];
            let lanes = match row.variant {
                Variant::ADD => adder_lanes(rs1, rs2 ^ imm, rd),
                Variant::SUB => adder_lanes(rs2, rd, rs1),
                Variant::ADDW => adder_lanes(rs1 << 32, (rs2 ^ imm) << 32, rd << 32),
                _ => adder_lanes(rs2 << 32, rd << 32, rs1 << 32),
            };
            (lanes[2] == (lanes[0] & lanes[1])).then_some((lanes, 0))
        }
        Variant::AND | Variant::OR | Variant::XOR => {
            if next_pc != ft {
                return None;
            }
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            let rs1 = cols.rs1[offset];
            let rs2 = cols.rs2[offset];
            let rhs = rs2 ^ imm;
            match row.variant {
                Variant::AND => (rd == (rs1 & rhs)).then_some(([rs1, rhs, rd], 0)),
                Variant::OR => {
                    let out = imm ^ rd ^ rs1 ^ rs2;
                    (out == (rs1 & rhs)).then_some(([rs1, rhs, out], 0))
                }
                _ => (rd == (rs1 ^ rhs)).then_some(([0; 3], 0)),
            }
        }
        // ADVICE binds RdWriteValue to itself and has no arithmetic rails.
        Variant::ADVICE => (next_pc == ft).then_some(([0; 3], 0)),
        Variant::AUIPC | Variant::JAL | Variant::JAL_X0 | Variant::NOOP => {
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            let (exp_rd, exp_pc) = match row.variant {
                Variant::AUIPC => (row.pc_plus_imm, ft),
                Variant::JAL => (ft, row.pc_plus_imm),
                Variant::JAL_X0 => (0, row.pc_plus_imm),
                _ => (0, ft),
            };
            (next_pc == exp_pc && rd == exp_rd).then_some(([0; 3], 0))
        }
        Variant::JALR | Variant::JALR_X0 => {
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            let expected_rd = if matches!(row.variant, Variant::JALR) {
                ft
            } else {
                0
            };
            if rd != expected_rd || (ap && (next_pc & 1) != 0) {
                return None;
            }
            let rs2 = cols.rs2[offset];
            let low_bit = u64::from(packed.read(fields.jalr_low_bit(), digit) != 0);
            let lanes = adder_lanes(rs2, imm, next_pc ^ low_bit);
            (lanes[2] == (lanes[0] & lanes[1])).then_some((lanes, 0))
        }
        Variant::SLL
        | Variant::SRL
        | Variant::SRA
        | Variant::SLLW
        | Variant::SRLW
        | Variant::SRAW => {
            if next_pc != ft {
                return None;
            }
            let pos = packed.read(fields.position(), digit) as u8;
            let rs1 = cols.rs1[offset];
            let rs2 = cols.rs2[offset];
            let is_word = matches!(row.variant, Variant::SLLW | Variant::SRLW | Variant::SRAW);
            let mask = if is_word { 31 } else { 63 };
            if pos != (((rs1 ^ imm) & mask) as u8) {
                return None;
            }
            let expected = match row.variant {
                Variant::SLL => rs2 << pos,
                Variant::SRL => rs2 >> pos,
                Variant::SRA => ((rs2 as i64) >> pos) as u64,
                Variant::SLLW => (((rs2 as u32) << pos) as i32) as u64,
                Variant::SRLW => (((rs2 as u32) >> pos) as i32) as u64,
                Variant::SRAW => ((rs2 as i32) >> pos) as u64,
                _ => return None,
            };
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            (rd == expected).then_some(([0; 3], 0))
        }
        Variant::LD
        | Variant::LW
        | Variant::LWU
        | Variant::LH
        | Variant::LHU
        | Variant::LB
        | Variant::LBU => {
            if next_pc != ft {
                return None;
            }
            let pos = packed.read(fields.position(), digit) as u8;
            let off = pos & 7;
            let width: u8 = match row.variant {
                Variant::LD => 8,
                Variant::LW | Variant::LWU => 4,
                Variant::LH | Variant::LHU => 2,
                _ => 1,
            };
            if off + width > 8 || (!ZICCLSM && (off & (width - 1)) != 0) {
                return None;
            }
            let ram_read = cols.ram_read[offset];
            let shifted = ram_read >> (off * 8);
            let expected = match row.variant {
                Variant::LD => ram_read,
                Variant::LW => (shifted as i32) as u64,
                Variant::LWU => u64::from(shifted as u32),
                Variant::LH => (shifted as i16) as u64,
                Variant::LHU => u64::from(shifted as u16),
                Variant::LB => (shifted as i8) as u64,
                Variant::LBU => u64::from(shifted as u8),
                _ => return None,
            };
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            if rd != expected {
                return None;
            }
            let rs2 = cols.rs2[offset];
            let ram_addr = (packed.read(fields.ram_index(), digit) << 3) | u64::from(off);
            let lanes = adder_lanes(rs2, imm, ram_addr);
            (lanes[2] == (lanes[0] & lanes[1])).then_some((lanes, 0))
        }
        Variant::SD | Variant::SW | Variant::SH | Variant::SB => {
            if next_pc != ft {
                return None;
            }
            let pos = packed.read(fields.position(), digit) as u8;
            let off = pos & 7;
            let (width, mask): (u8, u64) = match row.variant {
                Variant::SD => (8, u64::MAX),
                Variant::SW => (4, 0xffff_ffff),
                Variant::SH => (2, 0xffff),
                _ => (1, 0xff),
            };
            if off + width > 8 || (!ZICCLSM && (off & (width - 1)) != 0) {
                return None;
            }
            let ram_read = cols.ram_read[offset];
            let shift = off * 8;
            let store_inc = (ram_read ^ (cols.rd_pre[offset] << shift)) & (mask << shift);
            if cols.inc[offset] != store_inc {
                return None;
            }
            let rs2 = cols.rs2[offset];
            let ram_addr = (packed.read(fields.ram_index(), digit) << 3) | u64::from(off);
            let lanes = adder_lanes(rs2, imm, ram_addr);
            (lanes[2] == (lanes[0] & lanes[1])).then_some((lanes, 0))
        }
        Variant::BEQ
        | Variant::BNE
        | Variant::BLT
        | Variant::BGE
        | Variant::BLTU
        | Variant::BGEU
        | Variant::SLT
        | Variant::SLTU => {
            let pos = packed.read(fields.position(), digit) as u8;
            if pos >= 64 {
                return None;
            }
            let rd = cols.rd_pre[offset] ^ cols.inc[offset];
            let rs1 = cols.rs1[offset];
            let rs2 = cols.rs2[offset];
            let keys_differ = packed.read(fields.keys_differ(), digit) != 0;
            let (left_key, right_key, less_than, expected_pc, ok) = match row.variant {
                Variant::BEQ | Variant::BNE => {
                    let should_branch = packed.read(fields.should_branch(), digit) != 0;
                    let ctrl_ok = if matches!(row.variant, Variant::BEQ) {
                        should_branch != keys_differ
                    } else {
                        should_branch == keys_differ
                    };
                    let pc = if should_branch { row.pc_plus_imm } else { ft };
                    (rs1 ^ rs2, 0, false, pc, rd == 0 && ctrl_ok)
                }
                Variant::BLT | Variant::BGE => {
                    let should_branch = packed.read(fields.should_branch(), digit) != 0;
                    let pc = if should_branch { row.pc_plus_imm } else { ft };
                    let lt = if matches!(row.variant, Variant::BLT) {
                        should_branch
                    } else {
                        !should_branch
                    };
                    (rs1 ^ SIGN, rs2 ^ SIGN, lt, pc, rd == 0)
                }
                Variant::BLTU | Variant::BGEU => {
                    let should_branch = packed.read(fields.should_branch(), digit) != 0;
                    let pc = if should_branch { row.pc_plus_imm } else { ft };
                    let lt = if matches!(row.variant, Variant::BLTU) {
                        should_branch
                    } else {
                        !should_branch
                    };
                    (rs1, rs2, lt, pc, rd == 0)
                }
                Variant::SLT => (
                    rs1 ^ SIGN,
                    (rs2 ^ imm) ^ SIGN,
                    (rd & 1) != 0,
                    ft,
                    (rd & !1) == 0,
                ),
                Variant::SLTU => (rs1, rs2 ^ imm, (rd & 1) != 0, ft, (rd & !1) == 0),
                _ => return None,
            };
            if !ok || next_pc != expected_pc {
                return None;
            }
            let key_diff = left_key ^ right_key;
            let pos_bit = 1_u64 << pos;
            let right_key_bit = ((right_key >> pos) & 1) != 0;
            let lanes = [
                0_u64.wrapping_sub(u64::from(keys_differ)),
                (key_diff & (pos_bit - 1)) ^ pos_bit,
                key_diff,
            ];
            let valid = lanes[2] == (lanes[0] & lanes[1])
                && u64::from(less_than) == ((lanes[0] & 1) & u64::from(right_key_bit));
            valid.then_some((
                lanes,
                (u8::from(right_key_bit) * RIGHT_KEY_BIT) | (u8::from(less_than) * LESS_THAN),
            ))
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct BytecodeErr {
    cycle: usize,
    index: u64,
}

enum DirectOutcome {
    Regular([u64; 3], u8),
    Irregular(ArithLaneValues),
}

/// Evaluates one canonical cycle directly from checked `TraceView` digits,
/// base word columns, and compact 32-byte bytecode descriptors without per-cycle
/// `variant.line_for`, `BitsRow` popcounts, or error drop glue.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "direct checked trace columns avoid per-cycle BitsRow popcounts"
)]
fn direct_lane_outcome<const ZICCLSM: bool, D: DigitWord>(
    cycle: usize,
    offset: usize,
    digit: D,
    digits: &[D],
    packed: PackedFields<'_, D>,
    cols: &TraceChunkCols<'_>,
    columns: &[&[u64]; TraceLayout::TRACE_WORDS],
    bytecode: &[BytecodeRow],
    fast_rows: &[Option<FastRow>],
    config: Configuration,
    lowest_address: u64,
    control_xor: u64,
    control_and_not: u64,
) -> Result<DirectOutcome, BytecodeErr> {
    let fields = packed.fields();
    let index = packed.read(fields.bytecode_index(), digit);
    let idx = usize::try_from(index).map_err(|_| BytecodeErr { cycle, index })?;
    let row = fast_rows
        .get(idx)
        .and_then(|entry| entry.as_ref())
        .ok_or(BytecodeErr { cycle, index })?;
    if !row.exit_branch && (control_xor | control_and_not) == 0 {
        if let Some((lanes, flag)) =
            fast_regular_lane::<ZICCLSM, D>(offset, digit, packed, cols, row, config.ap())
        {
            return Ok(DirectOutcome::Regular(lanes, flag));
        }
    }
    general_lane_outcome::<ZICCLSM, D>(
        cycle,
        digits,
        packed,
        columns,
        bytecode,
        &bytecode[idx],
        *row,
        config,
        lowest_address,
        control_xor,
        control_and_not,
    )
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold fallback for irregular, straddling, exit-branch, and uncommon cycles"
)]
fn general_lane_outcome<const ZICCLSM: bool, D: DigitWord>(
    cycle: usize,
    digits: &[D],
    packed: PackedFields<'_, D>,
    columns: &[&[u64]; TraceLayout::TRACE_WORDS],
    bytecode: &[BytecodeRow],
    fetched: &BytecodeRow,
    row: FastRow,
    config: Configuration,
    lowest_address: u64,
    control_xor: u64,
    control_and_not: u64,
) -> Result<DirectOutcome, BytecodeErr> {
    let fields = packed.fields();
    let digit = digits[cycle];
    let variant = row.variant;
    let line = variant.line_for(config);
    let is_store = variant.is_store();
    let binds_store_value = variant.binds_store_value();
    let has_branch = line.branch.is_some();
    let inc = columns[TraceLayout::inc_word()][cycle];
    let rd_pre_value = columns[TraceLayout::rd_pre_value()][cycle];
    let mut base = BaseWords {
        rs1_value: columns[TraceLayout::rs1_value()][cycle],
        rs2_value: columns[TraceLayout::rs2_value()][cycle],
        rd_write_value: rd_pre_value ^ if is_store { 0 } else { inc },
        rd_pre_value,
        ram_read_value: columns[TraceLayout::ram_read_value()][cycle],
        next_pc: columns[TraceLayout::next_pc()][cycle],
        prev_address: 0,
        prev_ft2: 0,
    };
    if ZICCLSM {
        if cycle > 0 {
            base.prev_address = packed.ram_address(digits[cycle - 1]);
        }
        if cycle >= 2 {
            let prev_index = packed.read(fields.bytecode_index(), digits[cycle - 2]);
            base.prev_ft2 = usize::try_from(prev_index)
                .ok()
                .and_then(|i| bytecode.get(i))
                .ok_or(BytecodeErr {
                    cycle: cycle - 2,
                    index: prev_index,
                })?
                .fall_through_pc;
        }
    }
    let pos = packed.read(fields.position(), digit) as u8;
    let parts = SourceParts {
        inc,
        ram_index: packed.read(fields.ram_index(), digit),
        pos,
        keys_differ: packed.read(fields.keys_differ(), digit) != 0,
        should_branch: packed.read(fields.should_branch(), digit) != 0,
        jalr_low_bit: packed.read(fields.jalr_low_bit(), digit) != 0,
    };
    let src = Sources::from_parts(fetched, &base, parts, lowest_address);
    let (lanes, right_key_bit, less_than) = match line.rails {
        Rails::None => ([0; 3], false, false),
        Rails::Adder { left, right, sum } => {
            let l = eval(left, &src);
            let r = eval(right, &src);
            let s = eval(sum, &src);
            (adder_lanes(l, r, s), false, false)
        }
        Rails::And { left, right, out } => (
            [eval(left, &src), eval(right, &src), eval(out, &src)],
            false,
            false,
        ),
        Rails::Compare { keys, less_than } => {
            let (left_form, right_form) = keys.keys();
            let left_key = eval(left_form, &src);
            let right_key = eval(right_form, &src);
            let key_diff = left_key ^ right_key;
            let pos_bit = 1_u64 << pos;
            let key_diff_below = key_diff & (pos_bit - 1);
            let right_key_bit = ((right_key >> pos) & 1) != 0;
            let less_than = (eval(less_than, &src) & 1) != 0;
            (
                [
                    0_u64.wrapping_sub(u64::from(parts.keys_differ)),
                    key_diff_below ^ pos_bit,
                    key_diff,
                ],
                right_key_bit,
                less_than,
            )
        }
    };
    let shift_output = line
        .shift
        .and_then(|shift| shift_form(shift.kind, pos).ok())
        .map_or(0, |form| eval(form.terms(), &src));
    let byte_offset = pos & 7;
    let (load_output, store_inc) = match line.access.and_then(|access| access.kind) {
        Some(kind) if kind.is_store() => (
            0,
            store_form_for(kind, byte_offset, config)
                .ok()
                .map_or(0, |form| eval(form.terms(), &src)),
        ),
        Some(kind) => (
            load_form_for(kind, byte_offset, config)
                .ok()
                .map_or(0, |form| eval(form.terms(), &src)),
            0,
        ),
        None => (0, 0),
    };
    let branch_output = if has_branch && parts.should_branch {
        eval(BRANCH_FORM, &src)
    } else {
        0
    };
    let rd_expected = eval(line.rd_expected, &src) ^ shift_output ^ load_output;
    let mut next_pc_expected = eval(line.next_pc_expected, &src) ^ branch_output;
    if row.exit_branch {
        next_pc_expected ^= eval(BRANCH_FORM, &src);
    }
    let rd_residual = base.rd_write_value ^ rd_expected;
    let ram_residual = if binds_store_value { inc } else { 0 } ^ store_inc;
    let next_pc_residual = base.next_pc ^ next_pc_expected;
    let f0 = 1_u64 << byte_offset;
    let control_residual = ((eval(line.control, &src)
        ^ line.crossing_control.map_or(0, |c| c.evaluate(f0)))
        ^ control_xor)
        & !control_and_not;
    let is_regular =
        (rd_residual | ram_residual | next_pc_residual | (control_residual & CONTROL_MASK)) == 0
            && (!right_key_bit || lanes[0] == 0 || lanes[0] == u64::MAX)
            && lanes[2] == (lanes[0] & lanes[1])
            && u64::from(less_than) == ((lanes[0] & 1) & u64::from(right_key_bit));
    if is_regular {
        let flag = (u8::from(right_key_bit) * RIGHT_KEY_BIT) | (u8::from(less_than) * LESS_THAN);
        Ok(DirectOutcome::Regular(lanes, flag))
    } else {
        Ok(DirectOutcome::Irregular(ArithLaneValues::new(
            lanes,
            [rd_residual, ram_residual, next_pc_residual],
            control_residual,
            right_key_bit,
            less_than,
        )))
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "direct parallel lane split forwards checked trace columns and override parameters"
)]
pub(super) fn collect_direct<const ZICCLSM: bool, D: DigitWord>(
    cycles: usize,
    tail_start: Option<usize>,
    digits: &[D],
    packed: PackedFields<'_, D>,
    columns: &[&[u64]; TraceLayout::TRACE_WORDS],
    bytecode: &[BytecodeRow],
    fast_rows: &[Option<FastRow>],
    config: Configuration,
    lowest_address: u64,
    base_xor: u64,
    base_and_not: u64,
    override_xor: u64,
    overrides: Option<&CycleSupport>,
) -> Result<LaneSplit, BinaryJoltProverError> {
    let full_cols = TraceChunkCols {
        rs1: columns[TraceLayout::rs1_value()],
        rs2: columns[TraceLayout::rs2_value()],
        rd_pre: columns[TraceLayout::rd_pre_value()],
        inc: columns[TraceLayout::inc_word()],
        ram_read: columns[TraceLayout::ram_read_value()],
        next_pc: columns[TraceLayout::next_pc()],
    };
    let mut prefix = cycles;
    let mut tail_fill: Option<([u64; 3], u8)> = None;
    if let Some(tail_start) = tail_start {
        let history = if ZICCLSM { 2 } else { 0 };
        let safe_tail = tail_start.saturating_add(history);
        if safe_tail < cycles
            && cycles - safe_tail >= 64
            && overrides.is_none_or(|o| o.entries_in(safe_tail..cycles).next().is_none())
        {
            match direct_lane_outcome::<ZICCLSM, D>(
                safe_tail,
                safe_tail,
                digits[safe_tail],
                digits,
                packed,
                &full_cols,
                columns,
                bytecode,
                fast_rows,
                config,
                lowest_address,
                base_xor,
                base_and_not,
            )
            .map_err(|e| BinaryJoltProverError::InvalidBytecode {
                cycle: e.cycle,
                index: e.index,
            })? {
                DirectOutcome::Regular(word, flag) => {
                    prefix = safe_tail;
                    tail_fill = Some((word, flag));
                }
                DirectOutcome::Irregular(_) => {}
            }
        }
    }
    let mut words = vec![[0_u64; 3]; cycles];
    let mut flags = vec![0_u8; cycles];
    let chunk = prefix
        .div_ceil(rayon::current_num_threads().max(1) * 4)
        .max(1);
    let parts = words[..prefix]
        .par_chunks_mut(chunk)
        .zip(flags[..prefix].par_chunks_mut(chunk))
        .enumerate()
        .map(|(index, (w_chunk, f_chunk))| {
            let mut irregular: Vec<IrregularRows> = Vec::new();
            let first_cycle = index * chunk;
            let end = first_cycle + w_chunk.len();
            let chunk_digits = &digits[first_cycle..end];
            let chunk_cols = TraceChunkCols {
                rs1: &full_cols.rs1[first_cycle..end],
                rs2: &full_cols.rs2[first_cycle..end],
                rd_pre: &full_cols.rd_pre[first_cycle..end],
                inc: &full_cols.inc[first_cycle..end],
                ram_read: &full_cols.ram_read[first_cycle..end],
                next_pc: &full_cols.next_pc[first_cycle..end],
            };
            let mut write = |offset: usize, cycle: usize, outcome: DirectOutcome| match outcome {
                DirectOutcome::Regular(word, flag) => {
                    w_chunk[offset] = word;
                    f_chunk[offset] = flag;
                }
                DirectOutcome::Irregular(values) => {
                    w_chunk[offset] = [0; 3];
                    f_chunk[offset] = IRREGULAR;
                    irregular.push(irregular_rows(cycle, &values));
                }
            };
            let mut next = first_cycle;
            let mut crossings = overrides
                .into_iter()
                .flat_map(|support| support.entries_in(first_cycle..end));
            loop {
                let crossing = crossings.next();
                let stop = crossing.map_or(end, |(cycle, _)| cycle);
                for c in next..stop {
                    let offset = c - first_cycle;
                    let outcome = direct_lane_outcome::<ZICCLSM, D>(
                        c,
                        offset,
                        chunk_digits[offset],
                        digits,
                        packed,
                        &chunk_cols,
                        columns,
                        bytecode,
                        fast_rows,
                        config,
                        lowest_address,
                        base_xor,
                        base_and_not,
                    )?;
                    write(offset, c, outcome);
                }
                let Some((cycle, _)) = crossing else {
                    break;
                };
                let offset = cycle - first_cycle;
                let outcome = direct_lane_outcome::<ZICCLSM, D>(
                    cycle,
                    offset,
                    chunk_digits[offset],
                    digits,
                    packed,
                    &chunk_cols,
                    columns,
                    bytecode,
                    fast_rows,
                    config,
                    lowest_address,
                    override_xor,
                    base_and_not,
                )?;
                write(offset, cycle, outcome);
                next = cycle + 1;
            }
            Ok::<_, BytecodeErr>(irregular)
        })
        .collect::<Vec<_>>();
    let mut irregular = Vec::new();
    for part in parts {
        irregular.extend(part.map_err(|e| BinaryJoltProverError::InvalidBytecode {
            cycle: e.cycle,
            index: e.index,
        })?);
    }
    if let Some((tail_word, tail_flag)) = tail_fill {
        if tail_word != [0; 3] {
            words[prefix..]
                .par_chunks_mut(1 << 14)
                .for_each(|chunk| chunk.fill(tail_word));
        }
        if tail_flag != 0 {
            flags[prefix..]
                .par_chunks_mut(1 << 14)
                .for_each(|chunk| chunk.fill(tail_flag));
        }
    }
    Ok(LaneSplit {
        words,
        flags,
        irregular,
    })
}

// keep: (e) ADVICE permits arbitrary destination words but must still bind the next PC
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "small packed geometry")]
fn advice_checks_fall_through_with_nonzero_write() {
    use binary_jolt_arith::Layout;

    let layout = TraceLayout::new(&Layout::new(4, 4, 0).unwrap());
    let packed = layout.fields().packed::<u64>().unwrap();
    let cols = TraceChunkCols {
        rs1: &[17, 17],
        rs2: &[33, 33],
        rd_pre: &[15, 15],
        inc: &[0x1234, 0x1234],
        ram_read: &[0, 0],
        next_pc: &[8, 12],
    };
    let row = FastRow {
        fall_through_pc: 8,
        imm: 0,
        pc_plus_imm: 4,
        variant: Variant::ADVICE,
        exit_branch: false,
    };
    let read = |i| fast_regular_lane::<false, _>(i, 0, packed, &cols, &row, false);
    assert_eq!(read(0), Some(([0; 3], 0)));
    assert_eq!(read(1), None);
}
