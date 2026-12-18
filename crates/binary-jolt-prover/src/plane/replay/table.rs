use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use std::mem::size_of;

use binary_jolt_arith::{
    decode::SourceParts,
    family::binary::GfRecord,
    integer::MOpcode,
    variant::{BranchCondition, KeyKind},
    BitsBuilder, BitsRow, Bytecode, BytecodeRow, Chunk, CycleError, CycleFacts, Layout, Mode,
    Variant, WitnessError, FIXED_COLUMNS, MAX_CHUNKS, MAX_LOG_SHEETS, SHEET_COLUMNS, WORD_BYTES,
};
use binary_jolt_isa::GfPairWords;
use binary_jolt_kernels::{
    source::{
        layout::{DigitField, PackedFields},
        trace::TraceBuildError,
    },
    BinaryJoltKernelError,
};

use super::ReplayRegisters;
use crate::{
    error::{BinaryJoltProverError, FactField, PrecompileReplayError, PrecompileStream},
    plane::{CycleWords, DigitWord},
};

pub(super) const FLAG_OP_RS1: u8 = 1 << 0;
pub(super) const FLAG_OP_RS2: u8 = 1 << 1;
pub(super) const FLAG_OP_RD: u8 = 1 << 2;
pub(super) const FLAG_IS_STORE: u8 = 1 << 3;
pub(super) const FLAG_HAS_ACCESS: u8 = 1 << 4;
pub(super) const FLAG_HAS_PRECOMPILE_POS: u8 = 1 << 5;
pub(super) const FLAG_ROW_PAIR: u8 = 1 << 6;
pub(super) const FLAG_HAS_GF_MODE: u8 = 1 << 7;
pub(super) const INVALID_SELECTOR: u8 = u8::MAX;

const POS_FIXED_LUT: [u64; 64] = {
    const {
        assert!(FIXED_COLUMNS == 81);
        assert!(Layout::POS_RA[0].start() == 66 && Layout::POS_RA[0].bits() == 3);
        assert!(Layout::POS_RA[1].start() == 73 && Layout::POS_RA[1].bits() == 3);
    }
    let mut table = [0_u64; 64];
    let mut pos = 0;
    while pos < 64 {
        let lo = pos & 7;
        let hi = pos >> 3;
        let mut bits = 0_u64;
        if lo != 0 {
            bits |= 1_u64 << (lo + 1);
        }
        if hi != 0 {
            bits |= 1_u64 << (hi + 8);
        }
        table[pos] = bits;
        pos += 1;
    }
    table
};

#[derive(Clone, Copy, Default)]
struct RamFragment {
    shift: u8,
    mask: usize,
    offset: usize,
}

struct RamIndexLut {
    fragments: [RamFragment; MAX_CHUNKS],
    fragment_count: usize,
    table0: Vec<[u64; 3]>,
    table1: Vec<BitsRow>,
}

fn write_chunks(
    chunks: &[Chunk],
    sheet: usize,
    row: &mut BitsRow,
    mut index: u64,
) -> Result<(), BinaryJoltProverError> {
    for chunk in chunks {
        let width = chunk.bits();
        let digit = (index & ((1_u64 << width) - 1)) as u8;
        index >>= width;
        if usize::from(chunk.start()) / SHEET_COLUMNS == sheet {
            chunk
                .write_digit(row, digit)
                .map_err(|_| BinaryJoltProverError::OutputLayoutMismatch)?;
        }
    }
    Ok(())
}

impl RamIndexLut {
    fn new(layout: &Layout) -> Result<Self, BinaryJoltProverError> {
        const MAX_FRAGMENT_BITS: usize = 8;
        let two_sheets = layout.log_sheets() != 0;
        let chunks: &[Chunk] = layout.ram_ra();
        let mut fragments = [RamFragment::default(); MAX_CHUNKS];
        let mut fragment_count = 0;
        let mut table0 = Vec::new();
        let mut table1 = Vec::new();
        let mut push_fragment = |shift: usize, width: usize| -> Result<(), BinaryJoltProverError> {
            let offset = table0.len();
            let count = 1_usize << width;
            table0.reserve(count);
            if two_sheets {
                table1.reserve(count);
            }
            for value in 0..count as u64 {
                let mut row0 = [0; 4];
                write_chunks(chunks, 0, &mut row0, value << shift)?;
                table0.push([row0[1], row0[2], row0[3]]);
                if two_sheets {
                    let mut row1 = [0; 4];
                    write_chunks(chunks, 1, &mut row1, value << shift)?;
                    table1.push(row1);
                }
            }
            fragments[fragment_count] = RamFragment {
                shift: shift as u8,
                mask: count - 1,
                offset,
            };
            fragment_count += 1;
            Ok(())
        };
        let (mut shift, mut width) = (0, 0);
        for chunk in chunks {
            let bits = usize::from(chunk.bits());
            if width + bits > MAX_FRAGMENT_BITS {
                push_fragment(shift, width)?;
                shift += width;
                width = 0;
            }
            width += bits;
        }
        push_fragment(shift, width)?;
        Ok(Self {
            fragments,
            fragment_count,
            table0,
            table1,
        })
    }

    #[inline(always)]
    fn write<const SHEETS: usize>(&self, ram_index: u64, bits: &mut [BitsRow; SHEETS]) {
        if ram_index != 0 {
            for frag in &self.fragments[..self.fragment_count] {
                let idx = frag.offset + ((ram_index >> frag.shift) as usize & frag.mask);
                let e0 = self.table0[idx];
                bits[0][1] |= e0[0];
                bits[0][2] |= e0[1];
                bits[0][3] |= e0[2];
                if SHEETS > 1 {
                    let e1 = self.table1[idx];
                    bits[1][0] |= e1[0];
                    bits[1][1] |= e1[1];
                    bits[1][2] |= e1[2];
                    bits[1][3] |= e1[3];
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum FactOp {
    Plain,
    Access {
        width: u8,
    },
    Shift {
        mask: u8,
    },
    Compare {
        keys: KeyKind,
        branch: Option<BranchCondition>,
    },
    Jalr,
    M(MOpcode),
}

#[inline(always)]
fn pack_field<D: DigitWord>(field: DigitField, value: u64) -> D {
    D::from_u64(value & field.mask()) << field.shift()
}

#[derive(Clone, Copy)]
pub(super) struct FactEntry<D: DigitWord> {
    pub(super) bits0_hi: [u64; 3],
    pub(super) base_digit: D,
    pub(super) imm: u64,
    pub(super) pc: u64,
    pub(super) op: FactOp,
    pub(super) selector: u8,
    pub(super) rs1: u8,
    pub(super) rs2: u8,
    pub(super) rd: u8,
    pub(super) flags: u8,
}

pub(super) struct EncodedFact<D: DigitWord, const SHEETS: usize> {
    pub(super) inc: u64,
    pub(super) digits: D,
    pub(super) bits: [BitsRow; SHEETS],
    pub(super) integer_advice: Option<(MOpcode, u64)>,
}

/// Per-bytecode-row precomputed encoding table for canonical `CycleFacts` replay.
pub(super) struct FactTable<D: DigitWord> {
    entries: Vec<Option<FactEntry<D>>>,
    sheet1_bits: Vec<BitsRow>,
    ram_lut: RamIndexLut,
    ram_index_field: DigitField,
    position_field: DigitField,
    keys_differ_field: DigitField,
    should_branch_field: DigitField,
    jalr_low_bit_field: DigitField,
    ram_address_limit: u128,
    zicclsm: bool,
}

fn try_vec_exact<T>(len: usize) -> Result<Vec<T>, BinaryJoltProverError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len).map_err(|_| {
        BinaryJoltKernelError::from(TraceBuildError::AllocationSize {
            cycles: len,
            element_size: size_of::<T>(),
        })
    })?;
    Ok(vec)
}

impl<D: DigitWord> FactTable<D> {
    pub(super) fn new(
        layout: &Layout,
        bytecode: &Bytecode,
        fields: PackedFields<'_, D>,
    ) -> Result<Self, BinaryJoltProverError> {
        let _ = BitsBuilder::new(layout, bytecode)?;
        if layout.should_branch() != 64 || layout.jalr_low_bit() != 65 || layout.keys_differ() != 80
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let config = layout.configuration();
        let two_sheets = layout.log_sheets() != 0;
        let digit_fields = fields.fields();
        let bc_index_field = digit_fields.bytecode_index();
        let variant_field = digit_fields.variant();
        let bc_chunks = layout.bytecode_ra();
        let ram_lut = RamIndexLut::new(layout)?;
        let rows = bytecode.rows();
        let build_entry =
            |(bc_index, row): (usize, &BytecodeRow)|
             -> Result<(Option<FactEntry<D>>, BitsRow), BinaryJoltProverError> {
                let mut bits1 = [0; 4];
                let entry = if let Some(variant) = row.variant {
                    let mut bits0 = [0; 4];
                    write_chunks(bc_chunks, 0, &mut bits0, bc_index as u64)?;
                    if two_sheets {
                        write_chunks(bc_chunks, 1, &mut bits1, bc_index as u64)?;
                    }
                    let selector = config
                        .selector(variant)
                        .map_or(INVALID_SELECTOR, |sel| sel as u8);
                    let base_digit = if selector == INVALID_SELECTOR {
                        D::from_u64(0)
                    } else {
                        pack_field::<D>(bc_index_field, bc_index as u64)
                            | pack_field::<D>(variant_field, u64::from(selector))
                    };
                    let access = variant.line_for(config).access;
                    let shift = variant.shift();
                    let keys = variant.key_kind();
                    let jalr = matches!(variant, Variant::JALR | Variant::JALR_X0);
                    let m_op = row.mode.and_then(MOpcode::from_mode);
                    let op = if let Some(access) = access {
                        FactOp::Access {
                            width: access.width,
                        }
                    } else if let Some(shift) = shift {
                        FactOp::Shift {
                            mask: if shift.kind.is_word() { 31 } else { 63 },
                        }
                    } else if let Some(keys) = keys {
                        FactOp::Compare {
                            keys,
                            branch: variant.branch(),
                        }
                    } else if jalr {
                        FactOp::Jalr
                    } else if let Some(m_op) = m_op {
                        FactOp::M(m_op)
                    } else {
                        FactOp::Plain
                    };
                    let operands = variant.operands();
                    let mut flags = 0_u8;
                    if operands.rs1 {
                        flags |= FLAG_OP_RS1;
                    }
                    if operands.rs2 {
                        flags |= FLAG_OP_RS2;
                    }
                    if operands.rd {
                        flags |= FLAG_OP_RD;
                    }
                    if variant.is_store() {
                        flags |= FLAG_IS_STORE;
                    }
                    if variant.access().is_some() {
                        flags |= FLAG_HAS_ACCESS;
                    }
                    if row.variant == Some(Variant::ADVICE)
                        || matches!(row.mode, Some(Mode::Gf(_) | Mode::Cl(_)))
                        || row.call.is_some()
                        || row.tag.is_some()
                    {
                        flags |= FLAG_HAS_PRECOMPILE_POS;
                    }
                    if row.pair {
                        flags |= FLAG_ROW_PAIR;
                    }
                    if matches!(row.mode, Some(Mode::Gf(_))) {
                        flags |= FLAG_HAS_GF_MODE;
                    }
                    Some(FactEntry {
                        bits0_hi: [bits0[1], bits0[2], bits0[3]],
                        base_digit,
                        imm: row.imm,
                        pc: row.pc,
                        op,
                        selector,
                        rs1: row.rs1,
                        rs2: row.rs2,
                        rd: row.rd,
                        flags,
                    })
                } else {
                    None
                };
                Ok((entry, bits1))
            };
        const PAR_CHUNK: usize = 4096;
        let mut entries = try_vec_exact(rows.len())?;
        let mut sheet1_bits = if two_sheets {
            try_vec_exact(rows.len())?
        } else {
            Vec::new()
        };
        if rows.len() >= (1 << 14) && rayon::current_num_threads() > 1 {
            entries.resize(rows.len(), None);
            if two_sheets {
                sheet1_bits.resize(rows.len(), [0; 4]);
                rows.par_chunks(PAR_CHUNK)
                    .zip(entries.par_chunks_mut(PAR_CHUNK))
                    .zip(sheet1_bits.par_chunks_mut(PAR_CHUNK))
                    .enumerate()
                    .try_for_each(|(chunk_idx, ((row_chunk, entry_chunk), sheet1_chunk))| {
                        let base = chunk_idx * PAR_CHUNK;
                        for (offset, ((row, entry_slot), sheet1_slot)) in row_chunk
                            .iter()
                            .zip(entry_chunk.iter_mut())
                            .zip(sheet1_chunk.iter_mut())
                            .enumerate()
                        {
                            let (entry, bits1) = build_entry((base + offset, row))?;
                            *entry_slot = entry;
                            *sheet1_slot = bits1;
                        }
                        Ok::<_, BinaryJoltProverError>(())
                    })?;
            } else {
                rows.par_chunks(PAR_CHUNK)
                    .zip(entries.par_chunks_mut(PAR_CHUNK))
                    .enumerate()
                    .try_for_each(|(chunk_idx, (row_chunk, entry_chunk))| {
                        let base = chunk_idx * PAR_CHUNK;
                        for (offset, (row, entry_slot)) in
                            row_chunk.iter().zip(entry_chunk.iter_mut()).enumerate()
                        {
                            let (entry, _) = build_entry((base + offset, row))?;
                            *entry_slot = entry;
                        }
                        Ok::<_, BinaryJoltProverError>(())
                    })?;
            }
        } else {
            for pair in rows.iter().enumerate() {
                let (entry, bits1) = build_entry(pair)?;
                entries.push(entry);
                if two_sheets {
                    sheet1_bits.push(bits1);
                }
            }
        }
        Ok(Self {
            entries,
            sheet1_bits,
            ram_lut,
            ram_index_field: digit_fields.ram_index(),
            position_field: digit_fields.position(),
            keys_differ_field: digit_fields.keys_differ(),
            should_branch_field: digit_fields.should_branch(),
            jalr_low_bit_field: digit_fields.jalr_low_bit(),
            ram_address_limit: u128::from(WORD_BYTES) << layout.log_K_ram(),
            zicclsm: config.zicclsm(),
        })
    }

    #[inline(always)]
    pub(super) fn entries(&self) -> &[Option<FactEntry<D>>] {
        &self.entries
    }

    #[inline(always)]
    pub(super) fn encode_fact<const SHEETS: usize>(
        &self,
        cycle: usize,
        index: usize,
        entry: &FactEntry<D>,
        fact: &CycleFacts,
    ) -> Result<EncodedFact<D, SHEETS>, BinaryJoltProverError> {
        const { assert!(SHEETS > 0 && SHEETS <= 1 << MAX_LOG_SHEETS) };
        let inc = if entry.flags & FLAG_IS_STORE != 0 {
            fact.ram_pre_value ^ fact.ram_post_value
        } else {
            fact.rd_pre_value ^ fact.rd_post_value
        };
        let mut bits = [[0_u64; 4]; SHEETS];
        bits[0] = [inc, entry.bits0_hi[0], entry.bits0_hi[1], entry.bits0_hi[2]];
        if SHEETS > 1 {
            bits[1] = self.sheet1_bits[index];
        }
        let mut digits = entry.base_digit;
        let mut integer_advice = None;

        match entry.op {
            FactOp::Plain => {}
            FactOp::Access { width } => {
                let relative_address = fact.rs2_value.wrapping_add(entry.imm);
                if u128::from(relative_address) >= self.ram_address_limit {
                    return Err(CycleError {
                        cycle,
                        error: WitnessError::AddressOutsideRam { relative_address },
                    }
                    .into());
                }
                if !self.zicclsm && !relative_address.is_multiple_of(u64::from(width)) {
                    return Err(CycleError {
                        cycle,
                        error: WitnessError::UnalignedAccess {
                            relative_address,
                            width,
                        },
                    }
                    .into());
                }
                let expected = relative_address / WORD_BYTES;
                if expected != fact.ram_word_index {
                    return Err(CycleError {
                        cycle,
                        error: WitnessError::RamWordIndexMismatch {
                            expected,
                            found: fact.ram_word_index,
                        },
                    }
                    .into());
                }
                let pos = (relative_address & 7) as u8;
                self.ram_lut.write(expected, &mut bits);
                bits[0][1] |= POS_FIXED_LUT[usize::from(pos)];
                digits = digits
                    | pack_field(self.ram_index_field, expected)
                    | pack_field(self.position_field, u64::from(pos));
            }
            FactOp::Shift { mask } => {
                let pos = ((fact.rs1_value ^ entry.imm) & u64::from(mask)) as u8;
                bits[0][1] |= POS_FIXED_LUT[usize::from(pos)];
                digits = digits | pack_field(self.position_field, u64::from(pos));
            }
            FactOp::Compare { keys, branch } => {
                let (left, right) = match keys {
                    KeyKind::SignedRs2 => (
                        fact.rs1_value ^ (1_u64 << 63),
                        fact.rs2_value ^ (1_u64 << 63),
                    ),
                    KeyKind::SignedCombined => (
                        fact.rs1_value ^ (1_u64 << 63),
                        (fact.rs2_value ^ entry.imm) ^ (1_u64 << 63),
                    ),
                    KeyKind::UnsignedRs2 => (fact.rs1_value, fact.rs2_value),
                    KeyKind::UnsignedCombined => (fact.rs1_value, fact.rs2_value ^ entry.imm),
                    KeyKind::Equality => (fact.rs1_value ^ fact.rs2_value, 0),
                };
                let diff = left ^ right;
                let keys_differ = diff != 0;
                let pos = if keys_differ { diff.ilog2() as u8 } else { 0 };
                let should_branch = if let Some(branch) = branch {
                    let less = keys_differ && ((right >> pos) & 1 != 0);
                    match branch {
                        BranchCondition::Equal => !keys_differ,
                        BranchCondition::NotEqual => keys_differ,
                        BranchCondition::Less => less,
                        BranchCondition::NotLess => !less,
                    }
                } else {
                    false
                };
                bits[0][1] |= u64::from(should_branch)
                    | POS_FIXED_LUT[usize::from(pos)]
                    | (u64::from(keys_differ) << 16);
                digits = digits
                    | pack_field(self.position_field, u64::from(pos))
                    | pack_field(self.keys_differ_field, u64::from(keys_differ))
                    | pack_field(self.should_branch_field, u64::from(should_branch));
            }
            FactOp::Jalr => {
                let jalr_low_bit = fact.rs2_value.wrapping_add(entry.imm) & 1 != 0;
                bits[0][1] |= u64::from(jalr_low_bit) << 1;
                digits = digits | pack_field(self.jalr_low_bit_field, u64::from(jalr_low_bit));
            }
            FactOp::M(op) => {
                let record = op.encode(fact.rs1_value, fact.rs2_value);
                let mut parts = SourceParts {
                    inc: 0,
                    ram_index: 0,
                    pos: 0,
                    keys_differ: false,
                    should_branch: false,
                    jalr_low_bit: false,
                };
                record.write_trace_fields(&mut parts);
                integer_advice = Some((op, record.advice));
                bits[0][1] |= u64::from(parts.should_branch)
                    | (u64::from(parts.jalr_low_bit) << 1)
                    | POS_FIXED_LUT[usize::from(parts.pos & 63)]
                    | (u64::from(parts.keys_differ) << 16);
                digits = digits
                    | pack_field(self.position_field, u64::from(parts.pos))
                    | pack_field(self.keys_differ_field, u64::from(parts.keys_differ))
                    | pack_field(self.should_branch_field, u64::from(parts.should_branch))
                    | pack_field(self.jalr_low_bit_field, u64::from(parts.jalr_low_bit));
            }
        }

        if entry.selector == INVALID_SELECTOR {
            return Err(BinaryJoltProverError::InvalidBytecode {
                cycle,
                index: u64::from(fact.bytecode_index),
            });
        }
        Ok(EncodedFact {
            inc,
            digits,
            bits,
            integer_advice,
        })
    }
}

#[cold]
#[inline(never)]
pub(super) fn fact_operand_mismatch(
    cycle: usize,
    flags: u8,
    rs1_value: u64,
    rs2_value: u64,
    rd_pre_value: u64,
    fact: &CycleFacts,
) -> BinaryJoltProverError {
    if flags & FLAG_OP_RS1 != 0 && rs1_value != fact.rs1_value {
        BinaryJoltProverError::FactMismatch {
            cycle,
            field: FactField::Rs1Value,
            expected: rs1_value,
            found: fact.rs1_value,
        }
    } else if flags & FLAG_OP_RS2 != 0 && rs2_value != fact.rs2_value {
        BinaryJoltProverError::FactMismatch {
            cycle,
            field: FactField::Rs2Value,
            expected: rs2_value,
            found: fact.rs2_value,
        }
    } else {
        BinaryJoltProverError::FactMismatch {
            cycle,
            field: FactField::RdPreValue,
            expected: rd_pre_value,
            found: fact.rd_pre_value,
        }
    }
}

#[cold]
#[inline(never)]
pub(super) fn eval_gf_pair(
    row: &BytecodeRow,
    cycle: usize,
    word: &CycleWords,
    registers: &ReplayRegisters,
    captured: Option<GfPairWords>,
) -> Result<Option<GfPairWords>, BinaryJoltProverError> {
    let Some(Mode::Gf(flavour)) = row.mode else {
        return Ok(None);
    };
    let read = |register: u8| {
        registers
            .get(usize::from(register))
            .copied()
            .ok_or(BinaryJoltProverError::Register { register })
    };
    let [rs1_hi, rs2_hi, rd_hi_pre] = [read(row.rs1 ^ 1)?, read(row.rs2 ^ 1)?, read(row.rd ^ 1)?];
    if let Some(captured) = captured {
        if [captured.rs1_hi, captured.rs2_hi, captured.rd_hi_pre] != [rs1_hi, rs2_hi, rd_hi_pre] {
            return Err(PrecompileReplayError::Row {
                stream: PrecompileStream::Gf,
                cycle,
            }
            .into());
        }
        Ok(Some(captured))
    } else {
        let cycle = cycle as u64;
        let record = GfRecord::from_registers(
            cycle,
            flavour,
            [word.rs1_value, word.rs2_value, word.rd_pre_value],
            [rs1_hi, rs2_hi, rd_hi_pre],
        )?;
        Ok(Some(GfPairWords {
            cycle,
            rs1_hi,
            rs2_hi,
            rd_hi_pre,
            rd_hi_post: rd_hi_pre ^ record.high_increment(),
        }))
    }
}
