use rayon::prelude::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use std::mem::size_of;
#[cfg(feature = "test-utils")]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use binary_jolt_arith::{
    bytecode::Mode,
    decode::SourceParts,
    integer::MOpcode,
    variant::{AccessKind, BranchCondition, KeyKind},
    BitsBuilder, BitsRow, Bytecode, BytecodeRow, Chunk, CycleError, CycleFacts, Layout, Variant,
    WitnessError, FIXED_COLUMNS, MAX_CHUNKS, SHEET_COLUMNS, WORD_BYTES,
};
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::{
    source::{
        layout::{DigitField, DigitPacker, PackedFields},
        trace::TraceBuildError,
    },
    BinaryJoltKernelError,
};
use binary_jolt_tracer::segment::{
    ColumnRows, ExpandEvent, ExpandStep, ExpanderIdentity, FragmentExpander,
};

use super::CommittedRow;
use crate::{
    continuation::ChunkingError,
    error::BinaryJoltProverError,
    plane::{CycleWords, DigitWord, PrecompileCycles},
};

pub(super) type EncodedSidecar = (Option<(MOpcode, u64)>, Option<ExpandPortEvent>);

pub(super) enum ExpandPortEvent {
    Call(PortCycle),
    Straddle {
        is_store: bool,
        first_address: u64,
        pre: [u64; 2],
        deltas: Option<[u64; 2]>,
    },
}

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
    two_sheets: bool,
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
        Self::from_chunks(layout.ram_ra(), layout.log_sheets() != 0)
    }

    fn from_chunks(chunks: &[Chunk], two_sheets: bool) -> Result<Self, BinaryJoltProverError> {
        const MAX_FRAGMENT_BITS: usize = 8;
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
            two_sheets,
        })
    }

    #[inline(always)]
    fn write(&self, ram_index: u64, bits0: &mut BitsRow, bits1: &mut BitsRow) {
        if ram_index != 0 {
            for frag in &self.fragments[..self.fragment_count] {
                let idx = frag.offset + ((ram_index >> frag.shift) as usize & frag.mask);
                let e0 = self.table0[idx];
                bits0[1] |= e0[0];
                bits0[2] |= e0[1];
                bits0[3] |= e0[2];
                if self.two_sheets {
                    let e1 = self.table1[idx];
                    bits1[0] |= e1[0];
                    bits1[1] |= e1[1];
                    bits1[2] |= e1[2];
                    bits1[3] |= e1[3];
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct UnpackedRow {
    pub(super) inc: u64,
    pub(super) bc_index: u64,
    pub(super) ram_index: u64,
    pub(super) pos: u8,
    pub(super) keys_differ: bool,
    pub(super) should_branch: bool,
    pub(super) jalr_low_bit: bool,
}

pub(super) struct RowBitEncoder {
    bc_lut: RamIndexLut,
    ram_lut: RamIndexLut,
    two_sheets: bool,
}

impl RowBitEncoder {
    pub(super) fn new(layout: &Layout) -> Result<Self, BinaryJoltProverError> {
        if layout.should_branch() != 64 || layout.jalr_low_bit() != 65 || layout.keys_differ() != 80
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let two_sheets = layout.log_sheets() != 0;
        Ok(Self {
            bc_lut: RamIndexLut::from_chunks(layout.bytecode_ra(), two_sheets)?,
            ram_lut: RamIndexLut::from_chunks(layout.ram_ra(), two_sheets)?,
            two_sheets,
        })
    }

    pub(super) const fn two_sheets(&self) -> bool {
        self.two_sheets
    }

    #[inline(always)]
    pub(super) fn encode(&self, row: UnpackedRow) -> (BitsRow, BitsRow) {
        let mut bits0 = [
            row.inc,
            u64::from(row.should_branch)
                | (u64::from(row.jalr_low_bit) << 1)
                | POS_FIXED_LUT[usize::from(row.pos & 63)]
                | (u64::from(row.keys_differ) << 16),
            0,
            0,
        ];
        let mut bits1 = [0; 4];
        self.bc_lut.write(row.bc_index, &mut bits0, &mut bits1);
        self.ram_lut.write(row.ram_index, &mut bits0, &mut bits1);
        (bits0, bits1)
    }
}

#[derive(Clone, Copy)]
enum RegSource {
    Zero,
    Rs1,
    Rs2,
    Rd,
}

#[inline(always)]
fn resolve_reg(
    reg: u8,
    op_rs1: Option<u8>,
    op_rs2: Option<u8>,
    op_rd: Option<u8>,
) -> Option<RegSource> {
    if reg == 0 {
        Some(RegSource::Zero)
    } else if op_rs1 == Some(reg) {
        Some(RegSource::Rs1)
    } else if op_rs2 == Some(reg) {
        Some(RegSource::Rs2)
    } else if op_rd == Some(reg) {
        Some(RegSource::Rd)
    } else {
        None
    }
}

#[inline(always)]
fn read_reg_code(code: u16, step: &ExpandStep) -> u64 {
    match code {
        0 => 0,
        1 => step.rs1_value,
        2 => step.rs2_value,
        _ => step.rd_pre_value,
    }
}

const FLAG_VALID: u16 = 1 << 0;
const FLAG_IS_STORE: u16 = 1 << 1;
const FLAG_HAS_ACCESS: u16 = 1 << 2;
const FLAG_HAS_PRECOMPILE_POS: u16 = 1 << 3;
const RS1_SHIFT: u16 = 4;
const RS2_SHIFT: u16 = 6;
const RD_SHIFT: u16 = 8;

#[inline(always)]
fn reg_code(src: RegSource) -> u16 {
    match src {
        RegSource::Zero => 0,
        RegSource::Rs1 => 1,
        RegSource::Rs2 => 2,
        RegSource::Rd => 3,
    }
}

#[derive(Clone, Copy)]
enum ExpandOp {
    Plain,
    Access {
        width: u8,
        straddle_kind: Option<AccessKind>,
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
struct ExpandEntry<D: DigitWord> {
    bits0_hi: [u64; 3],
    base_digit: D,
    imm: u64,
    bytecode_index: u32,
    op: ExpandOp,
    selector: u8,
    flags: u16,
}

impl<D: DigitWord> ExpandEntry<D> {
    #[inline(always)]
    fn invalid() -> Self {
        Self {
            bits0_hi: [0; 3],
            base_digit: D::from_u64(0),
            imm: 0,
            bytecode_index: 0,
            op: ExpandOp::Plain,
            selector: 0,
            flags: 0,
        }
    }

    #[inline(always)]
    const fn is_valid(&self) -> bool {
        self.flags & FLAG_VALID != 0
    }

    #[inline(always)]
    const fn is_store(&self) -> bool {
        self.flags & FLAG_IS_STORE != 0
    }

    #[inline(always)]
    const fn has_access(&self) -> bool {
        self.flags & FLAG_HAS_ACCESS != 0
    }

    #[inline(always)]
    const fn has_precompile_pos(&self) -> bool {
        self.flags & FLAG_HAS_PRECOMPILE_POS != 0
    }

    #[inline(always)]
    const fn rs1_code(&self) -> u16 {
        (self.flags >> RS1_SHIFT) & 3
    }

    #[inline(always)]
    const fn rs2_code(&self) -> u16 {
        (self.flags >> RS2_SHIFT) & 3
    }

    #[inline(always)]
    const fn rd_code(&self) -> u16 {
        (self.flags >> RD_SHIFT) & 3
    }
}

pub(super) struct CachedTableData<D: DigitWord> {
    entries: Vec<ExpandEntry<D>>,
    sheet1_bits: Vec<BitsRow>,
    ram_lut: RamIndexLut,
    packer: DigitPacker<D>,
    ram_index_field: DigitField,
    position_field: DigitField,
    keys_differ_field: DigitField,
    should_branch_field: DigitField,
    jalr_low_bit_field: DigitField,
    lowest_address: u64,
    ram_address_limit: u128,
    zicclsm: bool,
    two_sheets: bool,
}

pub(super) struct ExpandCacheKey {
    expander: ExpanderIdentity,
    bytecode: Weak<Bytecode>,
    layout: Layout,
}

impl ExpandCacheKey {
    fn matches(
        &self,
        expander: &FragmentExpander,
        bytecode: &Arc<Bytecode>,
        layout: &Layout,
    ) -> bool {
        self.layout == *layout
            && self.expander.matches(expander)
            && self
                .bytecode
                .upgrade()
                .is_some_and(|cached| Arc::ptr_eq(&cached, bytecode))
    }
}

pub(super) type CacheSlot<D> = Mutex<Option<(ExpandCacheKey, Arc<CachedTableData<D>>)>>;

#[cfg(feature = "test-utils")]
static LIVE_EXPAND_TABLE_CACHES: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "test-utils")]
pub(crate) fn expand_table_caches_empty() -> bool {
    LIVE_EXPAND_TABLE_CACHES.load(Ordering::Acquire) == 0
}

/// Request-scoped expansion-table cache shared across chunks and streaming
/// batches of one execution, dropped when the execution ends.
#[cfg_attr(not(feature = "test-utils"), derive(Default))]
pub(in crate::continuation::scout) struct ExpandTableCache {
    narrow: CacheSlot<u64>,
    wide: CacheSlot<u128>,
}

#[cfg(feature = "test-utils")]
impl Default for ExpandTableCache {
    fn default() -> Self {
        let _ = LIVE_EXPAND_TABLE_CACHES.fetch_add(1, Ordering::AcqRel);
        Self {
            narrow: Mutex::new(None),
            wide: Mutex::new(None),
        }
    }
}

#[cfg(feature = "test-utils")]
impl Drop for ExpandTableCache {
    fn drop(&mut self) {
        let _ = LIVE_EXPAND_TABLE_CACHES.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(super) trait ExpandCacheSlot: DigitWord {
    fn cache_slot(cache: &ExpandTableCache) -> &CacheSlot<Self>;
}

impl ExpandCacheSlot for u64 {
    fn cache_slot(cache: &ExpandTableCache) -> &CacheSlot<Self> {
        &cache.narrow
    }
}

impl ExpandCacheSlot for u128 {
    fn cache_slot(cache: &ExpandTableCache) -> &CacheSlot<Self> {
        &cache.wide
    }
}

pub(super) struct ExpandTable<'a, D: DigitWord> {
    data: Arc<CachedTableData<D>>,
    layout: &'a Layout,
    bytecode: &'a Bytecode,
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

impl<'a, D: ExpandCacheSlot> ExpandTable<'a, D> {
    pub(super) fn get_or_build(
        cache: &ExpandTableCache,
        layout: &'a Layout,
        bytecode: &'a Arc<Bytecode>,
        fields: PackedFields<'_, D>,
        expander: &FragmentExpander,
    ) -> Result<Self, BinaryJoltProverError> {
        if let Ok(guard) = D::cache_slot(cache).lock() {
            if let Some((key, data)) = guard.as_ref() {
                if key.matches(expander, bytecode, layout) {
                    return Ok(Self {
                        data: Arc::clone(data),
                        layout,
                        bytecode: bytecode.as_ref(),
                    });
                }
            }
        }
        let data = Arc::new(Self::build_data(
            layout,
            bytecode.as_ref(),
            fields,
            expander,
        )?);
        if let Ok(mut guard) = D::cache_slot(cache).lock() {
            *guard = Some((
                ExpandCacheKey {
                    expander: expander.identity(),
                    bytecode: Arc::downgrade(bytecode),
                    layout: layout.clone(),
                },
                Arc::clone(&data),
            ));
        }
        Ok(Self {
            data,
            layout,
            bytecode: bytecode.as_ref(),
        })
    }

    fn build_data(
        layout: &Layout,
        bytecode: &Bytecode,
        fields: PackedFields<'_, D>,
        expander: &FragmentExpander,
    ) -> Result<CachedTableData<D>, BinaryJoltProverError> {
        // Validate the layout/bytecode contract once (matches BitsBuilder::new).
        let _ = BitsBuilder::new(layout, bytecode)?;
        let config = layout.configuration();
        let two_sheets = layout.log_sheets() != 0;
        if layout.should_branch() != 64 || layout.jalr_low_bit() != 65 || layout.keys_differ() != 80
        {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        let digit_fields = fields.fields();
        let packer = fields.packer();
        let bc_index_field = digit_fields.bytecode_index();
        let variant_field = digit_fields.variant();
        let bc_chunks = layout.bytecode_ra();
        let ram_lut = RamIndexLut::new(layout)?;
        let rows = bytecode.rows();
        let build_entry = |(pc, op_rs1, op_rs2, op_rd): (
            u64,
            Option<u8>,
            Option<u8>,
            Option<u8>,
        )|
         -> Result<(ExpandEntry<D>, BitsRow), BinaryJoltProverError> {
            let mut bits1 = [0; 4];
            let entry = (|| -> Result<ExpandEntry<D>, BinaryJoltProverError> {
                let Some(bc_index) = bytecode.index_of_pc(pc) else {
                    return Ok(ExpandEntry::invalid());
                };
                let row = &rows[bc_index];
                let Some(variant) = row.variant else {
                    return Ok(ExpandEntry::invalid());
                };
                let Some(selector) = config.selector(variant) else {
                    return Ok(ExpandEntry::invalid());
                };
                let (Some(rs1_src), Some(rs2_src), Some(rd_src)) = (
                    resolve_reg(row.rs1, op_rs1, op_rs2, op_rd),
                    resolve_reg(row.rs2, op_rs1, op_rs2, op_rd),
                    resolve_reg(row.rd, op_rs1, op_rs2, op_rd),
                ) else {
                    return Ok(ExpandEntry::invalid());
                };
                let mut bits0 = [0; 4];
                write_chunks(bc_chunks, 0, &mut bits0, bc_index as u64)?;
                if two_sheets {
                    write_chunks(bc_chunks, 1, &mut bits1, bc_index as u64)?;
                }
                let base_digit = pack_field::<D>(bc_index_field, bc_index as u64)
                    | pack_field::<D>(variant_field, selector as u64);
                let access = variant.line_for(config).access;
                let shift = variant.shift();
                let keys = variant.key_kind();
                let jalr = matches!(variant, Variant::JALR | Variant::JALR_X0);
                let m_op = row.mode.and_then(MOpcode::from_mode);
                let op = if let Some(access) = access {
                    ExpandOp::Access {
                        width: access.width,
                        straddle_kind: access.kind,
                    }
                } else if let Some(shift) = shift {
                    ExpandOp::Shift {
                        mask: if shift.kind.is_word() { 31 } else { 63 },
                    }
                } else if let Some(keys) = keys {
                    ExpandOp::Compare {
                        keys,
                        branch: variant.branch(),
                    }
                } else if jalr {
                    ExpandOp::Jalr
                } else if let Some(m_op) = m_op {
                    ExpandOp::M(m_op)
                } else {
                    ExpandOp::Plain
                };
                let has_precompile_pos = row.variant == Some(Variant::ADVICE)
                    || matches!(row.mode, Some(Mode::Gf(_) | Mode::Cl(_)))
                    || row.call.is_some()
                    || row.tag.is_some();
                let flags = FLAG_VALID
                    | (u16::from(variant.is_store()) * FLAG_IS_STORE)
                    | (u16::from(variant.access().is_some()) * FLAG_HAS_ACCESS)
                    | (u16::from(has_precompile_pos) * FLAG_HAS_PRECOMPILE_POS)
                    | (reg_code(rs1_src) << RS1_SHIFT)
                    | (reg_code(rs2_src) << RS2_SHIFT)
                    | (reg_code(rd_src) << RD_SHIFT);
                Ok(ExpandEntry {
                    bits0_hi: [bits0[1], bits0[2], bits0[3]],
                    base_digit,
                    imm: row.imm,
                    bytecode_index: bc_index as u32,
                    op,
                    selector: selector as u8,
                    flags,
                })
            })()?;
            Ok((entry, bits1))
        };
        let len = expander.instruction_operands().len();
        let mut entries = try_vec_exact(len)?;
        let mut sheet1_bits = if two_sheets {
            try_vec_exact(len)?
        } else {
            Vec::new()
        };
        if len >= (1 << 14) && rayon::current_num_threads() > 1 {
            entries.resize(len, ExpandEntry::invalid());
            if two_sheets {
                sheet1_bits.resize(len, [0; 4]);
                expander
                    .par_instruction_operands()
                    .zip(entries.par_iter_mut())
                    .zip(sheet1_bits.par_iter_mut())
                    .try_for_each(|((item, entry_slot), sheet1_slot)| {
                        let (entry, bits1) = build_entry(item)?;
                        *entry_slot = entry;
                        *sheet1_slot = bits1;
                        Ok::<_, BinaryJoltProverError>(())
                    })?;
            } else {
                expander
                    .par_instruction_operands()
                    .zip(entries.par_iter_mut())
                    .try_for_each(|(item, entry_slot)| {
                        let (entry, _) = build_entry(item)?;
                        *entry_slot = entry;
                        Ok::<_, BinaryJoltProverError>(())
                    })?;
            }
        } else {
            for item in expander.instruction_operands() {
                let (entry, bits1) = build_entry(item)?;
                entries.push(entry);
                if two_sheets {
                    sheet1_bits.push(bits1);
                }
            }
        }
        Ok(CachedTableData {
            entries,
            sheet1_bits,
            ram_lut,
            packer,
            ram_index_field: digit_fields.ram_index(),
            position_field: digit_fields.position(),
            keys_differ_field: digit_fields.keys_differ(),
            should_branch_field: digit_fields.should_branch(),
            jalr_low_bit_field: digit_fields.jalr_low_bit(),
            lowest_address: bytecode.lowest_address(),
            ram_address_limit: u128::from(WORD_BYTES) << layout.log_K_ram(),
            zicclsm: config.zicclsm(),
            two_sheets,
        })
    }
}

impl<D: DigitWord> ExpandTable<'_, D> {
    #[expect(
        clippy::too_many_arguments,
        reason = "hot per-cycle encoder writes directly into destination columns without an intermediate copy"
    )]
    #[inline(always)]
    pub(super) fn encode_step_into(
        &self,
        cycle: usize,
        first: usize,
        step: ExpandStep,
        event: Option<ExpandEvent>,
        destination: &mut ColumnRows<'_, D>,
        selectors: &mut [u64; Variant::SELECTOR_ROWS],
        positions: &mut PrecompileCycles,
    ) -> Result<EncodedSidecar, ChunkingError> {
        let data = &*self.data;
        let idx = step.instruction_index as usize;
        let entry = data
            .entries
            .get(idx)
            .filter(|e| e.is_valid())
            .ok_or(ChunkingError::Dimension)?;
        let rs1_value = read_reg_code(entry.rs1_code(), &step);
        let rs2_value = read_reg_code(entry.rs2_code(), &step);
        let rd_pre_value = read_reg_code(entry.rd_code(), &step);
        let has_second = matches!(event, Some(ExpandEvent::Second(_)));
        let is_store = entry.is_store();
        let inc = if is_store {
            if has_second {
                0
            } else {
                step.ram_pre_value ^ step.ram_post_value
            }
        } else {
            rd_pre_value ^ step.rd_post_value
        };
        let mut bits0 = [inc, entry.bits0_hi[0], entry.bits0_hi[1], entry.bits0_hi[2]];
        let mut bits1 = if data.two_sheets {
            data.sheet1_bits[idx]
        } else {
            [0; 4]
        };
        let mut digit = entry.base_digit;
        let mut advice = None;
        let mut straddle_kind = None;

        match entry.op {
            ExpandOp::Plain => {}
            ExpandOp::Access {
                width,
                straddle_kind: kind,
            } => {
                straddle_kind = kind;
                let relative_address = rs2_value.wrapping_add(entry.imm);
                if u128::from(relative_address) >= data.ram_address_limit {
                    return Err(BinaryJoltProverError::from(CycleError {
                        cycle,
                        error: WitnessError::AddressOutsideRam { relative_address },
                    })
                    .into());
                }
                if !data.zicclsm && !relative_address.is_multiple_of(u64::from(width)) {
                    return Err(BinaryJoltProverError::from(CycleError {
                        cycle,
                        error: WitnessError::UnalignedAccess {
                            relative_address,
                            width,
                        },
                    })
                    .into());
                }
                let expected = relative_address / WORD_BYTES;
                let ram_word_index =
                    step.ram_address.saturating_sub(data.lowest_address) / WORD_BYTES;
                if expected != ram_word_index {
                    return Err(BinaryJoltProverError::from(CycleError {
                        cycle,
                        error: WitnessError::RamWordIndexMismatch {
                            expected,
                            found: ram_word_index,
                        },
                    })
                    .into());
                }
                let pos = (relative_address & 7) as u8;
                data.ram_lut.write(expected, &mut bits0, &mut bits1);
                bits0[1] |= POS_FIXED_LUT[usize::from(pos)];
                digit = digit
                    | pack_field(data.ram_index_field, expected)
                    | pack_field(data.position_field, u64::from(pos));
            }
            ExpandOp::Shift { mask } => {
                let pos = ((rs1_value ^ entry.imm) & u64::from(mask)) as u8;
                bits0[1] |= POS_FIXED_LUT[usize::from(pos)];
                digit = digit | pack_field(data.position_field, u64::from(pos));
            }
            ExpandOp::Compare { keys, branch } => {
                let (left, right) = match keys {
                    KeyKind::SignedRs2 => (rs1_value ^ (1_u64 << 63), rs2_value ^ (1_u64 << 63)),
                    KeyKind::SignedCombined => (
                        rs1_value ^ (1_u64 << 63),
                        (rs2_value ^ entry.imm) ^ (1_u64 << 63),
                    ),
                    KeyKind::UnsignedRs2 => (rs1_value, rs2_value),
                    KeyKind::UnsignedCombined => (rs1_value, rs2_value ^ entry.imm),
                    KeyKind::Equality => (rs1_value ^ rs2_value, 0),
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
                bits0[1] |= u64::from(should_branch)
                    | POS_FIXED_LUT[usize::from(pos)]
                    | (u64::from(keys_differ) << 16);
                digit = digit
                    | pack_field(data.position_field, u64::from(pos))
                    | pack_field(data.keys_differ_field, u64::from(keys_differ))
                    | pack_field(data.should_branch_field, u64::from(should_branch));
            }
            ExpandOp::Jalr => {
                let jalr_low_bit = rs2_value.wrapping_add(entry.imm) & 1 != 0;
                bits0[1] |= u64::from(jalr_low_bit) << 1;
                digit = digit | pack_field(data.jalr_low_bit_field, u64::from(jalr_low_bit));
            }
            ExpandOp::M(op) => {
                let record = op.encode(rs1_value, rs2_value);
                let mut parts = SourceParts {
                    inc: 0,
                    ram_index: 0,
                    pos: 0,
                    keys_differ: false,
                    should_branch: false,
                    jalr_low_bit: false,
                };
                record.write_trace_fields(&mut parts);
                advice = Some((op, record.advice));
                bits0[1] |= u64::from(parts.should_branch)
                    | (u64::from(parts.jalr_low_bit) << 1)
                    | POS_FIXED_LUT[usize::from(parts.pos & 63)]
                    | (u64::from(parts.keys_differ) << 16);
                digit = digit
                    | pack_field(data.position_field, u64::from(parts.pos))
                    | pack_field(data.keys_differ_field, u64::from(parts.keys_differ))
                    | pack_field(data.should_branch_field, u64::from(parts.should_branch))
                    | pack_field(data.jalr_low_bit_field, u64::from(parts.jalr_low_bit));
            }
        }

        let words = CycleWords {
            rs1_value,
            rs2_value,
            rd_pre_value,
            ram_read_value: if entry.has_access() {
                step.ram_pre_value
            } else {
                step.word_zero
            },
            next_pc: step.next_pc,
        };
        selectors[usize::from(entry.selector)] += 1;
        if entry.has_precompile_pos() {
            positions.record(cycle, &self.bytecode.rows()[entry.bytecode_index as usize]);
        }
        let port_event = match event {
            None => None,
            Some(ExpandEvent::Second(second)) => {
                let kind = straddle_kind.ok_or(ChunkingError::MissingStraddle {
                    cycle: first + cycle,
                })?;
                Some(ExpandPortEvent::Straddle {
                    is_store: kind.is_store(),
                    first_address: step.ram_address,
                    pre: [step.ram_pre_value, second.pre_value],
                    deltas: is_store.then_some([
                        step.ram_pre_value ^ step.ram_post_value,
                        second.pre_value ^ second.post_value,
                    ]),
                })
            }
            Some(ExpandEvent::Port(port)) => Some(ExpandPortEvent::Call(port)),
            Some(ExpandEvent::GfPair(mut gf_words)) => {
                gf_words.cycle = cycle as u64;
                positions.record_gf_words(gf_words);
                None
            }
        };
        if data.two_sheets {
            destination.push_two(words.columns(inc), digit, bits0, bits1)?;
        } else {
            destination.push_one(words.columns(inc), digit, bits0)?;
        }
        Ok((advice, port_event))
    }

    pub(super) fn encode_padding(
        &self,
        cycle: usize,
        fact: &CycleFacts,
        word_zero: u64,
        selectors: &mut [u64; Variant::SELECTOR_ROWS],
        positions: &mut PrecompileCycles,
    ) -> Result<CommittedRow<D>, BinaryJoltProverError> {
        let builder = BitsBuilder::new(self.layout, self.bytecode)?;
        let index = u64::from(fact.bytecode_index);
        let invalid = || BinaryJoltProverError::InvalidBytecode { cycle, index };
        let row: &BytecodeRow = self
            .bytecode
            .rows()
            .get(index as usize)
            .ok_or_else(invalid)?;
        let variant = row.variant.ok_or_else(invalid)?;
        let first = builder
            .bits_row_with_advice(fact, 0)
            .map_err(|error| CycleError { cycle, error })?;
        let mut bits = [first.bits, BitsRow::default()];
        if self.data.two_sheets {
            bits[1] = builder
                .bits_row_with_advice(fact, 1)
                .map_err(|error| CycleError { cycle, error })?
                .bits;
        }
        let words = CycleWords {
            rs1_value: fact.rs1_value,
            rs2_value: fact.rs2_value,
            rd_pre_value: fact.rd_pre_value,
            ram_read_value: if variant.access().is_some() {
                fact.ram_pre_value
            } else {
                word_zero
            },
            next_pc: fact.next_pc,
        };
        let digit = self
            .data
            .packer
            .pack(index, variant, &first.parts)
            .ok_or_else(invalid)?;
        let selector = self
            .layout
            .configuration()
            .selector(variant)
            .ok_or_else(invalid)?;
        selectors[selector] += 1;
        positions.record(cycle, row);
        Ok(CommittedRow {
            words: words.columns(first.parts.inc),
            digit,
            bits,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture setup must succeed in tests")]
mod tests {
    use super::*;
    use crate::{
        continuation::{budget::RecordBudget, ChunkBuilder, ChunkingError},
        prover::ProverPreprocessing,
    };
    use binary_jolt_arith::{Addon, Configuration, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_kernels::source::layout::TraceLayout;
    use binary_jolt_trace::preprocess_with_configuration;
    use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
    use binary_jolt_verifier::{
        admission::{descriptor::rows, Admission, DescriptorPolicy},
        program::{MachineConfig, ProgramMode},
        statement::Statement,
        whir::{params::ParameterSet, WhirBits},
    };
    use common::jolt_device::{JoltDevice, MemoryConfig};
    use jolt_program::execution::TraceInputs;
    use jolt_riscv::JOLT_SUCCESS_WORD;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    // keep: (b) expansion-table cache shares within one request and drops on request end
    #[test]
    fn expand_table_cache_shares_within_request_and_releases_on_drop() {
        let cfg = Configuration::RV64I;
        let elf = build_elf64(&[0x0010_0093, 0x0000_006f], &[], StrtabOrder::GnuLd);
        let mem = MemoryConfig::default();
        let prep = preprocess_with_configuration(&elf, mem, DecodeMode::Strict, cfg).unwrap();
        let prog = BinaryJoltProgram::from_elf_bytes_with_profile(elf, cfg.source_profile());
        let budget = RecordBudget::unlimited(prep.bytecode.rows(), false).unwrap();
        let domains = budget.scout_record_domains(prep.bytecode.rows()).unwrap();
        let inputs = TraceInputs::new(vec![], vec![], vec![], prep.memory_config);
        let backend = SourceTracerBackend::for_bytecode(&prep.bytecode, DecodeMode::Strict);
        let scout = backend.start_scout(&prog, inputs, domains).unwrap();
        let (exp, code) = (scout.expander(), Arc::new(prep.bytecode));
        let layout =
            Layout::new_with_configuration(code.log_K(), 10, code.lowest_address(), cfg).unwrap();
        let (tl, cache) = (TraceLayout::new(&layout), ExpandTableCache::default());
        let fields = tl.fields().packed::<u64>().unwrap();
        let first = ExpandTable::get_or_build(&cache, &layout, &code, fields, &exp).unwrap();
        let second = ExpandTable::get_or_build(&cache, &layout, &code, fields, &exp).unwrap();
        let retained = Arc::downgrade(&first.data);
        assert!(Arc::ptr_eq(&first.data, &second.data));
        drop((first, second));
        assert!(retained.upgrade().is_some());
        drop(cache);
        assert!(retained.upgrade().is_none());
    }

    // keep: (b) expansion-table caches share across chunks and are empty after a request returns
    #[test]
    fn request_expansion_caches_are_empty_after_return() {
        let cfg = Configuration::RV64I.with(Addon::M);
        let mut words = vec![0x0000_0013; 35];
        words.push(JOLT_SUCCESS_WORD);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let row = rows::fixture(cfg, 2).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let mem = MemoryConfig {
            max_input_size: 0,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 4096,
            program_size: None,
        };
        let prog = preprocess_with_configuration(&elf, mem, DecodeMode::Strict, cfg).unwrap();
        let source = BinaryJoltProgram::from_elf_bytes_with_profile(elf, cfg.source_profile());
        let mem_cfg = prog.memory_config;
        let prep = ProverPreprocessing::<WhirBits>::new_descriptor(
            prog.bytecode,
            prog.image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &admission,
            prog.entry_pc,
        )
        .unwrap();
        let stmt = Statement {
            continuation: None,
            device: JoltDevice::new(&mem_cfg),
        };
        let params = ParameterSet::default();
        let trace = TraceExponent::literal::<5>();
        let builder = ChunkBuilder::new(&prep, &stmt, trace, None, &params).unwrap();
        let builder = builder.admitting();
        let tracer = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::Strict);
        let (mut caches, mut tables, mut chunks) = (Vec::new(), Vec::new(), Vec::new());
        let mut wide_hits = 0;
        let exec = builder
            .plan_execution(
                |domains, image| {
                    let inputs = TraceInputs::new(vec![], vec![], vec![], mem_cfg);
                    tracer
                        .start_scout_with_ram(&source, inputs, domains, Some(image))
                        .map_err(ChunkingError::from)
                },
                |_| Ok(()),
                |assembler, plan| {
                    let cache = Arc::clone(&plan.expand_cache);
                    caches.push(Arc::downgrade(&cache));
                    chunks.push(assembler.assemble_planned(plan, || {})?);
                    let narrow = cache.narrow.lock().unwrap();
                    tables.push(Arc::downgrade(&narrow.as_ref().unwrap().1));
                    drop(narrow);
                    wide_hits += usize::from(cache.wide.lock().unwrap().is_some());
                    Ok(true)
                },
            )
            .unwrap();
        assert!(exec.is_some());
        assert_eq!(chunks.len(), 2);
        assert!(Weak::ptr_eq(&caches[0], &caches[1]));
        assert!(Weak::ptr_eq(&tables[0], &tables[1]));
        assert_eq!(wide_hits, 0);
        assert!(caches.iter().all(|c| c.upgrade().is_none()));
        assert!(tables.iter().all(|t| t.upgrade().is_none()));
    }
}
