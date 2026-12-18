//! The one numbering of trace words, bytecode words and digit columns, and the
//! packed-digit geometry every producer and decoder of the trace consumes.

use super::trace::{DigitWord, TraceBuildError};
use super::GroupPlan;
use crate::reduction::ColumnMap;
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::{decode::SourceParts, layout::TRACE_ROW_WORDS};
use binary_jolt_arith::{Chunk, Configuration, KindSelector, Layout, Variant};
use std::convert::Infallible;
use std::marker::PhantomData;

/// Kind selectors before `Store` are digit columns after the variant, in `KindSelector`
/// order; the store selector follows the register columns.
pub(super) const READ_KINDS: usize = KindSelector::Store.index();
const _: () = assert!(READ_KINDS == KindSelector::ALL.len() - 1);

/// Flag digit columns, in `FlagTable` order, whose last variant is `JalrLowBit`.
pub(super) const FLAGS: usize = FlagTable::JalrLowBit as usize + 1;

/// Operand register-address digit columns, ordered `rs1`, `rs2`, `rd`.
pub(super) const REGISTERS: usize = 3;

/// Digit-column offsets from the address-field count: the variant, the read kind
/// selectors, the flags, the registers and the store selector.
pub(super) const KIND_OFFSET: usize = 1;
pub(super) const FLAG_OFFSET: usize = KIND_OFFSET + READ_KINDS;
pub(super) const REGISTER_OFFSET: usize = FLAG_OFFSET + FLAGS;
pub(super) const STORE_OFFSET: usize = REGISTER_OFFSET + REGISTERS;
pub(super) const DECODED_COLUMNS: usize = STORE_OFFSET + 1;

/// A shift and mask inside a packed digit word. Checked reads go through
/// [`PackedFields`], which checks that the whole geometry fits the word;
/// packing goes through the [`DigitPacker`] it returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct DigitField {
    shift: usize,
    bits: usize,
    mask: u64,
}
impl DigitField {
    // `Layout::new` gives every field 1 to `MAX_LOG_K_RAM` (32) bits.
    fn new(shift: usize, bits: usize) -> Self {
        Self {
            shift,
            bits,
            mask: u64::MAX >> (64 - bits),
        }
    }
    pub fn shift(self) -> usize {
        self.shift
    }
    pub fn bits(self) -> usize {
        self.bits
    }
    pub fn mask(self) -> u64 {
        self.mask
    }
}

/// The sole packing geometry, independent of the digit word. Chunks accumulate
/// their layout widths low first; position, flags and variant follow the indices.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct DigitFields {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    configuration: Configuration,
    bytecode_index: DigitField,
    ram_index: DigitField,
    bytecode: Vec<DigitField>,
    ram: Vec<DigitField>,
    pos: [DigitField; 2],
    position: DigitField,
    keys_differ: DigitField,
    should_branch: DigitField,
    jalr_low_bit: DigitField,
    variant: DigitField,
}
impl DigitFields {
    fn new(layout: &Layout) -> Self {
        let mut shift = 0;
        let mut chunks = |chunks: &[Chunk]| {
            chunks
                .iter()
                .map(|chunk| {
                    let field = DigitField::new(shift, usize::from(chunk.bits()));
                    shift += field.bits;
                    field
                })
                .collect::<Vec<_>>()
        };
        let bytecode = chunks(layout.bytecode_ra());
        let ram = chunks(layout.ram_ra());
        let b = layout.log_K_bytecode();
        Self {
            configuration: layout.configuration(),
            bytecode_index: DigitField::new(0, b),
            ram_index: DigitField::new(b, layout.log_K_ram()),
            bytecode,
            ram,
            pos: [DigitField::new(shift, 3), DigitField::new(shift + 3, 3)],
            position: DigitField::new(shift, 6),
            keys_differ: DigitField::new(shift + 6, 1),
            should_branch: DigitField::new(shift + 7, 1),
            jalr_low_bit: DigitField::new(shift + 8, 1),
            variant: DigitField::new(shift + 9, layout.configuration().selector_bits()),
        }
    }

    /// Packed bits the geometry occupies: `log_K_bytecode + log_K_ram + 9 + Variant::SELECTOR_BITS`.
    pub fn required_bits(&self) -> usize {
        self.variant.shift + self.variant.bits
    }

    /// The one word-fit boundary: `PackedWidth` when the geometry exceeds `D`.
    pub fn packed<D: DigitWord>(&self) -> Result<PackedFields<'_, D>, TraceBuildError<Infallible>> {
        let required = self.required_bits();
        if required > D::BITS {
            return Err(TraceBuildError::PackedWidth {
                required,
                available: D::BITS,
            });
        }
        Ok(self.checked())
    }

    /// The geometry read at `D` by a `TraceView` whose construction checked the fit.
    pub(super) fn checked<D: DigitWord>(&self) -> PackedFields<'_, D> {
        PackedFields {
            fields: self,
            word: PhantomData,
        }
    }

    pub fn bytecode_fields(&self) -> &[DigitField] {
        &self.bytecode
    }
    pub fn ram_fields(&self) -> &[DigitField] {
        &self.ram
    }
    pub fn bytecode_index(&self) -> DigitField {
        self.bytecode_index
    }
    pub fn ram_index(&self) -> DigitField {
        self.ram_index
    }
    pub fn pos_fields(&self) -> [DigitField; 2] {
        self.pos
    }
    pub fn position(&self) -> DigitField {
        self.position
    }
    pub fn keys_differ(&self) -> DigitField {
        self.keys_differ
    }
    pub fn should_branch(&self) -> DigitField {
        self.should_branch
    }
    pub fn jalr_low_bit(&self) -> DigitField {
        self.jalr_low_bit
    }
    pub fn variant(&self) -> DigitField {
        self.variant
    }
}

/// [`DigitFields`] checked to fit `D`: the fit check, the public reader of digit
/// words, and the only constructor of a [`DigitPacker`]. `TraceDecoder` reads
/// through its own copies of the shifts and masks, built after
/// `TraceView::try_from_host` makes this check.
#[derive(Clone, Copy, Debug)]
pub struct PackedFields<'a, D: DigitWord> {
    fields: &'a DigitFields,
    word: PhantomData<D>,
}
impl<'a, D: DigitWord> PackedFields<'a, D> {
    pub fn fields(self) -> &'a DigitFields {
        self.fields
    }

    /// Reads `field`, which must belong to this geometry. A foreign field reads
    /// unrelated bits, and one whose shift reaches `D::BITS`, such as a wide
    /// layout's variant field read from a `u64`, panics on shift overflow when
    /// overflow checks are on.
    #[inline]
    pub fn read(self, field: DigitField, digits: D) -> u64 {
        (digits >> field.shift).low_u64() & field.mask
    }

    /// The RAM address `(ram_index << 3) ^ (pos & 7)`, the `RamAddress` router source.
    #[inline]
    pub fn ram_address(self, digits: D) -> u64 {
        (self.read(self.fields.ram_index, digits) << 3)
            ^ (self.read(self.fields.position, digits) & 7)
    }

    /// The fields `DigitPacker::pack` writes, copied out of the borrow.
    pub fn packer(self) -> DigitPacker<D> {
        let fields = self.fields;
        DigitPacker {
            configuration: fields.configuration,
            bytecode_index: fields.bytecode_index,
            ram_index: fields.ram_index,
            position: fields.position,
            keys_differ: fields.keys_differ,
            should_branch: fields.should_branch,
            jalr_low_bit: fields.jalr_low_bit,
            variant: fields.variant,
            word: PhantomData,
        }
    }
}

/// The index, `SourceParts` and variant fields, held by value. The replay loop
/// packs through this and not through the `&DigitFields` borrow, which would
/// reload every shift and mask after each store it cannot prove disjoint.
#[derive(Clone, Copy, Debug)]
pub struct DigitPacker<D: DigitWord> {
    configuration: Configuration,
    bytecode_index: DigitField,
    ram_index: DigitField,
    position: DigitField,
    keys_differ: DigitField,
    should_branch: DigitField,
    jalr_low_bit: DigitField,
    variant: DigitField,
    word: PhantomData<D>,
}
impl<D: DigitWord> DigitPacker<D> {
    /// Packs one cycle's fetched index, variant and decoded inputs.
    #[inline(always)]
    pub fn pack(self, index: u64, variant: Variant, parts: &SourceParts) -> Option<D> {
        let selector = self.configuration.selector(variant)?;
        let pack = |field: DigitField, value: u64| D::from_u64(value & field.mask) << field.shift;
        Some(
            pack(self.bytecode_index, index)
                | pack(self.ram_index, parts.ram_index)
                | pack(self.position, u64::from(parts.pos))
                | pack(self.keys_differ, u64::from(parts.keys_differ))
                | pack(self.should_branch, u64::from(parts.should_branch))
                | pack(self.jalr_low_bit, u64::from(parts.jalr_low_bit))
                | pack(self.variant, selector as u64),
        )
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
#[repr(usize)]
pub(super) enum FlagTable {
    KeysDiffer,
    ShouldBranch,
    JalrLowBit,
}
impl FlagTable {
    pub(super) fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(super) struct FlagRead {
    pub(super) flag: FlagTable,
    pub(super) field: DigitField,
    committed: usize,
}

/// The fields read by digit columns before the variant, then the variant and flag fields.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub(super) struct ColumnReads {
    pub(super) fields: Vec<DigitField>,
    pub(super) variant: DigitField,
    pub(super) flags: [FlagRead; FLAGS],
}
impl ColumnReads {
    fn variant_column(&self) -> usize {
        self.fields.len()
    }

    fn kind_column(&self, kind: KindSelector) -> usize {
        self.fields.len() + KIND_OFFSET + kind.index()
    }

    fn flag_column(&self, flag: FlagTable) -> usize {
        self.fields.len() + FLAG_OFFSET + flag.index()
    }

    fn len(&self) -> usize {
        self.fields.len() + REGISTER_OFFSET
    }
}

/// The sole numbering of digit columns, trace words and bytecode words, and the
/// owner of the packed-digit geometry. Committed correspondence is derived from
/// `Layout`; indices returned by the named accessors are the indices accepted by
/// `TraceView`'s `CycleSource` implementation.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct TraceLayout {
    fields: DigitFields,
    bytecode: Vec<usize>,
    ram: Vec<usize>,
    pos: [usize; 2],
    variant: usize,
    shift_kind: usize,
    access_kind: usize,
    key_kind: usize,
    branch: usize,
    keys_differ: usize,
    should_branch: usize,
    jalr_low_bit: usize,
    rs1: usize,
    rs2: usize,
    rd: usize,
    store: usize,
    reads: ColumnReads,
    widths: Vec<usize>,
    committed: Vec<Option<(usize, usize)>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    map: Vec<ColumnMap>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    layout: Layout,
}
impl TraceLayout {
    /// Trace word columns: the five replay words, then the increment.
    pub const TRACE_WORDS: usize = TRACE_ROW_WORDS;
    /// Trace words a zicclsm trace adds after [`Self::TRACE_WORDS`], derived from
    /// earlier cycles: the RAM address of cycle `j - 1` and the fall-through PC
    /// of cycle `j - 2`, each zero where that cycle does not exist.
    pub const DELAYED_WORDS: usize = 2;
    /// Bytecode word columns: immediate, fall-through PC, PC plus immediate, PC.
    pub const BYTECODE_WORDS: usize = 4;
    const RS1_VALUE: usize = 0;
    const RS2_VALUE: usize = 1;
    const RD_PRE_VALUE: usize = 2;
    const RAM_READ_VALUE: usize = 3;
    const NEXT_PC: usize = 4;
    const INC_WORD: usize = 5;
    const PREV_ADDRESS: usize = 6;
    const PREV_FT2: usize = 7;
    const IMM: usize = 0;
    const FALL_THROUGH_PC: usize = 1;
    const PC_PLUS_IMM: usize = 2;
    const PC: usize = 3;

    /// `Layout::new` bounds the packed geometry to `24 + 32 + 9 + Variant::SELECTOR_BITS` bits, so it
    /// always fits `u128`; the fit against a chosen word is
    /// [`DigitFields::packed`], checked by `TraceView::try_from_host`.
    pub fn new(layout: &Layout) -> Self {
        let fields = DigitFields::new(layout);
        let mut read_fields = Vec::new();
        let mut widths = Vec::new();
        let mut committed = vec![None; layout.columns()];
        let mut map = vec![ColumnMap::Word {
            start: 0,
            trace_word: Self::inc_word(),
        }];
        let mut add = |chunk: Chunk, field: DigitField| {
            let column = read_fields.len();
            read_fields.push(field);
            widths.push(field.bits());
            let start = usize::from(chunk.start());
            map.push(ColumnMap::Indicators { start, column });
            for value in 1..=chunk.indicators() {
                committed[start + value - 1] = Some((column, value));
            }
            column
        };
        let bytecode = layout
            .bytecode_ra()
            .iter()
            .copied()
            .zip(fields.bytecode_fields().iter().copied())
            .map(|(chunk, field)| add(chunk, field))
            .collect();
        let ram = layout
            .ram_ra()
            .iter()
            .copied()
            .zip(fields.ram_fields().iter().copied())
            .map(|(chunk, field)| add(chunk, field))
            .collect();
        let pos_fields = fields.pos_fields();
        let chunks = layout.pos_ra();
        let pos = [add(chunks[0], pos_fields[0]), add(chunks[1], pos_fields[1])];
        let reads = ColumnReads {
            fields: read_fields,
            variant: fields.variant(),
            flags: [
                FlagRead {
                    flag: FlagTable::KeysDiffer,
                    field: fields.keys_differ(),
                    committed: layout.keys_differ(),
                },
                FlagRead {
                    flag: FlagTable::ShouldBranch,
                    field: fields.should_branch(),
                    committed: layout.should_branch(),
                },
                FlagRead {
                    flag: FlagTable::JalrLowBit,
                    field: fields.jalr_low_bit(),
                    committed: layout.jalr_low_bit(),
                },
            ],
        };
        let variant = reads.variant_column();
        widths.push(reads.variant.bits());
        let shift_kind = reads.kind_column(KindSelector::Shift);
        let access_kind = reads.kind_column(KindSelector::Access);
        let key_kind = reads.kind_column(KindSelector::Key);
        let branch = reads.kind_column(KindSelector::Branch);
        widths.resize(reads.len(), 0);
        for &kind in &KindSelector::ALL[..READ_KINDS] {
            widths[reads.kind_column(kind)] = kind.bits();
        }
        let keys_differ = reads.flag_column(FlagTable::KeysDiffer);
        let should_branch = reads.flag_column(FlagTable::ShouldBranch);
        let jalr_low_bit = reads.flag_column(FlagTable::JalrLowBit);
        for read in reads.flags {
            committed[read.committed] = Some((reads.flag_column(read.flag), 0));
        }
        map.push(ColumnMap::Flags {
            start: layout.keys_differ(),
            columns: vec![keys_differ],
        });
        map.push(ColumnMap::Flags {
            start: layout.should_branch(),
            columns: vec![should_branch, jalr_low_bit],
        });
        let rs1 = reads.len();
        let rs2 = rs1 + 1;
        let rd = rs1 + 2;
        let store = rs1 + REGISTERS;
        widths.extend([
            Configuration::RV64I.log_register_count(),
            layout.configuration().log_register_count(),
            layout.configuration().log_register_count(),
        ]);
        widths.push(KindSelector::Store.bits());
        Self {
            fields,
            bytecode,
            ram,
            pos,
            variant,
            shift_kind,
            access_kind,
            key_kind,
            branch,
            keys_differ,
            should_branch,
            jalr_low_bit,
            rs1,
            rs2,
            rd,
            store,
            reads,
            widths,
            committed,
            map,
            layout: layout.clone(),
        }
    }
    /// The layout this trace layout was built from.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
    pub fn fields(&self) -> &DigitFields {
        &self.fields
    }
    pub(super) fn reads(&self) -> &ColumnReads {
        &self.reads
    }
    /// Digit-column count; every column index below it has a width.
    pub fn digit_columns(&self) -> usize {
        self.widths.len()
    }
    pub fn bits(&self, column: usize) -> Option<usize> {
        self.widths.get(column).copied()
    }
    /// Whether `column` is a function of the bytecode row alone.
    pub fn by_row(&self, column: usize) -> bool {
        column == self.variant || self.register(column).is_some()
    }
    /// The register slot (`rs1`, `rs2`, `rd`) a digit column reads.
    pub(super) fn register(&self, column: usize) -> Option<usize> {
        column
            .checked_sub(self.rs1)
            .filter(|&slot| slot < REGISTERS)
    }
    pub fn bytecode_chunk(&self, chunk: usize) -> Option<usize> {
        self.bytecode.get(chunk).copied()
    }
    pub fn ram_chunk(&self, chunk: usize) -> Option<usize> {
        self.ram.get(chunk).copied()
    }
    pub fn bytecode_chunks(&self) -> &[usize] {
        &self.bytecode
    }
    pub fn ram_chunks(&self) -> &[usize] {
        &self.ram
    }
    pub fn pos(&self, digit: usize) -> Option<usize> {
        self.pos.get(digit).copied()
    }
    pub fn pos_digits(&self) -> usize {
        self.pos.len()
    }
    pub fn variant(&self) -> usize {
        self.variant
    }
    pub fn shift_kind(&self) -> usize {
        self.shift_kind
    }
    pub fn access_kind(&self) -> usize {
        self.access_kind
    }
    pub fn key_kind(&self) -> usize {
        self.key_kind
    }
    pub fn branch(&self) -> usize {
        self.branch
    }
    pub fn keys_differ(&self) -> usize {
        self.keys_differ
    }
    pub fn should_branch(&self) -> usize {
        self.should_branch
    }
    pub fn jalr_low_bit(&self) -> usize {
        self.jalr_low_bit
    }
    pub fn rs1(&self) -> usize {
        self.rs1
    }
    pub fn rs2(&self) -> usize {
        self.rs2
    }
    pub fn rd(&self) -> usize {
        self.rd
    }
    pub fn store(&self) -> usize {
        self.store
    }
    pub fn committed(&self, column: usize) -> Option<(usize, usize)> {
        self.committed.get(column).copied().flatten()
    }
    pub fn column_map(&self) -> &[ColumnMap] {
        &self.map
    }
    pub const fn rs1_value() -> usize {
        Self::RS1_VALUE
    }
    pub const fn rs2_value() -> usize {
        Self::RS2_VALUE
    }
    pub const fn rd_pre_value() -> usize {
        Self::RD_PRE_VALUE
    }
    pub const fn ram_read_value() -> usize {
        Self::RAM_READ_VALUE
    }
    pub const fn next_pc() -> usize {
        Self::NEXT_PC
    }
    pub const fn inc_word() -> usize {
        Self::INC_WORD
    }
    pub const fn prev_address() -> usize {
        Self::PREV_ADDRESS
    }
    pub const fn prev_ft2() -> usize {
        Self::PREV_FT2
    }
    /// The trace words this layout's sources serve: [`Self::TRACE_WORDS`], plus
    /// [`Self::DELAYED_WORDS`] under zicclsm.
    pub fn trace_words(&self) -> usize {
        if self.layout.configuration().zicclsm() {
            Self::TRACE_WORDS + Self::DELAYED_WORDS
        } else {
            Self::TRACE_WORDS
        }
    }
    pub const fn imm() -> usize {
        Self::IMM
    }
    pub const fn fall_through_pc() -> usize {
        Self::FALL_THROUGH_PC
    }
    pub const fn pc_plus_imm() -> usize {
        Self::PC_PLUS_IMM
    }
    pub const fn pc() -> usize {
        Self::PC
    }
}

/// The canonical RAM address group: the layout's RAM chunk columns, in chunk
/// order, with their widths. A selected group is this source only when its
/// columns and widths are exactly these and it covers the trace's cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamSourcePlan {
    columns: Vec<usize>,
    widths: Vec<usize>,
}

impl RamSourcePlan {
    pub fn new(layout: &TraceLayout) -> Self {
        let columns = layout.ram.clone();
        let widths = columns
            .iter()
            .map(|&column| layout.widths[column])
            .collect();
        Self { columns, widths }
    }

    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// Whether `group` is this source over `cycles` cycles.
    pub fn admits(&self, group: &GroupPlan, cycles: usize) -> bool {
        group.columns() == self.columns && group.widths() == self.widths && group.cycles() == cycles
    }
}

/// The canonical bytecode address group, with the layout's column roles and
/// widths. Admission also requires the selected group to cover all trace cycles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BytecodeSourcePlan {
    columns: Vec<usize>,
    widths: Vec<usize>,
}

impl BytecodeSourcePlan {
    pub fn new(layout: &TraceLayout) -> Self {
        let columns = layout.bytecode_chunks().to_vec();
        let widths = columns
            .iter()
            .map(|&column| layout.widths[column])
            .collect();
        Self { columns, widths }
    }

    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    pub fn widths(&self) -> &[usize] {
        &self.widths
    }

    /// Whether `group` is this bytecode source over `cycles` cycles.
    pub fn admits(&self, group: &GroupPlan, cycles: usize) -> bool {
        group.columns() == self.columns && group.widths() == self.widths && group.cycles() == cycles
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture failures fail the test")]
mod tests {
    use super::{BytecodeSourcePlan, DigitFields, GroupPlan, TraceLayout};
    use crate::source::trace::TraceBuildError;
    use binary_jolt_arith::decode::SourceParts;
    use binary_jolt_arith::{Addon, Configuration, Layout, Variant, MAX_LOG_K_RAM};

    #[test]
    fn packed_variants_use_configuration_indices_and_reject_absent_lines() {
        for configuration in [
            Configuration::RV64I,
            Configuration::RV64I.with(Addon::M),
            Configuration::ALL_ON,
        ] {
            let layout = Layout::new_with_configuration(4, 6, 0, configuration).unwrap();
            let fields = DigitFields::new(&layout);
            let packed = fields.packed::<u64>().unwrap();
            let parts = SourceParts::from_bits(&layout, &[0; 4]);
            let digits = packed.packer().pack(0, Variant::ADVICE, &parts);
            assert_eq!(
                digits.map(|digits| packed.read(fields.variant(), digits)),
                configuration
                    .selector(Variant::ADVICE)
                    .map(|selector| selector as u64)
            );
            assert_eq!(
                fields.required_bits(),
                fields
                    .bytecode_fields()
                    .iter()
                    .chain(fields.ram_fields())
                    .chain(&[
                        fields.position(),
                        fields.keys_differ(),
                        fields.should_branch(),
                        fields.jalr_low_bit(),
                        fields.variant(),
                    ])
                    .map(|field| field.bits())
                    .sum::<usize>()
            );
        }
        assert!(Configuration::RV64I.selector(Variant::ADVICE).is_none());
    }

    /// The reference prover's 64-bit admission (`binary-jolt-prover`'s `prover::admit`)
    /// relies on this count: an RV64I layout fits a 64-bit word exactly when
    /// `log_K_bytecode + log_K_ram <= 49`, independently of its chunk widths.
    #[test]
    fn rv64i_packed_bits_are_the_index_exponents_plus_fifteen() {
        let mut widest = 0;
        let bytecode_max = Configuration::RV64I.max_log_bytecode();
        for b in 1..=bytecode_max {
            for a in (1..=MAX_LOG_K_RAM).filter(|&a| Layout::new(b, a, 0).is_ok()) {
                let layout = Layout::new(b, a, 0).unwrap();
                let required = DigitFields::new(&layout).required_bits();
                assert_eq!(required, b + a + 15, "({b}, {a})");
                widest = widest.max(required);
            }
        }
        assert_eq!(widest, bytecode_max + MAX_LOG_K_RAM + 15);
        let fields = |b, a| DigitFields::new(&Layout::new(b, a, 0).unwrap());
        assert!(fields(23, 26).packed::<u64>().is_ok());
        assert!(fields(23, 27).packed::<u64>().is_err());
    }

    #[test]
    fn the_word_fit_boundary_reports_required_and_available_bits() {
        let layout = TraceLayout::new(&Layout::new(24, 26, 0).unwrap());
        assert!(matches!(
            layout.fields().packed::<u64>(),
            Err(TraceBuildError::PackedWidth {
                required: 65,
                available: 64
            })
        ));
        assert!(layout.fields().packed::<u128>().is_ok());
    }

    #[test]
    fn bytecode_source_admission_checks_role_width_order_and_cycles() {
        let layout = TraceLayout::new(&Layout::new(9, 10, 0).unwrap());
        let source = BytecodeSourcePlan::new(&layout);
        assert_eq!(source.columns(), &[0, 1]);
        assert_eq!(source.widths(), &[5, 4]);
        let widths = [5, 4, 5, 5];
        let group =
            |columns, widths: &[usize], cycles| GroupPlan::new(columns, widths, cycles, 5).unwrap();
        assert!(source.admits(&group(vec![0, 1], &widths, 64), 64));
        for foreign in [
            group(vec![2, 3], &widths, 64),
            group(vec![1, 0], &widths, 64),
            group(vec![0, 1], &[5, 5], 64),
            group(vec![0, 1], &widths, 32),
        ] {
            assert!(!source.admits(&foreign, 64));
        }
    }
}
