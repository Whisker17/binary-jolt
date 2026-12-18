//! Numeric decoding descriptors derived from a [`TraceLayout`], and CPU decoding.

use super::layout::{
    DigitField, TraceLayout, DECODED_COLUMNS, FLAGS, FLAG_OFFSET, KIND_OFFSET, READ_KINDS,
    REGISTER_OFFSET, STORE_OFFSET,
};
use super::trace::{DigitWord, TraceBuildError};
use binary_jolt_arith::{Configuration, KindSelector, Variant};
use std::convert::Infallible;

/// A bytecode row's packed `rs1 | rs2 << w | rd << 2w` register word, where `w`
/// is the configuration's register-index width: `u16` under `rv64i`, `u32` for
/// the wider operands of a configuration with hidden registers.
pub(crate) trait RegisterWord: Copy {
    fn widen(self) -> u32;
}
impl RegisterWord for u16 {
    #[inline]
    fn widen(self) -> u32 {
        u32::from(self)
    }
}
impl RegisterWord for u32 {
    #[inline]
    fn widen(self) -> u32 {
        self
    }
}

/// Values of the packed variant field.
const VARIANT_INDICES: usize = Variant::SELECTOR_ROWS;

/// One digit column's shift and mask, plus the encoding offset of its value:
/// one for a present digit, zero for a flag whose zero means absence. The encoded
/// digit is `((word >> shift) & mask) + add`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodedField {
    pub shift: usize,
    pub mask: u64,
    pub add: u16,
}

/// How one digit column decodes from a packed word, as an encoded digit: zero for
/// absence, `d + 1` for digit `d`. This is [`TraceDecoder::digit`]'s rule in numeric
/// form for decoders outside this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnDecode {
    Field(EncodedField),
    /// Entry `selector` of the [`TraceDecodePlan::kinds`] row of the cycle's variant.
    Kind {
        selector: usize,
    },
    /// Bits `slot * 5..` of the fetched bytecode row's packed register word,
    /// plus one; absent when the row is outside the bytecode view.
    Register {
        slot: usize,
    },
}

/// The numeric decoding descriptors of one layout, in digit-column order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceDecodePlan {
    pub columns: Vec<ColumnDecode>,
    /// `VARIANT_ROWS` rows of `kind_stride` encoded kind digits; a cycle reads row
    /// `((word >> variant.shift) & variant.mask) % VARIANT_ROWS`.
    pub kinds: Vec<u16>,
    pub kind_stride: usize,
    pub variant: EncodedField,
    /// The masked bytecode row a packed word fetches; `add` is zero.
    pub bytecode_index: EncodedField,
}

impl TraceDecodePlan {
    pub const VARIANT_ROWS: usize = VARIANT_INDICES;
    pub const REGISTER_BITS: usize = Configuration::RV64I.log_register_count();
    /// The most digit columns of any plan: the widest supported field count
    /// and the decoded columns after it. `cuda/inner/inner.cu` `launchable` repeats
    /// this bound.
    pub const MAX_COLUMNS: usize = Arity::MAX + DECODED_COLUMNS;
}

impl EncodedField {
    // `TraceLayout` gives decoded fields at most six bits; the index field is
    // read through `index`, not `read`.
    #[inline]
    pub(super) fn read<D: DigitWord>(self, digits: D) -> u16 {
        ((digits >> self.shift).low_u64() & self.mask) as u16 + self.add
    }

    #[inline]
    pub(super) fn index<D: DigitWord>(self, digits: D) -> usize {
        ((digits >> self.shift).low_u64() & self.mask) as usize
    }
}

/// Declares every supported field count once: the `Arity` tag resolved at
/// construction, and the full and prefix tile decoders it dispatches to.
macro_rules! arities {
    ($($arity:ident = $fields:literal),+ $(,)?) => {
        /// A supported count of digit fields before the variant.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Arity {
            $($arity),+
        }
        impl Arity {
            const MAX: usize = { let mut max = 0; $(if $fields > max { max = $fields; })+ max };

            fn new(fields: usize) -> Option<Self> {
                match fields {
                    $($fields => Some(Self::$arity),)+
                    _ => None,
                }
            }

            fn fields(self) -> usize {
                match self {
                    $(Self::$arity => $fields),+
                }
            }
        }
        impl TraceDecoder {
            /// Decodes every digit column of `rows`, cycle-major; `out` holds
            /// `rows.len() * digit_columns` slots.
            pub(crate) fn decode<D: DigitWord, W: RegisterWord>(&self, rows: &[D], out: &mut [u16], registers: &[W]) {
                match self.arity {
                    $(Arity::$arity => self.cycles::<D, W, $fields, { $fields + DECODED_COLUMNS }>(rows, out, registers),)+
                }
            }

            /// Decodes the columns before the registers, cycle-major; `out` holds
            /// `rows.len() * prefix_columns()` slots.
            pub(crate) fn decode_prefix<D: DigitWord>(&self, rows: &[D], out: &mut [u16]) {
                match self.arity {
                    $(Arity::$arity => self.cycles::<D, u16, $fields, { $fields + REGISTER_OFFSET }>(rows, out, &[]),)+
                }
            }
        }
    };
}

arities!(
    F4 = 4,
    F5 = 5,
    F6 = 6,
    F7 = 7,
    F8 = 8,
    F9 = 9,
    F10 = 10,
    F11 = 11,
    F12 = 12,
    F13 = 13,
    F14 = 14,
    F15 = 15,
    F16 = 16,
    F17 = 17,
    F18 = 18,
    F19 = 19,
    F20 = 20,
    F21 = 21,
    F22 = 22,
    F23 = 23,
    F24 = 24,
    F25 = 25,
    F26 = 26,
);

/// Shifts, masks and lookup tables decoding packed digit words into the
/// layout's digit columns. Row-based register columns read a bytecode row's
/// packed [`RegisterWord`] at the configuration's register-index width.
#[derive(Clone, Debug)]
pub(crate) struct TraceDecoder {
    arity: Arity,
    register_bits: usize,
    fields: [EncodedField; Arity::MAX],
    kinds: [[u16; KindSelector::ALL.len()]; VARIANT_INDICES],
    flags: [EncodedField; FLAGS],
    variant: EncodedField,
    bytecode_index: EncodedField,
}

impl TraceDecoder {
    /// `DecoderArity` when the layout's field count has no declared decoder.
    pub(crate) fn new(layout: &TraceLayout) -> Result<Self, TraceBuildError<Infallible>> {
        let reads = layout.reads();
        let arity = Arity::new(reads.fields.len()).ok_or(TraceBuildError::DecoderArity {
            fields: reads.fields.len(),
        })?;
        let encoded = |field: DigitField, add| EncodedField {
            shift: field.shift(),
            mask: field.mask(),
            add,
        };
        let mut fields = [EncodedField::default(); Arity::MAX];
        for (slot, &field) in fields.iter_mut().zip(&reads.fields) {
            *slot = encoded(field, 1);
        }
        let mut kinds = [[0; KindSelector::ALL.len()]; VARIANT_INDICES];
        for selector in KindSelector::ALL {
            for (index, variant) in layout.layout().configuration().variants().enumerate() {
                kinds[index][selector.index()] = layout
                    .layout()
                    .configuration()
                    .kind_digit(variant, selector)
                    .map_or(0, |digit| digit as u16 + 1);
            }
        }
        let mut flags = [EncodedField::default(); FLAGS];
        for read in reads.flags {
            flags[read.flag.index()] = encoded(read.field, 0);
        }
        Ok(Self {
            arity,
            register_bits: layout.layout().configuration().log_register_count(),
            fields,
            kinds,
            flags,
            variant: encoded(reads.variant, 1),
            bytecode_index: encoded(layout.fields().bytecode_index(), 0),
        })
    }

    /// The masked bytecode row a packed word fetches.
    #[inline]
    pub(crate) fn bytecode_index<D: DigitWord>(&self, digits: D) -> usize {
        self.bytecode_index.index(digits)
    }

    /// Columns decoded from the packed word alone: fields, variant, kinds and flags.
    pub(crate) fn prefix_columns(&self) -> usize {
        self.arity.fields() + REGISTER_OFFSET
    }

    #[inline]
    fn variant_index<D: DigitWord>(&self, digits: D) -> usize {
        // The table's mask also exposes the six-bit index bound to the compiler.
        usize::from(self.variant.read(digits).wrapping_sub(1)) & (self.kinds.len() - 1)
    }

    /// The decoding rule of `column`; `None` past the last column. The one owner of
    /// the column numbering `digit` and `plan` share.
    #[inline]
    fn column(&self, column: usize) -> Option<ColumnDecode> {
        let fields = self.arity.fields();
        Some(if column < fields {
            ColumnDecode::Field(self.fields[column])
        } else if column == fields {
            ColumnDecode::Field(self.variant)
        } else if column < fields + FLAG_OFFSET {
            ColumnDecode::Kind {
                selector: column - fields - KIND_OFFSET,
            }
        } else if column < fields + REGISTER_OFFSET {
            ColumnDecode::Field(self.flags[column - fields - FLAG_OFFSET])
        } else if column < fields + STORE_OFFSET {
            ColumnDecode::Register {
                slot: column - fields - REGISTER_OFFSET,
            }
        } else if column == fields + STORE_OFFSET {
            ColumnDecode::Kind {
                selector: KindSelector::Store.index(),
            }
        } else {
            return None;
        })
    }

    /// One encoded digit: zero for absence, `d + 1` for digit `d`. Only a
    /// register column calls `registers`, with the fetched bytecode row, for that
    /// row's packed register word; its absence makes the digit absent.
    #[inline]
    pub(crate) fn digit<D: DigitWord>(
        &self,
        column: usize,
        digits: D,
        registers: impl FnOnce(usize) -> Option<u32>,
    ) -> Option<usize> {
        let encoded = match self.column(column)? {
            ColumnDecode::Field(field) => field.read(digits),
            ColumnDecode::Kind { selector } => self.kinds[self.variant_index(digits)][selector],
            ColumnDecode::Register { slot } => {
                self.register(registers(self.bytecode_index(digits))?, slot) + 1
            }
        };
        (encoded != 0).then(|| usize::from(encoded - 1))
    }

    /// Register `slot` of a packed register word.
    #[inline]
    fn register(&self, registers: u32, slot: usize) -> u16 {
        ((registers >> (self.register_bits * slot)) & ((1 << self.register_bits) - 1)) as u16
    }

    /// Every column's rule and the tables they read.
    pub(crate) fn plan(&self) -> TraceDecodePlan {
        TraceDecodePlan {
            columns: (0..).map_while(|column| self.column(column)).collect(),
            kinds: self.kinds.iter().flatten().copied().collect(),
            kind_stride: KindSelector::ALL.len(),
            variant: self.variant,
            bytecode_index: self.bytecode_index,
        }
    }

    /// `registers` is indexed by the masked bytecode index of every row when
    /// `COLUMNS` includes the register columns; `TraceView::try_from_host`
    /// checks that it has one entry per index value.
    #[inline]
    fn cycles<D: DigitWord, W: RegisterWord, const FIELDS: usize, const COLUMNS: usize>(
        &self,
        rows: &[D],
        out: &mut [u16],
        registers: &[W],
    ) {
        const { assert!(FIELDS <= Arity::MAX) };
        let fields = &self.fields;
        let outputs = out.as_chunks_mut::<COLUMNS>().0;
        // Identical packed words also fetch the same bytecode register word.
        let count = if rows.len() >= 32 && rows[8..] == rows[..rows.len() - 8] {
            8
        } else {
            rows.len()
        };
        for (&digits, output) in rows[..count].iter().zip(&mut *outputs) {
            for (column, slot) in output[..FIELDS].iter_mut().enumerate() {
                *slot = fields[column].read(digits);
            }
            let variant = self.variant.read(digits);
            output[FIELDS] = variant;
            let kinds = &self.kinds[usize::from(variant.wrapping_sub(1)) & (self.kinds.len() - 1)];
            output[FIELDS + KIND_OFFSET..FIELDS + FLAG_OFFSET]
                .copy_from_slice(&kinds[..READ_KINDS]);
            for (slot, field) in output[FIELDS + FLAG_OFFSET..FIELDS + REGISTER_OFFSET]
                .iter_mut()
                .zip(self.flags)
            {
                *slot = field.read(digits);
            }
            if COLUMNS == FIELDS + DECODED_COLUMNS {
                let packed = registers[self.bytecode_index(digits)].widen();
                for (register, slot) in output[FIELDS + REGISTER_OFFSET..FIELDS + STORE_OFFSET]
                    .iter_mut()
                    .enumerate()
                {
                    *slot = self.register(packed, register) + 1;
                }
                output[FIELDS + STORE_OFFSET] = kinds[KindSelector::Store.index()];
            }
        }
        if count < rows.len() {
            let (pattern, rest) = outputs.split_at_mut(count);
            for chunk in rest.chunks_mut(count) {
                chunk.copy_from_slice(&pattern[..chunk.len()]);
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixture failures fail the test"
)]
mod tests {
    use super::TraceDecoder;
    use crate::source::layout::TraceLayout;
    use crate::source::trace::DigitWord;
    use binary_jolt_arith::{Chunk, Configuration, KindSelector, Layout, Variant};

    /// One cycle's packed inputs, placed at the documented bit positions of a
    /// `(b, a)` layout: bytecode index at bit 0, RAM index at `b`, the six
    /// position bits at `b + a`, the three flags above them and the variant at
    /// `b + a + 9`.
    struct Cycle {
        index: u64,
        ram: u64,
        pos: u8,
        flags: [bool; 3],
        variant: Variant,
        registers: [u8; 3],
    }

    impl Cycle {
        fn word<D: DigitWord>(&self, b: usize, a: usize) -> D {
            let mut word = D::from_u64(self.index)
                | (D::from_u64(self.ram) << b)
                | (D::from_u64(u64::from(self.pos)) << (b + a))
                | (D::from_u64(self.variant.index() as u64) << (b + a + 9));
            for (bit, &flag) in self.flags.iter().enumerate() {
                word = word | (D::from_u64(u64::from(flag)) << (b + a + 6 + bit));
            }
            word
        }

        fn packed_registers(&self) -> u16 {
            self.registers
                .iter()
                .enumerate()
                .map(|(slot, &register)| {
                    u16::from(register) << (Configuration::RV64I.log_register_count() * slot)
                })
                .sum()
        }

        /// Digits by column, from the index's base-`2^bits` decomposition over the
        /// layout's chunk widths and the variant's kind table.
        fn expected(&self, layout: &Layout, columns: &TraceLayout) -> Vec<Option<usize>> {
            let mut digits = vec![None; columns.digit_columns()];
            let mut chunks = |index: u64, chunks: &[Chunk], column: &dyn Fn(usize) -> usize| {
                let mut offset = 0;
                for (chunk, width) in chunks
                    .iter()
                    .map(|chunk| usize::from(chunk.bits()))
                    .enumerate()
                {
                    digits[column(chunk)] = Some(((index >> offset) & ((1 << width) - 1)) as usize);
                    offset += width;
                }
            };
            chunks(self.index, layout.bytecode_ra(), &|chunk| {
                columns.bytecode_chunk(chunk).unwrap()
            });
            chunks(self.ram, layout.ram_ra(), &|chunk| {
                columns.ram_chunk(chunk).unwrap()
            });
            digits[columns.pos(0).unwrap()] = Some(usize::from(self.pos & 7));
            digits[columns.pos(1).unwrap()] = Some(usize::from(self.pos >> 3));
            digits[columns.variant()] = Some(self.variant.index());
            for (column, selector) in [
                (columns.shift_kind(), KindSelector::Shift),
                (columns.access_kind(), KindSelector::Access),
                (columns.key_kind(), KindSelector::Key),
                (columns.branch(), KindSelector::Branch),
                (columns.store(), KindSelector::Store),
            ] {
                digits[column] = self.variant.kind_digit(selector);
            }
            for (column, flag) in [
                columns.keys_differ(),
                columns.should_branch(),
                columns.jalr_low_bit(),
            ]
            .into_iter()
            .zip(self.flags)
            {
                digits[column] = flag.then_some(0);
            }
            for (column, register) in [columns.rs1(), columns.rs2(), columns.rd()]
                .into_iter()
                .zip(self.registers)
            {
                digits[column] = Some(usize::from(register));
            }
            digits
        }
    }

    fn encode(digits: &[Option<usize>]) -> Vec<u16> {
        digits
            .iter()
            .map(|digit| digit.map_or(0, |digit| digit as u16 + 1))
            .collect()
    }

    fn twenty_field_layout() -> Layout {
        Layout::new(24, 32, 0)
            .unwrap()
            .with_read_address_counts(9, 9)
            .unwrap()
    }

    fn check<D: DigitWord>(layout: Layout, arity: usize) {
        let (b, a) = (layout.log_K_bytecode(), layout.log_K_ram());
        let columns = TraceLayout::new(&layout);
        let decoder = TraceDecoder::new(&columns).unwrap();
        assert_eq!(decoder.arity.fields(), arity, "({b}, {a})");
        let mask = |bits: usize| u64::MAX >> (64 - bits);
        let wide = Cycle {
            index: 0x00a5_a5a5 & mask(b),
            ram: 0x5b6d_b6db_6db6 & mask(a),
            pos: 0b101_110,
            flags: [true, false, true],
            variant: Variant::ALL[arity % 44],
            registers: [0, 0, 0],
        };
        let small = Cycle {
            index: 1,
            ram: mask(a),
            pos: 0b010_001,
            flags: [false, true, false],
            variant: Variant::ALL[(3 * arity + 1) % 44],
            registers: [31, 7, 18],
        };
        let rows: [D; 2] = [wide.word(b, a), small.word(b, a)];
        let registers = [0, small.packed_registers()];

        let prefix = decoder.prefix_columns();
        let mut out = vec![u16::MAX; 2 * prefix];
        decoder.decode_prefix(&rows, &mut out);
        for (cycle, decoded) in [&wide, &small].into_iter().zip(out.chunks_exact(prefix)) {
            assert_eq!(
                decoded,
                &encode(&cycle.expected(&layout, &columns))[..prefix],
                "({b}, {a}) prefix"
            );
        }

        let expected = small.expected(&layout, &columns);
        let mut out = vec![u16::MAX; columns.digit_columns()];
        decoder.decode(&rows[1..], &mut out, &registers);
        assert_eq!(out, encode(&expected), "({b}, {a}) full");
        let mut repeated = [rows[1]; 32];
        let mut tile = vec![u16::MAX; repeated.len() * out.len()];
        decoder.decode(&repeated, &mut tile, &registers);
        assert_eq!(tile, out.repeat(repeated.len()));
        repeated[17] = rows[0];
        let mut mixed = vec![u16::MAX; repeated.len() * prefix];
        decoder.decode_prefix(&repeated, &mut mixed);
        assert_eq!(
            &mixed[17 * prefix..18 * prefix],
            &encode(&wide.expected(&layout, &columns))[..prefix]
        );

        let lookup = |row: usize| registers.get(row).copied().map(u32::from);
        for (column, &digit) in expected.iter().enumerate() {
            assert_eq!(
                decoder.digit(column, rows[1], lookup),
                digit,
                "({b}, {a}) column {column}"
            );
        }
        assert_eq!(
            decoder.digit(columns.digit_columns(), rows[1], lookup),
            None
        );
        assert_eq!(decoder.bytecode_index(rows[0]), wide.index as usize);
    }

    /// Checks a literal packed word against literal digits plus one (zero for
    /// absence), through `decode_prefix` for the columns before `rs1` and
    /// through `digit` for every column. `registers` is a literal packed
    /// register word, so no bytecode rows are built.
    fn check_frozen<D: DigitWord>(
        layout: Layout,
        packed: D,
        index: usize,
        registers: u16,
        prefix_columns: usize,
        expected: &[u16],
    ) {
        let (b, a) = (layout.log_K_bytecode(), layout.log_K_ram());
        let columns = TraceLayout::new(&layout);
        let decoder = TraceDecoder::new(&columns).unwrap();
        assert_eq!(decoder.bytecode_index(packed), index, "({b}, {a})");
        assert_eq!(columns.digit_columns(), expected.len(), "({b}, {a})");
        assert_eq!(decoder.prefix_columns(), prefix_columns, "({b}, {a})");
        assert_eq!(columns.rs1(), prefix_columns, "({b}, {a})");
        let mut prefix = vec![u16::MAX; prefix_columns];
        decoder.decode_prefix(&[packed], &mut prefix);
        assert_eq!(prefix, expected[..prefix_columns], "({b}, {a}) prefix");
        for (column, &encoded) in expected.iter().enumerate() {
            assert_eq!(
                decoder.digit(column, packed, |row| {
                    (row == index).then_some(u32::from(registers))
                }),
                encoded.checked_sub(1).map(usize::from),
                "({b}, {a}) column {column}"
            );
        }
        assert_eq!(
            decoder.digit(expected.len(), packed, |_| Some(u32::from(registers))),
            None
        );
    }

    #[test]
    fn frozen_literal_words_decode_at_both_widths() {
        // Index 0x5a, RAM index 0x3c9_e1b7, position 0b100_011, flags 0b101
        // and variant 25, with `rs1 = 31`, `rs2 = 7` and `rd = 18`. Chunk
        // widths are `[3, 3, 2]` and `[5, 5, 5, 5, 4, 4]`.
        check_frozen::<u64>(
            Layout::new(8, 28, 0).unwrap(),
            0x3_3633_c9e1_b75a,
            0x5a,
            31 | (7 << Configuration::RV64I.log_register_count())
                | (18 << (2 * Configuration::RV64I.log_register_count())),
            19,
            &[
                3, 4, 2, 24, 14, 25, 20, 13, 4, 4, 5, 26, 0, 11, 0, 0, 1, 0, 1, 32, 8, 19, 1,
            ],
        );
        // Registers come from the bytecode row's register word, here `rs1 = 1`,
        // `rs2 = 2`, `rd = 0`. Chunk widths are `[3; 8]` and `[4; 7]`.
        let registers = 1 | (2 << Configuration::RV64I.log_register_count());
        check_frozen::<u128>(
            Layout::new(24, 28, 0).unwrap(),
            0x3_3edd_6543_21ab_cdef,
            0xab_cdef,
            registers,
            25,
            &[
                8, 6, 8, 7, 5, 8, 3, 6, 2, 3, 4, 5, 6, 7, 14, 6, 6, 26, 0, 11, 0, 0, 1, 1, 1, 2, 3,
                1, 1,
            ],
        );
        // Nine chunks per index reach the twenty-field arm with RAM index 0x3210_abcd.
        check_frozen::<u128>(
            twenty_field_layout(),
            0x0033_ed32_10ab_cdab_cdef,
            0xab_cdef,
            registers,
            28,
            &[
                8, 6, 8, 7, 5, 8, 3, 3, 3, 14, 13, 12, 11, 1, 2, 5, 5, 2, 6, 6, 26, 0, 11, 0, 0, 1,
                1, 1, 2, 3, 1, 1,
            ],
        );
    }

    #[test]
    fn every_arity_decodes_literal_words_at_both_widths() {
        // The arity is `d_b + d_r + 2`. Through `(16, 32)` the packed word fits
        // `u64` (`16 + 32 + 15 = 63` bits); every layout of arity 16 to 20 has
        // `b + a >= 50`, so at least 65 packed bits.
        for (b, a, arity) in [
            (1, 5, 4),
            (1, 6, 5),
            (1, 11, 6),
            (1, 16, 7),
            (1, 21, 8),
            (1, 26, 9),
            (1, 30, 10),
            (3, 32, 11),
            (6, 32, 12),
            (10, 32, 13),
            (13, 32, 14),
            (16, 32, 15),
        ] {
            let layout = Layout::new(b, a, 0).unwrap();
            check::<u64>(layout.clone(), arity);
            check::<u128>(layout, arity);
        }
        for (b, a, arity) in [(18, 32, 16), (20, 32, 17), (22, 32, 18), (24, 32, 19)] {
            check::<u128>(Layout::new(b, a, 0).unwrap(), arity);
        }
        check::<u128>(twenty_field_layout(), 20);
    }
}
