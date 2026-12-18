#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixed test inputs and packing contracts fail by panicking"
)]

use super::{PackedLogical, PackedRows};
use crate::bitz::piop::Witness;
use crate::bitz::witness::source::{RecordSource, RECORD_TILE};
use crate::bitz::witness::WitnessError;
use binary_jolt_arith::integer::{IntegerClass, MOpcode, Record};
use binary_jolt_verifier::bitz::piop::{BigintCounts, IntegerLayout, RecordCounts, Rectangle};
use rayon::ThreadPoolBuilder;
use std::sync::atomic::{AtomicUsize, Ordering};

// keep: (d) staged byte windows reproduce live record order in both logical layouts
#[test]
fn compact_windows_match_catalogue_bits() {
    let mut witness = Witness::default();
    for (opcode, count) in [(MOpcode::MUL, 3), (MOpcode::DIV, 2101)] {
        witness.records[opcode as usize] = (0..count)
            .map(|i| opcode.encode(u64::MAX - i, i + 1))
            .collect();
    }
    let counts = witness.counts();
    for layout in [
        IntegerLayout::new(&counts).unwrap(),
        IntegerLayout::from_shared(&counts, 12, 9).unwrap(),
    ] {
        let packed = PackedLogical::new(&layout, &witness).unwrap();
        for (opcode, _) in layout.m_blocks() {
            let class = opcode.class();
            let stride = (class.logical_bits() as usize).div_ceil(8);
            let records = &witness.records[opcode as usize];
            let mut output = vec![255; records.len() * stride];
            let (head, rest) = output.split_at_mut(19);
            packed.copy_compact(opcode, records.len(), 0, head).unwrap();
            packed
                .copy_compact(opcode, records.len(), 19, rest)
                .unwrap();
            for (row, record) in output.chunks_exact(stride).zip(records) {
                for (byte, &value) in row.iter().enumerate() {
                    for bit in 0..8 {
                        assert_eq!(
                            u64::from(value >> bit & 1),
                            catalogue_bit(class, record, byte * 8 + bit)
                        );
                    }
                }
            }
        }
    }
}

struct CountedRecords {
    witness: Witness,
    reads: [Vec<AtomicUsize>; MOpcode::ALL.len()],
    maximum_buffer: AtomicUsize,
    dummy_requests: AtomicUsize,
}

impl CountedRecords {
    fn new(witness: Witness) -> Self {
        let reads = witness
            .records
            .each_ref()
            .map(|records| (0..records.len()).map(|_| AtomicUsize::new(0)).collect());
        Self {
            witness,
            reads,
            maximum_buffer: AtomicUsize::new(0),
            dummy_requests: AtomicUsize::new(0),
        }
    }
}

impl RecordSource for CountedRecords {
    fn counts(&self) -> RecordCounts {
        self.witness.counts()
    }

    fn fill_records(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [Record],
    ) -> Result<(), WitnessError> {
        let _ = self.maximum_buffer.fetch_max(out.len(), Ordering::Relaxed);
        if out.is_empty() {
            return Ok(());
        }
        let end = start.checked_add(out.len()).ok_or(WitnessError::Shape)?;
        let Some(records) = self.witness.records[opcode as usize].get(start..end) else {
            let _ = self.dummy_requests.fetch_add(out.len(), Ordering::Relaxed);
            return Err(WitnessError::Shape);
        };
        for ((record, output), reads) in records
            .iter()
            .zip(out)
            .zip(&self.reads[opcode as usize][start..end])
        {
            let _ = reads.fetch_add(1, Ordering::Relaxed);
            *output = *record;
        }
        Ok(())
    }
}

fn catalogue_bit(class: &IntegerClass, record: &Record, logical: usize) -> u64 {
    class
        .views()
        .iter()
        .find_map(|view| {
            let bit = logical.checked_sub(view.offset as usize)?;
            (bit < view.kind.width(class.width()) as usize)
                .then(|| (view.kind.value(class.width(), record) >> bit) & 1)
        })
        .unwrap_or(0)
}

#[test]
fn packed_input_reads_live_records_once_in_bounded_tiles_and_preserves_supplied_bits() {
    let operands = [
        (0, 0),
        (u64::MAX, 3),
        (i64::MIN as u64, u64::MAX),
        (0x1234_5678_8000_0000, 0x7654_3210_ffff_ffff),
        (0x1234_5678_ffff_fff1, 0x9abc_def0_0000_0003),
    ];
    let mut witness = Witness::default();
    for opcode in MOpcode::ALL {
        witness.records[opcode as usize] = (0..RECORD_TILE + 3)
            .map(|slot| {
                let (lhs, rhs) = operands[slot % operands.len()];
                let mut record = opcode.encode(lhs, rhs);
                if slot % 3 != 0 {
                    record.rd ^= 0xfedc_ba98_7654_3210;
                    record.advice ^= (slot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    record.position = (slot % 128) as u8;
                    record.zero_divisor = !record.zero_divisor;
                    record.overflow = !record.overflow;
                    record.keys_differ = !record.keys_differ;
                }
                record
            })
            .collect();
    }
    let source = CountedRecords::new(witness);
    let layout = IntegerLayout::new(&source.counts()).unwrap();
    let packed = PackedLogical::new(&layout, &source).unwrap();
    assert!(source.maximum_buffer.load(Ordering::Relaxed) <= RECORD_TILE);
    assert_eq!(source.dummy_requests.load(Ordering::Relaxed), 0);
    for (opcode, reads) in MOpcode::ALL.into_iter().zip(&source.reads) {
        for (slot, reads) in reads.iter().enumerate() {
            assert_eq!(reads.load(Ordering::Relaxed), 1, "{opcode:?} slot {slot}");
        }
    }

    let mut expected = vec![0u64; packed.words().len()];
    for rectangle in layout.rectangles() {
        let block = layout.blocks()[rectangle.block];
        let opcode = block.opcode().unwrap();
        let class = opcode.class();
        let dummy = opcode.dummy();
        let first = layout.rank_start(rectangle.block) as usize;
        for slot in 0..1usize << block.log_capacity {
            let record = source.witness.records[opcode as usize]
                .get(first + slot)
                .unwrap_or(&dummy);
            for bit in 0..1usize << rectangle.log_width {
                let logical = rectangle.first_bit as usize + bit;
                let target = rectangle.offset as usize + (slot << rectangle.log_width) + bit;
                expected[target / 64] |= catalogue_bit(class, record, logical) << (target % 64);
            }
        }
        let rows = packed.rectangle(rectangle);
        assert!(std::ptr::eq(rows.logical, &raw const packed));
        assert_eq!(rows.logical.words.as_ptr(), packed.words.as_ptr());
        assert_eq!(rows.live, block.records as usize);
        assert_eq!(rows.capacity, 1 << block.log_capacity);
        for byte in 0..rows.row_bytes() {
            let expected = (0..8)
                .filter(|&bit| 8 * byte + bit < 1usize << rectangle.log_width)
                .fold(0u8, |value, bit| {
                    value
                        | ((catalogue_bit(
                            class,
                            &dummy,
                            rectangle.first_bit as usize + 8 * byte + bit,
                        ) as u8)
                            << bit)
                });
            assert_eq!(rows.dummy_byte(byte), expected);
        }
    }
    assert_eq!(packed.words(), expected);
}

#[test]
fn subbyte_rows_borrow_one_backing_and_read_fixed_patterns_across_words() {
    let mut witness = Witness::default();
    witness.records[MOpcode::REMU as usize] = vec![MOpcode::REMU.dummy(); 67];
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let mut packed = PackedLogical::new(&layout, &witness).unwrap();
    let patterns = [
        0xfedc_ba98_7654_3210,
        0x0123_4567_89ab_cdef,
        0x9696_5a5a_c3c3_0f0f,
    ];
    for (index, word) in packed.words.iter_mut().enumerate() {
        *word = patterns[index % patterns.len()];
    }
    let backing = packed.words.as_ptr();
    // The canonical catalogue has no four-bit rectangle. This raw descriptor checks that reader width.
    for log_width in [0, 1, 2] {
        let rectangle = Rectangle {
            block: 0,
            first_bit: 0,
            log_width,
            log_size: log_width + 7,
            offset: 61,
        };
        let rows = PackedRows {
            logical: &packed,
            rectangle,
            live: 67,
            capacity: 128,
        };
        assert!(std::ptr::eq(rows.logical, &raw const packed));
        assert_eq!(rows.logical.words.as_ptr(), backing);
        assert_eq!(rows.row_bytes(), 1);
        let width = 1usize << log_width;
        for slot in 0..rows.capacity {
            let expected = (0..width).fold(0u8, |value, bit| {
                let physical = 61 + slot * width + bit;
                let word = patterns[(physical / 64) % patterns.len()];
                value | (((word >> (physical % 64)) & 1) as u8) << bit
            });
            assert_eq!(rows.byte(slot, 0), expected, "width {width}, slot {slot}");
        }
    }
}

// keep: (c) class-local reads cross a slot boundary and never replay records for reserved rows.
#[test]
fn split_m_spans_match_one_padded_class() {
    let opcode = MOpcode::DIVU;
    let live = 4096 + RECORD_TILE + 1;
    let mut witness = Witness::default();
    witness.records[opcode as usize] = (0..live as u64)
        .map(|i| opcode.encode(u64::MAX - i, i + 1))
        .collect();
    let capacity = 4096_usize + 2048 + 1024;
    let counts = witness.counts();
    let layout = |slots: usize| {
        let mut capacities = counts;
        capacities[opcode as usize] = slots as u64;
        let mut layout = IntegerLayout::new(&capacities).unwrap();
        layout
            .bind_bigint_counts(&counts, &BigintCounts::default())
            .unwrap();
        layout
    };
    let reference = PackedLogical::new(&layout(capacity.next_power_of_two()), &witness).unwrap();
    let split = layout(capacity);
    assert_eq!(split.blocks().len(), 3);
    let source = CountedRecords::new(witness);
    let packed = ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| PackedLogical::new(&split, &source))
        .unwrap();
    let dummy = opcode.dummy();
    for rank in 0..capacity {
        let record = source.witness.records[opcode as usize]
            .get(rank)
            .unwrap_or(&dummy);
        let views = packed.views(opcode, rank);
        assert_eq!(views, reference.views(opcode, rank));
        for (view, actual) in opcode.class().views().iter().zip(views) {
            assert_eq!(
                actual,
                view.kind.value(opcode.width(), record),
                "rank {rank}"
            );
        }
    }
    let mut bytes = [0; 127];
    let mut expected = [0; 127];
    let start = 4096 * (opcode.class().logical_bits() as usize).div_ceil(8) - 19;
    packed
        .copy_compact(opcode, live, start, &mut bytes)
        .unwrap();
    reference
        .copy_compact(opcode, live, start, &mut expected)
        .unwrap();
    assert_eq!(bytes, expected);
    assert!(source.reads[opcode as usize]
        .iter()
        .all(|r| r.load(Ordering::Relaxed) == 1));
    assert_eq!(source.dummy_requests.load(Ordering::Relaxed), 0);
}
