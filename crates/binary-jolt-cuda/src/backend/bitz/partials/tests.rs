#![expect(
    unsafe_code,
    clippy::unwrap_used,
    reason = "bounded partial-word fixtures"
)]

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ProofPrime};
use binary_jolt_verifier::bitz::{piop::IntegerLayout, tensor::CoefficientTensor};

use crate::bitz::compact::{
    folded::{montgomery, RecordMetadata},
    CompactClassInput,
};
use crate::bitz::launch::{BitzBitViewArgs, ResidentColumnArgs, TensorSubsetArgs};
use crate::device::launch::blocks_for;
use crate::prime_word::{PrimeConstants, PrimeWord};

unsafe extern "C" {
    fn binary_jolt_bitz_partial_host(
        subsets: *const TensorSubsetArgs,
        columns: *const ResidentColumnArgs,
    );
}

const SCRATCH: usize = (256 / 8) * 256;

struct Fixture {
    packet: Vec<u64>,
    levels: Vec<(TensorSubsetArgs, ResidentColumnArgs)>,
    expected: Vec<u64>,
}

fn packed_rectangles(layout: &IntegerLayout, bytes: &[Vec<u8>; MOpcode::ALL.len()]) -> Vec<u64> {
    let mut packed = vec![0u64; (1usize << layout.log_bits()).div_ceil(64)];
    for rectangle in layout.rectangles() {
        let block = &layout.blocks()[rectangle.block];
        let opcode = block.opcode().unwrap();
        let class = opcode.class();
        let bits = class.logical_bits() as usize;
        let stride = bits.div_ceil(8);
        let dummy = opcode.dummy();
        let width = 1usize << rectangle.log_width;
        for row in 0..1usize << block.log_capacity {
            for column in 0..width {
                let bit = rectangle.first_bit as usize + column;
                let value = if bit >= bits {
                    0
                } else if row < block.records as usize {
                    let rank = layout.rank_start(rectangle.block) as usize + row;
                    (bytes[opcode as usize][rank * stride + bit / 8] >> (bit % 8)) & 1
                } else {
                    class
                        .views()
                        .iter()
                        .find_map(|view| {
                            let start = view.offset as usize;
                            let width = view.kind.width(class.width()) as usize;
                            (start <= bit && bit < start + width).then(|| {
                                ((view.kind.value(class.width(), &dummy) >> (bit - start)) & 1)
                                    as u8
                            })
                        })
                        .unwrap_or(0)
                };
                let position = rectangle.offset as usize + row * width + column;
                packed[position / 64] |= u64::from(value) << (position % 64);
            }
        }
    }
    packed
}

impl Fixture {
    fn new(fq: &ProofPrime<'_>, selected: Option<MOpcode>) -> Self {
        let counts = MOpcode::ALL.map(|op| {
            if selected.is_none_or(|s| s == op) {
                3
            } else {
                0
            }
        });
        let layout = IntegerLayout::new(&counts).unwrap();
        let bytes: [Vec<u8>; MOpcode::ALL.len()] = std::array::from_fn(|index| {
            let bits = MOpcode::ALL[index].class().logical_bits() as usize;
            let stride = bits.div_ceil(8);
            (0..counts[index] as usize)
                .flat_map(|row| {
                    let mut bytes = (0..stride)
                        .map(|byte| (row * 31 + byte * 7 + 0xa5) as u8)
                        .collect::<Vec<_>>();
                    if !bits.is_multiple_of(8) {
                        *bytes.last_mut().unwrap() &= (1 << (bits % 8)) - 1;
                    }
                    bytes
                })
                .collect()
        });
        let inputs = layout
            .m_blocks()
            .map(|(opcode, _)| CompactClassInput {
                opcode,
                logical: &bytes[opcode as usize],
                cycles: &[0, 1, 2],
            })
            .collect::<Vec<_>>();
        let mut packed = packed_rectangles(&layout, &bytes);
        let meta = RecordMetadata::new(fq, &layout).unwrap();
        let (payload, _) = meta.pack_fixture(&inputs, &[]).unwrap();
        let [classes, _, _, rectangles] = meta.descriptors();
        let (bytes, tail) = payload.as_chunks::<8>();
        assert_eq!(tail, b"");
        let mut packet = bytes
            .iter()
            .copied()
            .map(u64::from_le_bytes)
            .collect::<Vec<_>>();
        let classes_at = packet.len() as u64 * 8;
        packet.extend(classes);
        let rectangles_at = packet.len() as u64 * 8;
        packet.extend(rectangles);
        let mut view = BitzBitViewArgs {
            p: [0, classes_at, rectangles_at, 0],
            rectangles: rectangles.len() as u64 / 5,
            bit_offset: 0,
            compact: 1,
        };
        let mut tensor = CoefficientTensor::new(
            (0..layout.log_bits())
                .map(|i| {
                    [
                        fq.from_u64((i * 3 + 1) as u64),
                        fq.from_u64((i * 7 + 2) as u64),
                    ]
                })
                .collect(),
        );
        let initial = 1usize << (layout.log_bits() - 3);
        let mut levels = Vec::new();
        let mut expected = Vec::new();
        for (i, r) in [3, 8, 8, 8].into_iter().enumerate() {
            let columns = initial >> i;
            if i == 3 {
                expected.resize(4 * initial, 0);
            }
            let output_word = expected.len() as u64;
            let rows = 1u64 << r;
            let factors = packet.len() as u64 * 8;
            for &factor in tensor.factors()[..r].iter().flatten() {
                let word = montgomery(fq, factor);
                packet.extend([word.lo, word.hi]);
            }
            levels.push((
                TensorSubsetArgs {
                    constants: PrimeConstants::new(fq.modulus()),
                    factors,
                    tables: 0,
                    rows,
                    row_log: r as u32,
                    width: 8,
                    blocks: (rows / 8) as u32,
                    reserved: 0,
                },
                ResidentColumnArgs {
                    view,
                    tables: 0,
                    output: 0,
                    output_word,
                    rows,
                    columns: columns as u64,
                    width: 8,
                    blocks: blocks_for(columns as u64).unwrap(),
                },
            ));
            let lifts = tensor.table(fq, 0..r);
            for column in 0..columns {
                let sum: u128 = lifts
                    .iter()
                    .enumerate()
                    .filter_map(|(row, &lift)| {
                        let bit = column * lifts.len() + row;
                        (packed[bit / 64] >> (bit % 64) & 1 != 0).then(|| fq.to_canonical(lift))
                    })
                    .sum();
                expected.extend([sum as u64, (sum >> 64) as u64]);
            }
            packed = expected[output_word as usize..].to_vec();
            tensor = tensor.next_level(fq, r);
            view = BitzBitViewArgs {
                p: [0; 4],
                rectangles: 0,
                bit_offset: output_word * 64,
                compact: 0,
            };
        }
        Self {
            packet,
            levels,
            expected,
        }
    }

    fn passes(
        &self,
        input: u64,
        tables: u64,
        output: u64,
    ) -> impl Iterator<Item = (TensorSubsetArgs, ResidentColumnArgs)> + '_ {
        self.levels
            .iter()
            .copied()
            .map(move |(mut subset, mut columns)| {
                subset.factors += input;
                subset.tables = tables;
                columns.tables = tables;
                columns.output = output;
                if columns.view.compact == 1 {
                    for address in &mut columns.view.p[..3] {
                        *address += input;
                    }
                } else {
                    columns.view.p[0] = output;
                }
                (subset, columns)
            })
    }
}

fn compare(singletons: usize, mut run: impl FnMut(&Fixture) -> Vec<u64>) {
    Modulus::new((1 << 89) - 1).unwrap().with_proof_prime(|fq| {
        for selected in MOpcode::ALL
            .into_iter()
            .take(singletons)
            .map(Some)
            .chain([None])
        {
            let f = Fixture::new(&fq, selected);
            assert_eq!(run(&f), f.expected, "{selected:?}");
        }
    });
}

// keep: (c) all four partial levels must match sums from independently packed rectangles.
#[test]
fn resident_recursive_partials_and_tensor_weights() {
    compare(MOpcode::ALL.len(), |f| {
        let mut output = vec![0u64; f.expected.len()];
        let mut tables = vec![PrimeWord::default(); SCRATCH];
        for (subset, columns) in f.passes(
            f.packet.as_ptr() as u64,
            tables.as_mut_ptr() as u64,
            output.as_mut_ptr() as u64,
        ) {
            // SAFETY: each pass fits the scratch and reads only earlier output words.
            unsafe { binary_jolt_bitz_partial_host(&raw const subset, &raw const columns) };
        }
        output
    });
}

// keep: (c) the device must preserve recursive words and zero the padding between levels.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA device"]
fn native_resident_recursive_partials_and_tensor_weights() {
    use super::{
        binary_jolt_launch_bitz_partial_resident_columns as columns,
        binary_jolt_launch_bitz_partial_tensor_subsets as subsets,
        binary_jolt_launch_bitz_partial_zero_rows as zero, ZeroRowsArgs,
    };
    use crate::device::{Device, DeviceTable, Shape};
    use crate::native_suite::extent;
    use jolt_field::F128;

    compare(extent(MOpcode::ALL.len(), 1), |f| {
        let mut shape = Shape::new(0, 1, Vec::new());
        let input = shape.table(f.packet.len(), 0..=0).unwrap();
        let scratch = shape.table::<F128>(SCRATCH, 0..=0).unwrap();
        let output = shape.table(f.expected.len(), 0..=0).unwrap();
        let ctx = Device::new(0, &shape).unwrap().begin().unwrap();
        let packet = DeviceTable::from_host(&ctx, input, &f.packet).unwrap();
        let tables = ctx.reserve(scratch, SCRATCH).unwrap();
        let out = DeviceTable::from_host(&ctx, output, &vec![u64::MAX; f.expected.len()]).unwrap();
        let words = out.len() as u64;
        let args = ZeroRowsArgs {
            output: out.device_mut().addr() as u64,
            offset: 0,
            words,
            blocks: blocks_for(words).unwrap(),
            reserved: 0,
        };
        let leases = [&packet.ordered_fields(), &tables, &out.ordered_fields()];
        ctx.launch("partial zero rows", leases.into_iter(), |stream| {
            // SAFETY: the output lease holds exactly words elements.
            unsafe { zero(stream, &raw const args) }
        })
        .unwrap();
        for (subset, cols) in f.passes(
            packet.device().addr() as u64,
            tables.device_mut().addr() as u64,
            args.output,
        ) {
            // SAFETY: the three leases cover the packet, the largest lookup and every level.
            ctx.launch(
                "partial tensor subsets",
                leases.into_iter(),
                |stream| unsafe { subsets(stream, &raw const subset) },
            )
            .unwrap();
            // SAFETY: source and destination words are disjoint within the leased output.
            ctx.launch("partial columns", leases.into_iter(), |stream| unsafe {
                columns(stream, &raw const cols)
            })
            .unwrap();
        }
        out.to_host().unwrap()
    });
}
