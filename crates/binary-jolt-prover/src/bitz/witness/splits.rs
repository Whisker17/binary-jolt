use binary_jolt_arith::integer::{MOpcode, Record, RecordFlag, ViewKind, Width};
use binary_jolt_verifier::bitz::bridge::claims::SourceShape;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, TableBits};
use binary_jolt_verifier::bitz::leaves::{LeafSource, PieceClass};
use jolt_field::F128;

use crate::bitz::bridge::sources::projection::{Projection, Request};
use crate::bitz::piop::BigintRows;

use super::source::{RecordReader, RecordSource, RECORD_TILE};
use super::{PackedLogical, WitnessError};

#[derive(PartialEq, Eq)]
struct SourceSelector {
    opcode: MOpcode,
    read: LeafSource,
    packed: Option<PackedRead>,
}

#[derive(PartialEq, Eq)]
enum PackedRead {
    Bits { view: usize, shift: u32, mask: u64 },
    Complement { view: usize, sign: usize, mask: u64 },
}

impl SourceSelector {
    fn new(class: PieceClass, weights: &Omega) -> Result<Self, WitnessError> {
        let (opcode, read) = LeafSource::of_class(class).ok_or(WitnessError::Shape)?;
        let width = opcode.width();
        let views = opcode.class().views();
        let find = |kind| views.iter().position(|view| view.kind == kind);
        let bits =
            |kind, shift, mask| find(kind).map(|view| PackedRead::Bits { view, shift, mask });
        let packed = match read {
            LeafSource::Word(word) => {
                let unrepresented_bits = width.bits() < u64::BITS
                    && weights
                        .table_tensors()
                        .iter()
                        .flat_map(|tensor| tensor.bit_tables())
                        .any(|row| {
                            row.get(width.bits() as usize..).is_some_and(|high| {
                                high.iter().any(|&weight| weight != F128::default())
                            })
                        });
                if unrepresented_bits {
                    None
                } else {
                    bits(ViewKind::Word(word), 0, width.mask())
                        .or_else(|| {
                            let view = find(ViewKind::Tagged(word))?;
                            Some(PackedRead::Complement {
                                view,
                                sign: view,
                                mask: width.mask() >> 1,
                            })
                        })
                        .or_else(|| {
                            views.iter().enumerate().find_map(|(view, field)| {
                                let ViewKind::Complement { word: source, sign } = field.kind else {
                                    return None;
                                };
                                (source == word).then_some(())?;
                                let sign = find(ViewKind::Word(sign))
                                    .or_else(|| find(ViewKind::Tagged(sign)))?;
                                Some(PackedRead::Complement {
                                    view,
                                    sign,
                                    mask: width.mask(),
                                })
                            })
                        })
                }
            }
            LeafSource::Flag(flag) => bits(ViewKind::Flag(flag), 0, 1).or_else(|| {
                (flag == RecordFlag::ZeroDivisor).then_some(())?;
                bits(ViewKind::GapWithZero, width.sign_bit(), 1)
            }),
            LeafSource::Quotient => bits(ViewKind::Quotient, 0, width.mask()),
            LeafSource::Gap => bits(ViewKind::GapWithZero, 0, width.mask() >> 1),
        };
        Ok(Self {
            opcode,
            read,
            packed,
        })
    }

    fn word(&self, record: &Record) -> u64 {
        match self.read {
            LeafSource::Word(word) => ViewKind::Word(word).value(Width::DOUBLEWORD, record),
            LeafSource::Flag(flag) => ViewKind::Flag(flag).value(self.opcode.width(), record),
            LeafSource::Quotient => ViewKind::Quotient.value(self.opcode.width(), record),
            LeafSource::Gap => {
                ViewKind::GapWithZero.value(self.opcode.width(), record)
                    & (self.opcode.width().mask() >> 1)
            }
        }
    }

    fn packed(&self, logical: &PackedLogical, slot: usize) -> Option<u64> {
        let get = |view| logical.view(self.opcode, slot, view);
        self.packed.as_ref().map(|read| match *read {
            PackedRead::Bits { view, shift, mask } => (get(view) >> shift) & mask,
            PackedRead::Complement { view, sign, mask } => {
                let value = get(view);
                let sign = if sign == view { value } else { get(sign) };
                value ^ (mask & 0u64.wrapping_sub(sign >> self.opcode.width().sign_bit()))
            }
        })
    }
}

/// Evaluates every ordered split of one source through the class batch.
#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn evaluate(
    class: PieceClass,
    weights: &[&Omega],
    source: &dyn RecordSource,
    logical: &PackedLogical,
) -> Result<Vec<F128>, WitnessError> {
    if weights.is_empty() {
        return LeafSource::of_class(class)
            .map(|_| Vec::new())
            .ok_or(WitnessError::Shape);
    }
    let jobs = weights
        .iter()
        .map(|&weight| (class, weight))
        .collect::<Vec<_>>();
    evaluate_batch(&jobs, source, logical)
}

struct SplitClass<'a> {
    opcode: MOpcode,
    selectors: Vec<SourceSelector>,
    requests: Vec<(usize, Request<'a>)>,
}

/// One scan per opcode. Packed views and decoded records share the same tile.
pub(crate) fn evaluate_batch(
    jobs: &[(PieceClass, &Omega)],
    source: &dyn RecordSource,
    logical: &PackedLogical,
) -> Result<Vec<F128>, WitnessError> {
    let mut groups: Vec<SplitClass<'_>> = Vec::new();
    for (index, &(class, omega)) in jobs.iter().enumerate() {
        let selector = SourceSelector::new(class, omega)?;
        let group = if let Some(group) = groups
            .iter()
            .position(|group| group.opcode == selector.opcode)
        {
            group
        } else {
            groups.push(SplitClass {
                opcode: selector.opcode,
                selectors: Vec::new(),
                requests: Vec::new(),
            });
            groups.len() - 1
        };
        let SplitClass {
            selectors,
            requests,
            ..
        } = &mut groups[group];
        let shape = if selector.read.bits() == TableBits::Scalar {
            SourceShape::Scalar
        } else {
            SourceShape::Word
        };
        let slot = if let Some(slot) = selectors.iter().position(|other| *other == selector) {
            slot
        } else {
            selectors.push(selector);
            selectors.len() - 1
        };
        requests.push((
            index,
            Request {
                source: slot,
                shape,
                omega,
            },
        ));
    }

    let mut result = vec![F128::default(); jobs.len()];
    for SplitClass {
        opcode,
        selectors,
        requests,
    } in groups
    {
        let reader = RecordReader::source(opcode, source);
        let (indices, requests): (Vec<_>, Vec<_>) = requests.into_iter().unzip();
        let plan = Projection::new(reader.live(), &requests).map_err(|_| WitnessError::Shape)?;
        let decode = selectors.iter().any(|selector| selector.packed.is_none());
        let values = plan.split(|range, words| {
            for column in words.iter_mut() {
                column.clear();
                column.reserve(range.len());
            }
            if !decode {
                for (selector, column) in selectors.iter().zip(&mut *words) {
                    if let Some(PackedRead::Bits {
                        view,
                        shift: 0,
                        mask: u64::MAX,
                    }) = selector.packed
                    {
                        if let Some(values) = logical.word_view(opcode, range.clone(), view) {
                            column.extend(values);
                            continue;
                        }
                    }
                    column.extend(
                        range
                            .clone()
                            .map(|slot| selector.packed(logical, slot).unwrap_or_default()),
                    );
                }
                return Ok(());
            }
            let mut records = [Record::default(); RECORD_TILE];
            for start in (range.start..range.end).step_by(RECORD_TILE) {
                let count = RECORD_TILE.min(range.end - start);
                let records = &mut records[..count];
                reader.fill(start, records)?;
                for (selector, column) in selectors.iter().zip(&mut *words) {
                    column.extend(records.iter().enumerate().map(|(offset, record)| {
                        selector
                            .packed(logical, start + offset)
                            .unwrap_or_else(|| selector.word(record))
                    }));
                }
            }
            Ok::<_, WitnessError>(())
        })?;
        for (index, value) in indices.into_iter().zip(values) {
            result[index] = value;
        }
    }
    Ok(result)
}

pub(crate) fn evaluate_bigint<'a>(
    jobs: impl IntoIterator<Item = (usize, usize, TableBits, &'a Omega)>,
    rows: &[BigintRows],
) -> Result<Vec<F128>, WitnessError> {
    let mut groups = vec![Vec::new(); rows.len()];
    let mut len = 0;
    for (index, (ordinal, first_bit, bits, omega)) in jobs.into_iter().enumerate() {
        groups
            .get_mut(ordinal)
            .ok_or(WitnessError::Shape)?
            .push((index, (first_bit, bits, omega)));
        len = index + 1;
    }
    let mut sums = vec![F128::default(); len];
    for (group, rows) in groups.into_iter().zip(rows) {
        if group.is_empty() {
            continue;
        }
        let (indices, jobs): (Vec<_>, Vec<_>) = group.into_iter().unzip();
        for (index, value) in indices.into_iter().zip(evaluate_bigint_words(jobs, rows)?) {
            sums[index] = value;
        }
    }
    Ok(sums)
}

pub(crate) fn evaluate_bigint_words<'a>(
    jobs: impl IntoIterator<Item = (usize, TableBits, &'a Omega)>,
    rows: &BigintRows,
) -> Result<Vec<F128>, WitnessError> {
    let mut words = Vec::new();
    let mut requests = Vec::new();
    for (first_bit, bits, omega) in jobs {
        let word = first_bit / 64;
        if word >= rows.stride() || !first_bit.is_multiple_of(64) {
            return Err(WitnessError::Shape);
        }
        let source = if let Some(source) = words.iter().position(|&index| index == word) {
            source
        } else {
            words.push(word);
            words.len() - 1
        };
        requests.push(Request {
            source,
            shape: if bits == TableBits::Scalar {
                SourceShape::Scalar
            } else {
                SourceShape::Word
            },
            omega,
        });
    }
    let plan = Projection::new(rows.len(), &requests).map_err(|_| WitnessError::Shape)?;
    plan.split(|range, columns| {
        for (&word, column) in words.iter().zip(columns) {
            column.clear();
            column.extend(
                rows.iter()
                    .skip(range.start)
                    .take(range.len())
                    .map(|row| row[word]),
            );
        }
        Ok::<_, WitnessError>(())
    })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "catalogue fixtures fail by panicking"
)]
mod tests {
    use super::{evaluate, evaluate_batch, PackedLogical};
    use crate::bitz::piop::Witness;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_verifier::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
    use binary_jolt_verifier::bitz::leaves::{compile, PieceWeight};
    use binary_jolt_verifier::bitz::piop::IntegerLayout;
    use binary_jolt_verifier::bitz::plan::{BitzVersion, Levels};
    use binary_jolt_verifier::points::equality_table;
    use jolt_field::F128;

    #[test]
    fn grouped_compiled_splits_match_catalogue_weighted_bit_sums() {
        let mut witness = Witness::default();
        for opcode in MOpcode::ALL {
            witness.records[opcode as usize] = (0..3)
                .map(|slot| {
                    let mut record = opcode.encode(0x1234_5678_ffff_fff1 ^ slot, 3 - slot);
                    record.rd ^= 0xfedc_ba98_7654_3210;
                    record.advice ^= 0x0123_4567_89ab_cdef;
                    record.zero_divisor = slot & 1 != 0;
                    record.overflow = slot & 2 != 0;
                    record.keys_differ = slot == 0;
                    record
                })
                .collect();
        }
        let layout = IntegerLayout::new(&witness.counts()).unwrap();
        let logical = PackedLogical::new(&layout, &witness).unwrap();
        let mut bits = vec![false; 1 << layout.log_bits()];
        for rectangle in layout.rectangles() {
            let block = layout.blocks()[rectangle.block];
            let opcode = block.opcode().unwrap();
            let first = layout.rank_start(rectangle.block) as usize;
            for slot in 0..1usize << block.log_capacity {
                let record = witness.records[opcode as usize]
                    .get(first + slot)
                    .copied()
                    .unwrap_or_else(|| opcode.dummy());
                for view in opcode.class().views() {
                    let value = view.kind.value(opcode.width(), &record);
                    for bit in 0..view.kind.width(opcode.width()) {
                        let logical = view.offset + bit;
                        if logical >= rectangle.first_bit
                            && logical - rectangle.first_bit < 1 << rectangle.log_width
                        {
                            let index = rectangle.offset as usize
                                + (slot << rectangle.log_width)
                                + (logical - rectangle.first_bit) as usize;
                            bits[index] = value >> bit & 1 != 0;
                        }
                    }
                }
            }
        }
        let levels = Levels::checked(layout.log_bits() as u8, &[8], &BitzVersion::DEFAULT).unwrap();
        let claims = [13, 37].map(|seed| {
            let term = TensorTerm {
                table: 0,
                rows: (0..64).map(|row| F128::from_raw(seed + 17 * row)).collect(),
                columns: (6..layout.log_bits())
                    .map(|column| F128::from_raw(seed + column as u128))
                    .collect(),
            };
            let columns = equality_table(&term.columns).unwrap();
            let value = bits
                .iter()
                .enumerate()
                .filter(|(_, bit)| **bit)
                .map(|(index, _)| {
                    term.rows[index % term.rows.len()] * columns[index / term.rows.len()]
                })
                .sum();
            BitClaim {
                kind: ClaimKind::LeftLeaf,
                level: 0,
                terms: vec![term],
                value,
            }
        });
        let compiled = compile(&layout, &levels, &claims).unwrap();
        let mut classes = Vec::new();
        for piece in compiled.claims().iter().flat_map(|claim| claim.pieces()) {
            if !classes.contains(&piece.class) {
                classes.push(piece.class);
            }
        }
        let mut sums = [F128::default(); 2];
        for class in classes {
            let jobs = compiled
                .claims()
                .iter()
                .enumerate()
                .flat_map(|(index, claim)| {
                    claim
                        .pieces()
                        .iter()
                        .filter(move |piece| piece.class == class)
                        .map(move |piece| (index, piece))
                })
                .map(|(index, piece)| {
                    let PieceWeight::Original(weight) = &piece.weight else {
                        panic!("table-zero claim")
                    };
                    (index, weight)
                })
                .collect::<Vec<_>>();
            let weights = jobs.iter().map(|(_, weight)| *weight).collect::<Vec<_>>();
            for ((index, _), value) in jobs
                .into_iter()
                .zip(evaluate(class, &weights, &witness, &logical).unwrap())
            {
                sums[index] += value;
            }
        }
        let requests = compiled
            .claims()
            .iter()
            .enumerate()
            .flat_map(|(index, claim)| claim.pieces().iter().map(move |piece| (index, piece)))
            .map(|(index, piece)| {
                let PieceWeight::Original(weight) = &piece.weight else {
                    panic!("table-zero claim")
                };
                (index, (piece.class, weight))
            })
            .collect::<Vec<_>>();
        let (indices, requests): (Vec<_>, Vec<_>) = requests.into_iter().unzip();
        let values = evaluate_batch(&requests, &witness, &logical).unwrap();
        let mut batched = [F128::default(); 2];
        for (index, value) in indices.into_iter().zip(values) {
            batched[index] += value;
        }
        for (index, (claim, compiled)) in claims.iter().zip(compiled.claims()).enumerate() {
            assert_eq!(sums[index] + compiled.constant(), claim.value);
            assert_eq!(batched[index] + compiled.constant(), claim.value);
        }
    }
}
