use binary_jolt_arith::family::capacity::spans;
use binary_jolt_arith::integer::{Key, MOpcode, Record, RecordWord};
use jolt_field::{One, Zero, F128};
use std::sync::Arc;

use super::{EndpointValues, MemberBlock, MemberKind, SparseError, SparseMember};
use crate::bitz::bridge::claims::{Below, SourceId, VirtualBitClaim};
use crate::bitz::bridge::weights::{prefix_mass, Omega, OmegaTensor, TableBits};
use crate::bitz::leaves::{
    AdviceEndpoint, AdviceKind, PositionDigitEndpoint, PrimitiveEndpoint, SparseEndpoints,
};
use crate::points::{eq_index, equality_table};

fn weight(record: &[F128], table: Vec<F128>, bits: TableBits) -> Result<Omega, SparseError> {
    Omega::tensors(vec![
        OmegaTensor::new(0, record.to_vec(), bits, table).map_err(|_| SparseError::Weight)?
    ])
    .map_err(|_| SparseError::Weight)
}

/// Restrict a raw advice read to the authenticated live prefix; inactive
/// commitment bits need not encode the catalog's public dummy.
fn live_weight(
    block: MemberBlock,
    record: &[F128],
    table: Vec<F128>,
) -> Result<Omega, SparseError> {
    let table = Arc::new(table);
    let mut omega = Omega::default();
    let mut start = 0;
    for log in spans(block.records) {
        let log = log as usize;
        let (low, high) = record.split_at_checked(log).ok_or(SparseError::Shape)?;
        let mut tensor = OmegaTensor::with_shared_table(
            start,
            low.to_vec(),
            TableBits::Word,
            Arc::clone(&table),
        )
        .map_err(|_| SparseError::Weight)?;
        tensor.coefficient = eq_index(high, start >> log).map_err(|_| SparseError::Shape)?;
        omega.push_tensor(tensor).map_err(|_| SparseError::Weight)?;
        start += 1usize << log;
    }
    Ok(omega)
}

fn word_source(word: RecordWord) -> Option<SourceId> {
    match word {
        RecordWord::Rs1 => Some(SourceId::Rs1Value),
        RecordWord::Rs2 => Some(SourceId::Rs2Value),
        RecordWord::Rd => Some(SourceId::RdOut),
        RecordWord::Advice => None,
    }
}

fn word_value(record: Record, word: RecordWord) -> u64 {
    match word {
        RecordWord::Rs1 => record.rs1,
        RecordWord::Rs2 => record.rs2,
        RecordWord::Rd => record.rd,
        RecordWord::Advice => record.advice,
    }
}

fn word(
    block: MemberBlock,
    source: RecordWord,
    record: &[F128],
    table: Vec<F128>,
    padded: F128,
    out: &mut SparseEndpoints,
) -> Result<(), SparseError> {
    let opcode = block.opcode;
    let dummy = word_value(opcode.dummy(), source);
    let dummy_value = table
        .iter()
        .enumerate()
        .filter(|(b, _)| (dummy >> b) & 1 != 0)
        .map(|(_, v)| *v)
        .sum::<F128>();
    let value = padded
        + (F128::one()
            + prefix_mass(record, block.records as usize).map_err(|_| SparseError::Weight)?)
            * dummy_value;
    let omega = if source == RecordWord::Advice {
        live_weight(block, record, table)?
    } else {
        weight(record, table, TableBits::Word)?
    };
    if let Some(source) = word_source(source) {
        out.native.push(PrimitiveEndpoint {
            opcode,
            claim: VirtualBitClaim {
                source,
                omega,
                value,
            },
        });
    } else {
        out.advice.push(AdviceEndpoint {
            kind: AdviceKind::M(opcode),
            omega,
            value,
        });
    }
    Ok(())
}

fn key(
    block: MemberBlock,
    key: Key,
    bit: &[F128],
    record: &[F128],
    value: F128,
    out: &mut SparseEndpoints,
) -> Result<(), SparseError> {
    let width = block.opcode.width().bits() as usize;
    let mut table = equality_table(bit).map_err(|_| SparseError::Shape)?;
    for v in table.iter_mut().skip(width) {
        *v = F128::zero();
    }
    let source = match key {
        Key::Word(source) => source,
        Key::Complement { word, sign } => {
            // The current catalog combines the complement and its sign in one
            // source claim. Reject a different-source complement at this seam.
            if word != sign {
                return Err(SparseError::Shape);
            }
            let mass = table.iter().copied().sum::<F128>();
            *table.get_mut(width - 1).ok_or(SparseError::Shape)? += mass;
            word
        }
    };
    word(block, source, record, table, value, out)
}

fn scalar(
    block: MemberBlock,
    source: SourceId,
    record: &[F128],
    padded: F128,
    dummy: bool,
    out: &mut SparseEndpoints,
) -> Result<(), SparseError> {
    let value = if dummy {
        padded
            + F128::one()
            + prefix_mass(record, block.records as usize).map_err(|_| SparseError::Weight)?
    } else {
        padded
    };
    out.native.push(PrimitiveEndpoint {
        opcode: block.opcode,
        claim: VirtualBitClaim {
            source,
            omega: weight(record, vec![F128::one()], TableBits::Scalar)?,
            value,
        },
    });
    Ok(())
}

fn positions(
    block: MemberBlock,
    position: &[F128],
    record: &[F128],
    values: [F128; 2],
    out: &mut SparseEndpoints,
) -> Result<(), SparseError> {
    let suffix = F128::one()
        + prefix_mass(record, block.records as usize).map_err(|_| SparseError::Weight)?;
    for (digit, (point, value)) in position.as_chunks::<3>().0.iter().zip(values).enumerate() {
        out.positions.push(PositionDigitEndpoint {
            opcode: block.opcode,
            digit: Below::new(digit).ok_or(SparseError::Shape)?,
            record_point: record.to_vec(),
            digit_point: *point,
            value: value + suffix * eq_index(point, 0).map_err(|_| SparseError::Shape)?,
        });
    }
    Ok(())
}

pub(super) fn register(
    member: &SparseMember,
    bit: &[F128],
    position: &[F128],
    record: &[F128],
    values: &EndpointValues,
    out: &mut SparseEndpoints,
) -> Result<(), SparseError> {
    let block = member.shape.block;
    let opcode = block.opcode;
    match &member.kind {
        MemberKind::Comparison(relation) => {
            let [l, r, rk, d0, d1, k, z, sign] =
                values.comparison_values(relation.comparison.target)?;
            key(block, relation.comparison.left, bit, record, l, out)?;
            key(block, relation.comparison.right, bit, record, r, out)?;
            key(block, relation.comparison.right, position, record, rk, out)?;
            scalar(
                block,
                SourceId::KeysDiffer,
                record,
                k,
                opcode.dummy().keys_differ,
                out,
            )?;
            scalar(
                block,
                SourceId::ShouldBranch,
                record,
                z,
                opcode.dummy().zero_divisor,
                out,
            )?;
            if matches!(values, EndpointValues::SignedComparison(_)) {
                let mut table = vec![F128::zero(); 64];
                *table
                    .get_mut(opcode.width().sign_bit() as usize)
                    .ok_or(SparseError::Shape)? = F128::one();
                word(block, RecordWord::Rs2, record, table, sign, out)?;
            }
            positions(block, position, record, [d0, d1], out)?;
        }
        MemberKind::Decoder(_) => {
            let EndpointValues::Decoder([value, d0, d1]) = values else {
                return Err(SparseError::Shape);
            };
            let mut table = equality_table(bit).map_err(|_| SparseError::Shape)?;
            table.resize(64, F128::zero());
            for value in table.iter_mut().skip(opcode.width().bits() as usize) {
                *value = F128::zero();
            }
            let omega = live_weight(block, record, table)?;
            out.advice.push(AdviceEndpoint {
                kind: AdviceKind::M(opcode),
                omega,
                value: *value,
            });
            positions(block, position, record, [*d0, *d1], out)?;
        }
    }
    Ok(())
}

pub(super) fn sign_extension(
    opcode: MOpcode,
    sign: u32,
    record: &[F128],
    bit: &[F128],
) -> Result<PrimitiveEndpoint, SparseError> {
    let mut table = equality_table(bit).map_err(|_| SparseError::Shape)?;
    let upper = table.iter().skip(sign as usize + 1).copied().sum::<F128>();
    for v in table.iter_mut().take(sign as usize) {
        *v = F128::zero();
    }
    *table.get_mut(sign as usize).ok_or(SparseError::Shape)? = upper;
    Ok(PrimitiveEndpoint {
        opcode,
        claim: VirtualBitClaim {
            source: SourceId::RdOut,
            omega: weight(record, table, TableBits::Word)?,
            value: F128::zero(),
        },
    })
}
