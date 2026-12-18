//! Resident BitZ bridge certificate projections.

pub(crate) mod launch;
mod projection;

use crate::error::CudaError;
use binary_jolt_verifier::bitz::bridge::coverage::RecordReduction;
use binary_jolt_verifier::bitz::bridge::records::RecordRelation;
use binary_jolt_verifier::points::equality_table;
use jolt_field::{Zero, F128};
pub(crate) use projection::RecordWindow;
use projection::{
    CertificateProjection, EqualityFactors, ProjectionWire, WeightGroup, WeightWindow,
};

pub(super) const MAX_TABLES: usize = RecordRelation::MAX_DIGITS * 2 + 4;

/// A term of the residual after removing its common equality factor.
pub enum ResidualTerm {
    Linear { scale: F128, factor: usize },
    Quadratic { scale: F128, factors: [usize; 2] },
}

/// The canonical CPU certificate compiled to factor indices. The mirror
/// residual shares its leading equality; the record factors use a masked weight.
pub struct CertificateExpression {
    pub equality: usize,
    pub constant: F128,
    pub residual: Vec<ResidualTerm>,
    pub record: Vec<usize>,
}

pub struct CertificateInput {
    pub rounds: usize,
    pub expression: CertificateExpression,
    pub projection: CertificateProjection,
}

pub(crate) struct ScheduledPacket {
    pub fields: Vec<F128>,
    pub offsets: [usize; 4],
}

impl ScheduledPacket {
    pub(crate) fn new(
        reduction: &RecordReduction,
        committed_rows: usize,
    ) -> Result<Self, CudaError> {
        let malformed = |_| CudaError::LaunchGeometry;
        let certificate = reduction.certificate();
        let relation = certificate.relation();
        let reads = relation.read_count();
        let mut supports: Vec<Vec<_>> = Vec::new();
        let mut constants = Vec::with_capacity(reads);
        for (index, read) in relation.reads().enumerate() {
            constants.push(read.constant());
            let weights = relation.indicator_weights(read).map_err(malformed)?;
            supports.resize_with(weights.len(), Vec::new);
            for (support, &weight) in supports.iter_mut().zip(weights) {
                if !weight.is_zero() {
                    support.push((index, weight));
                }
            }
        }
        let split = |point: &[F128]| {
            let (low, high) = point.split_at(point.len().div_ceil(2));
            let eq = |point| equality_table(point).map_err(|_| CudaError::LaunchGeometry);
            Ok::<_, CudaError>(EqualityFactors {
                low: eq(low)?,
                high: eq(high)?,
            })
        };
        // One split equality table per distinct high point and low window size.
        let mut weights: Vec<(_, WeightGroup)> = Vec::new();
        for tensor in reduction.record_weight().table_tensors() {
            let key = (tensor.point(), tensor.low_log());
            let window = WeightWindow {
                first: tensor.start(),
                coefficients: tensor.fold_bits(reduction.r_bit()).map_err(malformed)?,
            };
            if let Some((_, group)) = weights.iter_mut().find(|(other, _)| *other == key) {
                group.windows.push(window);
            } else {
                weights.push((
                    key,
                    WeightGroup {
                        equality: split(tensor.point())?,
                        windows: vec![window],
                    },
                ));
            }
        }
        let mut constant = F128::zero();
        let mut residual = Vec::new();
        for term in certificate.terms() {
            let scale = term.coefficient;
            match term.factors.as_slice() {
                [0] => constant += scale,
                [0, factor] => residual.push(ResidualTerm::Linear {
                    scale,
                    factor: *factor,
                }),
                [0, left, right] => residual.push(ResidualTerm::Quadratic {
                    scale,
                    factors: [*left, *right],
                }),
                _ => return Err(CudaError::LaunchGeometry),
            }
        }
        let digits = reduction.shape().relation().digits().len();
        let prepared = Prepared::new(
            CertificateInput {
                rounds: reduction.shape().log_records(),
                expression: CertificateExpression {
                    equality: 0,
                    constant,
                    residual,
                    record: std::iter::once(reads + 2).chain(1..=digits).collect(),
                },
                projection: CertificateProjection {
                    live: certificate.live(),
                    equality: split(certificate.tau())?,
                    constants,
                    coverage: reduction.coverage_coefficient(),
                    spans: certificate.spans().to_vec(),
                    supports,
                    weights: weights.into_iter().map(|(_, group)| group).collect(),
                },
            },
            committed_rows,
        )?;
        let mut fields = Vec::new();
        let mut offsets = [0; 4];
        let Prepared {
            projection,
            expression,
        } = prepared;
        for (slot, (words, values)) in [
            (projection.indices, projection.values),
            (expression.indices, expression.values),
        ]
        .into_iter()
        .enumerate()
        {
            offsets[2 * slot] = fields.len();
            fields.extend(words.chunks(2).map(|pair| {
                F128::from_raw(
                    u128::from(pair[0]) | (u128::from(pair.get(1).copied().unwrap_or(0)) << 64),
                )
            }));
            offsets[2 * slot + 1] = fields.len();
            fields.extend(values.into_iter().map(F128::from_raw));
        }
        Ok(Self { fields, offsets })
    }
}

struct ExpressionWire {
    indices: Vec<u64>,
    values: Vec<u128>,
}

impl ExpressionWire {
    fn new(expression: CertificateExpression, columns: usize) -> Result<Self, CudaError> {
        let CertificateExpression {
            equality,
            constant,
            residual,
            record,
        } = expression;
        if equality >= columns || record.iter().any(|&index| index >= columns) {
            return Err(CudaError::LaunchGeometry);
        }
        let mut indices = vec![equality as u64, record.len() as u64, residual.len() as u64];
        indices.extend(record.into_iter().map(|column| column as u64));
        let mut values = vec![constant.to_raw()];
        for term in residual {
            let (scale, factors, arity) = match term {
                ResidualTerm::Linear { scale, factor } => (scale, [factor, 0], 1),
                ResidualTerm::Quadratic { scale, factors } => (scale, factors, 2),
            };
            if factors.iter().any(|&factor| factor >= columns) {
                return Err(CudaError::LaunchGeometry);
            }
            values.push(scale.to_raw());
            indices.extend([arity, factors[0] as u64, factors[1] as u64]);
        }
        Ok(Self { indices, values })
    }
}

struct Shape {
    rows: usize,
    columns: usize,
}

impl Shape {
    fn new(rounds: u32, digits: usize, reads: usize) -> Result<Self, CudaError> {
        let rows = 1usize
            .checked_shl(rounds)
            .ok_or(CudaError::LaunchGeometry)?;
        let _ = RecordRelation::new(digits).map_err(|_| CudaError::LaunchGeometry)?;
        if !(digits + 1..=2 * digits + 1).contains(&reads) {
            return Err(CudaError::LaunchGeometry);
        }
        let columns = reads + 3;
        if rows
            .checked_mul(columns)
            .and_then(|entries| entries.checked_mul(16))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(CudaError::LaunchGeometry);
        }
        Ok(Self { rows, columns })
    }
}

struct Prepared {
    projection: ProjectionWire,
    expression: ExpressionWire,
}

impl Prepared {
    fn new(input: CertificateInput, committed_rows: usize) -> Result<Self, CudaError> {
        let rounds = u32::try_from(input.rounds).map_err(|_| CudaError::LaunchGeometry)?;
        let digits = input
            .expression
            .record
            .len()
            .checked_sub(1)
            .ok_or(CudaError::LaunchGeometry)?;
        let shape = Shape::new(rounds, digits, input.projection.constants.len())?;
        Ok(Self {
            projection: ProjectionWire::new(
                input.projection,
                shape.rows,
                committed_rows,
                shape.columns,
            )?,
            expression: ExpressionWire::new(input.expression, shape.columns)?,
        })
    }
}
