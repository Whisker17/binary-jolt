use super::{RegistersError, ZERO};
use crate::packed::pool::ScratchPool;
use crate::round::eq::eq_table;
use crate::source::{CycleSource, RowDigits, ValidatedTrace};
use binary_jolt_arith::Configuration;
use jolt_field::{Accumulator, F128Accumulator, F128};
use rayon::prelude::*;

/// Three row-weighted register indicators at the register-address point `z`.
/// Each column must be `by_row`; the first operand stays in the 32-register domain. Absent row digits
/// contribute zero, and a row digit outside its width is `RowDigit`. The caller
/// supplies the row weights for the same trace.
pub fn register_claims<S: CycleSource>(
    configuration: Configuration,
    trace: &ValidatedTrace<S>,
    columns: [usize; 3],
    z: &[F128],
    row_weights: &[F128],
) -> Result<[F128; 3], RegistersError> {
    register_claims_with_reflection(configuration, trace, columns, z, row_weights, false)
        .map(|(native, _)| native)
}

pub fn register_claims_with_reflection<S: CycleSource>(
    configuration: Configuration,
    trace: &ValidatedTrace<S>,
    columns: [usize; 3],
    z: &[F128],
    row_weights: &[F128],
    pair: bool,
) -> Result<([F128; 3], Option<[F128; 3]>), RegistersError> {
    let source = trace.source();
    if z.len() != configuration.log_register_count() {
        return Err(RegistersError::PointLength {
            expected: configuration.log_register_count(),
            actual: z.len(),
        });
    }
    if row_weights.len() != source.bytecode_rows() {
        return Err(RegistersError::RowWeights {
            expected: source.bytecode_rows(),
            actual: row_weights.len(),
        });
    }
    for (operand, column) in columns.into_iter().enumerate() {
        if column >= source.digit_columns() {
            return Err(RegistersError::Column {
                column,
                columns: source.digit_columns(),
            });
        }
        if !source.by_row(column) {
            return Err(RegistersError::PerCycle { column });
        }
        let bits = source.bits(column);
        let maximum = if operand == 0 {
            Configuration::RV64I.log_register_count()
        } else {
            configuration.log_register_count()
        };
        if bits > maximum {
            return Err(RegistersError::Width {
                column,
                bits,
                maximum,
            });
        }
    }
    let readers = columns.map(|column| RowDigits::new(source.as_ref(), column));
    let pool = ScratchPool::new(3 * configuration.register_count())?;
    // The earliest offending chunk reports, and rows ascend within it.
    if let Some(Err(error)) = row_weights
        .par_chunks(4096)
        .enumerate()
        .map(|(chunk, weights)| -> Result<(), RegistersError> {
            let mut histogram = pool.take()?;
            for (offset, &weight) in weights.iter().enumerate() {
                if weight == ZERO {
                    continue;
                }
                let row = chunk * 4096 + offset;
                for (operand, reader) in readers.into_iter().enumerate() {
                    if let Some(register) = reader.read(source.as_ref(), row)? {
                        histogram[configuration.register_count() * operand + register] += weight;
                    }
                }
            }
            Ok(())
        })
        .find_first(Result::is_err)
    {
        return Err(error);
    }
    let histogram = pool.merge()?;
    let weights = eq_table(z, None);
    let rs1_weights = eq_table(&z[..Configuration::RV64I.log_register_count()], None);
    let evaluate = |reflection: usize| {
        std::array::from_fn(|operand| {
            let mut sum = F128Accumulator::default();
            let weights = if operand == 0 { &rs1_weights } else { &weights };
            let start = configuration.register_count() * operand;
            for (index, &count) in histogram[start..start + weights.len()].iter().enumerate() {
                sum.fmadd(count, weights[index ^ reflection]);
            }
            sum.reduce()
        })
    };
    Ok((evaluate(0), pair.then(|| evaluate(1))))
}
