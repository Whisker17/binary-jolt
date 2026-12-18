//! Linear bit claims that the exponent and parity reductions emit.

use crate::{
    bitz::plan::{Level, Levels, PARTIAL_ROW_LOG},
    points::{equality_table, PointsError},
};
use jolt_field::F128;

/// A bit table of the recursion. Table 0 is the input bits x; table k >= 1
/// holds the partial bits `t` of level k-1, in the auxiliary payload, and is
/// level k's input.
pub type TableIndex = usize;

/// `sum_s rows[s mod |rows|] eq(columns, s / |rows|) bit_table(s)`: a tensor
/// weight whose low factor is an explicit row table and whose high factor is
/// an equality point, low coordinate first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorTerm {
    pub table: TableIndex,
    pub rows: Vec<F128>,
    pub columns: Vec<F128>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClaimKind {
    /// A left leaf endpoint of `level`, on table `level`.
    LeftLeaf,
    /// A right leaf endpoint of `level`, on table `level + 1`.
    RightLeaf,
    /// The parity obligation of `level` at its column point.
    Parity,
}

impl ClaimKind {
    pub(super) fn table(self, level: usize) -> TableIndex {
        match self {
            Self::LeftLeaf | Self::Parity => level,
            Self::RightLeaf => level + 1,
        }
    }
}

/// Public table identities of one exponent output, without challenge-dependent
/// coefficients or values. The composition uses these identities to count table
/// splits; the claim constructors use the same [`ClaimKind::table`] mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimTables {
    pub kind: ClaimKind,
    pub level: usize,
    pub tables: Vec<TableIndex>,
}

const TERMINAL_CLAIMS: [ClaimKind; 2] = [ClaimKind::LeftLeaf, ClaimKind::Parity];
const NONTERMINAL_CLAIMS: [ClaimKind; 3] =
    [ClaimKind::LeftLeaf, ClaimKind::RightLeaf, ClaimKind::Parity];

fn level_claim_kinds(level: Level) -> &'static [ClaimKind] {
    if level.is_terminal() {
        &TERMINAL_CLAIMS
    } else {
        &NONTERMINAL_CLAIMS
    }
}

pub(crate) fn planned_equation_count(level: Level) -> u64 {
    level_claim_kinds(level).len() as u64
}

pub fn schedule_equation_count(levels: u8) -> u64 {
    u64::from(levels.saturating_sub(1)) * NONTERMINAL_CLAIMS.len() as u64
        + u64::from(levels != 0) * TERMINAL_CLAIMS.len() as u64
}

/// Field products to scale the row tables at the combination boundary.
pub(crate) fn planned_row_scalings(level: Level) -> u64 {
    let rows = level.rows() as u64;
    let partial_rows = 1 << PARTIAL_ROW_LOG;
    level_claim_kinds(level)
        .iter()
        .map(|kind| match kind {
            ClaimKind::LeftLeaf => rows,
            ClaimKind::RightLeaf => partial_rows,
            ClaimKind::Parity => 0,
        })
        .sum()
}

/// Output order of [`super::verify`]: left leaf, optional right leaf, parity.
pub fn planned_claim_tables(levels: &Levels) -> Vec<ClaimTables> {
    levels
        .as_slice()
        .iter()
        .enumerate()
        .flat_map(|(index, level)| {
            level_claim_kinds(*level).iter().copied().map(move |kind| {
                let mut tables = vec![kind.table(index)];
                if kind == ClaimKind::Parity && !level.is_terminal() {
                    tables.push(ClaimKind::RightLeaf.table(index));
                }
                ClaimTables {
                    kind,
                    level: index,
                    tables,
                }
            })
        })
        .collect()
}

/// `sum of terms = value`. Each claim is a fixed polynomial before its
/// consumer's batching coefficient is drawn, so the consumer gives every claim
/// its own coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitClaim {
    pub kind: ClaimKind,
    pub level: usize,
    pub terms: Vec<TensorTerm>,
    pub value: F128,
}

/// The leaf endpoint `v = sum eq(r_i,i) eq(r_j,j) [1 + (beta_i + 1) x_ij]`
/// expanded directly: since the equality weights sum to one, the bits satisfy
/// `sum eq(r_i,i) (beta_i + 1) eq(r_j,j) x_ij = v + 1`. Costs `2R - 2`
/// products.
pub fn leaf_claim(
    kind: ClaimKind,
    level: usize,
    bases: &[F128],
    point: LeafPoint,
    value: F128,
) -> Result<BitClaim, PointsError> {
    let rows = equality_table(&point.rows)?
        .into_iter()
        .zip(bases)
        .map(|(weight, &base)| weight * (base + F128::from_raw(1)))
        .collect();
    Ok(BitClaim {
        kind,
        level,
        terms: vec![TensorTerm {
            table: kind.table(level),
            rows,
            columns: point.columns,
        }],
        value: value + F128::from_raw(1),
    })
}

/// A leaf point split into the bit table's row and column coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafPoint {
    pub rows: Vec<F128>,
    pub columns: Vec<F128>,
}

/// Where the parity claim reads `t_0j`, the low bit of each partial.
#[derive(Clone, Copy, Debug)]
pub enum PartialParity<'a> {
    /// A nonterminal level: bit position 0 of table `level + 1`.
    Committed,
    /// The terminal level: the disclosed partials, with `eq(ell, .)`.
    Disclosed {
        partials: &'a [u128],
        column_weights: &'a [F128],
    },
}

/// `0 = sum_j eq(ell,j) [sum_i par_i x_ij + t_0j]` at the final left leaf's
/// column point. A disclosed `t_0j` moves to the value side explicitly.
pub fn parity_claim(
    level: usize,
    parities: &[bool],
    columns: &[F128],
    partial: PartialParity<'_>,
) -> BitClaim {
    let rows = parities
        .iter()
        .map(|&parity| F128::from_raw(u128::from(parity)))
        .collect();
    let mut terms = vec![TensorTerm {
        table: ClaimKind::Parity.table(level),
        rows,
        columns: columns.to_vec(),
    }];
    let value = match partial {
        PartialParity::Committed => {
            let mut low_bit = vec![F128::from_raw(0); 1 << PARTIAL_ROW_LOG];
            if let Some(first) = low_bit.first_mut() {
                *first = F128::from_raw(1);
            }
            terms.push(TensorTerm {
                table: ClaimKind::RightLeaf.table(level),
                rows: low_bit,
                columns: columns.to_vec(),
            });
            F128::from_raw(0)
        }
        PartialParity::Disclosed {
            partials,
            column_weights,
        } => disclosed_parity(partials, column_weights),
    };
    BitClaim {
        kind: ClaimKind::Parity,
        level,
        terms,
        value,
    }
}

pub(super) fn disclosed_parity(partials: &[u128], column_weights: &[F128]) -> F128 {
    partials
        .iter()
        .zip(column_weights)
        .filter(|(&partial, _)| partial & 1 == 1)
        .map(|(_, &weight)| weight)
        .sum()
}

/// Forms the parity equation at the final left leaf, using the disclosed
/// terminal partials or the next committed table.
pub fn level_parity(
    level: usize,
    parities: &[bool],
    point: &LeafPoint,
    terminal: Option<&[u128]>,
) -> Result<BitClaim, PointsError> {
    let weights;
    let partial = if let Some(partials) = terminal {
        weights = equality_table(&point.columns)?;
        PartialParity::Disclosed {
            partials,
            column_weights: &weights,
        }
    } else {
        PartialParity::Committed
    };
    Ok(parity_claim(level, parities, &point.columns, partial))
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the planned output identities are a frozen protocol fixture"
)]
mod tests {
    use super::{planned_claim_tables, ClaimKind};
    use crate::bitz::plan::{BitzVersion, Levels};

    // keep: (d) Exponent claims follow level and table order
    #[test]
    fn planned_outputs_preserve_level_and_table_order() {
        let levels = Levels::checked(10, &[8, 8], &BitzVersion::DEFAULT).unwrap();
        let tables = planned_claim_tables(&levels)
            .into_iter()
            .map(|claim| (claim.kind, claim.level, claim.tables))
            .collect::<Vec<_>>();
        assert_eq!(
            tables,
            [
                (ClaimKind::LeftLeaf, 0, vec![0]),
                (ClaimKind::RightLeaf, 0, vec![1]),
                (ClaimKind::Parity, 0, vec![0, 1]),
                (ClaimKind::LeftLeaf, 1, vec![1]),
                (ClaimKind::Parity, 1, vec![1]),
            ]
        );
        assert_eq!(planned_claim_tables(&Levels::absent()), vec![]);
    }
}
