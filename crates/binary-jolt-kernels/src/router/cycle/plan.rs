use super::weighted::{WeightedRecipe, WeightedRoles};
use super::{check_members, check_point, factor_tables, Recipe, RoutersCycleCore, ZERO};
use crate::round::eq::eq_table;
use crate::round::{linear_at_nodes, quadratic, quadratic_at_nodes};
use crate::router::shape::{RouterError, RouterShape};
use jolt_field::{Field, F128};
use jolt_sumcheck::GroupMemberInput;

/// The weighted five-member recipe as numbers for a device evaluation of the
/// same rounds: the roles, each factor's digit column and equality table over
/// its slots of `x`, with the member coefficients folded into the roles' own
/// factors exactly as configuration scales the CPU family, and the inverses
/// that unscale terminal factor values. Factors are in
/// [`RoutersCycleCore::columns`] order.
pub struct RouterRoundPlan {
    roles: WeightedRoles,
    coefficients: [F128; 5],
    columns: Vec<usize>,
    tables: Vec<Vec<F128>>,
    inverses: Vec<F128>,
    additive: Option<RouterAdditive>,
}

/// Where an evaluator finds an additive Boolean selector column: its flags on
/// the host, one per cycle, or a column of `cycles` flags that the evaluator
/// produces and holds itself, as a device lift does, with no host copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdditiveColumn {
    Flags(Vec<bool>),
    Resident { cycles: usize },
}

impl AdditiveColumn {
    /// The column's length: one flag per cycle.
    pub fn cycles(&self) -> usize {
        match self {
            Self::Flags(flags) => flags.len(),
            Self::Resident { cycles } => *cycles,
        }
    }
}

/// One shape's additive Boolean selector column as numbers for an evaluator,
/// as [`RoutersCycleCore::with_additive`] adds it: a set flag at cycle `c` adds
/// `scale`, the shape's coefficient, to the shape's selector there. `active` is
/// false when that coefficient is zero; the evaluator then binds the column,
/// scaled by one, without adding its term. `inverse` unscales its terminal value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouterAdditive {
    pub shape: usize,
    pub column: AdditiveColumn,
    pub scale: F128,
    pub inverse: F128,
    pub active: bool,
}

impl RouterAdditive {
    /// `shape`'s `column` scaled by `coefficient`, as the weighted configuration
    /// of [`RoutersCycleCore`] scales it.
    fn new(shape: usize, column: AdditiveColumn, coefficient: F128) -> Self {
        let scaled = coefficient.inverse().map(|inverse| (coefficient, inverse));
        let one = F128::from_raw(1);
        let (scale, inverse) = scaled.unwrap_or((one, one));
        Self {
            shape,
            column,
            scale,
            inverse,
            active: scaled.is_some(),
        }
    }

    /// The column's host flags, which a host evaluator reads. A resident column
    /// has none: its evaluator holds it, so a host evaluator given one refuses
    /// with [`RouterError::ResidentAdditive`].
    pub fn flags(&self) -> Result<&[bool], RouterError> {
        match &self.column {
            AdditiveColumn::Flags(flags) => Ok(flags),
            AdditiveColumn::Resident { .. } => Err(RouterError::ResidentAdditive),
        }
    }

    /// One pair's weighted values of the branch term with the column folded
    /// in, `source·(own·kind + column)`, in the order of
    /// [`WeightedRoles::nodes`], from the branch shape's `[lo, lo + hi]` source
    /// pair and the `(lo, hi)` pairs of its two factors and of the column. The
    /// weighted recipe scales `kind` by the branch coefficient, as `column`
    /// carries [`Self::scale`], so this is the branch term plus the additive
    /// term `source·column`: the product `own·kind` takes three multiplications and
    /// its sum with the column four more at the source's nodes, the branch
    /// term's own count. The leading coefficient stays zero at degree three.
    #[inline]
    pub fn folded_nodes(
        source: [F128; 2],
        own: (F128, F128),
        kind: (F128, F128),
        column: (F128, F128),
    ) -> [F128; 5] {
        let linear = |(lo, hi): (F128, F128)| [lo, lo + hi];
        let mut folded = quadratic(linear(own), linear(kind));
        let [lo, slope] = linear(column);
        folded[0] += lo;
        folded[1] += slope;
        let nodes = quadratic_at_nodes(folded);
        let at = linear_at_nodes(source);
        [
            folded[0] * source[0],
            ZERO,
            nodes[0] * at[0],
            nodes[1] * at[1],
            (folded[0] + folded[1] + folded[2]) * (source[0] + source[1]),
        ]
    }

    /// The equality weights of `bound`, the challenges bound so far, times
    /// [`Self::scale`]: [`Self::gathered`] reads the bound column through them,
    /// so the coefficient is applied once per round, not per entry.
    pub fn weights(&self, bound: &[F128]) -> Vec<F128> {
        eq_table(bound, Some(self.scale))
    }

    /// Entry `entry` of the scaled column after `log2(weights.len())` binds,
    /// read from its flags packed 128 to a word, flag `c` at bit `c mod 128` of
    /// `bits[c / 128]`: `Σ_o weights[o]·flag(entry·weights.len() + o)` for
    /// [`Self::weights`] of the binds. A flag is zero or one, so the entry is the
    /// sum of the weights of its set flags.
    pub fn gathered(bits: &[u128], weights: &[F128], entry: usize) -> F128 {
        let first = entry * weights.len();
        weights
            .iter()
            .enumerate()
            .filter(|&(offset, _)| {
                let cycle = first + offset;
                (bits[cycle / 128] >> (cycle % 128)) & 1 == 1
            })
            .map(|(_, &weight)| weight)
            .sum()
    }
}

impl RouterRoundPlan {
    /// Checks the shapes, point and member selection as construction and
    /// configuration do, and refuses a selection outside the weighted recipe.
    pub fn new(
        shapes: &[RouterShape],
        x: &[F128],
        members: &[GroupMemberInput<F128>],
    ) -> Result<Self, RouterError> {
        check_point(shapes, x)?;
        check_members(members, shapes.len())?;
        let (factors, shape_columns) = RoutersCycleCore::factors(shapes);
        Self::weighted(
            &Recipe::new(shape_columns)?,
            factors.iter().map(|factor| factor.column).collect(),
            factor_tables(&factors, x),
            members,
        )
    }

    /// The plan of checked `members` over `recipe`'s factors, their digit
    /// `columns` and unscaled equality `tables`.
    fn weighted(
        recipe: &Recipe,
        columns: Vec<usize>,
        mut tables: Vec<Vec<F128>>,
        members: &[GroupMemberInput<F128>],
    ) -> Result<Self, RouterError> {
        let weighted = WeightedRecipe::new(recipe, members)
            .map_err(|miss| RouterError::Unweighted { miss })?;
        let mut coefficients = [ZERO; 5];
        for member in members {
            coefficients[member.slot] = member.coefficient;
        }
        for &(column, scale) in &weighted.scales {
            for value in &mut tables[column] {
                *value *= scale;
            }
        }
        Ok(Self {
            roles: weighted.roles,
            coefficients,
            columns,
            tables,
            inverses: weighted.inverses,
            additive: None,
        })
    }

    pub fn roles(&self) -> WeightedRoles {
        self.roles
    }

    /// Each factor's digit column; a column can repeat with other slots.
    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// Each factor's scaled table, `2^slots` entries indexed by digit.
    pub fn tables(&self) -> &[Vec<F128>] {
        &self.tables
    }

    /// Each factor's terminal unscaling multiplier, one where unscaled.
    pub fn inverses(&self) -> &[F128] {
        &self.inverses
    }

    /// The additive selector column, if the group carries one.
    pub fn additive(&self) -> Option<&RouterAdditive> {
        self.additive.as_ref()
    }

    /// Installs `column` as `shape`'s additive selector column on this weighted plan,
    /// scaled by `shape`'s coefficient from the checked member list that built the plan.
    pub fn with_additive(
        mut self,
        shape: usize,
        column: AdditiveColumn,
    ) -> Result<Self, RouterError> {
        let shapes = self.roles.sources().len();
        if shape >= shapes {
            return Err(RouterError::GroupSlot {
                slot: shape,
                slots: shapes,
            });
        }
        if self.additive.is_some() {
            return Err(RouterError::GroupAlreadyConfigured);
        }
        self.additive = Some(RouterAdditive::new(shape, column, self.coefficients[shape]));
        Ok(self)
    }

    /// Checks that the additive column folds into the branch term, as a device
    /// evaluator sums it ([`WeightedRoles::folded_nodes`]): the column must be
    /// the branch role's shape's and active exactly when that role is. A plan
    /// without a column passes. The only refusal is [`RouterError::AdditiveFold`].
    pub fn check_branch_fold(&self) -> Result<(), RouterError> {
        let Some(additive) = &self.additive else {
            return Ok(());
        };
        let branch = self.roles.sources()[4];
        if additive.shape != branch || additive.active != self.roles.active()[4] {
            return Err(RouterError::AdditiveFold {
                shape: additive.shape,
                branch,
            });
        }
        Ok(())
    }
}

/// The fully bound values an evaluator returns: each shape's source and each
/// factor's unscaled selector, in shape and [`RoutersCycleCore::columns`] order,
/// and the unscaled additive column of a group that carries one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightedTerminal {
    pub sources: [F128; 5],
    pub selectors: [F128; 8],
    pub additive: Option<F128>,
}
