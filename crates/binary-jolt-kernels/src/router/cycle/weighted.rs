use super::{Recipe, RouterAdditive, ZERO};
use crate::round::{linear_at_nodes, quadratic, quadratic_at_nodes};
use jolt_field::{Field, F128};
use jolt_sumcheck::GroupMemberInput;

/// The weighted pass over the canonical five shapes, by role: one
/// single-factor shape; two triples sharing a factor pair, each with one own
/// factor; a double sharing one factor of that pair; and a double sharing
/// none. Every term is a product of linear factors, so the two triples are
/// interchangeable, and the shared pair is ordered by the double that shares it.
pub(super) struct WeightedRecipe {
    pub roles: WeightedRoles,
    pub scales: Vec<(usize, F128)>,
    pub inverses: Vec<F128>,
}

/// The five shapes and eight factors of the weighted pass by role: `sources`
/// lists the variant single, the two triples, the memory double and the branch
/// double; `columns` the variant factor, the triples' outer and inner shared
/// factors, the triples' own factors, the memory double's own factor and the
/// branch factors; `active` marks the roles with a nonzero coefficient. Every
/// index is a shape or a dense factor position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightedRoles {
    sources: [usize; 5],
    columns: [usize; 8],
    active: [bool; 5],
}

/// Why a configured selection runs on the general path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightedMiss {
    /// The weighted pass computes all five shapes together.
    Subset { selected: usize, shapes: usize },
    /// Factor counts other than one single, two doubles and two triples.
    Arity {
        singles: usize,
        doubles: usize,
        triples: usize,
    },
    /// The triples do not share exactly one factor pair.
    TriplePair,
    /// The doubles are not one sharing one factor of the triples' pair and
    /// one sharing none.
    Doubles,
    /// A factor fills two roles.
    RepeatedFactor { factor: usize },
}

impl WeightedRecipe {
    pub fn new(recipe: &Recipe, inputs: &[GroupMemberInput<F128>]) -> Result<Self, WeightedMiss> {
        let shapes = &recipe.columns;
        if inputs.len() != shapes.len() {
            return Err(WeightedMiss::Subset {
                selected: inputs.len(),
                shapes: shapes.len(),
            });
        }
        let arity = |count: usize| {
            shapes
                .iter()
                .enumerate()
                .filter(move |(_, factors)| factors.len() == count)
                .map(|(shape, factors)| (shape, factors.as_slice()))
        };
        let singles: Vec<_> = arity(1).collect();
        let doubles: Vec<_> = arity(2).collect();
        let triples: Vec<_> = arity(3).collect();
        let (
            &[(variant, &[variant_factor])],
            &[(first, &[f0, f1]), (second, &[s0, s1])],
            &[(low, &[l0, l1, l2]), (high, &[h0, h1, h2])],
        ) = (singles.as_slice(), doubles.as_slice(), triples.as_slice())
        else {
            return Err(WeightedMiss::Arity {
                singles: singles.len(),
                doubles: doubles.len(),
                triples: triples.len(),
            });
        };
        let (Some((low_own, pair)), Some((high_own, _))) = (
            Self::split([l0, l1, l2], &[h0, h1, h2]),
            Self::split([h0, h1, h2], &[l0, l1, l2]),
        ) else {
            return Err(WeightedMiss::TriplePair);
        };
        let shared = |factors: [usize; 2]| factors.iter().filter(|f| pair.contains(f)).count();
        let ((memory, [m0, m1]), (branch, branch_factors)) =
            match (shared([f0, f1]), shared([s0, s1])) {
                (1, 0) => ((first, [f0, f1]), (second, [s0, s1])),
                (0, 1) => ((second, [s0, s1]), (first, [f0, f1])),
                _ => return Err(WeightedMiss::Doubles),
            };
        let (outer, memory_own) = if pair.contains(&m0) {
            (m0, m1)
        } else {
            (m1, m0)
        };
        let inner = if pair[0] == outer { pair[1] } else { pair[0] };
        let columns = [
            variant_factor,
            outer,
            inner,
            low_own,
            high_own,
            memory_own,
            branch_factors[0],
            branch_factors[1],
        ];
        if let Some((_, &factor)) = columns
            .iter()
            .enumerate()
            .find(|&(index, column)| columns[..index].contains(column))
        {
            return Err(WeightedMiss::RepeatedFactor { factor });
        }
        let sources = [variant, low, high, memory, branch];
        // `configure` checked that selected slots are distinct shapes, so a
        // complete selection gives every role its input and the zero default
        // is never taken.
        let coefficients: [F128; 5] = std::array::from_fn(|role| {
            inputs
                .iter()
                .find(|input| input.slot == sources[role])
                .map_or(ZERO, |input| input.coefficient)
        });
        let kind_columns = [columns[0], columns[3], columns[4], columns[5], columns[6]];
        // Recipe columns are the dense positions of `RoutersCycleCore::factors`,
        // and every factor fills one of the eight distinct roles, so each is below 8.
        let mut inverses = vec![F128::from_raw(1); 8];
        let mut scales = Vec::new();
        for (&column, &coefficient) in kind_columns.iter().zip(&coefficients) {
            if let Some(inverse) = coefficient.inverse() {
                inverses[column] = inverse;
                scales.push((column, coefficient));
            }
        }
        Ok(Self {
            roles: WeightedRoles {
                sources,
                columns,
                active: coefficients.map(|coefficient| coefficient != ZERO),
            },
            scales,
            inverses,
        })
    }

    /// A triple's own factor, absent from `other`, and the two it shares with `other`.
    fn split(factors: [usize; 3], other: &[usize; 3]) -> Option<(usize, [usize; 2])> {
        let [a, b, c] = factors;
        [(c, [a, b]), (b, [a, c]), (a, [b, c])]
            .into_iter()
            .find(|(own, pair)| !other.contains(own) && pair.iter().all(|f| other.contains(f)))
    }
}

impl WeightedRoles {
    pub fn sources(&self) -> [usize; 5] {
        self.sources
    }

    pub fn columns(&self) -> [usize; 8] {
        self.columns
    }

    pub fn active(&self) -> [bool; 5] {
        self.active
    }

    /// One pair's weighted values `[q(0), leading coefficient, q(2), q(3), q(1)]`
    /// of the five members' sum, from each shape's `[lo, lo + hi]` source pair
    /// and each factor's `(lo, hi)` selector pair.
    #[inline]
    pub fn nodes(&self, sources: &[[F128; 2]], selectors: &[(F128, F128)]) -> [F128; 5] {
        self.nodes_with::<true, false>(sources, selectors)
    }

    /// [`Self::nodes`] with the additive column's `(lo, hi)` pair folded into
    /// the branch term by [`RouterAdditive::folded_nodes`], so the branch shape's
    /// selector is its factors' product plus the column. An inactive branch
    /// adds neither: [`RouterRoundPlan::check_branch_fold`] admits only a
    /// column active exactly with the branch.
    ///
    /// [`RouterRoundPlan::check_branch_fold`]: super::RouterRoundPlan::check_branch_fold
    pub fn folded_nodes(
        &self,
        sources: &[[F128; 2]],
        selectors: &[(F128, F128)],
        column: (F128, F128),
    ) -> [F128; 5] {
        let mut others = *self;
        others.active[4] = false;
        let mut values = others.nodes(sources, selectors);
        if self.active[4] {
            let branch = RouterAdditive::folded_nodes(
                sources[self.sources[4]],
                selectors[self.columns[7]],
                selectors[self.columns[6]],
                column,
            );
            for (value, term) in values.iter_mut().zip(branch) {
                *value += term;
            }
        }
        values
    }

    /// [`Self::nodes`], omitting `q(1)` unless `SINGULAR` and skipping a term
    /// with an all-zero selector pair if `SKIP`; neither changes another value.
    #[inline]
    pub(in crate::router) fn nodes_with<const SINGULAR: bool, const SKIP: bool>(
        &self,
        sources: &[[F128; 2]],
        selectors: &[(F128, F128)],
    ) -> [F128; 5] {
        let factor = |index: usize| {
            let (lo, hi) = selectors[self.columns[index]];
            [lo, lo + hi]
        };
        let present = |index: usize| !SKIP || selectors[self.columns[index]] != (ZERO, ZERO);
        let source = |index: usize| sources[self.sources[index]];
        let mut result = [ZERO; 5];
        if present(1) {
            let mut cubic = [ZERO; 4];
            let trio_present =
                present(2) && ((self.active[1] && present(3)) || (self.active[2] && present(4)));
            if trio_present {
                let mut trio = [ZERO; 3];
                for (index, col) in [(1, 3), (2, 4)] {
                    if self.active[index] && present(col) {
                        let term = quadratic(source(index), factor(col));
                        trio[0] += term[0];
                        trio[1] += term[1];
                        trio[2] += term[2];
                    }
                }
                let f2 = factor(2);
                let nodes = quadratic_at_nodes(trio);
                let p1 = linear_at_nodes(f2);
                cubic = [
                    trio[0] * f2[0],
                    trio[2] * f2[1],
                    nodes[0] * p1[0],
                    nodes[1] * p1[1],
                ];
            }
            let memory_present = self.active[3] && present(5);
            if memory_present {
                let memory = quadratic(source(3), factor(5));
                let nodes = quadratic_at_nodes(memory);
                cubic[0] += memory[0];
                cubic[2] += nodes[0];
                cubic[3] += nodes[1];
            }
            if trio_present || memory_present {
                let f1 = factor(1);
                let p0 = linear_at_nodes(f1);
                result[0] = cubic[0] * f1[0];
                result[2] = cubic[2] * p0[0];
                result[3] = cubic[3] * p0[1];
                if trio_present {
                    result[1] = cubic[1] * f1[1];
                }
            }
        }
        if self.active[4] && present(6) && present(7) {
            let branch = quadratic(source(4), factor(7));
            let f6 = factor(6);
            let nodes = quadratic_at_nodes(branch);
            let kind = linear_at_nodes(f6);
            result[0] += branch[0] * f6[0];
            result[2] += nodes[0] * kind[0];
            result[3] += nodes[1] * kind[1];
        }
        if self.active[0] && present(0) {
            let variant = quadratic(source(0), factor(0));
            let nodes = quadratic_at_nodes(variant);
            result[0] += variant[0];
            result[2] += nodes[0];
            result[3] += nodes[1];
        }
        // Infinity is grade-aware: the cubic/ quadratic terms have no quartic leading coefficient.
        if SINGULAR {
            for (index, factor_indices) in [
                (0, &[0][..]),
                (1, &[1, 2, 3][..]),
                (2, &[1, 2, 4][..]),
                (3, &[1, 5][..]),
                (4, &[6, 7][..]),
            ] {
                if self.active[index] {
                    let value = factor_indices
                        .iter()
                        .fold(source(index)[0] + source(index)[1], |value, &col| {
                            value * selectors[self.columns[col]].1
                        });
                    result[4] += value;
                }
            }
        }
        result
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "a missed recognition fails the test")]
mod tests {
    use super::{WeightedMiss, WeightedRecipe, WeightedRoles};
    use crate::router::cycle::{additive_terms, Recipe, RouterAdditive, ZERO};
    use jolt_field::F128;
    use jolt_sumcheck::GroupMemberInput;

    fn recipe(columns: &[&[usize]]) -> Recipe {
        Recipe {
            columns: columns.iter().map(|factors| factors.to_vec()).collect(),
            degrees: vec![],
            batches: vec![],
        }
    }

    fn inputs(coefficients: &[u128]) -> Vec<GroupMemberInput<F128>> {
        coefficients
            .iter()
            .enumerate()
            .map(|(slot, &coefficient)| GroupMemberInput {
                slot,
                coefficient: F128::from_raw(coefficient),
                input_claim: ZERO,
            })
            .collect()
    }

    fn miss(columns: &[&[usize]], selected: usize) -> Option<WeightedMiss> {
        WeightedRecipe::new(&recipe(columns), &inputs(&[2, 3, 4, 5, 6][..selected])).err()
    }

    const ROLE_FACTORS: [&[usize]; 5] = [&[0], &[1, 2, 3], &[1, 2, 4], &[1, 5], &[6, 7]];

    #[test]
    fn roles_follow_shared_factors_not_member_or_factor_order() {
        // Variant 4; triples share {0, 2} with own factors 5 and 6; memory
        // shares 0 and owns 7; branch owns 1 and 3.
        let shapes: [&[usize]; 5] = [&[7, 0], &[4], &[2, 5, 0], &[1, 3], &[0, 6, 2]];
        let coefficients = [2, 0, 4, 5, 6];
        let mut assigned: Option<[usize; 5]> = None;
        for rotation in 0..5 {
            for reversed in [false, true] {
                let order: Vec<usize> = (0..5).map(|member| (member + rotation) % 5).collect();
                let members: Vec<Vec<usize>> = order
                    .iter()
                    .map(|&member| {
                        let mut factors = shapes[member].to_vec();
                        if reversed {
                            factors.reverse();
                        }
                        factors
                    })
                    .collect();
                let views: Vec<&[usize]> = members.iter().map(Vec::as_slice).collect();
                let selected: Vec<u128> =
                    order.iter().map(|&member| coefficients[member]).collect();
                let roles = WeightedRecipe::new(&recipe(&views), &inputs(&selected))
                    .unwrap()
                    .roles;
                for (role, factors) in ROLE_FACTORS.iter().enumerate() {
                    let source = roles.sources[role];
                    let mut expected: Vec<usize> = factors
                        .iter()
                        .map(|&factor| roles.columns[factor])
                        .collect();
                    let mut actual = views[source].to_vec();
                    expected.sort_unstable();
                    actual.sort_unstable();
                    assert_eq!(actual, expected);
                    assert_eq!(roles.active[role], selected[source] != 0);
                }
                let mut columns = roles.columns;
                columns.sort_unstable();
                assert_eq!(columns, [0, 1, 2, 3, 4, 5, 6, 7]);
                let mut by_role = roles.sources.map(|source| order[source]);
                by_role[1..3].sort_unstable();
                assert_eq!(*assigned.get_or_insert(by_role), by_role);
            }
        }
        let weighted = WeightedRecipe::new(&recipe(&shapes), &inputs(&coefficients)).unwrap();
        let mut scales = weighted.scales;
        scales.sort_unstable_by_key(|(column, _)| *column);
        assert_eq!(
            scales,
            [1, 5, 6, 7]
                .into_iter()
                .zip([5, 4, 6, 2])
                .map(|(column, coefficient)| (column, F128::from_raw(coefficient)))
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn unsupported_selections_and_geometries_return_their_miss() {
        let canonical: [&[usize]; 5] = [&[0], &[1, 2, 3], &[1, 4], &[1, 2, 5], &[6, 7]];
        assert!(miss(&canonical, 5).is_none());
        let cases: [(&[&[usize]], usize, WeightedMiss); 6] = [
            (
                &canonical,
                4,
                WeightedMiss::Subset {
                    selected: 4,
                    shapes: 5,
                },
            ),
            (
                &[&[0], &[1], &[2, 3], &[4, 5, 6], &[4, 5, 7]],
                5,
                WeightedMiss::Arity {
                    singles: 2,
                    doubles: 1,
                    triples: 2,
                },
            ),
            (
                &[&[0], &[1, 2, 3], &[1, 4], &[1, 5, 6], &[7, 8]],
                5,
                WeightedMiss::TriplePair,
            ),
            (
                &[&[0], &[1, 2, 3], &[1, 4], &[1, 2, 5], &[2, 7]],
                5,
                WeightedMiss::Doubles,
            ),
            (
                &[&[0], &[1, 2, 3], &[1, 4], &[1, 2, 5], &[3, 7]],
                5,
                WeightedMiss::RepeatedFactor { factor: 3 },
            ),
            (
                &[&[6], &[1, 2, 3], &[1, 4], &[1, 2, 5], &[6, 7]],
                5,
                WeightedMiss::RepeatedFactor { factor: 6 },
            ),
        ];
        for (shapes, selected, expected) in cases {
            assert_eq!(miss(shapes, selected), Some(expected), "{shapes:?}");
        }
    }

    /// Distinct nontrivial field elements from a counter.
    fn element(index: u128) -> F128 {
        F128::from_raw(index.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) ^ 0x5851_f42d)
    }

    #[test]
    fn folded_branch_equals_branch_term_plus_additive_term() {
        let one = F128::from_raw(1);
        let roles = WeightedRoles {
            sources: [0, 1, 3, 2, 4],
            columns: [0, 1, 2, 3, 5, 4, 6, 7],
            active: [true; 5],
        };
        let sources: Vec<[F128; 2]> = (0..5)
            .map(|shape| [element(2 * shape), element(2 * shape + 1)])
            .collect();
        let selectors: Vec<(F128, F128)> = (0..8)
            .map(|factor| (element(20 + 2 * factor), element(21 + 2 * factor)))
            .collect();
        let columns = [
            (ZERO, ZERO),
            (one, ZERO),
            (ZERO, one),
            (one, one),
            (element(40), element(41)),
        ];
        for branch in [false, true] {
            let mut roles = roles;
            roles.active[4] = branch;
            let mut alone = roles;
            alone.active = [false, false, false, false, branch];
            for column in columns {
                let source = sources[roles.sources[4]];
                let mut expected = roles.nodes(&sources, &selectors);
                let mut branch_only = alone.nodes(&sources, &selectors);
                if branch {
                    let term = additive_terms::<true>(source, column, 4);
                    for values in [&mut expected, &mut branch_only] {
                        for (value, term) in values.iter_mut().zip(term) {
                            *value += term;
                        }
                    }
                    let folded = RouterAdditive::folded_nodes(
                        source,
                        selectors[roles.columns[7]],
                        selectors[roles.columns[6]],
                        column,
                    );
                    assert_eq!(folded, branch_only, "{column:?}");
                }
                assert_eq!(
                    roles.folded_nodes(&sources, &selectors, column),
                    expected,
                    "{branch} {column:?}"
                );
            }
        }
    }
}
