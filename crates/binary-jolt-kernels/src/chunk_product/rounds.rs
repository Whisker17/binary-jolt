use super::*;

pub(super) fn merge_sums<const S: usize>(
    mut left: [F128Accumulator; S],
    right: &[F128Accumulator; S],
) -> [F128Accumulator; S] {
    for (left, right) in left.iter_mut().zip(right) {
        left.merge(*right);
    }
    left
}
#[inline(always)]
pub(super) fn factor_quadratic(left: [F128; 2], right: [F128; 2]) -> [F128; 3] {
    match (left[1] == ZERO, right[1] == ZERO) {
        (true, true) => [left[0] * right[0], ZERO, ZERO],
        (true, false) => [left[0] * right[0], left[0] * right[1], ZERO],
        (false, true) => [left[0] * right[0], left[1] * right[0], ZERO],
        (false, false) => quadratic(left, right),
    }
}

/// Raw nodes `2..=12`: those of a product of up to [`MAX_CHUNKS`] factors and a weight.
pub(super) const NODES: usize = MAX_CHUNKS - 1;

/// Values at raw nodes `2..2 + N` of a polynomial `p` of degree at most two,
/// from `p(0)`, `p(1)` and its values at nodes 2 through 8. Squaring is
/// additive in characteristic two, so `p(8 + k) = p(8) + p(k) + p(0)` for the
/// nodes `8 + k` with `k` in `1..=4`, whose raw bits are those of 8 and of `k`.
#[inline(always)]
pub(super) fn nodes<const N: usize>(at_zero: F128, at_one: F128, low: [F128; 7]) -> [F128; NODES] {
    const { assert!(N <= NODES) };
    let mut values = [ZERO; NODES];
    values[..7].copy_from_slice(&low);
    if N > 7 {
        for (value, at) in values[7..].iter_mut().zip([at_one, low[0], low[1], low[2]]) {
            *value = low[6] + at + at_zero;
        }
    }
    values
}

#[inline(always)]
fn factor_points<const N: usize, const S: usize>(
    factors: &[[F128; 2]],
    group: usize,
    count: usize,
) -> [F128; S] {
    const { assert!(N + 2 <= S) };
    let mut points = [ZERO; S];
    if 2 * group + 1 < count {
        let left = factors[2 * group];
        let right = factors[2 * group + 1];
        let q = factor_quadratic(left, right);
        points[0] = q[0];
        points[1] = q[2];
        let values = if q[2] == ZERO {
            if q[1] == ZERO {
                [q[0]; NODES]
            } else {
                nodes::<N>(q[0], q[0] + q[1], linear_at_nodes([q[0], q[1]]))
            }
        } else {
            nodes::<N>(q[0], q[0] + q[1] + q[2], quadratic_at_nodes(q))
        };
        points[2..2 + N].copy_from_slice(&values[..N]);
    } else {
        let linear = factors[2 * group];
        points[0] = linear[0];
        points[1] = linear[1];
        let values = nodes::<N>(linear[0], linear[0] + linear[1], linear_at_nodes(linear));
        points[2..2 + N].copy_from_slice(&values[..N]);
    }
    points
}

#[inline(always)]
pub(super) fn product_points<const N: usize, const S: usize>(
    factors: &[[F128; 2]],
    count: usize,
) -> ([F128; S], [F128; S], usize) {
    const { assert!(N + 2 <= S) };
    let groups = count.div_ceil(2);
    let mut left = factor_points::<N, S>(factors, 0, count);
    let mut right = [ZERO; S];
    if groups > 1 {
        right = factor_points::<N, S>(factors, 1, count);
        if groups > 2 {
            for i in 0..N + 2 {
                left[i] *= right[i];
            }
            right = factor_points::<N, S>(factors, 2, count);
            if groups > 3 {
                for i in 0..N + 2 {
                    left[i] *= right[i];
                }
                right = factor_points::<N, S>(factors, 3, count);
                if groups > 4 {
                    for i in 0..N + 2 {
                        left[i] *= right[i];
                    }
                    right = factor_points::<N, S>(factors, 4, count);
                    for group in 5..groups {
                        for i in 0..N + 2 {
                            left[i] *= right[i];
                        }
                        right = factor_points::<N, S>(factors, group, count);
                    }
                }
            }
        }
    }
    (left, right, groups)
}

const fn node_count(degree: usize) -> usize {
    degree.saturating_sub(2)
}

macro_rules! dispatch_round {
    ($d:expr, $core:ident, $method:ident, $extra_degree:literal, $($argument:expr),*) => {
        match $d {
            1 => $core.$method::<1, { node_count(1 + $extra_degree) }>($($argument),*),
            2 => $core.$method::<2, { node_count(2 + $extra_degree) }>($($argument),*),
            3 => $core.$method::<3, { node_count(3 + $extra_degree) }>($($argument),*),
            4 => $core.$method::<4, { node_count(4 + $extra_degree) }>($($argument),*),
            5 => $core.$method::<5, { node_count(5 + $extra_degree) }>($($argument),*),
            6 => $core.$method::<6, { node_count(6 + $extra_degree) }>($($argument),*),
            7 => $core.$method::<7, { node_count(7 + $extra_degree) }>($($argument),*),
            _ => $core.$method::<8, { node_count(8 + $extra_degree) }>($($argument),*),
        }
    };
}

impl ProveRounds<F128> for ChunkProductCore {
    fn num_rounds(&self) -> usize {
        match &self.weight {
            WeightState::Dense { engine, .. } => engine.num_rounds(),
            _ => self.log_t,
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let WeightState::Dense { engine, weight } = &mut self.weight {
            let columns = &mut self.columns;
            let policy = self.memory_policy;
            let log_t = self.log_t;
            let d = self.d;
            return engine.prove_round(bind, round, previous_claim, |request| {
                if let Some(r) = request.bind() {
                    columns.bind_with_memory_policy(r, policy)?;
                }
                dispatch_round!(d, weight, round, 1, columns, &self.suffix, log_t, request)
            });
        }
        let WeightState::Terms { terms, state, .. } = &mut self.weight else {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: 0,
                got: round,
            });
        };
        state.begin_round(self.log_t, bind, round)?;
        if let Some(r) = bind {
            self.columns
                .bind_with_memory_policy(r, self.memory_policy)
                .map_err(ChunkProductError::from)
                .map_err(BinaryJoltKernelError::from)?;
            for term in terms {
                term.bind(r)?;
            }
        }
        let result = dispatch_round!(self.d, self, terms_round, 0, round);
        if result.is_ok() {
            if let WeightState::Terms { state, .. } = &mut self.weight {
                state.complete_round(self.log_t, round);
            }
        }
        result
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        match &mut self.weight {
            WeightState::Dense { engine, weight } => {
                let columns = &mut self.columns;
                let policy = self.memory_policy;
                engine.finish_rounds(bind, |request| {
                    columns
                        .bind_with_memory_policy(request.bind(), policy)
                        .map_err(ChunkProductError::from)?;
                    let value = weight.table[0] + bind * (weight.table[0] + weight.table[1]);
                    drop(std::mem::take(&mut weight.table));
                    let values = columns
                        .final_values()
                        .map_err(LazyRaError::from)
                        .map_err(ChunkProductError::from)?;
                    Ok::<_, BinaryJoltKernelError>(((value, values), ()))
                })
            }
            WeightState::Terms {
                terms,
                scratch,
                state,
                ..
            } => {
                state.begin_finish()?;
                self.columns
                    .bind_with_memory_policy(bind, self.memory_policy)
                    .map_err(ChunkProductError::from)
                    .map_err(BinaryJoltKernelError::from)?;
                let weight = terms
                    .iter_mut()
                    .map(|term| {
                        bind_eq(&mut term.eq, bind)?;
                        Ok(term.eq.current_scalar())
                    })
                    .sum::<Result<F128, RoundError>>()?;
                terms.clear();
                drop(std::mem::take(scratch));
                let values = self
                    .columns
                    .final_values()
                    .map_err(LazyRaError::from)
                    .map_err(ChunkProductError::from)
                    .map_err(BinaryJoltKernelError::from)?;
                *state = State::Finished((weight, values));
                Ok(())
            }
            WeightState::Zero(_) => Err(missing("chunk final challenge")),
        }
    }
}
