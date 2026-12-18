use super::*;
use jolt_kernel_algorithms::mem::purge_retained_memory;

impl CycleTables {
    /// Binds the previous challenge, accumulates round `round` in one pass and
    /// forms the configured recipe's message. The caller has checked sequencing.
    pub(super) fn transition(
        &mut self,
        configuration: &mut GroupConfiguration,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(attachments) = &mut self.attachments {
            attachments.prepare(bind)?;
        }
        let geometry =
            CycleChunks::new(self.log_t, round + 1).map_err(BinaryJoltKernelError::from)?;
        let new_domain = 2 * geometry.len();
        let chunk_rows = 2 * geometry.chunk_len();
        let (source_bind, bind_att) = self.prepare_sources(bind)?;
        if bind.is_some() && source_bind.is_none() {
            if let Some(tail) = &mut self.const_tail {
                tail.start = tail.start.div_ceil(2);
            }
        }
        let tail_post = self.const_tail.as_ref().map(|tail| {
            if source_bind.is_some() {
                tail.start.div_ceil(2)
            } else {
                tail.start
            }
        });
        #[cfg(feature = "test-utils")]
        let bind_start = Instant::now();
        let bind_cols = self
            .columns
            .prepare_round(bind, new_domain, chunk_rows, tail_post)
            .map_err(router_table_error)?;
        let bind_add = if let Some(additive) = &mut self.additive {
            additive
                .column
                .prepare_round(bind, additive.active, new_domain, chunk_rows, tail_post)
                .map_err(router_table_error)?
        } else {
            false
        };
        if let Some(challenge) = bind {
            #[cfg(feature = "test-utils")]
            {
                let elapsed = bind_start.elapsed();
                self.times[1] += elapsed;
                self.round_times[round][1] += elapsed;
            }
            bind_eq(&mut self.eq, challenge)?;
        }
        #[cfg(feature = "test-utils")]
        let start = Instant::now();
        let weighted = configuration.weighted();
        if self.columns.num_polys() <= 8 {
            if source_bind.is_some() {
                self.accumulate::<true, true>(
                    source_bind,
                    bind,
                    bind_cols,
                    bind_add,
                    bind_att,
                    round,
                    weighted,
                )?;
            } else {
                self.accumulate::<false, true>(
                    source_bind,
                    bind,
                    bind_cols,
                    bind_add,
                    bind_att,
                    round,
                    weighted,
                )?;
            }
        } else if source_bind.is_some() {
            self.accumulate::<true, false>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            )?;
        } else {
            self.accumulate::<false, false>(
                source_bind,
                bind,
                bind_cols,
                bind_add,
                bind_att,
                round,
                weighted,
            )?;
        }
        let message = match configuration {
            GroupConfiguration::Weighted(_) => self.sums[0].message(&self.eq, 4, claim, round),
            GroupConfiguration::General(members) => {
                let mut total = Vec::new();
                for member in members {
                    let weight = member.coefficient;
                    let message = member.message(
                        self.sums[member.slot],
                        self.recipe.degrees[member.slot],
                        &self.eq,
                        bind,
                        round,
                    )?;
                    let coefficients = message.coefficients();
                    if total.len() < coefficients.len() {
                        total.resize(coefficients.len(), ZERO);
                    }
                    for (sum, &coefficient) in total.iter_mut().zip(coefficients) {
                        *sum += weight * coefficient;
                    }
                }
                Ok(UnivariatePoly::new(total))
            }
        };
        #[cfg(feature = "test-utils")]
        {
            let elapsed = start.elapsed();
            self.times[0] += elapsed;
            self.round_times[round][0] += elapsed;
        }
        message
    }

    fn column_value(
        &self,
        column: usize,
        configuration: &GroupConfiguration,
    ) -> Result<F128, LazyRaError> {
        let value = self.columns.value(column, 0)?;
        Ok(configuration
            .weighted()
            .map_or(value, |recipe| value * recipe.inverses[column]))
    }
    /// Applies the last bind and computes each selected member's terminal
    /// values once. The caller has checked sequencing.
    pub(super) fn finish(
        &mut self,
        configuration: &GroupConfiguration,
        challenge: F128,
    ) -> Result<RouterCycleFinished, SumcheckError<F128>> {
        #[cfg(feature = "test-utils")]
        let start = Instant::now();
        let release = if let Some(attachments) = &mut self.attachments {
            let large = self.log_t >= 26 && attachments.has_large_banks();
            attachments.finish(challenge)?;
            large
        } else {
            false
        };
        let tail = self.const_tail.clone();
        self.columns
            .finish_bind(challenge, tail.as_ref())
            .map_err(router_table_error)?;
        if let Some(additive) = &mut self.additive {
            additive
                .column
                .finish_bind(challenge, tail.as_ref())
                .map_err(router_table_error)?;
        }
        #[cfg(feature = "test-utils")]
        {
            let elapsed = start.elapsed();
            self.times[1] += elapsed;
            self.round_times[self.log_t][1] += elapsed;
        }
        bind_eq(&mut self.eq, challenge)?;
        #[cfg(feature = "test-utils")]
        let start = Instant::now();
        drop(std::mem::take(&mut self.partials));
        let scalar = self.eq.current_scalar();
        let tail_pre = tail.as_ref().map_or(usize::MAX, |t| t.start);
        let members = self
            .sources
            .take_dense()?
            .into_iter()
            .enumerate()
            .map(|(shape, table)| {
                let lo = if tail_pre == 0 {
                    tail.as_ref().map_or(table[0], |t| t.sources[shape])
                } else {
                    table[0]
                };
                let hi = if tail_pre <= 1 {
                    tail.as_ref().map_or(table[1], |t| t.sources[shape])
                } else {
                    table[1]
                };
                let source = bind_pair(lo, hi, challenge);
                drop(table);
                if !configuration.selects(shape) {
                    return Ok(None);
                }
                let mut selectors = self.recipe.columns[shape]
                    .iter()
                    .map(|&column| self.column_value(column, configuration))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut selector = selectors
                    .iter()
                    .fold(F128::from_raw(1), |value, &selector| value * selector);
                if let Some(additive) = self
                    .additive
                    .as_ref()
                    .filter(|additive| additive.shape == shape)
                {
                    let flags = additive.column.value(0)? * additive.inverse;
                    selector += flags;
                    selectors.push(flags);
                }
                let native_claim = source * selector * scalar;
                Ok(Some(RouterCycleOutput {
                    source,
                    selectors,
                    native_claim,
                }))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(router_table_error)?;
        #[cfg(feature = "test-utils")]
        {
            let elapsed = start.elapsed();
            self.times[0] += elapsed;
            self.round_times[self.log_t][0] += elapsed;
        }
        // A full allocator purge costs more than reusing small banks in RAM.
        if release {
            purge_retained_memory(self.log_t);
        }
        Ok(RouterCycleFinished {
            bind: challenge,
            members,
        })
    }
}
