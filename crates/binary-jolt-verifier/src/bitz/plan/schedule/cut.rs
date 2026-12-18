//! Cut-local BitZ frontier cache: prices visited `(log N, r)` buckets, sampler charges,
//! prime choices, and shared M pointer layouts once per continuation cut.

use super::*;

#[derive(Clone, Copy)]
struct PricedTail {
    elements: u64,
    input_claims: u64,
    base_work: u128,
    combination_absorbed: u64,
    aux: Option<AuxRoot>,
    closing: ExpectedBytes,
    symbols: u64,
    rows: Rows,
}

struct CachedPrimes {
    defect_bits: u32,
    sites: FqSites,
    r_top: u8,
    entries: Vec<(u8, PrimeSource, Ratio, u64)>,
}

/// A cut visits only some `(log N, r)` buckets. Price each on first use, so
/// an unused bucket cannot affect either the work or the result of admission.
pub(crate) struct BigintFrontier {
    prices: SchedulePrices,
    buckets: Vec<Option<Result<Vec<PricedTail>, PlanError>>>,
    sampler_charges: [[u64; INTERVAL_EIGHTHS.len()]; R_LOG_LIMIT as usize],
    last_primes: Option<CachedPrimes>,
    m_pointers: Vec<(u8, u32, (u8, usize))>,
}

impl BigintFrontier {
    pub(crate) fn new() -> Result<Self, PlanError> {
        let version = &BitzVersion::XBIGINT;
        version.check_execution_model()?;
        let len = usize::from(P1_LOG_N_LIMIT) * usize::from(R_LOG_LIMIT);
        let mut sampler_charges = [[0u64; INTERVAL_EIGHTHS.len()]; R_LOG_LIMIT as usize];
        for (r_index, row) in sampler_charges.iter_mut().enumerate() {
            let r = (r_index + 1) as u8;
            for (slot, &eighths) in row.iter_mut().zip(&INTERVAL_EIGHTHS) {
                *slot = expected_charge_for_interval(r, eighths, version)?;
            }
        }
        Ok(Self {
            prices: SchedulePrices::new(version, version.log_n_max)?,
            buckets: vec![None; len],
            sampler_charges,
            last_primes: None,
            m_pointers: Vec::new(),
        })
    }

    pub(in super::super) fn m_pointer(
        &mut self,
        log_T: u8,
        widest_advice: u32,
    ) -> Result<(u8, usize), PlanError> {
        if let Some(&(_, _, cached)) = self
            .m_pointers
            .iter()
            .find(|&&(t, w, _)| t == log_T && w == widest_advice)
        {
            return Ok(cached);
        }
        let layout = RecordLayout::new(
            widest_advice,
            u32::from(log_T),
            BitzVersion::XBIGINT.record_bits,
        )
        .map_err(PlanError::Pointer)?;
        let ptr = layout.pointer();
        let entry = (ptr.widths().len() as u8, ptr.committed_bits());
        self.m_pointers.push((log_T, widest_advice, entry));
        Ok(entry)
    }

    fn sampler_charge(&self, prime: PrimeSource) -> Result<u64, PlanError> {
        match prime {
            PrimeSource::Fixed { .. } => Ok(0),
            PrimeSource::Sampled { r_max, eighths, .. } => {
                let row = usize::from(r_max)
                    .checked_sub(1)
                    .and_then(|i| self.sampler_charges.get(i))
                    .ok_or(PlanError::Overflow)?;
                let col = INTERVAL_EIGHTHS
                    .iter()
                    .position(|&e| e == eighths)
                    .ok_or(PlanError::Overflow)?;
                row.get(col).copied().ok_or(PlanError::Overflow)
            }
        }
    }

    fn price_bucket(&self, n: u8, r: u8) -> Result<Vec<PricedTail>, PlanError> {
        let version = &BitzVersion::XBIGINT;
        let SchedulePrices {
            pricing,
            terminal_bound,
            rates,
        } = &self.prices;
        let raw = generate::tabled_bucket(n, r, version, pricing)?;
        let mut priced = Vec::with_capacity(raw.len());
        for tail in raw {
            let terminal_column_log = tail.terminal_column_log(n)?;
            let aux = if let Some(tables) = tail.aux {
                let log_capacity = tables.log_capacity();
                let choice = rates
                    .get(usize::from(log_capacity))
                    .filter(|_| log_capacity <= n)
                    .ok_or(PlanError::ScheduleGeometry)?
                    .get_or_init(|| choose_rate(log_capacity, version))
                    .clone()?;
                let Some(choice) = choice else { continue };
                Some(AuxRoot {
                    live_bits: tail.live_bits,
                    log_capacity,
                    rate_log: choice.rate_log,
                    closing: choice.closing,
                    symbol_bytes: choice.symbol_bytes,
                })
            } else {
                None
            };
            if !terminal_bound.allows(terminal_column_log) {
                continue;
            }
            let (combination_absorbed, combination_squeezed) =
                combination_transcript_bytes(schedule_equation_count(tail.rows.len));
            let squeezed_work = weigh(pricing.perm, combination_squeezed.div_ceil(SPONGE_RATE))?;
            let base_work = tail
                .work
                .checked_add(squeezed_work)
                .ok_or(PlanError::Overflow)?;
            let closing = aux.map_or(ExpectedBytes::default(), |root| root.closing);
            let symbols = aux.map_or(0, |root| root.symbol_bytes);
            priced.push(PricedTail {
                elements: tail.elements,
                input_claims: tail.input_claims,
                base_work,
                combination_absorbed,
                aux,
                closing,
                symbols,
                rows: tail.rows,
            });
        }
        Ok(priced)
    }

    fn ensure_primes(
        &mut self,
        defect_bits: u32,
        sites: FqSites,
        r_top: u8,
    ) -> Result<(), PlanError> {
        if self.last_primes.as_ref().is_some_and(|cached| {
            cached.defect_bits == defect_bits && cached.sites == sites && cached.r_top == r_top
        }) {
            return Ok(());
        }
        let mut entries = Vec::with_capacity(usize::from(r_top));
        for r_max in 1..=r_top {
            let (prime, grind) = PrimeSource::choose(defect_bits, r_max, sites)?;
            if !prime.admissible(sites)? {
                continue;
            }
            let sampler = self.sampler_charge(prime)?;
            entries.push((r_max, prime, grind, sampler));
        }
        self.last_primes = Some(CachedPrimes {
            defect_bits,
            sites,
            r_top,
            entries,
        });
        Ok(())
    }

    pub(in super::super) fn schedule_for(
        &mut self,
        request: &ScheduleRequest,
    ) -> Result<Option<Schedule>, PlanError> {
        let version = &BitzVersion::XBIGINT;
        let fixed = request.fixed_costs(version, &self.prices.pricing)?;
        self.ensure_primes(request.defect_bits, fixed.sites, fixed.r_top)?;
        let Some(cached_primes) = self.last_primes.as_ref() else {
            return Err(PlanError::ScheduleGeometry);
        };
        for &(r_max, _, _, _) in &cached_primes.entries {
            let idx =
                generate::bucket_index(request.log_N, r_max).ok_or(PlanError::ScheduleGeometry)?;
            let slot = self.buckets.get(idx).ok_or(PlanError::ScheduleGeometry)?;
            if slot.is_none() {
                let priced = self.price_bucket(request.log_N, r_max);
                if let Some(entry) = self.buckets.get_mut(idx) {
                    *entry = Some(priced);
                }
            }
        }
        let pricing = &self.prices.pricing;
        let Some(cached_primes) = self.last_primes.as_ref() else {
            return Err(PlanError::ScheduleGeometry);
        };
        let mut best: Option<(Score, Choice)> = None;
        for &(r_max, prime, grind, sampler) in &cached_primes.entries {
            let idx =
                generate::bucket_index(request.log_N, r_max).ok_or(PlanError::ScheduleGeometry)?;
            let tails = self
                .buckets
                .get(idx)
                .and_then(Option::as_ref)
                .ok_or(PlanError::ScheduleGeometry)?
                .as_ref()
                .map_err(Clone::clone)?;
            let request_work = fixed
                .fixed_work
                .checked_add(weigh(pricing.scale, sampler)?)
                .ok_or(PlanError::Overflow)?;
            for tail in tails {
                let plain = add(tail.elements, fixed.base_elements)?
                    .checked_mul(ELEMENT_BYTES)
                    .ok_or(PlanError::Overflow)?;
                let derived = add(tail.input_claims, fixed.fq_inputs)?
                    .checked_mul(ELEMENT_BYTES)
                    .ok_or(PlanError::Overflow)?;
                let absorbed = add(add(plain, derived)?, tail.combination_absorbed)?;
                let scaled = tail
                    .base_work
                    .checked_add(request_work)
                    .and_then(|w| {
                        w.checked_add(weigh(pricing.perm, absorbed.div_ceil(SPONGE_RATE)).ok()?)
                    })
                    .ok_or(PlanError::Overflow)?;
                let work = pricing.units(scaled)?;
                if work > version.work_budget {
                    continue;
                }
                let bytes = tail.closing.add_whole(plain)?;
                let score = Score {
                    cost: bytes,
                    bytes,
                    work,
                    grind,
                    symbols: tail.symbols,
                    rows: tail.rows,
                };
                if best.as_ref().is_none_or(|(least, _)| score < *least) {
                    best = Some((
                        score,
                        Choice {
                            prime,
                            sampler,
                            aux: tail.aux,
                            plain,
                        },
                    ));
                }
            }
        }
        finish_schedule(request.log_N, fixed.sites, version, best)
    }
}
