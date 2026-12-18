//! Constructs the requested frontier with the canonical P5 pruning rule.
//!
//! After generating the Pareto tails, each bucket drops candidates that exceed the
//! schedule-work or terminal-column bound or have no feasible auxiliary rate. Rows with
//! P6 pricing errors survive the budget filter so selection can report the errors. The
//! sweep orders priced rows by base cost, proof bytes, scaled work, symbols and rows.
//! Its work includes the schedule's own transcript, rounding absorbed blocks down and
//! squeezed blocks up. For permutation weights of at least one work unit, it keeps rows
//! less than two permutation weights above the preceding minimum.
//!
//! A request adds the same bytes and fixed work within a bucket. Rounding the combined
//! absorption up changes the work difference by at most one permutation. With the
//! pinned weights, the other permutation exceeds one work unit. A dropped row therefore
//! has a predecessor with no greater base cost and strictly less work. The shifted
//! work term is monotone. At equal base cost the sweep puts fewer bytes first,
//! so even a tie after shifting cannot reverse the result.
//!
//! The frontier depends only on `(n, r_max)` and the parameters that
//! [`BitzVersion::check_execution_model`] pins, so production reads it from the generated
//! `frontier.rs` and prices each tail again from its rows. Regenerate the table with
//! `BITZ_WRITE_FRONTIER=1 cargo nextest run -p binary-jolt-verifier -E
//! 'test(frontier_is_generated)'`.

use super::frontier::{INDICES, ROWS, START};
use super::*;

#[derive(Clone, Copy)]
struct Suffix {
    aux: Option<AuxTables>,
    terminal_elements: u64,
    work: u128,
    live_bits: u64,
    max_r: u8,
    max_column_log: u8,
    rows: Rows,
}

impl Suffix {
    #[cfg(any(test, feature = "fixture-generation"))]
    fn options(
        n: u8,
        r_max: u8,
        first: bool,
        rest: &[Vec<Self>],
        pricing: &Pricing,
    ) -> Result<Vec<Self>, PlanError> {
        let r_top = r_max.min(n);
        let continued = |r: u8| Level::continuation(n, r).map(|next| rest.get(usize::from(next)));
        let mut capacity = usize::from(r_top);
        for r in 1..=r_top {
            if let Some(tails) = continued(r) {
                capacity = capacity
                    .checked_add(tails.ok_or(PlanError::Overflow)?.len())
                    .ok_or(PlanError::Overflow)?;
            }
        }
        let mut options = Vec::with_capacity(capacity);
        for r in 1..=r_top {
            options.push(Self::single(Level::new(n, r, true), first, pricing)?);
            if let Some(tails) = continued(r) {
                let head = Head::new(Level::new(n, r, false), first, pricing)?;
                for tail in tails.ok_or(PlanError::Overflow)? {
                    options.push(Self::prepend(&head, tail)?);
                }
            }
        }
        Ok(options)
    }

    fn single(level: Level, first: bool, pricing: &Pricing) -> Result<Self, PlanError> {
        let counts = counts(level, first);
        Ok(Self {
            aux: None,
            terminal_elements: counts.elements,
            work: counts.work(pricing)?,
            live_bits: 0,
            max_r: level.r(),
            max_column_log: level.column_log(),
            rows: Rows::single(level.r()),
        })
    }

    /// The schedule `rows` from a first level of `2^n` bits, built as the frontier builds it.
    fn of_rows(n: u8, rows: Rows, pricing: &Pricing) -> Result<Self, PlanError> {
        let (mut levels, mut count, mut next) = ([(0u8, 0u8); Rows::CAPACITY], 0usize, Some(n));
        for r in rows.exponents() {
            let n = next.ok_or(PlanError::ScheduleGeometry)?;
            *levels.get_mut(count).ok_or(PlanError::ScheduleGeometry)? = (n, r);
            count += 1;
            next = Level::continuation(n, r);
        }
        let (&(n, r), heads) = levels
            .get(..count)
            .and_then(<[_]>::split_last)
            .ok_or(PlanError::ScheduleGeometry)?;
        let mut suffix = Self::single(Level::new(n, r, true), heads.is_empty(), pricing)?;
        for (index, &(n, r)) in heads.iter().enumerate().rev() {
            let head = Head::new(Level::new(n, r, false), index == 0, pricing)?;
            suffix = Self::prepend(&head, &suffix)?;
        }
        Ok(suffix)
    }

    /// The schedule `head` then `tail`.
    fn prepend(head: &Head, tail: &Self) -> Result<Self, PlanError> {
        Ok(Self {
            aux: Some(AuxTables {
                first: head.partial,
                multi: tail.aux.is_some(),
            }),
            terminal_elements: tail.terminal_elements,
            work: head
                .work
                .checked_add(tail.work)
                .ok_or(PlanError::Overflow)?,
            live_bits: add(
                tail.live_bits,
                1u64.checked_shl(u32::from(head.partial))
                    .ok_or(PlanError::Overflow)?,
            )?,
            max_r: head.r.max(tail.max_r),
            max_column_log: head.column_log.max(tail.max_column_log),
            rows: Rows::prepend(head.r, tail.rows)?,
        })
    }

    fn price(self, pricing: &Pricing, version: &BitzVersion) -> Result<Tail, PlanError> {
        let batch = batch_counts(self.max_r, self.max_column_log, self.rows.len, version)?;
        Ok(Tail {
            aux: self.aux,
            elements: add(self.terminal_elements, batch.elements)?,
            input_claims: batch.input_claims,
            work: self
                .work
                .checked_add(batch.work(pricing)?)
                .ok_or(PlanError::Overflow)?,
            live_bits: self.live_bits,
            #[cfg(any(test, feature = "fixture-generation"))]
            max_r: self.max_r,
            rows: self.rows,
        })
    }

    #[cfg(any(test, feature = "fixture-generation"))]
    fn group(self, first: bool) -> Group {
        (
            if first { self.aux } else { None },
            self.max_r,
            self.max_column_log,
            self.rows.len,
        )
    }
}

/// A priced nonterminal level, shared by every tail it heads.
struct Head {
    r: u8,
    column_log: u8,
    partial: u8,
    work: u128,
}

impl Head {
    fn new(level: Level, first: bool, pricing: &Pricing) -> Result<Self, PlanError> {
        Ok(Self {
            r: level.r(),
            column_log: level.column_log(),
            partial: level.partial_log().ok_or(PlanError::Overflow)?,
            work: counts(level, first).work(pricing)?,
        })
    }
}

/// Equal row and column maxima and equal lengths give the same padded batch and equation
/// count after any common prefix. The row maximum also fixes whether the tail reaches `r_max`.
/// Equal length fixes table presence. A common prefix supplies the first table, and for a
/// complete schedule the group already fixes the auxiliary capacity key.
///
/// A replacement with no more additive work and fewer disclosures also passes the terminal
/// column bound whenever the original passes. For equal disclosures and no more work, the
/// smaller row sequence wins any tie because a common prefix preserves row order.
#[cfg(any(test, feature = "fixture-generation"))]
fn frontier<T>(mut options: Vec<T>, key: impl Fn(&T) -> (Group, u64, u128, Rows)) -> Vec<T> {
    options.sort_unstable_by_key(&key);
    let mut sweep: Option<Sweep> = None;
    options.retain(|option| {
        let (group, elements, work, rows) = key(option);
        let state = match &mut sweep {
            Some(s) if s.group == group && s.elements == elements => s,
            Some(s) if s.group == group => {
                s.below = Some(s.below.map_or(s.here, |w| w.min(s.here)));
                (s.elements, s.here, s.rows) = (elements, work, rows);
                s
            }
            slot => slot.insert(Sweep {
                group,
                elements,
                below: None,
                here: work,
                rows,
            }),
        };
        // Earlier tails of this element count have no more work (the sort), so they
        // dominate exactly when their `Rows` is smaller.
        let dominated = state.below.is_some_and(|w| w <= work) || state.rows < rows;
        state.rows = state.rows.min(rows);
        !dominated
    });
    options
}

/// Auxiliary key for a complete schedule, row and column maxima, and level count.
#[cfg(any(test, feature = "fixture-generation"))]
type Group = (Option<AuxTables>, u8, u8, u8);

/// The pruning state of `frontier` inside one group, over tails sorted by (elements, work,
/// rows): the least work of the tails with fewer elements, and the least work and least
/// `Rows` of the earlier tails with the current element count.
#[cfg(any(test, feature = "fixture-generation"))]
struct Sweep {
    group: Group,
    elements: u64,
    below: Option<u128>,
    here: u128,
    rows: Rows,
}

#[cfg(any(test, feature = "fixture-generation"))]
fn suffixes(n: u8, r_max: u8, pricing: &Pricing) -> Result<Vec<Vec<Suffix>>, PlanError> {
    // rest[k] holds suffixes starting with a partial table of 2^k bits.
    let mut rest = Vec::with_capacity(usize::from(n));
    if r_max >= 8 {
        for k in 0..n {
            let options = Suffix::options(k, r_max, false, &rest, pricing)?;
            rest.push(frontier(options, |suffix| {
                (
                    suffix.group(false),
                    suffix.terminal_elements,
                    suffix.work,
                    suffix.rows,
                )
            }));
        }
    }
    Ok(rest)
}

#[cfg(any(test, feature = "fixture-generation"))]
fn candidates_with_suffixes(
    n: u8,
    r_max: u8,
    rest: &[Vec<Suffix>],
    pricing: &Pricing,
    version: &BitzVersion,
) -> Result<Vec<Tail>, PlanError> {
    let complete = Suffix::options(n, r_max, true, rest, pricing)?
        .into_iter()
        .filter(|tail| tail.max_r == r_max)
        .map(|tail| Ok((tail.group(true), tail.price(pricing, version)?)))
        .collect::<Result<Vec<_>, PlanError>>()?;
    Ok(frontier(complete, |&(group, tail)| {
        (group, tail.elements, tail.work, tail.rows)
    })
    .into_iter()
    .map(|(_, tail)| tail)
    .collect())
}

#[cfg(test)]
pub(super) fn candidates(n: u8, r_max: u8, version: &BitzVersion) -> Result<Vec<Tail>, PlanError> {
    if !schedule_geometry_supported(n, r_max) {
        return Err(PlanError::Overflow);
    }
    let pricing = Pricing::new(&version.weights)?;
    let rest = suffixes(n, r_max, &pricing)?;
    candidates_with_suffixes(n, r_max, &rest, &pricing, version)
}

#[cfg(any(test, feature = "fixture-generation"))]
fn prune_bucket(
    n: u8,
    candidates: impl IntoIterator<Item = Tail>,
    by_capacity: bool,
    version: &BitzVersion,
    pricing: &Pricing,
) -> Result<Vec<Tail>, PlanError> {
    let scaled_budget = weigh(pricing.scale, version.work_budget)?;
    let terminal_bound = TerminalColumnBound::from_budget(pricing, scaled_budget)?;
    let margin = weigh(pricing.perm, 2)?;
    let mut priced = Vec::new();
    let mut retained = Vec::new();
    for tail in candidates {
        let (closing, symbol_bytes) = match tail.aux {
            Some(_) if by_capacity => (ExpectedBytes::default(), 0),
            None => (ExpectedBytes::default(), 0),
            Some(aux) => match choose_rate(aux.log_capacity(), version) {
                Ok(Some(rate)) => (rate.closing, rate.symbol_bytes),
                Ok(None) => continue,
                // Selection reports pricing errors even on rows above the work cap.
                Err(_) => {
                    retained.push(tail);
                    continue;
                }
            },
        };
        let terminal_log = tail.terminal_column_log(n)?;
        if tail.work > scaled_budget || !terminal_bound.allows(terminal_log) {
            continue;
        }
        let plain = tail
            .elements
            .checked_mul(ELEMENT_BYTES)
            .ok_or(PlanError::Overflow)?;
        let total_bytes = closing.add_whole(plain)?;
        let (combination_absorbed, combination_squeezed) =
            combination_transcript_bytes(schedule_equation_count(tail.rows.len));
        let derived = tail
            .input_claims
            .checked_mul(ELEMENT_BYTES)
            .ok_or(PlanError::Overflow)?;
        let own_bytes = add(add(plain, derived)?, combination_absorbed)?;
        let squeezed_work = weigh(pricing.perm, combination_squeezed.div_ceil(SPONGE_RATE))?;
        let own_work_scaled = tail
            .work
            .checked_add(weigh(pricing.perm, own_bytes / SPONGE_RATE)?)
            .and_then(|work| work.checked_add(squeezed_work))
            .ok_or(PlanError::Overflow)?;
        priced.push((
            (
                if by_capacity { tail.aux } else { None },
                cost(version, total_bytes, 0, tail.rows.len, symbol_bytes)?,
                total_bytes,
                own_work_scaled,
                symbol_bytes,
                tail.rows,
            ),
            tail,
        ));
    }
    priced.sort_unstable_by_key(|&(key, _)| key);
    let mut min_work: Option<u128> = None;
    let mut capacity = None;
    for ((key, _, _, work, _, _), tail) in priced {
        if key != capacity {
            capacity = key;
            min_work = None;
        }
        // With cheaper permutations, the remaining gap could round to equal work.
        if pricing.perm < pricing.scale
            || min_work.is_none_or(|min| work.saturating_sub(min) < margin)
        {
            retained.push(tail);
            min_work = Some(min_work.map_or(work, |min| min.min(work)));
        }
    }
    Ok(retained)
}

#[cfg(test)]
impl ScheduleRequest {
    pub(in super::super) fn model_plan(
        &self,
        version: &BitzVersion,
    ) -> Result<Option<Schedule>, PlanError> {
        self.select(version, None, |n, r_max, _| candidates(n, r_max, version))
    }
}

#[cfg(any(test, feature = "fixture-generation"))]
fn frontier_bucket(
    n: u8,
    r_max: u8,
    version: &BitzVersion,
    pricing: &Pricing,
) -> Result<Vec<Tail>, PlanError> {
    let rest = suffixes(n, r_max, pricing)?;
    let candidates = candidates_with_suffixes(n, r_max, &rest, pricing, version)?;
    prune_bucket(n, candidates, false, version, pricing)
}

/// Keep every possible winner across work budgets and P6 rate choices. Each
/// auxiliary capacity is priced separately by the independent reference planner.
#[cfg(feature = "fixture-generation")]
pub fn vector_frontiers(mut version: BitzVersion, r: u8) -> Result<Vec<Vec<Levels>>, PlanError> {
    version.work_budget = u64::MAX;
    version.check()?;
    if !(1..=version.r_log_cap).contains(&r) {
        return Err(PlanError::ScheduleGeometry);
    }
    let pricing = Pricing::new(&version.weights)?;
    let rest = suffixes(version.log_n_max, r, &pricing)?;
    (r..=version.log_n_max)
        .map(|n| {
            if r > version.r_log_cap_for(n) {
                return Ok(Vec::new());
            }
            let tails = candidates_with_suffixes(n, r, &rest, &pricing, &version)?;
            prune_bucket(n, tails, true, &version, &pricing)?
                .into_iter()
                .map(|tail| Levels::chain(n, &tail.rows.exponents().collect::<Vec<_>>(), &version))
                .collect()
        })
        .collect()
}

/// [`frontier_bucket`] for a version that passes [`BitzVersion::check_execution_model`], read
/// from the generated table. The table holds no bucket with `r_max > n`.
pub(super) fn tabled_bucket(
    n: u8,
    r_max: u8,
    version: &BitzVersion,
    pricing: &Pricing,
) -> Result<Vec<Tail>, PlanError> {
    let indices = bucket_indices(n, r_max, version).ok_or(PlanError::ScheduleGeometry)?;
    indices
        .iter()
        .map(|&index| {
            let &word = ROWS
                .get(usize::from(index))
                .ok_or(PlanError::ScheduleGeometry)?;
            Suffix::of_rows(n, Rows::from_packed(word), pricing)?.price(pricing, version)
        })
        .collect()
}

pub(super) fn bucket_index(n: u8, r_max: u8) -> Option<usize> {
    let row = usize::from(n.checked_sub(1)?);
    let column = usize::from(r_max.checked_sub(1)?);
    if row >= usize::from(P1_LOG_N_LIMIT) || column >= usize::from(R_LOG_LIMIT) {
        return None;
    }
    Some(row * usize::from(R_LOG_LIMIT) + column)
}

fn bucket_indices(n: u8, r_max: u8, version: &BitzVersion) -> Option<&'static [u16]> {
    let stride = usize::from(P1_LOG_N_LIMIT) * usize::from(R_LOG_LIMIT);
    let index = bucket_index(n, r_max)? + usize::from(version.includes_xbigint()) * stride;
    let start = usize::from(*START.get(index)?);
    let end = usize::from(*START.get(index + 1)?);
    INDICES.get(start..end)
}

#[cfg(any(test, feature = "fixture-generation"))]
#[expect(
    clippy::unwrap_used,
    reason = "the pinned frontier must round-trip every schedule"
)]
/// `frontier.rs` for the pinned execution model. Every tabled bucket must price back to
/// the pruned frontier tail for tail.
pub fn render_frontier() -> String {
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    let mut starts = vec![0usize];
    let mut indices = Vec::new();
    let mut words = Vec::new();
    let mut unique = BTreeMap::new();
    for version in [BitzVersion::DEFAULT, BitzVersion::XBIGINT] {
        let pricing = Pricing::new(&version.weights).unwrap();
        for n in 1..=P1_LOG_N_LIMIT {
            for r_max in 1..=R_LOG_LIMIT {
                if r_max <= n.min(version.r_log_cap_for(n)) {
                    for tail in frontier_bucket(n, r_max, &version, &pricing).unwrap() {
                        let word = tail.rows.packed;
                        assert_eq!(Rows::from_packed(word), tail.rows, "{n}, {r_max}");
                        let tabled = Suffix::of_rows(n, tail.rows, &pricing)
                            .and_then(|suffix| suffix.price(&pricing, &version));
                        assert_eq!(tabled, Ok(tail), "{n}, {r_max}");
                        indices.push(*unique.entry(word).or_insert_with(|| {
                            words.push(word);
                            words.len() - 1
                        }));
                    }
                }
                starts.push(indices.len());
            }
        }
    }
    let mut out = String::from(
        "// @generated by `BITZ_WRITE_FRONTIER=1 cargo nextest run -p binary-jolt-verifier -E \
             'test(frontier_is_generated)'`; do not edit.\n\n",
    );
    out.push_str(
        "/// Bucket offsets into INDICES, in (configuration, n, r_max) order, Default first.\n",
    );
    for (name, values) in [("START", starts), ("INDICES", indices)] {
        writeln!(
            out,
            "#[rustfmt::skip]\npub(super) static {name}: [u16; {}] = [",
            values.len()
        )
        .unwrap();
        for line in values.chunks(16) {
            let line: Vec<String> = line
                .iter()
                .map(|value| u16::try_from(*value).unwrap().to_string())
                .collect();
            writeln!(out, "    {},", line.join(", ")).unwrap();
        }
        out.push_str("];\n\n");
    }
    writeln!(
        out,
        "/// Distinct row sequences, four bits per level from the top.\n\
             #[rustfmt::skip]\npub(super) static ROWS: [u128; {}] = [",
        words.len()
    )
    .unwrap();
    for line in words.chunks(3) {
        let line: Vec<String> = line
            .iter()
            .map(|word| {
                let digits = format!("{word:032x}");
                let groups: Vec<&str> = digits
                    .as_bytes()
                    .chunks(4)
                    .map(|group| std::str::from_utf8(group).unwrap())
                    .collect();
                format!("0x{}", groups.join("_"))
            })
            .collect();
        writeln!(out, "    {},", line.join(", ")).unwrap();
    }
    out.push_str("];\n");
    out
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the synthetic candidate has legal P5 geometry"
)]
mod tests {
    use super::*;
    use crate::bitz::auxiliary::AuxSource;
    use crate::bitz::exponent::batch::Batch;
    use crate::bitz::plan::geometry::CandidateGeometry;
    use crate::bitz::plan::tests::{schedule_request, vectors, version as vector_version};
    use crate::bitz::plan::version::{Weight, WorkWeights};
    use crate::bitz::plan::SparseDims;
    use crate::whir::params::Schedule as WhirSchedule;
    use std::collections::BTreeMap;

    type Buckets = BTreeMap<(u8, u8), Vec<Tail>>;

    // keep: (d) The committed frontier table is the pruning rule's output under the pinned model
    #[test]
    fn frontier_is_generated() {
        let text = render_frontier();
        if std::env::var_os("BITZ_WRITE_FRONTIER").is_some() {
            let path = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/src/bitz/plan/schedule/frontier.rs"
            );
            std::fs::write(path, &text).unwrap();
            return;
        }
        assert!(
            text == include_str!("frontier.rs"),
            "frontier.rs is stale; regenerate it (module docs)"
        );
    }

    fn exhaustive_candidates(log_N: u8, r_max: u8, version: &BitzVersion) -> Vec<Tail> {
        fn enumerate(n: u8, r_max: u8, prefix: Rows, visit: &mut impl FnMut(Rows)) {
            for r in 1..=n.min(r_max) {
                let rows = prefix.append(r);
                visit(rows);
                if let Some(next) = Level::continuation(n, r) {
                    enumerate(next, r_max, rows, visit);
                }
            }
        }
        let pricing = Pricing::new(&version.weights).unwrap();
        let mut all = Vec::new();
        enumerate(log_N, r_max, Rows::EMPTY, &mut |rows| {
            let geometry = CandidateGeometry::new(log_N, rows.exponents(), version).unwrap();
            if geometry.max_r != r_max {
                return;
            }
            let levels =
                Levels::checked(log_N, &rows.exponents().collect::<Vec<_>>(), version).unwrap();
            let batch = Batch::new(&levels);
            let batch = batch_counts(
                geometry.max_r,
                u8::try_from(batch.column_log()).unwrap(),
                rows.len,
                version,
            )
            .unwrap();
            let mut elements = batch.elements;
            let mut work = batch.work(&pricing).unwrap();
            for (i, &level) in levels.as_slice().iter().enumerate() {
                let level_counts = counts(level, i == 0);
                elements += level_counts.elements;
                work += level_counts.work(&pricing).unwrap();
            }
            all.push(Tail {
                aux: geometry.aux,
                elements,
                input_claims: batch.input_claims,
                work,
                live_bits: geometry.live_bits,
                max_r: geometry.max_r,
                rows,
            });
        });
        all
    }

    // keep: (c) Prefix pruning preserves the winner of exhaustive legal chains.
    #[test]
    fn prefix_pruning_matches_exhaustive_chains() {
        let default = BitzVersion::DEFAULT;
        let alternate = BitzVersion {
            weights: WorkWeights {
                h: Weight::new(3, 2),
                fq: Weight::new(1, 3),
                exp: Weight::new(7, 2),
                perm: Weight::new(1, 2),
                ..default.weights
            },
            aux_symbol_cap: 0,
            ..default
        };
        let zero = Weight::new(0, 1);
        let free = BitzVersion {
            work_budget: 0,
            weights: WorkWeights {
                h: zero,
                fq: zero,
                exp: zero,
                perm: zero,
                ..default.weights
            },
            ..default
        };
        let tight = BitzVersion {
            work_budget: 32,
            ..default
        };
        let recursive = BitzVersion {
            work_budget: 21_516,
            ..default
        };
        let missing = BitzVersion {
            aux_rate_log_floor: 5,
            aux_symbol_cap: 1 << 33,
            r_log_cap: 8,
            ..tight
        };
        // n = 11 includes a prefix that changes the widest column axis and moves the
        // slot count from three to five. The smallest n include the zero-variable layer.
        for (log_N, version) in (1..=15)
            .flat_map(|n| [default, alternate, free, tight].map(|version| (n, version)))
            .chain([(20, recursive), (31, missing)])
        {
            let request = ScheduleRequest {
                log_N,
                ..LOG_36_REQUEST
            };
            let expected = request.select(&version, None, |n, r_max, _| {
                Ok(exhaustive_candidates(n, r_max, &version))
            });
            assert_eq!(
                request.model_plan(&version),
                expected,
                "{log_N}, {version:?}"
            );
            if version == missing {
                assert_eq!(
                    expected,
                    Err(PlanError::MissingClosingRow { rate_log: 5, t: 23 })
                );
            } else if version == tight {
                assert_eq!(expected, Ok(None));
            } else if version == recursive {
                let schedule = expected.unwrap().unwrap();
                assert!(schedule
                    .levels
                    .as_slice()
                    .iter()
                    .map(|level| level.r())
                    .eq([8, 9, 9, 9]));
                assert_eq!(schedule.work, recursive.work_budget);
            }
        }

        let request = ScheduleRequest {
            log_N: 11,
            ..LOG_36_REQUEST
        };
        let tied = |tail: &Tail| {
            tail.rows.exponents().eq([8, 8, 9]) || tail.rows.exponents().eq([8, 9, 8])
        };
        let select = |bucket: Vec<Tail>| {
            request
                .select(&free, None, |_, r_max, _| {
                    Ok(bucket
                        .iter()
                        .copied()
                        .filter(tied)
                        .filter(move |t| t.max_r == r_max))
                })
                .unwrap()
                .unwrap()
        };
        let expected = select(exhaustive_candidates(11, 9, &free));
        let actual = select(candidates(11, 9, &free).unwrap());
        assert!(expected
            .levels
            .as_slice()
            .iter()
            .map(|level| level.r())
            .eq([8, 8, 9]));
        assert_eq!(actual, expected);
    }

    fn check_frontier_equivalence(
        request: ScheduleRequest,
        version: &BitzVersion,
        buckets: &mut (Buckets, Buckets),
    ) -> bool {
        let (unpruned, pruned) = buckets;
        let pricing = Pricing::new(&version.weights).unwrap();
        let n = request.log_N;
        for r_max in 1..=n.min(version.r_log_cap_for(n)) {
            let _ = unpruned
                .entry((n, r_max))
                .or_insert_with(|| candidates(n, r_max, version).unwrap());
            let _ = pruned
                .entry((n, r_max))
                .or_insert_with(|| frontier_bucket(n, r_max, version, &pricing).unwrap());
        }
        let select = |buckets: &Buckets| {
            request.select(version, None, |n, r_max, _| {
                let rows = buckets
                    .get(&(n, r_max))
                    .ok_or(PlanError::ScheduleGeometry)?;
                Ok(rows.iter().copied())
            })
        };
        let expected = select(unpruned);
        let actual = select(pruned);
        assert_eq!(actual, expected, "{request:?} under {version:?}");
        if version.check_execution_model().is_ok() {
            assert_eq!(
                request.plan(version),
                expected,
                "tabled {request:?} under {version:?}"
            );
        }
        actual.unwrap().is_some()
    }

    // keep: (d) pruning preserves all schedule fields against the enumerated candidates.
    #[test]
    fn frontier_equivalence() {
        let vectors = vectors();
        let schedules = vectors.get("schedules").unwrap().as_array().unwrap();
        let proofs = vectors.get("proofs").unwrap().as_array().unwrap();
        let requests = schedules
            .iter()
            .map(|case| (case, case.get("input").unwrap()))
            .chain(
                proofs
                    .iter()
                    .filter(|case| case.get("rejected").is_none())
                    .map(|case| (case, case)),
            );
        let mut vector_buckets = BTreeMap::<String, (Buckets, Buckets)>::new();
        for (case, input) in requests {
            let knobs = case.get("version").unwrap();
            let version = vector_version(knobs);
            let _ = check_frontier_equivalence(
                schedule_request(input),
                &version,
                vector_buckets.entry(knobs.to_string()).or_default(),
            );
        }

        let mut buckets = vector_buckets.remove("{}").unwrap();
        let mut state = 0x505f_4652_4f4e_5449u64;
        let mut random = |upper| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) % upper
        };
        let (mut winners, mut no_winners) = (0, 0);
        for log_N in 1..=P1_LOG_N_LIMIT {
            for r_log_cap in 1..=R_LOG_LIMIT {
                let version = BitzVersion {
                    r_log_cap,
                    ..BitzVersion::DEFAULT
                };
                for trial in 0..12 {
                    let log_records = random(u64::from(log_N) + 1) as u8;
                    let comparison = (random(2) == 0).then(|| SparseDims {
                        log_records: random(u64::from(log_records) + 1) as u8,
                        bit_rounds: 6,
                    });
                    let decoder = (random(2) == 0).then(|| SparseDims {
                        log_records: random(u64::from(log_records) + 1) as u8,
                        bit_rounds: 5 + random(2) as u8,
                    });
                    let request = ScheduleRequest {
                        log_N,
                        defect_bits: random(600) as u32,
                        log_records,
                        fq_rows: random(1_200),
                        fq_multiplications: random(if trial < 6 { 2_000 } else { 90_000 }),
                        late: Placement::new(comparison, decoder),
                        guards: random(2) == 0,
                    };
                    if check_frontier_equivalence(request, &version, &mut buckets) {
                        winners += 1;
                    } else {
                        no_winners += 1;
                    }
                }
            }
        }
        assert!(winners > 0 && no_winners > 0);
    }

    // keep: (e) The planner rejects a request beyond the configured exponent bound
    #[test]
    fn requests_above_the_version_n_bound_are_refused() {
        let request = ScheduleRequest {
            log_N: 24,
            defect_bits: 64,
            log_records: 0,
            fq_rows: 0,
            fq_multiplications: 0,
            late: None,
            guards: false,
        };
        let version = BitzVersion::DEFAULT;
        assert!(request.plan(&version).unwrap().is_some());
        let narrow = BitzVersion {
            log_n_max: 23,
            ..version
        };
        for log_N in [24, u8::MAX] {
            let request = ScheduleRequest { log_N, ..request };
            assert_eq!(request.plan(&narrow), Err(PlanError::ScheduleGeometry));
        }
    }

    // keep: (a) A custom row limit permits a complete schedule
    #[test]
    fn opt_in_row_ceiling_constructs_a_schedule() {
        let r = R_LOG_LIMIT;
        let config = BitzVersion {
            r_log_cap: r,
            ..BitzVersion::DEFAULT
        };
        config.check().unwrap();
        let request = ScheduleRequest {
            log_N: 29,
            defect_bits: 0,
            log_records: 0,
            fq_rows: 0,
            fq_multiplications: 0,
            late: None,
            guards: false,
        };
        let result = request
            .select(&config, None, |n, rows, pricing| {
                if rows == r {
                    frontier_bucket(n, rows, &config, pricing)
                } else {
                    Ok(Vec::new())
                }
            })
            .unwrap()
            .unwrap();
        assert_eq!(result.prime.r_max(), r);
        assert!(result.levels.as_slice().iter().any(|level| level.r() == r));
    }

    // keep: (e) Schedule selection refuses a missing closing row
    #[test]
    fn over_budget_candidate_with_missing_closing_row_reaches_scoring() {
        let version = BitzVersion {
            aux_rate_log_floor: 5,
            aux_symbol_cap: 1 << 33,
            ..BitzVersion::DEFAULT
        };
        let pricing = Pricing::new(&version.weights).unwrap();
        let scaled_budget = u128::from(version.work_budget) * pricing.scale;
        let request = ScheduleRequest {
            log_N: 32,
            defect_bits: 64,
            log_records: 0,
            fq_rows: 0,
            fq_multiplications: 0,
            late: None,
            guards: false,
        };
        let tail = Tail {
            aux: Some(AuxTables {
                first: 30,
                multi: true,
            }),
            work: scaled_budget + 1,
            elements: 0,
            input_claims: 0,
            live_bits: (1 << 30) + (1 << 29),
            max_r: 9,
            rows: Rows::prepend(9, Rows::prepend(8, Rows::single(1)).unwrap()).unwrap(),
        };
        assert_eq!(
            request.select(&version, None, |n, r_max, pricing| {
                prune_bucket(
                    n,
                    (r_max == tail.max_r).then_some(tail),
                    false,
                    &version,
                    pricing,
                )
            }),
            Err(PlanError::MissingClosingRow { rate_log: 5, t: 23 })
        );
    }

    const LOG_36_REQUEST: ScheduleRequest = ScheduleRequest {
        log_N: 36,
        defect_bits: 64,
        log_records: 0,
        fq_rows: 0,
        fq_multiplications: 0,
        late: None,
        guards: false,
    };

    // keep: (b) An all-empty planning bucket reports no winner.
    #[test]
    fn empty_frontier_bucket_reports_no_winner() {
        let version = BitzVersion::DEFAULT;
        assert!(LOG_36_REQUEST.plan(&version).unwrap().is_some());
        assert_eq!(
            LOG_36_REQUEST.select(&version, None, |_, _, _| Ok([])),
            Ok(None)
        );
    }

    // keep: (e) The terminal bound checks the level geometry independently of work pricing
    #[test]
    fn terminal_work_filters_prefilter_shape_with_45_coordinates() {
        let version = BitzVersion::DEFAULT;
        // Understate the work so the independent terminal bound must reject.
        let tail = Tail {
            aux: Some(AuxTables {
                first: 32,
                multi: false,
            }),
            work: 0,
            elements: 0,
            input_claims: 0,
            live_bits: 1 << 32,
            max_r: 11,
            rows: Rows::prepend(11, Rows::single(1)).unwrap(),
        };
        assert!(choose_rate(32, &version).unwrap().is_some());
        assert_eq!(
            LOG_36_REQUEST.select(&version, None, |_, r_max, _| {
                Ok((r_max == tail.max_r).then_some(tail))
            }),
            Ok(None)
        );
    }

    // keep: (d) Long chains use the specified auxiliary table offsets and a registered opening
    #[test]
    fn long_candidate_uses_the_row_24_auxiliary_opening() {
        let version = BitzVersion::DEFAULT;
        let mut rows = [8; 18];
        *rows.first_mut().unwrap() = 11;
        let levels = Levels::checked(35, &rows, &version).unwrap();
        let layout = levels.aux_layout();
        assert!(layout
            .tables()
            .iter()
            .map(|table| (table.log_bits(), table.offset()))
            .eq((15..=31)
                .rev()
                .map(|log_bits| (log_bits, (1 << 32) - (2u64 << log_bits)))));
        let aux = AuxRoot::planned(&levels, &version).unwrap().unwrap();
        assert_eq!(
            (aux.log_capacity, aux.rate_log, aux.symbol_bytes),
            (32, 1, 1 << 30)
        );
        let source = AuxSource::new(&levels, Some(&aux)).unwrap().unwrap();
        assert_eq!(source.geometry().log_rows, 24);
        assert!(WhirSchedule::public_trace(source.geometry(), source.parameters()).is_ok());
    }
}
