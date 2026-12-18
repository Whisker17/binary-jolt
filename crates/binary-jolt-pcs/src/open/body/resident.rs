//! The levels a backend keeps after folding level 0 ([`crate::levels`]): the
//! body holds no host numeric state between level 0's first round and the
//! level where PCS exports the folded message and weight.

use super::*;

impl<'a> Body<'a> {
    pub(super) fn plan_kept<E>(
        &self,
        kept: Option<Kept<'_>>,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<Option<KeptPrefix>, WhirError> {
        let schedule = self.context.schedule();
        let levels = schedule.levels();
        let (last_level, entrance_queries) = match kept {
            None => return Ok(None),
            Some(Kept::Levels) => (levels.len().saturating_sub(1), None),
            Some(Kept::StaticEntrance {
                entrance,
                query_count,
            }) => {
                if !engine.keeps_affine_prefix(schedule, entrance, Some(query_count)) {
                    return Err(WhirError::JoinFormatMismatch);
                }
                return Ok(Some(KeptPrefix {
                    last_level: entrance,
                    entrance_queries: Some(query_count),
                    keep_entrance: true,
                }));
            }
            Some(Kept::Join {
                entrance,
                query_count,
                statics,
                tail,
            }) => {
                let joined = if engine.keeps_scalar_levels() {
                    JoinedLevels::new_resident(schedule, entrance, query_count, statics, tail)?
                } else {
                    JoinedLevels::new(schedule, entrance, query_count, statics, tail)?
                };
                if joined.is_some_and(|levels| engine.keeps_joined_levels(&levels)) {
                    return Ok(Some(KeptPrefix {
                        last_level: entrance,
                        entrance_queries: Some(query_count),
                        keep_entrance: true,
                    }));
                }
                (entrance, Some(query_count))
            }
        };
        let retain = last_level > 0
            && levels.get(1..=last_level).is_some_and(|levels| {
                levels.iter().all(|level| {
                    level.k > 0
                        && (level.kind.fold_form() == FoldForm::Affine
                            || engine.keeps_scalar_levels())
                })
            })
            && engine.keeps_affine_prefix(schedule, last_level, entrance_queries);
        if last_level > 0 && !retain && engine.keeps_scalar_levels() {
            return Err(invalid(last_level));
        }
        Ok(retain.then_some(KeptPrefix {
            last_level,
            entrance_queries,
            keep_entrance: false,
        }))
    }

    pub(super) fn keeps_level(&self) -> bool {
        self.kept.is_some_and(|kept| {
            self.level < kept.last_level || self.level == kept.last_level && kept.keep_entrance
        })
    }

    pub(in crate::open) fn keeps_join(&self) -> bool {
        self.kept.is_some_and(|kept| kept.keep_entrance)
    }

    pub(in crate::open) fn joined<E>(
        (context, suite, table): (OracleContext, HashSuite, DomainTable),
        oracle_binding: OracleBinding,
        request: JoinTail,
        batch_windows: bool,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<Self, PcsExecutionError<E>> {
        let last_level = context.schedule().levels().len().saturating_sub(1);
        let mut body = Self::new(
            context,
            suite,
            Current::BackendOracle { oracle_binding },
            table,
        );
        body.kept = Some(KeptPrefix {
            last_level,
            entrance_queries: None,
            keep_entrance: false,
        });
        body.batch_windows = batch_windows;
        body.start_backend(AffineLevelInput::Joined(request), engine)?;
        observer(Event::Start(Phase::LaterRounds));
        body.later_rounds = true;
        Ok(body)
    }

    /// Queues the next weight induction and rounds on the retained fold.
    pub(super) fn begin_kept<E>(
        &mut self,
        request: LevelInduction,
        engine: &mut HostEngine<'a, E>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), PcsExecutionError<E>> {
        let index = self.level;
        self.start_backend(AffineLevelInput::Induced(request), engine)?;
        observer(Event::Released(ReleasePoint::Induction(index)));
        observer(Event::Start(Phase::LaterRounds));
        self.later_rounds = true;
        Ok(())
    }

    /// Ends a kept level's rounds with only its overflow read back.
    pub(super) fn finish_kept<E>(
        &mut self,
        engine: &mut HostEngine<'a, E>,
    ) -> Result<(), PcsExecutionError<E>> {
        let expected = self.level()?.overflow_len();
        let overflow = engine.finish_kept_level()?;
        if overflow.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::Overflow,
                expected,
                actual: overflow.len(),
            }
            .into());
        }
        self.overflow = overflow;
        Ok(())
    }
}
