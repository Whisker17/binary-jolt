use std::{any::TypeId, collections::VecDeque, error::Error};

use binary_jolt_transcript::LANE_RATE_BYTES;
use jolt_field::{CanonicalBytes, F128};

use super::{group, Group, Kind, Phase, PhaseLoss, SqueezePhase};
use crate::{
    bitz::prepared::PreparedInteger,
    commitment::{BitsCommitmentScheme, BitsGeometry, StaticGeometry},
    grinding::GrindBits,
    proof::Header,
    statement::{check_row_exponent, CheckedInputs},
    whir::{
        error::WhirPhase,
        fold::FoldForm,
        join::JoinContext,
        join_schedule::{JoinSchedule, Selection},
        params::{OpeningSite, ParameterSet, Queries, Schedule, TraceContext, TraceOpening},
        WhirBits,
    },
};

#[derive(Clone, Copy)]
enum Section {
    Commit,
    Public,
    Joint,
    AuxiliaryCommit,
    AuxiliaryOpening,
}

impl Section {
    fn name(self) -> &'static str {
        match self {
            Self::Commit => "WhirCommitSamples",
            Self::Public | Self::Joint => "WhirOpening",
            Self::AuxiliaryCommit => "WhirAuxiliaryCommit",
            Self::AuxiliaryOpening => "WhirAuxiliaryOpening",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Scalar,
    Position,
}

struct ExpectedPhase {
    section: Section,
    site: String,
    groups: Vec<Group>,
    bits: u32,
}

impl ExpectedPhase {
    fn check(
        &self,
        draws: impl Iterator<Item = (Option<Source>, usize)>,
        bits: u32,
    ) -> Result<(), Box<dyn Error>> {
        let expected = self.groups.iter().flat_map(|group| {
            let source = if group.kind == Kind::WhirPositions {
                Source::Position
            } else {
                Source::Scalar
            };
            std::iter::repeat_n((Some(source), 1), group.elements)
        });
        if bits != self.bits {
            return Err(
                format!("{} checked {bits} bits, scheduled {}", self.site, self.bits).into(),
            );
        }
        if !draws.eq(expected) {
            return Err(format!(
                "{} draws disagree with scheduled {:?}",
                self.site, self.groups
            )
            .into());
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct WhirSchedule {
    pending: VecDeque<ExpectedPhase>,
    pub(super) geometry: Option<(BitsGeometry, ParameterSet)>,
}

impl WhirSchedule {
    pub(super) fn for_proof<S: BitsCommitmentScheme + 'static>(
        checked: &CheckedInputs<'_, S>,
        header: &Header<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let mut audit = Self::default();
        // Transparent commitments can carry the same baseline parameter ID.
        let main = if TypeId::of::<S>() == TypeId::of::<WhirBits>() {
            let families = checked.families();
            let log_rows = if families.occupied_bigint().is_some()
                || families.first_present().is_some()
                || families.integer_placement().is_some()
            {
                checked
                    .log_T()
                    .checked_add(families.placement().log_committed_sheets())
                    .ok_or("WHIR trace row exponent overflow")?
            } else {
                check_row_exponent(checked.log_T(), checked.layout())?
            };
            Some((
                BitsGeometry { log_rows },
                ParameterSet::trace(header.parameter_set())?,
            ))
        } else {
            None
        };
        audit.geometry = main;
        if let Some((geometry, parameters)) = main {
            audit.main_opening(
                geometry,
                parameters,
                checked.trace_opening(),
                checked.static_geometry().is_some() && !checked.role().has_input(),
            )?;
        }
        let source = checked.bigint_auxiliary().or_else(|| {
            checked
                .prepared_integer()
                .ok()
                .and_then(PreparedInteger::auxiliary)
        });
        if let Some(source) = source {
            let schedule = source.schedule()?;
            let mut auxiliary = Self::default();
            auxiliary.samples(
                Section::AuxiliaryCommit,
                "auxiliary commit samples",
                schedule.commit_samples(),
            );
            auxiliary.trace(Section::AuxiliaryOpening, "auxiliary", &schedule)?;
            // Trace commitment samples precede the auxiliary commitment.
            // Every main opening precedes the auxiliary opening.
            if matches!(
                auxiliary.pending.front().map(|phase| phase.section),
                Some(Section::AuxiliaryCommit)
            ) {
                let offset = usize::from(matches!(
                    audit.pending.front().map(|phase| phase.section),
                    Some(Section::Commit)
                ));
                audit.pending.insert(
                    offset,
                    auxiliary
                        .pending
                        .pop_front()
                        .ok_or("missing auxiliary commitment")?,
                );
            }
            audit.pending.append(&mut auxiliary.pending);
        }
        Ok(audit)
    }

    fn main_opening(
        &mut self,
        geometry: BitsGeometry,
        parameters: ParameterSet,
        opening: TraceOpening,
        image: bool,
    ) -> Result<(), Box<dyn Error>> {
        if let Some(static_geometry) = opening.statics() {
            let (selection, trace) = Selection::committed(JoinContext {
                geometry,
                static_geometry,
                parameters,
            })?;
            let join = match &selection {
                Selection::TwoRecursions => None,
                Selection::Join(join) => Some(join),
            };
            self.samples(
                Section::Commit,
                "trace commit samples",
                trace.commit_samples(),
            );
            self.committed(
                &trace,
                &Schedule::static_opening(static_geometry)?,
                image,
                join,
            )
        } else {
            let trace = TraceContext::for_opening(geometry, parameters, opening)?.into_schedule();
            self.samples(
                Section::Commit,
                "trace commit samples",
                trace.commit_samples(),
            );
            self.trace(Section::Public, "trace", &trace)
        }
    }

    pub(super) fn check(&mut self, phase: SqueezePhase<'_>) -> Result<Phase, Box<dyn Error>> {
        let expected = self.pending.pop_front().ok_or("extra WHIR phase")?;
        if !phase.raw_bytes.is_empty() {
            return Err(format!(
                "unexpected raw draws at {}: {:?}",
                expected.site, phase.raw_bytes
            )
            .into());
        }
        let draws = phase.draws.iter().map(|draw| {
            let file = draw.caller.file();
            let source = if file.ends_with("whir/challenge.rs") {
                Some(Source::Scalar)
            } else if file.ends_with("binary-jolt-verifier/src/commitment.rs") {
                Some(Source::Position)
            } else {
                None
            };
            (source, draw.fields)
        });
        expected.check(draws, phase.bits)?;
        Ok(Phase {
            name: expected.section.name(),
            groups: expected.groups,
            bits: phase.bits,
            loss: PhaseLoss::Whir {
                site: expected.site,
            },
            squeeze: Default::default(),
        })
    }

    pub(super) fn finish(self) -> Result<(), Box<dyn Error>> {
        if let Some(phase) = self.pending.front() {
            return Err(format!("missing WHIR phase {}", phase.site).into());
        }
        Ok(())
    }

    fn phase(
        &mut self,
        section: Section,
        site: impl Into<String>,
        bits: Option<GrindBits>,
        groups: Vec<Group>,
    ) {
        self.pending.push_back(ExpectedPhase {
            section,
            site: site.into(),
            groups,
            bits: bits.map_or(0, |bits| u32::from(bits.get())),
        });
    }

    fn samples(&mut self, section: Section, site: impl Into<String>, count: usize) {
        if count != 0 {
            self.phase(
                section,
                site,
                None,
                vec![group(Kind::WhirOutOfDomain, count, 0)],
            );
        }
    }

    fn trace(
        &mut self,
        section: Section,
        source: &str,
        schedule: &Schedule,
    ) -> Result<(), Box<dyn Error>> {
        let mut bridge = vec![group(Kind::WhirBridge, 1, 0)];
        append_entry(&mut bridge, schedule);
        self.phase(
            section,
            format!("{source} bridge"),
            schedule.parameters().bridge_grind_bits,
            bridge,
        );
        self.body(section, source, schedule)
    }

    fn committed(
        &mut self,
        trace: &Schedule,
        statics: &Schedule,
        image: bool,
        join: Option<&JoinSchedule>,
    ) -> Result<(), Box<dyn Error>> {
        let mut bridge = vec![group(Kind::WhirBridge, 1, 0)];
        append_entry(&mut bridge, trace);
        bridge.push(group(Kind::WhirBridge, 1, 0));
        if image {
            bridge.extend([group(Kind::WhirBridge, 1, 0), group(Kind::WhirLambda, 1, 0)]);
        }
        append_entry(&mut bridge, statics);
        self.phase(
            Section::Joint,
            "joint bridge",
            trace.parameters().bridge_grind_bits,
            bridge,
        );
        if let Some(join) = join {
            return self.joined(trace, statics, join);
        }
        self.body(Section::Joint, "trace", trace)?;
        self.body(Section::Joint, "static", statics)
    }

    fn joined(
        &mut self,
        trace: &Schedule,
        statics: &Schedule,
        join: &JoinSchedule,
    ) -> Result<(), Box<dyn Error>> {
        let section = Section::Joint;
        self.levels(section, "trace", trace, join.trace_count.checked_sub(1))?;
        self.levels(section, "static", statics, join.static_count.checked_sub(1))?;
        self.samples(section, "join root samples", join.tail.commit_samples());
        if join.query_count != 0 {
            self.positions(section, "join positions", join.gq, join.query_count)?;
        }
        let mut groups = vec![group(Kind::WhirLambda, 1, 0)];
        append_entry(&mut groups, &join.tail);
        self.batch(
            section,
            "join batch",
            join.gb,
            groups,
            join.query_count != 0,
        )?;
        self.body(section, "tail", &join.tail)
    }

    fn body(
        &mut self,
        section: Section,
        source: &str,
        schedule: &Schedule,
    ) -> Result<(), Box<dyn Error>> {
        self.levels(section, source, schedule, None)
    }

    fn levels(
        &mut self,
        section: Section,
        source: &str,
        schedule: &Schedule,
        count: Option<usize>,
    ) -> Result<(), Box<dyn Error>> {
        for site in schedule.grind_sites(false, count) {
            let OpeningSite::Grind {
                phase,
                level,
                round,
                bits,
            } = site
            else {
                if let OpeningSite::Samples { level, count } = site {
                    self.samples(section, format!("{source} L{level} OOD samples"), count);
                }
                continue;
            };
            let label = format!("{source} L{level}");
            let params = schedule.levels().get(level);
            match phase {
                WhirPhase::Fold => {
                    let width = match params.ok_or("missing fold geometry")?.kind.fold_form() {
                        FoldForm::Scalar => 1,
                        FoldForm::Affine => 2,
                    };
                    self.phase(
                        section,
                        format!("{label} fold r{round}"),
                        bits,
                        vec![group(Kind::WhirFold, width, 0)],
                    );
                }
                WhirPhase::Positions => {
                    let Some(Queries::Count(queries)) = params.map(|level| level.queries) else {
                        return Err("missing position count".into());
                    };
                    self.positions(
                        section,
                        format!("{label} positions"),
                        bits,
                        usize::try_from(queries)?,
                    )?;
                }
                WhirPhase::Batch => {
                    let mut groups = vec![group(Kind::WhirLambda, 1, 0)];
                    if params.ok_or("missing batch geometry")?.kind.fold_form() == FoldForm::Affine
                    {
                        groups.push(group(Kind::WhirGamma, 1, 0));
                    }
                    let previous = level
                        .checked_sub(1)
                        .and_then(|previous| schedule.levels().get(previous))
                        .ok_or("missing previous WHIR level")?;
                    self.batch(
                        section,
                        format!("{label} batch"),
                        bits,
                        groups,
                        previous.queries != Queries::All,
                    )?;
                }
                WhirPhase::Closing => self.phase(
                    section,
                    format!("{source} closing r{round}"),
                    bits,
                    vec![group(Kind::WhirFold, 1, 0)],
                ),
                WhirPhase::Bridge => return Err("bridge inside WHIR opening body".into()),
            }
        }
        Ok(())
    }

    fn positions(
        &mut self,
        section: Section,
        site: impl Into<String>,
        bits: Option<GrindBits>,
        queries: usize,
    ) -> Result<(), Box<dyn Error>> {
        let bytes = queries
            .checked_mul(size_of::<u32>())
            .ok_or("WHIR query byte count overflow")?;
        self.phase(
            section,
            site,
            bits,
            vec![group(
                Kind::WhirPositions,
                bytes.div_ceil(F128::NUM_BYTES),
                0,
            )],
        );
        Ok(())
    }

    fn batch(
        &mut self,
        section: Section,
        site: impl Into<String>,
        bits: Option<GrindBits>,
        mut groups: Vec<Group>,
        follows_positions: bool,
    ) -> Result<(), Box<dyn Error>> {
        if bits.is_none() && follows_positions {
            let last = self
                .pending
                .back_mut()
                .ok_or("missing preceding WHIR positions")?;
            last.site.push_str(" + ");
            last.site.push_str(&site.into());
            last.groups.append(&mut groups);
        } else {
            self.phase(section, site, bits, groups);
        }
        Ok(())
    }
}

pub struct WhirSqueezes {
    pub commitment: u64,
    pub opening: u64,
    pub longest_opening: u64,
    pub opening_grinds: u64,
}

/// Main commitment squeeze blocks, and the opening's nonce checks and squeeze bounds.
pub fn whir_duplex_squeezes(
    geometry: BitsGeometry,
    parameters: ParameterSet,
    statics: Option<StaticGeometry>,
) -> Result<WhirSqueezes, Box<dyn Error>> {
    let mut work = WhirSchedule::default();
    work.main_opening(geometry, parameters, TraceOpening::new(statics), true)?;
    let samples = if work
        .pending
        .front()
        .is_some_and(|phase| matches!(phase.section, Section::Commit))
    {
        work.pending
            .pop_front()
            .ok_or("missing commitment phase")?
            .groups
            .iter()
            .map(|group| group.elements)
            .sum()
    } else {
        0
    };
    Ok(squeeze_bounds(samples, &work))
}

/// Complete squeeze boundaries including the optional sample, both
/// committed dispatches, and unground batches adjacent to positions.
pub fn committed_windows(
    context: JoinContext,
    image: bool,
) -> Result<impl Iterator<Item = (u32, usize)>, Box<dyn Error>> {
    let mut work = WhirSchedule::default();
    work.main_opening(
        context.geometry,
        context.parameters,
        TraceOpening::Committed {
            statics: context.static_geometry,
        },
        image,
    )?;
    Ok(work.pending.into_iter().map(|phase| {
        let fields: usize = phase.groups.iter().map(|group| group.elements).sum();
        (phase.bits, fields)
    }))
}

/// The selected schedule of an auxiliary root, including terminal openings.
pub fn whir_single_duplex_squeezes(schedule: &Schedule) -> Result<WhirSqueezes, Box<dyn Error>> {
    let mut work = WhirSchedule::default();
    work.trace(Section::Public, "auxiliary", schedule)?;
    Ok(squeeze_bounds(schedule.commit_samples(), &work))
}

fn squeeze_bounds(samples: usize, work: &WhirSchedule) -> WhirSqueezes {
    let mut counts = WhirSqueezes {
        commitment: (F128::NUM_BYTES * samples).div_ceil(LANE_RATE_BYTES) as u64,
        opening: 0,
        longest_opening: 0,
        opening_grinds: 0,
    };
    for phase in &work.pending {
        let nonce = usize::from(phase.bits != 0);
        let fields: usize = phase.groups.iter().map(|group| group.elements).sum();
        let blocks = (F128::NUM_BYTES * fields + 8 * nonce).div_ceil(LANE_RATE_BYTES) as u64;
        counts.opening_grinds += nonce as u64;
        counts.opening += blocks;
        counts.longest_opening = counts.longest_opening.max(blocks);
    }
    counts
}

fn append_entry(groups: &mut Vec<Group>, schedule: &Schedule) {
    if schedule.commit_samples() != 0 {
        groups.push(group(Kind::WhirGamma, 1, 0));
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use binary_jolt_transcript::LaneKeccak;
    use jolt_transcript::{protocol_tag, prover_transcript, ScriptedTranscript};

    use super::{BitsGeometry, ParameterSet, Schedule, Section, Source, WhirSchedule};
    use crate::whir::challenge::draw_positions;

    // keep: (e) the audit rejects extra position words and collapsed batching draws
    #[test]
    fn whir_phase_word_count_mismatch_is_rejected() -> Result<(), Box<dyn Error>> {
        let schedule =
            Schedule::public_trace(BitsGeometry { log_rows: 20 }, ParameterSet::default())?;
        let mut audit = WhirSchedule::default();
        audit.body(Section::Public, "trace", &schedule)?;
        let positions = audit
            .pending
            .iter()
            .find(|phase| phase.site == "trace L0 positions")
            .ok_or("missing sampled positions")?;
        let level = schedule.levels().first().ok_or("missing first level")?;
        let mut transcript = ScriptedTranscript::new(prover_transcript::<LaneKeccak>(
            &protocol_tag(b"whir-audit-word-count"),
            &0u64,
        ));
        let _positions = draw_positions(&mut transcript, level)?;
        let honest = transcript
            .draws()
            .iter()
            .map(|draw| (Some(Source::Position), draw.fields));
        positions.check(honest.clone(), positions.bits)?;
        if positions
            .check(honest.chain([(Some(Source::Position), 1)]), positions.bits)
            .is_ok()
        {
            return Err("accepted an extra WHIR position word".into());
        }

        let batch = audit
            .pending
            .iter()
            .find(|phase| phase.site == "trace L1 batch")
            .ok_or("missing following batch")?;
        batch.check([(Some(Source::Scalar), 1); 2].into_iter(), batch.bits)?;
        if batch
            .check([(Some(Source::Scalar), 2)].into_iter(), batch.bits)
            .is_ok()
        {
            return Err("accepted a single draw for lambda and gamma".into());
        }
        Ok(())
    }
}
