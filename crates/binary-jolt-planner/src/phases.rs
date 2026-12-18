//! Challenge phases of a Johnson-regime opening and their exact errors, and the exact bytes
//! and seconds of a schedule.

use std::fmt::{Display, Formatter, Result as FmtResult};

use binary_jolt_verifier::whir::params::{LevelKind, CLOSING_BITS, TERMINAL_CLOSING_BITS};

use crate::bounds::{sample_batching_units, separation_error};
use crate::cost::{nonce_bytes, Seconds, MAX_BITS};
use crate::exact::{bits_for, Bytes, Dyadic};
use crate::levels::{fold_rows, Body, Level};
use crate::prover_time::{commit_ps, grind_ps, level_ps};
use crate::row::{Role, Row};

/// `s`: univariate out-of-domain samples after each later Johnson root.
pub const OOD_SAMPLES: u32 = 2;
/// `s_0`: univariate commit samples after a Johnson level-0 root.
pub const COMMIT_SAMPLES: u32 = 2;
/// Snapshot exponents from which level 0 is Johnson and the commit session samples;
/// smaller snapshots keep one exact level.
pub const SAMPLED_SNAPSHOT_FROM: u32 = 12;
/// A commit-sample phase costs at most `2^-176`, so the canonical commit session's one
/// complete phase stays below `eta'`.
pub const COMMIT_SAMPLE_ERROR_BITS: u64 = 176;
/// Degree of the packing discrepancy in `alpha`.
pub const BRIDGE: u64 = 127;

/// The challenge a phase draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    CommitSamples,
    /// `bridge alpha` (an exact trace level 0).
    Bridge,
    /// `bridge alpha, gamma_0` (a Johnson trace level 0).
    BridgeSampled,
    /// `bridges alpha_B, alpha_I, lambda_S` (a static level 0).
    StaticBridges,
    /// `bridges alpha_out, alpha_in, lambda, gamma_0` (a Johnson snapshot level 0).
    SnapshotBridgesSampled,
    /// `bridges alpha_out, alpha_in` (an exact snapshot level 0).
    SnapshotBridges,
    /// `request batching lambda` (an exact snapshot level 0).
    RequestBatching,
    Ood(usize),
    /// `lambda_i, gamma_i` (a later Johnson level).
    BatchingSampled(usize),
    /// `lambda_i` (a later exact level).
    Batching(usize),
    Fold(usize, usize),
    Positions(usize),
    Closing(usize),
    /// `joint bridges, lambda_S` of a committed-mode opening.
    JointBridges,
    OodJoinRoot,
    CommonEntrancePositions,
    /// `join batching lambda_join, gamma_join`.
    JoinBatchingSampled,
    /// `join batching lambda_join`.
    JoinBatching,
    /// One-based phase position within an exported segment.
    Exported(usize),
}

impl Display for Site {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Site::CommitSamples => write!(f, "commit samples"),
            Site::Bridge => write!(f, "bridge alpha"),
            Site::BridgeSampled => write!(f, "bridge alpha, gamma_0"),
            Site::StaticBridges => write!(f, "bridges alpha_B, alpha_I, lambda_S"),
            Site::SnapshotBridgesSampled => {
                write!(f, "bridges alpha_out, alpha_in, lambda, gamma_0")
            }
            Site::SnapshotBridges => write!(f, "bridges alpha_out, alpha_in"),
            Site::RequestBatching => write!(f, "request batching lambda"),
            Site::Ood(i) => write!(f, "ood L{i}"),
            Site::BatchingSampled(i) => write!(f, "lambda_{i}, gamma_{i}"),
            Site::Batching(i) => write!(f, "lambda_{i}"),
            Site::Fold(i, j) => write!(f, "fold L{i} r{j}"),
            Site::Positions(i) => write!(f, "positions L{i}"),
            Site::Closing(j) => write!(f, "closing r{j}"),
            Site::JointBridges => write!(f, "joint bridges, lambda_S"),
            Site::OodJoinRoot => write!(f, "ood join root"),
            Site::CommonEntrancePositions => write!(f, "common entrance positions"),
            Site::JoinBatchingSampled => {
                write!(f, "join batching lambda_join, gamma_join")
            }
            Site::JoinBatching => write!(f, "join batching lambda_join"),
            Site::Exported(position) => write!(f, "exported phase {position}"),
        }
    }
}

/// One challenge phase: its site, grinding bits and exact error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Phase {
    pub site: Site,
    pub bits: u32,
    pub error: Dyadic,
}

impl Phase {
    pub fn new(site: Site, bits: u32, error: Dyadic) -> Self {
        Self { site, bits, error }
    }

    /// A phase ground to `bits_for(error)`.
    pub fn ground(site: Site, error: Dyadic) -> Self {
        Self {
            site,
            bits: bits_for(&error),
            error,
        }
    }

    /// `error / 2^bits <= 2^-128`.
    pub fn within_target(&self) -> bool {
        self.error.filtered_within_target(self.bits)
    }
}

/// Phases before level `index`'s first fold that depend on this level's list, and the
/// number of samples they answer. Level 0: commit samples (a Johnson level 0 of a
/// prover-made root) and the bridge phase, which also draws `gamma_0`. Later
/// levels: the OOD separation phase (Johnson only) and the batching phase. `previous_q` is
/// the previous level's query count. Sample phases are never ground.
#[expect(clippy::expect_used, reason = "a later level has a previous level")]
pub fn entry_phases(
    level: &Level,
    index: usize,
    previous_q: Option<u64>,
    role: Role,
    mu: u32,
) -> (Vec<Phase>, u32) {
    let ell = level.entry_list();
    let mut out = Vec::new();
    if index == 0 {
        if role == Role::Static {
            assert_eq!(level.kind, LevelKind::Static0);
            // The trusted static word is a codeword and folds with b = 0. Face
            // batching shares the bridge phase: a false face claim costs 127 + 1.
            out.push(Phase::ground(
                Site::StaticBridges,
                Dyadic::units(BRIDGE + 1),
            ));
            return (out, 0);
        }
        let samples = if level.kind == LevelKind::Johnson {
            COMMIT_SAMPLES
        } else {
            0
        };
        if samples > 0 {
            out.push(Phase::new(
                Site::CommitSamples,
                0,
                separation_error(ell, mu, samples),
            ));
        }
        let (units, site) = match (role, level.kind) {
            // Trace bridge: the candidate p* that matches both commit samples fails through
            // alpha (degree 127); every other candidate through gamma_0.
            (Role::Trace, LevelKind::Johnson) => (
                sample_batching_units(BRIDGE, u64::from(samples), ell),
                Site::BridgeSampled,
            ),
            (Role::Trace, _) => (BRIDGE, Site::Bridge),
            // Snapshot bridges: request batching shares the phase, so p* costs 127 + 1.
            (_, LevelKind::Johnson) => (
                sample_batching_units(BRIDGE + 1, u64::from(samples), ell),
                Site::SnapshotBridgesSampled,
            ),
            _ => {
                // Exact snapshot level 0: the bridges keep their 7-bit phase, and
                // request batching is a separate zero-bit phase of error 1/q.
                out.push(Phase::ground(Site::SnapshotBridges, Dyadic::units(BRIDGE)));
                out.push(Phase::new(Site::RequestBatching, 0, Dyadic::units(1u32)));
                return (out, samples);
            }
        };
        out.push(Phase::ground(site, Dyadic::units(units)));
        return (out, samples);
    }
    let samples = if level.kind == LevelKind::Johnson {
        OOD_SAMPLES
    } else {
        0
    };
    if samples > 0 {
        out.push(Phase::new(
            Site::Ood(index),
            0,
            separation_error(ell, level.k + level.c, samples),
        ));
    }
    let nu = previous_q.expect("a later level has a previous level");
    let phase = if level.kind == LevelKind::Johnson {
        Phase::ground(
            Site::BatchingSampled(index),
            Dyadic::units(sample_batching_units(nu, u64::from(samples), ell)),
        )
    } else {
        Phase::ground(Site::Batching(index), Dyadic::units(nu.max(1)))
    };
    out.push(phase);
    (out, samples)
}

/// Grinding seconds and opening bytes of entry phases, or `None` when a site exceeds
/// `MAX_BITS` or a sample phase would need grinding. Level-0 samples belong to the
/// commitment and are not opening bytes.
pub fn entry_cost(phases: &[Phase], samples: u32, index: usize) -> Option<(Seconds, Bytes)> {
    let unit = Dyadic::units(1u32);
    if phases
        .iter()
        .any(|p| p.bits > MAX_BITS || (p.bits == 0 && p.error > unit))
    {
        return None;
    }
    let seconds = phases.iter().map(|p| Seconds::grinding(p.bits)).sum();
    let answers = if index > 0 {
        16 * u64::from(samples)
    } else {
        0
    };
    let bytes = phases.iter().map(|p| nonce_bytes(p.bits)).sum::<Bytes>() + Bytes::whole(answers);
    Some((seconds, bytes))
}

/// Grinding bits of the closing sites of a final message with `res` variables.
pub fn closing_bits(res: u32) -> Vec<u32> {
    let mut bits = vec![CLOSING_BITS; res as usize - 1];
    bits.push(TERMINAL_CLOSING_BITS);
    bits
}

/// The closing sites and the bytes and seconds of an opening that do not depend on its
/// level choices: roots, round polynomials, final message, count words and closing.
#[expect(clippy::expect_used, reason = "a geometry has a level")]
pub fn fixed_part(mu: u32, geometry: &[(u32, u32, u32)]) -> (Vec<u32>, Seconds, Bytes) {
    let res = geometry.last().expect("a schedule has a level").1;
    let levels = geometry.len() as u64;
    let closing = closing_bits(res);
    let seconds = closing.iter().map(|&g| Seconds::grinding(g)).sum();
    let size = 32 * u64::from(mu) + 32 * (levels - 1) + 16 * (1_u64 << res) + 8 * levels;
    let bytes = Bytes::whole(size) + closing.iter().map(|&g| nonce_bytes(g)).sum::<Bytes>();
    (closing, seconds, bytes)
}

/// Exact totals of a full schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evaluation {
    pub seconds: Seconds,
    pub bytes: Bytes,
    /// Modelled prover picoseconds (`prover_time`).
    pub ps: u128,
    pub closing: Vec<u32>,
    pub commit_sample_bytes: u64,
}

/// Modelled prover picoseconds of one level of a schedule: its work, its grinding at the
/// bench's thread count, its entry phases' grinding and a Johnson trace level 0's commit
/// samples.
pub fn body_ps(body: &Body, index: usize, entry: &[Phase], role: Role, mu: u32) -> u128 {
    let v = &body.level;
    let mut ps = level_ps(v, v.q, index == 0)
        + v.gf
            .iter()
            .chain([&v.gq])
            .map(|&g| grind_ps(g))
            .sum::<u128>()
        + entry.iter().map(|p| grind_ps(p.bits)).sum::<u128>();
    if index == 0 && role != Role::Static {
        ps += commit_ps(v.kind, mu, COMMIT_SAMPLES);
    }
    ps
}

/// Exact opening bytes, seconds, modelled picoseconds and closing sites of a full
/// schedule, or `None` when an entry phase is infeasible.
pub fn evaluate(mu: u32, levels: &[&Body], role: Role) -> Option<Evaluation> {
    let geometry: Vec<_> = levels
        .iter()
        .map(|v| (v.level.k, v.level.c, v.level.d))
        .collect();
    let (closing, mut seconds, mut bytes) = fixed_part(mu, &geometry);
    let mut ps: u128 = closing.iter().map(|&g| grind_ps(g)).sum();
    let mut samples0 = 0;
    for (i, v) in levels.iter().enumerate() {
        let previous_q = i.checked_sub(1).map(|p| levels[p].level.q);
        let (entry, samples) = entry_phases(&v.level, i, previous_q, role, mu);
        let (es, eb) = entry_cost(&entry, samples, i)?;
        seconds += es + v.seconds;
        bytes += eb + v.bytes;
        ps += body_ps(v, i, &entry, role, mu);
        if i == 0 {
            samples0 = samples;
        }
    }
    Some(Evaluation {
        seconds,
        bytes,
        ps,
        closing,
        commit_sample_bytes: 16 * u64::from(samples0),
    })
}

/// `(error, bits)` of each fold round of a recorded level, from its recorded witnesses,
/// or `None` when they do not reproduce its recorded fold bits.
pub fn fold_phase_errors(level: &Level) -> Option<Vec<(Dyadic, u32)>> {
    let witnesses = (level.kind == LevelKind::Johnson).then_some(level.mca.as_slice());
    let rows = fold_rows(level.k, level.c, level.d, level.a0, level.kind, witnesses)?;
    let bits: Vec<u32> = rows.iter().map(|r| r.bits).collect();
    (bits == level.gf).then(|| rows.into_iter().map(|r| (r.error, r.bits)).collect())
}

/// The positions phase error `(agree / n)^Q` of a sampled level at `q` queries.
#[expect(
    clippy::expect_used,
    reason = "Level::well_formed, checked when a manifest is parsed and again by verify_level, admits only sampled Johnson and Static0 levels"
)]
pub fn positions_error(level: &Level, q: u64) -> Dyadic {
    if level.all {
        return Dyadic::zero();
    }
    let agree = level
        .far_agreement()
        .expect("a sampled level has a far agreement");
    Dyadic::new(agree.into(), u64::from(level.d)).pow(q)
}

impl Row {
    /// Phases of levels `start..stop` without level 0's entry: batching (and the OOD
    /// phase of each next level, which precedes this level's positions), folds and
    /// positions. The last level's OOD and positions are included only when
    /// `sampled_last` is true.
    #[expect(
        clippy::expect_used,
        reason = "rebuilt levels reproduce their fold bits"
    )]
    pub(crate) fn level_phases(&self, start: usize, stop: usize, sampled_last: bool) -> Vec<Phase> {
        let (role, mu) = (self.role(), self.mu());
        let entry = |i: usize| {
            entry_phases(
                &self.levels[i].level,
                i,
                Some(self.levels[i - 1].level.q),
                role,
                mu,
            )
            .0
        };
        let mut ph = Vec::new();
        for i in start..stop {
            let v = &self.levels[i].level;
            if i > 0 {
                ph.extend(
                    entry(i)
                        .into_iter()
                        .filter(|p| !matches!(p.site, Site::Ood(_))),
                );
            }
            let folds = fold_phase_errors(v).expect("rebuilt levels reproduce their fold bits");
            ph.extend(
                folds
                    .into_iter()
                    .enumerate()
                    .map(|(j, (error, bits))| Phase::new(Site::Fold(i, j), bits, error)),
            );
            if i + 1 < stop || sampled_last {
                if i + 1 < self.levels.len() {
                    ph.extend(
                        entry(i + 1)
                            .into_iter()
                            .filter(|p| matches!(p.site, Site::Ood(_))),
                    );
                }
                if !v.all {
                    ph.push(Phase::new(
                        Site::Positions(i),
                        v.gq,
                        positions_error(v, v.q),
                    ));
                }
            }
        }
        ph
    }

    /// Every challenge phase of the opening in transcript order. A nonce and its check
    /// belong to the phase they protect, so there are no seed phases.
    /// Commit samples are commit phases ([`Row::commit_phases`]). `joint` gives the trace
    /// side of the two-recursion committed opening: one joint phase draws the trace
    /// bridge, the static bridges and `lambda_S`; its error is the larger side's.
    pub(crate) fn opening_phases(&self, joint: bool) -> Vec<Phase> {
        let (entry, _) = entry_phases(&self.levels[0].level, 0, None, self.role(), self.mu());
        let mut ph = Vec::new();
        for p in entry {
            if p.site == Site::CommitSamples {
                continue;
            }
            if joint {
                assert!(self.role() == Role::Trace && p.error >= Dyadic::units(BRIDGE));
                // With only bytecode the static side costs BRIDGE, already
                // dominated by this source's trace-bridge price. With both faces
                // lambda_S adds one. The selected g_J covers either.
                let joint = Phase::ground(
                    Site::JointBridges,
                    p.error.clone().max(Dyadic::units(BRIDGE + 1)),
                );
                assert!(p.error.filtered_within_target(joint.bits));
                ph.push(joint);
            } else {
                ph.push(p);
            }
        }
        ph.extend(self.level_phases(0, self.levels.len(), true));
        ph.extend(
            self.closing_g
                .iter()
                .enumerate()
                .map(|(j, &bits)| Phase::new(Site::Closing(j), bits, Dyadic::units(2u32))),
        );
        if joint {
            Self::remove_terminal(&mut ph);
        }
        ph
    }

    pub(crate) fn remove_terminal(phases: &mut [Phase]) {
        if let Some(last) = phases.last_mut() {
            assert!(matches!(last.site, Site::Closing(_)));
            last.bits = CLOSING_BITS;
        }
    }

    pub(crate) fn commit_phases(&self) -> Vec<Phase> {
        let (entry, _) = entry_phases(&self.levels[0].level, 0, None, self.role(), self.mu());
        entry
            .into_iter()
            .filter(|p| p.site == Site::CommitSamples)
            .collect()
    }

    /// The static opening after the joint phase.
    pub(crate) fn static_body_phases(&self) -> Vec<Phase> {
        let mut ph = self.opening_phases(false);
        let head = ph.remove(0);
        assert!(
            head == Phase::new(Site::StaticBridges, 7, Dyadic::units(BRIDGE + 1)),
            "a static opening starts with its 7-bit bridge phase"
        );
        ph
    }

    /// Opening bytes without nonces: rounds, roots, final message, queries, OOD answers.
    #[expect(clippy::expect_used, reason = "a row's bytes include its nonces")]
    pub(crate) fn structure_bytes(&self) -> Bytes {
        let nonces: Bytes = self
            .opening_phases(false)
            .iter()
            .map(|p| nonce_bytes(p.bits))
            .sum();
        self.bytes
            .checked_sub(nonces)
            .expect("nonces are part of the bytes")
    }
}
