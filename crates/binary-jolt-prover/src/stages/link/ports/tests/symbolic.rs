//! CPU-parity tests for device-only symbolic port lowering (`PortWitness::family_symbolic`).

use super::*;
use crate::stages::hosted::device::{SymbolicPortFactor, SymbolicPortSpec, SymbolicPortTable};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family as StraddleKind;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::link::RecordProductNode;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor};
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, family_members, parameter_groups, straddle_family, Pointer,
};
use binary_jolt_verifier::stages::router::cycles::straddle::StraddleDraws;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::ProveRounds;
use std::collections::BTreeSet;

fn pointer_value(record: Option<&PortRecord>, pointer: Pointer) -> usize {
    let Some(record) = record else { return 0 };
    match pointer {
        Pointer::Cycle => record.cycle,
        Pointer::Base(port) => record.bases.get(port).copied().unwrap_or(0),
    }
}

fn eval_table_bool(
    table: &SymbolicPortTable,
    records: &[PortRecord],
    live: usize,
    lift: &BitLinearMap<F128>,
    pushed: &dyn Fn(usize, PortView, usize) -> F128,
    lane: usize,
    g: usize,
) -> F128 {
    let width = table.local_lanes();
    let local_lane = (lane >> table.lane_start) & (width - 1);
    match &table.factor {
        SymbolicPortFactor::ConstOne => F128::one(),
        SymbolicPortFactor::ConstLane { values } => values[local_lane],
        SymbolicPortFactor::SplitEq {
            record_point,
            lane_weights,
        } => {
            let half = record_point.len() / 2;
            let lo = eq_index(&record_point[..half], g & ((1 << half) - 1)).unwrap();
            let hi = eq_index(&record_point[half..], g >> half).unwrap();
            let lw = lane_weights.as_ref().map_or(F128::one(), |w| w[local_lane]);
            lo * hi * lw
        }
        SymbolicPortFactor::JointTile { record_point, live } => {
            if g < *live {
                eq_index(record_point, g).unwrap()
            } else {
                F128::zero()
            }
        }
        SymbolicPortFactor::TraceWeight {
            weight,
            r_bit,
            records,
        } => weight.evaluate(&lane_point(*records, g), r_bit).unwrap(),
        SymbolicPortFactor::Tile { live: tl, .. } => F128::from_raw(u128::from(g < *tl)),
        SymbolicPortFactor::Pushed { port, view } => pushed(
            *port,
            *view,
            (g << table.slots) + (local_lane << table.lane_start),
        ),
        SymbolicPortFactor::DictPtr {
            pointer,
            shift,
            mask,
            dict,
            ..
        } => {
            let d = if g < live {
                (pointer_value(records.get(g), *pointer) >> *shift) & *mask
            } else {
                0
            };
            dict[d * width + local_lane]
        }
        SymbolicPortFactor::MultiPtr {
            pointer, chunks, ..
        } => {
            let ptr = if g < live {
                pointer_value(records.get(g), *pointer)
            } else {
                0
            };
            chunks.iter().fold(F128::zero(), |acc, c| {
                acc + c.dict[((ptr >> c.shift) & c.mask) * width + local_lane]
            })
        }
        SymbolicPortFactor::Flag { flavour } => {
            let hit = g < live && records.get(g).and_then(|r| r.flavour) == Some(*flavour);
            F128::from_raw(u128::from(hit))
        }
        SymbolicPortFactor::Word { form } => {
            let ml = local_lane << table.lane_start;
            if g >= live || ml >= form.words {
                return F128::zero();
            }
            let word = records
                .get(g)
                .and_then(|r| r.words.iter().find(|(s, _)| *s == form.source))
                .and_then(|(_, w)| w.get(form.first + ml))
                .copied()
                .unwrap_or(0);
            if word == 0 {
                F128::zero()
            } else {
                lift.evaluate(word)
            }
        }
    }
}

/// Evaluates `Tile`'s 3-piece recurrence `(L_k, b_k)` at record point `r_rec`.
fn eval_tile_recurrence(tile_live: usize, r_rec: &[F128]) -> F128 {
    if tile_live == 0 {
        return F128::zero();
    }
    let (mut len, mut boundary) = (tile_live, F128::one());
    for &c in r_rec {
        if len & 1 == 1 {
            len = len / 2 + 1;
            boundary *= F128::one() + c;
        } else {
            len /= 2;
            boundary = F128::one() + c * (F128::one() + boundary);
        }
    }
    assert_eq!(len, 1);
    boundary
}

fn fold_dict(dict: &[F128], radix: usize, width: usize, lane_eq: &[F128]) -> Vec<F128> {
    (0..radix)
        .map(|d| {
            lane_eq
                .iter()
                .zip(&dict[d * width..(d + 1) * width])
                .fold(F128::zero(), |acc, (&w, &v)| acc + w * v)
        })
        .collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper evaluates symbolic MLE against CPU"
)]
fn eval_table_mle(
    table: &SymbolicPortTable,
    records: &[PortRecord],
    live: usize,
    m: usize,
    lift: &BitLinearMap<F128>,
    pushed: &dyn Fn(usize, PortView, usize) -> F128,
    r_lane: &[F128],
    r_rec: &[F128],
) -> F128 {
    let lane_eq = equality_table(&r_lane[table.lane_start..table.lane_end]).unwrap();
    let rec_eq = equality_table(r_rec).unwrap();
    let calls = 1usize << m;
    let width = table.local_lanes();
    match &table.factor {
        SymbolicPortFactor::ConstOne => F128::one(),
        SymbolicPortFactor::ConstLane { values } => lane_eq
            .iter()
            .zip(values)
            .fold(F128::zero(), |acc, (&w, &v)| acc + w * v),
        SymbolicPortFactor::SplitEq {
            record_point,
            lane_weights,
        } => {
            let half = record_point.len() / 2;
            let lo = eq(&record_point[..half], &r_rec[..half]).unwrap();
            let hi = eq(&record_point[half..], &r_rec[half..]).unwrap();
            let lw = lane_weights.as_ref().map_or(F128::one(), |w| {
                lane_eq
                    .iter()
                    .zip(w)
                    .fold(F128::zero(), |acc, (&e, &v)| acc + e * v)
            });
            lo * hi * lw
        }
        SymbolicPortFactor::JointTile { record_point, live } => (0..*live)
            .map(|g| eq_index(record_point, g).unwrap() * rec_eq[g])
            .sum(),
        SymbolicPortFactor::TraceWeight { weight, r_bit, .. } => {
            weight.evaluate(r_rec, r_bit).unwrap()
        }
        SymbolicPortFactor::Tile { live: tl, .. } => eval_tile_recurrence(*tl, r_rec),
        SymbolicPortFactor::Pushed { port, view } => (0..calls).fold(F128::zero(), |acc, g| {
            let row_sum = lane_eq
                .iter()
                .enumerate()
                .fold(F128::zero(), |s, (l, &wl)| {
                    s + wl * pushed(*port, *view, (g << table.slots) + (l << table.lane_start))
                });
            acc + rec_eq[g] * row_sum
        }),
        SymbolicPortFactor::DictPtr {
            pointer,
            shift,
            mask,
            radix,
            dict,
            ..
        } => {
            let fd = fold_dict(dict, *radix, width, &lane_eq);
            if live == 0 {
                return fd[0];
            }
            (0..calls).fold(F128::zero(), |acc, g| {
                let d = if g < live {
                    (pointer_value(records.get(g), *pointer) >> *shift) & *mask
                } else {
                    0
                };
                acc + rec_eq[g] * fd[d]
            })
        }
        SymbolicPortFactor::MultiPtr {
            pointer, chunks, ..
        } => {
            let fds: Vec<Vec<F128>> = chunks
                .iter()
                .map(|c| fold_dict(&c.dict, c.radix, width, &lane_eq))
                .collect();
            let tail: F128 = fds.iter().map(|c| c[0]).sum();
            if live == 0 {
                return tail;
            }
            (0..calls).fold(F128::zero(), |acc, g| {
                let v = if g < live {
                    let ptr = pointer_value(records.get(g), *pointer);
                    chunks
                        .iter()
                        .zip(&fds)
                        .fold(F128::zero(), |s, (c, fd)| s + fd[(ptr >> c.shift) & c.mask])
                } else {
                    tail
                };
                acc + rec_eq[g] * v
            })
        }
        SymbolicPortFactor::Flag { flavour } => (0..live).fold(F128::zero(), |acc, g| {
            if records.get(g).and_then(|r| r.flavour) == Some(*flavour) {
                acc + rec_eq[g]
            } else {
                acc
            }
        }),
        SymbolicPortFactor::Word { form } => (0..live).fold(F128::zero(), |acc, g| {
            let Some(words) = records
                .get(g)
                .and_then(|r| r.words.iter().find(|(s, _)| *s == form.source))
                .map(|(_, w)| &w[..])
            else {
                return acc;
            };
            let ls = lane_eq
                .iter()
                .enumerate()
                .fold(F128::zero(), |s, (l, &wl)| {
                    let ml = l << table.lane_start;
                    if ml < form.words {
                        let w = words.get(form.first + ml).copied().unwrap_or(0);
                        if w != 0 {
                            return s + wl * lift.evaluate(w);
                        }
                    }
                    s
                });
            acc + rec_eq[g] * ls
        }),
    }
}

fn eval_dag(nodes: &[RecordProductNode], terms: &[(F128, usize)], table_vals: &[F128]) -> F128 {
    let mut vals = vec![F128::zero(); nodes.len()];
    for (i, node) in nodes.iter().enumerate() {
        vals[i] = match node {
            RecordProductNode::Column(col) => table_vals[*col],
            RecordProductNode::Product2(a, b) => vals[*a] * vals[*b],
            RecordProductNode::Product(inp) => inp.iter().fold(F128::one(), |a, &k| a * vals[k]),
            RecordProductNode::Sum(inp) => inp.iter().fold(F128::zero(), |a, &k| a + vals[k]),
        };
    }
    terms
        .iter()
        .fold(F128::zero(), |acc, &(c, n)| acc + c * vals[n])
}

fn factor_tag(factor: &SymbolicPortFactor) -> &'static str {
    match factor {
        SymbolicPortFactor::ConstOne => "ConstOne",
        SymbolicPortFactor::ConstLane { .. } => "ConstLane",
        SymbolicPortFactor::SplitEq { .. } => "SplitEq",
        SymbolicPortFactor::JointTile { .. } => "JointTile",
        SymbolicPortFactor::TraceWeight { .. } => "TraceWeight",
        SymbolicPortFactor::Tile { .. } => "Tile",
        SymbolicPortFactor::Pushed { .. } => "Pushed",
        SymbolicPortFactor::DictPtr { .. } => "DictPtr",
        SymbolicPortFactor::MultiPtr { .. } => "MultiPtr",
        SymbolicPortFactor::Flag { .. } => "Flag",
        SymbolicPortFactor::Word { .. } => "Word",
    }
}

fn assert_symbolic_matches_cpu(
    family: &PortFamily,
    draws: &Draws,
    members: &[PortMember],
    records: &[PortRecord],
    live: usize,
    pushed: &(dyn Fn(usize, PortView, usize) -> F128 + Sync),
    seen_tags: &mut BTreeSet<&'static str>,
) -> SymbolicFamilyTables {
    let refs: Vec<&PortMember> = members.iter().collect();
    let witness = draws.witness(family, records, pushed);
    let cpu_family = witness.family(&refs).unwrap();
    let sym = witness.family_symbolic(&refs, live).unwrap();
    let bit_weights: [F128; 64] = equality_table(&draws.points.r_bit)
        .unwrap()
        .try_into()
        .unwrap();
    let lift = BitLinearMap::new(&bit_weights);

    assert_eq!(
        sym.opened.keys().collect::<Vec<_>>(),
        cpu_family.opened.keys().collect::<Vec<_>>()
    );
    for table in sym.family.tables() {
        let _ = seen_tags.insert(factor_tag(&table.factor));
    }

    let (lanes, m) = (family.lane_bits(), family.records);
    let calls = 1usize << m;
    let cpu_tables: Vec<_> = members.iter().map(|m| witness.tables(m).unwrap()).collect();
    for (mi, member) in members.iter().enumerate() {
        let spec: SymbolicPortSpec<'_> = sym.family.member_spec(mi).unwrap();
        assert_eq!(spec.terms.len(), member.check().terms().len());
        let slots = member.check().geometry().slots();
        let offset = lanes - slots;
        assert_eq!(spec.offset, offset);
        for g in 0..calls {
            for local_lane in 0..(1usize << slots) {
                let fam_lane = local_lane << offset;
                let row = (g << slots) + local_lane;
                let sym_all: Vec<F128> = spec
                    .tables
                    .iter()
                    .map(|t| eval_table_bool(t, records, live, &lift, pushed, fam_lane, g))
                    .collect();
                let cpu_cols: Vec<F128> = spec
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(ci, &ti)| {
                        let v = cpu_tables[mi][ci][row];
                        assert_eq!(
                            sym_all[ti], v,
                            "bool mismatch m={mi} c={ci} l={fam_lane} g={g}"
                        );
                        v
                    })
                    .collect();
                assert_eq!(
                    eval_dag(spec.nodes, spec.terms, &sym_all),
                    member.check().evaluate(&cpu_cols).unwrap(),
                    "bool DAG mismatch m={mi} l={fam_lane} g={g}"
                );
            }
        }
    }

    let mut rng = random_fields(0x5a17_c0de ^ ((live as u128) << 16) ^ (m as u128));
    for trial in 0..2 {
        let r_lane: Vec<F128> = rng.by_ref().take(lanes).collect();
        let r_rec: Vec<F128> = rng.by_ref().take(m).collect();
        let point: Vec<F128> = r_lane.iter().chain(&r_rec).copied().collect();
        let mut cpu_run = witness.family(&refs).unwrap();
        let mut claims: Vec<F128> = cpu_run
            .provers
            .iter()
            .map(|p| p.kernel.initial_sum().unwrap())
            .collect();
        for (step, &ch) in point.iter().enumerate() {
            for (mi, prover) in cpu_run.provers.iter_mut().enumerate() {
                let offset = point.len() - prover.num_rounds();
                let Some(round) = step.checked_sub(offset) else {
                    continue;
                };
                let bind = round.checked_sub(1).map(|r| point[offset + r]);
                claims[mi] = prover
                    .prove_round(bind, round, claims[mi])
                    .unwrap()
                    .evaluate(ch);
            }
        }
        for prover in &mut cpu_run.provers {
            if let Some(&last) = point.last() {
                if prover.num_rounds() > 0 {
                    prover.finish_rounds(last).unwrap();
                }
            }
        }
        let sym_mle: Vec<F128> = sym
            .family
            .tables()
            .iter()
            .map(|t| eval_table_mle(t, records, live, m, &lift, pushed, &r_lane, &r_rec))
            .collect();
        for (&func, &sym_idx) in &sym.opened {
            let cpu_ep = cpu_run.provers[0]
                .table_endpoint(cpu_run.opened[&func])
                .unwrap();
            assert_eq!(
                sym_mle[sym_idx], cpu_ep,
                "opened mismatch {func:?} trial {trial}"
            );
        }
        for (mi, &cpu_claim) in claims.iter().enumerate() {
            let spec = sym.family.member_spec(mi).unwrap();
            assert_eq!(
                eval_dag(spec.nodes, spec.terms, &sym_mle),
                cpu_claim,
                "random-point DAG mismatch m={mi} trial {trial} live={live}"
            );
        }
    }
    sym
}

fn keccak_short(records_log: usize, live: usize) -> (PortFamily, Vec<PortRecord>) {
    let calls: Vec<PortCall> = KeccakPartition::Short
        .flavours()
        .into_iter()
        .map(PortCall::Keccak)
        .collect();
    let lowering = FamilyLowering::new(&calls).unwrap();
    let cycle = PointerLayout::new(6).unwrap();
    let base = PointerLayout::affine(12, 2).unwrap();
    let bases = vec![base.clone(), base.clone(), base];
    let segs = segments(&[WordSource::Increment(2)], &cycle, &bases);
    let ram = Layout::new(1, 12, 0x7fff_8000).unwrap();
    let family = PortFamily::new(
        lowering,
        records_log,
        Selector::Flags,
        cycle,
        bases,
        ram,
        segs,
    )
    .unwrap();
    let records = (0..live)
        .map(|g| PortRecord {
            flavour: Some(g % 2),
            cycle: 5 + 3 * g,
            bases: vec![10 + 4 * g, 30 + 4 * g, 50 + 4 * g],
            words: vec![(
                WordSource::Increment(2),
                (0..4).map(|l| output(g, l)).collect(),
            )],
        })
        .collect();
    (family, records)
}

fn bigint_family(invmod: bool, records_log: usize, live: usize) -> (PortFamily, Vec<PortRecord>) {
    let call = PortCall::Bigint(BigintFlavour::from_slot(0, invmod).unwrap());
    let (ports, writer) = if invmod { (2, 1) } else { (3, 2) };
    let lowering = FamilyLowering::new(&[call]).unwrap();
    let cycle = PointerLayout::new(6).unwrap();
    let base = PointerLayout::affine(12, 2).unwrap();
    let bases = vec![base; ports];
    let mut segs = segments(&[WordSource::Increment(writer)], &cycle, &bases);
    segs.flags = None;
    let ram = Layout::new(1, 12, 0x7fff_8000).unwrap();
    let tiles = TileTable::one_class(0, live as u32, records_log).unwrap();
    let family = PortFamily::new(
        lowering,
        records_log,
        Selector::Tiles(tiles),
        cycle,
        bases,
        ram,
        segs,
    )
    .unwrap();
    let records = (0..live)
        .map(|g| PortRecord {
            flavour: Some(0),
            cycle: 3 + 7 * g,
            bases: (0..ports).map(|p| 16 * p + 4 * g + 5).collect(),
            words: vec![(
                WordSource::Increment(writer),
                (0..4).map(|l| output(g, l)).collect(),
            )],
        })
        .collect();
    (family, records)
}

fn straddle_fixture(
    kind: StraddleKind,
    records_log: usize,
    live: usize,
) -> (PortFamily, Vec<PortRecord>) {
    let cycle = PointerLayout::affine(10, 2).unwrap();
    let base = PointerLayout::affine(12, 2).unwrap();
    let ram = Layout::new(1, 12, 0).unwrap();
    let tiles = TileTable::scalar_fixture(kind, live as u32, 1 << records_log);
    let family = straddle_family(kind, records_log, cycle, base, &ram, tiles).unwrap();
    let records = (0..live)
        .map(|g| {
            let old = [before(15 + g), 0xfedc_ba98_7654_3210 ^ (g as u64)];
            straddle_record(
                kind,
                g % kind.pairs().len(),
                9 + 5 * g,
                20 + 2 * g,
                old,
                output(g, 0),
            )
        })
        .collect();
    (family, records)
}

fn straddle_draws(family: &PortFamily, kind: StraddleKind, seed: u128) -> (Draws, Vec<PortMember>) {
    let mut draws = Draws::new(family, seed);
    let mut rng = random_fields(seed ^ 0xbeef);
    let bits = StraddleKind::ALL.map(|k| (k == kind).then_some(family.records));
    let mut t = recorded_fixture(&[seed as u8; 32]);
    let router = StraddleDraws::draw(bits, &mut t).unwrap();
    let mut points = router.points(rng.by_ref().take(family.cycle.bits()).collect());
    if matches!(&family.selector, Selector::Tiles(tiles) if tiles.live() > 0) {
        let bits = draws.points.r_bit.as_slice().try_into().unwrap();
        let tensor = OmegaTensor::word_window(0, vec![], bits).unwrap();
        points.trace[kind as usize] = Some(Omega::tensors(vec![tensor]).unwrap());
    }
    draws.points.straddle = Some(points);
    let fields = RamPortFields {
        virtual_readers: 1,
        read_writers: usize::from(family.lowering.writes()),
        value_writers: usize::from(family.lowering.writes()),
    };
    let plan = PhaseTable::for_phases([parameter_groups([family], fields)]).unwrap();
    let mut vectors = VectorProver::for_statement(plan.planned_phases());
    let p = &draw_parameters([family], fields, &mut t, &mut vectors).unwrap()[0];
    draws.tau = p.tau.clone();
    draws.mirror = p.mirror.clone();
    draws.mu = p.mu;
    let reads = draws.reads(family);
    let members = family_members(family, &reads, p, draws.virtual_fold, fields).unwrap();
    (draws, members)
}

// keep: (c) symbolic DAG matches CPU expansion at every Boolean and random field point across all port families and occupancies
#[test]
fn symbolic_matches_cpu_across_all_port_families_and_occupancies() {
    let mut seen = BTreeSet::new();
    let mut saw_radix_64 = false;
    for live in [0usize, 1, 3, 4] {
        let (mut sponge, mut recs, _) = keccak();
        sponge.records = 2;
        recs.truncate(live);
        let draws = Draws::new(&sponge, 0x100 + live as u128);
        let push = |port: usize, view: PortView, row: usize| {
            F128::from_raw(if view == PortView::In { 1 } else { 7 }) * draws.pushed(port, row)
        };
        let _ = assert_symbolic_matches_cpu(
            &sponge,
            &draws,
            &draws.members(&sponge),
            &recs,
            live,
            &push,
            &mut seen,
        );

        let (short, recs) = keccak_short(2, live);
        let draws = Draws::new(&short, 0x200 + live as u128);
        let push = |port: usize, view: PortView, row: usize| {
            F128::from_raw(if view == PortView::In { 1 } else { 5 }) * draws.pushed(port, row)
        };
        let sym = assert_symbolic_matches_cpu(
            &short,
            &draws,
            &draws.members(&short),
            &recs,
            live,
            &push,
            &mut seen,
        );
        saw_radix_64 |= sym
            .family
            .tables()
            .iter()
            .any(|t| matches!(t.factor, SymbolicPortFactor::DictPtr { radix: 64, .. }));

        for (invmod, seed) in [(false, 0x300u128), (true, 0x400u128)] {
            let (fam, recs) = bigint_family(invmod, 2, live);
            let draws = Draws::new(&fam, seed + live as u128);
            let push = |port: usize, view: PortView, row: usize| {
                F128::from_raw(if view == PortView::In { 1 } else { 3 }) * draws.pushed(port, row)
            };
            let sym = assert_symbolic_matches_cpu(
                &fam,
                &draws,
                &draws.members(&fam),
                &recs,
                live,
                &push,
                &mut seen,
            );
            let pushed_count = sym
                .family
                .tables()
                .iter()
                .filter(|t| matches!(t.factor, SymbolicPortFactor::Pushed { .. }))
                .count();
            assert_eq!(pushed_count, if invmod { 3 } else { 4 });
        }

        for (kind, seed) in [
            (StraddleKind::StraddleLoad, 0x500u128),
            (StraddleKind::StraddleStore, 0x600u128),
        ] {
            let (fam, recs) = straddle_fixture(kind, 2, live);
            let (draws, members) = straddle_draws(&fam, kind, seed + live as u128);
            let push = |port: usize, _: PortView, row: usize| draws.pushed(port, row);
            let _ =
                assert_symbolic_matches_cpu(&fam, &draws, &members, &recs, live, &push, &mut seen);
        }
    }
    assert!(
        saw_radix_64,
        "expected 6-bit chunk radix=64 DictPtr coverage"
    );
    for required in [
        "ConstLane",
        "SplitEq",
        "Tile",
        "JointTile",
        "TraceWeight",
        "Pushed",
        "DictPtr",
        "MultiPtr",
        "Flag",
        "Word",
    ] {
        assert!(seen.contains(required), "missing factor class {required}");
    }
}

// keep: (c) symbolic lowering handles m=0, ConstOne, zero-chunk pointer rows, and challenge-independent ungrouped terms
#[test]
fn symbolic_covers_m_zero_const_one_and_zero_chunk_pointer_rows() {
    let mut seen = BTreeSet::new();
    for live in [0usize, 1] {
        let (fam, recs) = bigint_family(false, 0, live);
        let draws = Draws::new(&fam, 0x700 + live as u128);
        let push = |port: usize, view: PortView, row: usize| {
            F128::from_raw(if view == PortView::In { 1 } else { 9 }) * draws.pushed(port, row)
        };
        let sym = assert_symbolic_matches_cpu(
            &fam,
            &draws,
            &draws.members(&fam),
            &recs,
            live,
            &push,
            &mut seen,
        );
        assert!(sym.family.tables().iter().all(|t| !t.records));

        let (fam, recs) = straddle_fixture(StraddleKind::StraddleLoad, 0, live);
        let (draws, members) =
            straddle_draws(&fam, StraddleKind::StraddleLoad, 0x800 + live as u128);
        let push = |port: usize, _: PortView, row: usize| draws.pushed(port, row);
        let sym =
            assert_symbolic_matches_cpu(&fam, &draws, &members, &recs, live, &push, &mut seen);
        assert!(sym.family.tables().iter().all(|t| !t.records));
    }
    assert!(seen.contains("ConstOne"), "m=0 Equality must emit ConstOne");

    // Zeroing mirror coefficients forces Mirror pointer reads to touch 0 active chunks (ConstLane).
    // Zeroing eta confirms zero/colliding term coefficients remain ungrouped.
    let (fam, recs) = bigint_family(false, 2, 3);
    let mut draws = Draws::new(&fam, 0x900);
    for (base_mirrors, base) in draws.mirror.iter_mut().zip(&fam.bases) {
        *base_mirrors =
            MirrorCoefficients::split(base, &vec![F128::zero(); MirrorCoefficients::draws(base)])
                .unwrap();
    }
    draws.eta.fill(F128::zero());
    let push = |port: usize, view: PortView, row: usize| {
        F128::from_raw(if view == PortView::In { 1 } else { 11 }) * draws.pushed(port, row)
    };
    let sym = assert_symbolic_matches_cpu(
        &fam,
        &draws,
        &draws.members(&fam),
        &recs,
        3,
        &push,
        &mut seen,
    );
    assert!(sym.family.tables().iter().any(|t| {
        matches!(t.column, Some(PortColumn::Read(f)) if f.pointer().is_some())
            && matches!(t.factor, SymbolicPortFactor::ConstLane { .. })
            && !t.records
    }));
}

// keep: (a) symbolic lowering stays O(1) in T and live without touching host records or pushed oracle
#[test]
fn symbolic_lowering_is_o1_in_t_and_live() {
    let (fam, _) = bigint_family(false, 20, 630_822);
    let draws = Draws::new(&fam, 0xa00);
    let members = draws.members(&fam);
    let refs: Vec<&PortMember> = members.iter().collect();
    let panic_pushed = |_: usize, _: PortView, _: usize| panic!("symbolic must not call pushed");
    let sym = draws
        .witness(&fam, &[], &panic_pushed)
        .family_symbolic(&refs, 630_822)
        .unwrap();
    assert_eq!((sym.family.records(), sym.family.live()), (20, 630_822));
    for t in sym.family.tables() {
        match &t.factor {
            SymbolicPortFactor::SplitEq { record_point, .. } => assert_eq!(record_point.len(), 20),
            SymbolicPortFactor::DictPtr { dict, .. } => assert!(dict.len() <= 256 * 32),
            SymbolicPortFactor::MultiPtr { chunks, .. } => {
                assert!(chunks.iter().all(|c| c.dict.len() <= 256 * 32));
            }
            _ => {}
        }
    }
}
