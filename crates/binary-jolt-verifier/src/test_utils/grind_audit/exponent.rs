//! Port, exponent and column schedules for the grinding projection.

use super::*;

/// The router Link groups contributed by the occupied port families.
pub fn retained_port_links(
    straddle_records: Option<[Option<usize>; 2]>,
    keccak: [Option<usize>; 2],
    bigint: [Option<usize>; BIGINT_CLASSES],
) -> Result<PhaseGroups, Box<dyn Error>> {
    let mut link = PhaseGroups::new(PhaseSite::Link);
    let (plan, exponents) = projected_port_plan(keccak, bigint)?;
    PortLinks::new(&plan, &exponents)
        .ok_or("invalid RAM port links")?
        .push_groups(&mut link);
    if let Some(records) = straddle_records {
        StraddleDraws::push_groups(records, &mut link);
    }
    Ok(link)
}

/// Only occupied port and straddle families draw router link challenges.
pub fn retained_link_phase(ports: &PhaseGroups) -> Result<Option<BinaryPhase>, Box<dyn Error>> {
    let draws = ports.elements();
    let loss = phase::loss(&ports.groups);
    (draws != 0)
        .then(|| BinaryPhase::new(loss, draws, 0))
        .transpose()
}

/// Membership, the five claim coefficients and any uninterrupted slot draws.
pub fn binary_bridge_phases(rounds: usize, slot_mix: bool) -> Result<BinaryPhase, Box<dyn Error>> {
    let phase = PhaseGroups::binary_gather(rounds, slot_mix);
    let entry = PlanEntry::priced(Some(phase.site), phase.groups)?;
    BinaryPhase::from_entry(&entry, 0, 0).ok_or_else(|| "missing binary gather phase".into())
}

type PortExponents = Vec<(usize, u8)>;

pub(super) fn projected_port_plan(
    keccak: [Option<usize>; 2],
    bigint: [Option<usize>; BIGINT_CLASSES],
) -> Result<(RamPortPlan, PortExponents), Box<dyn Error>> {
    let keccak = KeccakPartition::ALL
        .into_iter()
        .zip(keccak)
        .filter_map(|(partition, bits)| Some((RamPortPlan::keccak_family(partition), bits?)));
    let classes = bigint.into_iter().zip(0..).filter_map(|(size, index)| {
        let call = PortCall::Bigint(BigintFlavour::from_index(index)?);
        Some((RamPortPlan::family(call), size?))
    });
    let exponents = keccak
        .chain(classes)
        .map(|(id, size)| Ok((id, u8::try_from(size + 1)?)))
        .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let plan = RamPortPlan::of_configuration(configuration, &exponents)
        .ok_or("invalid RAM port link plan")?;
    Ok((plan, exponents))
}

/// H4 inventory for the P4 subproof.
pub fn fq_duplex_bound(
    sites: FqSites,
    equation_slots_max: usize,
) -> Result<[usize; 3], Box<dyn Error>> {
    let outer = sites.outer_rounds as usize;
    let inner = sites.inner_rounds as usize;
    let claims = 3 * equation_slots_max;
    let vector = |width| {
        Residue::challenge_bytes(width)
            .and_then(|bytes| bytes.checked_add(WORD_BYTES))
            .map(|bytes| bytes.div_ceil(LANE_RATE_BYTES))
            .ok_or("Fq transcript width overflow")
    };
    let joint = vector(outer + equation_slots_max.saturating_sub(1))?;
    let lambda = vector(claims)?;
    let rounds = outer + inner;
    let round_blocks = vector(1)?;
    let squeeze = joint + lambda + rounds * round_blocks;
    // Each round sends its coefficients and at most one nonce. Allow two
    // vector nonces, the terminal claims and the final bit-query value.
    let absorb = outer * (OUTER_DEGREE + 1) + inner * (INNER_DEGREE + 1) + claims + 3;
    Ok([absorb, squeeze, joint.max(lambda).max(round_blocks)])
}

/// The compact geometry that fixes the exponent draw schedule and framing.
pub fn exponent_geometry(levels: &Levels) -> [usize; 5] {
    let batch = Batch::new(levels);
    let columns = levels.terminal().map_or(0, |level| level.columns());
    let claims = planned_claim_tables(levels).len();
    // Pad the partials, roots and leaves separately.
    let overhead = if levels.is_empty() {
        0
    } else {
        columns + batch.asserted_root_count() + batch.forest_count()
    };
    [
        batch.column_log(),
        batch.row_log(),
        batch.slot_log(),
        claims,
        overhead,
    ]
}

/// Visits BitZ exponent and native Keccak prices in the verifier's order.
/// The planner supplies the largest local log and whether both partitions are
/// present. The marker identifies draws charged at the product-redraw denominator.
pub fn visit_exponent_phases(
    levels: &Levels,
    keccak: Option<(usize, bool)>,
    rows: &mut Vec<PricedRow>,
    mut visit: impl FnMut(BinaryPhase, bool),
) -> Result<(), Box<dyn Error>> {
    let mut routing = keccak
        .map(|(largest, mixed)| {
            let log = u8::try_from(largest).map_err(|_| ProofDecodeError::ProofShape)?;
            KeccakNative::from_local_logs([Some(log), mixed.then_some(log)])
                .ok_or(ProofDecodeError::ProofShape)
        })
        .transpose()?;
    let shape = routing.map(Routing::work_shape).transpose()?;
    let chains = Chains::new(Some(levels), shape);
    rows.clear();
    PhaseTable::append_exponent_rows(rows, levels, chains)?;
    let [_, _, _, _, overhead] = exponent_geometry(levels);
    if let Some(shape) = shape {
        let framing = EventSchedule::shared(shape, chains.ticked_keccak())?
            .events()
            .iter()
            .filter(|event| matches!(event.action, Action::Label | Action::Observe { .. }))
            .count()
            * 2;
        visit(BinaryPhase::scheduled(0, 0, 0, framing), false);
    }
    for row in rows {
        let PhasePrice::Field {
            loss, applied_bits, ..
        } = row.price
        else {
            return Err("nonbinary exponent phase".into());
        };
        if matches!(row.site, RowSite::Keccak(_)) {
            if let Some(native) = routing.take() {
                visit_keccak_routing(native, |phase| visit(phase, false))?;
            }
        }
        let product = matches!(row.site, RowSite::Keccak(KeccakPhase::Product { .. }));
        let draws = match row.coordinates {
            Coordinates::Fixed(draws) => draws,
            Coordinates::KeccakProduct { coefficients } => MAX_PRODUCT_DRAWS + coefficients,
            Coordinates::PrimeSampler => return Err("prime sampler in exponent window".into()),
        };
        let (draws, absorbed) = match row.site {
            RowSite::Bitz(BitzSite::ExponentRound { .. }) => (1, ARITY),
            RowSite::Bitz(BitzSite::ExponentChild { .. }) => (draws, ARITY),
            RowSite::Bitz(BitzSite::TickRound { .. }) => (draws, loss as usize),
            RowSite::Bitz(BitzSite::EquationCombination) => (draws, overhead),
            RowSite::Bitz(BitzSite::ExponentColumn | BitzSite::ExponentSlot)
            | RowSite::Keccak(_) => (draws, 0),
            RowSite::Bitz(_) => return Err("unexpected exponent site".into()),
        };
        let phase = BinaryPhase::scheduled(loss, applied_bits, draws, absorbed);
        for _ in 0..row.executions {
            visit(phase, product);
        }
    }
    Ok(())
}

/// Port contributions when the occupied port families are straddles.
pub struct ProjectedStraddle {
    pub read: Vec<PricedEvent>,
    pub(super) parameters: Option<BinaryPhase>,
    pub(super) widths: Vec<usize>,
    pub(super) mixing: usize,
    pub(super) fields: usize,
}

/// Price the Read prelude and compile late port contributions independently of
/// the Bytecode address window. Port lowering uses no sheet positions.
pub fn project_straddle(
    trace: usize,
    layout: &Layout,
    role: Role,
    records: [Option<usize>; 2],
) -> Result<ProjectedStraddle, Box<dyn Error>> {
    let (ports, ram_fields) = projection::project_ports(trace, layout, &[], records)?;
    let hosting = Hosting::native().with_port_schedule(&ports);
    let table = PhaseTable::memory_ingress(layout, role, &hosting)?;
    let parameters = table.entries().iter().find_map(|entry| {
        if let PlanEntry::Phase {
            site: Some(PhaseSite::Ports),
            ..
        } = entry
        {
            BinaryPhase::from_entry(entry, 0, 0)
        } else {
            None
        }
    });
    Ok(ProjectedStraddle {
        read: MemoryIngress::new(&table, RoundBatch::Read, None)?
            .with_endpoint_fields(ram_fields.read() + ram_fields.value())?
            .into_events(),
        parameters,
        widths: ports.widths()?,
        mixing: ports.mixing,
        fields: ports.fields.iter().sum(),
    })
}

/// The growth continuation of the resolved native and committed column geometry.
pub fn column_phases(
    log_committed_sheets: usize,
    trace_columns: usize,
) -> Result<Vec<BinaryPhase>, Box<dyn Error>> {
    // Keep both linear prices. The delta and batching draws now occupy one run.
    let delta = BinaryPhase::new(1, trace_columns + 1, 0)?;
    let mix = BinaryPhase::new(1, 0, PARTIALS)?;
    [Ok(delta), Ok(mix)]
        .into_iter()
        .chain(
            (0..column_rounds(log_committed_sheets))
                .map(|_| BinaryPhase::new(COLUMNS_DEGREE as u64, 1, COLUMNS_DEGREE)),
        )
        .collect()
}
