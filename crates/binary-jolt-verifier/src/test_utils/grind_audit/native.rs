//! Observed native squeezes and the sparse, read and bytecode schedules.

use super::*;
use crate::hosting::bigint_record_bits;
use crate::stages::spartan::lane::LANE_ROW_VARIABLES;

fn is_seal(draw: &RecordedDraw) -> bool {
    draw.caller.file().ends_with("/continuation.rs") && draw.fields == CHUNK_SEAL_FIELDS
}

fn is_ram_protection(draw: &RecordedDraw) -> bool {
    draw.caller.file().ends_with("stages/memory/read/verify.rs")
        && include_str!("../../stages/memory/read/verify.rs")
            .lines()
            .nth(draw.caller.line() as usize - 1)
            .is_some_and(|line| !line.contains("register_read_coefficients("))
}

const PRODUCT_COVERAGE: &str = "bitz/bridge/coverage/gf.rs";

fn product_coefficient(draw: &RecordedDraw) -> bool {
    draw.caller.file().ends_with(PRODUCT_COVERAGE)
        && include_str!("../../bitz/bridge/coverage/gf.rs")
            .lines()
            .nth(draw.caller.line() as usize - 1)
            .is_some_and(|line| line.contains("gather_lambdas"))
}

/// Group callers whose draws share a price. Some sites, such as the native
/// RAM coefficients and the column points, deliberately span several files.
fn separate_site(draw: &RecordedDraw) -> Option<&'static str> {
    let file = draw.caller.file();
    if file.ends_with("whir/challenge.rs")
        || file.ends_with("binary-jolt-verifier/src/commitment.rs")
    {
        return Some("WHIR");
    }
    if file.ends_with("bitz/bridge/bigint.rs") {
        let line = include_str!("../../bitz/bridge/bigint.rs")
            .lines()
            .nth(draw.caller.line() as usize - 1)?;
        return if line.contains("point_scalars(") {
            Some("BigintRegistration")
        } else {
            line.contains("draw(transcript)").then_some("BigintGather")
        };
    }
    [
        "stages/hosted.rs",
        "stages/reduce/ports/batch/draws.rs",
        "bitz/bridge/classes.rs",
        "bitz/bridge/straddle.rs",
        "bitz/bridge/gather.rs",
        "bitz/bridge/verify.rs",
        "bitz/bridge/ports.rs",
        "bitz/bridge/slots.rs",
        "bitz/leaves.rs",
        "bitz/exponent/gkr.rs",
        "bitz/prime/sampler.rs",
    ]
    .into_iter()
    .find(|suffix| file.ends_with(suffix))
}

// Without an output point, register reads can follow
// the bridge certificate in the same squeeze run.
fn starts_register_reads(previous: &RecordedDraw, next: &RecordedDraw) -> bool {
    previous.caller.file().contains("bitz/bridge/")
        && next.caller.file().ends_with("stages/memory/read/verify.rs")
}

fn logical_width(phase: &SqueezePhase<'_>) -> Option<usize> {
    let first = phase.draws.first()?.caller.file();
    // Keep the membership point, claim coefficients, lane pair and slot
    // multipliers together whenever they occur in the same physical squeeze.
    if (first.ends_with(PRODUCT_COVERAGE) && phase.draws.iter().any(|d| product_coefficient(d)))
        || (first.ends_with("bitz/bridge/straddle.rs") && phase.bits == 1)
    {
        return None;
    }
    // The pushed trace weights form one joint batch.
    if first.ends_with("bitz/bridge/straddle.rs") && phase.bits == 0 {
        let weights = phase
            .draws
            .iter()
            .take_while(|draw| draw.caller.file().ends_with("bitz/bridge/straddle.rs"))
            .count();
        let len = weights;
        return (len < phase.draws.len()).then_some(len);
    }
    phase
        .draws
        .windows(2)
        .position(|pair| {
            matches!(pair, [a, b]
                if is_seal(b) || starts_register_reads(a, b)
                    || (!is_ram_protection(a) && is_ram_protection(b))
                    || separate_site(a) != separate_site(b)
                    || (a.caller.file().ends_with("bitz/bridge/reads.rs")
                        && a.caller.file() != b.caller.file())
                    || (a.caller.file().ends_with("stages/reduce/cycles/columns.rs")
                        && a.caller != b.caller)
            )
        })
        .map(|index| index + 1)
}

/// Preserve the logical sites checked against the grind plan when one physical
/// squeeze run spans several sites. The first site charges the nonce once.
/// Pricing later sites at zero bits is conservative: they inherit its protection.
pub(super) fn logical_sites(mut phase: SqueezePhase<'_>) -> Vec<SqueezePhase<'_>> {
    let mut sites = Vec::new();
    let inherited_bits = phase.bits;
    while let Some(width) = logical_width(&phase) {
        let draws = phase.draws.split_off(width);
        sites.push(phase);
        phase = SqueezePhase {
            draws,
            inherited_bits,
            ..SqueezePhase::default()
        };
    }
    sites.push(phase);
    sites
}

pub(super) fn classify_native<S: BitsCommitmentScheme>(
    phase: SqueezePhase<'_>,
    checked: &CheckedInputs<'_, S>,
    field: ChallengeSetSize,
    keccak: &mut impl Iterator<Item = (ChallengeRow, usize)>,
    bigint_registration_pending: &mut bool,
    whir: &mut WhirSchedule,
) -> Result<Phase, Box<dyn Error>> {
    if phase.draws.first().is_some_and(|d| is_seal(d)) {
        if phase.bits != 0 || phase.single_field_draw()? != CHUNK_SEAL_FIELDS {
            return Err("unexpected chunk seal squeeze".into());
        }
        return Ok(Phase {
            name: "ChunkSeal",
            groups: Vec::new(),
            bits: 0,
            loss: PhaseLoss::Algebraic {
                price: Price {
                    loss: 0,
                    required_bits: 0,
                },
            },
            squeeze: SqueezeCount::default(),
        });
    }
    const KECCAK_RECORDS: &str = "stages/link/keccak_port/link.rs";
    let counts = |suffix: &str| {
        phase
            .draws
            .iter()
            .filter(|draw| draw.caller.file().ends_with(suffix))
            .map(|draw| draw.fields)
            .collect::<Vec<_>>()
    };
    let has = |suffix: &str| {
        phase
            .draws
            .iter()
            .any(|draw| draw.caller.file().ends_with(suffix))
    };
    let total = phase
        .draws
        .iter()
        .try_fold(0usize, |n, draw| n.checked_add(draw.fields))
        .ok_or("phase element count overflow")?;
    let mut groups = Vec::new();
    let mut all = |kind| groups.push(group(kind, total, 0));
    let name = if has("binary-jolt-keccak/src/wrapper.rs") {
        return classify_keccak(phase, keccak);
    } else if has("stages/link/keccak.rs") {
        let width = phase.single_field_draw()?;
        all(Kind::PointWithDegree(2 * width as u64));
        if width == 1 {
            "KeccakTop"
        } else {
            "KeccakLow"
        }
    } else if has("bitz/prime/sampler.rs") {
        if !phase.raw_bytes.is_empty()
            || !phase.draws.iter().all(|draw| {
                draw.fields == 1 && draw.caller.file().ends_with("bitz/prime/sampler.rs")
            })
        {
            return Err("prime sampler phase contains a foreign draw".into());
        }
        let plan = if let Some(plan) = checked.bigint_plan() {
            Some(plan)
        } else {
            checked.prepared_integer()?.plan()
        };
        let plan = plan.ok_or("missing prime sampler plan")?;
        let source = plan.schedule.prime;
        let PrimeSource::Sampled {
            projection_grind, ..
        } = source
        else {
            return Err("prime sampler absent from the verifier plan".into());
        };
        if phase.bits != u32::from(projection_grind) {
            return Err(format!(
                "prime sampler checked {} bits, schedule requires {projection_grind}",
                phase.bits
            )
            .into());
        }
        return Ok(Phase {
            name: "IntegerPrime",
            groups: vec![group(Kind::PrimeSampler, total, 0)],
            bits: phase.bits,
            loss: PhaseLoss::IntegerPrime {
                source,
                defect_bits: plan.defect_bits,
            },
            squeeze: SqueezeCount::default(),
        });
    } else if has("whir/challenge.rs") || has("binary-jolt-verifier/src/commitment.rs") {
        return whir.check(phase);
    } else if has("grinding/vector.rs") {
        let widths = counts("grinding/vector.rs");
        let hosting = checked.hosting()?;
        let rounds = hosting.product_rounds().filter(|m| *m != 0);
        if widths
            .iter()
            .copied()
            .ne(std::iter::once(LANE_ROW_VARIABLES + checked.log_T()).chain(rounds))
        {
            return Err("outer points disagree with the record and trace domains".into());
        }
        for (component, len) in widths.into_iter().enumerate() {
            groups.push(group(Kind::Point, len, component));
        }
        "F2"
    } else if let [width] = counts("grinding/vector/stream.rs").as_slice() {
        let width = *width;
        groups.push(group(Kind::Point, width, 0));
        let coefficients =
            register_read_coefficients(LinkPresence::of_families(checked.families()).gf);
        let expected = phase.draws.split_first().is_some_and(|(vector, rest)| {
            vector.caller.file().ends_with("grinding/vector/stream.rs")
                && rest.iter().all(|draw| {
                    draw.fields == 1 && draw.caller.file().ends_with("stages/memory/read/verify.rs")
                })
        });
        if !expected || total.checked_sub(width) != Some(coefficients) {
            return Err(format!("unexpected draws in the Output run: {:?}", phase.draws).into());
        }
        if coefficients != 0 {
            groups.push(group(Kind::Linear, coefficients, 1));
        }
        "Output"
    } else if let Some(m) = phase.draws.iter().position(|d| product_coefficient(d)) {
        let (point, rest) = phase.draws.split_at(m);
        let (coefficients, slots) = rest.split_at_checked(5).ok_or("short binary gather")?;
        if !point
            .iter()
            .all(|d| d.fields == 1 && d.caller.file().ends_with(PRODUCT_COVERAGE))
            || !coefficients
                .iter()
                .all(|d| d.fields == 1 && product_coefficient(d))
            || phase.bits == 0
        {
            return Err("invalid binary membership or claim coefficients".into());
        }
        groups.push(group(Kind::Point, m, 0));
        if slots.is_empty() {
            groups.push(group(Kind::Linear, 5, 0));
        } else if counts("relations.rs").iter().sum::<usize>() == 2
            && counts("bitz/bridge/slots.rs") == [1, 1]
        {
            groups.push(group(Kind::Linear, 7, 0));
            groups.push(group(Kind::Linear, 2, 0));
        } else {
            return Err("unexpected draws after binary gather".into());
        }
        "BinaryGather"
    } else if has(PRODUCT_COVERAGE) {
        let native: usize = counts("stages/memory/bytecode/bytecode_read.rs")
            .into_iter()
            .sum();
        let draws = phase.draws.get(native..).ok_or("missing binary draws")?;
        if !draws
            .iter()
            .all(|draw| draw.fields == 1 && draw.caller.file().ends_with(PRODUCT_COVERAGE))
        {
            return Err("unexpected draw in binary bridge phase".into());
        }
        let first = draws.first().ok_or("missing binary phase")?.caller;
        let mix = draws.iter().take_while(|draw| draw.caller == first).count();
        let last = draws.last().ok_or("missing binary mirror")?.caller;
        let mirror = draws
            .iter()
            .rev()
            .take_while(|draw| draw.caller == last)
            .count();
        let point = draws
            .len()
            .checked_sub(mix + mirror)
            .ok_or("overlapping binary record draws")?;
        groups.extend([
            unmodeled(Kind::Linear, native, 1),
            group(Kind::Linear, mix, 0),
            group(Kind::Point, point, 0),
            group(Kind::Linear, mirror, 0),
        ]);
        "BinaryRecords"
    } else if has("bitz/bridge/straddle.rs") {
        let width = counts("bitz/bridge/straddle.rs").len();
        match (width, total, phase.bits) {
            (3, 7, 1)
                if counts("relations.rs").iter().sum::<usize>() == 2
                    && counts("bitz/bridge/slots.rs") == [1, 1] =>
            {
                groups.push(group(Kind::Linear, 5, 0));
                groups.push(group(Kind::Linear, 2, 0));
                "StraddleGather"
            }
            (3, 3, 0) => {
                all(Kind::Linear);
                "StraddleGather"
            }
            (1..=2, _, 0) if width == total => {
                all(Kind::Linear);
                "StraddleWeights"
            }
            (6.., _, _) if width == total => {
                all(Kind::Point);
                "StraddleValue"
            }
            _ => return Err(format!("unexpected misaligned squeeze: {:?}", phase.draws).into()),
        }
    } else if has("bitz/bridge/classes.rs") {
        let record = usize::try_from(
            checked
                .families()
                .integer_placement()
                .and_then(|placement| placement.log_records())
                .ok_or("missing membership placement")?,
        )?;
        groups.push(group(Kind::Point, record, 0));
        "Membership"
    } else if has("bitz/bridge/coverage.rs") {
        let placement = checked
            .families()
            .integer_placement()
            .ok_or("missing pointer placement")?;
        let point = usize::try_from(placement.log_records().ok_or("missing record count")?)?;
        let mirrors = MirrorCoefficients::affine_draws(
            placement
                .pointer()
                .ok_or("missing integer pointer")?
                .widths(),
        );
        let column_reads: usize = counts("bitz/bridge/reads.rs").into_iter().sum();
        let gather = total
            .checked_sub(point)
            .and_then(|n| n.checked_sub(mirrors))
            .and_then(|n| n.checked_sub(column_reads))
            .and_then(|n| n.checked_sub(1))
            .ok_or("short pointer certificate draw")?;
        groups.extend([
            group(Kind::Linear, gather, 0),
            group(Kind::Linear, 1, 0),
            group(Kind::Point, point, 0),
            group(Kind::Linear, mirrors, 0),
            unmodeled(Kind::Linear, column_reads, 1),
        ]);
        "PointerCertificate"
    } else if has("bitz/bridge/bigint_record.rs") {
        let classes = checked
            .families()
            .bigint_placement()
            .ok_or("missing bigint placement")?
            .classes();
        let mut reductions = Vec::new();
        for (component, class) in classes.iter().enumerate() {
            let point = bigint_record_bits(class)? as usize;
            let mirror = MirrorCoefficients::affine_draws(
                class
                    .pointer()
                    .ok_or("missing bigint pointer")?
                    .pointer()
                    .widths(),
            );
            reductions.extend([
                group(Kind::Linear, 1, component),
                group(Kind::Point, point, component),
                group(Kind::Linear, mirror, component),
            ]);
        }
        let retained = reductions
            .iter()
            .try_fold(0usize, |n, group| n.checked_add(group.elements))
            .ok_or("bigint record draw count overflow")?;
        let component = reductions
            .iter()
            .max_by_key(|group| {
                if group.kind == Kind::Point {
                    group.elements
                } else {
                    0
                }
            })
            .ok_or("missing bigint record classes")?
            .component;
        let column_reads = counts("bitz/bridge/reads.rs").into_iter().sum();
        groups.push(group(
            Kind::Linear,
            total
                .checked_sub(retained)
                .and_then(|n| n.checked_sub(column_reads))
                .ok_or("short bigint record draw")?,
            component,
        ));
        groups.extend(reductions);
        groups.push(unmodeled(Kind::Linear, column_reads, classes.len()));
        "BigintRecord"
    } else if has("bitz/bridge/bigint.rs") {
        // Registration precedes the gather coefficients in the same run.
        // A scalar family needs no registration coordinates.
        let classes = checked
            .families()
            .bigint_placement()
            .ok_or("missing bigint placement")?
            .classes();
        if std::mem::take(bigint_registration_pending) {
            for (component, class) in classes.iter().enumerate() {
                groups.push(group(
                    Kind::Point,
                    bigint_record_bits(class)? as usize,
                    component,
                ));
            }
        }
        if groups.iter().any(|group| group.elements != 0) {
            "BigintRegistration"
        } else {
            groups.clear();
            groups.push(group(Kind::Linear, total, 0));
            "BigintGather"
        }
    } else if has("stages/router/cycles/verify.rs") {
        add_link_groups(
            &mut groups,
            &counts("stages/router/cycles/verify.rs"),
            checked,
        )?;
        "Link"
    } else if phase.draws.first().is_some_and(|d| is_ram_protection(d)) {
        let widths = counts("stages/memory/read/verify.rs");
        if checked.port_plan().is_empty() {
            // Without a port plan, `γ` is a native scalar outside the phase table.
            if widths != [1] {
                return Err("unexpected native RAM protection draws".into());
            }
            groups.push(unmodeled(Kind::Linear, 1, 0));
        } else {
            let (point, coefficients) = if checked.port_plan().writers().next().is_some() {
                let (point, coefficients) =
                    widths.split_first().ok_or("missing RAM protection point")?;
                (*point, coefficients)
            } else {
                (0, widths.as_slice())
            };
            let Some((1, folds)) = coefficients.split_first() else {
                return Err("missing RAM protection coefficient".into());
            };
            groups.extend([
                group(Kind::Point, point, 0),
                group(Kind::Linear, 1, 0),
                group(Kind::Linear, folds.len(), usize::from(point == 0)),
            ]);
        }
        "RamProtect"
    } else if has("stages/memory/read/verify.rs") {
        let coefficients =
            register_read_coefficients(LinkPresence::of_families(checked.families()).gf);
        if counts("stages/memory/read/verify.rs") != vec![1; coefficients] || total != coefficients
        {
            return Err("unexpected register-read draws".into());
        }
        all(Kind::Linear);
        "RegisterRead"
    } else if has(KECCAK_RECORDS) {
        append_bytecode_records(&mut groups, &phase.draws, KECCAK_RECORDS, [2, 1])?;
        "KeccakRecords"
    } else if has("stages/reduce/ports/batch/draws.rs") {
        let families = checked.port_families();
        let fields = checked.port_plan().fields(families.protected());
        for (family, geometry) in families.families().iter().enumerate() {
            let component = family.checked_mul(2).ok_or("port component overflow")?;
            let p = geometry.family.parameters(fields);
            let cycle = geometry.family.straddle_draws().unwrap_or_default();
            let mirror = geometry
                .family
                .mirror_draws()
                .try_fold(0usize, usize::checked_add)
                .ok_or("port mirror count overflow")?;
            groups.extend([
                group(Kind::Linear, cycle, component),
                group(
                    Kind::Linear,
                    usize::from(p.protected) + usize::from(p.residual),
                    component,
                ),
                group(Kind::Point, p.tau, component),
                group(Kind::Linear, p.bounds, component),
                group(Kind::Linear, mirror, component),
            ]);
        }
        "Ports"
    } else if has("verifier/openings.rs")
        || has("binary-jolt-verifier/src/transcript.rs")
        || has("advice/reduction.rs")
    {
        groups = column_groups(&phase.draws)?;
        "ColumnPoint"
    } else if has("bitz/bridge/reads.rs") {
        if total != 1 || checked.families().binary().is_empty() {
            return Err("expected one binary increment coefficient".into());
        }
        all(Kind::Linear);
        "BinaryColumnRead"
    } else if has("bitz/bridge/verify.rs") {
        all(Kind::Linear);
        "BitzGather"
    } else if has("bitz/leaves.rs") {
        all(Kind::Linear);
        "BitzCombination"
    } else if has("bitz/exponent/mod.rs") {
        all(Kind::Point);
        "BitzExponentPoint"
    } else if has("bitz/sparse.rs") || has("bitz/auxiliary/reduce.rs") {
        append_sparse_groups(&mut groups, &phase.draws)?;
        if let Some(gammas) = phase
            .draws
            .iter()
            .find(|draw| draw.caller.file().ends_with("bitz/auxiliary/reduce.rs"))
        {
            let component = groups.last().map_or(0, |group| group.component + 1);
            groups.push(group(Kind::Linear, gammas.fields, component));
        }
        "BitzSparse"
    } else if has("bitz/exponent/gkr.rs") {
        let elements = phase.single_field_draw()?;
        let draw = phase.draws.first().ok_or("missing BitZ GKR draw")?;
        let line = usize::try_from(draw.caller.line())?;
        let call = include_str!("../../bitz/exponent/gkr.rs")
            .lines()
            .nth(line.saturating_sub(1))
            .ok_or("missing BitZ GKR caller line")?;
        // LayerVerifier::verify draws a vector selector; verify_round draws a scalar.
        // A binary layer absorbs two fields and draws one element in both cases.
        if call.contains(".challenge_vector(") {
            all(Kind::Point);
            "BitzChildPoint"
        } else if call.contains(".challenge()")
            && elements == 1
            && phase.last_absorb_len.is_multiple_of(16)
        {
            let degree = phase.last_absorb_len / 16;
            all(Kind::Round(u64::try_from(degree)?));
            if degree == ARITY {
                "BitzExponentRound"
            } else {
                "BitzTickRound"
            }
        } else {
            return Err(format!("unexpected BitZ GKR draw at {}", draw.caller).into());
        }
    } else if has("sumcheck/stream.rs") {
        if phase.single_field_draw()? != 1 || !phase.last_absorb_len.is_multiple_of(16) {
            return Err("unexpected sumcheck round encoding".into());
        }
        all(Kind::Round(u64::try_from(phase.last_absorb_len / 16)?));
        "Round"
    } else {
        all(Kind::Linear);
        phase
            .draws
            .first()
            .and_then(|draw| draw.caller.file().rsplit('/').next())
            .unwrap_or("RawSqueeze")
    };
    if !phase.raw_bytes.is_empty()
        || groups
            .iter()
            .try_fold(0usize, |n, group| n.checked_add(group.elements))
            != Some(total)
    {
        return Err(format!(
            "unclassified groups for {name}: {:?}, {:?}",
            phase.draws, phase.raw_bytes
        )
        .into());
    }
    layout_phase(name, groups, phase.bits, field)
}

fn append_sparse_groups(
    groups: &mut Vec<Group>,
    draws: &[&RecordedDraw],
) -> Result<(), Box<dyn Error>> {
    let source = include_str!("../../bitz/sparse.rs");
    let mut previous_call = "";
    for draw in draws
        .iter()
        .filter(|draw| draw.caller.file().ends_with("bitz/sparse.rs"))
    {
        let line = usize::try_from(draw.caller.line())?;
        let mut source_lines = source.lines();
        let previous = source_lines
            .nth(line.checked_sub(2).ok_or("missing sparse caller")?)
            .ok_or("short sparse caller source")?;
        let call = source_lines.next().ok_or("missing sparse call")?;
        let current_call = if call.contains("let coefficient = transcript.challenge()") {
            "decoder"
        } else {
            previous.trim()
        };
        let last_component = groups.last().map(|group| group.component);
        let next_component = last_component.map_or(0, |component| component + 1);
        match (current_call, previous_call) {
            ("let xi = transcript", "let tau = transcript") | ("alpha: transcript", _) => {
                let component = last_component.ok_or("missing sparse point group")?;
                let kind = if current_call == "alpha: transcript" {
                    Kind::Linear
                } else {
                    Kind::Point
                };
                groups.push(group(kind, draw.fields, component));
            }
            ("let tau = transcript" | "let xi = transcript", _) => {
                groups.push(group(Kind::Point, draw.fields, next_component));
            }
            ("beta: transcript", "alpha: transcript") | ("decoder", "decoder") => {
                let last = groups.last_mut().ok_or("missing sparse linear group")?;
                last.elements = last
                    .elements
                    .checked_add(draw.fields)
                    .ok_or("sparse group width overflow")?;
            }
            ("decoder", _) => groups.push(group(Kind::Linear, draw.fields, next_component)),
            _ => return Err(format!("unknown sparse setup draw at {}", draw.caller).into()),
        }
        previous_call = current_call;
    }
    Ok(())
}

fn append_bytecode_records(
    groups: &mut Vec<Group>,
    draws: &[&RecordedDraw],
    caller: &str,
    [weights, flags]: [usize; 2],
) -> Result<(), Box<dyn Error>> {
    // The native scalars prefix the first record block. Each Keccak address
    // absorption ends its squeeze before the next family draws.
    let native = draws
        .iter()
        .take_while(|draw| {
            draw.fields == 1
                && draw
                    .caller
                    .file()
                    .ends_with("stages/memory/bytecode/bytecode_read.rs")
        })
        .count();
    if native != 0 {
        groups.push(unmodeled(Kind::Linear, native, 0));
    }
    for draw in draws.iter().skip(native) {
        if !draw.caller.file().ends_with(caller) {
            return Err(format!("unexpected Bytecode record draw at {}", draw.caller).into());
        }
        let mirror = draw
            .fields
            .checked_sub(weights + flags)
            .ok_or("short record coefficient draw")?;
        for elements in [weights, flags, mirror] {
            groups.push(group(Kind::Linear, elements, groups.len()));
        }
    }
    Ok(())
}

/// A balanced pointer with the most digits maximizes padding plus certified
/// mirrors. Splitting a two-bit digit into two one-bit digits keeps the count.
pub fn m_pointer_ceiling(trace: usize) -> Result<Pointer, Box<dyn Error>> {
    Ok(Pointer::balanced(
        trace.try_into()?,
        trace.min(RecordRelation::MAX_DIGITS).try_into()?,
    )?)
}

/// Squeezes that use M's composed native sources and bounded rank geometry.
pub fn m_bridge_schedules(
    occupied: [bool; MOpcode::ALL.len()],
    log_records: usize,
    pointer: &Pointer,
) -> Result<[BinaryPhase; 3], Box<dyn Error>> {
    crate::bitz::sparse::bridge_schedules(occupied, log_records, pointer.widths())
}

/// Hosted Outer, subsequent membership, and the least live cost of each M rank.
pub fn visit_sparse_domain(
    axes: &[Vec<Option<usize>>; MOpcode::ALL.len()],
    trace: usize,
    auxiliary: &[(usize, usize)],
    visit: impl FnMut(RoundBatch, &[BinaryPhase]),
) -> Result<(usize, SparseRankCosts), Box<dyn Error>> {
    crate::bitz::sparse::visit_domain_schedules(axes, trace, auxiliary, visit)
}

/// Physical ingress and round runs of Memory Read without hosted port claims.
pub fn native_read_phases(
    trace: usize,
    layout: &Layout,
    role: Role,
    pair: bool,
) -> Result<(Vec<PricedEvent>, Vec<BinaryPhase>), ProofDecodeError> {
    let hosting = Hosting::native().with_pair_reads(pair);
    let table = PhaseTable::for_statement(trace, layout, None, false, role, &hosting)?;
    Ok((
        MemoryIngress::new(&table, RoundBatch::Read, None)?.into_events(),
        table_rounds(&table, RoundBatch::Read).collect(),
    ))
}

/// The router and terminal hosted round runs for an empty or occupied family plan.
pub fn hosted_cycle_phases(
    trace: usize,
    layout: &Layout,
    family_live: bool,
) -> Result<[Vec<BinaryPhase>; 2], Box<dyn Error>> {
    let mut hosting = Hosting::native();
    if layout.configuration().zicclsm() && family_live {
        hosting.add_straddle_member(trace);
    }
    if family_live {
        hosting.add_family_reduction(trace);
    }
    let table = PhaseTable::for_statement(trace, layout, None, false, Role::Single, &hosting)?;
    Ok([
        table_rounds(&table, RoundBatch::Cycles).collect(),
        table_rounds(&table, RoundBatch::Reduction).collect(),
    ])
}

#[cfg(test)]
pub(super) fn m_record_batches(
    configuration: Configuration,
    trace: usize,
    bytecode: usize,
    records: Option<(usize, &Pointer)>,
) -> Result<Vec<BinaryPhase>, Box<dyn Error>> {
    let layout =
        Layout::new_with_configuration(bytecode, configuration.min_log_ram(), 0, configuration)?;
    let batch = BytecodeBatch::new(trace, &layout, Role::Single, false)?;
    let mut widths = Vec::new();
    batch.widths(None, &mut widths)?;
    let [address, parameters, mixing, endpoints] =
        batch.framing(None, records.map(|(_, pointer)| pointer));
    let record = records
        .map(|(rank, pointer)| -> Result<_, Box<dyn Error>> {
            Ok(vec![
                RecordRelation::new(pointer.widths().len())?
                    .masked_degree();
                rank
            ])
        })
        .transpose()?;
    HostSchedule::merge_widths(&mut widths, record.iter().map(Vec::as_slice))?;
    let bytecode = [address, parameters, mixing]
        .into_iter()
        .chain(
            widths
                .into_iter()
                .map(BinaryPhase::round)
                .collect::<Result<Vec<_>, _>>()?,
        )
        .chain([endpoints])
        .collect();
    Ok(bytecode)
}

pub struct BytecodeBatch {
    widths: Vec<usize>,
    members: usize,
    coefficients: [[BinaryPhase; 2]; 2],
    endpoint_fields: usize,
}

impl BytecodeBatch {
    pub fn new(
        trace: usize,
        layout: &Layout,
        role: Role,
        committed: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let prelude = MemoryBytecodeBatchSumchecks::<F128>::geometry_for(trace, layout)?;
        let mut coefficients = [[BinaryPhase::default(); 2]; 2];
        for (advice, row) in [false, true].into_iter().zip(&mut coefficients) {
            for (straddle, phase) in [false, true].into_iter().zip(row) {
                let occupancy = AddressOccupancy::for_native(advice, straddle);
                *phase = occupancy.coefficients(trace, layout, role, committed)?.0;
            }
        }
        Ok(Self {
            widths: prelude.degree_schedule().degrees().collect(),
            members: prelude.members.len(),
            coefficients,
            endpoint_fields: BytecodeAddressValues::elements(committed),
        })
    }

    /// The address rounds widened by late ports. Earlier staged tail members
    /// use the same end alignment against this base.
    pub fn widths(
        &self,
        ports: Option<&ProjectedStraddle>,
        widths: &mut Vec<usize>,
    ) -> Result<(), Box<dyn Error>> {
        widths.clone_from(&self.widths);
        HostSchedule::merge_widths(widths, ports.map(|ports| ports.widths.as_slice()))?;
        Ok(())
    }

    /// The prefix and endpoint inventory around the common Bytecode rounds.
    pub fn framing(
        &self,
        ports: Option<&ProjectedStraddle>,
        m: Option<&Pointer>,
    ) -> [BinaryPhase; 4] {
        let straddle = ports.is_some_and(|ports| ports.parameters.is_some());
        let (mixing, _) = BinaryPhase::bytecode_mixing(
            self.members,
            ports.map_or(0, |ports| ports.mixing),
            m.is_some(),
        );
        let endpoints = BinaryPhase::bytecode_endpoints(
            self.endpoint_fields,
            ports.map_or(0, |ports| ports.fields),
            m.map_or(0, PointerCertificate::reads_for_pointer),
        );
        let [absent_m, present_m] = self.coefficients;
        let [native, with_straddle] = if m.is_some() { present_m } else { absent_m };
        [
            if straddle { with_straddle } else { native },
            ports.and_then(|ports| ports.parameters).unwrap_or_default(),
            mixing,
            endpoints,
        ]
    }
}

fn table_rounds(table: &PhaseTable, owner: RoundBatch) -> impl Iterator<Item = BinaryPhase> + '_ {
    table
        .entries()
        .iter()
        .filter_map(move |entry| match *entry {
            PlanEntry::Rounds {
                batch,
                count,
                degree,
                bits,
                ..
            } if batch == owner => Some((count, degree, bits)),
            PlanEntry::Phase { .. } | PlanEntry::Rounds { .. } => None,
        })
        .flat_map(|(count, degree, bits)| {
            let bits = bits.map_or(0, |bits| u32::from(bits.get()));
            (0..count).map(move |_| BinaryPhase::scheduled(degree as u64, bits, 1, degree + 1))
        })
}
