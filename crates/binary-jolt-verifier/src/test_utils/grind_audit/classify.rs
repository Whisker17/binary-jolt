use super::*;

pub(super) fn classify_prime(
    phase: SqueezePhase<'_>,
    layout: &IntegerLayout,
    inner_at: usize,
    field: ChallengeSetSize,
) -> Result<Phase, Box<dyn Error>> {
    let elements = phase.single_field_draw()?;
    let draw = phase.draws.first().ok_or("missing prime-field draw")?;
    let outer = draw.event < inner_at;
    let (name, groups) = match outer {
        true if draw.caller.file().ends_with("bitz/piop/verify.rs") => {
            let point = layout.log_slots();
            let guards = elements
                .checked_sub(point)
                .ok_or("short integer outer draw")?;
            if guards.checked_add(1) != Some(layout.equation_slots()) {
                return Err("integer outer guard count disagrees with layout".into());
            }
            (
                "IntegerOuter",
                vec![group(Kind::Point, point, 0), group(Kind::Linear, guards, 0)],
            )
        }
        false if draw.caller.file().ends_with("bitz/piop/verify.rs") => {
            if Some(elements) != layout.equation_slots().checked_mul(3) {
                return Err("integer inner coefficient count disagrees with layout".into());
            }
            ("IntegerInner", vec![group(Kind::Linear, elements, 0)])
        }
        _ if draw.caller.file().ends_with("bitz/piop/rounds.rs") && elements == 1 => {
            let (name, degree) = if outer {
                ("IntegerOuterRound", OUTER_DEGREE)
            } else {
                ("IntegerInnerRound", INNER_DEGREE)
            };
            (name, vec![group(Kind::Round(u64::try_from(degree)?), 1, 0)])
        }
        _ => return Err(format!("unclassified prime-field draw at {}", draw.caller).into()),
    };
    layout_phase(name, groups, phase.bits, field)
}

pub(super) fn split_phases<'a, F>(
    events: &[TranscriptEvent<F>],
    event_offset: usize,
    draws: &'a [RecordedDraw],
    grinds: &[RecordedGrind],
) -> Result<Vec<SqueezePhase<'a>>, Box<dyn Error>> {
    let mut phases = Vec::new();
    let mut phase = SqueezePhase::default();
    let mut last_absorb_len = 0;
    let mut draws = draws.iter().peekable();
    let mut grinds = grinds.iter().filter(|grind| grind.bits != 0).peekable();
    let event_end = event_offset
        .checked_add(events.len())
        .ok_or("event index overflow")?;
    let mut events = (event_offset..event_end).zip(events);
    while let Some((index, event)) = events.next() {
        if grinds.peek().is_some_and(|grind| grind.event == index) {
            let grind = grinds.next().ok_or("missing positive grind")?;
            let check = events.next().map(|(_, event)| event);
            if !matches!(event, TranscriptEvent::Absorb(bytes) if bytes.len() == WORD_BYTES)
                || !matches!(check, Some(TranscriptEvent::Squeeze(WORD_BYTES)))
            {
                return Err(format!("unexpected nonce transcript at {}", grind.caller).into());
            }
            if !phase.is_empty() {
                phases.push(std::mem::take(&mut phase));
            }
            phase = SqueezePhase {
                bits: grind.bits,
                last_absorb_len,
                ..SqueezePhase::default()
            };
            continue;
        }
        match event {
            TranscriptEvent::Absorb(bytes) if !bytes.is_empty() => {
                if !phase.is_empty() {
                    phases.push(std::mem::take(&mut phase));
                }
                last_absorb_len = bytes.len();
                phase = SqueezePhase {
                    last_absorb_len,
                    ..SqueezePhase::default()
                };
            }
            TranscriptEvent::Absorb(_) | TranscriptEvent::Squeeze(0) => {}
            TranscriptEvent::Squeeze(bytes) => phase.raw_bytes.push(*bytes),
            TranscriptEvent::Challenges(values) => {
                let draw = draws.next().ok_or("field draw event without a caller")?;
                if draw.event != index || draw.fields != values.len() {
                    return Err(format!("inconsistent field draw at {}", draw.caller).into());
                }
                if draw.fields != 0 {
                    phase.draws.push(draw);
                }
            }
        }
    }
    if !phase.is_empty() {
        phases.push(phase);
    }
    if draws.next().is_some() || grinds.next().is_some() {
        return Err("transcript log ended with unmatched draws or grinds".into());
    }
    Ok(phases)
}
