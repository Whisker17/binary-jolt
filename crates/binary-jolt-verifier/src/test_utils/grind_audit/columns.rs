use std::error::Error;

use binary_jolt_arith::LOG_SHEET_COLUMNS;
use jolt_transcript::RecordedDraw;

use super::{group, Group, Kind};

pub(super) fn column_groups(draws: &[&RecordedDraw]) -> Result<Vec<Group>, Box<dyn Error>> {
    let mut groups = Vec::new();
    let mut previous = None;
    let mut ram_draws = 0;
    for draw in draws {
        let file = draw.caller.file();
        let (kind, joint) = if file.ends_with("verifier/openings.rs")
            || file.ends_with("binary-jolt-verifier/src/transcript.rs")
            || file.ends_with("advice/reduction.rs")
        {
            if draw.fields != LOG_SHEET_COLUMNS {
                return Err(format!("unexpected column width at {}", draw.caller).into());
            }
            (Kind::ColumnPoint, false)
        } else if file.ends_with("verifier/sheet_fold.rs") {
            if draw.fields != 1 {
                return Err(format!("unexpected sheet fold at {}", draw.caller).into());
            }
            (Kind::Linear, false)
        } else if file.ends_with("stages/reduce/cycles/bits_reduction.rs")
            || file.ends_with("stages/reduce/cycles/chunk_mirror.rs")
        {
            (Kind::Linear, true)
        } else if file.ends_with("jolt-verifier/src/stages/relations.rs") {
            // RamValEvaluation after the image point, RamRaProduct after BitsReduction.
            if draw.fields != 1 {
                return Err(format!("expected one RAM coefficient at {}", draw.caller).into());
            }
            if ram_draws == 2 {
                return Err("extra RAM coefficient in column phase".into());
            }
            ram_draws += 1;
            (Kind::Linear, true)
        } else if file.ends_with("stages/reduce/cycles/family/hosted.rs") {
            if draw.fields != 1 {
                return Err(format!("expected one gamma at {}", draw.caller).into());
            }
            // All gammas enter the same hosted relation linearly.
            (Kind::Linear, true)
        } else {
            return Err(format!("unclassified column phase draws: {draws:?}").into());
        };
        if joint && previous == Some(file) {
            let tail: &mut Group = groups.last_mut().ok_or("missing coefficient group")?;
            tail.elements = tail
                .elements
                .checked_add(draw.fields)
                .ok_or("column phase coefficient count overflow")?;
        } else {
            groups.push(group(kind, draw.fields, groups.len()));
        }
        previous = Some(file);
    }
    if ram_draws == 1 {
        return Err("missing RAM coefficient in column phase".into());
    }
    Ok(groups)
}
