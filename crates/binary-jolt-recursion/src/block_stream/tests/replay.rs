use super::{Admission, MemoryLayout, PipelineResult, ProgramRequest, RamPlan, StreamPurpose};
use crate::{
    block_stream::{ChunkCut, ChunkProfile, CutRefusal},
    tree::replay_requests,
    ProofEvent,
};
use binary_jolt_arith::{family::capacity::RecordType, integer::MOpcode};
use binary_jolt_prover::continuation::{capacity::CapacityProfile, DeclarationRule, RunProfile};

pub(super) fn check_replay(
    request: impl Fn() -> ProgramRequest<'static>,
    admission: &Admission,
    layout: &MemoryLayout,
    cuts: &mut [ChunkCut],
) -> PipelineResult<()> {
    let mut pinned = request();
    pinned.ram = RamPlan::Pinned(12);
    let mut pins = Vec::new();
    let _ = pinned.scout_chunks(admission, |_, cut| {
        pins.push(cut.geometry().log_K_ram);
        Ok(())
    })?;
    assert_eq!(pins, [12, 12]);

    let mul = RecordType::M(MOpcode::MUL);
    for declaration in [DeclarationRule::Trial, DeclarationRule::Profile] {
        let stream = ProgramRequest {
            replay_cuts: Some((layout, cuts)),
            ..request()
        };
        let capacities = CapacityProfile::from_capacities([(mul, 1)])?;
        let profile = ChunkProfile {
            run: RunProfile::resolve(admission.selected_row(), stream.log_T, Some(capacities))?,
            declaration,
            trial: Default::default(),
        };
        let replay = replay_requests(
            stream,
            admission,
            StreamPurpose::Profiled(&profile),
            |event| {
                let ProofEvent::Chunk { index, records, .. } = event else {
                    return Ok(());
                };
                if index == 0 && declaration == DeclarationRule::Trial {
                    assert!(records.statement_words().eq([0]));
                } else {
                    let entry = records.get(mul).ok_or("missing reserved MUL entry")?;
                    let (count, words) = if index == 0 {
                        (0, [1, 262, 0])
                    } else {
                        (1, [1, 262, 1])
                    };
                    assert_eq!(
                        (entry.ty().id(), entry.capacity(), entry.count()),
                        (6, 1, Some(count))
                    );
                    assert!(records.statement_words().eq(words));
                }
                Ok(())
            },
        )?;
        assert_eq!(replay.len(), cuts.len());
    }
    cuts[1].counts[0] += 1;
    for (index, check) in [
        (0, "cutter chose a different end cycle"),
        (1, "record census"),
    ] {
        let mut stream = ProgramRequest {
            replay_cuts: Some((layout, cuts)),
            ..request()
        };
        if index == 0 {
            stream.log_T += 1;
            stream.ram = RamPlan::Automatic;
        }
        let mut verified = 0;
        let mut attempts = 0;
        let error = replay_requests(stream, admission, StreamPurpose::Recursive, |event| {
            match event {
                ProofEvent::Chunk { index, .. } => {
                    assert_eq!(verified, index);
                    verified += 1;
                }
                ProofEvent::NodeAttempt(_) => attempts += 1,
                _ => return Err("unexpected replay event before refusal".into()),
            }
            Ok(())
        })
        .err()
        .ok_or("accepted mismatched replay")?;
        let refusal = error.downcast::<CutRefusal>()?;
        assert_eq!((refusal.index, refusal.check.as_str()), (index, check));
        assert_eq!((verified, attempts), (index, 0));
    }
    Ok(())
}
