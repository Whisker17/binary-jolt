use super::*;

pub(crate) fn check_memory_projection<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    endpoint_fields: usize,
    table: &PhaseTable,
    phases: &[Phase],
) -> Result<(), Box<dyn Error>> {
    use super::super::{project_joint, visit_scheduled, RecordChoice, Window};
    use crate::bitz::plan::BIGINT_CLASSES;

    let placed = checked
        .families()
        .bigint_placement()
        .map_or(&[][..], |placed| placed.classes());
    let classes = placed
        .iter()
        .map(MemoryClass::placed)
        .collect::<Result<Vec<_>, _>>()?;
    let mut axes = vec![vec![RecordChoice::ABSENT]; BIGINT_CLASSES];
    for class in &classes {
        let axis = axes.get_mut(class.ordinal).ok_or("invalid class ordinal")?;
        axis.clear();
        axis.push(RecordChoice {
            height: Some(class.height),
            cycles: class.live,
            through: class.live,
        });
    }
    let domain = DomainSlice {
        axes,
        available_cycles: 1u64 << checked.log_T(),
    };
    let descriptor = checked.families();
    let schedule = checked.port_families().schedule();
    let committed = matches!(checked.program_shape(), ProgramShape::Committed(_));
    let hosting = Hosting::of_descriptor(descriptor)?.with_port_schedule(schedule);
    let ingress = PhaseTable::memory_ingress(descriptor.layout(), checked.role(), &hosting)?;
    MemoryIngress::new(&ingress, RoundBatch::Read, None)?.check_read(phases)?;
    let projection =
        MemoryProjection::for_placement(descriptor, checked.role(), schedule, committed)?;
    if projection.fields + classes.iter().map(|class| class.fields).sum::<usize>()
        != BytecodeAddressValues::elements(committed) + endpoint_fields
    {
        return Err("Bytecode projection differs from verifier endpoint counts".into());
    }
    let mut realized = RealizedRun::default();
    let _ = project_joint(
        &domain,
        Window::Memory(&projection, &classes),
        &mut realized,
    )?;
    let bytecode = |event: &&PricedEvent| {
        matches!(
            event.site,
            EventSite::Rounds {
                batch: RoundBatch::Bytecode,
                ..
            }
        )
    };
    let mut concrete = Vec::new();
    visit_scheduled(table, |event| concrete.push(event));
    if !realized
        .0
        .iter()
        .filter(bytecode)
        .eq(concrete.iter().filter(bytecode))
    {
        return Err("Bytecode projection differs from verifier rounds".into());
    }
    let parameters = realized
        .0
        .iter()
        .find(|event| event.site == EventSite::Phase(Some(PhaseSite::Ports)));
    let recorded_ports = phases.iter().find(|phase| phase.name == "Ports");
    match (parameters, recorded_ports) {
        (Some(event), Some(phase)) if event.matches_recorded(phase) => {}
        (None, None) => {}
        _ => return Err("Bytecode port projection differs from the recorded parameters".into()),
    }
    Ok(())
}

#[derive(Default)]
struct RealizedRun(Vec<PricedEvent>);

impl ProjectionSink for RealizedRun {
    fn edge(&mut self, _from: StateId, _to: StateId, run: &[PricedEvent]) {
        self.0.extend_from_slice(run);
    }

    fn accept(&mut self, _end: StateId) {}
}
