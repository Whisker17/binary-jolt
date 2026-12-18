use super::super::replay_verifier;
use super::*;

impl CudaSession<'_> {
    pub(in crate::backend) fn check_port_admission<
        S: BitsCommitmentProver,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        channels: (&mut T, &mut VectorProver, &mut WireOutput),
        inputs: MemoryReadInputs<'_>,
    ) -> Result<Output, BinaryJoltProverError> {
        let _ = self.memory_programs(checked, true).map_err(device_error)?;
        let layouts = self.shape.memory_layouts_for(checked.families());
        let read = layouts
            .read
            .as_ref()
            .ok_or_else(|| device_error(shape_error()))?;
        let proof = kernels.session().proof_scope();
        let _lease = read.stage_ports(self, kernels, &inputs)?;
        let (ports, build) = admit(self, read, checked, proof, channels.0, &inputs)?
            .and_then(|route| route.ports)
            .ok_or_else(|| device_error(shape_error()))?;
        assert!(inputs.port_prefix.is_some());
        let bit = &inputs.router_slots.x[..6];
        let mut replay = replay_verifier(channels.0.integer_prover_transcript());
        let prepared = prepare_memory_read(
            checked,
            &mut replay,
            &mut channels.1.clone(),
            inputs.router_slots,
            inputs.memory.clone(),
            inputs.router_cycles,
        )?;
        assert!(prepared.batch.registers_read_checking.has_pair_reads());
        let kind = read.registers.member();
        let candidate = schedule(
            &prepared.batch,
            &prepared.claims,
            &prepared.challenges,
            kind,
        )
        .map_err(device_error)?
        .ok_or_else(|| device_error(shape_error()))?;
        assert!(
            read.batches[usize::from(prepared.batch.ram_output_check.is_some())]
                .fits(&candidate.schedule, &candidate.members)
        );
        {
            let source = read
                .source
                .audit_registers(self, kernels, inputs.witness, bit)?;
            let registers = read.prepare_registers(self.context(), checked, &prepared)?;
            let _member = registers.bind(&read.registers, &source)?;
        }
        let output = CpuBackend.memory_read_stream(checked, kernels, channels, inputs)?;
        let native = output.claims.native_values();
        let values = wire_values(&candidate.routes, kind, &native)
            .ok_or_else(|| device_error(shape_error()))?;
        assert!(values.pair.is_some());
        assert_eq!(
            MemoryReadBatchOutputClaims::from_wire(&values).native_values(),
            native
        );
        // Only the projection metadata crosses this boundary in the admission test.
        let address = output.a_ram()?;
        ports
            .publish(proof, build.layout_for_test(), address)
            .map_err(device_error)?;
        assert!(ports.ready(proof).map_err(device_error)?);
        assert!(ports
            .take_value(proof, address, bit)
            .map_err(device_error)?
            .is_some());
        Ok(output)
    }
}
