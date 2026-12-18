use std::sync::{Mutex, OnceLock};

use binary_jolt_isa::SourceTraceError;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_program::execution::{JoltProgram, TraceInputs};

use super::TranspileError;
use crate::source_trace::{ram::RamWords, SourceCpu};

pub(super) fn checked_device(inputs: &TraceInputs) -> Result<JoltDevice, TranspileError> {
    Ok(JoltDevice::try_with_io(
        &inputs.memory_config,
        &inputs.inputs,
        &inputs.trusted_advice,
        &inputs.untrusted_advice,
    )?)
}

#[derive(Default)]
pub(super) struct ImageCache {
    image: OnceLock<LoadedImage>,
    loading: Mutex<()>,
}

impl ImageCache {
    fn primary(
        &self,
        program: &JoltProgram,
        memory_config: MemoryConfig,
        memory_init: &[(u64, u8)],
    ) -> Result<&LoadedImage, TranspileError> {
        if let Some(image) = self.image.get() {
            return Ok(image);
        }
        let _guard = self.loading.lock().map_err(|_| TranspileError::Producer)?;
        if let Some(image) = self.image.get() {
            return Ok(image);
        }
        let image = LoadedImage::new(program, memory_config, memory_init)?;
        Ok(self.image.get_or_init(|| image))
    }

    pub(super) fn preload(
        &self,
        program: &JoltProgram,
        memory_config: MemoryConfig,
        memory_init: &[(u64, u8)],
    ) -> Result<(), TranspileError> {
        if !self
            .primary(program, memory_config, memory_init)?
            .admits(&memory_config)
        {
            return Err(TranspileError::TraceLog(
                "native image already has a different memory configuration",
            ));
        }
        Ok(())
    }

    pub(super) fn instantiate(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        device: JoltDevice,
        memory_init: &[(u64, u8)],
    ) -> Result<SourceCpu, TranspileError> {
        let image = self.primary(program, inputs.memory_config, memory_init)?;
        if image.admits(&inputs.memory_config) {
            Ok(image.instantiate(device, inputs.advice_tape))
        } else {
            Ok(
                LoadedImage::new(program, inputs.memory_config, memory_init)?
                    .instantiate(device, inputs.advice_tape),
            )
        }
    }

    pub(super) fn instantiate_preloaded(
        &self,
        inputs: TraceInputs,
    ) -> Result<SourceCpu, TranspileError> {
        let image = self.image.get().ok_or(TranspileError::TraceLog(
            "native RAM image was not preloaded",
        ))?;
        if !image.admits(&inputs.memory_config) {
            return Err(TranspileError::TraceLog(
                "inputs differ from the preloaded memory configuration",
            ));
        }
        Ok(image.instantiate(checked_device(&inputs)?, inputs.advice_tape))
    }
}

/// Each run starts at the ELF entry with a copy of its validated RAM prefix.
struct LoadedImage {
    memory_config: MemoryConfig,
    entry: u64,
    words: Vec<u64>,
    capacity: usize,
}

impl LoadedImage {
    fn new(
        program: &JoltProgram,
        memory_config: MemoryConfig,
        memory_init: &[(u64, u8)],
    ) -> Result<Self, SourceTraceError> {
        let (entry, words) = RamWords::load(program, &memory_config, memory_init)?;
        let (ram, touched) = words.flat_parts();
        Ok(Self {
            memory_config,
            words: ram[..touched].to_vec(),
            capacity: ram.len(),
            entry,
        })
    }

    fn admits(&self, memory_config: &MemoryConfig) -> bool {
        self.memory_config == *memory_config
    }

    /// The device must use the memory configuration admitted by the image.
    fn instantiate(&self, device: JoltDevice, advice_tape: Option<Vec<u8>>) -> SourceCpu {
        let mut ram = vec![0; self.capacity];
        ram[..self.words.len()].copy_from_slice(&self.words);
        SourceCpu::from_device(
            self.entry,
            RamWords::from_flat(ram, self.words.len()),
            device,
            advice_tape,
        )
    }
}
