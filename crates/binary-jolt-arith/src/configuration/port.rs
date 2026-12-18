use binary_jolt_isa::PortFixture as DecoderFixture;

use super::Configuration;

/// Decoder selection for a configuration whose Keccak or Xbigint calls use ports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortFixture {
    configuration: Configuration,
    decoder: DecoderFixture,
}

impl PortFixture {
    /// At least one of the two port families must be enabled.
    pub const fn new(configuration: Configuration) -> Option<Self> {
        let Some(decoder) = DecoderFixture::new(configuration.source_profile()) else {
            return None;
        };
        Some(Self {
            configuration,
            decoder,
        })
    }

    /// Instruction add-ons used for source and family admission.
    pub const fn configuration(self) -> Configuration {
        self.configuration
    }

    pub const fn decoder(self) -> DecoderFixture {
        self.decoder
    }

    pub const fn min_log_ram(self) -> usize {
        self.configuration.min_log_ram()
    }

    pub fn register_names(self) -> impl Iterator<Item = u8> {
        self.configuration.register_names()
    }
}

impl Configuration {
    /// Whether the bytecode aperture provides an Exit lane for continuation padding.
    pub const fn ap(self) -> bool {
        self.xgf128() || self.port_calls()
    }

    /// Whether an instruction family has advice rows.
    pub const fn adv(self) -> bool {
        self.m() || self.zbc() || self.xgf128() || self.port_calls()
    }

    /// Retired capture convention: no configuration admits the capture
    /// ROM, `CAPADDR`/`CAPRET` or the hidden registers x32, x34 and x36.
    /// Zicclsm executes a straddle as one fused cycle with port records.
    pub const fn capture(self) -> bool {
        false
    }

    /// Whether Keccak or Xbigint calls lower to one `ADVICE` port row.
    pub const fn port_calls(self) -> bool {
        self.xkeccak() || self.xbigint()
    }
}

#[cfg(test)]
mod tests;
