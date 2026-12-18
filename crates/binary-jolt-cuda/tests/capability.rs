use std::{env, error::Error, io::Write};

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_cuda::CapabilityMiss;

#[path = "../examples/gpu_stage_audit/preflight.rs"]
mod preflight;

// keep: (a) preflight every proof route and guest, including profiles the device refuses
#[test]
fn gate_and_guest_preflight() -> Result<(), Box<dyn Error>> {
    let gate = env::var("BINARY_JOLT_BYTEGATE").ok();
    preflight::visit(gate.as_deref(), |name, ingress, config, result| {
        let supported = [Configuration::RV64I, Configuration::RV64I.with(Addon::M)]
            .into_iter()
            .any(|base| config == base || config == base.with(Addon::Zbc));
        assert_eq!(
            result.is_ok(),
            supported,
            "{name} {ingress} {config}: {result:?}"
        );
        let valid = match result {
            Ok(()) => true,
            Err(CapabilityMiss::KeccakLink { short, sponge }) => {
                ingress == "whole" && config.xkeccak() && (short || sponge)
            }
            Err(CapabilityMiss::Configuration { configuration }) => {
                configuration == config && (config.xgf128() || config.xbigint())
            }
            Err(CapabilityMiss::ZicclsmControl { configuration }) => {
                configuration == config && config.zicclsm()
            }
            Err(CapabilityMiss::SharedChainTicks { configuration }) => {
                configuration == config && config.xkeccak() && (config.m() || config.xbigint())
            }
            Err(CapabilityMiss::IntegerRecords { configuration }) => {
                configuration == config && config.m()
            }
            Err(_) => false,
        };
        assert!(valid, "{name} {ingress} {config}: {result:?}");
        writeln!(
            std::io::stderr(),
            "{name} {ingress} {} {result:?}",
            config.mask()
        )?;
        Ok(())
    })
}
