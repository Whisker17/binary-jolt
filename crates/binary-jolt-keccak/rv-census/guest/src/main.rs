#![cfg_attr(not(test), no_main)]

#[path = "../../entropy.rs"]
#[cfg(not(any(feature = "maintained", feature = "ledger", feature = "compact")))]
mod entropy;
#[cfg(not(test))]
use keccak_rv_verifier_guest::{envelope, outer};
#[cfg_attr(
    any(feature = "maintained", feature = "ledger", feature = "compact"),
    path = "runtime_maintained.rs"
)]
#[cfg(not(test))]
mod runtime;
#[cfg(test)]
#[path = "runtime/copy.rs"]
mod runtime_copy;

#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use binary_jolt_keccak::verify;
#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use binary_jolt_transcript::LaneKeccak;
#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use binary_jolt_verifier::verifier::{
    verify as verify_outer, ByteAdmission, Single, VerifyRequest,
};
#[cfg(all(
    not(test),
    any(
        feature = "ledger",
        not(any(feature = "maintained", feature = "compact"))
    )
))]
use envelope::PHASE_WORD;
#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use envelope::{byte_checksum, checksum, Input, MAGIC, SESSION, SUCCESS};
#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use jolt_transcript::verifier_transcript;
#[cfg(all(
    not(test),
    any(feature = "maintained", feature = "ledger", feature = "compact")
))]
use outer::Input;
#[cfg(all(
    not(test),
    not(any(feature = "maintained", feature = "ledger", feature = "compact"))
))]
use outer::Input as OuterInput;
#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use outer::{OUTER_MAGIC, OUTER_SUCCESS};
#[cfg(not(any(test, feature = "maintained", feature = "ledger", feature = "compact")))]
use runtime::Stats;

#[cfg(all(
    not(test),
    not(any(feature = "maintained", feature = "ledger", feature = "compact"))
))]
struct Verified {
    status: u64,
    k: usize,
    checksum: u64,
    before: Stats,
    after: Stats,
}

#[cfg(not(test))]
#[no_mangle]
#[cfg(not(any(feature = "maintained", feature = "ledger", feature = "compact")))]
pub extern "C" fn guest_main() -> ! {
    match run() {
        Ok(()) => runtime::finish(false),
        Err(code) => {
            runtime::output(0, code);
            runtime::census_abort()
        }
    }
}

#[cfg(all(
    not(test),
    any(feature = "maintained", feature = "ledger", feature = "compact")
))]
fn verify_trusted_input() -> Result<u64, u64> {
    const CONTEXTS: &[&[u8]] = include!(concat!(env!("OUT_DIR"), "/contexts.rs"));
    let bytes = runtime::input()?;
    for context in CONTEXTS {
        let input = match Input::parse(bytes, Some(context)) {
            Err(60) => continue,
            result => result?,
        };
        return input.verify_observed(|phase| {
            let _ = phase;
            #[cfg(feature = "ledger")]
            runtime::output(PHASE_WORD, phase as u64);
        });
    }
    Err(60)
}

#[no_mangle]
#[cfg(all(
    not(test),
    any(feature = "maintained", feature = "ledger", feature = "compact")
))]
pub extern "C" fn guest_main() -> ! {
    let receipt = verify_trusted_input();
    #[cfg(feature = "ledger")]
    {
        let stats = runtime::stats();
        for (index, word) in [
            stats.allocations,
            stats.reallocations,
            stats.deallocations,
            stats.live,
            stats.peak,
            stats.retained,
            stats.requested,
        ]
        .into_iter()
        .enumerate()
        {
            runtime::output(index + 2, word);
        }
    }
    runtime::output(0, receipt.unwrap_or(0));
    runtime::finish(false)
}

#[cfg(all(
    not(test),
    not(any(feature = "maintained", feature = "ledger", feature = "compact"))
))]
fn native(bytes: &[u8]) -> Result<Verified, u64> {
    let input = Input::parse(bytes)?;
    let before = runtime::stats();
    runtime::output(PHASE_WORD, 1);
    let mut transcript =
        verifier_transcript::<LaneKeccak>(&SESSION, &[input.k as u64, input.seed], &[]);
    let checked = verify(&mut transcript, &input.statement, &input.proof).map_err(|_| 30u64)?;
    transcript.check_eof().map_err(|_| 31u64)?;
    if checked != input.claims {
        return Err(32);
    }
    runtime::output(PHASE_WORD, 2);
    Ok(Verified {
        status: SUCCESS,
        k: input.k,
        checksum: checksum(&checked),
        before,
        after: runtime::stats(),
    })
}

#[cfg(all(
    not(test),
    not(any(feature = "maintained", feature = "ledger", feature = "compact"))
))]
fn complete_outer(bytes: &[u8]) -> Result<Verified, u64> {
    let input = OuterInput::parse(bytes, None)?;
    runtime::install_entropy(input.entropy.to_vec())?;
    let prepared = input.prepare()?;
    use binary_jolt_arith::keccak::KeccakNative;
    use binary_jolt_verifier::key::FamilyEntry;

    let families = &prepared.preprocessing.program().metadata().families;
    let k = FamilyEntry::keccak_exponents(families, prepared.header.exponents())
        .and_then(KeccakNative::from_slots)
        .map(|batch| usize::from(batch.n()))
        .ok_or(56u64)?;
    let before = runtime::stats();
    runtime::output(PHASE_WORD, 1);
    verify_outer(VerifyRequest::bytes(
        &prepared.preprocessing,
        &input.statement,
        input.proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map_err(|_| 58u64)?;
    runtime::output(PHASE_WORD, 2);
    Ok(Verified {
        status: OUTER_SUCCESS,
        k,
        checksum: byte_checksum(bytes),
        before,
        after: runtime::stats(),
    })
}

#[cfg(all(
    not(test),
    not(any(feature = "maintained", feature = "ledger", feature = "compact"))
))]
fn run() -> Result<(), u64> {
    runtime::output(PHASE_WORD, 0);
    let bytes = runtime::input()?;
    let verified = match bytes.get(8..16) {
        Some(magic) if magic == MAGIC => native(bytes)?,
        Some(magic) if magic == OUTER_MAGIC => complete_outer(bytes)?,
        _ => return Err(59),
    };
    let after = verified.after;
    let before = verified.before;
    let (stack_top, heap_end) = runtime::bounds();
    for (i, word) in [
        verified.status,
        verified.k as u64,
        after.allocations,
        after.reallocations,
        after.deallocations,
        after.live,
        after.peak,
        after.retained,
        after.requested,
        before.retained,
        after.allocations - before.allocations,
        after.deallocations - before.deallocations,
        stack_top,
        heap_end,
    ]
    .into_iter()
    .enumerate()
    {
        runtime::output(i, word);
    }
    runtime::output(15, verified.checksum);
    runtime::output(16, runtime::entropy_consumed());
    runtime::output(PHASE_WORD, 3);
    Ok(())
}
