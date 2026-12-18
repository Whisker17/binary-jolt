#[cfg(feature = "scoped-eth")]
#[path = "xbigint_caller/replay.rs"]
mod replay;
#[cfg(feature = "scoped-eth")]
pub mod xbigint_caller;

#[cfg(feature = "scoped-eth")]
use binary_jolt_recursion::PipelineResult;
#[cfg(feature = "scoped-eth")]
use xbigint_caller::Args;

#[cfg(feature = "scoped-eth")]
fn main() -> PipelineResult<()> {
    let args = Args::parse(true)?;
    let inputs = args.load()?;
    replay::run(&inputs, &args)
}

#[cfg(not(feature = "scoped-eth"))]
#[expect(
    clippy::print_stderr,
    reason = "the example reports its required feature"
)]
fn main() {
    eprintln!("xbigint_caller_replay needs --features scoped-eth");
    std::process::exit(2);
}
