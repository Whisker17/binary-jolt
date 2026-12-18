#[cfg(feature = "scoped-eth")]
#[path = "xbigint_caller/produce.rs"]
mod produce;
#[cfg(feature = "scoped-eth")]
pub mod xbigint_caller;

#[cfg(feature = "scoped-eth")]
use binary_jolt_recursion::PipelineResult;
#[cfg(feature = "scoped-eth")]
use xbigint_caller::Args;

#[cfg(feature = "scoped-eth")]
fn main() -> PipelineResult<()> {
    let args = Args::parse(false)?;
    let inputs = args.load()?;
    produce::run(&inputs, &args.out)
}

#[cfg(not(feature = "scoped-eth"))]
#[expect(
    clippy::print_stderr,
    reason = "the example reports its required feature"
)]
fn main() {
    eprintln!("xbigint_caller_prove needs --features scoped-eth");
    std::process::exit(2);
}
