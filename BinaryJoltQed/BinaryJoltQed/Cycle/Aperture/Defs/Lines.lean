import BinaryJoltQed.Bytecode.Table.Configuration

/-!
# The check that keeps indirect jumps off bytecode rows with odd PCs

Under a configuration with `ap`, rows past the text extent sit at odd PCs. Rust then adds one
control check to the indirect-jump variants `JALR` and `JALR_X0`. Bit 0 of the next PC must be
zero. The check is `crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL`, which
`crates/binary-jolt-arith/src/decode.rs::line` applies. It keeps an indirect jump off the odd-PC
rows. `Cycle/Aperture/Proofs/Lines.lean` proves that every other line is the same with and
without `ap`.

## Main definitions

* `jalrControl`: the control form of `JALR` and `JALR_X0` under `ap`.
* `isJalr`: the two indirect-jump variants.
* `withoutAp`: a configuration with the same `m`, `zicclsm` and `zbc` and without `ap`.
-/

namespace BinaryJoltQed.Full

open BinaryJoltQed.Bytecode

/-- The control form of `JALR` and `JALR_X0` under `ap`: bit 0 of the next PC, placed at control
bit 2. The lane relation requires the control word to be zero. Rust:
`crates/binary-jolt-arith/src/decode.rs::JALR_CONTROL`. -/
def jalrControl : Form :=
  [⟨.NextPC, 0, 2, 1, false⟩]

/-- Whether a variant is one of the two indirect-jump variants, `JALR` and its destination-zero
form `JALR_X0`. These are the variants whose line `ap` changes
(`crates/binary-jolt-arith/src/decode.rs::line`). -/
def isJalr : Variant → Bool
  | .JALR => true
  | .JALR_X0 => true
  | _ => false

/-- The configuration `cfg` without the three add-ons that set `ap`: Xgf128, Xkeccak and Xbigint.
It keeps `m`, `zicclsm` and `zbc`. This is a model representative, not a configuration that Rust
builds. It serves to compare lines with and without `ap`, whose flag
`crates/binary-jolt-arith/src/configuration/port.rs::Configuration::ap` reads only these three
add-ons. -/
def withoutAp (cfg : Configuration) : Configuration :=
  { cfg with
    xgf128 := false
    xkeccak := false
    xbigint := false }

end BinaryJoltQed.Full
