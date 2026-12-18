//! The two-round address scan message shared by the RAM and register read checks.

use jolt_field::F128;

/// The eight sums of a scan covering two address rounds, X the lower address
/// bit and Y the one above. A read of weight `A` at cell `c`, whose X and Y bits
/// `(a0, a1)` index its corner `a0 + 2*a1`, adds `A*M[c]` to its corner's sum
/// `D_00`, `D_10` or `D_01`, `A*M[c ^ 1]` to `EXy` where Y = y, `A*M[c ^ 2]` to
/// `EYx` where X = x, and `A*M[c ^ 3]` to `CROSS`; `M` is the memory before
/// the read.
///
/// `first()` returns round X's scan sums `[D_00 + D_01, EX0 + EX1]`. After binding
/// X = r, `second(r)` returns round Y's,
/// `c0' = D_00 + r*EX0 + r^2*(D_00 + D_10 + EX0)` and
/// `c1' = EY0 + r*CROSS + r^2*(EY0 + EY1 + CROSS)`.
/// With occupied ports, the RAM scan also collects the fourth corner `D_11`, and
/// `diagonal` sums native and port reads against memory history.
/// `RamCore::address_round` adds any protection term to the diagonal, first
/// checks the claim against `diagonal + c1 + c2 + c3` from the port message, and
/// then builds the round polynomial with quadratic coefficient
/// `diagonal + cross + c2`.
pub(crate) struct PackedMessage(pub(crate) [F128; 8]);
impl PackedMessage {
    pub(crate) const D_00: usize = 0;
    pub(crate) const D_10: usize = 1;
    pub(crate) const D_01: usize = 2;
    pub(crate) const EX0: usize = 3;
    pub(crate) const EX1: usize = 4;
    pub(crate) const EY0: usize = 5;
    pub(crate) const EY1: usize = 6;
    pub(crate) const CROSS: usize = 7;

    pub(crate) fn first(&self) -> [F128; 2] {
        [
            self.0[Self::D_00] + self.0[Self::D_01],
            self.0[Self::EX0] + self.0[Self::EX1],
        ]
    }
    pub(crate) fn diagonal(&self, d11: F128, challenge: Option<F128>) -> F128 {
        let d00 = self.0[Self::D_00];
        let d10 = self.0[Self::D_10];
        let d01 = self.0[Self::D_01];
        let Some(r) = challenge else {
            return d00 + d10 + d01 + d11;
        };
        let x0 = self.0[Self::EX0];
        let x1 = self.0[Self::EX1];
        d00 + d01 + r * (x0 + x1) + r * r * (d00 + d10 + d01 + d11 + x0 + x1)
    }

    pub(crate) fn second(self, challenge: F128) -> [F128; 2] {
        let d00 = self.0[Self::D_00];
        let d10 = self.0[Self::D_10];
        let ex0 = self.0[Self::EX0];
        let ey0 = self.0[Self::EY0];
        let ey1 = self.0[Self::EY1];
        let cross = self.0[Self::CROSS];
        let square = challenge * challenge;
        [
            d00 + challenge * ex0 + square * (d00 + d10 + ex0),
            ey0 + challenge * cross + square * (ey0 + ey1 + cross),
        ]
    }
}
