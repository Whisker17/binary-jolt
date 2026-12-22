//! Per-child verifier advice. Only the node transport enters these scopes.
//! The sampler checks the certificate and consumes every byte. Placement and
//! scheduling remain canonical functions of the admitted inputs.

use crate::bitz::prime::{with_certified_prime, MAX_ADVICE_BYTES};
use crate::join::union::ChildKind;

const MAGIC: [u8; 4] = *b"BJA1";
const HEADER: usize = 6;
pub const MAX_CHILD_ADVICE_BYTES: usize = 1 << 20;

#[derive(Clone, Copy)]
struct Site {
    tag: [u8; 2],
    limit: usize,
}

impl Site {
    const fn new(tag: [u8; 2], limit: usize) -> Self {
        Self { tag, limit }
    }

    /// Returns None without modifying the stream if either limit would be exceeded.
    #[cfg(not(target_os = "zkvm"))]
    fn append(self, stream: &mut Vec<u8>, payload: &[u8]) -> Option<()> {
        let len = u32::try_from(payload.len()).ok()?;
        let prefix = if stream.is_empty() { MAGIC.len() } else { 0 };
        let available = MAX_CHILD_ADVICE_BYTES.checked_sub(stream.len())?;
        if payload.is_empty()
            || payload.len() > self.limit
            || payload.len() > available.checked_sub(prefix + HEADER)?
        {
            return None;
        }
        if stream.is_empty() {
            stream.extend_from_slice(&MAGIC);
        }
        stream.extend_from_slice(&self.tag);
        stream.extend_from_slice(&len.to_le_bytes());
        stream.extend_from_slice(payload);
        Some(())
    }
}

/// A child with no advice uses the empty stream. A nonempty stream must
/// contain at least one frame after the version prefix.
struct Frames<'a>(&'a [u8]);

impl<'a> Frames<'a> {
    fn new(bytes: &'a [u8]) -> Option<Self> {
        if bytes.is_empty() {
            return Some(Self(bytes));
        }
        if bytes.len() > MAX_CHILD_ADVICE_BYTES {
            return None;
        }
        let rest = bytes.strip_prefix(&MAGIC)?;
        (!rest.is_empty()).then_some(Self(rest))
    }

    fn take(&mut self, site: Site) -> Option<&'a [u8]> {
        let (&[a, b, l0, l1, l2, l3], rest) = self.0.split_first_chunk::<HEADER>()?;
        let length = u32::from_le_bytes([l0, l1, l2, l3]) as usize;
        if [a, b] != site.tag || length == 0 || length > site.limit {
            return None;
        }
        let (payload, tail) = rest.split_at_checked(length)?;
        self.0 = tail;
        Some(payload)
    }

    fn finished(self) -> bool {
        self.0.is_empty()
    }
}

fn prime(kind: ChildKind) -> Site {
    let tag = match kind {
        ChildKind::Base => *b"BP",
        ChildKind::Recursive => *b"RP",
    };
    Site::new(tag, MAX_ADVICE_BYTES)
}

#[cfg(not(target_os = "zkvm"))]
pub fn record_verifier_advice<R, E>(
    kind: ChildKind,
    invalid: E,
    verify: impl FnOnce() -> Result<R, E>,
) -> Result<(R, Vec<u8>), E> {
    use crate::bitz::prime::record_prime_advice;
    let (result, certificate) = record_prime_advice(verify)?;
    let mut stream = Vec::new();
    if !certificate.is_empty() {
        prime(kind)
            .append(&mut stream, &certificate)
            .ok_or(invalid)?;
    }
    Ok((result, stream))
}

pub fn with_certified_advice<R, E>(
    kind: ChildKind,
    bytes: &[u8],
    invalid: E,
    verify: impl FnOnce() -> Result<R, E>,
) -> Result<R, E> {
    let Some(mut frames) = Frames::new(bytes) else {
        return Err(invalid);
    };
    let certificate = if bytes.is_empty() {
        &[][..]
    } else {
        let Some(payload) = frames.take(prime(kind)) else {
            return Err(invalid);
        };
        payload
    };
    if !frames.finished() {
        return Err(invalid);
    }
    with_certified_prime(certificate, invalid, verify)
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) Frame order, exact payload sizes, stream exhaustion and both caps are mandatory.
    #[test]
    #[expect(clippy::indexing_slicing, reason = "fixed offsets in two known frames")]
    fn record_and_replay_roundtrip_and_tamper_rejection() {
        let first = Site::new(*b"AA", 9);
        let second = Site::new(*b"BB", 5);
        let replay = |bytes: &[u8]| {
            let mut frames = Frames::new(bytes)?;
            let a = u64::from_le_bytes(frames.take(first)?.try_into().ok()?);
            let b: [u8; 5] = frames.take(second)?.try_into().ok()?;
            frames.finished().then_some((a, b))
        };
        let mut advice = Vec::new();
        assert!(first.append(&mut advice, &42u64.to_le_bytes()).is_some());
        assert!(second.append(&mut advice, b"hello").is_some());
        assert_eq!(replay(&advice), Some((42, *b"hello")));
        for cut in 0..advice.len() {
            assert!(replay(&advice[..cut]).is_none());
        }
        for offset in [0, 4, 5, 6, 18, 19, 20] {
            let mut changed = advice.clone();
            changed[offset] ^= 1;
            assert!(replay(&changed).is_none());
        }
        let mut swapped = advice.clone();
        swapped[4..].rotate_left(14);
        assert!(replay(&swapped).is_none());
        let mut extra = Vec::new();
        assert!(first.append(&mut extra, &[0; 9]).is_some());
        assert!(second.append(&mut extra, b"hello").is_some());
        assert!(replay(&extra).is_none());
        assert!(first.append(&mut advice, &[0; 10]).is_none());
        assert!(first.append(&mut advice, &[]).is_none());
        assert!(first.append(&mut advice, &[0; 8]).is_some());
        assert!(replay(&advice).is_none());
        assert!(Frames::new(&MAGIC).is_none());
        assert!(Frames::new(&[]).is_some_and(Frames::finished));
        let mut full = MAGIC.to_vec();
        full.resize(MAX_CHILD_ADVICE_BYTES, 0);
        assert!(Frames::new(&full).is_some());
        assert!(first.append(&mut full, &[1]).is_none());
        full.push(1);
        assert!(Frames::new(&full).is_none());
    }

    // keep: (e) Only prime certificates may enter the child verifier.
    #[test]
    fn placement_advice_is_rejected_before_verification() {
        let mut bytes = Vec::new();
        assert!(Site::new(*b"PL", 1).append(&mut bytes, &[1]).is_some());
        let mut entered = false;
        let result = with_certified_advice(ChildKind::Base, &bytes, (), || {
            entered = true;
            Ok(())
        });
        assert!(result.is_err() && !entered);
    }
}
