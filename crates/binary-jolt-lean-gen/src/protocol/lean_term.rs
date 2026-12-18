//! Lean terms for the verifier's id values and claim expressions.
//!
//! An id value is rendered from its derived `Debug` text, the same text that names the Lean
//! constructors in `Protocol/Catalogue/Ids.lean` (`id_enum::tag`): a variant becomes its lowerCamelCase
//! constructor with dot notation, a payload becomes constructor arguments, and a struct (only
//! `OpeningId`) becomes an anonymous constructor with its fields in declaration order. Lean
//! elaborates every rendered term against the generated inductives, so a rendering that does
//! not match them fails to build.

use std::collections::BTreeMap;
use std::fmt::Debug;

use binary_jolt_verifier::ids::{ChallengeId, DerivedId, OpeningId};
use jolt_claims::Source;

use super::id_enum::lower_camel;

/// A recursive-descent reader of derived `Debug` text.
struct Reader<'a> {
    text: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn skip_spaces(&mut self) {
        while self.peek() == Some(b' ') {
            self.at += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.skip_spaces();
        if self.peek() == Some(byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(format!(
                "expected `{}` at byte {} of {:?}",
                char::from(byte),
                self.at,
                String::from_utf8_lossy(self.text)
            ))
        }
    }

    fn word(&mut self) -> Result<String, String> {
        self.skip_spaces();
        let start = self.at;
        while self
            .peek()
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            self.at += 1;
        }
        if start == self.at {
            return Err(format!(
                "expected a name or number at byte {start} of {:?}",
                String::from_utf8_lossy(self.text)
            ));
        }
        Ok(String::from_utf8_lossy(&self.text[start..self.at]).into_owned())
    }

    /// One value: a number, a unit variant, a tuple variant or a struct.
    fn value(&mut self) -> Result<String, String> {
        let word = self.word()?;
        if word.bytes().all(|byte| byte.is_ascii_digit()) {
            return Ok(word);
        }
        self.skip_spaces();
        match self.peek() {
            Some(b'(') => {
                self.at += 1;
                let mut args = vec![self.value()?];
                self.skip_spaces();
                while self.peek() == Some(b',') {
                    self.at += 1;
                    args.push(self.value()?);
                    self.skip_spaces();
                }
                self.expect(b')')?;
                Ok(format!("(.{} {})", lower_camel(&word), args.join(" ")))
            }
            Some(b'{') => {
                self.at += 1;
                let mut fields = Vec::new();
                loop {
                    let _field = self.word()?;
                    self.expect(b':')?;
                    fields.push(self.value()?);
                    self.skip_spaces();
                    if self.peek() == Some(b',') {
                        self.at += 1;
                    } else {
                        break;
                    }
                }
                self.expect(b'}')?;
                Ok(format!("⟨{}⟩", fields.join(", ")))
            }
            _ => Ok(format!(".{}", lower_camel(&word))),
        }
    }
}

/// The Lean term of an id value, elaborated against its expected type.
pub(crate) fn lean_id<T: Debug>(value: &T) -> Result<String, String> {
    let text = format!("{value:?}");
    let mut reader = Reader {
        text: text.as_bytes(),
        at: 0,
    };
    let term = reader.value()?;
    reader.skip_spaces();
    if reader.at == text.len() {
        Ok(term)
    } else {
        Err(format!("trailing text in {text:?}"))
    }
}

/// Lean terms of the ids of one expression kind, checked to be distinct for distinct ids.
pub(crate) struct Names<T> {
    by_term: BTreeMap<String, T>,
}

impl<T> Default for Names<T> {
    fn default() -> Self {
        Self {
            by_term: BTreeMap::new(),
        }
    }
}

impl<T: Debug + Copy + Eq> Names<T> {
    /// The Lean term of `value`; fails when another id already has the same term.
    pub(crate) fn name(&mut self, value: T) -> Result<String, String> {
        let term = lean_id(&value)?;
        match self.by_term.get(&term) {
            Some(other) if *other != value => {
                Err(format!("{other:?} and {value:?} both render as `{term}`"))
            }
            Some(_) | None => {
                let _ = self.by_term.insert(term.clone(), value);
                Ok(term)
            }
        }
    }
}

/// Lean terms of every opening, derived id and challenge seen so far.
#[derive(Default)]
pub(crate) struct IdNames {
    pub(crate) openings: Names<OpeningId>,
    pub(crate) derived: Names<DerivedId>,
    pub(crate) challenges: Names<ChallengeId>,
}

impl IdNames {
    /// The Lean `Source` term of one factor.
    pub(crate) fn source(
        &mut self,
        factor: Source<OpeningId, DerivedId, ChallengeId>,
    ) -> Result<String, String> {
        Ok(match factor {
            Source::Opening(o) => format!(".opening {}", self.openings.name(o)?),
            Source::Derived(d) => format!(".derived {}", self.derived.name(d)?),
            Source::Challenge(c) => format!(".challenge {}", self.challenges.name(c)?),
        })
    }
}

#[cfg(test)]
mod tests {
    use binary_jolt_verifier::ids::{
        CommittedPolynomial, PolynomialId, RelationId, Router, RouterCycleDerived,
    };

    use super::*;

    #[test]
    fn lean_id_renders_payloads_and_structs() {
        let opening = OpeningId {
            polynomial: PolynomialId::Committed(CommittedPolynomial::Column(3)),
            relation: RelationId::BitsReduction,
        };
        assert_eq!(
            lean_id(&opening).ok().as_deref(),
            Some("⟨(.committed (.column 3)), .bitsReduction⟩")
        );
        let derived = DerivedId::RouterCycle(Router::Variant, RouterCycleDerived::WordWeight(2));
        assert_eq!(
            lean_id(&derived).ok().as_deref(),
            Some("(.routerCycle .variant (.wordWeight 2))")
        );
    }
}
