//! The description of one Rust id enum as a Lean inductive, and the macro that builds it from
//! an exhaustive `match`.

use std::fmt::Debug;

/// Whether a constructor is used on the base path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    /// Used on the base path: public program, Single proof, aligned `rv64i`, no advice, no
    /// add-ons.
    Base,
    /// Used only by committed-program mode, continuations, advice or an add-on.
    Outside,
}

/// One Lean constructor.
pub(crate) struct Ctor {
    /// The lowerCamelCase Lean name, from the Rust variant name.
    pub(crate) name: String,
    /// The Lean binders of the payload, empty for a variant without payload.
    pub(crate) binders: &'static str,
    /// The constructor's docstring.
    pub(crate) doc: &'static str,
    /// Whether the base path uses it.
    pub(crate) scope: Scope,
}

/// One Rust id enum and its Lean constructors in Rust declaration order.
pub(crate) struct IdEnum {
    /// The Rust and Lean type name.
    pub(crate) name: &'static str,
    /// The inductive's docstring.
    pub(crate) doc: &'static str,
    /// The constructors.
    pub(crate) ctors: Vec<Ctor>,
}

/// The Rust name of a listed id enum, used to file base-path tags under their enum.
pub(crate) trait Named {
    const NAME: &'static str;
}

/// The pattern that matches one variant: the unit path, or the tuple variant with any payload.
macro_rules! ctor_pattern {
    ($ty:ident $variant:ident) => {
        $ty::$variant
    };
    ($ty:ident $variant:ident ($($sample:expr),+)) => {
        $ty::$variant(..)
    };
}

/// Lists the variants of a Rust id enum with an exhaustive `match` that has no wildcard arm.
///
/// Each entry names a variant (with a sample payload for tuple variants), its scope, the Lean
/// binders of its payload and its docstring. The generated function matches every listed
/// variant, so a new Rust variant stops this crate from compiling until it is listed; the
/// sample values give the list itself, and `build` checks that they follow declaration order.
macro_rules! id_enum {
    ($function:ident, $ty:ident, $doc:literal, {
        $( $variant:ident $( ( $($sample:expr),+ ) )? => $scope:ident, $binders:literal, $ctor_doc:literal; )+
    }) => {
        impl $crate::protocol::id_enum::Named for $ty {
            const NAME: &'static str = stringify!($ty);
        }

        pub(crate) fn $function() -> Result<$crate::protocol::id_enum::IdEnum, String> {
            use $crate::protocol::id_enum::Scope;
            fn describe(value: $ty) -> (Scope, &'static str, &'static str) {
                match value {
                    $( $crate::protocol::id_enum::ctor_pattern!($ty $variant $( ( $($sample),+ ) )?) => (Scope::$scope, $binders, $ctor_doc), )+
                }
            }
            let values = [ $( $ty::$variant $( ( $($sample),+ ) )? ),+ ];
            $crate::protocol::id_enum::build(stringify!($ty), $doc, &values, describe)
        }
    };
}
pub(crate) use {ctor_pattern, id_enum};

/// The Rust variant name of `value`: its `Debug` text up to the payload.
pub(crate) fn variant_name<T: Debug>(value: &T) -> String {
    let debug = format!("{value:?}");
    debug
        .split(['(', ' ', '{'])
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// The lowerCamelCase form of a PascalCase name: a leading run of capitals is lowered, except
/// its last capital when a lowercase letter follows (`PCPlusImm` becomes `pcPlusImm`, `NextPC`
/// becomes `nextPC`).
pub(crate) fn lower_camel(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let run = chars.iter().take_while(|c| c.is_ascii_uppercase()).count();
    let lowered = if run > 1 && chars.get(run).is_some_and(char::is_ascii_lowercase) {
        run - 1
    } else {
        run
    };
    chars
        .iter()
        .enumerate()
        .map(|(i, c)| {
            if i < lowered {
                c.to_ascii_lowercase()
            } else {
                *c
            }
        })
        .collect()
}

/// The Lean tag of a listed id value: the lowerCamelCase name of its variant.
pub(crate) fn tag<T: Debug>(value: &T) -> String {
    lower_camel(&variant_name(value))
}

/// The number of payload fields in the `Debug` text of a tuple variant.
fn payload_fields(debug: &str) -> usize {
    let Some(start) = debug.find('(') else {
        return 0;
    };
    let mut depth = 0usize;
    let mut fields = 1;
    for c in debug.chars().skip(start) {
        match c {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' => depth = depth.saturating_sub(1),
            ',' if depth == 1 => fields += 1,
            _ => {}
        }
    }
    fields
}

/// The number of top-level binders such as `(i : Nat)` in `binders`.
fn binder_count(binders: &str) -> usize {
    let mut depth = 0usize;
    let mut count = 0;
    for c in binders.chars() {
        match c {
            '(' => {
                if depth == 0 {
                    count += 1;
                }
                depth += 1;
            }
            ')' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    count
}

/// Builds the description from the sample values and the exhaustive `describe` match.
///
/// Fails when the samples are not strictly increasing under the derived `Ord`, which orders
/// variants by declaration, so the list is in declaration order with no variant twice; when two
/// constructors get the same Lean name; or when a constructor's binders do not match the
/// number of payload fields of its sample.
pub(crate) fn build<T: Copy + Ord + Debug>(
    name: &'static str,
    doc: &'static str,
    values: &[T],
    describe: fn(T) -> (Scope, &'static str, &'static str),
) -> Result<IdEnum, String> {
    for pair in values.windows(2) {
        if let [first, second] = pair {
            if first >= second {
                return Err(format!(
                    "{name}: variants {first:?} and {second:?} are not in declaration order"
                ));
            }
        }
    }
    let mut ctors: Vec<Ctor> = Vec::with_capacity(values.len());
    for value in values {
        let (scope, binders, ctor_doc) = describe(*value);
        let ctor = Ctor {
            name: tag(value),
            binders,
            doc: ctor_doc,
            scope,
        };
        if ctors.iter().any(|c| c.name == ctor.name) {
            return Err(format!("{name}: constructor {} is listed twice", ctor.name));
        }
        let fields = payload_fields(&format!("{value:?}"));
        if binder_count(binders) != fields {
            return Err(format!(
                "{name}.{}: binders `{binders}` do not match {fields} payload fields",
                ctor.name
            ));
        }
        ctors.push(ctor);
    }
    Ok(IdEnum { name, doc, ctors })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_camel_keeps_inner_acronyms() {
        for (rust, lean) in [
            ("PC", "pc"),
            ("NextPC", "nextPC"),
            ("PCPlusImm", "pcPlusImm"),
            ("FallThroughPC", "fallThroughPC"),
            ("PosRa0", "posRa0"),
            ("IoMask", "ioMask"),
            ("Rs1Value", "rs1Value"),
        ] {
            assert_eq!(lower_camel(rust), lean);
        }
    }

    #[test]
    fn payload_fields_counts_top_level_commas() {
        assert_eq!(payload_fields("EqTau"), 0);
        assert_eq!(payload_fields("Column(3)"), 1);
        assert_eq!(payload_fields("RouterCycle(Variant, WordWeight(2))"), 2);
        assert_eq!(binder_count("(r : Router) (d : RouterCycleDerived)"), 2);
    }
}
