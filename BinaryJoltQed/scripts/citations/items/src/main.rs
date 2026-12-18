//! Prints the named items of Rust files with the lines they span, for
//! `BinaryJoltQed/scripts/citations/check_citations.py`.
//!
//! Reads one repository-relative path per line on standard input and prints, per file, one line
//! per item: `ITEM`, the path, the kind, the first and last line, and the item's name qualified
//! by its enclosing modules, its type (for a method, associated constant or associated type of
//! an `impl`, the last segment of the self type) or its trait, and its enum (for a variant),
//! separated by tabs. The span includes the item's attributes and doc comments. A file that does
//! not parse gives one `PARSE_ERROR` line. A file that cannot be read as UTF-8 writes `IO_ERROR`
//! to standard error and exits non-zero. Items inside function bodies are not listed.

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use proc_macro2::Span;
use syn::spanned::Spanned;
use syn::{ImplItem, Item, TraitItem, Type};

struct Out<'a> {
    file: &'a str,
    lines: Vec<String>,
}

impl Out<'_> {
    fn push(&mut self, kind: &str, span: Span, scope: &[String], name: &str) {
        let mut path = scope.to_vec();
        path.push(name.to_owned());
        self.lines.push(format!(
            "ITEM\t{}\t{kind}\t{}\t{}\t{}",
            self.file,
            span.start().line,
            span.end().line,
            path.join("::")
        ));
    }
}

/// The last path segment of an `impl`'s self type, through references and groups.
fn type_name(ty: &Type) -> Option<String> {
    match ty {
        Type::Path(path) => path.path.segments.last().map(|s| s.ident.to_string()),
        Type::Reference(borrowed) => type_name(&borrowed.elem),
        Type::Group(group) => type_name(&group.elem),
        Type::Paren(paren) => type_name(&paren.elem),
        _ => None,
    }
}

fn items(out: &mut Out<'_>, scope: &[String], items: &[Item]) {
    for item in items {
        let span = item.span();
        match item {
            Item::Const(x) => out.push("const", span, scope, &x.ident.to_string()),
            Item::Static(x) => out.push("static", span, scope, &x.ident.to_string()),
            Item::Fn(x) => out.push("fn", span, scope, &x.sig.ident.to_string()),
            Item::Struct(x) => out.push("struct", span, scope, &x.ident.to_string()),
            Item::Union(x) => out.push("union", span, scope, &x.ident.to_string()),
            Item::Type(x) => out.push("type", span, scope, &x.ident.to_string()),
            Item::TraitAlias(x) => out.push("trait", span, scope, &x.ident.to_string()),
            Item::Enum(x) => {
                let name = x.ident.to_string();
                out.push("enum", span, scope, &name);
                let mut inner = scope.to_vec();
                inner.push(name);
                for variant in &x.variants {
                    out.push(
                        "variant",
                        variant.span(),
                        &inner,
                        &variant.ident.to_string(),
                    );
                }
            }
            Item::Macro(x) => {
                if let (Some(ident), true) = (&x.ident, x.mac.path.is_ident("macro_rules")) {
                    out.push("macro", span, scope, &ident.to_string());
                }
            }
            Item::Mod(x) => {
                let name = x.ident.to_string();
                out.push("mod", span, scope, &name);
                if let Some((_, content)) = &x.content {
                    let mut inner = scope.to_vec();
                    inner.push(name);
                    self::items(out, &inner, content);
                }
            }
            Item::Trait(x) => {
                let name = x.ident.to_string();
                out.push("trait", span, scope, &name);
                let mut inner = scope.to_vec();
                inner.push(name);
                for member in &x.items {
                    let (kind, ident) = match member {
                        TraitItem::Fn(f) => ("fn", &f.sig.ident),
                        TraitItem::Const(c) => ("const", &c.ident),
                        TraitItem::Type(t) => ("type", &t.ident),
                        _ => continue,
                    };
                    out.push(kind, member.span(), &inner, &ident.to_string());
                }
            }
            Item::Impl(x) => {
                let Some(name) = type_name(&x.self_ty) else {
                    continue;
                };
                let mut inner = scope.to_vec();
                inner.push(name);
                for member in &x.items {
                    let (kind, ident) = match member {
                        ImplItem::Fn(f) => ("fn", &f.sig.ident),
                        ImplItem::Const(c) => ("const", &c.ident),
                        ImplItem::Type(t) => ("type", &t.ident),
                        _ => continue,
                    };
                    out.push(kind, member.span(), &inner, &ident.to_string());
                }
            }
            _ => {}
        }
    }
}

fn main() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    let mut stderr = io::stderr().lock();
    let mut io_failed = false;
    for line in stdin.lock().lines() {
        let file = line.expect("standard input is UTF-8");
        let file = file.trim();
        if file.is_empty() {
            continue;
        }
        let text = match std::fs::read_to_string(file) {
            Ok(text) => text,
            Err(error) => {
                writeln!(stderr, "IO_ERROR\t{file}\t{error}").expect("standard error is writable");
                io_failed = true;
                continue;
            }
        };
        let mut out = Out {
            file,
            lines: Vec::new(),
        };
        match syn::parse_file(&text) {
            Ok(parsed) => items(&mut out, &[], &parsed.items),
            Err(error) => {
                let message = error.to_string().replace(['\r', '\n', '\t'], " ");
                out.lines = vec![format!("PARSE_ERROR\t{file}\t{message}")];
            }
        }
        for line in out.lines {
            writeln!(stdout, "{line}").expect("standard output is writable");
        }
    }
    if io_failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
