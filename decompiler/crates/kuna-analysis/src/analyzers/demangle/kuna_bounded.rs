//! A demangled name of a sensible length (kuna).
//!
//! A mangled name refers back to its own parts, and neither `cpp_demangle` nor
//! `rustc_demangle` weighs what that adds up to: `T1 = a<T0, T0, …>`,
//! `T2 = b<T1, T1, …>` and so on turn 34 more characters of an Itanium name
//! into ten times the output, so 213 characters are 9 MB and some 320 would be
//! 10 GB. (`rustc_demangle` stops at 1 MB, for every name anew.)

use std::fmt::{self, Write as _};

/// What a name of `length` bytes may read as. It grows with the name, so that
/// a file of many short names cannot fill the memory either. Of 70,000 names
/// from LLVM, libstdc++ and PDFium the fullest takes a quarter of it.
const fn longest_form(length: usize) -> usize {
    8192 + 32 * length
}

struct Bounded {
    text: String,
    limit: usize,
}

impl fmt::Write for Bounded {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.text.len() + text.len() > self.limit {
            return Err(fmt::Error);
        }
        self.text.push_str(text);
        Ok(())
    }
}

fn bounded(length: usize) -> Bounded {
    Bounded { text: String::new(), limit: longest_form(length) }
}

/// The Itanium name `raw` as `options` spell it; `None` when it is not one, or
/// reads as something out of all proportion.
pub(crate) fn itanium(raw: &str, options: &cpp_demangle::DemangleOptions) -> Option<String> {
    let symbol = cpp_demangle::Symbol::new(raw).ok()?;
    let mut out = bounded(raw.len());
    symbol.structured_demangle(&mut out, options).ok()?;
    Some(out.text)
}

/// `spelling` of the Rust name `raw`, or `None` when it is out of proportion.
pub(super) fn rust(raw: &str, spelling: fmt::Arguments<'_>) -> Option<String> {
    let mut out = bounded(raw.len());
    out.write_fmt(spelling).ok()?;
    Some(out.text)
}
