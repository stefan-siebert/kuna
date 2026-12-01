//! Core data model for the Listing/xref tier (design doc `docs/history/listing-tier-design.md` §2).
//!
//! Three sub-models behind one [`super::Listing`] facade: the instruction model
//! ([`Insn`]/[`FlowType`]/[`FlowKind`]/[`RawOp`]), the cross-reference model
//! ([`Reference`]/[`RefKind`]), and the discovered-function model
//! ([`DiscoveredFunction`]). [`CodeUnit`] is the program-partition projection.
//!
//! These are owned, flat structs produced by the recursive-descent walk
//! ([`super::walk`]); they never borrow the engine. The `FlowType` predicate set
//! is the faithful projection of Ghidra's `FlowType` (`typeop.rs`/`op.rs` flags),
//! derived once from the emitted p-code by [`super::classify::classify`], the
//! lifted copy of `p2_lift/flow.rs::xref_control_flow`.

use std::collections::HashSet;
use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

use kuna_num::opcodes::OpCode;
use kuna_num::pcoderaw::VarnodeData;

/// Immutable instruction text shared by records decoded on the same lane.
///
/// `Insn` and `InsnLite` expose this as a string-like value, while a lane-local
/// pool keeps repeated spellings from owning a separate allocation for every
/// instruction. The allocation strategy stays private to the Listing model.
#[derive(Clone, PartialEq, Eq)]
pub struct Mnemonic(Option<Arc<str>>);

impl Mnemonic {
    /// The decoded mnemonic text, or the empty string when assembly was not
    /// captured.
    pub fn as_str(&self) -> &str {
        self.0.as_deref().unwrap_or("")
    }

    fn from_arc(text: Arc<str>) -> Self {
        if text.is_empty() {
            Self::default()
        } else {
            Self(Some(text))
        }
    }

    /// The text as the allocation a dictionary holds, to share it.
    pub(super) fn from_shared(text: Option<&Arc<str>>) -> Self {
        text.map_or_else(Self::default, |text| Self::from_arc(Arc::clone(text)))
    }

    /// The allocation behind the text; `None` for the empty text.
    pub(super) fn shared(&self) -> Option<&Arc<str>> {
        self.0.as_ref()
    }
}

impl Default for Mnemonic {
    fn default() -> Self {
        Self(None)
    }
}

impl Deref for Mnemonic {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for Mnemonic {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Mnemonic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for Mnemonic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl From<&str> for Mnemonic {
    fn from(text: &str) -> Self {
        if text.is_empty() {
            Self::default()
        } else {
            Self(Some(Arc::from(text)))
        }
    }
}

impl From<String> for Mnemonic {
    fn from(text: String) -> Self {
        if text.is_empty() {
            Self::default()
        } else {
            Self(Some(Arc::from(text)))
        }
    }
}

impl PartialEq<&str> for Mnemonic {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

/// One mnemonic dictionary per serial walk or parallel decode lane.
#[derive(Clone, Default)]
pub(super) struct MnemonicPool {
    values: HashSet<Arc<str>>,
}

impl MnemonicPool {
    pub(super) fn intern(&mut self, text: &str) -> Mnemonic {
        if text.is_empty() {
            return Mnemonic::default();
        }
        if let Some(value) = self.values.get(text) {
            return Mnemonic::from_arc(Arc::clone(value));
        }
        let value: Arc<str> = Arc::from(text);
        self.values.insert(Arc::clone(&value));
        Mnemonic::from_arc(value)
    }
}

/// An instruction's operand text, shared like its [`Mnemonic`]: records decoded
/// on one lane that spell their operands alike hold one allocation between
/// them. Reads as the `str` it stands for; empty when no assembly was captured.
#[derive(Clone, PartialEq, Eq, Default)]
pub struct Operands(Mnemonic);

impl Operands {
    /// The operand text, or the empty string when assembly was not captured.
    pub fn as_str(&self) -> &str {
        self.0.as_str()
    }

    /// See [`Mnemonic::from_shared`].
    pub(super) fn from_shared(text: Option<&Arc<str>>) -> Self {
        Self(Mnemonic::from_shared(text))
    }

    /// See [`Mnemonic::shared`].
    pub(super) fn shared(&self) -> Option<&Arc<str>> {
        self.0.shared()
    }
}

impl Deref for Operands {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for Operands {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for Operands {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for Operands {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

impl From<&str> for Operands {
    fn from(text: &str) -> Self {
        Self(Mnemonic::from(text))
    }
}

impl From<String> for Operands {
    fn from(text: String) -> Self {
        Self(Mnemonic::from(text))
    }
}

impl PartialEq<&str> for Operands {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<str> for Operands {
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

impl PartialEq<String> for Operands {
    fn eq(&self, other: &String) -> bool {
        self.as_str() == other.as_str()
    }
}

impl PartialEq<Operands> for String {
    fn eq(&self, other: &Operands) -> bool {
        self.as_str() == other.as_str()
    }
}

/// One operand dictionary per serial walk or parallel decode lane.
#[derive(Clone, Default)]
pub(super) struct OperandPool {
    values: MnemonicPool,
}

impl OperandPool {
    pub(super) fn intern(&mut self, text: &str) -> Operands {
        Operands(self.values.intern(text))
    }
}

// The text fields are two words each; the record's size rests on it.
const _: () = assert!(std::mem::size_of::<Operands>() == 16);

#[cfg(test)]
mod operands_tests {
    use super::{OperandPool, Operands};

    #[test]
    fn a_lane_shares_equal_operand_text_and_it_outlives_the_pool() {
        let (first, second, other) = {
            let mut pool = OperandPool::default();
            (pool.intern("EDI,0x2"), pool.intern("EDI,0x2"), pool.intern("EAX,EAX"))
        };
        assert_eq!(first, second);
        assert!(std::ptr::eq(first.as_str(), second.as_str()), "one allocation for one spelling");
        assert_ne!(first, other);
        assert_eq!(first, "EDI,0x2");
        assert_eq!(first.to_string(), "EDI,0x2");
        assert_eq!(format!("{first:?}"), format!("{:?}", "EDI,0x2"));
    }

    #[test]
    fn empty_operands_hold_nothing_and_owned_text_converts() {
        let mut pool = OperandPool::default();
        assert_eq!(pool.intern(""), Operands::default());
        assert!(Operands::default().is_empty());
        assert_eq!(Operands::from(String::from("r0,r0")), Operands::from("r0,r0"));
        assert_eq!(String::from("r0,r0"), Operands::from("r0,r0"));
    }
}

/// An instruction's static control targets, held without a heap block in the
/// two cases that are nearly all of them: no target, and one.
///
/// Reads as the `[u64]` it stands for (`iter`, `len`, `contains`, indexing);
/// `push` and `clear` are the two ways the walk changes it. An instruction
/// with several static targets keeps them in a boxed vector, in the order
/// they were pushed.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Targets(TargetsRepr);

#[derive(Clone, Default, PartialEq, Eq)]
enum TargetsRepr {
    #[default]
    None,
    One(u64),
    // A thin pointer, so the whole value is two words.
    #[allow(clippy::box_collection)]
    Many(Box<Vec<u64>>),
}

impl Targets {
    /// No target.
    pub const fn new() -> Self {
        Self(TargetsRepr::None)
    }

    /// The targets in the order they were recorded.
    pub fn as_slice(&self) -> &[u64] {
        match &self.0 {
            TargetsRepr::None => &[],
            TargetsRepr::One(target) => std::slice::from_ref(target),
            TargetsRepr::Many(targets) => targets,
        }
    }

    /// Append `target`.
    pub fn push(&mut self, target: u64) {
        match &mut self.0 {
            TargetsRepr::None => self.0 = TargetsRepr::One(target),
            TargetsRepr::One(first) => self.0 = TargetsRepr::Many(Box::new(vec![*first, target])),
            TargetsRepr::Many(targets) => targets.push(target),
        }
    }

    /// Forget every target.
    pub fn clear(&mut self) {
        self.0 = TargetsRepr::None;
    }
}

impl Deref for Targets {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        self.as_slice()
    }
}

impl fmt::Debug for Targets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_slice(), f)
    }
}

impl From<Vec<u64>> for Targets {
    fn from(targets: Vec<u64>) -> Self {
        match targets.as_slice() {
            [] => Self(TargetsRepr::None),
            [target] => Self(TargetsRepr::One(*target)),
            _ => Self(TargetsRepr::Many(Box::new(targets))),
        }
    }
}

impl From<&[u64]> for Targets {
    fn from(targets: &[u64]) -> Self {
        match targets {
            [] => Self(TargetsRepr::None),
            [target] => Self(TargetsRepr::One(*target)),
            _ => Self(TargetsRepr::Many(Box::new(targets.to_vec()))),
        }
    }
}

impl<const N: usize> From<[u64; N]> for Targets {
    fn from(targets: [u64; N]) -> Self {
        Self::from(targets.as_slice())
    }
}

impl FromIterator<u64> for Targets {
    fn from_iter<I: IntoIterator<Item = u64>>(targets: I) -> Self {
        let mut out = Self::new();
        for target in targets {
            out.push(target);
        }
        out
    }
}

impl<'a> IntoIterator for &'a Targets {
    type Item = &'a u64;
    type IntoIter = std::slice::Iter<'a, u64>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl PartialEq<Vec<u64>> for Targets {
    fn eq(&self, other: &Vec<u64>) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<Targets> for Vec<u64> {
    fn eq(&self, other: &Targets) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl PartialEq<[u64]> for Targets {
    fn eq(&self, other: &[u64]) -> bool {
        self.as_slice() == other
    }
}

impl<const N: usize> PartialEq<[u64; N]> for Targets {
    fn eq(&self, other: &[u64; N]) -> bool {
        self.as_slice() == other
    }
}

// Two words, and plain data: the record's size and `InsnLite: Send` rest on it.
const _: () = assert!(std::mem::size_of::<Targets>() == 16);

#[cfg(test)]
mod targets_tests {
    use super::Targets;

    #[test]
    fn none_one_and_many_read_as_the_slice_they_stand_for() {
        let mut targets = Targets::new();
        assert!(targets.is_empty());
        assert_eq!(targets.first(), None);

        targets.push(0x1000);
        assert_eq!(targets, [0x1000]);
        assert_eq!(targets[0], 0x1000);
        assert!(targets.contains(&0x1000));

        targets.push(0x2000);
        targets.push(0x1800);
        assert_eq!(targets, [0x1000, 0x2000, 0x1800], "the order pushed is the order read");
        assert_eq!(targets.iter().copied().max(), Some(0x2000));
        assert_eq!(format!("{targets:?}"), format!("{:?}", vec![0x1000u64, 0x2000, 0x1800]));

        targets.clear();
        assert!(targets.is_empty());
    }

    #[test]
    fn conversions_keep_the_shape_and_equal_values_compare_equal() {
        assert_eq!(Targets::from(Vec::new()), Targets::new());
        assert_eq!(Targets::from(vec![7]), [7]);
        assert_eq!(Targets::from(vec![7, 9]), vec![7, 9]);
        assert_eq!([3u64, 4].into_iter().collect::<Targets>(), Targets::from([3, 4]));
        // One target pushed and one converted are the same value.
        let mut pushed = Targets::new();
        pushed.push(7);
        assert_eq!(pushed, Targets::from(vec![7]));
        assert_eq!(pushed.to_vec(), vec![7]);
    }
}

/// One decoded machine instruction. Owned; produced by the walker.
///
/// `len` is the fall-through byte length the SLEIGH decoder returned from
/// `one_instruction` — it already folds in delay slots (SPARC/MIPS), so
/// `addr + len` is the correct fall-through VMA (design §4.3 gotcha 3).
#[derive(Debug, Clone)]
pub struct Insn {
    /// `getMinAddress` — the instruction's VMA.
    pub addr: u64,
    /// Bytes consumed incl. delay slots (the `one_instruction` return value).
    pub len: u32,
    /// Flow class projected from the emitted p-code (NOT a separate API result).
    pub flow: Flow,
    /// Static control targets (`getFlows`): branch/call destination VMAs.
    pub flows: Targets,
    /// The decoded mnemonic (from a capturing `AssemblyEmit`).
    pub mnemonic: Mnemonic,
    /// The decoded operand body — the `body` half of `AssemblyEmit::dump`
    /// (`MOV EDI,0x2` ⇒ mnemonic `MOV`, operands `EDI,0x2`). Populated on the
    /// real-ELF Listing path alongside `mnemonic`; the `noreturn_error` consumer
    /// reads it to recognise a `call error(status,…)` argument as a constant
    /// (edi/rdi = a nonzero literal ⇒ `error` never returns). Empty when the
    /// disassembly emit produced no operands.
    pub operands: Operands,
    /// Lazy: only `skipNOPS` / `isUsedForCalculation` need the raw ops, so the
    /// common case keeps this `None` (design §2.1 / §8).
    ///
    /// This field is the sole reason [`Insn`] is `!Send`: a [`RawOp`] carries a
    /// [`VarnodeData`], whose `space` is an `Option<Rc<AddrSpace>>`
    /// (`kuna-num/src/pcoderaw.rs`). `Send` is a property of the type, not of the
    /// runtime value, so an `Insn` with `pcode: None` is still `!Send` — a walker
    /// that wants to hand its instruction records to another thread must carry
    /// [`InsnLite`] instead and convert on arrival.
    pub pcode: Option<Box<Vec<RawOp>>>,
}

/// The walk's actual per-instruction product: every [`Insn`] field except the
/// lazily-populated raw ops, which the walk never fills.
///
/// Plain data throughout, so a record can cross a thread boundary (see the
/// [`Insn::pcode`] note for why `Insn` itself cannot). `From<InsnLite>` is the
/// one conversion back, and it is the only place `pcode: None` is spelled.
#[derive(Debug, Clone)]
pub struct InsnLite {
    /// `getMinAddress` — the instruction's VMA.
    pub addr: u64,
    /// Bytes consumed incl. delay slots (the `one_instruction` return value).
    pub len: u32,
    /// Flow class projected from the emitted p-code.
    pub flow: Flow,
    /// Static control targets (`getFlows`): branch/call destination VMAs.
    pub flows: Targets,
    /// The decoded mnemonic (empty when the walk captured no assembly).
    pub mnemonic: Mnemonic,
    /// The decoded operand body (empty when the walk captured no assembly).
    pub operands: Operands,
}

impl Insn {
    /// The VMA control reaches when this instruction does not transfer:
    /// `addr + len` while `flow.has_fallthrough`, `None` for a terminal
    /// instruction. Computed, not stored — `len` already folds in delay
    /// slots, so the flag is the whole fact.
    pub fn fall_through(&self) -> Option<u64> {
        self.flow.has_fallthrough.then(|| self.addr.wrapping_add(u64::from(self.len)))
    }
}

impl InsnLite {
    /// See [`Insn::fall_through`].
    pub fn fall_through(&self) -> Option<u64> {
        self.flow.has_fallthrough.then(|| self.addr.wrapping_add(u64::from(self.len)))
    }
}

impl From<InsnLite> for Insn {
    fn from(lite: InsnLite) -> Insn {
        Insn {
            addr: lite.addr,
            len: lite.len,
            flow: lite.flow,
            flows: lite.flows,
            mnemonic: lite.mnemonic,
            operands: lite.operands,
            pcode: None,
        }
    }
}

// The `Send`-ness of `InsnLite` is the load-bearing property above, so assert it
// at compile time rather than trusting the field list to stay plain data.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<InsnLite>();
};

#[cfg(test)]
mod fall_through_tests {
    use super::{FlowType, Insn, InsnLite};

    fn lite(addr: u64, len: u32, has_fallthrough: bool) -> InsnLite {
        InsnLite {
            addr,
            len,
            flow: FlowType { has_fallthrough, ..Default::default() }.into(),
            flows: Default::default(),
            mnemonic: "".into(),
            operands: Default::default(),
        }
    }

    #[test]
    fn the_flag_and_the_length_are_the_fall_through() {
        let falls = lite(0x1000, 5, true);
        assert_eq!(falls.fall_through(), Some(0x1005));
        assert_eq!(Insn::from(falls).fall_through(), Some(0x1005));

        let stops = lite(0x1000, 5, false);
        assert_eq!(stops.fall_through(), None);
        assert_eq!(Insn::from(stops).fall_through(), None);
    }

    #[test]
    fn the_last_instruction_of_the_address_space_wraps_as_the_walk_does() {
        assert_eq!(lite(u64::MAX - 1, 2, true).fall_through(), Some(0));
    }
}

#[cfg(test)]
mod mnemonic_tests {
    use super::{Mnemonic, MnemonicPool};
    use std::sync::Arc;

    #[test]
    fn a_lane_reuses_spellings_and_owns_them_after_the_pool_drops() {
        let (first, second) = {
            let mut pool = MnemonicPool::default();
            (pool.intern("MOV"), pool.intern("MOV"))
        };

        assert_eq!(first, second);
        assert_eq!(first, "MOV");
        assert!(Arc::ptr_eq(
            first.0.as_ref().expect("nonempty mnemonic has shared text"),
            second
                .0
                .as_ref()
                .expect("nonempty mnemonic has shared text"),
        ));
        assert_eq!(first.as_str(), "MOV");
    }

    #[test]
    fn different_lanes_do_not_share_a_global_pool() {
        let mut first_lane = MnemonicPool::default();
        let mut second_lane = MnemonicPool::default();
        let first = first_lane.intern("BL");
        let second = second_lane.intern("BL");

        assert_eq!(first, second);
        assert!(!Arc::ptr_eq(
            first.0.as_ref().unwrap(),
            second.0.as_ref().unwrap(),
        ));
    }

    #[test]
    fn empty_text_has_no_allocation_and_owned_unicode_roundtrips() {
        let mut pool = MnemonicPool::default();
        let from_str = Mnemonic::from("");
        let from_string = Mnemonic::from(String::new());
        let interned = pool.intern("");
        assert_eq!(from_str, Mnemonic::default());
        assert_eq!(from_string, Mnemonic::default());
        assert_eq!(interned, Mnemonic::default());
        assert!(interned.0.is_none());

        let text = "指令_非常に長い_instruction".repeat(4);
        let mnemonic = Mnemonic::from(text.clone());
        assert_eq!(mnemonic.as_str(), text);
    }
}

/// Faithful projection of Ghidra's `FlowType` predicate set.
///
/// The predicates are derived once from the [`FlowKind`] (which itself is the
/// OpCode → flow-class projection), so this is the same bit-logic Ghidra uses
/// (`op.rs` `pcodeop_flags`), not a re-classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FlowType {
    /// The flow class of the instruction.
    pub kind: FlowKind,
    /// CALL / CALLIND.
    pub is_call: bool,
    /// BRANCH / CBRANCH / BRANCHIND (any branch).
    pub is_jump: bool,
    /// RETURN (no fall-through, no static target).
    pub is_terminal: bool,
    /// Indirect/computed target (BRANCHIND / CALLIND).
    pub is_computed: bool,
    /// Indirect target (BRANCHIND / CALLIND).
    pub is_indirect: bool,
    /// CBRANCH (conditional — also falls through).
    pub is_conditional: bool,
    /// `true` unless the LAST op is BRANCH / BRANCHIND / RETURN (design §4.3).
    pub has_fallthrough: bool,
}

/// OpCode → flow-class projection (mirrors `typeop.rs` / `op.rs` flow flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlowKind {
    /// Emits ops; last op is not a flow break. Falls through.
    #[default]
    Fallthrough,
    /// Last op `CPUI_BRANCH` with a non-constant `in0`. No fall-through.
    UnconditionalBranch,
    /// `CPUI_CBRANCH` — also falls through.
    ConditionalBranch,
    /// `CPUI_BRANCHIND` — indirect, target unresolved. No fall-through.
    ComputedJump,
    /// `CPUI_CALL` — falls through.
    Call,
    /// `CPUI_CALLIND` — indirect, falls through.
    ComputedCall,
    /// `CPUI_CALLOTHER` — syscall/userop, falls through.
    CallOther,
    /// `CPUI_RETURN` — terminal.
    Return,
    /// Decode produced no flow effect at all (rare; treated as fall-through).
    Unimplemented,
}

/// An instruction's [`FlowType`] as the record holds it: two bytes that name
/// one of the shapes a `FlowType` can take, in place of its eight.
///
/// Reads as the `FlowType` it stands for (`insn.flow.is_call`,
/// `insn.flow.kind`); `*insn.flow` is that value. It is replaced whole
/// (`insn.flow = shape.into()`) or through [`Flow::update`].
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Flow(u16);

/// Every shape: one row per `(kind, the seven predicates)`.
const FLOW_SHAPES: usize = FLOW_KINDS.len() << 7;

const FLOW_KINDS: [FlowKind; 9] = [
    FlowKind::Fallthrough,
    FlowKind::UnconditionalBranch,
    FlowKind::ConditionalBranch,
    FlowKind::ComputedJump,
    FlowKind::Call,
    FlowKind::ComputedCall,
    FlowKind::CallOther,
    FlowKind::Return,
    FlowKind::Unimplemented,
];

static FLOW_TABLE: [FlowType; FLOW_SHAPES] = {
    let mut table = [FlowType {
        kind: FlowKind::Fallthrough,
        is_call: false,
        is_jump: false,
        is_terminal: false,
        is_computed: false,
        is_indirect: false,
        is_conditional: false,
        has_fallthrough: false,
    }; FLOW_SHAPES];
    let mut code = 0;
    while code < FLOW_SHAPES {
        table[code] = FlowType {
            kind: FLOW_KINDS[code >> 7],
            is_call: code & 1 != 0,
            is_jump: code & 2 != 0,
            is_terminal: code & 4 != 0,
            is_computed: code & 8 != 0,
            is_indirect: code & 16 != 0,
            is_conditional: code & 32 != 0,
            has_fallthrough: code & 64 != 0,
        };
        code += 1;
    }
    table
};

impl Flow {
    /// The shape's number: eleven bits, and what [`Flow::from_code`] takes.
    pub(super) fn code(self) -> u16 {
        self.0
    }

    /// The shape a [`Flow::code`] numbered.
    pub(super) fn from_code(code: u16) -> Self {
        debug_assert!(usize::from(code) < FLOW_SHAPES);
        Self(code)
    }

    /// Change the shape in place: `insn.flow.update(|flow| flow.is_call = true)`.
    pub fn update(&mut self, change: impl FnOnce(&mut FlowType)) {
        let mut shape = **self;
        change(&mut shape);
        *self = shape.into();
    }
}

impl From<FlowType> for Flow {
    fn from(shape: FlowType) -> Self {
        let kind = match shape.kind {
            FlowKind::Fallthrough => 0,
            FlowKind::UnconditionalBranch => 1,
            FlowKind::ConditionalBranch => 2,
            FlowKind::ComputedJump => 3,
            FlowKind::Call => 4,
            FlowKind::ComputedCall => 5,
            FlowKind::CallOther => 6,
            FlowKind::Return => 7,
            FlowKind::Unimplemented => 8,
        };
        Self(
            kind << 7
                | u16::from(shape.is_call)
                | u16::from(shape.is_jump) << 1
                | u16::from(shape.is_terminal) << 2
                | u16::from(shape.is_computed) << 3
                | u16::from(shape.is_indirect) << 4
                | u16::from(shape.is_conditional) << 5
                | u16::from(shape.has_fallthrough) << 6,
        )
    }
}

impl From<Flow> for FlowType {
    fn from(flow: Flow) -> Self {
        *flow
    }
}

impl Deref for Flow {
    type Target = FlowType;

    fn deref(&self) -> &FlowType {
        // Every `Flow` is made by `From<FlowType>`, whose codes are all rows.
        &FLOW_TABLE[usize::from(self.0)]
    }
}

impl fmt::Debug for Flow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl PartialEq<FlowType> for Flow {
    fn eq(&self, other: &FlowType) -> bool {
        **self == *other
    }
}

impl PartialEq<Flow> for FlowType {
    fn eq(&self, other: &Flow) -> bool {
        *self == **other
    }
}

#[cfg(test)]
mod flow_tests {
    use super::{Flow, FlowKind, FlowType, FLOW_KINDS, FLOW_SHAPES, FLOW_TABLE};

    #[test]
    fn every_shape_survives_the_two_bytes() {
        for (code, shape) in FLOW_TABLE.iter().enumerate() {
            let flow = Flow::from(*shape);
            assert_eq!(usize::from(flow.0), code, "{shape:?}");
            assert_eq!(*flow, *shape);
            assert_eq!(flow, *shape);
            assert_eq!(format!("{flow:?}"), format!("{shape:?}"));
        }
        assert_eq!(FLOW_SHAPES, FLOW_KINDS.len() * 128);
        // A new `FlowKind` has to join `FLOW_KINDS`, or `From` would not compile
        // and this would not hold.
        assert_eq!(*Flow::default(), FlowType::default());
    }

    #[test]
    fn a_shape_is_read_through_and_changed_in_place() {
        let mut flow = Flow::from(FlowType {
            kind: FlowKind::ConditionalBranch,
            is_jump: true,
            is_conditional: true,
            has_fallthrough: true,
            ..Default::default()
        });
        assert!(flow.is_jump && flow.has_fallthrough && !flow.is_call);
        assert_eq!(flow.kind, FlowKind::ConditionalBranch);

        flow.update(|shape| shape.is_call = true);
        assert!(flow.is_call && flow.is_jump);
        assert_eq!(std::mem::size_of::<Flow>(), 2);
    }
}

/// Minimal captured p-code op (materialized only when [`Insn::pcode`] is set).
///
/// Carries just enough for a future `skipNOPS` / `isUsedForCalculation`
/// consumer: the opcode and the first input varnode.
#[derive(Debug, Clone)]
pub struct RawOp {
    /// The op's opcode.
    pub opcode: OpCode,
    /// The first input varnode, if any (`in0`).
    pub in0: Option<VarnodeData>,
}

/// The kind of a cross-reference edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefKind {
    /// A CALL/CALLIND edge (callsite → callee entry).
    Call,
    /// A branch/jump/fall-through edge (intra-function control flow).
    Code,
    /// A data reference (reserved; not populated by the keystone — design §2.2).
    Data,
    /// A read of a data location (reserved).
    Read,
    /// A write to a data location (reserved).
    Write,
}

/// A cross-reference edge `from -> to`.
///
/// The keystone populates only [`RefKind::Call`] and [`RefKind::Code`] (control
/// flow); the data kinds and `op_index` are present for faithfulness (so the
/// type never changes if operand markup is ever revisited) — design §2.2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reference {
    /// Source VMA (the referencing instruction).
    pub from: u64,
    /// Target VMA (the referenced location).
    pub to: u64,
    /// The edge kind.
    pub kind: RefKind,
    /// Operand index (reserved for operand markup; mostly `None`).
    pub op_index: Option<u8>,
}

/// A function entry discovered (or seeded) by the walk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredFunction {
    /// The function entry VMA.
    pub entry: u64,
    /// Name from a funcsym / entry-name overlay; `None` ⇒ `sub_<addr>`.
    pub name: Option<String>,
    /// `true` iff seeded by a real funcsym (vs discovered via a CALL target).
    pub from_symbol: bool,
    /// Seeded from the no-return Known-list (refined by a future consumer).
    pub has_no_return: bool,
    /// From `callfixup` facts (skip-modeled-callees); `None` for the keystone.
    pub call_fixup: Option<String>,
}

/// The code/data partition class of a VMA (design §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeUnit {
    /// The start of a decoded instruction (carries the instruction's VMA).
    Instruction(u64),
    /// A typed data record (carries `(addr, len)`).
    Data(u64, u32),
    /// Neither code nor typed data inside an executable range.
    Undefined,
}
