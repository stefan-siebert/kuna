//! The sixteen-byte form of an instruction record: a key and a [`Row`].
//!
//! A row states the flow shape and the length, the one static target as a
//! signed distance from the key, and the mnemonic and the operand text as
//! numbers in two [`TextTable`]s. Whoever keeps rows keeps the tables, and
//! keeps whole every record a row cannot state -- several static targets or
//! one farther than 2 GiB, a target that is a callee of an instruction whose
//! flow does not say it calls directly, or the reverse, captured p-code, a length of 31 bytes or more, an
//! address that is not its key, a mnemonic past the 65,535th distinct one --
//! with the row pointing at it. Nothing is rounded or dropped to make a record
//! fit.
//!
//! Two keepers: the instruction store ([`super::kuna_insnstore`]), and the
//! shard a parallel decode lane collects ([`super::kuna_pdecode`]), whose rows
//! the merge renumbers into the store's tables without building the records.

use std::sync::Arc;

use kuna_decomp::kuna_fasthash::FxHashMap;

use super::model::Flow;

/// The length field's value for a row whose record is kept whole.
const WHOLE: u16 = 31;
const LEN_BITS: u32 = 5;
const LEN_MASK: u16 = (1 << LEN_BITS) - 1;
/// The target field of an instruction without a static target.
const NO_TARGET: u32 = i32::MIN as u32;

/// Distinct spellings numbered from 1 in the order they arrived; 0 is the
/// empty text and has no entry.
#[derive(Default, Clone)]
pub(super) struct TextTable {
    ids: FxHashMap<Arc<str>, u32>,
    texts: Vec<Arc<str>>,
}

impl TextTable {
    /// The number of a spelling the table has.
    pub(super) fn id(&self, text: &str) -> Option<u32> {
        if text.is_empty() {
            Some(0)
        } else {
            self.ids.get(text).copied()
        }
    }

    /// Number a spelling not seen before. `None` when the numbers ran out.
    pub(super) fn add(&mut self, text: Arc<str>) -> Option<u32> {
        let id = u32::try_from(self.texts.len() + 1).ok()?;
        self.ids.insert(Arc::clone(&text), id);
        self.texts.push(text);
        Some(id)
    }

    /// The number of `text`, added when new; `shared` is its allocation when
    /// the caller has one to give.
    pub(super) fn number(&mut self, text: &str, shared: Option<&Arc<str>>) -> Option<u32> {
        match self.id(text) {
            Some(id) => Some(id),
            None => self.add(shared.map_or_else(|| Arc::from(text), Arc::clone)),
        }
    }

    /// The spelling a number stands for; `None` for 0, the empty text.
    pub(super) fn text(&self, id: u32) -> Option<&Arc<str>> {
        self.texts.get((id as usize).checked_sub(1)?)
    }

    /// The spellings in the order of their numbers, the first being 1.
    pub(super) fn texts(&self) -> &[Arc<str>] {
        &self.texts
    }

    /// The bytes the table holds, text included.
    pub(super) fn bytes(&self) -> u64 {
        let entry = size_of::<Arc<str>>() * 2 + size_of::<u32>() + 2 * size_of::<usize>();
        self.texts.iter().map(|text| (text.len() + entry) as u64).sum()
    }
}

/// What a row says of an instruction beside its key.
#[derive(Clone, Copy)]
pub(super) struct Row {
    /// The one static target as a signed distance from the key, [`NO_TARGET`]
    /// for none; for a record kept whole, its slot at the keeper.
    target: u32,
    /// The operand text's number.
    operands: u32,
    /// The mnemonic's number.
    mnemonic: u16,
    /// The flow shape's code above the length, or [`WHOLE`] in the length.
    shape: u16,
}

const _: () = assert!(size_of::<Row>() == 12);

impl Row {
    /// How many of a row's targets are callees: its one target is when the
    /// flow calls and the call is not computed.
    pub(super) fn call_count(flow: Flow, has_target: bool) -> u16 {
        u16::from(has_target && flow.is_call && !flow.is_computed)
    }

    /// Whether a row can state a record of this address, length, flow and
    /// targets filed under `key` -- the text aside: the target field it would
    /// carry.
    pub(super) fn target_field(
        key: u64,
        addr: u64,
        len: u32,
        flow: Flow,
        call_count: u16,
        flows: &[u64],
        has_pcode: bool,
    ) -> Option<u32> {
        if addr != key || has_pcode || len >= u32::from(WHOLE) || call_count != Self::call_count(flow, !flows.is_empty()) {
            return None;
        }
        match flows {
            [] => Some(NO_TARGET),
            [target] => match i32::try_from(target.wrapping_sub(key) as i64) {
                Ok(distance) if distance as u32 != NO_TARGET => Some(distance as u32),
                _ => None,
            },
            _ => None,
        }
    }

    /// The row of a record [`Row::target_field`] accepted.
    pub(super) fn new(target: u32, len: u32, flow: Flow, mnemonic: u16, operands: u32) -> Self {
        debug_assert!(len < u32::from(WHOLE));
        Self { target, operands, mnemonic, shape: flow.code() << LEN_BITS | len as u16 }
    }

    /// The row of a record kept whole at `slot`.
    pub(super) fn whole(slot: usize) -> Self {
        Self { target: slot as u32, operands: 0, mnemonic: 0, shape: WHOLE }
    }

    pub(super) fn is_whole(self) -> bool {
        self.shape & LEN_MASK == WHOLE
    }

    /// Where the record of a whole row is kept.
    pub(super) fn slot(self) -> usize {
        self.target as usize
    }

    pub(super) fn len(self) -> u32 {
        u32::from(self.shape & LEN_MASK)
    }

    pub(super) fn flow(self) -> Flow {
        Flow::from_code(self.shape >> LEN_BITS)
    }

    /// The static target of the instruction at `key`, if it has one.
    pub(super) fn target(self, key: u64) -> Option<u64> {
        (self.target != NO_TARGET).then(|| key.wrapping_add(i64::from(self.target as i32) as u64))
    }

    pub(super) fn mnemonic(self) -> u32 {
        u32::from(self.mnemonic)
    }

    pub(super) fn operands(self) -> u32 {
        self.operands
    }

    /// The same row with its text numbered in other tables.
    pub(super) fn renumbered(self, mnemonic: u16, operands: u32) -> Self {
        Self { mnemonic, operands, ..self }
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::{FlowKind, FlowType};
    use super::*;

    #[test]
    fn a_row_gives_back_what_it_was_made_of() {
        let flow: Flow = FlowType { kind: FlowKind::Call, is_call: true, has_fallthrough: true, ..Default::default() }.into();
        let key = 0x1_4000_1000u64;
        for target in [None, Some(key + 5), Some(key - 0x7fff_ffff), Some(key + 0x7fff_ffff)] {
            let flows: Vec<u64> = target.into_iter().collect();
            let field = Row::target_field(key, key, 30, flow, Row::call_count(flow, target.is_some()), &flows, false).unwrap();
            let row = Row::new(field, 30, flow, 65_535, u32::MAX);
            assert!(!row.is_whole());
            assert_eq!((row.len(), row.flow(), row.target(key)), (30, flow, target));
            assert_eq!((row.mnemonic(), row.operands()), (65_535, u32::MAX));
            let moved = row.renumbered(7, 9);
            assert_eq!((moved.mnemonic(), moved.operands(), moved.target(key)), (7, 9, target));
        }
        // What a row does not state.
        assert!(Row::target_field(key, key + 1, 4, flow, 0, &[], false).is_none(), "an address that is not the key");
        assert!(Row::target_field(key, key, 4, flow, 0, &[], true).is_none(), "captured p-code");
        assert!(Row::target_field(key, key, 31, flow, 0, &[], false).is_none(), "thirty-one bytes");
        assert!(Row::target_field(key, key, 4, flow, 1, &[key + 1, key + 2], false).is_none(), "two targets");
        assert!(Row::target_field(key, key, 4, flow, 1, &[key + 0x8000_0000], false).is_none(), "past 2 GiB");
        assert!(Row::target_field(key, key, 4, flow, 1, &[key - 0x8000_0000], false).is_none(), "the value that means none");
        assert!(Row::target_field(key, key, 4, flow, 0, &[key + 5], false).is_none(), "a callee the flow calls, counted as a branch");
        let branch: Flow = FlowType { kind: FlowKind::ConditionalBranch, is_jump: true, ..Default::default() }.into();
        assert!(Row::target_field(key, key, 4, branch, 1, &[key + 5], false).is_none(), "a callee of a flow that does not call");
        assert!(Row::target_field(key, key, 4, branch, 0, &[key + 5], false).is_some());
        let whole = Row::whole(123_456);
        assert!(whole.is_whole());
        assert_eq!(whole.slot(), 123_456);
    }

    #[test]
    fn a_table_numbers_each_spelling_once_from_one() {
        let mut table = TextTable::default();
        assert_eq!(table.number("", None), Some(0));
        assert_eq!(table.number("MOV", None), Some(1));
        let shared: Arc<str> = Arc::from("LEA");
        assert_eq!(table.number("LEA", Some(&shared)), Some(2));
        assert_eq!(table.number("MOV", None), Some(1));
        assert!(Arc::ptr_eq(table.text(2).unwrap(), &shared), "the caller's allocation is the table's");
        assert!(table.text(0).is_none() && table.text(3).is_none());
        assert_eq!(table.texts().len(), 2);
        assert_eq!(table.id("XOR"), None);
        assert!(table.bytes() > 6);
    }
}
