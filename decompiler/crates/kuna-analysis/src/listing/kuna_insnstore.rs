//! Instruction records as sixteen-byte rows in bounded, address-sorted chunks
//! that are their own index.
//!
//! A chunk holds up to [`CHUNK_ROWS`] rows in ascending key order: a key column
//! of offsets from the chunk's base address, and beside it one [`Row`] a key --
//! the flow shape and length, the one static target as a distance, and the
//! mnemonic and operand text as numbers in the store's two text tables. The
//! chunks are kept in a tree by their first key, and every key of one chunk
//! precedes the first key of the next; an exact lookup finds the chunk in the
//! tree and the row by a binary search of its keys.
//!
//! A record a row cannot state -- several static targets or one farther than
//! 2 GiB, captured p-code, a length of 31 bytes or more, an address that is
//! not its key, a mnemonic past the 65 535th distinct one -- is kept whole in
//! its chunk and the row points at it. Nothing is rounded or dropped to make a
//! record fit.
//!
//! So a reader is handed the record, not a reference into the store: a
//! [`Cow`], borrowed for a record kept whole and built from its row otherwise.
//! A record is changed through [`InstructionStore::update`], which files the
//! changed record again.
//!
//! A record that arrives past the end of the last chunk -- the order the
//! parallel walk's merge delivers them in -- fills chunks to the brim. One
//! that arrives inside a full chunk splits it in two.
//!
//! The key a record was inserted under stays its key: an update that changes
//! `Insn::addr` does not move the record.
//!
//! Store snapshots share immutable chunks and the text tables. A write to a
//! shared chunk clones just that chunk; a text not seen before clones the
//! tables once.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::{Bound, RangeBounds};
use std::rc::Rc;
use std::sync::Arc;

use kuna_decomp::kuna_fasthash::FxHashMap;

use super::model::{Flow, Insn, Mnemonic, Operands, Targets};

const CHUNK_ROWS: usize = 1024;

/// The length field's value for a row whose record is kept whole.
const WHOLE: u16 = 31;
const LEN_BITS: u32 = 5;
const LEN_MASK: u16 = (1 << LEN_BITS) - 1;
/// The target field of an instruction without a static target.
const NO_TARGET: u32 = i32::MIN as u32;

#[derive(Default, Clone)]
pub(super) struct InstructionStore {
    /// Every chunk under its first key. No chunk is empty.
    chunks: BTreeMap<u64, Rc<InstructionChunk>>,
    len: usize,
    texts: Rc<Texts>,
}

/// The distinct mnemonic and operand spellings of the records, numbered.
#[derive(Default, Clone)]
struct Texts {
    mnemonics: TextTable,
    operands: TextTable,
}

/// Distinct spellings numbered from 1 in the order they arrived; 0 is the
/// empty text and has no entry.
#[derive(Default, Clone)]
struct TextTable {
    ids: FxHashMap<Arc<str>, u32>,
    texts: Vec<Arc<str>>,
}

impl TextTable {
    fn id(&self, text: &str) -> Option<u32> {
        if text.is_empty() {
            Some(0)
        } else {
            self.ids.get(text).copied()
        }
    }

    /// Number a spelling not seen before. `None` when the numbers ran out.
    fn add(&mut self, text: Arc<str>) -> Option<u32> {
        let id = u32::try_from(self.texts.len() + 1).ok()?;
        self.ids.insert(Arc::clone(&text), id);
        self.texts.push(text);
        Some(id)
    }

    fn text(&self, id: u32) -> Option<&Arc<str>> {
        self.texts.get((id as usize).checked_sub(1)?)
    }
}

/// The number of `text` in the table `pick` selects, adding it when new. A
/// spelling already numbered leaves a shared table shared.
fn text_id(
    texts: &mut Rc<Texts>,
    pick: fn(&mut Texts) -> &mut TextTable,
    peek: fn(&Texts) -> &TextTable,
    text: &str,
    shared: Option<&Arc<str>>,
) -> Option<u32> {
    if let Some(id) = peek(texts).id(text) {
        return Some(id);
    }
    let text = shared.map_or_else(|| Arc::from(text), Arc::clone);
    pick(Rc::make_mut(texts)).add(text)
}

/// What a row says of an instruction beside its key.
#[derive(Clone, Copy)]
struct Row {
    /// The one static target as a signed distance from the key, [`NO_TARGET`]
    /// for none; for a record kept whole, its place in the chunk's `whole`.
    target: u32,
    /// The operand text's number.
    operands: u32,
    /// The mnemonic's number.
    mnemonic: u16,
    /// The flow shape's code above the length, or [`WHOLE`] in the length.
    shape: u16,
}

const _: () = assert!(std::mem::size_of::<Row>() == 12);

/// A record as it is filed: as a row, or whole.
enum Filed {
    Row(Row),
    Whole(Insn),
}

/// A bounded block of instruction records, shared between store snapshots.
/// `keys` is ascending and `rows[i]` is the record of `base + keys[i]`.
struct InstructionChunk {
    base: u64,
    keys: Vec<u32>,
    rows: Vec<Row>,
    /// The records a row cannot state. A slot whose row was replaced or moved
    /// to another chunk stays until the chunk is split or dropped.
    whole: Vec<Insn>,
}

impl InstructionChunk {
    fn empty(base: u64) -> Self {
        Self {
            base,
            keys: Vec::with_capacity(CHUNK_ROWS),
            rows: Vec::with_capacity(CHUNK_ROWS),
            whole: Vec::new(),
        }
    }

    fn of(address: u64, filed: Filed) -> Self {
        let mut chunk = Self::empty(address);
        chunk.place(0, 0, filed);
        chunk
    }

    fn key(&self, at: usize) -> u64 {
        self.base + u64::from(self.keys[at])
    }

    /// `address` as an offset this chunk can hold.
    fn offset(&self, address: u64) -> Option<u32> {
        u32::try_from(address.checked_sub(self.base)?).ok()
    }

    /// The row of `address`, or where it would go.
    fn search(&self, address: u64) -> Result<usize, usize> {
        if address < self.base {
            return Err(0);
        }
        match self.offset(address) {
            Some(offset) => self.keys.binary_search(&offset),
            None => Err(self.keys.len()),
        }
    }

    fn row_of(&mut self, filed: Filed) -> Row {
        match filed {
            Filed::Row(row) => row,
            Filed::Whole(insn) => {
                self.whole.push(insn);
                Row { target: (self.whole.len() - 1) as u32, operands: 0, mnemonic: 0, shape: WHOLE }
            }
        }
    }

    fn place(&mut self, at: usize, offset: u32, filed: Filed) {
        let row = self.row_of(filed);
        self.keys.insert(at, offset);
        self.rows.insert(at, row);
    }

    /// File `filed` over the record at `at` and hand the old one back.
    fn replace(&mut self, at: usize, filed: Filed, texts: &Texts) -> Insn {
        let old = self.read(at, texts).into_owned();
        self.rows[at] = match (filed, self.rows[at]) {
            // A record kept whole that stays whole keeps its slot.
            (Filed::Whole(insn), row) if row.shape & LEN_MASK == WHOLE => {
                self.whole[row.target as usize] = insn;
                row
            }
            (filed, _) => self.row_of(filed),
        };
        old
    }

    /// The record at `at`.
    fn read<'a>(&'a self, at: usize, texts: &Texts) -> Cow<'a, Insn> {
        let row = self.rows[at];
        if row.shape & LEN_MASK == WHOLE {
            return Cow::Borrowed(&self.whole[row.target as usize]);
        }
        let addr = self.key(at);
        let flows = if row.target == NO_TARGET {
            Targets::new()
        } else {
            Targets::from([addr.wrapping_add(i64::from(row.target as i32) as u64)])
        };
        Cow::Owned(Insn {
            addr,
            len: u32::from(row.shape & LEN_MASK),
            flow: Flow::from_code(row.shape >> LEN_BITS),
            flows,
            mnemonic: Mnemonic::from_shared(texts.mnemonics.text(u32::from(row.mnemonic))),
            operands: Operands::from_shared(texts.operands.text(row.operands)),
            pcode: None,
        })
    }

    /// Move the rows from `middle` on into a chunk of their own.
    fn split_off(&mut self, middle: usize) -> Self {
        let mut upper = Self::empty(self.base);
        upper.keys.extend(self.keys.drain(middle..));
        upper.rows.extend(self.rows.drain(middle..));
        // Each half takes the whole records its rows point at, in row order;
        // the slots nothing points at any more go with the old vector.
        let all = std::mem::take(&mut self.whole);
        for chunk in [&mut *self, &mut upper] {
            for row in chunk.rows.iter_mut().filter(|row| row.shape & LEN_MASK == WHOLE) {
                chunk.whole.push(all[row.target as usize].clone());
                row.target = (chunk.whole.len() - 1) as u32;
            }
        }
        upper
    }
}

impl Clone for InstructionChunk {
    fn clone(&self) -> Self {
        let mut chunk = Self::empty(self.base);
        chunk.keys.extend_from_slice(&self.keys);
        chunk.rows.extend_from_slice(&self.rows);
        chunk.whole = self.whole.clone();
        chunk
    }
}

/// Where a new key goes in the chunk whose first key is the greatest not
/// above it.
enum Place {
    /// The key is there already, at this row.
    Taken(usize),
    /// The chunk has room; the key belongs at this row, at this offset.
    Within(usize, u32),
    /// The chunk is full, or the key is past what its offsets reach, and the
    /// key follows its last.
    After,
    /// The chunk is full and the key belongs at this row inside it.
    Split(usize, u32),
}

impl InstructionStore {
    /// The store's shared spelling of a mnemonic.
    pub(super) fn intern_mnemonic(&mut self, text: &str) -> Mnemonic {
        let id = text_id(&mut self.texts, |texts| &mut texts.mnemonics, |texts| &texts.mnemonics, text, None);
        match id.and_then(|id| self.texts.mnemonics.text(id)) {
            Some(shared) => Mnemonic::from_shared(Some(shared)),
            None => Mnemonic::from(text),
        }
    }

    /// The store's shared spelling of operand text.
    pub(super) fn intern_operands(&mut self, text: &str) -> Operands {
        let id = text_id(&mut self.texts, |texts| &mut texts.operands, |texts| &texts.operands, text, None);
        match id.and_then(|id| self.texts.operands.text(id)) {
            Some(shared) => Operands::from_shared(Some(shared)),
            None => Operands::from(text),
        }
    }

    /// `insn` as it is filed under `address`: a row when a row states all of
    /// it, the record itself otherwise.
    fn file(&mut self, address: u64, insn: Insn) -> Filed {
        if insn.addr != address || insn.pcode.is_some() || insn.len >= u32::from(WHOLE) {
            return Filed::Whole(insn);
        }
        let target = match insn.flows.as_slice() {
            [] => NO_TARGET,
            [target] => match i32::try_from(target.wrapping_sub(address) as i64) {
                Ok(distance) if distance as u32 != NO_TARGET => distance as u32,
                _ => return Filed::Whole(insn),
            },
            _ => return Filed::Whole(insn),
        };
        let mnemonic = text_id(
            &mut self.texts,
            |texts| &mut texts.mnemonics,
            |texts| &texts.mnemonics,
            insn.mnemonic.as_str(),
            insn.mnemonic.shared(),
        )
        .and_then(|id| u16::try_from(id).ok());
        let operands = text_id(
            &mut self.texts,
            |texts| &mut texts.operands,
            |texts| &texts.operands,
            insn.operands.as_str(),
            insn.operands.shared(),
        );
        let (Some(mnemonic), Some(operands)) = (mnemonic, operands) else {
            return Filed::Whole(insn);
        };
        Filed::Row(Row {
            target,
            operands,
            mnemonic,
            shape: insn.flow.code() << LEN_BITS | insn.len as u16,
        })
    }

    pub fn insert(&mut self, address: u64, insn: Insn) -> Option<Insn> {
        let filed = self.file(address, insn);
        let home = self.chunks.range(..=address).next_back().map(|(&first, chunk)| {
            let full = chunk.keys.len() >= CHUNK_ROWS;
            let place = match (chunk.search(address), chunk.offset(address)) {
                (Ok(at), _) => Place::Taken(at),
                (Err(at), Some(offset)) if !full => Place::Within(at, offset),
                (Err(at), Some(offset)) if at < chunk.keys.len() => Place::Split(at, offset),
                (Err(_), _) => Place::After,
            };
            (first, place)
        });
        let Some((first, place)) = home else {
            // The key precedes every chunk: it becomes the first key of the
            // first chunk -- which is then counted from it -- or of a new one
            // when that is full or would reach too far.
            let roomy = self
                .chunks
                .first_key_value()
                .filter(|(_, chunk)| {
                    chunk.keys.len() < CHUNK_ROWS
                        && u32::try_from(chunk.key(chunk.keys.len() - 1) - address).is_ok()
                })
                .map(|(&first, _)| first);
            match roomy.and_then(|first| self.chunks.remove(&first)) {
                Some(mut shared) => {
                    let chunk = Rc::make_mut(&mut shared);
                    let shift = (chunk.base - address) as u32;
                    chunk.keys.iter_mut().for_each(|key| *key += shift);
                    chunk.base = address;
                    chunk.place(0, 0, filed);
                    self.chunks.insert(address, shared);
                }
                None => {
                    self.chunks.insert(address, Rc::new(InstructionChunk::of(address, filed)));
                }
            }
            self.len += 1;
            return None;
        };
        if let Place::After = place {
            self.chunks.insert(address, Rc::new(InstructionChunk::of(address, filed)));
            self.len += 1;
            return None;
        }
        let texts = Rc::clone(&self.texts);
        let chunk = Rc::make_mut(self.chunks.get_mut(&first)?);
        match place {
            Place::Taken(at) => return Some(chunk.replace(at, filed, &texts)),
            Place::Within(at, offset) => chunk.place(at, offset, filed),
            Place::Split(at, offset) => {
                let middle = chunk.keys.len() / 2;
                let mut upper = chunk.split_off(middle);
                if at <= middle {
                    chunk.place(at, offset, filed);
                } else {
                    upper.place(at - middle, offset, filed);
                }
                let upper_first = upper.key(0);
                self.chunks.insert(upper_first, Rc::new(upper));
            }
            Place::After => {}
        }
        self.len += 1;
        None
    }

    /// The chunk that would hold `address`, and the row it is at.
    fn find(&self, address: u64) -> Option<(&InstructionChunk, usize)> {
        let (_, chunk) = self.chunks.range(..=address).next_back()?;
        let at = chunk.search(address).ok()?;
        Some((chunk, at))
    }

    pub fn get(&self, address: &u64) -> Option<Cow<'_, Insn>> {
        let (chunk, at) = self.find(*address)?;
        Some(chunk.read(at, &self.texts))
    }

    /// Change the record under `address` and file it again under the same
    /// key. False when there is none.
    pub fn update(&mut self, address: &u64, change: impl FnOnce(&mut Insn)) -> bool {
        let Some(mut insn) = self.get(address).map(Cow::into_owned) else {
            return false;
        };
        change(&mut insn);
        self.insert(*address, insn);
        true
    }

    pub fn contains_key(&self, address: &u64) -> bool {
        self.find(*address).is_some()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
        self.chunks.values().flat_map(|chunk| (0..chunk.keys.len()).map(move |at| chunk.key(at)))
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (u64, Cow<'_, Insn>)> {
        let texts = &*self.texts;
        self.chunks
            .values()
            .flat_map(move |chunk| (0..chunk.keys.len()).map(move |at| (chunk.key(at), chunk.read(at, texts))))
    }

    /// Return an address-ordered, double-ended view with the same bound
    /// semantics as `BTreeMap::range`. The bounds pick the chunks; binary
    /// searches trim the rows of each.
    pub fn range(
        &self,
        bounds: impl RangeBounds<u64>,
    ) -> impl DoubleEndedIterator<Item = (u64, Cow<'_, Insn>)> {
        let start = owned_bound(bounds.start_bound());
        let end = owned_bound(bounds.end_bound());
        // `BTreeMap::range` validates bounds while constructing its range
        // only when the map has a root. An empty map therefore returns an
        // empty iterator even for an otherwise-invalid range.
        let chunk_bounds = if self.chunks.is_empty() {
            (Bound::Unbounded, Bound::Unbounded)
        } else {
            assert_valid_range(&start, &end);
            // The first chunk that can hold a key of the range is the one
            // whose first key is the greatest not above the start.
            let from = match start {
                Bound::Unbounded => None,
                Bound::Included(address) | Bound::Excluded(address) => {
                    self.chunks.range(..=address).next_back().map(|(&first, _)| first)
                }
            };
            (from.map_or(Bound::Unbounded, Bound::Included), end)
        };
        let texts = &*self.texts;
        self.chunks.range(chunk_bounds).flat_map(move |(_, chunk)| {
            // The first row at or past `address`, and the first row past it.
            let at = |address: u64| match chunk.search(address) {
                Ok(at) => (at, at + 1),
                Err(at) => (at, at),
            };
            let first = match start {
                Bound::Included(address) => at(address).0,
                Bound::Excluded(address) => at(address).1,
                Bound::Unbounded => 0,
            };
            let last = match end {
                Bound::Included(address) => at(address).1,
                Bound::Excluded(address) => at(address).0,
                Bound::Unbounded => chunk.keys.len(),
            };
            // A chunk the range only touches can trim to nothing.
            (first..last.max(first)).map(move |at| (chunk.key(at), chunk.read(at, texts)))
        })
    }
}

fn owned_bound(bound: Bound<&u64>) -> Bound<u64> {
    match bound {
        Bound::Included(address) => Bound::Included(*address),
        Bound::Excluded(address) => Bound::Excluded(*address),
        Bound::Unbounded => Bound::Unbounded,
    }
}

fn assert_valid_range(start: &Bound<u64>, end: &Bound<u64>) {
    let invalid = match (start, end) {
        (Bound::Included(a), Bound::Included(b)) => a > b,
        (Bound::Included(a), Bound::Excluded(b)) => a > b,
        (Bound::Excluded(a), Bound::Included(b)) => a > b,
        (Bound::Excluded(a), Bound::Excluded(b)) => a >= b,
        _ => false,
    };
    assert!(!invalid, "range start is greater than range end");
}

impl FromIterator<(u64, Insn)> for InstructionStore {
    fn from_iter<T: IntoIterator<Item = (u64, Insn)>>(iter: T) -> Self {
        let mut store = Self::default();
        for (address, insn) in iter {
            store.insert(address, insn);
        }
        store
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::{FlowKind, FlowType, RawOp};
    use super::*;
    use kuna_num::opcodes::OpCode;
    use std::collections::BTreeMap;
    use std::ops::Bound;

    fn insn(addr: u64) -> Insn {
        Insn {
            addr,
            len: 3,
            flow: FlowType {
                has_fallthrough: true,
                ..FlowType::default()
            }.into(),
            flows: vec![addr.wrapping_add(17)].into(),
            mnemonic: format!("op_{addr}").into(),
            operands: format!("target_{addr}").into(),
            pcode: Some(Box::new(vec![RawOp {
                opcode: OpCode::CPUI_RETURN,
                in0: None,
            }])),
        }
    }

    fn nth(store: &InstructionStore, n: usize) -> &Rc<InstructionChunk> {
        store.chunks.values().nth(n).unwrap()
    }

    fn same(actual: &Insn, expected: &Insn) {
        assert_eq!(actual.addr, expected.addr);
        assert_eq!(actual.len, expected.len);
        assert_eq!(actual.fall_through(), expected.fall_through());
        assert_eq!(actual.flow, expected.flow);
        assert_eq!(actual.flows, expected.flows);
        assert_eq!(actual.mnemonic, expected.mnemonic);
        assert_eq!(actual.operands, expected.operands);
        assert_eq!(
            actual.pcode.as_ref().map(|ops| ops.iter().map(|op| op.opcode).collect::<Vec<_>>()),
            expected.pcode.as_ref().map(|ops| ops.iter().map(|op| op.opcode).collect::<Vec<_>>())
        );
    }

    #[test]
    fn unordered_inserts_replacements_and_ranges_match_the_instruction_map() {
        let addresses: Vec<_> = (0..CHUNK_ROWS * 3 + 17)
            .map(|n| n as u64 * 7 + 3)
            .chain([0, u64::MAX])
            .collect();
        let mut store = InstructionStore::default();
        let mut expected = BTreeMap::new();
        for &addr in addresses.iter().rev() {
            store.insert(addr, insn(addr));
            expected.insert(addr, insn(addr));
        }
        for &addr in &[0, addresses[CHUNK_ROWS], u64::MAX] {
            let mut replacement = insn(addr);
            replacement.len = 5;
            same(
                &store.insert(addr, replacement.clone()).unwrap(),
                &expected.insert(addr, replacement).unwrap(),
            );
        }
        assert_eq!(store.len(), expected.len());
        assert_eq!(
            store.keys().collect::<Vec<_>>(),
            expected.keys().copied().collect::<Vec<_>>()
        );
        for (&addr, insn) in &expected {
            assert!(store.contains_key(&addr));
            same(&store.get(&addr).unwrap(), insn);
        }
        assert!(store.get(&1).is_none());
        for (start, end) in [
            (0, 0),
            (0, 100),
            (9, 5000),
            (7000, 20000),
            (u64::MAX, u64::MAX),
        ] {
            let got: Vec<_> = store.range(start..=end).collect();
            let want: Vec<_> = expected.range(start..=end).collect();
            assert_eq!(got.len(), want.len());
            for ((a, actual), (b, expected)) in got.into_iter().zip(want) {
                assert_eq!(a, *b);
                same(&actual, expected);
            }
        }
        assert_eq!(
            store.range(..u64::MAX).next_back().unwrap().0,
            *expected.range(..u64::MAX).next_back().unwrap().0
        );
        for ((a, actual), (b, expected)) in store.iter().rev().zip(expected.iter().rev()) {
            assert_eq!(a, *b);
            same(&actual, expected);
        }
        assert_eq!(
            store
                .chunks
                .values()
                .map(|chunk| chunk.rows.len())
                .sum::<usize>(),
            store.len()
        );
        assert!(store
            .chunks
            .values()
            .all(|chunk| chunk.rows.capacity() == CHUNK_ROWS && chunk.keys.len() == chunk.rows.len()));
        // Every chunk is filed under its first key and ends before the next.
        let firsts: Vec<u64> = store.chunks.keys().copied().collect();
        for (n, (first, chunk)) in store.chunks.iter().enumerate() {
            assert_eq!(*first, chunk.key(0));
            assert!(chunk.keys.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(firsts.get(n + 1).is_none_or(|next| chunk.key(chunk.keys.len() - 1) < *next));
        }
    }

    #[test]
    fn cloned_chunks_detach_independently_for_mutation_and_replacement() {
        let mut prior: InstructionStore = (0..CHUNK_ROWS * 2 + 2)
            .map(|n| (n as u64, insn(n as u64)))
            .collect();
        let mut next = prior.clone();

        assert!(Rc::ptr_eq(nth(&prior, 0), nth(&next, 0)));
        assert!(Rc::ptr_eq(nth(&prior, 1), nth(&next, 1)));
        assert!(Rc::ptr_eq(nth(&prior, 2), nth(&next, 2)));

        // Mutating the clone at the last row of a full chunk detaches that
        // chunk. Its vectors and p-code remain independent of the prior.
        assert!(next.update(&((CHUNK_ROWS - 1) as u64), |row| {
            row.flows.push(9000);
            row.operands = format!("{}_changed", row.operands).into();
            row.pcode.as_mut().unwrap().push(RawOp {
                opcode: OpCode::CPUI_COPY,
                in0: None,
            });
        }));
        assert!(!Rc::ptr_eq(nth(&prior, 0), nth(&next, 0)));
        assert!(Rc::ptr_eq(nth(&prior, 1), nth(&next, 1)));
        assert!(Rc::ptr_eq(nth(&prior, 2), nth(&next, 2)));
        same(
            &prior.get(&((CHUNK_ROWS - 1) as u64)).unwrap(),
            &insn((CHUNK_ROWS - 1) as u64),
        );
        assert_eq!(
            prior
                .get(&((CHUNK_ROWS - 1) as u64))
                .unwrap()
                .pcode
                .as_ref()
                .unwrap()
                .len(),
            1
        );
        let changed = next.get(&((CHUNK_ROWS - 1) as u64)).unwrap();
        assert_eq!(changed.flows, [CHUNK_ROWS as u64 - 1 + 17, 9000]);
        assert_eq!(
            changed.operands,
            format!("target_{}_changed", CHUNK_ROWS - 1)
        );
        assert_eq!(changed.pcode.as_ref().unwrap().len(), 2);

        // Mutating the prior snapshot independently detaches its partial tail.
        assert!(prior.update(&((CHUNK_ROWS * 2) as u64), |row| {
            row.flows.push(8000);
            row.operands = format!("{}_prior", row.operands).into();
            row.pcode.as_mut().unwrap().pop();
        }));
        assert!(Rc::ptr_eq(nth(&prior, 1), nth(&next, 1)));
        assert!(!Rc::ptr_eq(nth(&prior, 2), nth(&next, 2)));
        assert_eq!(
            prior.get(&((CHUNK_ROWS * 2) as u64)).unwrap().flows.len(),
            2
        );
        assert_eq!(next.get(&((CHUNK_ROWS * 2) as u64)).unwrap().flows.len(), 1);
        assert_eq!(
            prior.get(&((CHUNK_ROWS * 2) as u64)).unwrap().operands,
            format!("target_{}_prior", CHUNK_ROWS * 2)
        );
        assert_eq!(
            next.get(&((CHUNK_ROWS * 2) as u64)).unwrap().operands,
            format!("target_{}", CHUNK_ROWS * 2)
        );
        assert!(prior
            .get(&((CHUNK_ROWS * 2) as u64))
            .unwrap()
            .pcode
            .as_ref()
            .unwrap()
            .is_empty());
        assert_eq!(
            next.get(&((CHUNK_ROWS * 2) as u64))
                .unwrap()
                .pcode
                .as_ref()
                .unwrap()
                .len(),
            1
        );

        // Replacement in the clone detaches an untouched shared chunk, returns
        // its old row, and cannot alter the prior snapshot.
        let mut replacement = insn(CHUNK_ROWS as u64);
        replacement.operands = "replacement".into();
        let mut removed = next.insert(CHUNK_ROWS as u64, replacement).unwrap();
        same(&removed, &insn(CHUNK_ROWS as u64));
        removed.flows.push(7000);
        removed.operands = format!("{}_removed", removed.operands).into();
        assert!(!Rc::ptr_eq(nth(&prior, 1), nth(&next, 1)));
        assert_eq!(
            prior.get(&(CHUNK_ROWS as u64)).unwrap().operands,
            format!("target_{}", CHUNK_ROWS)
        );
        assert_eq!(
            next.get(&(CHUNK_ROWS as u64)).unwrap().operands,
            "replacement"
        );
        assert_eq!(prior.get(&(CHUNK_ROWS as u64)).unwrap().flows.len(), 1);
        assert_eq!(next.get(&(CHUNK_ROWS as u64)).unwrap().flows.len(), 1);
    }

    #[test]
    fn appending_to_a_nested_clone_detaches_only_the_partial_tail() {
        let prior: InstructionStore = (0..CHUNK_ROWS + 7)
            .map(|n| (n as u64, insn(n as u64)))
            .collect();
        let next = prior.clone();
        let mut newest = next.clone();

        assert!(Rc::ptr_eq(nth(&prior, 0), nth(&next, 0)));
        assert!(Rc::ptr_eq(nth(&next, 0), nth(&newest, 0)));
        assert!(Rc::ptr_eq(nth(&prior, 1), nth(&newest, 1)));

        for n in CHUNK_ROWS + 7..CHUNK_ROWS * 3 + 5 {
            newest.insert(n as u64, insn(n as u64));
        }

        assert!(Rc::ptr_eq(nth(&prior, 0), nth(&newest, 0)));
        assert!(!Rc::ptr_eq(nth(&prior, 1), nth(&newest, 1)));
        same(&prior.get(&1).unwrap(), &insn(1));
        same(&next.get(&1).unwrap(), &insn(1));
        assert_eq!(prior.len(), CHUNK_ROWS + 7);
        assert_eq!(next.len(), CHUNK_ROWS + 7);
        assert_eq!(newest.len(), CHUNK_ROWS * 3 + 5);
        assert!(prior.get(&((CHUNK_ROWS * 3) as u64)).is_none());
        same(
            &newest.get(&((CHUNK_ROWS * 3) as u64)).unwrap(),
            &insn((CHUNK_ROWS * 3) as u64),
        );
        let capacity: usize = newest
            .chunks
            .values()
            .map(|chunk| chunk.rows.capacity())
            .sum();
        assert!(capacity - newest.len() < CHUNK_ROWS);
    }

    #[test]
    fn a_row_inside_a_full_chunk_splits_it_and_every_row_is_still_found() {
        let mut store: InstructionStore = (0..CHUNK_ROWS as u64 * 2)
            .map(|n| (n * 4, insn(n * 4)))
            .collect();
        assert_eq!(store.chunks.len(), 2);
        let untouched = Rc::clone(nth(&store, 1));

        // Into the middle of the first chunk, then right behind that row.
        assert!(store.insert(CHUNK_ROWS as u64 * 2 + 1, insn(1)).is_none());
        assert!(store.insert(CHUNK_ROWS as u64 * 2 + 2, insn(2)).is_none());
        assert_eq!(store.chunks.len(), 3);
        assert!(Rc::ptr_eq(&untouched, nth(&store, 2)), "the other chunk is not rewritten");
        assert_eq!(store.len(), CHUNK_ROWS * 2 + 2);
        let keys: Vec<u64> = store.keys().collect();
        assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
        for n in 0..CHUNK_ROWS as u64 * 2 {
            same(&store.get(&(n * 4)).unwrap(), &insn(n * 4));
        }
        same(&store.get(&(CHUNK_ROWS as u64 * 2 + 1)).unwrap(), &insn(1));
        assert!(store.get(&(CHUNK_ROWS as u64 * 2 + 3)).is_none());

        // Before everything: the first chunk takes it and is filed anew.
        assert!(store.insert(0, insn(0)).is_some());
        let mut low: InstructionStore = [(8u64, insn(8)), (12, insn(12))].into_iter().collect();
        assert!(low.insert(4, insn(4)).is_none());
        assert_eq!(low.chunks.len(), 1);
        assert_eq!(low.keys().collect::<Vec<_>>(), [4, 8, 12]);
        assert_eq!(low.range(..8).next_back().unwrap().0, 4);
    }

    #[test]
    fn generated_sparse_page_queries_match_a_btree_map_oracle() {
        let mut addresses: Vec<_> = (0..160u64)
            .map(|n| ((n * 73 % 193) << 12) | (n * 997 % 4096))
            .collect();
        addresses.extend([0, 4095, 4096, 8191, 8192, u64::MAX - 1, u64::MAX]);

        let mut store = InstructionStore::default();
        let mut expected = BTreeMap::new();
        for (ordinal, &address) in addresses.iter().rev().enumerate() {
            let mut row = insn(address);
            row.len = (ordinal % 11 + 1) as u32;
            store.insert(address, row.clone());
            expected.insert(address, row);
        }

        // Replacements must preserve one slot and return the prior record.
        for &address in addresses.iter().step_by(9) {
            let mut replacement = insn(address);
            replacement.len = 77;
            same(
                &store.insert(address, replacement.clone()).unwrap(),
                &expected.insert(address, replacement).unwrap(),
            );
        }

        assert_eq!(store.len(), expected.len());
        assert_eq!(
            store.keys().collect::<Vec<_>>(),
            expected.keys().copied().collect::<Vec<_>>()
        );
        for (&address, expected_row) in &expected {
            assert!(store.contains_key(&address));
            same(&store.get(&address).unwrap(), expected_row);
        }
        assert!(!store.contains_key(&1));

        let alternate: InstructionStore = expected
            .iter()
            .rev()
            .map(|(&address, row)| (address, row.clone()))
            .collect();
        for ((actual_address, actual), (alternate_address, alternate_row)) in
            store.iter().zip(alternate.iter())
        {
            assert_eq!(actual_address, alternate_address);
            same(&*actual, &*alternate_row);
        }

        // Bounds come from the data and mix inclusive/exclusive edges across
        // ordinary, page-boundary, sparse, and extreme addresses.
        let probes: Vec<_> = addresses.iter().step_by(7).copied().collect();
        for (i, &left) in probes.iter().enumerate() {
            for &right in probes.iter().skip(i) {
                let (low, high) = (left.min(right), left.max(right));
                for start in [Bound::Included(low), Bound::Excluded(low)] {
                    for end in [Bound::Included(high), Bound::Excluded(high)] {
                        if low == high
                            && matches!(start, Bound::Excluded(_))
                            && matches!(end, Bound::Excluded(_))
                        {
                            continue; // BTreeMap::range also rejects this pair.
                        }
                        let got: Vec<_> = store.range((start, end)).collect();
                        let want: Vec<_> = expected.range((start, end)).collect();
                        assert_eq!(got.len(), want.len());
                        for ((actual_addr, actual), (want_addr, want)) in got.into_iter().zip(want)
                        {
                            assert_eq!(actual_addr, *want_addr);
                            same(&actual, want);
                        }
                    }
                }
            }
        }

        for (start, end) in [
            (Bound::Unbounded, Bound::Included(u64::MAX)),
            (Bound::Excluded(0), Bound::Unbounded),
            (Bound::Unbounded, Bound::Excluded(0)),
            (Bound::Included(4096), Bound::Excluded(4096)),
        ] {
            let got: Vec<_> = store.range((start, end)).collect();
            let want: Vec<_> = expected.range((start, end)).collect();
            assert_eq!(got.len(), want.len());
            for ((actual_addr, actual), (want_addr, want)) in got.into_iter().zip(want) {
                assert_eq!(actual_addr, *want_addr);
                same(&actual, want);
            }
        }
        assert_eq!(
            store
                .range(..)
                .rev()
                .map(|(address, _)| address)
                .collect::<Vec<_>>(),
            expected.keys().rev().copied().collect::<Vec<_>>()
        );
    }

    #[test]
    fn mutable_instruction_address_does_not_change_its_indexed_key() {
        let mut store: InstructionStore = [4095, 4096, 8192]
            .into_iter()
            .map(|address| (address, insn(address)))
            .collect();

        assert!(store.update(&4096, |row| row.addr = u64::MAX));

        assert_eq!(store.get(&4096).unwrap().addr, u64::MAX);
        assert!(store.get(&u64::MAX).is_none());
        assert_eq!(
            store.keys().collect::<Vec<_>>(),
            [4095, 4096, 8192]
        );
        assert_eq!(
            store
                .range(..)
                .map(|(address, _)| address)
                .collect::<Vec<_>>(),
            [4095, 4096, 8192]
        );
    }

    #[test]
    fn bounded_reverse_range_crosses_page_boundaries() {
        let addresses = [4094, 4095, 4096, 8191, 8192, 8193];
        let store: InstructionStore = addresses
            .iter()
            .rev()
            .map(|&address| (address, insn(address)))
            .collect();
        let expected: BTreeMap<_, _> = addresses
            .iter()
            .map(|&address| (address, insn(address)))
            .collect();
        let bounds = (Bound::Included(4095), Bound::Excluded(8193));

        let got = store
            .range(bounds)
            .rev()
            .map(|(address, _)| address)
            .collect::<Vec<_>>();
        let want = expected
            .range(bounds)
            .rev()
            .map(|(&address, _)| address)
            .collect::<Vec<_>>();

        assert_eq!(got, want);
        assert_eq!(got, [8192, 8191, 4096, 4095]);
    }

    #[test]
    fn range_bound_validation_matches_btree_map_on_empty_and_populated_stores() {
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let invalid_bounds = [
            (Bound::Included(8), Bound::Included(3)),
            (Bound::Included(8), Bound::Excluded(3)),
            (Bound::Excluded(8), Bound::Included(3)),
            (Bound::Excluded(8), Bound::Excluded(3)),
            (Bound::Excluded(5), Bound::Excluded(5)),
        ];
        let valid_empty_bounds = [
            (Bound::Included(5), Bound::Excluded(5)),
            (Bound::Excluded(5), Bound::Included(5)),
        ];

        for populated in [false, true] {
            let mut store = InstructionStore::default();
            let mut expected = BTreeMap::new();
            if populated {
                for address in [1, 5, 9] {
                    store.insert(address, insn(address));
                    expected.insert(address, insn(address));
                }
            }

            for bounds in invalid_bounds {
                let btree_panics = catch_unwind(AssertUnwindSafe(|| {
                    let _ = expected.range(bounds).next();
                }))
                .is_err();
                let store_panics = catch_unwind(AssertUnwindSafe(|| {
                    let _ = store.range(bounds).next();
                }))
                .is_err();
                assert_eq!(
                    store_panics, btree_panics,
                    "range behavior differs for populated={populated}, bounds={bounds:?}"
                );
            }

            for bounds in valid_empty_bounds {
                assert!(expected.range(bounds).next().is_none());
                assert!(store.range(bounds).next().is_none());
            }
        }
    }

    /// A record as the walk produces it: no p-code, so a row can state it.
    fn plain(addr: u64, len: u32, targets: &[u64], mnemonic: &str, operands: &str) -> Insn {
        Insn {
            addr,
            len,
            flow: FlowType {
                kind: if targets.is_empty() { FlowKind::Fallthrough } else { FlowKind::ConditionalBranch },
                is_jump: !targets.is_empty(),
                is_conditional: !targets.is_empty(),
                has_fallthrough: true,
                ..FlowType::default()
            }
            .into(),
            flows: targets.into(),
            mnemonic: mnemonic.into(),
            operands: operands.into(),
            pcode: None,
        }
    }

    fn whole_records(store: &InstructionStore) -> usize {
        store
            .chunks
            .values()
            .map(|chunk| chunk.rows.iter().filter(|row| row.shape & LEN_MASK == WHOLE).count())
            .sum()
    }

    #[test]
    fn a_row_states_the_record_or_the_record_is_kept_whole() {
        const BASE: u64 = 0x1_4000_0000;
        let near = i32::MAX as u64;
        // (the record, whether a row states it)
        let cases = [
            (plain(BASE, 1, &[], "", ""), true),
            (plain(BASE + 1, 5, &[BASE + 0x100], "CALL", "0x140000100"), true),
            (plain(BASE + 6, 2, &[BASE - 0x40], "JNZ", "0x13fffffc0"), true),
            (plain(BASE + 8, 30, &[], "VFMADD231PS", "ZMM1,ZMM2,ZMM3"), true),
            (plain(BASE + 38, 6, &[BASE + 38 + near], "JMP", "far"), true),
            (plain(BASE + 44, 6, &[BASE + 44 - near], "JMP", "back"), true),
            // One past what a signed distance holds, and the value that means "none".
            (plain(BASE + 50, 6, &[BASE + 50 + near + 1], "JMP", "farther"), false),
            (plain(BASE + 56, 6, &[BASE + 56 - near - 1], "JMP", "the sentinel"), false),
            (plain(BASE + 62, 2, &[BASE + 0x200, BASE + 0x300], "JMP", "[RAX*8]"), false),
            (plain(BASE + 64, 31, &[], "DB", "thirty-one bytes"), false),
            (plain(BASE + 95, 100_000, &[], "DB", "a long run"), false),
        ];
        let mut store = InstructionStore::default();
        for (insn, _) in cases.iter().rev() {
            assert!(store.insert(insn.addr, insn.clone()).is_none());
        }
        let mut with_pcode = plain(BASE + 0x2_0000, 3, &[], "RET", "");
        with_pcode.pcode = Some(Box::new(vec![RawOp { opcode: OpCode::CPUI_RETURN, in0: None }]));
        store.insert(with_pcode.addr, with_pcode.clone());

        for (insn, as_row) in &cases {
            let read = store.get(&insn.addr).unwrap();
            same(&read, insn);
            assert_eq!(read.mnemonic, insn.mnemonic);
            assert_eq!(read.fall_through(), insn.fall_through());
            assert!(read.pcode.is_none());
            assert_eq!(matches!(read, Cow::Owned(_)), *as_row, "{insn:?}");
        }
        same(&store.get(&with_pcode.addr).unwrap(), &with_pcode);
        assert_eq!(whole_records(&store), cases.iter().filter(|(_, row)| !row).count() + 1);
        assert_eq!(store.len(), cases.len() + 1);
        let listed: Vec<u64> = store.iter().map(|(key, insn)| {
            assert_eq!(key, insn.addr);
            key
        }).collect();
        assert!(listed.windows(2).all(|pair| pair[0] < pair[1]));

        // A row that becomes a whole record and one that becomes a row again.
        assert!(store.update(&BASE, |insn| insn.flows.push(BASE + 0x10)));
        assert!(store.update(&BASE, |insn| insn.flows.push(BASE + 0x20)));
        assert_eq!(store.get(&BASE).unwrap().flows, [BASE + 0x10, BASE + 0x20]);
        let mut back = plain(BASE, 1, &[BASE + 0x10], "", "");
        same(&store.insert(BASE, back.clone()).unwrap(), &{
            let mut was = plain(BASE, 1, &[BASE + 0x10, BASE + 0x20], "", "");
            was.flow = plain(BASE, 1, &[], "", "").flow;
            was
        });
        back.flow = plain(BASE, 1, &[BASE + 0x10], "", "").flow;
        same(&store.get(&BASE).unwrap(), &back);
        assert!(matches!(store.get(&BASE).unwrap(), Cow::Owned(_)));
        assert!(!store.update(&(BASE + 3), |_| unreachable!("nothing is filed there")));
    }

    #[test]
    fn equal_text_is_one_allocation_and_a_snapshot_keeps_its_own_table() {
        let mut store = InstructionStore::default();
        let shared = store.intern_operands("EDI,0x2");
        for n in 0..4u64 {
            let mut insn = plain(n * 4, 4, &[], "MOV", "");
            insn.operands = if n % 2 == 0 { shared.clone() } else { "EDI,0x2".into() };
            store.insert(insn.addr, insn);
        }
        let texts: Vec<Operands> = store.iter().map(|(_, insn)| insn.operands.clone()).collect();
        assert!(texts.iter().all(|text| std::ptr::eq(text.as_str(), shared.as_str())));
        assert_eq!(store.texts.operands.texts.len(), 1);
        assert_eq!(store.texts.mnemonics.texts.len(), 1);

        let prior = store.clone();
        assert!(Rc::ptr_eq(&prior.texts, &store.texts));
        // A spelling both know leaves the table shared; a new one copies it once.
        store.insert(16, plain(16, 4, &[], "MOV", "EDI,0x2"));
        assert!(Rc::ptr_eq(&prior.texts, &store.texts));
        store.insert(20, plain(20, 4, &[], "XOR", "EAX,EAX"));
        assert!(!Rc::ptr_eq(&prior.texts, &store.texts));
        assert_eq!(prior.texts.mnemonics.texts.len(), 1);
        assert_eq!(store.get(&20).unwrap().mnemonic, "XOR");
        assert_eq!(prior.get(&0).unwrap().operands, "EDI,0x2");
        assert!(prior.get(&20).is_none());
    }

    #[test]
    fn a_chunk_reaches_four_gibibytes_and_is_counted_from_its_first_key() {
        const REACH: u64 = u32::MAX as u64;
        let mut store = InstructionStore::default();
        store.insert(1000, plain(1000, 2, &[], "", ""));
        store.insert(1000 + REACH, plain(1000 + REACH, 2, &[], "", ""));
        assert_eq!(store.chunks.len(), 1, "the last offset a chunk holds");
        store.insert(1001 + REACH, plain(1001 + REACH, 2, &[], "", ""));
        assert_eq!(store.chunks.len(), 2, "one past it starts a chunk");

        // Below the first key: the chunk is counted from the new key while the
        // rows it has stay in reach, and a chunk of its own is started after.
        store.insert(999, plain(999, 1, &[], "", ""));
        assert_eq!(store.chunks.len(), 3);
        let mut low = InstructionStore::default();
        low.insert(500, plain(500, 2, &[450], "JMP", "back"));
        low.insert(600, plain(600, 2, &[], "", ""));
        low.insert(400, plain(400, 2, &[], "", ""));
        assert_eq!(low.chunks.len(), 1);
        assert_eq!(nth(&low, 0).base, 400);
        assert_eq!(low.keys().collect::<Vec<_>>(), [400, 500, 600]);
        assert_eq!(low.get(&500).unwrap().flows, [450]);

        for key in [999, 1000, 1000 + REACH, 1001 + REACH] {
            assert_eq!(store.get(&key).unwrap().addr, key);
        }
        assert!(store.get(&(1002 + REACH)).is_none());
        assert_eq!(store.keys().collect::<Vec<_>>(), [999, 1000, 1000 + REACH, 1001 + REACH]);
        assert_eq!(store.range(1000..=1000 + REACH).count(), 2);
    }

    #[test]
    fn rows_and_whole_records_in_any_order_match_a_btree_map_oracle() {
        // A spread of addresses in an order that is neither ascending nor
        // descending, every seventh record one a row cannot state.
        let count = (CHUNK_ROWS * 5 + 123) as u64;
        let record = |n: u64| {
            let addr = 0x40_0000 + n * 3;
            let targets: Vec<u64> = match n % 7 {
                0 => vec![addr + 9, addr + 90],
                1 | 2 => vec![addr.wrapping_sub(n)],
                _ => Vec::new(),
            };
            plain(addr, (n % 15 + 1) as u32, &targets, ["MOV", "LEA", "CALL"][(n % 3) as usize], &format!("R{}", n % 40))
        };
        let mut store = InstructionStore::default();
        let mut expected = BTreeMap::new();
        for step in 0..count {
            let insn = record(step * 7919 % count);
            assert!(store.insert(insn.addr, insn.clone()).is_none());
            expected.insert(insn.addr, insn);
        }
        // Replace every fifth: rows by whole records and the other way round.
        for n in (0..count).step_by(5) {
            let mut insn = record(n + 1);
            insn.addr = record(n).addr;
            same(&store.insert(insn.addr, insn.clone()).unwrap(), &expected.insert(insn.addr, insn).unwrap());
        }
        assert_eq!(store.len(), expected.len());
        assert!(whole_records(&store) > CHUNK_ROWS / 2);
        assert!(store.chunks.values().all(|chunk| !chunk.keys.is_empty() && chunk.keys.len() <= CHUNK_ROWS));
        for ((key, actual), (want_key, want)) in store.iter().zip(expected.iter()) {
            assert_eq!(key, *want_key);
            same(&actual, want);
            assert_eq!(actual.mnemonic, want.mnemonic);
        }
        for ((key, actual), (want_key, want)) in store.iter().rev().zip(expected.iter().rev()) {
            assert_eq!(key, *want_key);
            same(&actual, want);
        }
        for n in (0..count).step_by(97) {
            let (low, high) = (record(n).addr, record((n + 700).min(count - 1)).addr + 1);
            let got: Vec<u64> = store.range(low..high).map(|(key, _)| key).collect();
            let want: Vec<u64> = expected.range(low..high).map(|(key, _)| *key).collect();
            assert_eq!(got, want);
            assert!(store.get(&(low + 1)).is_none());
            same(&store.get(&low).unwrap(), &expected[&low]);
        }
    }
}
