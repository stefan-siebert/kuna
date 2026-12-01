//! Instruction records in bounded chunks that are sorted by address and are
//! their own index.
//!
//! A chunk holds up to [`CHUNK_ROWS`] records beside their keys, both in
//! ascending key order; the chunks are kept in a tree by their first key, and
//! every key of one chunk precedes the first key of the next. An exact lookup
//! finds the chunk in the tree and the row by a binary search of the chunk's
//! keys, so there is no second, whole-image index of `(address, row)` pairs.
//!
//! A record that arrives past the end of the last chunk -- the order the
//! parallel walk's merge delivers them in -- fills chunks to the brim. One
//! that arrives inside a full chunk splits it in two.
//!
//! The key a record was inserted under stays its key: a caller that changes
//! `Insn::addr` through `get_mut` does not move the record.
//!
//! Store snapshots share immutable instruction chunks. A write to a shared
//! chunk clones just that chunk; untouched chunks remain shared.

use std::collections::BTreeMap;
use std::ops::{Bound, RangeBounds};
use std::rc::Rc;

use super::model::{Insn, Mnemonic, MnemonicPool, OperandPool, Operands};

/// A row that arrives inside a chunk moves half of it on average, so the
/// chunk is kept small enough for that to be a few kilobytes.
const CHUNK_ROWS: usize = 256;

#[derive(Default, Clone)]
pub(super) struct InstructionStore {
    /// Every chunk under its first key. No chunk is empty.
    chunks: BTreeMap<u64, Rc<InstructionChunk>>,
    len: usize,
    mnemonics: MnemonicPool,
    operands: OperandPool,
}

/// A bounded block of instruction records, shared between store snapshots.
/// `keys` is ascending and `rows[i]` is the record of `keys[i]`.
struct InstructionChunk {
    keys: Vec<u64>,
    rows: Vec<Insn>,
}

impl InstructionChunk {
    fn empty() -> Self {
        Self { keys: Vec::with_capacity(CHUNK_ROWS), rows: Vec::with_capacity(CHUNK_ROWS) }
    }

    fn of(address: u64, insn: Insn) -> Self {
        let mut chunk = Self::empty();
        chunk.keys.push(address);
        chunk.rows.push(insn);
        chunk
    }

    fn place(&mut self, at: usize, address: u64, insn: Insn) {
        self.keys.insert(at, address);
        self.rows.insert(at, insn);
    }
}

impl Clone for InstructionChunk {
    fn clone(&self) -> Self {
        let mut chunk = Self::empty();
        chunk.keys.extend_from_slice(&self.keys);
        chunk.rows.extend_from_slice(&self.rows);
        chunk
    }
}

/// Where a new key goes in the chunk whose first key is the greatest not
/// above it.
enum Place {
    /// The key is there already, at this row.
    Taken(usize),
    /// The chunk has room; the key belongs at this row.
    Within(usize),
    /// The chunk is full and the key follows its last.
    After,
    /// The chunk is full and the key belongs at this row inside it.
    Split(usize),
}

impl InstructionStore {
    pub(super) fn intern_mnemonic(&mut self, text: &str) -> Mnemonic {
        self.mnemonics.intern(text)
    }

    pub(super) fn intern_operands(&mut self, text: &str) -> Operands {
        self.operands.intern(text)
    }

    pub fn insert(&mut self, address: u64, insn: Insn) -> Option<Insn> {
        let home = self.chunks.range(..=address).next_back().map(|(&first, chunk)| {
            let place = match chunk.keys.binary_search(&address) {
                Ok(at) => Place::Taken(at),
                Err(at) if chunk.keys.len() < CHUNK_ROWS => Place::Within(at),
                Err(at) if at == chunk.keys.len() => Place::After,
                Err(at) => Place::Split(at),
            };
            (first, place)
        });
        let Some((first, place)) = home else {
            // The key precedes every chunk: it becomes the first key of the
            // first chunk, or of a new one when that is full.
            let roomy = self
                .chunks
                .first_key_value()
                .filter(|(_, chunk)| chunk.keys.len() < CHUNK_ROWS)
                .map(|(&first, _)| first);
            match roomy.and_then(|first| self.chunks.remove(&first)) {
                Some(mut chunk) => {
                    Rc::make_mut(&mut chunk).place(0, address, insn);
                    self.chunks.insert(address, chunk);
                }
                None => {
                    self.chunks.insert(address, Rc::new(InstructionChunk::of(address, insn)));
                }
            }
            self.len += 1;
            return None;
        };
        if let Place::After = place {
            self.chunks.insert(address, Rc::new(InstructionChunk::of(address, insn)));
            self.len += 1;
            return None;
        }
        let chunk = Rc::make_mut(self.chunks.get_mut(&first)?);
        match place {
            Place::Taken(at) => return Some(std::mem::replace(&mut chunk.rows[at], insn)),
            Place::Within(at) => chunk.place(at, address, insn),
            Place::Split(at) => {
                let middle = chunk.keys.len() / 2;
                let mut upper = InstructionChunk::empty();
                upper.keys.extend(chunk.keys.drain(middle..));
                upper.rows.extend(chunk.rows.drain(middle..));
                if at <= middle {
                    chunk.place(at, address, insn);
                } else {
                    upper.place(at - middle, address, insn);
                }
                let upper_first = upper.keys[0];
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
        let at = chunk.keys.binary_search(&address).ok()?;
        Some((chunk, at))
    }

    pub fn get(&self, address: &u64) -> Option<&Insn> {
        let (chunk, at) = self.find(*address)?;
        Some(&chunk.rows[at])
    }

    pub fn get_mut(&mut self, address: &u64) -> Option<&mut Insn> {
        let (_, chunk) = self.chunks.range_mut(..=*address).next_back()?;
        let at = chunk.keys.binary_search(address).ok()?;
        Some(&mut Rc::make_mut(chunk).rows[at])
    }

    pub fn contains_key(&self, address: &u64) -> bool {
        self.find(*address).is_some()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn keys(&self) -> impl DoubleEndedIterator<Item = &u64> {
        self.chunks.values().flat_map(|chunk| chunk.keys.iter())
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = (&u64, &Insn)> {
        self.chunks.values().flat_map(|chunk| chunk.keys.iter().zip(chunk.rows.iter()))
    }

    /// Return an address-ordered, double-ended view with the same bound
    /// semantics as `BTreeMap::range`. The bounds pick the chunks; binary
    /// searches trim the rows of each.
    pub fn range(
        &self,
        bounds: impl RangeBounds<u64>,
    ) -> impl DoubleEndedIterator<Item = (&u64, &Insn)> {
        let start = owned_bound(bounds.start_bound());
        let end = owned_bound(bounds.end_bound());
        // `BTreeMap::range` validates bounds while constructing its range
        // only when the map has a root. An empty map therefore returns an
        // empty iterator even for an otherwise-invalid range.
        if !self.chunks.is_empty() {
            assert_valid_range(&start, &end);
        }
        // The first chunk that can hold a key of the range is the one whose
        // first key is the greatest not above the start.
        let from = match start {
            Bound::Unbounded => None,
            Bound::Included(address) | Bound::Excluded(address) => {
                self.chunks.range(..=address).next_back().map(|(&first, _)| first)
            }
        };
        let chunk_bounds = (from.map_or(Bound::Unbounded, Bound::Included), end);
        // An empty store was not validated; give its tree bounds it accepts.
        let chunk_bounds = if self.chunks.is_empty() {
            (Bound::Unbounded, Bound::Unbounded)
        } else {
            chunk_bounds
        };
        self.chunks.range(chunk_bounds).flat_map(move |(_, chunk)| {
            let first = match start {
                Bound::Included(address) => chunk.keys.partition_point(|key| *key < address),
                Bound::Excluded(address) => chunk.keys.partition_point(|key| *key <= address),
                Bound::Unbounded => 0,
            };
            let last = match end {
                Bound::Included(address) => chunk.keys.partition_point(|key| *key <= address),
                Bound::Excluded(address) => chunk.keys.partition_point(|key| *key < address),
                Bound::Unbounded => chunk.keys.len(),
            };
            // A chunk the range only touches can trim to nothing.
            let last = last.max(first);
            chunk.keys[first..last].iter().zip(chunk.rows[first..last].iter())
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
    use super::super::model::{FlowType, RawOp};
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
            actual.pcode.as_ref().unwrap()[0].opcode,
            expected.pcode.as_ref().unwrap()[0].opcode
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
            expected.keys().collect::<Vec<_>>()
        );
        for (&addr, insn) in &expected {
            assert!(store.contains_key(&addr));
            same(store.get(&addr).unwrap(), insn);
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
                assert_eq!(a, b);
                same(actual, expected);
            }
        }
        assert_eq!(
            store.range(..u64::MAX).next_back().unwrap().0,
            expected.range(..u64::MAX).next_back().unwrap().0
        );
        for ((a, actual), (b, expected)) in store.iter().rev().zip(expected.iter().rev()) {
            assert_eq!(a, b);
            same(actual, expected);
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
            assert_eq!(*first, chunk.keys[0]);
            assert!(chunk.keys.windows(2).all(|pair| pair[0] < pair[1]));
            assert!(firsts.get(n + 1).is_none_or(|next| chunk.keys[chunk.keys.len() - 1] < *next));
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
        {
            let row = next.get_mut(&((CHUNK_ROWS - 1) as u64)).unwrap();
            row.flows.push(9000);
            row.operands = format!("{}_changed", row.operands).into();
            row.pcode.as_mut().unwrap().push(RawOp {
                opcode: OpCode::CPUI_COPY,
                in0: None,
            });
        }
        assert!(!Rc::ptr_eq(nth(&prior, 0), nth(&next, 0)));
        assert!(Rc::ptr_eq(nth(&prior, 1), nth(&next, 1)));
        assert!(Rc::ptr_eq(nth(&prior, 2), nth(&next, 2)));
        same(
            prior.get(&((CHUNK_ROWS - 1) as u64)).unwrap(),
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
        {
            let row = prior.get_mut(&((CHUNK_ROWS * 2) as u64)).unwrap();
            row.flows.push(8000);
            row.operands = format!("{}_prior", row.operands).into();
            row.pcode.as_mut().unwrap().pop();
        }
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
        same(prior.get(&1).unwrap(), &insn(1));
        same(next.get(&1).unwrap(), &insn(1));
        assert_eq!(prior.len(), CHUNK_ROWS + 7);
        assert_eq!(next.len(), CHUNK_ROWS + 7);
        assert_eq!(newest.len(), CHUNK_ROWS * 3 + 5);
        assert!(prior.get(&((CHUNK_ROWS * 3) as u64)).is_none());
        same(
            newest.get(&((CHUNK_ROWS * 3) as u64)).unwrap(),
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
        let keys: Vec<u64> = store.keys().copied().collect();
        assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
        for n in 0..CHUNK_ROWS as u64 * 2 {
            same(store.get(&(n * 4)).unwrap(), &insn(n * 4));
        }
        same(store.get(&(CHUNK_ROWS as u64 * 2 + 1)).unwrap(), &insn(1));
        assert!(store.get(&(CHUNK_ROWS as u64 * 2 + 3)).is_none());

        // Before everything: the first chunk takes it and is filed anew.
        assert!(store.insert(0, insn(0)).is_some());
        let mut low: InstructionStore = [(8u64, insn(8)), (12, insn(12))].into_iter().collect();
        assert!(low.insert(4, insn(4)).is_none());
        assert_eq!(low.chunks.len(), 1);
        assert_eq!(low.keys().copied().collect::<Vec<_>>(), [4, 8, 12]);
        assert_eq!(low.range(..8).next_back().unwrap().0, &4);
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
            expected.keys().collect::<Vec<_>>()
        );
        for (&address, expected_row) in &expected {
            assert!(store.contains_key(&address));
            same(store.get(&address).unwrap(), expected_row);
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
            same(actual, alternate_row);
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
                            assert_eq!(actual_addr, want_addr);
                            same(actual, want);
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
                assert_eq!(actual_addr, want_addr);
                same(actual, want);
            }
        }
        assert_eq!(
            store
                .range(..)
                .rev()
                .map(|(address, _)| address)
                .collect::<Vec<_>>(),
            expected.keys().rev().collect::<Vec<_>>()
        );
    }

    #[test]
    fn mutable_instruction_address_does_not_change_its_indexed_key() {
        let mut store: InstructionStore = [4095, 4096, 8192]
            .into_iter()
            .map(|address| (address, insn(address)))
            .collect();

        store.get_mut(&4096).unwrap().addr = u64::MAX;

        assert_eq!(store.get(&4096).unwrap().addr, u64::MAX);
        assert!(store.get(&u64::MAX).is_none());
        assert_eq!(
            store.keys().copied().collect::<Vec<_>>(),
            [4095, 4096, 8192]
        );
        assert_eq!(
            store
                .range(..)
                .map(|(address, _)| *address)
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
            .map(|(address, _)| *address)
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
}
