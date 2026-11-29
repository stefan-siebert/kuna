//! (kuna `regions`) The control structure a decompile recovered — loop,
//! if/else, switch — as a tree over the machine addresses each piece covers.
//!
//! A **read-only observation** for a host that draws the structure around a
//! control-flow graph: it reads [`Funcdata::sblocks_ref`] after the function
//! was printed and changes nothing. The tree's leaves are the decompiler's
//! basic blocks (p-code blocks after simplification), each with the address
//! ranges it was built from; an inner node is one structured block and covers
//! what its children cover.
//!
//! The observation is asked for per thread, not per call: [`Collect::begin`]
//! arms it, the next decompile driven on this thread
//! ([`crate::project::decompile_targets_with`]) leaves its function's tree,
//! and [`Collect::take`] hands it over. Unarmed — every existing caller — the
//! hook is one thread-local read and no output changes. A per-call option
//! would have been a field on [`crate::project::FuncResult`], which every
//! front end builds by hand.

use std::cell::RefCell;

use kuna_decomp::block::{BlockGraph, BlockKind};
use kuna_decomp::context::BlockId;
use kuna_decomp::funcdata::Funcdata;

use crate::engine::ConsoleProgram;

/// What kind of structure one node of the tree is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionKind {
    /// A leaf: one basic block of the decompiler.
    Block,
    /// Blocks in sequence.
    Sequence,
    /// An `if`: the condition first, then the body, then an `else` body if
    /// there is one.
    If,
    /// A top-tested loop (`while`, `for`).
    WhileDo,
    /// A bottom-tested loop.
    DoWhile,
    /// A loop with no test.
    InfiniteLoop,
    /// A `switch`: the dispatch first, then the cases.
    Switch,
    /// Two conditions joined by `&&` or `||`.
    Condition,
    /// A block that ends in a branch the structure could not absorb.
    Goto,
    /// The whole function, or a group the structurer gave no shape.
    Graph,
}

/// One node of the tree, in pre-order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    /// What the node is.
    pub kind: RegionKind,
    /// Index of the enclosing node; `None` for the root.
    pub parent: Option<usize>,
    /// For a [`RegionKind::Block`]: the address ranges `(first, last + 1)` it
    /// covers, in the address units a caller names functions in. Empty for an
    /// inner node, and for a block the decompiler made with no address of its
    /// own.
    pub ranges: Vec<(u64, u64)>,
}

/// One jump table the decompile recovered: the dispatching instruction and
/// the distinct addresses its cases lead to, ascending.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Switch {
    /// Address of the computed jump.
    pub dispatch: u64,
    /// Where its cases lead.
    pub targets: Vec<u64>,
}

/// What a decompile left for the host that asked.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Structure {
    /// The structure tree, in pre-order; empty when the function was never
    /// structured.
    pub regions: Vec<Region>,
    /// The jump tables the decompiler recovered, by dispatch address. Its
    /// data flow resolves tables the reference walk
    /// (`kuna_analysis::listing::xrefs`) cannot read from the instructions
    /// alone; a host hands them to `build_measured_at`.
    pub switches: Vec<Switch>,
}

thread_local! {
    /// `Some` while a host on this thread wants the next function's structure.
    static WANTED: RefCell<Option<Structure>> = const { RefCell::new(None) };
}

/// A request for the tree of the next function decompiled on this thread.
pub struct Collect(());

impl Collect {
    /// Arm the observation. Dropping the value disarms it.
    pub fn begin() -> Collect {
        WANTED.with(|wanted| *wanted.borrow_mut() = Some(Structure::default()));
        Collect(())
    }

    /// What the last decompile left; empty when none ran, or it failed
    /// before its function was printed.
    pub fn take(self) -> Structure {
        WANTED.with(|wanted| wanted.borrow_mut().take()).unwrap_or_default()
    }
}

impl Drop for Collect {
    fn drop(&mut self) {
        WANTED.with(|wanted| *wanted.borrow_mut() = None);
    }
}

/// Leave `fd`'s tree for the host that asked on this thread, if one did.
pub(crate) fn observe(prog: &ConsoleProgram, fd: &Funcdata) {
    WANTED.with(|wanted| {
        let mut wanted = wanted.borrow_mut();
        if wanted.is_some() {
            *wanted = Some(Structure { regions: regions(prog, fd), switches: switches(prog, fd) });
        }
    });
}

/// The jump tables `fd`'s decompile recovered.
pub fn switches(prog: &ConsoleProgram, fd: &Funcdata) -> Vec<Switch> {
    let mut out: Vec<Switch> = (0..fd.num_jump_tables())
        .map(|i| fd.get_jump_table(i))
        .filter(|table| table.is_recovered())
        .map(|table| {
            let mut targets: Vec<u64> = (0..table.num_entries())
                .map(|entry| prog.output_code_offset(table.get_address_by_index(entry).get_offset()))
                .collect();
            targets.sort_unstable();
            targets.dedup();
            Switch { dispatch: prog.output_code_offset(table.get_op_address().get_offset()), targets }
        })
        .collect();
    out.sort_by_key(|switch| switch.dispatch);
    out
}

/// The structure tree of a decompiled function, in pre-order. Empty when the
/// function has no structure (it was never structured).
pub fn regions(prog: &ConsoleProgram, fd: &Funcdata) -> Vec<Region> {
    let structure = fd.sblocks_ref();
    let mut out = Vec::new();
    if let Some(root) = structure.root {
        walk(prog, structure, fd.bblocks_ref(), root, None, &mut out);
    }
    out
}

fn walk(
    prog: &ConsoleProgram,
    structure: &BlockGraph,
    basic: &BlockGraph,
    id: BlockId,
    parent: Option<usize>,
    out: &mut Vec<Region>,
) {
    let Some(block) = structure.arena.get(id) else {
        return;
    };
    let cover = |block: &kuna_decomp::block::FlowBlock| match block.kind() {
        BlockKind::Basic(data) => data
            .cover
            .iter()
            .map(|range| {
                (
                    prog.output_code_offset(range.get_first()),
                    prog.output_code_offset(range.get_last()).saturating_add(1),
                )
            })
            .collect(),
        _ => Vec::new(),
    };
    let (kind, ranges) = match block.kind() {
        // A leaf mirrors a basic block of the function; one the structurer
        // made itself is a basic block already.
        BlockKind::Copy { copy } => (
            RegionKind::Block,
            copy.and_then(|original| basic.arena.get(original)).map(cover).unwrap_or_default(),
        ),
        BlockKind::Basic(_) | BlockKind::Plain => (RegionKind::Block, cover(block)),
        BlockKind::Ls => (RegionKind::Sequence, Vec::new()),
        BlockKind::If { .. } => (RegionKind::If, Vec::new()),
        BlockKind::WhileDo { .. } => (RegionKind::WhileDo, Vec::new()),
        BlockKind::DoWhile => (RegionKind::DoWhile, Vec::new()),
        BlockKind::InfLoop => (RegionKind::InfiniteLoop, Vec::new()),
        BlockKind::Switch { .. } => (RegionKind::Switch, Vec::new()),
        BlockKind::Condition { .. } => (RegionKind::Condition, Vec::new()),
        BlockKind::Goto { .. } | BlockKind::MultiGoto { .. } => (RegionKind::Goto, Vec::new()),
        BlockKind::Graph => (RegionKind::Graph, Vec::new()),
    };
    let index = out.len();
    out.push(Region { kind, parent, ranges });
    for &child in block.get_list() {
        walk(prog, structure, basic, child, Some(index), out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unarmed, nothing is kept; armed, the request ends with the value.
    #[test]
    fn the_request_is_scoped_to_its_value() {
        assert!(WANTED.with(|wanted| wanted.borrow().is_none()));
        let request = Collect::begin();
        assert!(WANTED.with(|wanted| wanted.borrow().is_some()));
        assert_eq!(request.take(), Structure::default());
        assert!(WANTED.with(|wanted| wanted.borrow().is_none()));
        drop(Collect::begin());
        assert!(WANTED.with(|wanted| wanted.borrow().is_none()));
    }
}
