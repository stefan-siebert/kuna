//! (kuna `machineblocks`) The basic blocks of one function as the machine
//! code has them, cut from the successor graph a measured reference walk
//! keeps ([`super::build_measured`]).
//!
//! A **read-only observation**: it decodes nothing, files nothing and changes
//! no output. It answers "which instructions run together, and where does
//! control go from the last of them" for a consumer that draws or walks a
//! control-flow graph over the disassembly — the blocks a decompile exposes
//! (`Funcdata::bblocks_ref`) are p-code blocks after simplification, which may
//! have merged or dropped what the listing still shows.
//!
//! # What a block is
//!
//! A maximal run of instructions, each falling through into the next, that
//! control enters only at the first and leaves only at the last. A block
//! starts at the function entry, at the target of a branch or switch case, and
//! after an instruction that branches. A `CALL` does not end a block.
//!
//! # What belongs to the function
//!
//! The instructions the entry's own descent reaches — fall-through, branches
//! and the switch cases the walk read — stopping at every other seeded entry,
//! exactly as [`super::XrefIndex::function_instruction_counts`] counts them.
//! Code two entries share is in both answers. An edge to another entry (a
//! tail jump, a fall into the next function) or to an address the walk did
//! not decode is reported as leaving the function, never followed.

use std::collections::{BTreeMap, BTreeSet};

use super::{FlowGraph, FlowKind, XrefIndex};

/// How the last instruction of a block hands control on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockEnd {
    /// It falls through into the next block (which something else targets).
    FallThrough,
    /// An unconditional direct branch.
    Branch,
    /// A conditional branch: one taken edge, one not-taken edge.
    ConditionalBranch,
    /// A computed jump the walk read a table at; one edge per distinct case.
    Switch,
    /// A computed jump the walk resolved no target of. The block has no
    /// outgoing edge, and that is a gap in the graph, not a statement about
    /// the program.
    UnresolvedJump,
    /// A return.
    Return,
    /// The instruction does not fall through and is none of the above (a
    /// trap, a halt).
    Stop,
}

/// The kind of one edge out of a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum EdgeKind {
    /// Fall-through after an instruction that does not branch.
    FallThrough,
    /// The branch of a conditional branch.
    Taken,
    /// The fall-through of a conditional branch.
    NotTaken,
    /// An unconditional direct branch.
    Jump,
    /// One case of a switch.
    Case,
}

/// Where an edge leads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum EdgeTarget {
    /// A block of the same function, as an index into [`MachineBlocks::blocks`].
    Block(u32),
    /// An address outside the function's own descent: another function's
    /// entry (a tail jump, or code running on into the next function) or an
    /// address the walk did not decode.
    Outside(u64),
}

/// One basic block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBlock {
    /// Address of the first instruction.
    pub start: u64,
    /// Address just past the last instruction.
    pub end: u64,
    /// Address of the last instruction (a switch's dispatch is looked up in
    /// [`XrefIndex::switch_tables`] by it).
    pub last: u64,
    /// How many instructions the block holds.
    pub instructions: u32,
    /// How the block ends.
    pub end_kind: BlockEnd,
}

/// One edge between blocks, or out of the function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct MachineEdge {
    /// Index of the source block.
    pub from: u32,
    /// The kind of edge.
    pub kind: EdgeKind,
    /// Where it leads.
    pub to: EdgeTarget,
}

/// The block graph of one function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineBlocks {
    /// The function's entry; `blocks[0]` starts there.
    pub entry: u64,
    /// The blocks, the entry block first and the rest ascending by address.
    pub blocks: Vec<MachineBlock>,
    /// The edges, ascending by source block, then kind, then target.
    pub edges: Vec<MachineEdge>,
}

impl XrefIndex {
    /// (kuna `machineblocks`) The basic blocks of the function entered at
    /// `entry`, with the edges between them.
    ///
    /// `None` when the index keeps no successor graph (it did not come from
    /// [`super::build_measured`]) or the walk decoded no instruction at
    /// `entry`.
    pub fn machine_blocks(&self, entry: u64) -> Option<MachineBlocks> {
        cut(self.flow.as_ref()?, self.switches.iter().map(|s| s.dispatch).collect(), entry)
    }
}

fn cut(flow: &FlowGraph, dispatches: BTreeSet<u64>, entry: u64) -> Option<MachineBlocks> {
    let at = |vma: u64| flow.insns.binary_search_by_key(&vma, |&(a, _, _)| a).ok();
    let jumps_of = |vma: u64| {
        let lo = flow.jumps.partition_point(|&(from, _)| from < vma);
        flow.jumps[lo..].iter().take_while(move |&&(from, _)| from == vma).map(|&(_, to)| to)
    };
    // Inside the function: decoded, and not another entry's first instruction.
    let inside = |vma: u64| (vma == entry || flow.seeds.binary_search(&vma).is_err()) && at(vma).is_some();
    at(entry)?;

    // The entry's own descent, as `count_from` walks it.
    let mut body = BTreeSet::new();
    let mut leaders = BTreeSet::from([entry]);
    let mut stack = vec![entry];
    while let Some(vma) = stack.pop() {
        if !inside(vma) || !body.insert(vma) {
            continue;
        }
        let (_, len, falls) = flow.insns[at(vma)?];
        let next = vma.wrapping_add(u64::from(len));
        let mut branches = false;
        for to in jumps_of(vma) {
            branches = true;
            if inside(to) {
                leaders.insert(to);
                stack.push(to);
            }
        }
        if falls {
            if branches && inside(next) {
                leaders.insert(next);
            }
            stack.push(next);
        }
    }

    // Cut: a block runs until a leader, an instruction that branches or does
    // not fall through, or a fall into something outside the body.
    let mut blocks: Vec<MachineBlock> = Vec::new();
    let mut open: Option<MachineBlock> = None;
    for &vma in &body {
        let (_, len, falls) = flow.insns[at(vma)?];
        let next = vma.wrapping_add(u64::from(len));
        let continues = open.as_ref().is_some_and(|b| b.end == vma) && !leaders.contains(&vma);
        if !continues {
            blocks.extend(open.take());
        }
        let block = open.get_or_insert(MachineBlock {
            start: vma,
            end: vma,
            last: vma,
            instructions: 0,
            end_kind: BlockEnd::FallThrough,
        });
        block.end = next;
        block.last = vma;
        block.instructions += 1;
        let branches = jumps_of(vma).next().is_some();
        if branches || !falls || !body.contains(&next) {
            blocks.extend(open.take());
        }
    }
    blocks.extend(open.take());
    // The entry block first, whatever its address.
    blocks.sort_by_key(|b| (b.start != entry, b.start));
    let starts: BTreeMap<u64, u32> = blocks.iter().enumerate().map(|(i, b)| (b.start, i as u32)).collect();
    let index_of = |vma: u64| starts.get(&vma).map_or(EdgeTarget::Outside(vma), |&i| EdgeTarget::Block(i));

    let mut edges = Vec::new();
    for (index, block) in blocks.iter_mut().enumerate() {
        let from = index as u32;
        let (_, _, falls) = flow.insns[at(block.last)?];
        let targets: BTreeSet<u64> = jumps_of(block.last).collect();
        let stop = flow.stops.binary_search_by_key(&block.last, |&(vma, _)| vma).ok().map(|i| flow.stops[i].1);
        // A computed jump with targets is a switch whoever read its table:
        // the walk, or a caller that handed the cases in.
        let switch = dispatches.contains(&block.last)
            || stop == Some(FlowKind::ComputedJump)
            || (!falls && targets.len() > 1);
        block.end_kind = match (falls, targets.is_empty()) {
            (true, true) => BlockEnd::FallThrough,
            (true, false) => BlockEnd::ConditionalBranch,
            (false, false) if switch => BlockEnd::Switch,
            (false, false) => BlockEnd::Branch,
            (false, true) => match stop {
                Some(FlowKind::Return) => BlockEnd::Return,
                Some(FlowKind::ComputedJump) => BlockEnd::UnresolvedJump,
                _ => BlockEnd::Stop,
            },
        };
        let jump_kind = match block.end_kind {
            BlockEnd::ConditionalBranch => EdgeKind::Taken,
            BlockEnd::Switch => EdgeKind::Case,
            _ => EdgeKind::Jump,
        };
        edges.extend(targets.iter().map(|&to| MachineEdge { from, kind: jump_kind, to: index_of(to) }));
        if falls {
            let kind = if targets.is_empty() { EdgeKind::FallThrough } else { EdgeKind::NotTaken };
            edges.push(MachineEdge { from, kind, to: index_of(block.end) });
        }
    }
    edges.sort_unstable();
    Some(MachineBlocks { entry, blocks, edges })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flow graph from `(vma, len, falls)` rows, branch edges, stop kinds
    /// and the other entries.
    fn graph(
        insns: &[(u64, u32, bool)],
        jumps: &[(u64, u64)],
        stops: &[(u64, FlowKind)],
        seeds: &[u64],
    ) -> FlowGraph {
        let mut flow = FlowGraph {
            insns: insns.to_vec(),
            jumps: jumps.to_vec(),
            stops: stops.to_vec(),
            seeds: seeds.to_vec(),
        };
        flow.insns.sort_unstable_by_key(|&(vma, _, _)| vma);
        flow.jumps.sort_unstable();
        flow.stops.sort_unstable_by_key(|&(vma, _)| vma);
        flow.seeds.sort_unstable();
        flow
    }

    fn edge(from: u32, kind: EdgeKind, to: u32) -> MachineEdge {
        MachineEdge { from, kind, to: EdgeTarget::Block(to) }
    }

    /// `if (c) { a } else { b }; return` — four blocks, the diamond's edges
    /// named by what the branch does.
    #[test]
    fn a_diamond_is_four_blocks_with_taken_and_not_taken_edges() {
        let flow = graph(
            &[
                (0x10, 2, true),  // cmp
                (0x12, 2, true),  // jcc 0x20
                (0x14, 4, true),  // then
                (0x18, 2, false), // jmp 0x24
                (0x20, 4, true),  // else, falls into the join
                (0x24, 1, false), // ret
            ],
            &[(0x12, 0x20), (0x18, 0x24)],
            &[(0x18, FlowKind::UnconditionalBranch), (0x24, FlowKind::Return)],
            &[0x10],
        );
        let got = cut(&flow, BTreeSet::new(), 0x10).unwrap();
        let shape: Vec<_> = got.blocks.iter().map(|b| (b.start, b.end, b.instructions, b.end_kind)).collect();
        assert_eq!(
            shape,
            [
                (0x10, 0x14, 2, BlockEnd::ConditionalBranch),
                (0x14, 0x1a, 2, BlockEnd::Branch),
                (0x20, 0x24, 1, BlockEnd::FallThrough),
                (0x24, 0x25, 1, BlockEnd::Return),
            ]
        );
        assert_eq!(
            got.edges,
            [
                edge(0, EdgeKind::Taken, 2),
                edge(0, EdgeKind::NotTaken, 1),
                edge(1, EdgeKind::Jump, 3),
                edge(2, EdgeKind::FallThrough, 3),
            ]
        );
    }

    /// A loop back to the entry keeps the entry one block and files the back
    /// edge; a call in the body does not end its block.
    #[test]
    fn a_back_edge_to_the_entry_and_a_call_inside_a_block() {
        let flow = graph(
            &[(0x10, 1, true), (0x11, 5, true), (0x16, 2, true), (0x18, 1, false)],
            &[(0x16, 0x10)], // the call at 0x11 is no jump edge
            &[(0x18, FlowKind::Return)],
            &[0x10, 0x100],
        );
        let got = cut(&flow, BTreeSet::new(), 0x10).unwrap();
        assert_eq!(got.blocks.len(), 2);
        assert_eq!((got.blocks[0].start, got.blocks[0].instructions), (0x10, 3));
        assert_eq!(got.edges, [edge(0, EdgeKind::Taken, 0), edge(0, EdgeKind::NotTaken, 1)]);
    }

    /// Switch cases are edges of their own kind, a case two table slots share
    /// is one edge, and a one-case table is still a switch.
    #[test]
    fn switch_cases_are_case_edges() {
        let flow = graph(
            &[(0x10, 3, false), (0x20, 1, false), (0x30, 1, false)],
            &[(0x10, 0x20), (0x10, 0x30), (0x10, 0x30)],
            &[(0x10, FlowKind::ComputedJump), (0x20, FlowKind::Return), (0x30, FlowKind::Return)],
            &[0x10],
        );
        let got = cut(&flow, BTreeSet::from([0x10]), 0x10).unwrap();
        assert_eq!(got.blocks[0].end_kind, BlockEnd::Switch);
        assert_eq!(got.edges, [edge(0, EdgeKind::Case, 1), edge(0, EdgeKind::Case, 2)]);

        let one = graph(
            &[(0x10, 3, false), (0x20, 1, false)],
            &[(0x10, 0x20)],
            &[(0x10, FlowKind::ComputedJump), (0x20, FlowKind::Return)],
            &[0x10],
        );
        let got = cut(&one, BTreeSet::from([0x10]), 0x10).unwrap();
        assert_eq!(got.blocks[0].end_kind, BlockEnd::Switch);
        assert_eq!(got.edges, [edge(0, EdgeKind::Case, 1)]);
    }

    /// A table the caller handed in is in no list of tables the walk read; its
    /// dispatch is still a switch, by the computed jump it ends in.
    #[test]
    fn a_computed_jump_with_targets_is_a_switch_without_a_table_row() {
        let flow = graph(
            &[(0x10, 3, false), (0x20, 1, false)],
            &[(0x10, 0x20)],
            &[(0x10, FlowKind::ComputedJump), (0x20, FlowKind::Return)],
            &[0x10],
        );
        let got = cut(&flow, BTreeSet::new(), 0x10).unwrap();
        assert_eq!(got.blocks[0].end_kind, BlockEnd::Switch);
        assert_eq!(got.edges, [edge(0, EdgeKind::Case, 1)]);
    }

    /// A tail jump to another entry, a fall into the next function and a
    /// branch to undecoded code all leave the function: named, not followed.
    #[test]
    fn edges_out_of_the_function_are_reported_and_not_followed() {
        let flow = graph(
            &[
                (0x10, 2, true),  // jcc 0x100 (another function)
                (0x12, 2, true),  // jcc 0x900 (never decoded)
                (0x14, 1, true),  // falls into the function at 0x15
                (0x15, 1, false), // that function's own body
                (0x100, 1, false),
            ],
            &[(0x10, 0x100), (0x12, 0x900)],
            &[(0x15, FlowKind::Return), (0x100, FlowKind::Return)],
            &[0x10, 0x15, 0x100],
        );
        let got = cut(&flow, BTreeSet::new(), 0x10).unwrap();
        let starts: Vec<u64> = got.blocks.iter().map(|b| b.start).collect();
        assert_eq!(starts, [0x10, 0x12, 0x14]);
        let outside: Vec<_> = got
            .edges
            .iter()
            .filter_map(|e| match e.to {
                EdgeTarget::Outside(to) => Some((e.from, e.kind, to)),
                EdgeTarget::Block(_) => None,
            })
            .collect();
        assert_eq!(
            outside,
            [(0, EdgeKind::Taken, 0x100), (1, EdgeKind::Taken, 0x900), (2, EdgeKind::FallThrough, 0x15)]
        );
    }

    /// A computed jump with no table read is a block with no way on, and says
    /// so; a trap is a stop; code below the entry is still the function's.
    #[test]
    fn unresolved_jumps_stops_and_bodies_below_the_entry() {
        let flow = graph(
            &[(0x10, 2, true), (0x12, 2, false), (0x08, 2, false), (0x0a, 1, false)],
            &[(0x10, 0x08), (0x12, 0x0a)],
            &[(0x12, FlowKind::UnconditionalBranch), (0x08, FlowKind::ComputedJump), (0x0a, FlowKind::CallOther)],
            &[0x10],
        );
        let got = cut(&flow, BTreeSet::new(), 0x10).unwrap();
        let shape: Vec<_> = got.blocks.iter().map(|b| (b.start, b.end_kind)).collect();
        assert_eq!(
            shape,
            [
                (0x10, BlockEnd::ConditionalBranch),
                (0x08, BlockEnd::UnresolvedJump),
                (0x0a, BlockEnd::Stop),
                (0x12, BlockEnd::Branch),
            ]
        );
    }

    /// No successor graph, no answer; an entry the walk never decoded, none.
    #[test]
    fn an_undecoded_entry_has_no_blocks() {
        let flow = graph(&[(0x10, 1, false)], &[], &[(0x10, FlowKind::Return)], &[0x10]);
        assert!(cut(&flow, BTreeSet::new(), 0x20).is_none());
        assert_eq!(cut(&flow, BTreeSet::new(), 0x10).unwrap().blocks.len(), 1);
    }
}
