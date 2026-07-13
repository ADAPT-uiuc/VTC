from __future__ import annotations

import itertools
from typing import Dict, FrozenSet, List, Set, Tuple

import networkx as nx
import torch
from torch.fx import GraphModule, Node

from torch._inductor.vtc.analysis.rules import VTRULES, EdgeMeta, footprints_overlap

EdgeKey = Tuple[str, str, int]


class VTOG:
    gm: GraphModule
    g: nx.MultiDiGraph
    physical: Set[str]
    conflict_sets: Dict[str, List[FrozenSet[EdgeKey]]]

    def __init__(self, gm: GraphModule):
        self.gm = gm
        self.g = nx.MultiDiGraph()
        self.physical = set()
        self.conflict_sets = {}
        self._build()


    def _collect_output_args(self, arg, sink: Set[str]) -> None:
        if isinstance(arg, Node):
            sink.add(arg.name)
        elif isinstance(arg, (list, tuple)):
            for a in arg:
                self._collect_output_args(a, sink)

    def _build(self) -> None:
        graph = self.gm.graph

        for n in graph.nodes:
            if n.op == "placeholder":
                self.physical.add(n.name)
                self.g.add_node(n.name, fx_node=n, kind="placeholder")
        for n in graph.nodes:
            if n.op == "output":
                for arg in n.args:
                    self._collect_output_args(arg, self.physical)

        for n in graph.nodes:
            if n.op == "call_function" and n.name not in self.g:
                self.g.add_node(n.name, fx_node=n, kind="call_function")

        for n in graph.nodes:
            if n.op != "call_function" or n.target not in VTRULES:
                continue
            specs = VTRULES[n.target](n)
            for spec in specs:
                if spec.src in self.physical:
                    continue
                if spec.dst not in self.g:
                    self.g.add_node(spec.dst, fx_node=None, kind="external")
                self.g.add_edge(spec.src, spec.dst, meta=spec.meta)

        for v in self.g.nodes:
            out_edges = [
                ((u, t, k), d["meta"])
                for u, t, k, d in self.g.out_edges(v, keys=True, data=True)
            ]
            if len(out_edges) <= 1:
                self.conflict_sets[v] = []
                continue
            pairs: List[FrozenSet[EdgeKey]] = []
            for (e1, m1), (e2, m2) in itertools.combinations(out_edges, 2):
                if footprints_overlap(m1.footprint, m2.footprint):
                    pairs.append(frozenset({e1, e2}))
            self.conflict_sets[v] = pairs


    def get_nodes(self) -> List[str]:
        return list(self.g.nodes)

    def get_edges(self) -> List[Tuple[str, str, EdgeMeta]]:
        return [(u, v, d["meta"]) for u, v, d in self.g.edges(data=True)]

    def get_physical(self) -> Set[str]:
        return set(self.physical)


def vtog_analysis(gm: GraphModule) -> VTOG:
    vtog = VTOG(gm)
    # Local import to avoid circular dependency at module load time.
    from torch._inductor.vtc.analysis.points_to import run_greedy

    ptg = run_greedy(vtog)
    gm.meta["vtc_ptg"] = ptg
    gm.meta["vtc_vtog"] = vtog
    return vtog
