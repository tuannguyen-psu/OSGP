

import random
import math
import networkx as nx
from typing import Any, Dict, List, Optional, Set, Tuple


class BrigeBlockOrientationGraphBuilder():
    def __init__(self, base_graph: nx.Graph, k_extra_edges, mdst_iters=5000):

        if base_graph.is_directed():
            raise ValueError("Base graph must be undirected")

        self.base_graph = base_graph
        self.k = k_extra_edges
        self.mdst_iters = mdst_iters


        _, self.new_graph = self.build()



    @staticmethod
    def mdst_local_search_2delta(G: nx.Graph, max_iters=10000):

        if not nx.is_connected(G):
            raise ValueError("G must be connected")

        n = G.number_of_nodes()
        if n <= 1:
            return G.copy()

        # log n (base doesn't matter for big-O; keep it configurable)
        logn = math.log(n)

        # 1) start with arbitrary spanning tree (BFS tree)
        root = next(iter(G.nodes()))
        T = nx.bfs_tree(G, source=root).to_undirected()
        deg = dict(T.degree())

        for i in range(max_iters):
            # 2) current max degree Δ
            Delta = max(deg.values()) if deg else 0
            thresh = Delta - logn

            improved = False

            # recompute non-tree edges each outer iteration (simple & safe)
            non_tree_edges = [(u, v) for (u, v) in G.edges() if not T.has_edge(u, v)]

            for u1, u2 in non_tree_edges:
                # cycle in T ∪ {e1} is path(u1,u2) in T plus the new edge
                try:
                    path = nx.shortest_path(T, u1, u2)
                except nx.NetworkXNoPath:
                    continue

                cycle_edges = list(zip(path[:-1], path[1:]))

                x1, x2 = deg[u1], deg[u2]

                # try removing each tree edge e2 on that cycle
                for u3, u4 in cycle_edges:
                    x3, x4 = deg[u3], deg[u4]

                    delta = max(x1, x2, x3, x4)
                    if delta < thresh:
                        continue  # fails δ >= Δ - log n

                    delta_prime = max(x1 + 1, x2 + 1, x3 - 1, x4 - 1)

                    # 4) improvement test
                    if delta > delta_prime:
                        # perform T-swap
                        T.add_edge(u1, u2)
                        T.remove_edge(u3, u4)

                        # update degrees locally (faster than recompute)
                        deg[u1] += 1
                        deg[u2] += 1
                        deg[u3] -= 1
                        deg[u4] -= 1

                        improved = True
                        break

                if improved:
                    break

            if not improved:
                print(f"MDST local search finished after {i} iterations")
                break

        return T
    @staticmethod
    def add_farthest_edges(G, T, k):

        H = T.copy()

        def dist(u, v):
            return nx.shortest_path_length(H, u, v)

        for _ in range(k):

            best = None
            best_d = -1

            for u, v in G.edges():
                if H.has_edge(u, v):
                    continue

                d = dist(u, v)
                if d > best_d:
                    best_d = d
                    best = (u, v)

            if best is None:
                break

            H.add_edge(*best)
    
        return H
    @staticmethod
    def strong_orient_bridgeless(H):

        root = next(iter(H.nodes()))
        D = nx.DiGraph()
        D.add_nodes_from(H.nodes())

        tin = {}
        parent = {root: None}
        t = 0

        stack = [(root, iter(H.neighbors(root)))]
        tin[root] = t; t += 1

        while stack:
            u, it = stack[-1]
            try:
                v = next(it)
                if v not in tin:
                    parent[v] = u
                    tin[v] = t; t += 1
                    stack.append((v, iter(H.neighbors(v))))
            except StopIteration:
                stack.pop()

        for u, v in H.edges():
            if parent.get(v) == u:
                D.add_edge(u, v)
            elif parent.get(u) == v:
                D.add_edge(v, u)
            else:
                if tin[u] > tin[v]:
                    D.add_edge(u, v)
                else:
                    D.add_edge(v, u)

        return D



    @classmethod
    def orient_blocks(cls, H):

        bridges = list(nx.bridges(H))
        bridges_set = {tuple(sorted(e)) for e in bridges}

        H_wo = H.copy()
        H_wo.remove_edges_from(bridges_set)

        blocks = [set(comp) for comp in nx.connected_components(H_wo)]

        D = nx.DiGraph()
        D.add_nodes_from(H.nodes())

        for nodes in blocks:
            Hb = H_wo.subgraph(nodes)

            if Hb.number_of_edges() < 2:
                for u, v in Hb.edges():
                    D.add_edge(u, v)
                    D.add_edge(v, u)
                continue

            if any(nx.bridges(Hb)):
                for u, v in Hb.edges():
                    D.add_edge(u, v)
                    D.add_edge(v, u)
            else:
                D.add_edges_from(cls.strong_orient_bridgeless(Hb).edges())

        for u, v in bridges_set:
            D.add_edge(u, v)
            D.add_edge(v, u)

        return D
        
    def build(self):

        base = self.base_graph

        T_dist = self.mdst_local_search_2delta(base, self.mdst_iters)
        #print("Max degree in T:", max(dict(T_dist.degree()).values()))


        # add long edges
        H = self.add_farthest_edges(base, T_dist, self.k)
        #print("Diameter of H:", nx.diameter(H))
        # orient
        D = self.orient_blocks(H)
        #print("Diameter of D:", nx.diameter(D))
        return H, D









class FreeEdgeAugmenter:
    """
    Assumption: Ga_new remains strongly connected throughout augmentation.
    pick="objective": choose edge that minimizes
        Obj = Delta^4 * (1 + Dplus)^(8*Delta)
    where Delta is directed diameter (max shortest-path length), Dplus is max out-degree.
    Tie-break: if same objective, choose least slack (fewest feasible slots).
    """

    def __init__(self, G: nx.Graph, Ga: nx.DiGraph, strategy="largest_first", pick="least_slack"):
        self.G = G
        self.Ga = Ga
        self.strategy = strategy
        self.pick = pick

        assert set(Ga.nodes()).issubset(set(G.nodes())), "Ga has nodes not in G."
        self.nbrs: Dict[Any, Set[Any]] = {v: set(G.neighbors(v)) for v in G.nodes()}

    # ---------- Conflict graph building ----------

    def build_conflict_graph(self, Ga_like: nx.DiGraph) -> nx.Graph:
        Gc = nx.Graph()
        A = list(Ga_like.edges())
        Gc.add_nodes_from(A)

        m = len(A)
        for idx in range(m):
            i, j = A[idx]
            Nj = self.nbrs[j]
            for jdx in range(idx + 1, m):
                p, q = A[jdx]
                Nq = self.nbrs[q]

                half_duplex = (i == q) or (j == p)
                rx_interference = (i != p) and ((p in Nj) or (i in Nq))

                if half_duplex or rx_interference:
                    Gc.add_edge((i, j), (p, q))
        return Gc

    def greedy_schedule(self, Gc: nx.Graph):
        coloring = nx.coloring.greedy_color(Gc, strategy=self.strategy)
        tau = 0 if not coloring else (max(coloring.values()) + 1)
        slots = [set() for _ in range(tau)]
        for arc, c in coloring.items():
            slots[c].add(arc)
        return coloring, tau, slots

    def make_bidirected_candidate_graph(self) -> nx.DiGraph:
        Gdir = nx.DiGraph()
        Gdir.add_nodes_from(self.G.nodes())
        for u, v in self.G.edges():
            Gdir.add_edge(u, v)
            Gdir.add_edge(v, u)
        return Gdir

    # ---------- Slot-fit ----------

    def _can_fit(self, Gc_cand: nx.Graph, e, slot_set: set) -> bool:
        return slot_set.isdisjoint(Gc_cand.neighbors(e))

    # ---------- Diameter + objective (SCC assumed) ----------

    def directed_diameter(self, D: nx.DiGraph) -> int:
        """
        Exact directed diameter for a strongly connected digraph:
          max over all sources s of maxdist(s, ·).
        Runs BFS from every node: O(n(n+m)).
        """
        diam = 0
        for s in D.nodes():
            dist = nx.single_source_shortest_path_length(D, s)
            diam = max(diam, max(dist.values()))
        return int(diam)

    def objective_log(self, D: nx.DiGraph) -> float:
        """
        Compare objectives in log-space to avoid overflow.
        log Obj = 4 log Delta + (8 Delta) log(1 + Dplus)
        """
        Delta = self.directed_diameter(D)
        if Delta == 0:
            return -math.inf  # Obj = 0, best possible
        Dplus = max((D.out_degree(v) for v in D.nodes()), default=0)
        return math.log( (Delta ** 2) * ((1 + Dplus) ** (4 * Delta))), Delta, Dplus

    # ---------- Main augmentation ----------

    def augment(self, max_add: Optional[int] = None, return_details: bool = False):
        # 1) schedule Ga via conflict graph + coloring
        Gc_a = self.build_conflict_graph(self.Ga)
        _, tau, slots = self.greedy_schedule(Gc_a)

        # 2) candidate directed graph and its conflict graph
        Gdir = self.make_bidirected_candidate_graph()
        Gc_cand = self.build_conflict_graph(Gdir)
        
        # 3) greedily add candidate directed edges into existing slots
        Ga_new = self.Ga.copy()
    
        added: List[Tuple[Any, Any, int]] = []
        ini_obj, init_diameter, init_Dplus = self.objective_log(Ga_new)
        print("Initial objective:", ini_obj)
        candidates = list(Gdir.edges())
        K = len(slots)

        changed = True
        while changed:
            changed = False
            best = None
            # objective mode: (new_obj_log, slack, e, t)

            for e in candidates:
                if Ga_new.has_edge(*e):
                    continue
                if not Gc_cand.has_node(e):
                    continue

                feasible = [t for t in range(K) if self._can_fit(Gc_cand, e, slots[t])]
                if not feasible:
                    continue

                if self.pick == "objective":
                    Ga_tmp = Ga_new.copy()
                    Ga_tmp.add_edge(*e)
                    new_obj, _, _ = self.objective_log(Ga_tmp)
                    if new_obj > ini_obj:
                        continue
                    slack = len(feasible)      # tie-break: least slack
                    t_choice = feasible[0]     # objective doesn't depend on slot

                    cand = (new_obj, slack, e, t_choice)
                    if best is None:
                        best = cand
                    else:
                        if cand[0] < best[0] or (cand[0] == best[0] and cand[1] < best[1]):
                            best = cand

                elif self.pick == "first":
                    best = (0, e, feasible[0])
                    break

                elif self.pick == "most_slack":
                    score = -len(feasible)
                    if best is None or score < best[0]:
                        best = (score, e, feasible[0])

                elif self.pick == "least_slack":
                    score = len(feasible)
                    if best is None or score < best[0]:
                        best = (score, e, feasible[0])

                else:
                    raise ValueError("pick must be one of: 'first', 'most_slack', 'least_slack', 'objective'")

            if best is None:
                break

            if self.pick == "objective":
                _, _, e, t = best
            else:
                _, e, t = best

            Ga_new.add_edge(*e)
            slots[t].add(e)
            added.append((e[0], e[1], t))
            changed = True

            if max_add is not None and len(added) >= max_add:
                break

        ob, Delta, Dplus = self.objective_log(Ga_new)
        print("Final objective:", ob)
        print("Delta:", Delta)
        print("Dplus:", Dplus)
        if return_details:
            return Ga_new, slots, added, tau
        return Ga_new