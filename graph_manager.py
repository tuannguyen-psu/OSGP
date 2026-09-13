import collections
import networkx as nx
import numpy as np
import types
import cvxpy as cp
from mpi4py import MPI
from scipy.linalg import null_space
import numpy.linalg as LA
from random import Random
import operator
import sys
import random
import math
import sparsifier
from itertools import combinations




class BASSGraphProcessor():

    def __init__(self, G, args):
        self.G = G
        self.N = G.number_of_nodes()
        self.B = args.budget
        self.coloring_strategy = "largest_first"

        self.subsets = self.build_subsets()
        self.importance = "betweenness"
        self.p_subset, self.p_node = self.get_probabilities()
        print("probability subset: {}".format(self.p_subset))
        self.phi = self.build_phi()
        self.E_L,  self.E_L2 = self.compute_expectations()
        self.eps = self.solve_eps()
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix: {}".format(self.mixingMatrix))


    def update_budget(self, new_B):
        self.B = new_B
        self.p_subset, self.p_node = self.get_probabilities()
        self.E_L, self.E_L2 = self.compute_expectations()
        self.eps = self.solve_eps()
        return self

    def build_subsets(self):
        G = self.G
        Ga = nx.Graph()
        Ga.add_nodes_from(G.nodes())
        Ga.add_edges_from(G.edges())

        for v in G.nodes():
            neigh = list(G.neighbors(v))
            for i in range(len(neigh)):
                for j in range(i + 1, len(neigh)):
                    Ga.add_edge(neigh[i], neigh[j])

        color_map = nx.greedy_color(Ga, strategy=self.coloring_strategy)
        buckets = {}
        for node, c in color_map.items():
            if c not in buckets:
                buckets[c] = []
            buckets[c].append(node)

        subsets = []
        for color in sorted(buckets):
            nodes = buckets[color]
            nodes.sort()
            subsets.append(nodes)

        return subsets
    

    def get_probabilities(self):

        G = self.G
        q = len(self.subsets)
        print(f"B: {self.B}, q: {q}", flush=True)
        if not (0 < self.B <= q):
            raise ValueError(f"B must be in (0,{q}]")

        score_node = nx.betweenness_centrality(G)

        b_subset_list=[]
        for subset in self.subsets:
                subtotal = 0.0
                for i in subset:
                    subtotal += score_node[i]
                b_subset_list.append(subtotal)

        b_subset = np.array(b_subset_list, dtype=float)

        if np.allclose(b_subset, 0):
            b_subset = np.ones_like(b_subset)
        pos = np.count_nonzero(b_subset > 0)
        if pos < self.B:
            print(f"[WARN] only {pos} subsets have positive score, but B={self.B}. Using uniform weights.")
            b_subset = np.ones_like(b_subset)
        print("b_subset: {}".format(b_subset),flush=True)
        def total(gamma):
            return np.sum(np.minimum(1.0, gamma * b_subset))

        lo, hi = 0.0, 1.0
        while total(hi) < self.B:
            hi *= 2
            if hi > 1e12:
                raise RuntimeError("Gamma search overflow")

        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if total(mid) < self.B:
                lo = mid
            else:
                hi = mid
        gamma = hi
        p_subset = np.minimum(1.0, gamma * b_subset)
        p_subset *= self.B / p_subset.sum()

        # node probabilities (inherit subset prob)
        p_node = np.zeros(self.N)
        for pk, S in zip(p_subset, self.subsets):
            for i in S:
                p_node[i] = pk

        return p_subset, p_node

    def build_phi(self):
        N = self.N
        phi = np.zeros((N, N), dtype=float)

        for S in self.subsets:
            idxs = [v for v in S]
            phi[np.ix_(idxs, idxs)] = 1.0

        self.phi = phi
        return phi
    
    def compute_expectations(self):
        A = nx.to_numpy_array(self.G, dtype=float)
        p = self.p_node
        phi = self.phi
        N = self.N
        neighbors = [np.where(A[i] == 1)[0] for i in range(N)]
        #E_L
        E_L = np.zeros((N, N))
        for i in range(N):
            for j in neighbors[i]:
                E_L[i, j] = -p[i] * max(phi[i,j], p[j])
        for i in range(N):
            E_L[i, i] = -E_L[i].sum()

        #E_diag2
        E_diag2 = np.zeros((N, N))
        for i in range(N):
            for m in range(N):
                for k in range(N):
                    E_diag2[i, i] += (
                        p[i]
                        * max(phi[i, m],    p[m])
                        * max(phi[i, k], phi[m, k], p[k])
                        * A[i, m]
                        * A[i, k]
                    )
        # diag A A
        E_dA = np.zeros((N, N), dtype=float)

        for i in range(N):
            for j in range(N):
                if i == j or A[i, j] == 0:
                    continue

                base = p[i] * max(phi[i,j], p[j])*A[i, j]

                for m in range(N):
                    if A[i, m] == 0:
                        continue
                    E_dA[i, j] += base *max(phi[i,m], phi[j, m], p[m])* A[i, m]

        # A diag A
        E_Ad = np.zeros((N, N), dtype=float)

        for i in range(N):
            for j in range(N):
                if i == j or A[i, j] == 0:
                    continue

                base = p[i] * max(phi[i,j], p[j])*A[i, j]

                for m in range(N):
                    if A[j, m] == 0:
                        continue
                    E_Ad[i, j] += base *max(phi[i,m], phi[j, m], p[m])* A[j, m]
        # Ea2        
        E_A2 = np.zeros((N, N), dtype=float)

        for i in range(N):
            for j in range(N):
                if i == j:
                    continue 
                base = p[i] * max(phi[i,j], p[j])

                for m in range(N):
                    E_A2[i,j]+=base *max(phi[i,m], phi[j, m], p[m]) *A[i, m] * A[m, j]

        for i in range(N):
            for m in range(N):
                E_A2[i, i]  += p[i] * max(phi[i, m], p[m]) * A[i,m]

            

        E_L2 = E_diag2 - E_dA - E_Ad + E_A2


        return E_L, E_L2

    def solve_eps(self):
        E_L, E_L2 = self.E_L, self.E_L2
        N = self.N
        eps = cp.Variable()
        beta = cp.Variable()
        s = cp.Variable()
        I = np.eye(N)
        J = np.ones((N, N)) / N
        constraints = [
            eps**2 - beta <= 0,
            I - 2 * eps * E_L + beta * E_L2 - J << s * I,
            eps >= 0
        ]
        prob = cp.Problem(cp.Minimize(s), constraints)
        prob.solve(solver=cp.SCS, verbose=False)
        return float(eps.value)


    def getMixingMatrix(self):

        subset_active = np.random.rand(len(self.subsets)) < self.p_subset

        nodes = list(self.G.nodes())

        active_node = np.zeros(self.N, dtype=float)
        for flag, subset in zip(subset_active, self.subsets):
            if flag:
                for i in subset:
                    active_node[i] = 1.0


        if active_node.sum() == 0:
            return np.eye(self.N)

        A = nx.to_numpy_array(self.G, nodelist=nodes, dtype=float)
        Q = np.diag(active_node)
        A_tilde = Q @ A @ Q

        deg = A_tilde.sum(axis=1)
        L_tilde = np.diag(deg) - A_tilde

        W = np.eye(self.N) - self.eps * L_tilde

        return W



    
    
class UniformGraphProcessor():
    def __init__(self, base_graph, args, probability_m):
        self.base_graph=base_graph
        self.probability_m = probability_m
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix: {}".format(self.mixingMatrix))

    def getMixingMatrix(self):
        nodes = sorted(self.base_graph.nodes())
        A = nx.to_numpy_array(self.base_graph, nodelist=nodes)
        m = A.shape[0]
        deg = A.sum(axis=1)

        W = np.zeros((m, m), dtype=float)

        for i in range(m):
            for j in range(m):
                if i != j and A[i, j] == 1:
                    W[i, j] = 1.0 / (1.0 + max(deg[i], deg[j]))

            W[i, i] = 1.0 - W[i].sum()
        return W



class MetropolisHastingsGraphProcessor():
    def __init__(self, base_graph, args, probability_m):
        self.base_graph=base_graph
        self.probability_m = probability_m
        self.mixingMatrix  = self.getMixingMatrix()
        print("mixingMatrix: \n", self.mixingMatrix)

    def getMixingMatrix(self):

        adj = nx.to_numpy_array(self.base_graph)
        m   = adj.shape[0]
        

        U = np.random.rand(m) < self.probability_m


        W = np.zeros((m, m), dtype=float)

        for i in range(m):
            if not U[i]:
                W[i, i] = 1.0

        for i in np.where(U)[0]:
            neigh_all    = np.where(adj[i] == 1)[0]
            active_neigh = [j for j in neigh_all if U[j]]

            # assign off-diagonal weights
            for j in active_neigh:
                deg_i = len(active_neigh)
                deg_j = np.sum(adj[j][U])  
                denom = max(deg_i, deg_j, 1) +1
                W[i, j] = 1.0 / denom

            # leftover goes on the diagonal
            W[i, i] = 1.0 - W[i].sum()

        return W



class MaxSuccessGraphProcessor():
    def __init__(self, base_graph, args):

        self.base_graph = base_graph
        self.probability_m = args.m
        self.N = base_graph.number_of_nodes()
        self.nodes = list(base_graph.nodes())
        self.max_degree = max(dict(base_graph.degree()).values()) if self.N else 0
        self.W = self.base_W()
        self.mixingMatrix=self.getMixingMatrix()
        print("W_t:", self.mixingMatrix)

    def base_W(self):

        W = np.zeros((self.N, self.N))
        w_edge = 1.0 / (self.max_degree +1)
        for i in range(self.N):
            for j in range(self.N):
                if i != j:
                    W[i,j]= w_edge
        return W

    def getMixingMatrix(self):
        
        b = np.random.rand(self.N) < self.probability_m
        T = np.zeros((self.N, self.N))
        # for node i
        for i in range(self.N):
            # self T
            T[i, i] = 1
            # if i broadcast then pass
            if b[i] == 1:
                continue  
            bcast_neigh = []
            # check the neighbor j if they broadcast
            for j in self.base_graph.neighbors(self.nodes[i]):
                if b[j] == 1:
                    bcast_neigh.append(j)
                    # if more than 2 neighbors broadcast to i
                    if len(bcast_neigh) > 1:  
                        break
            # if only one neighbor broad cast then success
            if len(bcast_neigh) == 1:
                T[i, bcast_neigh[0]] = 1.0 

        W_t = self.W * T  # product
        row_sums = W_t.sum(axis=1)
        for i in range(self.N):
            W_t[i, i] = 1.0 - row_sums[i]
        return W_t, b

class AlgorithmProcessor():
    def __init__(self, base_graph, args):
        self.base_graph=base_graph
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix: {}".format(self.mixingMatrix))

    def getMixingMatrix(self):
        adj = nx.to_numpy_array(self.base_graph)  
        
        D  = self.commBudget              
        ca = np.array(self.args.ca)       
        cb = np.array(self.args.cb)  
        
        m = adj.shape[0]
        
        p = np.clip((D - ca) / cb, 0.0, 1.0)  
        U = np.random.rand(m) < p           
        

        W = np.zeros((m, m), dtype=float)

        # 5) Fill in rows
        for i in range(m):
            if not U[i]:
                W[i, i] = 1.0
            else:
                neigh_i   = np.where(adj[i] == 1)[0]
                U_neigh_i = [j for j in neigh_i if U[j]]

                for j in U_neigh_i:
                    neigh_j   = np.where(adj[j] == 1)[0]
                    U_neigh_j = [k for k in neigh_j if U[k]]
                    denom = max(len(U_neigh_i), len(U_neigh_j), 1)
                    W[i, j] = 1.0 / denom

                W[i, i] = 1.0 - W[i, :].sum()

        return W
class StaticGraphProcessor():

    def __init__(self, base_graph, args):
        self.base_graph=base_graph
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix: {}".format(self.mixingMatrix))


    def getMixingMatrix(self):
        # ensure a consistent node ordering
        nodes = sorted(self.base_graph.nodes())
        A = nx.to_numpy_array(self.base_graph, nodelist=nodes)
        m = A.shape[0]
        W = np.zeros((m, m), dtype=float)

        for i in range(m):
            # neighbors of i
            neigh = np.nonzero(A[i])[0].tolist()
            # include self
            denom = len(neigh) + 1
            w = 1.0 / denom

            # self‐weight
            W[i, i] = w
            # neighbor‐weights
            for j in neigh:
                W[i, j] = w

        return W

class DirectedGraphProcessor:
    def __init__(self, base_graph, args=None):
        self.base_graph = base_graph
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix:\n", self.mixingMatrix)

    def getMixingMatrix(self):
        # consistent node ordering
        nodes = sorted(self.base_graph.nodes())
        adj = nx.to_numpy_array(self.base_graph, nodelist=nodes, dtype=float) 
        m = adj.shape[0]
        W = np.zeros((m, m), dtype=float)

        for j in range(m):
            out_neigh = np.where(adj[j] == 1)[0]   # i such that j -> i
            deg_out = len(out_neigh)
            w = 1.0 / (deg_out + 1)

            # column j must sum to 1
            W[j, j] = w                  # j keeps some mass
            for i in out_neigh:
                W[i, j] = w              # j sends to i

        return W


class BudgetDirectedGraphProcessor:
    def __init__(self, base_graph, budget, tau, slots):
        self.base_graph = base_graph
        self.budget = budget
        self.tau = tau
        self.slots = slots

        self.iteration = 0
        self.nodes = sorted(self.base_graph.nodes())
        self.num_chunks = math.ceil(self.tau / self.budget)

        self.all_mixing_matrices = self.build()
        self.mixingMatrix = self.all_mixing_matrices[0]

        print("mixingMatrix:\n", self.mixingMatrix)

    def build_graph_for_iteration(self, chunk_id):
        start = int(chunk_id * self.budget)
        end = int(min(start + self.budget, self.tau))

        G = nx.DiGraph()
        G.add_nodes_from(self.nodes)

        for s in range(start, end):
            for u, v in self.slots[s]:
                G.add_edge(u, v)

        return G, start, end

    def build_one_mixing_matrix(self, chunk_id):
        Gk, start, end = self.build_graph_for_iteration(chunk_id)

        adj = nx.to_numpy_array(Gk, nodelist=self.nodes)
        m = adj.shape[0]

        W = np.zeros((m, m), dtype=float)

        for j in range(m):
            out_neigh = np.where(adj[j] == 1)[0]   # j -> i
            deg_out = len(out_neigh)
            w = 1.0 / (deg_out + 1)

            # column j sums to 1
            W[j, j] = w
            for i in out_neigh:
                W[i, j] = w

        return W

    def build(self):
        all_mixing_matrices = []
        for chunk_id in range(self.num_chunks):
            W = self.build_one_mixing_matrix(chunk_id)
            all_mixing_matrices.append(W)
        return all_mixing_matrices

    def getMixingMatrix(self):
        chunk_id = self.iteration % self.num_chunks
        W = self.all_mixing_matrices[chunk_id]
        self.mixingMatrix = W
        self.iteration += 1
        return W


class GraphProcessor(object):
    def __init__(self, base_graph, commBudget, rank, size, iterations, issubgraph):
        self.rank = rank # index of worker
        self.size = size # totoal number of workers
        self.comm = MPI.COMM_WORLD
        self.commBudget = commBudget # user defined budget

        if issubgraph:
            # if the base graph is already decomposed
            self.base_graph = self.getGraphFromSub(base_graph)
            self.subGraphs = base_graph
        else:
            # else: decompose the base graph
            self.base_graph = base_graph
            self.subGraphs = self.getSubGraphs()

        # get Laplacian matrices for subgraphs
        self.L_matrices = self.graphToLaplacian()

        # get neighbors' index
        self.neighbors_info = self.drawer()


    def getProbability(self):
        """ compute activation probabilities for subgraphs """
        raise NotImplemented

    def getAlpha(self):
        """ compute mixing weights """
        raise NotImplemented

    def set_flags(self, iterations):
        """ generate activation flags for each iteration """
        raise NotImplemented

    def getGraphFromSub(self, subGraphs):
        G = nx.Graph()
        for edge in subGraphs:
            G.add_edges_from(edge)
        return G


    def getSubGraphs(self):
        """ Decompose the base graph into matchings """
        G = self.base_graph
        subgraphs = list()

        # first try to get as many maximal matchings as possible
        for i in range(self.size-1):
            M1 = nx.max_weight_matching(G)
            if nx.is_perfect_matching(G, M1):
                G.remove_edges_from(list(M1))
                subgraphs.append(list(M1))
            else:
                edge_list = list(G.edges)
                random.shuffle(edge_list)
                G.remove_edges_from(edge_list)
                G.add_edges_from(edge_list)
        
        # use greedy algorithm to decompose the remaining part
        rpart = self.decomposition(list(G.edges))
        for sgraph in rpart:
            subgraphs.append(sgraph)

        return subgraphs

    def graphToLaplacian(self):
        L_matrices = []
        nodes = list(self.base_graph.nodes())   # keep your node order
        for subgraph in self.subGraphs:
            tmp_G = nx.Graph()
            tmp_G.add_nodes_from(nodes)         # <-- critical
            tmp_G.add_edges_from(subgraph)
            L_matrices.append(nx.laplacian_matrix(tmp_G, nodelist=nodes).todense())
        return L_matrices


    def decomposition(self, graph):
        size = self.size

        node_degree = [[i, 0] for i in range(size)]
        node_to_node = [[] for i in range(size)]
        node_degree_dict = collections.defaultdict(int)
        node_set = set()
        for edge in graph:
            node1, node2 = edge[0], edge[1]
            node_degree[node1][1] += 1
            node_degree[node2][1] += 1
            if node1 in node_to_node[node2] or node2 in node_to_node[node1]:
                print("Invalid input graph! Double edge! ("+str(node1) +", "+ str(node2)+")")
                exit()
            if node1 == node2:
                print("Invalid input graph! Circle! ("+str(node1) +", "+ str(node2)+")")
                exit()
 
            node_to_node[node1].append(node2)
            node_to_node[node2].append(node1)
            node_degree_dict[node1] += 1
            node_degree_dict[node2] += 1
            node_set.add(node1)
            node_set.add(node2)

        node_degree = sorted(node_degree, key = lambda x: x[1])
        node_degree[:] = node_degree[::-1]
        subgraphs = []
        min_num = node_degree[0][1]
        while node_set:
            subgraph = []
            for i in range(size):
                node1, node1_degree = node_degree[i]
                if node1 not in node_set:
                    continue
                for j in range(i+1, size):
                    node2, node2_degree = node_degree[j]
                    if node2 in node_set and node2 in node_to_node[node1]:
                        subgraph.append((node1, node2))
                        node_degree[j][1] -= 1
                        node_degree[i][1] -= 1
                        node_degree_dict[node1] -= 1
                        node_degree_dict[node2] -= 1
                        node_to_node[node1].remove(node2)
                        node_to_node[node2].remove(node1)
                        node_set.remove(node1)
                        node_set.remove(node2)
                        break
            subgraphs.append(subgraph)
            for node in node_degree_dict:
                if node_degree_dict[node] > 0:
                    node_set.add(node)
            node_degree = sorted(node_degree, key = lambda x: x[1])
            node_degree[:] = node_degree[::-1]
        return subgraphs

    def drawer(self):
        """
        input graph: list[list[tuples]]
                     [graph1, graph2,...]
                     graph: [edge1, edge2, ...]
                     edge: (node1, node2)
        output connect: matrix: [[]]
        """
        
        connect = []
        cnt = 1
        for graph in self.subGraphs:
            new_connect = [-1 for i in range(self.size)]
            for edge in graph:
                node1, node2 = edge[0], edge[1]
                if new_connect[node1] != -1 or new_connect[node2] != -1:
                    print("invalide graph! graph: "+str(cnt))
                    exit()
                new_connect[node1] = node2
                new_connect[node2] = node1
            # print(new_connect)
            connect.append(new_connect)
            cnt += 1
        return connect

class MatchaGraphProcessor(GraphProcessor):
    """ Wrapper for MATCHA
        At each iteration, only a random subset of subgraphs are activated
    """

    def __init__(self, base_graph, commBudget, rank, size, iterations, issubgraph):
        super(MatchaGraphProcessor, self).__init__(base_graph, commBudget, rank, size, iterations, issubgraph)
        self.probabilities = self.getProbability()
        self.iter = 0
        self.neighbor_weight = self.getAlpha()
        self.active_flags = self.set_flags(iterations + 1)
        print("Total matchings:", len(self.subGraphs))
        expected_links, edge_counts = self.expected_active_links()

        print("edges per matching:", edge_counts)
        print("expected activated links:", expected_links)
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix at initialization:\n", self.mixingMatrix)



    def expected_active_links(self):
        edge_counts = np.array([
           len(G) for G in self.subGraphs
        ], dtype=float)

        expected_links = np.sum(self.probabilities * edge_counts)

        return expected_links, edge_counts


    def getProbability(self):
        num_subgraphs = len(self.L_matrices)
        p = cp.Variable(num_subgraphs)
        L = p[0]*self.L_matrices[0]
        for i in range(num_subgraphs-1):
            L += p[i+1]*self.L_matrices[i+1]
        eig = cp.lambda_sum_smallest(L, 2)
        sum_p = p[0]
        for i in range(num_subgraphs-1):
            sum_p += p[i+1]

        # cvx optimization for activation probabilities
        obj_fn = eig
        constraint = [sum_p <= num_subgraphs*self.commBudget, p>=0, p<=1]
        problem = cp.Problem(cp.Maximize(obj_fn), constraint)
        problem.solve(solver='CVXOPT', kktsolver=cp.ROBUST_KKTSOLVER)

        # get solution
        tmp_p = p.value
        originActivationRatio = np.zeros((num_subgraphs))
        for i, pval in enumerate(tmp_p):
            originActivationRatio[i] = np.real(float(pval))

        return np.minimum(originActivationRatio, 1) 

    def getAlpha(self):
        num_subgraphs = len(self.L_matrices)
        num_nodes = self.size

        # prepare matrices
        I = np.eye(num_nodes)
        J = np.ones((num_nodes, num_nodes))/num_nodes
        
        mean_L = np.zeros((num_nodes,num_nodes))
        var_L = np.zeros((num_nodes,num_nodes))
        for i in range(num_subgraphs):
            val = self.probabilities[i]
            mean_L += self.L_matrices[i]*val
            var_L += self.L_matrices[i]*(1-val)*val
        
        # SDP for mixing weight
        a = cp.Variable()
        b = cp.Variable()
        s = cp.Variable()
        obj_fn = s
        constraint = [(1-s)*I - 2*a*mean_L-J + b*(np.dot(mean_L,mean_L)+2*var_L) << 0, a>=0, s>=0, b>=0, cp.square(a) <= b]
        problem = cp.Problem(cp.Minimize(obj_fn), constraint)
        problem.solve(solver='CVXOPT', kktsolver=cp.ROBUST_KKTSOLVER)

        return  float(a.value)


    def set_flags(self, iterations):
        """ warning: np.random.seed should be same across workers 
                     so that the activation flags are same

        """
        flags = list()
        for i in range(len(self.L_matrices)):
            flags.append(np.random.binomial(1, self.probabilities[i], iterations))


        return [list(x) for x in zip(*flags)]

    def getMixingMatrix(self):
        k = self.iter
        n = self.size
        I = np.eye(n)
        Lk = np.zeros((n, n))

        for j, bj in enumerate(self.active_flags[k]):
            if bj:
                Lk += np.asarray(self.L_matrices[j], dtype=float)

        Wk = I - float(self.neighbor_weight) * Lk

        self.iter += 1   # advance automatically
        if self.iter <1 and self.rank ==3:
            print(f"mixingMatrix at iteration {self.iter} and rank {self.rank}:\n", Wk)
       
        return Wk


class GraphProcessorNew(object):
    def __init__(self, base_graph, commBudget, rank, size, iterations, sub_type, args):
        self.rank = rank # index of worker
        self.size = size # totoal number of workers
        self.comm = MPI.COMM_WORLD
        self.commBudget = commBudget # user defined budget
        self.threshold = args.threshold

        # else: decompose the base graph
        self.base_graph = base_graph #G = nx.Graph()
        self.sub_type = sub_type
        if sub_type == "matchings":
            self.subGraphs = self.getSubMatchings() #list()
            self.L_matrices = self.graphToLaplacian()
        elif sub_type == "links":
            self.subGraphs = self.getSubLinks()
            self.L_matrices = self.graphToLaplacian()
        elif sub_type == "allGreedyResistGS":
            self.subGraphs = list()
            self.L_matrices = list()
            self.len_edges_subG = list()
            self.rhos_subG = list()
            self.active_nodes = list()
            self.num_matchings = list()
            self.l = args.l
            self.high = args.high
            self.low = args.low

            #solve the optimal L
            sparsifier.get_optimal_weight(self.base_graph)

            #add the optimal L to the subs(candidates)
            L = sparsifier.get_laplacian_matrix(self.base_graph)
            self.num_matchings.append(sparsifier.getNumMatchings(L))
            self.active_nodes.append(sparsifier.getNumActiveNodes(L))
            self.L_matrices.append(L)
            subG, len_edges = sparsifier.get_list_graph_from_laplacian(L)
            self.subGraphs.append(subG)
            self.len_edges_subG.append(len_edges)
            eigvals_L = LA.eigh(L)[0]
            self.rhos_subG.append(max(1-eigvals_L[1], eigvals_L[-1] - 1)**2)

            #add the heuristic L to the subs(candidates)
            budgets = [i/100 for i in range(args.heuristic_low, args.heuristic_high)]#budgets = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
            if args.cost == "time":
                rhos, Ls = sparsifier.heuristic4BudgetsMatchingCost(self.base_graph, budgets)
            else:
                rhos, Ls = sparsifier.heuristic4Budgets(self.base_graph, budgets)
            for rho, L in zip(rhos, Ls):
                self.num_matchings.append(sparsifier.getNumMatchings(L))
                #print("self.num_matchings:{}".format(self.num_matchings))
                self.active_nodes.append(sparsifier.getNumActiveNodes(L))
                self.L_matrices.append(L)
                subG, len_edges = sparsifier.get_list_graph_from_laplacian(L)
                self.subGraphs.append(subG)
                self.len_edges_subG.append(len_edges)
                self.rhos_subG.append(rho)
            
            #add sparsifiers L to the subs(candidates)
            for _ in range(self.l):
                e = np.random.uniform(self.low, self.high)
                q = sparsifier.get_parameter_q(e, self.size)
                LH, reweighted = sparsifier.Sparsify(self.base_graph,q)
                self.num_matchings.append(sparsifier.getNumMatchings(LH))
                self.active_nodes.append(sparsifier.getNumActiveNodes(LH))
                self.L_matrices.append(LH)
                subG, len_edges = sparsifier.get_list_graph_from_laplacian(LH)
                self.subGraphs.append(subG)
                self.len_edges_subG.append(len_edges)
                eigvals_LH = LA.eigh(LH)[0]
                self.rhos_subG.append(max(1-eigvals_LH[1], eigvals_LH[-1] - 1)**2)

        elif sub_type == "fixedGreedy":
            self.subGraphs = list()
            self.L_matrices = list()
            self.len_edges_subG = list()
            self.rhos_subG = list()
            self.active_nodes = list()
            self.num_matchings = list()
            self.l = args.l
            self.high = args.high
            self.low = args.low
            #add the heuristic L to the subs(candidates)
            if args.cost == "time":
                rhos, Ls = sparsifier.heuristic4BudgetsMatchingCost(self.base_graph, [commBudget])
                if len(rhos) != 1:
                    print("heuristic4BudgetsMatchingCost is wrong")
                    raise
                rho = rhos[0]
                L = Ls[0]
            else:
                budget = commBudget
                rho, L = sparsifier.heuristic(self.base_graph, budget)
            self.num_matchings.append(sparsifier.getNumMatchings(L))
            self.active_nodes.append(sparsifier.getNumActiveNodes(L))
            self.L_matrices.append(L)
            subG, len_edges = sparsifier.get_list_graph_from_laplacian(L)
            self.subGraphs.append(subG)
            self.len_edges_subG.append(len_edges)
            self.rhos_subG.append(rho)

        elif sub_type == "fixedSparsifier":
            self.subGraphs = list()
            self.L_matrices = list()
            self.len_edges_subG = list()
            self.rhos_subG = list()
            self.active_nodes = list()
            self.num_matchings = list()
            self.l = args.l
            self.high = args.high
            self.low = args.low
            #get optimal
            sparsifier.get_optimal_weight(self.base_graph)

            min_rho = float("inf")
            selectedLH = False
            for _ in range(self.l):
                e = np.random.uniform(self.low, self.high)
                q = sparsifier.get_parameter_q(e, self.size)
                LH, reweighted = sparsifier.Sparsify(self.base_graph,q)

                #if it's not satisfied with the budget constraint, continue
                if args.cost == "time":
                    if sparsifier.getNumMatchings(LH)>commBudget*sparsifier.getNumMatchingsByG(self.base_graph):
                        continue
                else:
                    _, len_edges = sparsifier.get_list_graph_from_laplacian(LH)
                    if len_edges>commBudget*len(self.base_graph.edges()):
                        continue

                #if it's minimum, update
                eigvals_LH = LA.eigh(LH)[0]
                rho = max(1-eigvals_LH[1], eigvals_LH[-1] - 1)**2
                if rho<=min_rho:
                    min_rho = rho
                    selectedLH = LH

            if min_rho == float("inf"):
                print("no sparsifier satisfies the constraint")
                raise
            self.num_matchings.append(sparsifier.getNumMatchings(selectedLH))
            self.active_nodes.append(sparsifier.getNumActiveNodes(selectedLH))

            self.L_matrices.append(selectedLH)
            subG, len_edges = sparsifier.get_list_graph_from_laplacian(selectedLH)
            self.subGraphs.append(subG)
            self.len_edges_subG.append(len_edges)
            eigvals_LH = LA.eigh(selectedLH)[0]
            self.rhos_subG.append(max(1-eigvals_LH[1], eigvals_LH[-1] - 1)**2)
            print("# of selected L:{}".format(len(self.L_matrices)))
            print("self.rhos_subG:{}".format(self.rhos_subG))
            print("commBudget*base_matching:{}".format(commBudget*sparsifier.getNumMatchingsByG(self.base_graph)))
            print("self.num_matchings:{}".format(self.num_matchings))

        if (sub_type != "greedyEnergy") and  (sub_type != "greedyEnergy2") and (sub_type != "Ramanujan"):
            self.activeTopology = list()
            for _ in range(iterations+1):
                self.activeTopology.append(np.zeros(self.L_matrices[0].shape))


    def getProbability(self):
        """ compute activation probabilities for subgraphs """
        raise NotImplemented

    def getAlpha(self):
        """ compute mixing weights """
        raise NotImplemented

    def set_flags(self, iterations):
        """ generate activation flags for each iteration """
        raise NotImplemented

    def getGraphFromSub(self, subGraphs):
        G = nx.Graph()
        for edge in subGraphs:
            G.add_edges_from(edge)
        return G

    def getSubLinks(self):
        """ Decompose the base graph into edges """
        G = self.base_graph.copy()
        subgraphs = list()
        for edge in list(G.edges):
            subgraphs.append([edge])
        return subgraphs

    def getSubMatchings(self):
        """ Decompose the base graph into matchings """
        G = self.base_graph.copy()
        subgraphs = list()

        seed = 1234
        rng = Random()
        rng.seed(seed)

        # first try to get as many maximal matchings as possible
        for i in range(self.size-1):
            M1 = nx.max_weight_matching(G)
            if nx.is_perfect_matching(G, M1):
                G.remove_edges_from(list(M1))
                subgraphs.append(list(M1))
            else:
                edge_list = list(G.edges)
                rng.shuffle(edge_list)
                G.remove_edges_from(edge_list)
                G.add_edges_from(edge_list)

        # use greedy algorithm to decompose the remaining part
        rpart = self.decomposition(list(G.edges))
        for sgraph in rpart:
            subgraphs.append(sgraph)

        return subgraphs

    def graphToLaplacian(self):
        L_matrices = list()
        for i, subgraph in enumerate(self.subGraphs):
            tmp_G = nx.Graph()
            tmp_G.add_edges_from(subgraph)
            L_matrices.append(nx.laplacian_matrix(tmp_G, list(range(self.size))).todense())

        return L_matrices


    def decomposition(self, graph):
        size = self.size

        node_degree = [[i, 0] for i in range(size)]
        node_to_node = [[] for i in range(size)]
        node_degree_dict = collections.defaultdict(int)
        node_set = set()
        for edge in graph:
            node1, node2 = edge[0], edge[1]
            node_degree[node1][1] += 1
            node_degree[node2][1] += 1
            if node1 in node_to_node[node2] or node2 in node_to_node[node1]:
                print("Invalid input graph! Double edge! ("+str(node1) +", "+ str(node2)+")")
                exit()
            if node1 == node2:
                print("Invalid input graph! Circle! ("+str(node1) +", "+ str(node2)+")")
                exit()

            node_to_node[node1].append(node2)
            node_to_node[node2].append(node1)
            node_degree_dict[node1] += 1
            node_degree_dict[node2] += 1
            node_set.add(node1)
            node_set.add(node2)

        node_degree = sorted(node_degree, key = lambda x: x[1])
        node_degree[:] = node_degree[::-1]
        subgraphs = []
        min_num = node_degree[0][1]
        while node_set:
            subgraph = []
            for i in range(size):
                node1, node1_degree = node_degree[i]
                if node1 not in node_set:
                    continue
                for j in range(i+1, size):
                    node2, node2_degree = node_degree[j]
                    if node2 in node_set and node2 in node_to_node[node1]:
                        subgraph.append((node1, node2))
                        node_degree[j][1] -= 1
                        node_degree[i][1] -= 1
                        node_degree_dict[node1] -= 1
                        node_degree_dict[node2] -= 1
                        node_to_node[node1].remove(node2)
                        node_to_node[node2].remove(node1)
                        node_set.remove(node1)
                        node_set.remove(node2)
                        break
            subgraphs.append(subgraph)
            for node in node_degree_dict:
                if node_degree_dict[node] > 0:
                    node_set.add(node)
            node_degree = sorted(node_degree, key = lambda x: x[1])
            node_degree[:] = node_degree[::-1]
        return subgraphs

    def drawer(self):
        raise NotImplemented
class TopologySamplingPredictionProcessor(GraphProcessorNew):
    def __init__(self, base_graph, commBudget, rank, size, iterations, sub_type, args, num_batches):
        super(TopologySamplingPredictionProcessor, self).__init__(base_graph, commBudget, rank, size, iterations, sub_type, args)
        if sub_type != "allGreedyResistGS" and sub_type != "fixedGreedy" and sub_type != "fixedSparsifier" :
            print("sub_type should be resistGS")
            raise
        self.ifBroadcast = args.broadcast
        self.seq = args.seq
        self.iter = 0
        self.epoch = args.epoch
        self.num_batches = num_batches
        self.costModel = args.cost
        self.gname = args.graphname
        self.approach = args.approach
        rhos = []
        costPerIters = []
        costTotals = []
        minCostTotal = float("inf")
        
        #Algorithm III LMS line7-lin10
        budgets = [i/100 for i in range(args.bStart, args.bEnd, args.bInterval)]
        print("try budgets:{}".format(budgets))
        print("self.costModel:{}".format(self.costModel))
        for budget in budgets:
            prob, rho = self.getProbability(budget)
            rhos.append(rho)
            costPerIter = 0
            for i in range(len(prob)):
                if self.costModel == "time":
                    costPerIter += prob[i]*(self.size*args.ca + args.cb*self.num_matchings[i])
                elif self.costModel == "broadcast":
                    costPerIter += prob[i]*(self.size*args.ca + args.cb*self.active_nodes[i])
                else:
                    costPerIter += prob[i]*(self.size*args.ca + args.cb*2*self.len_edges_subG[i])
            costPerIters.append(costPerIter)
            costTotal = (1/((1-np.sqrt(rho))**2))*costPerIter
            costTotals.append(costTotal)
            if costTotal <= minCostTotal:
                minCostTotal = costTotal
                self.probabilities = prob
        print("rhos:{}".format(rhos))
        print("costPerIters:{}".format(costPerIters))
        print("costTotals:{}".format(costTotals))
        print("minCostTotal:{}".format(minCostTotal))
        self.active_flags, self.rho  = self.set_flags(iterations + 1)
        self.mixingMatrixWs = self.getMixingMatrixs()
        self.mixingMatrix = self.getMixingMatrix()
        print("mixingMatrix 1:\n", self.getMixingMatrix())
        print("mixingMatrix 2 :\n", self.getMixingMatrix())
        self.iter=0
        np.set_printoptions(threshold=np.inf, linewidth=100000)

        with open("mixing_matrices.txt", "w") as f:
            f.write(f"num candidate matrices = {len(self.mixingMatrixWs)}\n")
            f.write(f"num active flags = {len(self.active_flags)}\n\n")

            for t in range(5):
                f.write(f"iteration {t}\n")
                f.write(np.array2string(self.getMixingMatrix(), max_line_width=100000))
                f.write("\n\n")

        self.iter = 0
            
    #Algorithm III LMS line8
    def getProbability(self, budget):
        print("budget:{}".format(budget))
        num_subgraphs = len(self.L_matrices)
        num_links = len(list(self.base_graph.edges()))
        num_nodes = self.size
        num_matchings = sparsifier.getNumMatchingsByG(self.base_graph)
        if self.costModel == "bandwidth":
            _, bw = sparsifier.getGraphBandwidth(self.gname, self.size, self.threshold)
            num_bandwidth = sparsifier.getBandwidthByEdge(list(self.base_graph.edges()), bw)
        # prepare matrices
        I = np.eye(num_nodes)
        J = np.ones((num_nodes, num_nodes))/num_nodes

        p = cp.Variable(num_subgraphs, nonneg=True)
        EL = p[0]*self.L_matrices[0]
        EL2 = p[0]*self.L_matrices[0].T@self.L_matrices[0]
        Ee = p[0]*self.len_edges_subG[0]
        En = p[0]*self.active_nodes[0]
        Ematchings = p[0]*self.num_matchings[0]
        sum_p = p[0]
        for i in range(num_subgraphs-1):
            EL += p[i+1]*self.L_matrices[i+1]
            EL2 += p[i+1]*self.L_matrices[i+1].T@self.L_matrices[i+1]
            Ee += p[i+1]*self.len_edges_subG[i+1]
            En += p[i+1]*self.active_nodes[i+1]
            Ematchings += p[i+1]*self.num_matchings[i+1]
            if self.costModel == "bandwidth":
                Ebw += p[i+1]*self.num_bandwidth[i+1]
            sum_p += p[i+1]

        s = cp.Variable()
        obj_fn = s
        if self.costModel == "time":
            print("matching cost model")
            constraint = [(I - 2*EL + EL2 - J - s*I)<<0, (I - 2*EL + EL2 - J + s*I)>>0, Ematchings <= budget*num_matchings, sum_p == 1]
        elif self.costModel == "broadcast":
            print("broadcast cost model")
            constraint = [(I - 2*EL + EL2 - J - s*I)<<0, (I - 2*EL + EL2 - J + s*I)>>0, En <= budget*num_nodes, sum_p == 1]
        else:
            print("p2p cost model")
            constraint = [(I - 2*EL + EL2 - J - s*I)<<0, (I - 2*EL + EL2 - J + s*I)>>0, Ee <= budget*num_links, sum_p == 1]

        problem = cp.Problem(cp.Minimize(obj_fn), constraint)
        problem.solve(solver='CVXOPT', kktsolver=cp.ROBUST_KKTSOLVER)
        print("rho -- s.value:{}".format(s.value))
        print("rho -- p.value:{}".format(p.value))

        # normalize
        res_p = np.array(p.value)
        res_p /= res_p.sum()
        
        #print out the results
        if self.approach =="topologySamplingPrediction":
            if self.costModel == "time":
                expectedMatching = 0
                for i in range(len(res_p)):
                    expectedMatching+= res_p[i]*self.num_matchings[i]
                print("budget:{}, base_graph_matching:{}, expectedMatching:{}".format(budget, num_matchings, expectedMatching))
                sorted_index = np.argsort(res_p)
                if len(res_p)>=20:
                    for i in range(len(res_p) - 1 , len(res_p) - 21, -1):
                        print("index:{}, rho:{}, prob:{}, num_matchings:{}".format(sorted_index[i], self.rhos_subG[sorted_index[i]], res_p[sorted_index[i]], self.num_matchings[sorted_index[i]]))
            elif self.costModel == "broadcast":
                expectedNodes = 0
                for i in range(len(res_p)):
                    expectedNodes+= res_p[i]*self.active_nodes[i]
                print("budget:{}, base_graph_nodes:{}, expectedNodes:{}".format(budget, self.size, expectedNodes))
                sorted_index = np.argsort(res_p)
                if len(res_p)>=20:
                    for i in range(len(res_p) - 1 , len(res_p) - 21, -1):
                        print("index:{}, rho:{}, prob:{}, active_nodes:{}".format(sorted_index[i], self.rhos_subG[sorted_index[i]], res_p[sorted_index[i]], self.active_nodes[sorted_index[i]]))
            else:
                expectedEdges = 0
                for i in range(len(res_p)):
                    expectedEdges+= res_p[i]*self.len_edges_subG[i]
                print("budget:{}, base_graph_edges:{}, expectedEdges:{}".format(budget, num_links, expectedEdges))
                sorted_index = np.argsort(res_p)
                if len(res_p)>=20:
                    for i in range(len(res_p) - 1, len(res_p) - 21, -1):
                        print("index:{}, rho:{}, prob:{}, active_edges:{}".format(sorted_index[i], self.rhos_subG[sorted_index[i]], res_p[sorted_index[i]], self.len_edges_subG[sorted_index[i]]))
        return res_p, s.value

    def getMixingMatrixs(self):
        resW = []
        num_nodes = self.size
        I = np.eye(num_nodes)
        for i in range(len(self.L_matrices)):
            resW.append(I - self.L_matrices[i])
        return resW

    def drawer(self):
        """
        input graph: list[list[tuples]]
                     [graph1, graph2,...]
                     graph: [edge1, edge2, ...]
                     edge: (node1, node2)
        output connect: matrix: [[]]
        """
        connect = []
        for graph in self.subGraphs:
            new_connect = [[] for i in range(self.size)]
            for edge in graph:
                node1, node2 = edge[0], edge[1]
                new_connect[node1].append(node2)
                new_connect[node2].append(node1)
            # print(new_connect)
            connect.append(new_connect)
        return connect


    def set_flags(self, iterations):
        """ warning: np.random.seed should be same across workers
                     so that the activation flags are same
        """
        num_subgraphs = len(self.L_matrices)
        if self.seq:
            print("select random topologies, and repeat sequences")
            selected0 = list(np.random.choice(num_subgraphs, 1, p=self.probabilities))
            selected_ = list(np.random.choice(num_subgraphs, self.num_batches, p=self.probabilities))
            selected = selected0 + selected_*self.epoch
            if iterations != len(selected):
                print("iterations != len(selected)")
                raise
        else:
            selected = list(np.random.choice(num_subgraphs, iterations, p=self.probabilities))
        new_index = 0
        new_subG = list()
        new_subL = list()
        new_subRho = list()
        new_selected = list()
        mappings = {}

        for i in range(len(selected)):
            if selected[i] not in mappings:
                new_subG.append(self.subGraphs[selected[i]])
                new_subL.append(self.L_matrices[selected[i]])
                new_subRho.append(self.rhos_subG[selected[i]])
                mappings[selected[i]] = new_index
                new_index += 1
            new_selected.append(mappings[selected[i]])

        #update
        self.subGraphs = new_subG
        self.L_matrices = new_subL
        self.rhos_subG = new_subRho
        self.neighbors_info = self.drawer()
        self.activeTopology = list()
        for _ in range(iterations+1):
            self.activeTopology.append(np.zeros(self.L_matrices[0].shape))
        print("selected subG rho:{}".format(self.rhos_subG))
        new_num_subgraphs = len(self.L_matrices)
        print("# of selected subGrapg:{}".format(new_num_subgraphs))
        #raise
        rhos = list()
        flags = list()
        for i in range(len(new_selected)):
            f = np.zeros(new_num_subgraphs)
            f[new_selected[i]] = 1
            flags.append(f)
            rhos.append(self.rhos_subG[new_selected[i]])
            self.activeTopology[i] += self.L_matrices[new_selected[i]]
        print("first 30 rhos:{}".format(rhos[:30]))
        return flags, rhos
    def getMixingMatrix(self):
        if self.iter >= len(self.active_flags):
            raise IndexError(
                f"iter={self.iter} out of range, len(active_flags)={len(self.active_flags)}"
            )
        graph_id = int(np.argmax(self.active_flags[self.iter]))
        W = self.mixingMatrixWs[graph_id]
        self.iter += 1
        return W




class BASSOptimizedInitA:
    """
    Steps implemented:
      1) Compute collision-free subsets from G
      2) Create candidate subgraphs from combinations of B subsets
      3) Initialization A
      4) Algorithm 1 alternating optimization
    """

    def __init__(self, G, args):
        self.G = G.copy()
        self.nodelist = list(G.nodes())
        self.node_to_idx = {u: i for i, u in enumerate(self.nodelist)}
        self.N = len(self.nodelist)

        self.B = int(args.budget)
        self.max_candidates =  100
        self.alt_iters =  1
        self.solver =  "SCS"
        self.verbose_solver =  False
        self.seed =   args.randomSeed
        self.coloring_strategy = "largest_first"
        self.rng = random.Random(self.seed)

        self.A = nx.to_numpy_array(self.G, nodelist=self.nodelist, dtype=float)
        self.I = np.eye(self.N)
        self.J = np.ones((self.N, self.N)) / self.N


        # --------------------------
        # Step 1: collision-free subsets
        # --------------------------
        self.subsets = self.build_subsets()
        self.q = len(self.subsets)

        if not (1 <= self.B <= self.q):
            raise ValueError(f"B must be in [1, {self.q}], got {self.B}")

        # --------------------------
        # Step 2: candidate subgraphs
        # --------------------------
        self.candidate_combos = self.build_candidate_combos()
        self.R = len(self.candidate_combos)
        self.candidate_data = self.build_candidate_data()

        # --------------------------
        # Step 3: Initialization A
        # --------------------------
        self.W_list, self.p = self.initialize_A()

        # --------------------------
        # Step 4: Algorithm 1
        # --------------------------
        self.optimize()

        self.rho = self.compute_rho()
        self.mixingMatrix = self.getMixingMatrix()
        self.mixingMatrices = []
        self.mixingIndices = []
        print("mixingMatrix :\n", self.mixingMatrix)
        with open("mixingMatrix.txt", "w") as f:
            for t in range(5):   # save 5 sampled matrices
                W, idx = self.getMixingMatrix(return_index=True)
                self.mixingMatrices.append(W)
                self.mixingIndices.append(idx)

                f.write(f"Sample {t}, candidate index {idx}\n")
                np.savetxt(f, W, fmt="%.6f")
                f.write("\n")
    # ============================================================
    # Step 1: compute collision-free subsets
    # ============================================================
    def build_subsets(self):
        """
        Build conflict-expanded graph and color it.
        Nodes with the same color form one collision-free subset.

        Assumes node labels in G are the same as self.nodelist entries,
        but internally stores subset nodes as 0..N-1 indices.
        """
        Ga = nx.Graph()
        Ga.add_nodes_from(self.G.nodes())
        Ga.add_edges_from(self.G.edges())

        # connect neighbors-of-the-same-node to enforce collision-free groups
        for v in self.G.nodes():
            neigh = list(self.G.neighbors(v))
            for i in range(len(neigh)):
                for j in range(i + 1, len(neigh)):
                    Ga.add_edge(neigh[i], neigh[j])

        color_map = nx.greedy_color(Ga, strategy=self.coloring_strategy)

        buckets = {}
        for node_label, c in color_map.items():
            idx = self.node_to_idx[node_label]
            buckets.setdefault(c, []).append(idx)

        subsets = []
        for c in sorted(buckets):
            subsets.append(sorted(buckets[c]))

        return subsets

    # ============================================================
    # Step 2: Create candidate subgraphs
    # ============================================================
    def build_candidate_combos(self):
        total = math.comb(self.q, self.B)

        if total <= self.max_candidates:
            return list(combinations(range(self.q), self.B))

        seen = set()
        combos = []
        while len(combos) < self.max_candidates:
            c = tuple(sorted(self.rng.sample(range(self.q), self.B)))
            if c not in seen:
                seen.add(c)
                combos.append(c)
        return combos

    def build_candidate_data(self):
        data = []

        for combo in self.candidate_combos:
            active = np.zeros(self.N, dtype=float)

            for k in combo:
                for idx in self.subsets[k]:
                    active[idx] = 1.0

            Q = np.diag(active)
            A_r = Q @ self.A @ Q
            deg = A_r.sum(axis=1)
            L_r = np.diag(deg) - A_r

            support = (A_r > 0)
            np.fill_diagonal(support, True)

            data.append({
                "combo": combo,
                "cost": len(combo),
                "active": active,
                "A": A_r,
                "L": L_r,
                "support": support,
            })

        return data

    # ============================================================
    # Step 3: Initialization A
    # ============================================================
    def initialize_A(self):
        p0 = self.solve_initA_probabilities()
        eps0 = self.solve_common_eps(p0)

        W_list = []
        for d in self.candidate_data:
            W = self.I - eps0 * d["L"]
            W = 0.5 * (W + W.T)
            W_list.append(W)

        return W_list, p0

    def solve_initA_probabilities(self):
        p = cp.Variable(self.R)
        costs = np.array([d["cost"] for d in self.candidate_data], dtype=float)

        L_exp = sum(p[r] * self.candidate_data[r]["L"] for r in range(self.R))

        constraints = [
            cp.sum(p) == 1,
            costs @ p <= self.B,
            p >= 0,
            p <= 1,
        ]

        objective = cp.Maximize(cp.lambda_sum_smallest(L_exp, 2))
        prob = cp.Problem(objective, constraints)
        prob.solve(solver=self.solver, verbose=self.verbose_solver)

        if p.value is None:
            return np.ones(self.R) / self.R

        pval = np.maximum(np.array(p.value).flatten(), 0.0)
        s = pval.sum()
        if s <= 0:
            return np.ones(self.R) / self.R
        return pval / s

    def solve_common_eps(self, p):
        E_L = np.zeros((self.N, self.N))
        E_L2 = np.zeros((self.N, self.N))

        for r, d in enumerate(self.candidate_data):
            Lr = d["L"]
            E_L += p[r] * Lr
            E_L2 += p[r] * (Lr @ Lr)

        eps = cp.Variable(nonneg=True)
        beta = cp.Variable(nonneg=True)
        s = cp.Variable(nonneg=True)

        constraints = [
            cp.square(eps) <= beta,
            self.I - 2 * eps * E_L + beta * E_L2 - self.J << s * self.I,
        ]

        prob = cp.Problem(cp.Minimize(s), constraints)
        prob.solve(solver=self.solver, verbose=self.verbose_solver)

        if eps.value is None:
            return self.safe_eps()

        return float(max(eps.value, 1e-8))

    def safe_eps(self):
        dmax = max(np.max(np.diag(d["L"])) for d in self.candidate_data)
        if dmax <= 0:
            return 1.0
        return 1.0 / (dmax + 1e-8)

    # ============================================================
    # Step 4: Algorithm 1 alternating optimization
    # ============================================================
    def optimize(self):
        for m in range(self.alt_iters):
            for r in range(self.R):
                self.W_list[r] = self.solve_single_W_sdp(r, self.W_list, self.p)
                self.p = self.solve_probability_sdp(self.W_list)

    def solve_probability_sdp(self, W_list):
        p = cp.Variable(self.R)
        s = cp.Variable(nonneg=True)

        costs = np.array([d["cost"] for d in self.candidate_data], dtype=float)
        WtW = [W.T @ W for W in W_list]
        M = sum(p[r] * WtW[r] for r in range(self.R)) - self.J

        constraints = [
            M << s * self.I,
            cp.sum(p) == 1,
            costs @ p <= self.B,
            p >= 0,
            p <= 1,
        ]

        prob = cp.Problem(cp.Minimize(s), constraints)
        prob.solve(solver=self.solver, verbose=self.verbose_solver)

        if p.value is None:
            return np.ones(self.R) / self.R

        pval = np.maximum(np.array(p.value).flatten(), 0.0)
        ssum = pval.sum()
        if ssum <= 0:
            return np.ones(self.R) / self.R
        return pval / ssum

    def solve_single_W_sdp(self, r, W_list, p):
        pr = float(max(p[r], 0.0))
        if pr < 1e-12:
            return W_list[r]

        Zr = -self.J.copy()
        for l in range(self.R):
            if l == r:
                continue
            Zr += p[l] * (W_list[l].T @ W_list[l])

        support = self.candidate_data[r]["support"]

        W = cp.Variable((self.N, self.N))
        s = cp.Variable(nonneg=True)
        sqrt_pr = math.sqrt(pr)

        block = cp.bmat([
            [s * self.I - Zr, sqrt_pr * W],
            [sqrt_pr * W,     self.I]
        ])

        constraints = [
            block >> 0,
            W == W.T,
            W @ np.ones(self.N) == np.ones(self.N),
            W >=0,

        ]

        for i in range(self.N):
            for j in range(i + 1, self.N):
                if not support[i, j]:
                    constraints.append(W[i, j] == 0)
                    constraints.append(W[j, i] == 0)

        prob = cp.Problem(cp.Minimize(s), constraints)
        prob.solve(solver=self.solver, verbose=self.verbose_solver)

        if W.value is None:
            return W_list[r]

        Wv = np.array(W.value, dtype=float)
        Wv = 0.5 * (Wv + Wv.T)

        row_err = Wv.sum(axis=1) - 1.0
        if np.max(np.abs(row_err)) > 1e-6:
            Wv[np.arange(self.N), np.arange(self.N)] -= row_err

        return Wv

    # ============================================================
    # Runtime utilities
    # ============================================================
    def getMixingMatrix(self, return_index=False):
        idx = int(np.random.choice(self.R, p=self.p))
        if return_index:
            return self.W_list[idx], idx
        return self.W_list[idx]

    def getSchedulingDecision(self, candidate_index):
        combo = self.candidate_data[candidate_index]["combo"]
        return [self.subsets[k] for k in combo]

    def compute_rho(self):
        E_WtW = np.zeros((self.N, self.N))
        for r in range(self.R):
            E_WtW += self.p[r] * (self.W_list[r].T @ self.W_list[r])
        return float(np.linalg.norm(E_WtW - self.J, 2))

    def summary(self):
        return {
            "N": self.N,
            "q_subsets": self.q,
            "R_candidates": self.R,
            "budget_B": self.B,
            "rho": self.compute_rho(),
            "subsets": self.subsets,
        }
