
import argparse
import util
import networkx as nx
import math
import time
import torch
import random
import numpy as np

from graph_manager import  DirectedGraphProcessor, MatchaGraphProcessor, UniformGraphProcessor, BASSGraphProcessor, BASSOptimizedInitA
from optimizing_SGP import BrigeBlockOrientationGraphBuilder, FreeEdgeAugmenter



def expected_max_geom(m, p):

    if m == 0:
        return 0.0

    result = 0.0

    for r in range(1, m + 1):
        result += (math.comb(m, r)* (-1) ** 
                   (r + 1)/ (1.0 - (1.0 - p) ** r))

    return result


def bass_retransmission_tau(GP, p):

    subset_active = (
        np.random.rand(len(GP.subsets)) < GP.p_subset
    )

    # All active nodes
    active_nodes = set()

    for flag, subset in zip(subset_active, GP.subsets):
        if flag:
            active_nodes.update(subset)

    tau = 0
    new_tau = 0.0

    for flag, subset in zip(subset_active, GP.subsets):
        if not flag:
            continue
        m_k = 0

        for i in subset:
            for j in GP.G.neighbors(i):
                if j in active_nodes:
                    m_k += 1

        if m_k == 0:
            continue

        tau += 1
        new_tau += expected_max_geom(m_k, p)

    return tau, new_tau


def bass_op_tau(GP, p, num_test=1000):
    tau_total = 0.0
    new_tau_total = 0.0

    for _ in range(num_test):
        # Sample one BASS-opt candidate graph
        _, idx = GP.getMixingMatrix(return_index=True)

        # The B collision-free node subsets used by this candidate
        active_subsets = GP.getSchedulingDecision(idx)

        # Perfect-transmission schedule length
        tau = len(active_subsets)

        # Collect all active node indices in this realization
        active_nodes = set()
        for subset in active_subsets:
            active_nodes.update(subset)

        new_tau = 0.0

        # Each BASS subset corresponds to one slot
        for subset in active_subsets:
            m_k = 0

            # Count transmissions generated in this slot
            for i in subset:
                node_i = GP.nodelist[i]

                for node_j in GP.G.neighbors(node_i):
                    j = GP.node_to_idx[node_j]

                    if j in active_nodes:
                        m_k += 1

            if m_k > 0:
                new_tau += expected_max_geom(m_k, p)

        tau_total += tau
        new_tau_total += new_tau

    avg_tau = tau_total / num_test
    avg_new_tau = new_tau_total / num_test

    return avg_tau, avg_new_tau


def retransmission_tau(G, Ga, p):
    """
    Compute tau and new tau under transmission loss setting
    """

    coloring, tau = util.greedy_schedule_graph(G, Ga, strategy="largest_first")

    slot_sizes = {}

    for link, slot in coloring.items():
        if slot not in slot_sizes:
            slot_sizes[slot] = 0

        slot_sizes[slot] += 1

    new_tau = 0.0

    for slot, m_k in slot_sizes.items():
        new_tau += expected_max_geom(m_k, p)

    return tau, new_tau



def run():
    p = 0.9
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    torch.manual_seed(args.randomSeed)
    torch.cuda.manual_seed_all(args.randomSeed)
    np.random.seed(args.randomSeed )
    random.seed(args.randomSeed+ 75)
    tol=1e-10
    num_test = 10
    size = 33
    Graph  = util.select_graph(args.graphname, size)
    start = time.perf_counter()
    if args.approach == "matcha":
        num_test = 1000
        GP = MatchaGraphProcessor(Graph, args.budget, 3, size, num_test, False)
    elif args.approach=="BASS_op":
        GP = BASSOptimizedInitA(Graph, args)
        num_test = 1000
        avg_tau, avg_new_tau = bass_op_tau(GP,p,num_test)

        print("Average tau:", avg_tau)
        print("Average new tau:", avg_new_tau)
        return
    elif args.approach == "SGP":
        GP = DirectedGraphProcessor(Graph, args)
    elif args.approach == "uniform":
        GP = UniformGraphProcessor(Graph, args, 1.2)
    elif args.approach=="BASS":
        GP = BASSGraphProcessor(Graph, args)
        num_test = 1000

        tau_total = 0.0
        new_tau_total = 0.0

        for _ in range(num_test):
            tau, new_tau = bass_retransmission_tau(GP, p)

            tau_total += tau
            new_tau_total += new_tau

        print("Average tau:", tau_total / num_test)

        print("Average new tau:", new_tau_total / num_test)
        return
    elif args.approach == "algorithm":
        Ga=  BrigeBlockOrientationGraphBuilder(Graph,args.k).new_graph   
        print(max(dict(Ga.degree()).values()))
        print(Ga.number_of_edges())
        augmenter = FreeEdgeAugmenter(Graph, Ga, strategy="largest_first", pick="objective")
        Ga_new, slots_new, added, tau = augmenter.augment(return_details=True)
        GP = DirectedGraphProcessor(Ga_new, args)
        new_tau = 0.0

        for S_k in slots_new:
            m_k = len(S_k)
            new_tau += expected_max_geom(m_k, p)

        print("tau:", tau)
        print("new_tau:", new_tau)
        return
        
    init_time = time.perf_counter() - start
    tau_total = 0
    new_tau_total = 0
    for _ in range(num_test):

        W = GP.getMixingMatrix()
        Ga = util.graph_from_mixing_matrix(W, tol)

        tau, new_tau = retransmission_tau(Graph, Ga, p)

        tau_total += tau
        new_tau_total += new_tau

    print("average tau:",tau_total / num_test)
    print("average new tau:",new_tau_total / num_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--subgraph', type=str, help="links, matchings, or candidiates")
    parser.add_argument('--budget', type=float, help='comm budget')
    parser.add_argument('--graphname', type=str, help='the idx of base graph')
    parser.add_argument('--randomSeed', type=int, help='random seed')
    parser.add_argument('--approach', type=str, help="")
    parser.add_argument('--k', type=int, default=0.0, help='k')
    args = parser.parse_args()

    run()
