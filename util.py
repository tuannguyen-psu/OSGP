
import os 
import numpy as np
import time
import torch
import torchvision
from torchvision import transforms
from math import ceil
from comm_helpers import flatten_tensors, unflatten_tensors
from random import Random
from collections import defaultdict
from itertools import combinations


from torch.utils.data import DataLoader
import torchvision.models as models

import networkx as nx

from model import resnet
from model import wrn
from model import CNN4


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Partition(object):
    """ Dataset-like object, but only access a subset of it. """

    def __init__(self, data, index):
        self.data = data
        self.index = index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        data_idx = self.index[index]
        return self.data[data_idx]
    
class CentralizedBatchSampler(object):
    def __init__(self, data, batch_size_per_label, seed=1234):
        self.data = data
        self.batch_size_per_label = batch_size_per_label
        self.label_to_indices = defaultdict(list)

        rng = Random(seed)

        a = [(label, idx) for idx, label in enumerate(data.targets)]
        for label, idx in a:
            self.label_to_indices[label].append(idx)
        #print("labelIdxDict:{}".format(labelIdxDict))
        print("# labels:{}".format(len(self.label_to_indices)))
        
        # Shuffle each group
        for label in self.label_to_indices:
            rng.shuffle(self.label_to_indices[label])

    def get_data(self):
        batch = []
        batch_total_size = len(self.data)

        while True:
            for label in sorted(self.label_to_indices.keys()):
                #check for length of data remaining before adding
                if len(self.label_to_indices[label]) >= self.batch_size_per_label:
                    indices = self.label_to_indices[label][:self.batch_size_per_label]
                    batch.extend(indices)
                    self.label_to_indices[label] = self.label_to_indices[label][self.batch_size_per_label:]
                else:
                    batch.extend(self.label_to_indices[label])
                    self.label_to_indices[label] = []
            if len(batch) >= batch_total_size:
                break
        return Partition(self.data, batch)

class DataPartitioner(object):
    """ Partitions a dataset into different chuncks. """
    def __init__(self, args, data, sizes=[0.7, 0.2, 0.1], isNonIID=False, seed=1234):
        #print("sizes:{}".format(sizes))
        #print("seed:{}".format(seed))
        print("isNonIID:{}".format(isNonIID))
        if isNonIID:
            print("non iid level:{}".format(args.noniidlevel), flush=True)
        #raise
        self.args = args
        self.data = data
        self.partitions = []
        rng = Random()
        rng.seed(seed)
        data_len = len(data)
        print("Total data len:{}".format(data_len))
        indexes = [x for x in range(0, data_len)]
        rng.shuffle(indexes)
        labelList = data.targets
        if isinstance(labelList, torch.Tensor):
            labelList = labelList.tolist()

        for frac in sizes:
            part_len = int(frac * data_len)
            self.partitions.append(indexes[0:part_len])
            indexes = indexes[part_len:]

        if isNonIID:
            self.partitions = self.__getNonIIDdata__(data, sizes, seed)
    def use(self, partition):
        return Partition(self.data, self.partitions[partition])


    def __getNonIIDdata__(self, data, sizes, seed):
        labelList = data.targets
        if isinstance(labelList, torch.Tensor):
            labelList = labelList.tolist() 
        rng = Random()
        rng.seed(seed)

        labelIdxDict = defaultdict(list)
        for idx, label in enumerate(labelList):
            labelIdxDict[label].append(idx)
        
        labelNum = len(labelIdxDict)
        num_agents = len(sizes)
        
        print(f"Number of labels: {labelNum}, Number of agents: {num_agents}")
        
        partitions = [list() for _ in range(num_agents)]
        major_label_ratio = self.args.noniidlevel  # 60% data from major labels
        
        # Divide each label into subsets if num_agents > labelNum
        subsets_per_label = ceil(num_agents / labelNum)
        label_subsets = {label: [] for label in labelIdxDict}
        
        for label, indices in labelIdxDict.items():
            rng.shuffle(indices)
            subset_size = len(indices) // subsets_per_label
            for i in range(subsets_per_label):
                start_idx = i * subset_size
                end_idx = (i + 1) * subset_size if i < subsets_per_label - 1 else len(indices)
                label_subsets[label].append(indices[start_idx:end_idx])
        
        # Assign major labels and data
        agent_to_major_labels = {}
        for agent in range(num_agents):
            major_label = agent % labelNum
            agent_to_major_labels[agent] = major_label
            subset_idx = agent // labelNum
            major_data = label_subsets[major_label][subset_idx]
            major_data_len = int(major_label_ratio * len(major_data))
            partitions[agent].extend(major_data[:major_data_len])
        
        # Collect remaining data
        remaining_data = []
        for label, subsets in label_subsets.items():
            for subset in subsets:
                remaining_data.extend(subset[int(major_label_ratio * len(subset)):])
        rng.shuffle(remaining_data)
        
        # Assign remaining data uniformly
        for agent in range(num_agents):
            needed = int(len(partitions[agent]) / major_label_ratio) - len(partitions[agent])
            partitions[agent].extend(remaining_data[:needed])
            remaining_data = remaining_data[needed:]
            rng.shuffle(partitions[agent])
        return partitions
        

def partition_dataset(rank, size, args):

    partition_sizes = [args.datafrac*(1.0 / size) for _ in range(size)]

    print("==> loading data")

    if args.dataset =="mnist":
        transform_train = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        trainset = torchvision.datasets.MNIST(
            root = args.datasetRoot,
            train = True,
            download = True,
            transform = transform_train
        )
        transform_test = transform_train
        testset = torchvision.datasets.MNIST(
                    root=args.datasetRoot,
                    train=False,
                    download=True,
                    transform=transform_test
                )
        
    elif args.dataset =="fashion-mnist":
        transform_train =transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        trainset = torchvision.datasets.FashionMNIST(
            root=args.datasetRoot,
            train=True,
            download=True,
            transform=transform_train
        )
        transform_test = transform_train
        testset = torchvision.datasets.FashionMNIST(
            root=args.datasetRoot,
            train=False,
            download=True,
            transform=transform_test
        )

    elif args.dataset == 'cifar10':
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        trainset = torchvision.datasets.CIFAR10(
            root=args.datasetRoot,
            train=True,
            download=True,
            transform=transform_train)
        transform_test = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
                ])
        testset = torchvision.datasets.CIFAR10(
            root=args.datasetRoot,
            train=False,
            download=True,
            transform=transform_test
        )
    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))


    test_loader = DataLoader(
        testset, 
        batch_size=args.bs,
        shuffle=False,
        num_workers=4 )

    if args.single:
        batch_sampler = CentralizedBatchSampler(trainset, batch_size_per_label=32)
        print("single")
        batch_all= batch_sampler.get_data()
        print(len(batch_all))
        return batch_all, test_loader

    
    partition_center = DataPartitioner(args, trainset, partition_sizes, isNonIID = args.noniid)
    partition = partition_center.use(rank)

    return partition, test_loader

def select_model(num_class, args):
    model = None
    if args.model == 'resnet':
        if args.dataset == "cifar10":
            num_class = 10
            print("check_resnet")
            model = resnet.ResNet(50, num_class)
        elif args.dataset == "cifar100":
            num_class = 100
            model = resnet.ResNet(50, num_class)
    elif args.model == 'wrn':
        if args.dataset == 'cifar10':
            num_class = 10
        elif args.dataset == "cifar100":
            num_class = 100
        model = wrn.Wide_ResNet(28,10,0,num_class)
    elif args.model == "CNN":
        if args.dataset=="mnist":
            print("check mnist")
            model = CNN4.MNIST_CNN()
        elif args.dataset=="fashion-mnist":
            print("check fmnist")
            model = CNN4.MNIST_CNN()
    return model
def select_digraph_from_windmill_cycle(k, m):

    G = nx.DiGraph()
    center = 0
    G.add_node(center)

    current = 1
    for _ in range(m):
        blade = [center] + list(range(current, current + (k - 1)))
        # directed cycle
        for i in range(len(blade) - 1):
            G.add_edge(blade[i], blade[i+1])
        G.add_edge(blade[-1], blade[0])

        current += (k - 1)

    return G
def windmill_internal_bidirected_with_center_link(k, m=3):

    if k < 2:
        raise ValueError("k must be >= 2.")

    G = nx.DiGraph()
    center = 0
    G.add_node(center)

    current = 1
    for _ in range(m):
        internal = list(range(current, current + (k - 1)))

        # bidirected clique among internal nodes
        for u, v in combinations(internal, 2):
            G.add_edge(u, v)
            G.add_edge(v, u)

        # last node connects to center bidirectionally
        if internal:
            anchor = internal[-1]
            G.add_edge(center, anchor)
            G.add_edge(anchor, center)

        current += (k - 1)

    return G
def windmill_cycle_with_internal_bidirected(k, m=3):

    if k < 3:
        raise ValueError("k must be >= 3 to form a cycle.")

    G = nx.DiGraph()
    center = 0
    G.add_node(center)

    current = 1
    for _ in range(m):
        blade = [center] + list(range(current, current + (k - 1)))

        # directed cycle edges on the blade
        for i in range(len(blade) - 1):
            G.add_edge(blade[i], blade[i + 1])
        G.add_edge(blade[-1], blade[0])

        # internal nodes (exclude center): add bidirected edges among them (clique)
        internal = blade[1:]
        for u, v in combinations(internal, 2):
            G.add_edge(u, v)
            G.add_edge(v, u)

        current += (k - 1)

    return G


def windmill_cycle_with_internal_bidirected_and_center_out(k, m=3):

    if k < 3:
        raise ValueError("k must be >= 3 to form a cycle.")

    G = nx.DiGraph()
    center = 0
    G.add_node(center)

    current = 1
    for _ in range(m):
        blade = [center] + list(range(current, current + (k - 1)))

        # directed cycle edges on the blade
        for i in range(len(blade) - 1):
            G.add_edge(blade[i], blade[i + 1])
        G.add_edge(blade[-1], blade[0])

        # internal nodes (exclude center): add bidirected edges among them (clique)
        internal = blade[1:]
        for u, v in combinations(internal, 2):
            G.add_edge(u, v)
            G.add_edge(v, u)

        current += (k - 1)

    # add one-way edges from center to all other nodes
    for v in list(G.nodes()):
        if v != center:
            G.add_edge(center, v)

    return G

def windmill_cycle_with_internal_bidirected_and_center_out(k, m=3):

    if k < 3:
        raise ValueError("k must be >= 3 to form a cycle.")

    G = nx.DiGraph()
    center = 0
    G.add_node(center)

    current = 1
    for _ in range(m):
        blade = [center] + list(range(current, current + (k - 1)))

        # directed cycle edges on the blade
        for i in range(len(blade) - 1):
            G.add_edge(blade[i], blade[i + 1])
        G.add_edge(blade[-1], blade[0])

        # internal nodes (exclude center): add bidirected edges among them (clique)
        internal = blade[1:]
        for u, v in combinations(internal, 2):
            G.add_edge(u, v)
            G.add_edge(v, u)

        current += (k - 1)

    # add one-way edges from center to all other nodes
    for v in list(G.nodes()):
        if v != center:
            G.add_edge(center, v)

    return G
def select_graph_from_windmill(k, m):
   
    G = nx.Graph()

    center = 0   
    G.add_node(center)

    current_node = 1

    for i in range(m):

        clique_nodes = [center] + list(range(current_node, current_node + (k-1)))

        # add all edges in this clique (complete subgraph)
        for u in clique_nodes:
            for v in clique_nodes:
                if u < v:
                    G.add_edge(u, v)

        current_node += (k - 1)

    return G

def select_graph_from_roofnet_sp(num_workers, speed):
    G = nx.Graph()
    file = open("./avg_withcoordinates/pdr_{}.txt".format(speed), 'r')
    lines = file.readlines()[1:]
    for line in lines:
        words = line.strip().split(" ")
        G.add_edges_from([(int(words[0]), int(words[1]))])
    num_nodes = len(G.nodes)
    rm = num_nodes - num_workers
    if rm < 0 :
        raise ValueError("Number of workers exceeds number of graph nodes")
    for i, degree in sorted(G.degree, key=lambda x: x[1]):
        if i%4 == 0:
            continue
        if rm == 0:
            break
        else:
            G.remove_node(i)
            rm -= 1
    mapping = {}

    for i in range(len(sorted(G))):
        mapping[sorted(G)[i]] = i
    G = nx.relabel_nodes(G, mapping)
    return G


def select_graph(graphname, size, di = False):
    if graphname == "complete":
        Graph = nx.complete_graph(size)
    elif graphname == "roofnet":
        Graph = select_graph_from_roofnet_sp(size, 1)
    elif graphname == "random":
        Graph = nx.random_geometric_graph(size, 0.5, seed=2)
    elif graphname == "cycle":
        Graph = nx.cycle_graph(size)
    elif graphname == "sparse":
        Graph = nx.cycle_graph(size)
        for node in range(size):
            for i in range(1, (4 // 2) + 1):
                Graph.add_edge(node, (node + i) % size)
                Graph.add_edge(node, (node - i) % size)

    elif graphname == "windmill" and di:
        k=(size+2)//3
        G = select_graph_from_windmill(k, 3)
        Graph = nx.DiGraph(G)
    elif graphname == "windmill1" and di:
        k=(size+2)//3
        Graph = windmill_cycle_with_internal_bidirected(k, 3)
    elif graphname == "windmill2" and di:
        k=(size+2)//3
        Graph = windmill_cycle_with_internal_bidirected_and_center_out(k, 3)
    elif graphname == "windmill":
        k=(size+2)//3
        Graph = select_graph_from_windmill(k, 3)
    else:
        raise ValueError("Unsupported graph name: {}".format(graphname))
        
    return Graph


def vertex_color_graph(G, strategy="largest_first"):
    coloring = nx.coloring.greedy_color(G, strategy=strategy)
    num_colors = len(set(coloring.values()))
    return coloring, num_colors

def square_graph(G):
    G2 = nx.Graph()
    G2.add_nodes_from(G.nodes())
    for u in G.nodes():
        lengths = nx.single_source_shortest_path_length(G, u, cutoff=2)
        for v, d in lengths.items():
            if u != v and d <= 2:
                G2.add_edge(u, v)
    return G2
def build_conflict_graph(G, Ga):

    Gc = nx.Graph()
    A = list(Ga.edges())
    Gc.add_nodes_from(A)

    nbrs = {v: set(G.neighbors(v)) for v in G.nodes()}

    m = len(A)
    for idx in range(m):
        i, j = A[idx]
        Nj = nbrs[j]
        for jdx in range(idx + 1, m):
            p, q = A[jdx]
            Nq = nbrs[q]

            half_duplex = (i == q) or (j == p)
            rx_interference = (i != p) and ((p in Nj) or (i in Nq))

            if half_duplex or rx_interference:
                Gc.add_edge((i, j), (p, q))

    return Gc

def greedy_schedule(Gc, strategy = "largest_first"):

    coloring = nx.coloring.greedy_color(Gc, strategy=strategy)
    num_slots = 0 if not coloring else (max(coloring.values()) + 1)
    return coloring, num_slots

def greedy_schedule_graph(G, Ga, strategy="largest_first"):
    G_c = build_conflict_graph(G, Ga)

    coloring, tau = greedy_schedule(G_c, strategy)
    return coloring, tau

def graph_from_mixing_matrix(W, tol=1e-10):
    A = (W > tol).astype(int)

    Ga = nx.from_numpy_array(
        A,
        create_using=nx.DiGraph
    )

    Ga.remove_edges_from(nx.selfloop_edges(Ga))

    return Ga






def comp_accuracy(output, target, topk=(1,)):
    """Returns a list of Python floats, not CUDA tensors."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            # percentage tensor on GPU
            correct_k = correct[:k].view(-1).float().sum(0, keepdim=True)
            acc = correct_k.mul_(100.0 / batch_size)
            # convert to Python float here:
            res.append(acc.item())
        return res


def getGradLoss(model):
    grad_list = [p.grad for p in model.parameters() if p.grad is not None]
    flattened_grad = flatten_tensors(grad_list).cpu()
    return torch.norm(flattened_grad, p=2)**2
@torch.no_grad()
def write_z_to_model(model, z_flat):
    params = [p.data for p in model.parameters()]
    chunks = unflatten_tensors(z_flat, params)
    for c, p in zip(chunks, model.parameters()):
        p.data.copy_(c)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

class Recorder(object):

    def __init__(self, args, rank):
        self.record_accuracy = list()
        self.record_timing = list()
        self.record_comp_timing = list()
        self.record_comm_timing = list()
        self.record_losses = list()
        self.record_trainacc = list()
        self.record_testing_losses = list()
        self.sumActNeighbors = list()
        self.gradientloss = list()
        self.sumActTimes = list()
        self.rho = list()
        self.actLinks = list()
        self.actNodes = list()
        self.actMatchings = list()
        self.actBandwidth = list()
        self.args = args
        self.rank = rank
        self.saveFolderName = args.savePath + args.name + '_' + args.model + '_GPU'
        #if rank == 0 and os.path.isdir(self.saveFolderName)==False and self.args.save:
        os.makedirs(self.saveFolderName, exist_ok=True)

    def add_new(self,testing_losses,comp_time,comm_time,epoch_time,top1,losses,test_acc, sumActNeighbors, sumActTimes):
        self.record_testing_losses.append(testing_losses)
        self.record_timing.append(epoch_time)
        self.record_comp_timing.append(comp_time)
        self.record_comm_timing.append(comm_time)
        self.record_trainacc.append(top1)
        self.record_losses.append(losses)
        self.record_accuracy.append(test_acc)
        self.sumActNeighbors.append(sumActNeighbors)
        self.sumActTimes.append(sumActTimes)


    def save_to_file(self):
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-testinglosses.log', self.record_testing_losses, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-time.log',  self.record_timing, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-comptime.log',  self.record_comp_timing, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-commtime.log',  self.record_comm_timing, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-acc.log',  self.record_accuracy, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-losses.log',  self.record_losses, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-tacc.log',  self.record_trainacc, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-sumActNeighbors.log',  self.sumActNeighbors, delimiter=',')
        np.savetxt(self.saveFolderName+'/dsgd-lr'+str(self.args.lr)+'-noniid'+str(self.args.noniid)+'-asyn'+str(self.args.asyn)+'-gname'+str(self.args.graphname)+'-H'+str(self.args.H1)+'-'+str(self.args.H2)+'-budget'+str(self.args.budget)+'-r'+str(self.rank)+'-cost'+str(self.args.cost)+'-subg'+str(self.args.subgraph)+'-sumActTimes.log',  self.sumActTimes, delimiter=',')

        with open(self.saveFolderName+'/ExpDescription', 'w') as f:
            f.write(str(self.args)+ '\n')
            f.write(self.args.description + '\n')


    def state_dict(self):
        return {
            "record_accuracy": self.record_accuracy,
            "record_timing": self.record_timing,
            "record_comp_timing": self.record_comp_timing,
            "record_comm_timing": self.record_comm_timing,
            "record_losses": self.record_losses,
            "record_trainacc": self.record_trainacc,
            "record_testing_losses": self.record_testing_losses,
            "sumActNeighbors": self.sumActNeighbors,
            "sumActTimes": self.sumActTimes,
        }

    def load_state_dict(self, state):
        for name, values in state.items():
            setattr(self, name, values)

def test(model, test_loader, criterion):
    model.eval()
    losses = AverageMeter()
    top1   = AverageMeter()
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.cuda(non_blocking=True), targets.cuda(non_blocking=True)
            outputs = model(inputs)
            loss    = criterion(outputs, targets)
            acc1    = comp_accuracy(outputs, targets)

            # update meters
            bs = inputs.size(0)
            losses.update(loss.item(), bs)
            top1.update(acc1[0], bs)

    # losses.avg is the average test loss per sample,
    # top1.avg is the average accuracy (%)
    return losses.avg, top1.avg