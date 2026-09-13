
import os
import sys
import time
import random
import argparse
import numpy as np
import networkx as nx

from mpi4py import MPI
from math import ceil
from datetime import datetime
from collections import Counter
import torch
import torch.nn as nn
import torch.optim as optim

from torch.backends import cudnn as cudnn

cudnn.benchmark = True
import torchvision
import util
from graph_manager import  MatchaGraphProcessor, UniformGraphProcessor, MetropolisHastingsGraphProcessor, BASSGraphProcessor, TopologySamplingPredictionProcessor,  BASSOptimizedInitA
from communicator import broadcastCommunicator, unicastCommunicator
def sync_allreduce(model, rank, size, device):
    senddata = {}
    recvdata = {}
    for param in model.parameters():
        tmp = param.data.cpu()
        senddata[param] = tmp.numpy()
        recvdata[param] = np.empty(senddata[param].shape, dtype = senddata[param].dtype)
    if device.type == "cuda":
        torch.cuda.synchronize()
    comm.barrier()
    for param in model.parameters():
        comm.Allreduce(senddata[param], recvdata[param], op=MPI.SUM)

    if device.type == "cuda":
        torch.cuda.synchronize()

    comm.barrier()
    
        
    for param in model.parameters():
        param.data = torch.Tensor(recvdata[param]).to(device)
        param.data = param.data/float(size)
    return 
def run(rank, size, args, comm):

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    torch.manual_seed(args.randomSeed)
    torch.cuda.manual_seed_all(args.randomSeed)
    np.random.seed(args.randomSeed )
    random.seed(args.randomSeed+ 75)


    sumActNeighbors, sumActTimes = 0, 0
    rho = []
    recorder = util.Recorder(args,rank)
    losses = util.AverageMeter()
    gradientlosses = util.AverageMeter()
    top1 = util.AverageMeter()
    itr = 0


    
    if not args.single: 
        Graph = util.select_graph( args.graphname, size, di=args.di)
        num_batches = ceil(50000 / float(args.bs * size))
        if not args.twoset:
            if args.approach == "uniform":
                GP = UniformGraphProcessor(Graph, args, 1.2)
                communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)
            elif args.approach=="metro":
                GP = MetropolisHastingsGraphProcessor(Graph, args, args.m)
                communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)
            elif args.approach=="BASS":
                GP = BASSGraphProcessor(Graph, args)
                communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)
            elif args.approach=="BASS_op":
                GP = BASSOptimizedInitA(Graph, args)
                communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)
            elif args.approach == "matcha":
                GP = MatchaGraphProcessor(Graph, args.budget, rank, size, args.epoch*num_batches, False)
                communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)

            elif args.approach=="topologySamplingPrediction":
                GP = TopologySamplingPredictionProcessor(Graph, args.budget, rank, size, args.epoch*num_batches, "allGreedyResistGS", args, num_batches)
                communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)
            else: 
                raise ValueError("Approach is not available")


    if args.dataset == "cifar100":
        numClasses = 100
    elif args.dataset in ("cifar10", "mnist", "fashion-mnist"):
        numClasses = 10
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)
    print(f"Using device: {device}")
    model     = util.select_model(numClasses, args).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD( model.parameters(), lr=args.lr)

    if args.initEpoch != 0:
        old_dir=os.path.join(args.oldPath, "_model")
        path = "{}/gname{}-asyn{}-lr{}-H{}-{}-budget{}-r{}-cost{}-subg{}-noniid{}-noniidlevel{}-epoch{}".format(
                    old_dir, args.graphname, args.asyn, args.lr,
                    args.H1, args.H2, args.budget, rank, args.cost, args.subgraph, args.noniid,
                    args.noniidlevel, args.initEpoch)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        itr = ckpt.get("itr", 0)

        # Restore RNG states
        torch.set_rng_state(ckpt["rng_torch"])
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        np.random.set_state(ckpt["rng_numpy"])
        random.setstate(ckpt["rng_python"])

        recorder.load_state_dict(ckpt["recorder_state"])

        args.initEpoch+=1

        print(f"Checkpoint loaded. Resuming from iteration {itr}")
    else:
        sync_allreduce(model, rank, size, device)
        
    save_dir = os.path.join(args.savePath, "_model")
    
    if rank == 0:
        os.makedirs(save_dir, exist_ok=True)
    print ("start training " , flush=True)

    partition, test_loader = util.partition_dataset(rank, size, args)
    num_batches = ceil(len(partition) / float(args.bs))

    for epoch in range(args.initEpoch, args.epoch):

        g = torch.Generator()
        g.manual_seed(args.randomSeed + epoch)

        # 3) Build the train_loader tied to that generator

        train_loader = torch.utils.data.DataLoader(
            partition,
            batch_size=args.bs,
            shuffle=True,
            generator=g,
            pin_memory=True,
            num_workers=0,
        )
        
        torch.manual_seed(args.randomSeed + epoch)
        torch.cuda.manual_seed_all(args.randomSeed + epoch)
        random.seed(args.randomSeed + epoch + 123)
        model.train()

        batch_comp_times = []
        batch_comm_times = []
        epoch_1=time.perf_counter()

        for batch_idx, (data, target) in enumerate(train_loader):
            
            comp_t0 = time.perf_counter()
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True) 


            output = model(data)
            loss = criterion(output, target)

            acc1 = util.comp_accuracy(output, target)
            losses.update(loss.item(), data.size(0))
            top1.update(acc1[0], data.size(0))

            # backward pass
            loss.backward()


            optimizer.step()
            optimizer.zero_grad()
            comp_t1 = time.perf_counter()
            comp_dt = comp_t1 - comp_t0
            batch_comp_times.append(comp_dt)

            comm_t0 = time.perf_counter()
            if not args.single:
                if args.m !=0:
                # communication happens here
                    actNeighbors = 0
                    _, actNeighbors, _ = communicator.communicate(model)

                    # record information about the topology
                    if actNeighbors > 0:
                        sumActTimes += 1
                    sumActNeighbors += actNeighbors
            comm_t1 = time.perf_counter()
            comm_dt = comm_t1 - comm_t0
            batch_comm_times.append(comm_dt) 
            itr += 1


        epoch_2=time.perf_counter()

        
        # evaluate test accuracy at the end of each epoch
        testing_losses,test_acc = util.test(model, test_loader, criterion)
        recorder.add_new(testing_losses,sum(batch_comp_times ),sum(batch_comm_times) ,epoch_2 - epoch_1 ,top1.avg,losses.avg,test_acc, sumActNeighbors, sumActTimes)

        recorder.save_to_file()

        if (epoch%50==0):
            torch.save({
                "epoch": epoch,
                "itr":   itr,  
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,

                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all(),
                "rng_numpy": np.random.get_state(),
                "rng_python": random.getstate(),

                "recorder_state": recorder.state_dict()

                }, "{}/gname{}-asyn{}-lr{}-H{}-{}-budget{}-r{}-cost{}-subg{}-noniid{}-noniidlevel{}-epoch{}".format
                (
                save_dir, args.graphname, args.asyn, args.lr,
                args.H1, args.H2, args.budget, rank, args.cost, args.subgraph, args.noniid,
                args.noniidlevel, epoch))
        
                    #print(itr)

        # reset recorders
        testing_losses,sumActNeighbors, sumActTimes= 0, 0, 0
        rho = []
        losses.reset()
        gradientlosses.reset()
        top1.reset()

    recorder.save_to_file()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
    parser.add_argument('--name','-n', default="default", type=str, help='experiment name')
    parser.add_argument('--description', type=str, help='experiment description')
    parser.add_argument('--model', default="resnet", type=str, help='model name: res/VGG/wrn')
    parser.add_argument('--lr', default=0.8, type=float, help='learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--epoch', '-e', default=10, type=int, help='total epoch')
    parser.add_argument('--bs', default=64, type=int, help='batch size on each worker')
    parser.add_argument('--warmup', action='store_true', help='use lr warmup or not')
    parser.add_argument('--nesterov', action='store_true', help='use nesterov momentum or not')
    parser.add_argument('--subgraph', type=str, help="links, matchings, or candidiates")
    parser.add_argument('--cost', type=str, help="time or energy")
    parser.add_argument('--budget', type=float, help='comm budget')
    parser.add_argument('--graphname', type=str, help='the idx of base graph')
    parser.add_argument('--H1', default=1, type=int, help='the period of update')
    parser.add_argument('--H2', default=1, type=int, help=' how many communicationsper iterations')
    parser.add_argument('--dataset', default='cifar10', type=str, help='the dataset')
    parser.add_argument('--datasetRoot', type=str, help='the path of dataset')
    parser.add_argument('--p', '-p', action='store_true', help='partition the dataset or not')
    parser.add_argument('--savePath' ,type=str, help='save path')
    parser.add_argument('--consensus_lr', default=0.1, type=float, help='consensus_lr')
    parser.add_argument('--randomSeed', type=int, help='random seed')
    parser.add_argument('--asyn', action='store_true', help='syn or asyn')
    parser.add_argument('--approach', type=str, help="")
    parser.add_argument('--noniid', action='store_true', help='iid or noniid')
    parser.add_argument('--fixedLr', action='store_true', help='fixed lr')
    parser.add_argument('--single', action='store_true', help='')
    parser.add_argument('--alg', type=str, help="")
    parser.add_argument('--noniidlevel', type=float, help='')
    parser.add_argument("--datafrac", default=1.0, type=float, help="")
    parser.add_argument("--epsilon", type=float, help="")
    parser.add_argument("--initEpoch", default=0, type=int, help="")
    parser.add_argument("--oldPath", default="", type=str, help="")
    parser.add_argument("--NotEvenPart", action='store_true', help="")
    parser.add_argument('--m', type=float, default=1, help='probability')
    parser.add_argument('--twoset', action='store_true', help='two set of machines')
    parser.add_argument('--new_budget', type=float, default=10.0, help='new budget')
    parser.add_argument("--threshold", default=100000, type=int, help='')
    parser.add_argument('--rounds', default=1, type=int, help='')
    parser.add_argument("--l", default=100000, type=int, help="")
    parser.add_argument("--di",action="store_true", help='directed or undirected graph')
    parser.add_argument("--broadcast", action='store_true', help="")
    args = parser.parse_args()


    if not args.description:
        print('No experiment description, exit!')
        exit()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    print(rank, size)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    fromStart = datetime.now()
    print("Start Time =", fromStart.strftime("%H:%M:%S"))
    run(rank, size, args, comm)
    toEnd = datetime.now()
    print("End Time =", toEnd.strftime("%H:%M:%S"))
    exit()

