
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
import sparsifier
import util
from graph_manager import  UniformGraphProcessor, DirectedGraphProcessor
from optimizing_SGP import BrigeBlockOrientationGraphBuilder, FreeEdgeAugmenter 
from communicator import broadcastCommunicator, SGPBroadcastCommunicator
def sync_allreduce(model, rank, size):
    senddata = {}
    recvdata = {}
    for param in model.parameters():
        tmp = param.data.cpu()
        senddata[param] = tmp.numpy()
        recvdata[param] = np.empty(senddata[param].shape, dtype = senddata[param].dtype)
    torch.cuda.synchronize()
    comm.barrier()
    for param in model.parameters():
        comm.Allreduce(senddata[param], recvdata[param], op=MPI.SUM)
    torch.cuda.synchronize()    
    comm.barrier()
    
        
    for param in model.parameters():
        param.data = torch.Tensor(recvdata[param]).cuda()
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
    recorder = util.Recorder(args,rank)
    losses = util.AverageMeter()
    gradientlosses = util.AverageMeter()
    top1 = util.AverageMeter()
    itr = 0
    iterations = 0


    if not args.single: 
        Graph = util.select_graph(args.graphname, size, di=args.di)

        if args.approach == "uniform":
            GP = UniformGraphProcessor(Graph, args, args.m)
            communicator = broadcastCommunicator(rank, size, GP, args.H1, args.H2)
        elif args.approach == "SGP":
            GP = DirectedGraphProcessor(Graph, args)
            communicator = SGPBroadcastCommunicator(rank, size, GP, args.H1)
        elif args.approach == "algorithm":
            Ga=  BrigeBlockOrientationGraphBuilder(Graph,args.k).new_graph   
            augmenter = FreeEdgeAugmenter(Graph, Ga, strategy="largest_first", pick="objective")
            Ga_new, slots_new, added, tau = augmenter.augment(return_details=True)
            GP = DirectedGraphProcessor(Ga_new, args)
            communicator = SGPBroadcastCommunicator(rank, size, GP, args.H1)
        else: 
            raise ValueError("Approach is not available")
        


    if args.dataset in ("cifar10","cifar100","mnist","fashion-mnist"):
        numClasses = 10 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model     = util.select_model(numClasses, args).to(device)
    criterion = nn.CrossEntropyLoss().to(device)

    if args.initEpoch == 0:
        sync_allreduce(model, rank, size)
        with torch.no_grad():
            z_flat = torch.cat([p.data.view(-1) for p in model.parameters()]).to(device)
        x_flat = z_flat.clone()
        w = torch.ones(1, device=device, dtype=x_flat.dtype)
        v_flat = torch.zeros_like(x_flat)

    else: 
        old_dir=os.path.join(args.oldPath, "_model")
        path = "{}/gname{}-asyn{}-lr{}-H{}-{}-budget{}-r{}-cost{}-subg{}-noniid{}-noniidlevel{}-epoch{}".format(
                    old_dir, args.graphname, args.asyn, args.lr,
                    args.H1, args.H2, args.budget, rank, args.cost, args.subgraph, args.noniid,
                    args.noniidlevel, args.initEpoch)
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        x_flat = ckpt["x_flat"].to(device)
        w = ckpt["w"].to(device)
        if args.momentum and ckpt["v_flat"] is not None:
            v_flat = ckpt["v_flat"].to(device)
        itr = ckpt.get("itr", 0)
        # Restore RNG states
        torch.set_rng_state(ckpt["rng_torch"])
        torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
        np.random.set_state(ckpt["rng_numpy"])
        random.setstate(ckpt["rng_python"])

        recorder.load_state_dict(ckpt["recorder_state"])
        
        args.initEpoch+=1

        print(f"Checkpoint loaded. Resuming from iteration {itr}")
        
    save_dir = os.path.join(args.savePath, "_model")
    if rank == 0 and not os.path.isdir(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    print ("start training " , flush=True)

    


    partition, test_loader = util.partition_dataset(rank, size, args)
    # start training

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
        epoch_start_time=time.perf_counter()

        for batch_idx, (data, target) in enumerate(train_loader):
            comp_t0 = time.perf_counter()
            data, target = data.cuda(non_blocking = True), target.cuda(non_blocking = True)    
            



            output = model(data)
            loss = criterion(output, target)


            #record training loss and accuracy
            acc1 = util.comp_accuracy(output, target)
            losses.update(loss.item(), data.size(0))
            top1.update(acc1[0], data.size(0))

            # backward pass
            loss.backward()

            with torch.no_grad():
                if args.momentum >0:
                    g_flat = torch.cat([
                        (p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device))
                        for p in model.parameters()
                    ])
                    v_flat.mul_(args.momentum).add_(g_flat)
                    x_flat.add_(v_flat, alpha=-args.lr)
                else:
                    g_flat = torch.cat([
                        (p.grad.view(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device))
                        for p in model.parameters()
                    ])
                    x_flat.add_(g_flat, alpha=-args.lr)

            model.zero_grad(set_to_none=True)

            comp_t1 = time.perf_counter()

            batch_comp_times.append(comp_t1 - comp_t0)

            comm_t0 = time.perf_counter()

            if not args.single:
                # communication
                    actNeighbors = 0
                    x_flat, w, comm_time, degree_in, degree_out = communicator.communicate(x_flat, w)


                    actNeighbors = degree_out
                    total_broadcast = 1

                    if actNeighbors > 0:
                        sumActTimes += total_broadcast
                    sumActNeighbors += actNeighbors

            comm_t1 = time.perf_counter()
        
            batch_comm_times.append( comm_t1 - comm_t0) 
            itr += 1
            
            with torch.no_grad():
                z_flat = x_flat / w 
                util.write_z_to_model(model, z_flat)

        epoch_end_time=time.perf_counter()



        if (epoch%50==0):
        
            torch.save({
                "epoch": epoch,
                "itr":   itr,  
                'model_state_dict': model.state_dict(),
                "x_flat": x_flat.detach().cpu(),      
                "w": w.detach().cpu(),                  
                "v_flat": v_flat.detach().cpu() if args.momentum else None,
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
            # print(itr)
        
        testing_losses,test_acc = util.test(model, test_loader, criterion)
        recorder.add_new(testing_losses,sum(batch_comp_times),sum(batch_comm_times) ,epoch_end_time - epoch_start_time ,top1.avg,losses.avg, test_acc, sumActNeighbors, sumActTimes)
        recorder.save_to_file()

        # reset recorders
        testing_losses,sumActNeighbors, sumActTimes = 0, 0, 0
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
    parser.add_argument('--momentum', default=0.0 , type=float, help='momentum')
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
    parser.add_argument("--initEpoch", default=0, type=int, help="")
    parser.add_argument("--oldPath", default="", type=str, help="")
    parser.add_argument("--NotEvenPart", action='store_true', help="")
    parser.add_argument('--di', action='store_true', help='directed or undirected graph')
    parser.add_argument('--unicast', action='store_true', help='unicast or broadcast')
    parser.add_argument('--k', type=int, default=0.0, help='k')
    args = parser.parse_args()


    if not args.description:
        print('No experiment description, exit!')
        exit()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    print(rank, size)
    os.environ["CUDA_VISIBLE_DEVICES"] =  "1"
    fromStart = datetime.now()
    print("Start Time =", fromStart.strftime("%H:%M:%S"))
    run(rank, size, args, comm)
    toEnd = datetime.now()
    print("End Time =", toEnd.strftime("%H:%M:%S"))
    exit()

