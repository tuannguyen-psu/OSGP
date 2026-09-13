import numpy as np
import time
import torch
from mpi4py import MPI
import util
from comm_helpers import flatten_tensors, unflatten_tensors
import networkx as nx


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Communicator(object):
    """ Classs designed for communicating local models at workers """
    def __init__(self, rank, size):
        self.comm = MPI.COMM_WORLD
        self.rank = rank
        self.size = size

    def communicate(self, model):
        # stack all model parameters into one tensor list
        self.tensor_list = list()
        for param in model.parameters():
            self.tensor_list.append(param.data)


        self.prepare_comm_buffer()

        # communication 
        comm_time = self.averaging()

        # Update local models
        self.reset_model()

        return comm_time

    def prepare_comm_buffer(self):
        raise NotImplemented

    def averaging(self):
        raise NotImplemented

    def reset_model(self):
        raise NotImplemented


class centralizedCommunicator(Communicator):
    """ Perform AllReduce at each iteration """
    def __init__(self, rank, size):
        super(centralizedCommunicator, self).__init__(rank, size)


    def prepare_comm_buffer(self):
        # faltten tensors
        param_data_list = list()
        for param in self.tensor_list:
            param_data_list.append(param.data)
        self.send_buffer = flatten_tensors(param_data_list).cpu()
        self.recv_buffer = torch.zeros_like(self.send_buffer)

    def averaging(self):
        self.comm.barrier()
        tic = time.time()

        # AllReduce
        self.recv_buffer = self.comm.allreduce(self.send_buffer, op=MPI.SUM)
        self.recv_buffer.div_(self.size)

        self.comm.barrier()
        toc = time.time()

        return toc - tic

    def reset_model(self):
        # Reset local models to be the averaged model
        #for f, t in zip(unflatten_tensors(self.recv_buffer.cuda(), self.tensor_list), self.tensor_list):
        for f, t in zip(unflatten_tensors(self.recv_buffer, self.tensor_list), self.tensor_list):
            t.set_(f)


    
class unicastCommunicator(Communicator):

    def __init__(self, rank, size, topology, H1, H2):
        super().__init__(rank, size)
        self.topology = topology
        self.H1 = H1
        self.H2 = H2
        self.iter_count = 0
        self.mixingMatrix = topology.mixingMatrix

    def prepare_comm_buffer(self):

        self.send_buffer = flatten_tensors(self.tensor_list).cpu()
        self.recv_buffer = torch.zeros_like(self.send_buffer)

    def averaging(self):
        self.comm.barrier()
        tic    = time.time()
        degree = 0


        for j in range(self.size):
            if j == self.rank:
                continue

            w = self.mixingMatrix[self.rank][j]
            if w <= 1e-4:
                continue


            peer_buf = self.comm.sendrecv(
                self.send_buffer, source=j, dest=j
            )

            self.recv_buffer.add_(peer_buf, alpha=w)
            degree += 1

        w_self = self.mixingMatrix[self.rank][self.rank]
        self.recv_buffer.add_(self.send_buffer, alpha=w_self)

        self.comm.barrier()
        toc = time.time()
        return toc - tic, degree

    def reset_model(self):

        flat_gpu = self.recv_buffer.cuda(non_blocking=True)

        chunks = unflatten_tensors(flat_gpu, self.tensor_list)

        with torch.no_grad():
            for chunk, param in zip(chunks, self.tensor_list):
                param.copy_(chunk)

    def communicate(self, model):

        self.iter_count += 1

        if self.iter_count % self.H1 != 0:
            return 0, 0

        total_time, total_degree = 0, 0

        for _ in range(self.H2):
            tol= 1e-4
            self.mixingMatrix = self.topology.getMixingMatrix()
            self.tensor_list = [p.data for p in model.parameters()]
            self.prepare_comm_buffer()

            comm_time, degree = self.averaging()
            total_time   += comm_time
            total_degree += degree

            self.reset_model()

        return total_time, total_degree
    

class broadcastCommunicator(Communicator):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self, rank, size, topology, H1, H2):
        super().__init__(rank, size)
        self.topology = topology
        self.H1 = H1
        self.H2 = H2
        self.iter_count = 0
        self.mixingMatrix = topology.mixingMatrix

    def prepare_comm_buffer(self):

        self.send_buffer = flatten_tensors(self.tensor_list).cpu()
        self.recv_buffer = torch.zeros_like(self.send_buffer)

    def averaging(self):
        self.comm.barrier()
        tic    = time.time()
        degree = 0


        for j in range(self.size):
            if j == self.rank:
                continue

            w = self.mixingMatrix[self.rank][j]
            if w <= 1e-4:
                continue


            peer_buf = self.comm.sendrecv(
                self.send_buffer, source=j, dest=j
            )

            self.recv_buffer.add_(peer_buf, alpha=w)
            degree += 1

        w_self = self.mixingMatrix[self.rank][self.rank]
        self.recv_buffer.add_(self.send_buffer, alpha=w_self)

        self.comm.barrier()
        toc = time.time()
        return toc - tic, degree

    def reset_model(self):

        flat_gpu = self.recv_buffer.to(device, non_blocking=True)

        chunks = unflatten_tensors(flat_gpu, self.tensor_list)

        with torch.no_grad():
            for chunk, param in zip(chunks, self.tensor_list):
                param.copy_(chunk)

    def communicate(self, model):
        def is_symmetric(E, tol=1e-8):
            return np.allclose(E, E.T, atol=tol)
        self.iter_count += 1

        if self.iter_count % self.H1 != 0:
            return 0, 0, 0

        total_time, total_degree, total_broadcast = 0, 0, 0

        for _ in range(self.H2):
            tol= 1e-4
            self.mixingMatrix = self.topology.getMixingMatrix()
            G = nx.from_numpy_array((np.abs(self.mixingMatrix) > tol).astype(int))
            G.remove_edges_from(nx.selfloop_edges(G))
            Ga = nx.DiGraph(G)
            G_c = util.build_conflict_graph(G, Ga)
            coloring, tau = util.greedy_schedule(G_c, strategy="largest_first")
            self.tensor_list = [p.data for p in model.parameters()]
            self.prepare_comm_buffer()

            comm_time, degree = self.averaging()
            total_time   += comm_time
            total_degree += degree
            total_broadcast += 1

            self.reset_model()

        return total_time, tau, total_broadcast





class maxBroadcastCommunicator(Communicator):

    def __init__(self, rank, size, topology, H1, H2):
        super().__init__(rank, size)
        self.topology = topology
        self.H1 = H1
        self.H2 = H2
        self.iter_count = 0
        self.mixingMatrix = topology.mixingMatrix
        self.b = None

    def prepare_comm_buffer(self):

        self.send_buffer = flatten_tensors(self.tensor_list).cpu()
        self.recv_buffer = torch.zeros_like(self.send_buffer)

    def averaging(self):
        self.comm.barrier()
        tic    = time.time()
        degree = 0
        
        if self.b[self.rank] == 1:
            degree += 1
            for dest in range(self.size):
                if dest == self.rank:
                    continue
                if self.mixingMatrix[dest, self.rank] > 1e-10:
                    self.comm.Send(self.send_buffer, dest=dest, tag=0)

        else:
            tmp = torch.empty_like(self.send_buffer)
            for src in range(self.size):
                if src == self.rank:
                    continue
                if self.mixingMatrix[self.rank, src] > 1e-10:
                    self.comm.Recv(tmp, source=src, tag=0)
                    self.recv_buffer.add_(tmp, alpha=self.mixingMatrix[self.rank, src])


        w_self = self.mixingMatrix[self.rank, self.rank]
        self.recv_buffer.add_(self.send_buffer, alpha=w_self)

        self.comm.barrier()
        toc = time.time()
        return toc - tic, degree

    def reset_model(self):
        flat_gpu = self.recv_buffer.cuda(non_blocking=True)
        chunks = unflatten_tensors(flat_gpu, self.tensor_list)

        with torch.no_grad():
            for chunk, param in zip(chunks, self.tensor_list):
                param.copy_(chunk)

    def communicate(self, model):

        self.iter_count += 1

        if self.iter_count % self.H1 != 0:
            return 0, 0, 0

        total_time, total_degree, total_broadcast = 0, 0, 0

        for _ in range(self.H2):
            self.mixingMatrix, self.b = self.topology.getMixingMatrix()
            # if self.rank ==0 :
            #     print(self.mixingMatrix, flush=True)
            #     print(self.b, flush=True)
            self.tensor_list = [p.data for p in model.parameters()]
            self.prepare_comm_buffer()

            comm_time, degree = self.averaging()
            total_time   += comm_time
            total_degree += degree
            total_broadcast += 1

            self.reset_model()

        return total_time, total_degree, total_broadcast


class fixedCommuncator(Communicator):
    def __init__(self, rank, size, topology, H1, H2):
        super().__init__(rank, size)
        self.topology      = topology
        self.H1            = H1
        self.H2            = H2
        self.mixingMatrix  = topology.mixingMatrix

    def prepare_comm_buffer(self):
        # Flatten GPU tensors → a single CPU buffer
        self.send_buffer = flatten_tensors(self.tensor_list).cpu()
        self.recv_buffer = torch.zeros_like(self.send_buffer)

    def averaging(self):
        self.comm.barrier()
        tic    = time.time()
        degree = 0

        # Loop over _all_ other ranks
        for j in range(self.size):
            if j == self.rank:
                continue

            w = self.mixingMatrix[self.rank][j]
            if w <= 1e-6:
                continue

            # Exchange flattened parameters
            peer_buf = self.comm.sendrecv(
                self.send_buffer, source=j, dest=j
            )
            # Accumulate weighted
            self.recv_buffer.add_(peer_buf, alpha=w)
            degree += 1

        # Finally add self‐weight
        w_self = self.mixingMatrix[self.rank][self.rank]
        self.recv_buffer.add_(self.send_buffer, alpha=w_self)

        self.comm.barrier()
        toc = time.time()
        return toc - tic, degree

    def reset_model(self):

        flat_gpu = self.recv_buffer.cuda(non_blocking=True)

        chunks = unflatten_tensors(flat_gpu, self.tensor_list)

        with torch.no_grad():
            for chunk, param in zip(chunks, self.tensor_list):
                param.copy_(chunk)

    def communicate(self, model):

        # Grab your model parameters
        self.tensor_list = [p.data for p in model.parameters()]

        # Flatten → CPU
        self.prepare_comm_buffer()

        # Do the weighted broadcast
        comm_time, degree = self.averaging()

        # Write back into model
        self.reset_model()

        return comm_time, degree


class SGPBroadcastCommunicator(Communicator):   
    def __init__(self, rank, size, topology, H1=1): 
        super().__init__(rank, size)
        self.topology = topology
        self.H1 = H1
        self.iter_count = 0
        self.eps = 1e-10
        self.x_flat = None
        self.w_scalar = None
        self.mixingMatrix = topology.mixingMatrix

    def prepare_comm_buffer(self):
        
        if self.x_flat is None or self.w_scalar is None:
            raise ValueError("x_flat and w_scalar must be set before prepare_comm_buffer()")
        if self.w_scalar.ndim == 0:
            self.w_scalar = self.w_scalar.view(1)
        if self.w_scalar.numel() != 1:
            raise ValueError("w_scalar must have exactly 1 element")
        self.send_buffer = torch.cat([self.x_flat, self.w_scalar], dim=0).detach().cpu().contiguous()
        self.recv_buffer = torch.zeros_like(self.send_buffer)

    def averaging(self):
        i = self.rank
        self.comm.barrier()
        tic = time.time()
        degree_in, degree_out = 0, 0

        for j in range(self.size):
            if j == self.rank:
                continue

            # Column-stochastic: W[i][j] = weight sent from j -> i
            w_in  = self.mixingMatrix[self.rank][j]   # j -> me
            w_out = self.mixingMatrix[j][self.rank]   # me -> j

            if (w_in <= self.eps) and (w_out <= self.eps):
                continue

            peer_buf = self.comm.sendrecv(self.send_buffer, source=j, dest=j)

            if w_in > self.eps:
                self.recv_buffer.add_(peer_buf, alpha=w_in)
                degree_in += 1

            if w_out > self.eps:
                degree_out += 1

        w_self = self.topology.mixingMatrix[self.rank][self.rank]
        self.recv_buffer.add_(self.send_buffer, alpha=w_self)

        self.comm.barrier()
        toc = time.time()
        return toc - tic, degree_in, degree_out
    
    def reset_model(self):
        flat_gpu = self.recv_buffer.cuda(non_blocking=True)
        x_flat_recv = flat_gpu[:-1].contiguous()
        w_scalar_recv = flat_gpu[-1:].contiguous()

        with torch.no_grad():
            self.x_flat.copy_(x_flat_recv)
            self.w_scalar.copy_(w_scalar_recv)

        return self.x_flat, self.w_scalar
    def communicate(self, x_flat, w_scalar):

        if self.iter_count % self.H1 != 0:
                    return x_flat, w_scalar, 0, 0, 0

        
        self.mixingMatrix = self.topology.getMixingMatrix()

    
        self.iter_count += 1
        

        if w_scalar.ndim == 0:
            w_scalar = w_scalar.view(1)
        elif w_scalar.numel() != 1:
            raise ValueError("w_scalar must have exactly 1 element")


        self.x_flat = x_flat
        self.w_scalar = w_scalar


        self.prepare_comm_buffer()    


        comm_time, degree_in, degree_out = self.averaging()

        # unpack recv_buffer -> update (x, w) on GPU
        x_flat, w_scalar = self.reset_model()

        return x_flat, w_scalar, comm_time, degree_in, degree_out