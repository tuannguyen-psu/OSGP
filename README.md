
# Optimizing Stochastic Gradient Push under Broadcast Communications (OSGP)

[![Paper](https://img.shields.io/badge/arXiv-2604.15549-b31b1b.svg)](https://arxiv.org/abs/2604.15549)
[![Conference](https://img.shields.io/badge/ACM-MobiHoc%202026-blue)](https://doi.org/10.1145/3842721.3849661)
[![Award](https://img.shields.io/badge/Award-Best%20Paper-gold)](https://github.com/bonvtt123/OSGP)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)](https://pytorch.org/)

Official implementation of **Optimizing Stochastic Gradient Push under Broadcast Communications**.

**Authors:** Tuan Nguyen and Ting He  
**Affiliation:** The Pennsylvania State University  
**Publication:** ACM MobiHoc 2026, Tokyo, Japan

🏆 **Best Paper Award — ACM MobiHoc 2026**

[Paper (arXiv)](https://arxiv.org/abs/2604.15549) |
[ACM Digital Library](https://doi.org/10.1145/3842721.3849661)

## 1. Overview

OSGP is a communication-efficient optimization framework for decentralized learning over wireless broadcast networks.

Unlike conventional decentralized learning methods that rely on symmetric parameter sharing, OSGP exploits **asymmetric parameter sharing** enabled by Stochastic Gradient Push (SGP) to improve communication efficiency.

We develop a theoretically grounded, graph-theoretic topology optimization framework that jointly considers communication overhead and learning convergence. By establishing a new convergence theorem and identifying key graph-theoretic properties of the activated communication topology, we develop an efficient directed topology design algorithm with theoretical performance guarantees.

Our framework significantly reduces the communication time required to reach convergence without compromising model accuracy.

## 2. Main Contributions

- Exploit asymmetric parameter sharing for communication-efficient decentralized learning.
- Establish a new convergence theorem that characterizes the impact of mixing matrices on SGP convergence.
- Derive a tractable optimization objective based on graph-theoretic properties of the activated communication topology.
- Develop an efficient directed topology design algorithm with theoretical performance guarantees.
- Demonstrate faster convergence compared to state-of-the-art decentralized learning methods.

## 3. Repository Structure

```text
OSGP/
├── optimizing_SGP.py       # Proposed topology optimization algorithm
├── train_mpi_sgp.py        # SGP-based decentralized training
├── train_mpi.py            # Decentralized training framework
├── graph_manager.py        # Communication graph algorithm (baselines and OSGP)
├── graph_random.py         # detailed information of OSGP algorithm under RG graph  
├── graph_roofnet.py        # detailed information of OSGP algorithm under Roofnet graph  
├── communicator.py         # Communication and parameter mixing
├── comm_helpers.py         # Communication utilities 
├── sparsifier.py           # Communication graph sparsification
├── retransmission_loss.py  # Transmission loss-related experiment (for unidealized wireless network)
├── util.py                 # Training and evaluation utilities
├── model/                  # Neural network architectures
├── avg_withcoordinates/    # Roofnet Network topology data
└── README.md
```


## 4. Running Experiments

The framework uses MPI to simulate decentralized learning, where each MPI process represents an individual learning node.

The following communication approaches are available in
`train_mpi_sgp.py`:


To view all available training arguments:

```bash
python train_mpi_sgp.py --help
```

### Training with OSGP

The general command for running OSGP is:

```bash
mpirun -np <num_nodes> python train_mpi_sgp.py \
    --description "OSGP experiment" \
    --approach algorithm \
    --dataset cifar10 \
    --graphname <graph_name> \
    --datasetRoot <dataset_path> \
    --savePath <output_path> \
    --model resnet \
    --epoch 300 \
    --bs 64 \
    --lr 0.05 \
    --randomSeed 40 \
    --k <k>
```

Replace the placeholders with the desired experimental configuration.

### Training Parameters

| Argument | Description |
|----------|-------------|
| `--approach` | Communication optimization method |
| `--graphname` | Underlying network topology |
| `--dataset` | Training dataset |
| `--datasetRoot` | Dataset directory |
| `--model` | Neural network architecture |
| `--epoch` | Number of training epochs |
| `--bs` | Local mini-batch size |
| `--lr` | Learning rate |
| `--momentum` | Momentum coefficient |
| `--randomSeed` | Random seed |
| `--savePath` | Experiment output directory |
| `--noniid` | Enable non-IID data distribution |
| `--k` | Topology design parameter |

## 5. Framework Capabilities

Beyond the implementation of OSGP, this repository provides a flexible and extensible research framework for decentralized deep learning, distributed learning, and communication-efficient algorithm design.

The framework supports:

- **Decentralized optimization**: Multiple decentralized learning algorithms and communication topology optimization methods.

- **Network topologies**: Real-world and synthetic networks with configurable network sizes and directed or undirected communication graphs.

- **Communication mechanisms**: Symmetric and asymmetric parameter sharing, graph sparsification, mixing matrix construction, and interference-aware transmission scheduling.

- **Models and datasets**: Multiple neural network architectures and benchmark datasets, with an extensible interface for integrating new models and datasets.

- **Data heterogeneity**: IID and non-IID data partitioning with configurable levels of statistical heterogeneity.

- **Training configurations**: Configurable learning rates, momentum, local mini-batch sizes, training epochs, and communication parameters.

- **Distributed training**: MPI-based decentralized training with a configurable number of learning nodes.

- **Wireless network conditions**: Communication cost analysis under both ideal and unreliable wireless transmissions.

- **Performance evaluation**: Training and testing accuracy, loss, computation time, communication time, and communication overhead.

- **Experiment reproducibility**: Random seed management, model checkpointing, training resumption, and automated experiment logging.

The architecture could be adapted to integrate new learning algorithms, optimizers, model architectures, network topologies, and communication protocols, facilitating systematic evaluation of decentralized learning under diverse computational, statistical, and communication settings.

## 6. Citation

If you find our work or implementation useful in your research, please consider citing:

```bibtex
@inproceedings{nguyen2026osgp,
  title={Optimizing Stochastic Gradient Push under Broadcast Communications},
  author={Nguyen, Tuan and He, Ting},
  booktitle={Proceedings of the 27th International Symposium on Theory,
             Algorithmic Foundations, and Protocol Design for Mobile
             Networks and Mobile Computing},
  year={2026},
  doi={10.1145/3842721.3849661}
}
```

## 7. Contact

For questions, suggestions, or discussions regarding this work or its implementation, please contact:

- Tuan Nguyen: [tmn5319@psu.edu](mailto:tmn5319@psu.edu)

## Acknowledgments

We thank the reviewers and the ACM MobiHoc community for their valuable feedback and recognition of our work.
