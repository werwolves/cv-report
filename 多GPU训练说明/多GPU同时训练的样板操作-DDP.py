import os, sys
import pathlib

# export MASTER_ADDR=localhost
# export MASTER_PORT=12345
# os.environ["MASTER_ADDR"] = "localhost"
# os.environ["MASTER_PORT"] = "12345"

""" 
DDP的特点:
1. 数据并行性
    DDP自动处理数据的并行处理，即每个GPU处理数据的一个子集。这通过分割输入数据批次并在每个GPU上独立处理这些子批次来实现。
2. 梯度同步
    在每个训练步骤结束时，DDP负责跨所有GPU同步梯度。这是通过所有GPU上的反向传播完成后，收集所有梯度，并应用适当的平均或求和操作来完成的。这确保了模型参数的更新是基于整个数据集的，而不是仅仅基于单个GPU上的数据子集。
3. 

"""
# __dir__ = pathlib.Path(os.path.abspath(__file__))
# sys.path.append(str(__dir__))
# sys.path.append(str(__dir__.parent)+'models')
# print(str(__dir__))
# print(str(__dir__.parent)+'models')
sys.path.append('/usr/projects/explore/cv-report')
from models.model import Net                # 实例化一个模型类
from data.datasets import My_mnist_dataset  # 实例化一个数据加载类
import torch
import torch.distributed as dist
import torch.nn.parallel as parallel
from torch.multiprocessing import spawn
# from my_model import MyModel  # 假设你有一个定义好的模型类 MyModel


def setup(rank, world_size):
    """
    初始化分布式环境。
    
    :param rank: 指定当前进程的全局唯一标识（从0开始）。
    :param world_size: 指定进程总数，即使用的GPU数量。
    """
    dist.init_process_group(
        backend='nccl',        # 指定分布式通信后端 
                               # 流行的选择，使用NCCL作为后端，当使用NVIDIA GPUs进行训练时，它可以提供高效的GPU间通信
                               # 也可以选择 'gloo'和'mpi'它们适用于不同的硬件和通信要求

        init_method='env://',  # 方法1：指定初始化方法 ------使用于单机多GPU环境下训练
                               # 'env://' 表示使用环境变量来指定主节点的地址和端口！ 这些环境变量包括 MASTER_ADDR(主节点IP地址)，MASTER_PORT(主节点监听端口号)
                               # 使用环境变量可以方便的在不同的系统和平台之间进行分布式的训练和配置。
                               # 使用方法如下：(这种方式不需要额外的参数传递，只需要启动脚本之前设置好环境变量即可)
                               # export MASTER_ADDR=localhost
                               # export MASTER_PORT=12345
                               # python -m torch.distributed.launch ...
                               # ----------------------------
                               # 方法2：还可以设置 file:// ------------适合多节点集群下
                               # 使用一个共享的文件系统上的文件夹来指定主节点的地址和端口。这种方式适用于多节点训练，所有的进程都会读取
                               # 同一个文件来获取初始化信息。
                               # 在训练之前，创建并写入初始化信息
                               # with open("init_file",'w') as f:
                               #     f.write("localhost:12345")
                               ##然后使用以下 init_method 启动进程
                               # dist.init_process_group(init_method='file:///path/to/init_file')
                               # ------------------------------
                               # 方式3： tcp://  --------------- 适合单机多GPU
                               # 直接在init_method字符串中指定主节点的地址和端口。这种方式简单直接，但需要确保所有进程都使用相同的地址和端口
                               # dist.init_process_group(init_method='tcp://localhost:12345')
                               # ------------------------------
                               # 方式4：shared_file_system://:  ------------适合多节点集群下
                               # 类似于 file://, 但Pytorch会尝试使用共享文件系统上的临时文件来存储初始化信息。这种方法不需要手动创建文件
                               # dist.init_process_group(init_method='shared_file_system://')
                               #....... 还有2种方式，在这里不在一一列举。。。。。。。。。。
        
        world_size=world_size, # 表示整个分布式系统中的总进程数。该参数必须在所有进程中保持一致
        rank=rank # 表示当前进程的唯一标识符(从0到world_size-1),每个进程都应该有一个唯一的rank,以便正确地进行通信和同步
    )

def cleanup():
    """
    清理分布式环境。
    """
    dist.destroy_process_group()

def train(rank, world_size, num_epochs=10,find_unused_parameters=True):
    """
    训练函数，每个进程都会调用这个函数。 ===================》 如果有4个GPU(按照默认为4个进程)
    
    :param rank: 当前进程的rank。      ====================》 <0号进程调用时,rank=0> * <1号进程调用时,rank=1> * <2号进程调用时,rank=2> * <3号进程调用时,rank=3>
    :param world_size: 进程总数。      ====================》 相当于 进程号 与 GPU号是一一对应关系!!!!
    """
    setup(rank, world_size)
    
    # 将模型移动到对应的GPU上。
    # to(rank)将模型的参数放到了rank指定的GPU上。
    model = Net().to(rank)  # ===========================》 相当于模型分配到了 第rank号 GPU上 也就是 第rank号 进程上
    
    # 使用DistributedDataParallel封装模型。
    # device_ids参数指定了模型应该使用的GPU id列表。
    # model = parallel.DistributedDataParallel(model, device_ids=[rank])
    if find_unused_parameters:
        model = parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)
    else:
        model = parallel.DistributedDataParallel(model, device_ids=[rank])
    
    
    
    
    
    
    
    
    
    
    # 以下是你的模型初始化和训练代码。
    # 例如，初始化损失函数和优化器。
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 假设你有一个数据集和相应的DataLoader。
    # train_dir=r'corpus/minist_data/MNIST/train'
    train_dir=r'/usr/projects/explore/cv-report/corpus/minist_data/MNIST/train'
    dataset = My_mnist_dataset(data_dir=train_dir, datatype='train')  # 你的数据集
    # --------将整个数据集均匀地划分为 num_replicas 份， 每个进程只处理其中的一份，这样每个进程（也就是GPU）只计算其中的一个独立的数据子集，进程间处理的数据不会有重复的!!!
    sampler = torch.utils.data.distributed.DistributedSampler(dataset, num_replicas=world_size, rank=rank) # 将数据集均匀的分为world_size份，该进程获取的份数序号是 rank
    # sampler 为索引列表
    print("-="*6)
    print(f'rank:{rank}')
    this_rank_sampler_index_l = [i for i in sampler]
    print(f"sampler:{this_rank_sampler_index_l[:5]}, len:{len(this_rank_sampler_index_l)}")
    # sampler 与  shuffle 是互斥的
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, sampler=sampler)# , shuffle=True) # 将从索引列表中获取指定大小，是否打乱等格式的数据
    
    # 训练循环
    for epoch in range(num_epochs):
        model.train()
        sampler.set_epoch(epoch)  # 会触发数据打乱（特别是shuffle=True），即使shuffle=False 也建议使用该行代码  即使数据不被打乱，set_epoch 也可以确保 DistributedSampler 正确地跟踪当前的 epoch 编号。
        for inputs, labels in dataloader:
            # 前向传播
            # print(f'rank:{rank}')  # 当运行在 4块GPU的机器上， rank的值可能是 [0,1,2,3]
            inputs = inputs.to(rank)
            labels = labels.to(rank)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            # print(f'loss:{loss}')
            # 清除之前的梯度
            optimizer.zero_grad()
            
            # 反向传播
            loss.backward()
            
            # 更新模型参数
            optimizer.step()
        # 每一轮训练结束后，所有进程在这里同步
        # 同步的是进程的状态，而不是直接同步数据或模型参数!!!
        dist.barrier() 
    # 训练完成后，你可能想要保存模型。
    # 只在一个进程中保存模型，通常是rank 0的进程。
    if rank == 0:
        torch.save(model.state_dict(), 'model_state_dict.pth')
    
    # 清理分布式环境。
    cleanup()

if __name__ == "__main__":
    # 获取可用的GPU数量。
    world_size = torch.cuda.device_count()
    print(f"world_size:{world_size}")
    # 使用spawn创建进程，每个进程调用train函数。
    # nprocs是进程数量，等于GPU数量。
    spawn(train, args=(world_size,), nprocs=world_size)

    """
    使用方法： 
    多GPU训练说明/ 目录中
    export MASTER_ADDR=localhost
    export MASTER_PORT=12345
    python -m torch.distributed.launch 多GPU同时训练的样板操作-DDP.py
    or
    torchrun: 这是一个命令行工具，用于启动分布式训练。它是PyTorch 1.9及以上版本中引入的，用于替代旧版本的torch.distributed.launch。
    torchrun 多GPU同时训练的样板操作-DDP.py
    """
