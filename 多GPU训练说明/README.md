DataParallel 适合于小到中等规模的模型，并且所有GPU都在同一个机器上。
DistributedDataParallel 适合于大规模模型和跨多个机器的分布式训练。
在使用 DistributedDataParallel 时，需要确保每个进程只在一个GPU上运行。
确保每个进程的输入数据是唯一的，以避免数据重复。
----- 工作中一般仅有一台服务器（内含多个显卡），所以使用 nn.DataParallel（） 方法作为多GPU训练的模板即可!!!!