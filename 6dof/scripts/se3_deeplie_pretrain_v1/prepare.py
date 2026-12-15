import torch
from src.se3_deeplie_pretrain_v1.data import prepare
if __name__=='__main__':
 torch.set_num_threads(4);prepare()
