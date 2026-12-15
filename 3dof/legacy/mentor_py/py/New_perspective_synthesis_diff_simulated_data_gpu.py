from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
import os
from utils_new_data import *
from matplotlib import pyplot as plt
import argparse
import math
import pickle
import gc
from torch.utils.tensorboard import SummaryWriter

class NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 如果 pickle 里写的是 numpy._core...，就把它映射到 numpy.core...
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)
    
def load_meta_compat(meta_file):
    with open(meta_file, "rb") as f:
        return NumpyCompatUnpickler(f).load()

#########################################  data  #########################################
# a dataloader that load part of the data at one time
class dataloader(object):
    def __init__(self, path, im_w, im_h):
        instances = os.listdir(path)
        instances.sort()

        self.scenes = []
        self.im_w = im_w
        self.im_h = im_h
        for ins in instances:
            ins_path = os.path.join(path, ins)
            items = os.listdir(ins_path)
            for it in items:
                self.scenes.append(os.path.join(ins_path, it))

    def get_num_ins(self):
        return len(self.scenes)

    def get_item(self, idx, num_pair, mode='train', use_all=False):
        # During training, we sample image in pairs
        # Images in each pair has the pose that are close to each other, so that we can apply the camera poses of the two images to the rotation loss
        # This can further help us enforce the rotation consistency in our learned pose representation system

        s = self.scenes[idx]
        if mode == 'train':
            meta_file = os.path.join(s, 'train_meta.json')
        else:
            meta_file = os.path.join(s, 'test_meta.json')

        # with open(meta_file, "rb") as f:
        #     data_dict = pickle.load(f)
        #     keys = list(data_dict.keys())
        data_dict = load_meta_compat(meta_file)
        keys = list(data_dict.keys())
        keys_set = set(keys)
        if use_all:
            chosen_keys = data_dict.keys()
        elif mode == 'train':
            # chosen_idx = np.random.choice(len(keys), num_pair, replace=False)
            # chosen_keys = []
            # for idx in chosen_idx:
            #     cur_key0 = keys[idx]
            #     chosen_keys.append(cur_key0)
            #     gx, gy, gtheta = cur_key0
            #     tmpc = 0
            #     while True:
            #         dx = np.random.randint(low=-1, high=2)
            #         dy = np.random.randint(low=-1, high=2)
            #         dtheta = np.random.randint(low=-15, high=22)
            #         if dx == 0 and dy == 0 and dtheta == 0:
            #             continue
            #         ngx = gx + dx
            #         ngy = gy + dy
            #         ngtheta = gtheta + dtheta
            #         tmpc += 1
            #         assert tmpc < 10000
            #         if (ngx, ngy, ngtheta) in keys:
            #             chosen_keys.append((ngx, ngy, ngtheta))
            #             break
            # 先随机选 num_pair 个原点索引
            anchor_indices = np.random.choice(len(keys), num_pair, replace=False)
            chosen_keys = []

            # 每个原点都要找到一个“最近”的邻居（通过随机扰动方式）
            max_origin_changes = 50  # 每个原点最多换 50 次 origin，防止极端死循环

            for anchor_i in anchor_indices:
                origin_i = anchor_i      # 当前使用的原点索引（可能会被换掉）
                origin_change_cnt = 0
                pair_found = False

                while not pair_found and origin_change_cnt < max_origin_changes:
                    cur_key0 = keys[origin_i]   # (gx, gy, gtheta)
                    gx, gy, gtheta = cur_key0

                    tmpc = 0
                    max_local_trials = 10000    # 对当前原点，最多随机尝试 10000 次邻居

                    while tmpc < max_local_trials:
                        dx = np.random.randint(low=-1, high=2)
                        dy = np.random.randint(low=-1, high=2)
                        dtheta = np.random.randint(low=-2, high=3)

                        # 完全没变化就跳过
                        if dx == 0 and dy == 0 and dtheta == 0:
                            continue

                        ngx = gx + dx
                        ngy = gy + dy
                        ngtheta = gtheta + dtheta
                        candidate_key = (ngx, ngy, ngtheta)

                        if candidate_key in keys_set:
                            # 找到一组：当前原点 + 邻居
                            chosen_keys.append(cur_key0)
                            chosen_keys.append(candidate_key)
                            pair_found = True
                            break

                        tmpc += 1

                    # 本原点附近没找到邻居，就换一个新的原点再试
                    if not pair_found:
                        origin_change_cnt += 1
                        origin_i = np.random.randint(0, len(keys))

                # 理论上你的数据“基本能保证能找到最近的”，这里一般不会触发
                if not pair_found:
                    print(f"[WARN] failed to find neighbor for anchor {keys[anchor_i]}, "
                        f"falling back to random pairing.")
                    # 兜底：随机配一个（很少用到）
                    rand_i = np.random.randint(0, len(keys))
                    chosen_keys.append(keys[anchor_i])
                    chosen_keys.append(keys[rand_i])
        else:
            chosen_idx = np.random.choice(len(keys), num_pair, replace=False)
            chosen_keys = []
            for idx in chosen_idx:
                chosen_keys.append(keys[idx])

        img_list = []
        pos_list = []
        for key in chosen_keys:
            if mode == 'train':
                file, pos = data_dict[key]
            else:
                points = data_dict[key]
                pidx = np.random.choice(len(points))
                file, pos = points[pidx]

            image_path = os.path.join(s, file)
            img = load_rgb(image_path, self.im_w, self.im_h)
            img_list.append(img)
            pos_list.append(pos)
        img_list = np.array(img_list)
        pos_list = np.array(pos_list)

        return img_list, pos_list

    def get_all_test(self, idx):
        np.random.seed(1620)#1616 1620
        # load in all the testing data at one time
        s = self.scenes[idx]
        meta_file = os.path.join(s, 'test_meta.json')
        # with open(meta_file, "rb") as f:
        #     data_dict = pickle.load(f)
        #     keys = list(data_dict.keys())
        data_dict = load_meta_compat(meta_file)
        keys = list(data_dict.keys())

        img_list = []
        pos_list = []
        # for key in keys:
        #     for file, pos in data_dict[key]:
        #         image_path = os.path.join(s, file)
        #         img = load_rgb(image_path, self.im_sz)
        #         img_list.append(img)
        #         pos_list.append(pos)
        for i in range(3):#
            # 随机选一个
            chosen_idx = np.random.choice(len(keys))

            # 读取 (file, pos)
            file, pos = data_dict[keys[chosen_idx]]

            image_path = os.path.join(s, file)
            img = load_rgb(image_path, self.im_w, self.im_h)

            img_list.append(img)
            pos_list.append(pos)
            # id=np.random.choice(len(keys))#
            # points = data_dict[keys[id]]#
            # pid = np.random.choice(len(points))#
            # file, pos = points[pid]#
            # image_path = os.path.join(s, file)#
            # img = load_rgb(image_path, self.im_w, self.im_h)#
            # print(str(i)+" "+image_path)#
            # img_list.append(img)#
            # pos_list.append(pos)#

        img_list = np.array(img_list)
        pos_list = np.array(pos_list)

        return img_list, pos_list
    
#########################################  diffusion_model  #########################################
class SimpleDiffusionRefinement(nn.Module):
    def __init__(self, FLAGS):
        super().__init__()
        self.FLAGS = FLAGS
        self.diffusion_steps = FLAGS.diffusion_steps
        self.guidance_scale = 2.5
        
        # 轻量级UNet

        self.unet = SimpleUNet(
            in_channels=6,  # 3通道初始图像 + 3通道条件图像
            out_channels=3,
            base_channels=32 #64
        )
        
        # 简单的噪声调度器
        self.beta_start = 0.0001
        self.beta_end = 0.02
        self.num_train_timesteps = 1000
        self.betas = torch.linspace(self.beta_start, self.beta_end, self.num_train_timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        
        # 条件投影网络
        self.condition_proj = nn.Sequential(
            nn.Linear(960, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
        )

    def forward(self, initial_image, condition_latent, timesteps=None):
        """训练阶段"""
        if timesteps is None:
            timesteps = torch.randint(0, self.num_train_timesteps, 
                                    (initial_image.shape[0],), device=initial_image.device).long()
        
        # 确保所有张量在同一设备上
        alphas_cumprod = self.alphas_cumprod.to(initial_image.device)
        
        # 添加噪声
        noise = torch.randn_like(initial_image)
        alpha_prod = alphas_cumprod[timesteps].view(-1, 1, 1, 1)
        noisy_images = torch.sqrt(alpha_prod) * initial_image + torch.sqrt(1 - alpha_prod) * noise
        
        # 准备条件
        condition_emb = self.condition_proj(condition_latent)
        condition_images = initial_image.detach()
        
        # 拼接输入
        model_input = torch.cat([noisy_images, condition_images], dim=1)
        
        # 预测噪声
        noise_pred = self.unet(model_input, timesteps, condition_emb)
        
        return noise_pred, noise

    def refine_image(self, initial_image, condition_latent):
        """推理阶段：使用DDIM采样"""
        batch_size = initial_image.shape[0]
        device = initial_image.device

        # 确保所有张量在同一设备上
        alphas_cumprod = self.alphas_cumprod.to(device)
        
        # 准备条件
        condition_emb = self.condition_proj(condition_latent)
        condition_images = initial_image
        
        # 从噪声开始 - 使用torch.randn替代randn_tensor
        _, _, H, W = initial_image.shape
        shape = (batch_size, 3, H, W)
        x_t = torch.randn(shape, device=device, dtype=initial_image.dtype)
        
        # DDIM采样
        timesteps = list(reversed(range(0, self.num_train_timesteps, self.num_train_timesteps // self.diffusion_steps)))
        
        for i, t in enumerate(timesteps):
            # 扩展timestep
            t_batch = torch.tensor([t] * batch_size, device=device)
            
            # 预测噪声
            model_input = torch.cat([x_t, condition_images], dim=1)
            noise_pred = self.unet(model_input, t_batch, condition_emb)
            
            # DDIM更新步骤
            if t > 0:
                t_prev = timesteps[i + 1] if i < len(timesteps) - 1 else 0
                x_t = self.ddim_step(x_t, noise_pred, t, t_prev, alphas_cumprod)
            else:
                x_t = (x_t - torch.sqrt(1 - alphas_cumprod[t]) * noise_pred) / torch.sqrt(alphas_cumprod[t])
            
            # if i % 5 == 0:
            #     print(f"Diffusion step {i}/{len(timesteps)}")
        
        return x_t
    
    def ddim_step(self, x_t, noise_pred, t, t_prev, alphas_cumprod):
        """DDIM更新步骤"""
        alpha_prod_t = alphas_cumprod[t]
        alpha_prod_t_prev = alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0)
        
        # 预测原始图像
        pred_x0 = (x_t - torch.sqrt(1 - alpha_prod_t) * noise_pred) / torch.sqrt(alpha_prod_t)
        
        # 计算方向
        direction = torch.sqrt(1 - alpha_prod_t_prev) * noise_pred
        
        # 更新
        x_prev = torch.sqrt(alpha_prod_t_prev) * pred_x0 + direction
        
        return x_prev


class SimpleUNet(nn.Module):
    """简化的UNet架构，兼容旧版PyTorch"""
    def __init__(self, in_channels=6, out_channels=3, base_channels=64):
        super().__init__()
        
        # 编码器
        self.enc1 = self._block(in_channels, base_channels)
        self.enc2 = self._block(base_channels, base_channels * 2)
        self.enc3 = self._block(base_channels * 2, base_channels * 4)
        self.enc4 = self._block(base_channels * 4, base_channels * 8)
        
        # 解码器
        self.dec1 = self._block(base_channels * 12, base_channels * 4)  # 跳跃连接
        self.dec2 = self._block(base_channels * 6, base_channels * 2)    # 跳跃连接
        self.dec3 = self._block(base_channels * 3, base_channels)        # 跳跃连接
        self.final_conv = nn.Conv2d(base_channels, out_channels, 3, padding=1)
        
        # 下采样和上采样
        self.downsample = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        # 时间步嵌入
        self.time_embed = nn.Sequential(
            nn.Linear(256, base_channels * 8),
            nn.ReLU(),
            nn.Linear(base_channels * 8, base_channels * 8),
        )

        # 条件嵌入投影 - 修复维度匹配问题
        self.condition_proj = nn.Sequential(
            nn.Linear(256, base_channels * 8),  # 输出维度匹配e4的通道数
            nn.ReLU(),
            nn.Linear(base_channels * 8, base_channels * 8),
        )

    def _block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, timesteps, condition_emb):
        # 时间步嵌入
        t_emb = self._get_timestep_embedding(timesteps, 256)
        t_emb = self.time_embed(t_emb)
        t_emb = t_emb.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        
        # 条件嵌入
        c_emb = self.condition_proj(condition_emb)
        c_emb = c_emb.unsqueeze(-1).unsqueeze(-1)  # [B, base_channels*8, 1, 1]
        
        # 编码器路径
        e1 = self.enc1(x)
        e2 = self.enc2(self.downsample(e1))
        e3 = self.enc3(self.downsample(e2))
        e4 = self.enc4(self.downsample(e3))

        # 添加条件信息
        e4 = e4 + t_emb + c_emb
        
        # 解码器路径（带跳跃连接）
        d1 = self.dec1(torch.cat([self.upsample(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upsample(d1), e2], dim=1))
        d3 = self.dec3(torch.cat([self.upsample(d2), e1], dim=1))
        
        output = self.final_conv(d3)
        return output

    def _get_timestep_embedding(self, timesteps, embedding_dim):
        """生成时间步嵌入"""
        assert len(timesteps.shape) == 1
        half_dim = embedding_dim // 2

        # 确保计算在正确设备上
        device = timesteps.device
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=device) * -emb)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if embedding_dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb

######################################### model ##########################################
class decoder_model(nn.Module):
    def __init__(self, FLAGS):
        super(decoder_model, self).__init__()  # 初始化父类

        self.beta1 = FLAGS.beta1
        self.lr = FLAGS.lr
        self.num_block = FLAGS.num_block
        self.block_size = FLAGS.block_size
        # self.im_sz = FLAGS.im_sz
        self.im_w = FLAGS.im_w
        self.im_h = FLAGS.im_h
        self.channel = FLAGS.channel
        self.epoch = FLAGS.epoch
        self.nins_per_batch = FLAGS.nins_per_batch
        self.nimg_per_ins = FLAGS.nimg_per_ins
        self.hidden_dim = self.num_block * self.block_size
        self.recons_weight = FLAGS.recons_weight
        self.rot_reg_weight = FLAGS.rot_reg_weight
        self.B_reg_weight = FLAGS.B_reg_weight
        self.checkpoint_dir = FLAGS.checkpoint_dir
        self.sample_dir = FLAGS.sample_dir
        self.print_iter = FLAGS.print_iter
        self.grid_angle = FLAGS.grid_angle
        self.grid_num = FLAGS.grid_num
        self.num_B_loc = FLAGS.num_B_loc
        self.num_B_dtheta = FLAGS.num_B_dtheta
        # self.location_num = FLAGS.location_num
        # self.location_length = FLAGS.location_length
        self.x_location_num = FLAGS.x_location_num
        self.x_location_length = FLAGS.x_location_length
        self.y_location_num = FLAGS.y_location_num
        self.y_location_length = FLAGS.y_location_length
        self.update_step = FLAGS.update_step
        self.update_step_sz = FLAGS.update_step_sz
        self.path = FLAGS.data_path
        self.xy_scale = np.array([self.x_location_length, self.y_location_length])
        self.writer = SummaryWriter(self.sample_dir)

        # 确保 nimg_per_ins 是偶数
        assert self.nimg_per_ins % 2 == 0
        self.npair_per_ins = self.nimg_per_ins // 2
        # 数据加载器初始化
        self.data_loader = dataloader(FLAGS.data_path, im_w=self.im_w, im_h=self.im_h)
        
        self.num_ins = self.data_loader.get_num_ins()

        self.v_instance = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 512 + 256]), dtype=torch.float32), requires_grad=True)
        self.v_location = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim]), dtype=torch.float32), requires_grad=True)
        self.v_view = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[2 * self.grid_num + 1, self.hidden_dim]), dtype=torch.float32), requires_grad=True)
        
        # 旋转和位置信息矩阵
        # 假设我们有一个构建 block-diagonal 矩阵的函数
        self.B_rot_M = nn.Parameter(torch.randn(self.num_block, 1, int(self.block_size * (self.block_size - 1) / 2)) * 0.001, requires_grad=True)
        self.B_loc_M = nn.Parameter(torch.randn(self.num_block, self.num_B_loc, int(self.block_size * (self.block_size - 1) / 2)) * 0.001, requires_grad=True)
        self.T_loc_M = nn.Parameter(torch.randn(self.num_block, 1, int(self.block_size * (self.block_size - 1) / 2)) * 0.001, requires_grad=True)

       # gamma 和 beta 用于 instance normalization
        self.gamma2 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]), dtype=torch.float32), requires_grad=True)
        self.beta2 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]), dtype=torch.float32), requires_grad=True)        
        self.gamma4 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]), dtype=torch.float32), requires_grad=True)
        self.beta4 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]), dtype=torch.float32), requires_grad=True)       
        self.gamma6 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 128]), dtype=torch.float32), requires_grad=True)
        self.beta6 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 128]), dtype=torch.float32), requires_grad=True)        
        self.gamma8 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 64]), dtype=torch.float32), requires_grad=True)
        self.beta8 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 64]), dtype=torch.float32), requires_grad=True)

        self.h1_dense = nn.Linear(960, 4 * 4 * 256)
        self.h2_conv_transpose = nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1)
        self.h4_conv_transpose = nn.ConvTranspose2d(256, 256, kernel_size=3, stride=1, padding=1)
        self.h6_conv_transpose = nn.ConvTranspose2d(256, 128, kernel_size=3, stride=1, padding=1)
        self.h8_conv_transpose = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.h10_conv_transpose = nn.ConvTranspose2d(64, 3, kernel_size=3, stride=1, padding=1)

        # 使用兼容的轻量级Diffusion
        self.diffusion_refiner = SimpleDiffusionRefinement(FLAGS).to("cuda:2")
        
        # 扩散训练参数
        self.diffusion_weight = FLAGS.diffusion_weight  # 扩散损失的权重
        self.use_diffusion = FLAGS.use_diffusion    # 是否使用扩散细化
        
        self.rot_var = [
            self.v_location,
            self.v_view,
            self.B_rot_M,
            self.B_loc_M,
            self.T_loc_M
        ]

        self.dec_var = [
            self.v_instance,
            self.gamma2, self.beta2,
            self.gamma4, self.beta4,
            self.gamma6, self.beta6,
            self.gamma8, self.beta8,
            self.h1_dense.weight, self.h1_dense.bias,
            self.h2_conv_transpose.weight, self.h2_conv_transpose.bias,
            self.h4_conv_transpose.weight, self.h4_conv_transpose.bias, 
            self.h6_conv_transpose.weight, self.h6_conv_transpose.bias,
            self.h8_conv_transpose.weight, self.h8_conv_transpose.bias,
            self.h10_conv_transpose.weight, self.h10_conv_transpose.bias
        ]

        # 扩散模型的参数
        self.diffusion_var = list(self.diffusion_refiner.parameters())
        
        # 所有可训练参数
        self.all_trainable_params = self.dec_var + self.rot_var + self.diffusion_var

    # Instance normalization函数
    def ins_norm(self, x, gamma, beta):          
        assert len(x.shape) == 4
        C = x.shape[1]  # 通道数
        u = torch.mean(x, dim=[2, 3], keepdim=True)
        sigma = torch.sqrt(torch.mean((x - u) ** 2, dim=[2, 3], keepdim=True) + 1e-7)
        gamma = gamma.view(-1, C, 1, 1)
        beta = beta.view(-1, C, 1, 1)
        return gamma * (x - u) / sigma + beta  
     
    # decoder函数
    def decoder(self, input, ins_idx):
        # 第一层全连接层并 reshape
        h1 = F.leaky_relu(self.h1_dense(input).view(-1, 256, 4, 4), negative_slope=0.2)

        # 第二层反卷积+归一化
        h2 = F.leaky_relu(self.ins_norm(self.h2_conv_transpose(h1), self.gamma2[ins_idx], self.beta2[ins_idx]), negative_slope=0.2)
        
        # 上采样 + 第四层反卷积 + 归一化
        h3 = F.interpolate(h2, scale_factor=2, mode='nearest')
        h4 = F.leaky_relu(self.ins_norm(self.h4_conv_transpose(h3), self.gamma4[ins_idx], self.beta4[ins_idx]), negative_slope=0.2) + h3
        
        # 上采样 + 第六层反卷积 + 归一化
        h5 = F.interpolate(h4, scale_factor=2, mode='nearest')
        h6 = F.leaky_relu(self.ins_norm(self.h6_conv_transpose(h5), self.gamma6[ins_idx], self.beta6[ins_idx]), negative_slope=0.2)

        # 上采样 + 第八层反卷积 + 归一化
        h7 = F.interpolate(h6, scale_factor=2, mode='nearest')
        h8 = F.leaky_relu(self.ins_norm(self.h8_conv_transpose(h7), self.gamma8[ins_idx], self.beta8[ins_idx]), negative_slope=0.2)

        # 上采样 + 最后一层反卷积
        h9 = F.interpolate(h8, scale_factor=2, mode='nearest')
        h10 = self.h10_conv_transpose(h9)

        return torch.tanh(h10)

    def forward(self,input_date):
        in_image0 = input_date[0]
        in_image1 = input_date[1]
        in_ins_idx = input_date[2]
        in_grid_angle0 = input_date[3]
        in_rest_angle0 = input_date[4]
        in_grid_angle1 = input_date[5]
        in_rest_angle1 = input_date[6]
        add_grid_angle0 = input_date[7]
        add_rest_angle0 = input_date[8]
        add_grid_angle1 = input_date[9]
        add_rest_angle1 = input_date[10]
        in_grid_location0 = input_date[11]
        in_grid_location1 = input_date[12]
        in_rest_location0 = input_date[13]
        in_rest_location1 = input_date[14]
        add_grid_location0 = input_date[15]
        add_grid_location1 = input_date[16]
        add_rest_location0 = input_date[17]
        add_rest_location1 = input_date[18]
        
        B_rot_M = construct_antisym_matrix(self.B_rot_M, self.block_size)
        B_rot_M = block_diagonal(B_rot_M)
        self.B_rot = torch.reshape(B_rot_M, (self.hidden_dim, self.hidden_dim)).to("cuda:2")
        B_loc_M = construct_antisym_matrix(self.B_loc_M, self.block_size)
        self.B_loc = block_diagonal(B_loc_M).to("cuda:2")
        T_loc_M = construct_antisym_matrix(self.T_loc_M, self.block_size)
        T_loc_M = block_diagonal(T_loc_M)
        self.T_loc = torch.reshape(T_loc_M, (self.hidden_dim, self.hidden_dim)).to("cuda:2")

        R_list = []
        I = torch.eye(self.hidden_dim).to("cuda:2")
        for i in range(self.num_B_dtheta + 1):
            # R = self.get_R(i * 2 * np.pi / self.num_B_loc)
            dtheta_ = i * 2 * np.pi / self.num_B_loc
            T_loc = self.T_loc.to("cuda:2")
            matmul_result = torch.matmul(T_loc, T_loc)
            R = I + T_loc * dtheta_ + matmul_result * (dtheta_ ** 2) / 2.0
            # self.R_list.append(R.detach())
            R_list.append(R)
        self.R_list = torch.stack(R_list).to("cuda:2")
        theta, dtheta = np.meshgrid(np.arange(self.num_B_loc), np.arange(1, self.num_B_dtheta + 1))
        theta, dtheta = np.reshape(theta, [-1]), np.reshape(dtheta, [-1])
        theta_prime = (theta + dtheta) % self.num_B_loc
        R_ = self.R_list[dtheta]
        B_loc_0 = self.B_loc[theta]
        B_loc_p = self.B_loc[theta_prime]
        RB_ = torch.matmul(R_, B_loc_0)
        B_rotation_loss = torch.sum(torch.mean((RB_ - B_loc_p) ** 2, dim=0)) / len(theta) * 36.0
        #self.B_rotation_loss = torch.sum(torch.mean((self.RB(self.R(dtheta), self.B_loc_(theta)) - self.B_loc_(theta_prime)) ** 2, dim=0)) / len(theta) * 36.0
        

        v_ins_reg = self.v_instance / torch.norm(self.v_instance, dim=-1, keepdim=True)
        v_view_reg = self.v_view / torch.norm(self.v_view, dim=-1, keepdim=True)
        v_loc_reshape = torch.reshape(self.v_location, (self.x_location_num + 1, self.y_location_num + 1, self.num_block, self.block_size))
        v_loc_reg = v_loc_reshape / (torch.norm(v_loc_reshape, dim=-1, keepdim=True) * self.num_block)
        v_loc_reg = torch.reshape(v_loc_reg, (self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim))

        # 重构损失
        v_view0 = self.get_grid_code_rot(v_view_reg, in_grid_angle0, in_rest_angle0)
        v_view1 = self.get_grid_code_rot(v_view_reg, in_grid_angle1, in_rest_angle1)
        v_view_add0 = self.get_grid_code_rot(v_view_reg, add_grid_angle0, add_rest_angle0)
        v_view_add1 = self.get_grid_code_rot(v_view_reg, add_grid_angle1, add_rest_angle1)

        # rotation for location (position) system
        v_loc0 = self.get_grid_code_loc(v_loc_reg, in_grid_location0, in_rest_location0)
        v_loc1 = self.get_grid_code_loc(v_loc_reg, in_grid_location1, in_rest_location1)
        v_loc_add0 = self.get_grid_code_loc(v_loc_reg, add_grid_location0, add_rest_location0)
        v_loc_add1 = self.get_grid_code_loc(v_loc_reg, add_grid_location1, add_rest_location1)

        in_ins_idx=in_ins_idx.long()
        v_ins = v_ins_reg[in_ins_idx]
        v_total0 = torch.cat([v_ins, v_view0, v_loc0], dim=-1)
        v_total1 = torch.cat([v_ins, v_view1, v_loc1], dim=-1)     
        re_img0 = self.decoder(v_total0, in_ins_idx)
        re_img1 = self.decoder(v_total1, in_ins_idx)

        recon_loss0 = 0.5 * torch.sum(torch.mean((re_img0 - in_image0) ** 2, dim=0))
        recon_loss1 = 0.5 * torch.sum(torch.mean((re_img1 - in_image1) ** 2, dim=0))
        # self.recons_loss = recon_loss0 + recon_loss1
        recons_loss = recon_loss0 + recon_loss1

        #location (position) rotation loss
        xy_scale = torch.from_numpy(self.xy_scale).to(in_rest_location1.device).to(in_rest_location1.dtype)
        loc1 = (in_grid_location1.float() + in_rest_location1) * xy_scale
        loc0 = (in_grid_location0.float() + in_rest_location0) * xy_scale
        loc1_add = (add_grid_location1.float() + add_rest_location1) * xy_scale
        loc0_add = (add_grid_location0.float() + add_rest_location0) * xy_scale
        delta_location = loc1 - loc0
        delta_location_add = loc1_add - loc0_add
        M_loc = self.get_M_loc(self.B_loc, delta_location)
        v_loc0_rot = self.motion_model(M_loc, v_loc0)
        M_loc_add = self.get_M_loc(self.B_loc, delta_location_add)
        v_loc_add0_rot = self.motion_model(M_loc_add, v_loc_add0)

        rot_loss_loc0 = 0.5 * torch.sum(torch.mean((v_loc0_rot - v_loc1)** 2, dim=0))
        rot_loss_loc1 = 0.5 * torch.sum(torch.mean((v_loc_add0_rot - v_loc_add1)** 2, dim=0))
        # self.rot_loss_loc = rot_loss_loc0 + rot_loss_loc1
        rot_loss_loc = rot_loss_loc0 + rot_loss_loc1
        
        # orientation system rotation loss
        delta_angle = (in_grid_angle1.float() + in_rest_angle1 - in_grid_angle0.float()- in_rest_angle0) * self.grid_angle
        M_view = self.get_M_rot(self.B_rot, delta_angle)
        v_view0_rot = self.motion_model(M_view, v_view0)

        delta_angle_add = (add_grid_angle1.float() + add_rest_angle1 - add_grid_angle0.float() - add_rest_angle0) * self.grid_angle
        M_view_add = self.get_M_rot(self.B_rot, delta_angle_add)
        v_view_add0_rot = self.motion_model(M_view_add, v_view_add0)

        rot_loss_view0 = 0.5 * torch.sum(torch.mean((v_view0_rot - v_view1)** 2, dim=0))
        rot_loss_view1 = 0.5 * torch.sum(torch.mean((v_view_add0_rot - v_view_add1)** 2, dim=0))
        # self.rot_loss_view = rot_loss_view0 + rot_loss_view1
        rot_loss_view = rot_loss_view0 + rot_loss_view1

        # 扩散细化部分
        diffusion_loss = 0
        refined_img0, refined_img1 = re_img0, re_img1
        
        if self.use_diffusion:
            # 训练阶段：训练扩散模型
            condition_latent0 = torch.cat([v_ins, v_view0, v_loc0], dim=-1)
            condition_latent1 = torch.cat([v_ins, v_view1, v_loc1], dim=-1)
            
            # # 对第一张图像应用扩散            
            # noise_pred0, true_noise0 = self.diffusion_refiner(
            #     in_image0, condition_latent0
            # )
            # diffusion_loss0 = F.mse_loss(noise_pred0, true_noise0)
            
            # # 对第二张图像应用扩散
            # noise_pred1, true_noise1 = self.diffusion_refiner(
            #     in_image1, condition_latent1
            # )
            # diffusion_loss1 = F.mse_loss(noise_pred1, true_noise1)
            # 对第一张图像应用扩散（训练）
            base0 = re_img0.detach()
            target0 = in_image0.detach()
            residual0 = target0 - base0  # 我们要预测的是真实图与粗图的差

            pred_residual0, _ = self.diffusion_refiner(base0, condition_latent0)
            # 损失是预测 residual vs. 真正的 residual
            diffusion_loss0 = F.mse_loss(pred_residual0, residual0)

            # 第二张图同理
            base1 = re_img1.detach()
            target1 = in_image1.detach()
            residual1 = target1 - base1
            pred_residual1, _ = self.diffusion_refiner(base1, condition_latent1)
            diffusion_loss1 = F.mse_loss(pred_residual1, residual1)
            
            diffusion_loss = (diffusion_loss0 + diffusion_loss1) * self.diffusion_weight
            
            # 使用扩散模型生成细化图像（用于可视化）
            with torch.no_grad():
                # pred_residual0, _ = self.diffusion_refiner(base0_s, condition_latent0)
                refined_img0 = base0 + pred_residual0
                # pred_residual1, _ = self.diffusion_refiner(base1, condition_latent1)
                refined_img1 = base1 + pred_residual1
        
        # self.total_rot_loss = self.recons_weight * self.recons_loss + self.rot_reg_weight * self.rot_loss_loc \
        #                     + self.rot_reg_weight * self.rot_loss_view + self.B_reg_weight * self.B_rotation_loss
        # total_rot_loss = self.recons_weight * recons_loss + self.rot_reg_weight * rot_loss_loc \
        #                  + self.rot_reg_weight * rot_loss_view + self.B_reg_weight * B_rotation_loss
        


        # return rot_loss_loc, rot_loss_view, recons_loss, B_rotation_loss, re_img0, re_img1, total_rot_loss
        total_rot_loss = (self.recons_weight * recons_loss + 
                         self.rot_reg_weight * (rot_loss_loc + rot_loss_view) + 
                         self.B_reg_weight * B_rotation_loss + 
                         diffusion_loss)

        return (rot_loss_loc, rot_loss_view, recons_loss, B_rotation_loss, 
                refined_img0, refined_img1, total_rot_loss)

    def get_re_img(self, input_date):
        in_ins_idx = input_date[0]
        in_grid_angle0 = input_date[1]
        in_rest_angle0 = input_date[2]
        in_grid_location0 = input_date[3]
        in_rest_location0 = input_date[4]

        B_rot_M = construct_antisym_matrix(self.B_rot_M, self.block_size)
        B_rot_M = block_diagonal(B_rot_M)
        self.B_rot = torch.reshape(B_rot_M, (self.hidden_dim, self.hidden_dim)).to("cuda:2")
        B_loc_M = construct_antisym_matrix(self.B_loc_M, self.block_size)
        self.B_loc = block_diagonal(B_loc_M).to("cuda:2")
        T_loc_M = construct_antisym_matrix(self.T_loc_M, self.block_size)
        T_loc_M = block_diagonal(T_loc_M)
        self.T_loc = torch.reshape(T_loc_M, (self.hidden_dim, self.hidden_dim)).to("cuda:2")

        R_list = []
        I = torch.eye(self.hidden_dim).to("cuda:2")
        for i in range(self.num_B_dtheta + 1):
            # R = self.get_R(i * 2 * np.pi / self.num_B_loc)
            dtheta_ = i * 2 * np.pi / self.num_B_loc
            T_loc = self.T_loc.to("cuda:2")
            matmul_result = torch.matmul(T_loc, T_loc)
            R = I + T_loc * dtheta_ + matmul_result * (dtheta_ ** 2) / 2.0
            # self.R_list.append(R.detach())
            R_list.append(R)
        self.R_list = torch.stack(R_list).to("cuda:2")

        # 正则化向量
        v_ins_reg = self.v_instance / torch.norm(self.v_instance, dim=-1, keepdim=True)
        v_view_reg = self.v_view / torch.norm(self.v_view, dim=-1, keepdim=True)
        v_loc_reshape = torch.reshape(self.v_location, (self.x_location_num + 1, self.y_location_num + 1, self.num_block, self.block_size))
        v_loc_reg = v_loc_reshape / (torch.norm(v_loc_reshape, dim=-1, keepdim=True) * self.num_block)
        v_loc_reg = torch.reshape(v_loc_reg, (self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim))

        # 获取输入网格角度和位置的编码
        v_view0 = self.get_grid_code_rot(v_view_reg, in_grid_angle0, in_rest_angle0)
        v_loc0 = self.get_grid_code_loc(v_loc_reg, in_grid_location0, in_rest_location0)

        # 从正则化的实例向量中获取实例数据
        in_ins_idx = in_ins_idx.long()
        v_ins = v_ins_reg[in_ins_idx]

        # 将实例向量、视角编码和位置编码拼接，生成图像
        v_total0 = torch.cat([v_ins, v_view0, v_loc0], dim=-1)
        # re_img0 = self.decoder(v_total0, in_ins_idx)
        # return re_img0
        base_img = self.decoder(v_total0, in_ins_idx)
    
        # 如果启用扩散，进行细化
        if self.use_diffusion:
            # 准备条件向量
            condition_latent = torch.cat([v_ins, v_view0, v_loc0], dim=-1)
            
            # 使用扩散模型细化图像
            with torch.no_grad():  # 推理时不需要梯度
                pred_residual, _ = self.diffusion_refiner(base_img, condition_latent)
                refined_img = base_img + pred_residual
            return refined_img
        else:
            # 直接返回基础重建结果
            return base_img

    def get_grid_code_rot(self, v, grid_angle, rest_angle):
        """
        获取旋转后的姿势网格编码
        - v: [2 * grid_num + 1, hidden_dim] 的姿势向量
        - grid_angle: 网格角度
        - rest_angle: 需要旋转的余角
        """
        assert v.shape == (2 * self.grid_num + 1, self.hidden_dim)        
        grid_angle = grid_angle.long()
        # 根据 grid_angle 提取姿势向量
        grid_code = v[grid_angle]  # 直接索引替代 tf.gather
        angle = rest_angle.unsqueeze(-1) * self.grid_angle  # 增加维度并进行计算        
        # 计算旋转矩阵
        M = self.get_M_rot(self.B_rot, angle)        
        # 应用旋转矩阵
        grid_code = self.motion_model(M, grid_code)        
        return grid_code

    def get_M_rot(self, B, a):
        """
        获取旋转矩阵
        - B: 旋转矩阵基
        - a: 旋转角度
        """
        B_re = B.unsqueeze(0)  # 相当于 tf.expand_dims
        a_re = a.reshape(-1, 1, 1)  # 相当于 tf.reshape
        B_re_ = B_re.to("cuda:2")
        a_re_ = a_re.to("cuda:2")
        E = torch.eye(self.hidden_dim).unsqueeze(0).to("cuda:2")
        M_ = E + B_re_ * a_re_ + torch.matmul(B_re_, B_re_) * (a_re_ ** 2) / 2
        M = M_.to("cuda:2")
        return M

    def get_grid_code_loc(self, v, grid_loc, rest_loc):
        """
        获取位置的网格编码
        - v: [x_location_num + 1, y_location_num + 1, hidden_dim] 的位置向量
        - grid_loc: 网格位置
        - rest_loc: 需要旋转的余位置
        """
        assert v.shape == (self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim)
        v_reshape = torch.reshape(v, (-1, self.hidden_dim))
        v_idx = grid_loc[:, 0] * (self.y_location_num + 1) + grid_loc[:, 1] 
        
        # 限制索引在合法范围内
        v_idx = torch.clamp(v_idx, 0, (self.x_location_num + 1) * (self.y_location_num + 1) - 1)

        v_idx = v_idx.long()        
        grid_code = v_reshape[v_idx]
        # self.xy_scale 是 np.array([x_len, y_len])，这里需要转成 torch 并对齐 device / dtype      
        xy_scale = torch.from_numpy(self.xy_scale).to(rest_loc.device).to(rest_loc.dtype)
        # rest_loc: [N, 2]，xy_scale: [2] -> 按维度分别缩放 dx, dy
        scaled_rest = rest_loc * xy_scale

        M = self.get_M_loc(self.B_loc, scaled_rest)

        grid_code = self.motion_model(M, grid_code)       
        return grid_code

    def dx_to_theta_id_dr(self, dx):
        """
        计算角度索引 (theta_id) 和距离 (dr)
        - dx: [batch_size, 2] 的位移向量
        """
        assert dx.dim() == 2
        theta = torch.atan2(dx[:, 1], dx[:, 0]) % (2 * np.pi)
        theta_id = torch.round(theta / (2 * math.pi / self.num_B_loc)).to(torch.int32)

        # 确保 theta_id 在 [0, self.num_B_loc - 1] 之间
        theta_id = torch.clamp(theta_id, 0, self.num_B_loc - 1)

        dr = torch.sqrt(torch.sum(dx ** 2, dim=-1))
        return theta_id, dr

    def get_M_loc(self, B, dx):
        """
        根据位移向量 dx 计算旋转矩阵 M
        - B: 基旋转矩阵
        - dx: 位移向量
        """
        theta_id, dr = self.dx_to_theta_id_dr(dx)
        dr = dr.view(-1, 1, 1)  # 将 dr reshape 成 [batch_size, 1, 1]
        theta_id = theta_id.long()
        B_theta = B[theta_id]
        B_theta_ = B_theta.to("cpu")
        dr_ = dr.to("cpu")
        E = torch.eye(self.hidden_dim).unsqueeze(0).to("cpu")
        M_ = E + B_theta_ * dr_ + torch.matmul(B_theta_, B_theta_) * (dr_ ** 2) / 2
        M = M_.to("cuda:2")
        return M
 
    def motion_model(self, M, grid_code):
        """
        应用运动模型
        - M: 旋转矩阵
        - grid_code: 网格编码
        """
        M_ = M.to("cpu")
        grid_code_ = grid_code.to("cpu")
        grid_code_new_ = torch.matmul(M_, grid_code_.unsqueeze(-1))
        grid_code_new = torch.reshape(grid_code_new_, (-1, self.hidden_dim)).to("cuda:2")
        del M_
        del grid_code_
        del grid_code_new_
        gc.collect()
        return grid_code_new

    def save(self, step):
        model_name = '3D.model'
        checkpoint_dir = self.checkpoint_dir

        # 创建保存目录（如果不存在）
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        # 检查是否使用了 nn.DataParallel 并获取正确的模型状态
        model_state_dict = self.module.state_dict() if hasattr(self, 'module') else self.state_dict()
        save_path = os.path.join(checkpoint_dir, f"{model_name}_{step}.pth")
        torch.save({'model_state_dict': model_state_dict, 'step': step}, save_path)
        print(f" [*] Model saved at {save_path}")

    def load(self):
        print(" [*] Reading checkpoints...")
        checkpoint_dir = self.checkpoint_dir
        model_name = '3D.model'
        # 查找所有匹配的检查点文件
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith(model_name) and f.endswith('.pth')]
        if not checkpoints:
            print(" [*] No checkpoints found")
            return False, 0
        
        # 提取步骤号并找到最新检查点
        steps = [int(f.split('_')[-1].split('.')[0]) for f in checkpoints]
        latest_step = max(steps)
        latest_checkpoint = f"{model_name}_{latest_step}.pth"
        checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)

        checkpoint = torch.load(checkpoint_path, map_location=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        if hasattr(self, 'module'):
            self.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.load_state_dict(checkpoint['model_state_dict'])
        step = checkpoint['step']
        print(f" [*] Loaded latest checkpoint '{latest_checkpoint}' (step {step})")
        return True, step

    def quantize_angle(self, angle, train=True):
        """
        将角度进行量化处理
        - angle: 输入角度
        - train: 是否在训练阶段
        """
        assert np.max(angle) <= 2 * self.grid_num and np.min(angle) >= 0
        if train:
            grid_angle = np.floor(angle) + np.random.randint(low=0, high=2, size=angle.shape)
        else:
            grid_angle = np.around(angle)
        grid_angle = np.clip(grid_angle, 0, 2 * self.grid_num)
        rest_angle = angle - grid_angle.astype(np.float32)
        return grid_angle.astype(np.int32), rest_angle.astype(np.float32)

    def quantize_loc(self, loc, train=True):
        """
        对二维位置坐标 (x, y) 进行量化
        loc: 形状 (..., 2)，最后一维是 [x, y]
        train: 是否训练阶段（训练时加入随机量化，测试时使用确定量化）
        """

        # 拆出 x, y 分量
        loc_x = loc[..., 0]
        loc_y = loc[..., 1]

        # 1. 范围检查（分别对 x, y 做）
        assert np.max(loc_x) < self.x_location_num + 1 and np.min(loc_x) >= 0
        assert np.max(loc_y) < self.y_location_num + 1 and np.min(loc_y) >= 0

        # 2. X 方向量化
        if train:
            grid_x = np.floor(loc_x) + np.random.randint(0, 2, size=loc_x.shape)
        else:
            grid_x = np.around(loc_x)
        grid_x = np.clip(grid_x, 0, self.x_location_num)
        rest_x = loc_x - grid_x.astype(np.float32)

        # 3. Y 方向量化
        if train:
            grid_y = np.floor(loc_y) + np.random.randint(0, 2, size=loc_y.shape)
        else:
            grid_y = np.around(loc_y)
        grid_y = np.clip(grid_y, 0, self.y_location_num)
        rest_y = loc_y - grid_y.astype(np.float32)

        # 4. 合并回 (x, y) 形式
        grid_loc = np.stack([grid_x, grid_y], axis=-1).astype(np.int32)
        rest_loc = np.stack([rest_x, rest_y], axis=-1).astype(np.float32)

        return grid_loc, rest_loc
    
    def test(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        could_load, _ = self.load()
        if not could_load:
            raise RuntimeError("Model checkpoint could not be loaded.")

        # # 遍历每个测试图像生成结果
        # num_ins = self.data_loader.get_num_ins()
        # b_sz = 200

        # 启用扩散细化
        self.use_diffusion = False
        # self.eval()
        
        num_ins = self.data_loader.get_num_ins()
        b_sz = 50

        count = 0
        start_time = time.time()

        for i in range(num_ins):
            imgs, poses = self.data_loader.get_all_test(i)

            locs = poses[:, 0:2]
            angles = poses[:, 2]
            angles /= (180.0 / self.grid_num)
            locs /= self.xy_scale

            # 将角度和位置量化为网格
            grid_angles, rest_angles = self.quantize_angle(angles, train=False)
            grid_locs, rest_locs = self.quantize_loc(locs, train=False)

            num_img = len(imgs)
            num_batch = math.ceil(float(num_img) / b_sz)

            all_psnr=0
            all_ssim=0
            all_lpips=0
            # 生成图像并保存
            for k in range(num_batch):
                start = k * b_sz
                end = min(num_img, (k+1) * b_sz)
                cur_img = imgs[start: end]
                cur_grid_angles = grid_angles[start: end]
                cur_rest_angles = rest_angles[start: end]
                cur_grid_locs = grid_locs[start: end]
                cur_rest_locs = rest_locs[start: end]
                cur_idx_in = np.array([i] * (end - start), dtype=np.int)

                in_ins_idx = torch.tensor(cur_idx_in, dtype=torch.int32)
                in_grid_angle0 = torch.tensor(cur_grid_angles, dtype=torch.int32)
                in_rest_angle0 = torch.tensor(cur_rest_angles, dtype=torch.float32)
                in_grid_angle1 = torch.tensor(cur_grid_locs, dtype=torch.int32)
                in_rest_angle1 = torch.tensor(cur_rest_locs, dtype=torch.float32)
                input_date=[
                    in_ins_idx,
                    in_grid_angle0,
                    in_rest_angle0,
                    in_grid_angle1,
                    in_rest_angle1
                ]
                input_date = [item.to("cuda:2") for item in input_date]

                # re_img = self.get_re_img(input_date)
                # re_img = re_img.detach().cpu().numpy().transpose(0,2,3,1)
                # 生成图像（会自动使用扩散细化）
                with torch.no_grad():
                    re_img = self.get_re_img(input_date)
                    re_img = re_img.detach().cpu().numpy().transpose(0,2,3,1)

                if count % 100 == 0:
                    print(count, time.time() - start_time)
                count += 1

                # 保存重建的图像
                # save_images(re_img[:64], os.path.join(save_path, 'test_recons_dif.png'))
                # save_images(cur_img[:64], os.path.join(save_path, 'test_ori.png'))

                re_img=np.clip(re_img, -1, 1)
                cur_img=np.clip(cur_img, -1, 1)
                # 保存重建的图像
                # re_img = (re_img + 1.0) / 2.0
                # re_img = np.clip(re_img, 0, 1)  # [0,1]

                # re_img = (re_img * 255).astype(np.uint8)

                # for idx in range(re_img.shape[0]):
                #     img = re_img[idx]

                #     Image.fromarray(img).save(
                #         os.path.join(save_path, f"mp3d_diff_re_rgb_{idx}.png")
                #     )

                # cur_img = (cur_img + 1.0) / 2.0
                # cur_img = np.clip(cur_img, 0, 1)  # [0,1]
                # cur_img = (cur_img * 255).astype(np.uint8)

                # for idx in range(cur_img.shape[0]):
                #     img = cur_img[idx]

                #     Image.fromarray(img).save(
                #         os.path.join(save_path, f"mp3d_diff_ori_rgb_{idx}.png")
                #     )
                
                # #计算psnr
                # print(re_img.min()," ",re_img.max())
                # print(cur_img.min()," ",cur_img.max())
                recons_psnr = np.mean(calculate_psnr(re_img, cur_img))
                all_psnr+=recons_psnr
                
                recons_ssim = np.mean(calculate_ssim(re_img, cur_img))
                all_ssim+=recons_ssim

                recons_lpips = np.mean(calculate_lpips(re_img,cur_img))
                all_lpips+=recons_lpips
                
            print(num_batch)
            print("psnr:",all_psnr/num_batch)
            print("ssim:",all_ssim/num_batch)
            print("lpips:",all_lpips/num_batch)

    def test_self(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        could_load, _ = self.load()
        if not could_load:
            raise RuntimeError("Model checkpoint could not be loaded.")

        # # 遍历每个测试图像生成结果
        # num_ins = self.data_loader.get_num_ins()
        # b_sz = 200

        # 启用扩散细化
        self.use_diffusion = False
        # self.eval()
        
        num_ins = self.data_loader.get_num_ins()
        b_sz = 50

        count = 0
        start_time = time.time()

        for i in range(num_ins):
            # imgs, poses = self.data_loader.get_all_test(i)
            # locs = poses[:, 0:2]
            # angles = poses[:, 2]
            locs = [
                [0.2, 0.2],
                [0.2, 0.2],
                [0.2, 0.2],
                [0.2, 0.2],
                [0.2, 0.2],
                [0.2, 0.2]
            ]
            angles = [
                0.0, 60.0, 120.0, 180, 240.0, 300.0
            ]
            # 将 locs 和 angles 转换为 NumPy 数组
            locs = np.array(locs)
            angles = np.array(angles)
            angles /= (180.0 / self.grid_num)
            locs /= self.xy_scale

            # 将角度和位置量化为网格
            grid_angles, rest_angles = self.quantize_angle(angles, train=False)
            grid_locs, rest_locs = self.quantize_loc(locs, train=False)

            num_img = len(angles)
            num_batch = math.ceil(float(num_img) / b_sz)

            # 生成图像并保存
            for k in range(num_batch):
                start = k * b_sz
                end = min(num_img, (k+1) * b_sz)
                # cur_img = imgs[start: end]
                cur_grid_angles = grid_angles[start: end]
                cur_rest_angles = rest_angles[start: end]
                cur_grid_locs = grid_locs[start: end]
                cur_rest_locs = rest_locs[start: end]
                cur_idx_in = np.array([i] * (end - start), dtype=np.int)

                in_ins_idx = torch.tensor(cur_idx_in, dtype=torch.int32)
                in_grid_angle0 = torch.tensor(cur_grid_angles, dtype=torch.int32)
                in_rest_angle0 = torch.tensor(cur_rest_angles, dtype=torch.float32)
                in_grid_angle1 = torch.tensor(cur_grid_locs, dtype=torch.int32)
                in_rest_angle1 = torch.tensor(cur_rest_locs, dtype=torch.float32)
                input_date=[
                    in_ins_idx,
                    in_grid_angle0,
                    in_rest_angle0,
                    in_grid_angle1,
                    in_rest_angle1
                ]
                input_date = [item.to("cuda:2") for item in input_date]

                # re_img = self.get_re_img(input_date)
                # re_img = re_img.detach().cpu().numpy().transpose(0,2,3,1)
                # 生成图像（会自动使用扩散细化）
                with torch.no_grad():
                    re_img = self.get_re_img(input_date)
                    re_img = re_img.detach().cpu().numpy().transpose(0,2,3,1)

                if count % 100 == 0:
                    print(count, time.time() - start_time)
                count += 1

                # 保存重建的图像
                # save_images(re_img[:64], os.path.join(save_path, '{}_diff_re_self_round.png'.format(i)))
                # save_images(cur_img[:64], os.path.join(save_path, '{}_ori_self.png'.format(i)))
                # print(re_img.min()," ",re_img.max())
                re_img = (re_img + 1.0) / 2.0
                re_img = np.clip(re_img, 0, 1)  # [0,1]

                re_img = (re_img * 255).astype(np.uint8)

                for idx in range(re_img.shape[0]):
                    img = re_img[idx]

                    Image.fromarray(img).save(
                        os.path.join(save_path, f"ori_self_round_{idx}.png")
                    )

    def test_self_video(self, save_path, fps=30, num_frames=360):
        import os
        import math
        import time
        import numpy as np
        import torch
        import cv2

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        could_load, _ = self.load()
        if not could_load:
            raise RuntimeError("Model checkpoint could not be loaded.")

        self.use_diffusion = True

        num_ins = self.data_loader.get_num_ins()
        b_sz = 50
        count = 0
        start_time = time.time()

        for i in range(num_ins):
            # Slow 360-degree orbit
            locs = np.full((num_frames, 2), 0.2, dtype=np.float32)
            angles = np.linspace(0.0, 360.0, num_frames, endpoint=False, dtype=np.float32)

            angles = angles / (180.0 / self.grid_num)
            locs = locs / self.xy_scale

            grid_angles, rest_angles = self.quantize_angle(angles, train=False)
            grid_locs, rest_locs = self.quantize_loc(locs, train=False)

            num_img = len(angles)
            num_batch = math.ceil(float(num_img) / b_sz)

            video_writer = None
            video_path = None

            for k in range(num_batch):
                start = k * b_sz
                end = min(num_img, (k + 1) * b_sz)

                cur_grid_angles = grid_angles[start:end]
                cur_rest_angles = rest_angles[start:end]
                cur_grid_locs = grid_locs[start:end]
                cur_rest_locs = rest_locs[start:end]
                cur_idx_in = np.array([i] * (end - start), dtype=np.int32)

                in_ins_idx = torch.tensor(cur_idx_in, dtype=torch.int32)
                in_grid_angle0 = torch.tensor(cur_grid_angles, dtype=torch.int32)
                in_rest_angle0 = torch.tensor(cur_rest_angles, dtype=torch.float32)
                in_grid_angle1 = torch.tensor(cur_grid_locs, dtype=torch.int32)
                in_rest_angle1 = torch.tensor(cur_rest_locs, dtype=torch.float32)

                input_data = [
                    in_ins_idx,
                    in_grid_angle0,
                    in_rest_angle0,
                    in_grid_angle1,
                    in_rest_angle1
                ]
                input_data = [item.to("cuda:2") for item in input_data]

                with torch.no_grad():
                    re_img = self.get_re_img(input_data)
                    re_img = re_img.detach().cpu().numpy().transpose(0, 2, 3, 1)

                if count % 100 == 0:
                    print(count, time.time() - start_time)
                count += 1

                # [-1, 1] -> [0, 255]
                re_img = (re_img + 1.0) / 2.0
                re_img = np.clip(re_img, 0.0, 1.0)
                re_img = (re_img * 255).astype(np.uint8)

                if video_writer is None:
                    h, w = re_img.shape[1], re_img.shape[2]
                    candidates = [
                        (f"self_video_{i}.mp4", "mp4v"),
                        (f"self_video_{i}.avi", "XVID"),
                        (f"self_video_{i}.avi", "MJPG"),
                    ]

                    for filename, codec in candidates:
                        cur_video_path = os.path.join(save_path, filename)
                        fourcc = cv2.VideoWriter_fourcc(*codec)
                        cur_writer = cv2.VideoWriter(cur_video_path, fourcc, fps, (w, h))
                        if cur_writer.isOpened():
                            video_writer = cur_writer
                            video_path = cur_video_path
                            print("Use video codec:", codec)
                            break
                        cur_writer.release()

                    if video_writer is None:
                        raise RuntimeError("Failed to open any video writer (mp4v/XVID/MJPG)")

                for idx in range(re_img.shape[0]):
                    frame = re_img[idx]
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    video_writer.write(frame_bgr)

            if video_writer is not None:
                video_writer.release()
                print("Saved video to:", video_path)

        print("Total time:", time.time() - start_time)

    def train(self):
        torch.autograd.set_detect_anomaly(True) 
        # 检查是否可以加载检查点
        could_load, checkpoint_counter = self.load()
        if could_load:
            print(" [*] Load SUCCESS")
            count = checkpoint_counter
        else:
            print(" [!] Load failed...")
            count = 0

        # for name, param in self.named_parameters():
        #     if param.requires_grad:
        #         print(f"Parameter name: {name}, shape: {param.shape}")
        
        # #定义解码器和旋转的优化器
        # self.update_dec = torch.optim.Adam(self.dec_var, lr=self.lr, betas=(self.beta1, 0.999))
        # self.update_rot = torch.optim.Adam(self.rot_var, lr=self.update_step_sz, betas=(self.beta1, 0.999))
        # 修改优化器以包含所有参数
        self.optimizer = torch.optim.Adam(
            self.all_trainable_params, 
            lr=self.lr, 
            betas=(self.beta1, 0.999)
        )
        
        # 学习率调度器
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, step_size=1000, gamma=0.95
        )
        
        start_time = time.time()
        bsz = 3000
        avg_rot_view = 0.0
        avg_rot_loc = 0.0
        avg_B_rot = 0.0
        avg_recons = 0.0

        # 渐进式启用扩散训练
        diffusion_start_iter = 30000  # 原本2000次迭代后开始训练扩散模型

        print("Start training...")

        for epoch in range(self.epoch):
            cur_ins_idx = np.zeros(self.nins_per_batch, dtype=np.int32)#

            cur_img0 = []
            cur_img1 = []
            cur_pos0 = []
            cur_pos1 = []

            # load in image data and their corresponding pose
            for idx in cur_ins_idx:
                tmp_img, tmp_pos = self.data_loader.get_item(idx, self.npair_per_ins, 'train', use_all=False)
                tmp_img = np.reshape(tmp_img, (self.npair_per_ins, 2, self.im_h, self.im_w, self.channel))
                tmp_pos = np.reshape(tmp_pos, (self.npair_per_ins, 2, 3))
                cur_img0.append(tmp_img[:, 0])
                cur_img1.append(tmp_img[:, 1])
                cur_pos0.append(tmp_pos[:, 0])
                cur_pos1.append(tmp_pos[:, 1])
            cur_img0 = np.concatenate(cur_img0, axis = 0)
            cur_img1 = np.concatenate(cur_img1, axis = 0)
            cur_pos0 = np.concatenate(cur_pos0, axis = 0)
            cur_pos1 = np.concatenate(cur_pos1, axis = 0)
            cur_angle0 = cur_pos0[:, 2]
            cur_angle1 = cur_pos1[:, 2]
            cur_loc0 = cur_pos0[:, 0:2]
            cur_loc1 = cur_pos1[:, 0:2]

            cur_angle0 /= (180.0 / self.grid_num)
            cur_angle1 /= (180.0 / self.grid_num)
            cur_loc0 /= self.xy_scale
            cur_loc1 /= self.xy_scale

            cur_ins_idx = np.reshape(np.tile(np.expand_dims(cur_ins_idx, axis=-1), (1, self.npair_per_ins)), (-1))
            #cur_ins_idx = np.zeros(self.nins_per_batch * self.npair_per_ins, dtype=np.int32)#

            # randomly sample pose data to help training the pose rotation loss
            add_angle0 = np.random.uniform(low=0.0, high=2 * self.grid_num - 1.0, size=(bsz))
            add_angle1 = add_angle0 + np.random.uniform(low=0.5, high=1.0, size=(bsz))
            add_angle1 = np.clip(add_angle1, 0.0, 2 * self.grid_num)
            add_x0 = np.random.uniform(low=1.0, high=self.x_location_num - 1.0, size=(bsz, 1))
            add_y0 = np.random.uniform(low=1.0, high=self.y_location_num - 1.0, size=(bsz, 1))
            tmp_direction = np.random.randint(low=0.0, high=self.num_B_loc + 1, size=(bsz, 1)).astype(np.float32) / self.num_B_loc * 2 * np.pi
            tmp_r = np.random.uniform(0.0, 2.2, size=(bsz, 1))
            add_dx = tmp_r * np.cos(tmp_direction)
            add_dy = tmp_r * np.sin(tmp_direction)
            add_x1 = add_x0 + add_dx
            add_x1 = np.clip(add_x1, 0.0, self.x_location_num)
            add_y1 = add_y0 + add_dy
            add_y1 = np.clip(add_y1, 0.0, self.y_location_num)
            add_loc0 = np.concatenate([add_x0, add_y0], axis=-1)
            add_loc1 = np.concatenate([add_x1, add_y1], axis=-1)

            cur_grid_angle0, cur_rest_angle0 = self.quantize_angle(cur_angle0)
            cur_grid_angle1, cur_rest_angle1 = self.quantize_angle(cur_angle1)
            add_grid_angle0, add_rest_angle0 = self.quantize_angle(add_angle0)
            add_grid_angle1, add_rest_angle1 = self.quantize_angle(add_angle1)
            cur_grid_loc0, cur_rest_loc0 = self.quantize_loc(cur_loc0)
            cur_grid_loc1, cur_rest_loc1 = self.quantize_loc(cur_loc1)
            add_grid_loc0, add_rest_loc0 = self.quantize_loc(add_loc0)
            add_grid_loc1, add_rest_loc1 = self.quantize_loc(add_loc1)
            
            #预处理
            in_image0 = torch.tensor(cur_img0, dtype=torch.float32).permute(0, 3, 1, 2)
            in_image1 = torch.tensor(cur_img1, dtype=torch.float32).permute(0, 3, 1, 2)
            in_ins_idx = torch.tensor(cur_ins_idx, dtype=torch.int32)
            in_grid_angle0 = torch.tensor(cur_grid_angle0, dtype=torch.int32)
            in_rest_angle0 = torch.tensor(cur_rest_angle0, dtype=torch.float32)
            in_grid_angle1 = torch.tensor(cur_grid_angle1, dtype=torch.int32)
            in_rest_angle1 = torch.tensor(cur_rest_angle1, dtype=torch.float32)
            add_grid_angle0 = torch.tensor(add_grid_angle0, dtype=torch.int32)
            add_rest_angle0 = torch.tensor(add_rest_angle0, dtype=torch.float32)
            add_grid_angle1 = torch.tensor(add_grid_angle1, dtype=torch.int32)
            add_rest_angle1 = torch.tensor(add_rest_angle1, dtype=torch.float32)
            in_grid_location0 = torch.tensor(cur_grid_loc0, dtype=torch.int32)
            in_grid_location1 = torch.tensor(cur_grid_loc1, dtype=torch.int32)
            in_rest_location0 = torch.tensor(cur_rest_loc0, dtype=torch.float32)
            in_rest_location1 = torch.tensor(cur_rest_loc1, dtype=torch.float32)
            add_grid_location0 = torch.tensor(add_grid_loc0, dtype=torch.int32)
            add_grid_location1 = torch.tensor(add_grid_loc1, dtype=torch.int32)
            add_rest_location0 = torch.tensor(add_rest_loc0, dtype=torch.float32)
            add_rest_location1 = torch.tensor(add_rest_loc1, dtype=torch.float32)

            # 输入数据
            input_date=[
                in_image0,
                in_image1,
                in_ins_idx,
                in_grid_angle0,
                in_rest_angle0,
                in_grid_angle1,
                in_rest_angle1,
                add_grid_angle0,
                add_rest_angle0,
                add_grid_angle1,
                add_rest_angle1,
                in_grid_location0,
                in_grid_location1,
                in_rest_location0,
                in_rest_location1,
                add_grid_location0,
                add_grid_location1,
                add_rest_location0,
                add_rest_location1
            ]
            input_date = [item.to("cuda:2") for item in input_date]
            
            # for _ in range(self.update_step):
            #     self.update_rot.zero_grad()
            #     _,_,_,_,_,_,total_rot_loss = self.forward(input_date)
            #     total_rot_loss.backward()
            #     # # 检查梯度
            #     # print("start1:")
            #     # for name, param in self.named_parameters():
            #     #     if param.grad is not None:
            #     #         grad_mean = param.grad.mean().item()
            #     #         grad_std = param.grad.std().item()
            #     #         print(f"{name}: Gradient mean={grad_mean:.6f}, std={grad_std:.6f}")
            #     #     else:
            #     #         print(f"{name}: Gradient is None")
            #     self.update_rot.step()
            #     torch.cuda.empty_cache() 

            # self.update_dec.zero_grad()              
            # rot_loss_loc, rot_loss_view, recons_loss, B_rot_loss, re_img0, re_img1,_ = self.forward(input_date)
            # recons_loss.backward()
            # # # 检查梯度
            # # print("start2:")
            # # for name, param in self.named_parameters():
            # #     if param.grad is not None:
            # #         grad_mean = param.grad.mean().item()
            # #         grad_std = param.grad.std().item()
            # #         print(f"{name}: Gradient mean={grad_mean:.6f}, std={grad_std:.6f}")
            # #     else:
            # #         print(f"{name}: Gradient is None") 
            # self.update_dec.step()
            # torch.cuda.empty_cache() 

            # # 计算平均 PSNR 并输出日志
            # re_img0 = re_img0.detach().cpu().numpy().transpose(0,2,3,1)
            # re_img1 = re_img1.detach().cpu().numpy().transpose(0,2,3,1)
            # re_img = np.concatenate([np.expand_dims(re_img0, axis = 1), np.expand_dims(re_img1, axis = 1)], axis = 1)
            # re_img = np.reshape(re_img, (self.nins_per_batch * self.nimg_per_ins, self.im_sz, self.im_sz, self.channel))
            # cur_img = np.concatenate([np.expand_dims(cur_img0, axis = 1), np.expand_dims(cur_img1, axis = 1)], axis = 1)
            # cur_img = np.reshape(cur_img, (self.nins_per_batch * self.nimg_per_ins, self.im_sz, self.im_sz, self.channel))
            # recons_psnr = np.mean(calculate_psnr(re_img, cur_img))
            # avg_rot_loc += rot_loss_loc / self.print_iter
            # avg_rot_view += rot_loss_view / self.print_iter
            # avg_B_rot += B_rot_loss / self.print_iter
            # avg_recons += recons_loss / self.print_iter

            # if count % self.print_iter == 0:
            #     print(f'Epoch {epoch}, Iteration {0}, Time {time.time() - start_time:.3f}, '
            #         f'rot_loc {avg_rot_loc * self.rot_reg_weight:.3f}, '
            #         f'rot_view {avg_rot_view * self.rot_reg_weight:.3f}, '
            #         f'rot_B {avg_B_rot * 100:.3f}, recons_loss {avg_recons:.3f}, psnr {recons_psnr:.2f}')
            #     avg_rot_loc, avg_rot_view, avg_B_rot, avg_recons = 0.0, 0.0, 0.0, 0.0

            # if count % (self.print_iter * 4) == 0: 
            #     save_images(cur_img[:100], os.path.join(self.sample_dir, 'ori{:06d}.png'.format(count)))
            #     save_images(re_img[:100], os.path.join(self.sample_dir, 'recons0_img{:06d}.png'.format(count)))

            # if count % (self.print_iter * 6) == 0 and count != 0:
            #     self.save(count)
            
            # # if count==50:
            # #     break
            
            # torch.cuda.empty_cache()
            # count += 1 

            # 训练步骤
            self.optimizer.zero_grad()
            
            # 前向传播
            rot_loss_loc, rot_loss_view, recons_loss, B_rot_loss, re_img0, re_img1, total_loss = self.forward(input_date)
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.all_trainable_params, max_norm=1.0)
            
            # 优化器步骤
            self.optimizer.step()
            self.scheduler.step()
            
            # 渐进式启用扩散训练
            if count >= diffusion_start_iter and not self.use_diffusion:
                # print(f"Enabling diffusion training at iteration {count}")
                self.use_diffusion = True
            
            self.writer.add_scalar('Recons_Loss',recons_loss,count)

            Rot_loss = self.rot_reg_weight * (rot_loss_loc + rot_loss_view) + self.B_reg_weight * B_rot_loss 
            self.writer.add_scalar('Rot_Loss',Rot_loss,count)
            # 打印日志和保存（保持不变）
            if count % self.print_iter == 0:
                # 计算PSNR等指标
                re_img0_np = re_img0.detach().cpu().numpy().transpose(0,2,3,1)
                re_img1_np = re_img1.detach().cpu().numpy().transpose(0,2,3,1)
                # cur_img0_np = input_date[0].detach().cpu().numpy().transpose(0,2,3,1)
                # cur_img1_np = input_date[1].detach().cpu().numpy().transpose(0,2,3,1)
                cur_img0_np = cur_img0
                cur_img1_np = cur_img1
                
                recons_psnr0 = np.mean(calculate_psnr(re_img0_np, cur_img0_np))
                recons_psnr1 = np.mean(calculate_psnr(re_img1_np, cur_img1_np))
                avg_psnr = (recons_psnr0 + recons_psnr1) / 2

                self.writer.add_scalar('PSNR',avg_psnr,count)
                
                print(f'Epoch {epoch}, Iteration {count}, Time {time.time() - start_time:.3f}, '
                    f'PSNR {avg_psnr:.2f}, Recons Loss {recons_loss.item():.4f}, '
                    f'Diffusion Enabled: {self.use_diffusion}')
                
                # 保存样本图像
                if count % (self.print_iter * 20) == 0: #4
                    save_images(cur_img0_np[:64], os.path.join(self.sample_dir, f'ori_{count:06d}.png'))
                    save_images(re_img0_np[:64], os.path.join(self.sample_dir, f'recons_{count:06d}.png'))
            
            # 保存检查点
            if count % (self.print_iter * 10) == 0 and count != 0:
                self.save(count)
            
            count += 1
            torch.cuda.empty_cache()

        self.writer.close()
        

#########################################  config  #########################################

def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'

# 参数解析
parser = argparse.ArgumentParser()
# training parameters
parser.add_argument('--epoch', type=int, default=120000, help='Number of epochs to train')
parser.add_argument('--nins_per_batch', type=int, default=1, help='Number of different instances in one batch')
# parser.add_argument('--nimg_per_ins', type=int, default=50, help='Number of images chosen for one instance in one batch, since we use pair of data, should be multiple of 2')
parser.add_argument('--nimg_per_ins', type=int, default=50, help='Number of images chosen for one instance in one batch, since we use pair of data, should be multiple of 2')
parser.add_argument('--print_iter', type=int, default=50, help='Number of iterations between printout')#500
parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')  # TODO was 0.003
parser.add_argument('--beta1', type=float, default=0.9, help='Beta1 in Adam optimizer')
parser.add_argument('--gpu', type=str, default='0', help='Which gpu to use')
parser.add_argument('--update_step', type=int, default=2, help='Number of inference steps in Langevin')
parser.add_argument('--update_step_sz', type=float, default=1e-2, help='Step size for learning camera pose representation')
parser.add_argument('--train', type=boolean_string, default=False, help="Whether we are in train mode or test mode")
# weight of different losses
parser.add_argument('--recons_weight', type=float, default=0.01, help='Reconstruction loss weight')
parser.add_argument('--B_reg_weight', type=float, default=0.8, help='Regularize the rotation of B')
parser.add_argument('--rot_reg_weight', type=float, default=100.0, help='Regularization weight for whether vectors agree with each other')  # 90
# structure parameters
parser.add_argument('--num_block', type=int, default=6, help='Number of blocks in the representation')
parser.add_argument('--block_size', type=int, default=16, help='Number of neurons per block')
parser.add_argument('--grid_num', type=int, default=18, help='Number of grid angles')
parser.add_argument('--grid_angle', type=float, default=np.pi / 18, help='Size of one angle grid')
parser.add_argument('--num_B_loc', type=int, default=144, help='Number of head rotations')
parser.add_argument('--num_B_dtheta', type=int, default=5, help='Number of dtheta in head rotation regularization')
# parser.add_argument('--location_num', type=int, default=40, help='Number of location grids')
# parser.add_argument('--location_length', type=float, default=2.0 / 40, help='Length of a grid')
parser.add_argument('--x_location_num', type=int, default=40, help='Number of location grids')
parser.add_argument('--x_location_length', type=float, default=2.0 / 40, help='Length of a grid')
parser.add_argument('--y_location_num', type=int, default=40, help='Number of location grids')
parser.add_argument('--y_location_length', type=float, default=2.0 / 40, help='Length of a grid')
# dataset parameters
# parser.add_argument('--im_sz', type=int, default=128, help='Size of image')
parser.add_argument('--im_w', type=int, default=128, help='width of image')
parser.add_argument('--im_h', type=int, default=128, help='height of image')
parser.add_argument('--channel', type=int, default=3, help='Number of channels in image')
parser.add_argument('--data_path', type=str, default='/shares/zhangtong/dataset/Simulated_data', help='Path for dataset')
parser.add_argument('--checkpoint_dir', type=str, default='./checkpoint_diff_simulated_data', help='Path for saving checkpoints')
parser.add_argument('--sample_dir', type=str, default='./sample_diff_simulated_data', help='Path for saving samples')

# 在FLAGS中添加扩散相关参数
parser.add_argument('--use_diffusion', type=boolean_string, default=False, help='Whether to use diffusion refinement')
parser.add_argument('--diffusion_steps', type=int, default=25, help='Number of diffusion steps during inference')
parser.add_argument('--diffusion_weight', type=float, default=0.1, help='Weight for diffusion loss')

FLAGS = parser.parse_args()

def main():
    # 设置 GPU 和随机种子
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

    torch.manual_seed(2345)
    np.random.seed(1608)

    # 检查目录是否存在
    if not os.path.exists(FLAGS.sample_dir):
        os.makedirs(FLAGS.sample_dir)
    if not os.path.exists(FLAGS.checkpoint_dir):
        os.makedirs(FLAGS.checkpoint_dir)

    # 初始化模型
    model = decoder_model(FLAGS)

    # # 检查是否有多个 GPU 并包装模型
    model.to("cuda:2")
    # model = nn.DataParallel(model, device_ids=[0, 1]).to("cuda:2")

    # 选择训练或测试模式
    if FLAGS.train:
        model.train() if not hasattr(model, "module") else model.module.train()
    else:
        # model.test('./diff_test_results') if not hasattr(model, "module") else model.module.test('./diff_test_results')
        # model.test_self('./nerf_test_results')
        model.test_self_video('./diff_test_results')

if __name__ == '__main__':
    main()