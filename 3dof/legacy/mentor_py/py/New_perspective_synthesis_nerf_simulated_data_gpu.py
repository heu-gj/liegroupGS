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

import re

class NumpyCompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # 如果 pickle 里写的是 numpy._core...，就把它映射到 numpy.core...
        if module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)
    
def load_meta_compat(meta_file):
    with open(meta_file, "rb") as f:
        return NumpyCompatUnpickler(f).load()

##########################################################################################
# build inference model upon learned vector representation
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
            chosen_idx = np.random.choice(len(keys), num_pair, replace=False)
            chosen_keys = []
            for idx in chosen_idx:
                chosen_keys.append(keys[idx])
            # # chosen_idx = np.random.choice(len(keys), num_pair, replace=False)
            # # chosen_keys = []
            # # for idx in chosen_idx:
            # #     cur_key0 = keys[idx]
            # #     chosen_keys.append(cur_key0)
            # #     gx, gy, gtheta = cur_key0
            # #     tmpc = 0
            # #     while True:
            # #         dx = np.random.randint(low=-1, high=2)
            # #         dy = np.random.randint(low=-1, high=2)
            # #         dtheta = np.random.randint(low=-15, high=22)
            # #         if dx == 0 and dy == 0 and dtheta == 0:
            # #             continue
            # #         ngx = gx + dx
            # #         ngy = gy + dy
            # #         ngtheta = gtheta + dtheta
            # #         tmpc += 1
            # #         assert tmpc < 10000
            # #         if (ngx, ngy, ngtheta) in keys:
            # #             chosen_keys.append((ngx, ngy, ngtheta))
            # #             break
            # # 先随机选 num_pair 个原点索引
            # anchor_indices = np.random.choice(len(keys), num_pair, replace=False)
            # chosen_keys = []

            # # 每个原点都要找到一个“最近”的邻居（通过随机扰动方式）
            # max_origin_changes = 50  # 每个原点最多换 50 次 origin，防止极端死循环

            # for anchor_i in anchor_indices:
            #     origin_i = anchor_i      # 当前使用的原点索引（可能会被换掉）
            #     origin_change_cnt = 0
            #     pair_found = False

            #     while not pair_found and origin_change_cnt < max_origin_changes:
            #         cur_key0 = keys[origin_i]   # (gx, gy, gtheta)
            #         gx, gy, gtheta = cur_key0

            #         tmpc = 0
            #         max_local_trials = 10000    # 对当前原点，最多随机尝试 10000 次邻居

            #         while tmpc < max_local_trials:
            #             dx = np.random.randint(low=-1, high=2)
            #             dy = np.random.randint(low=-1, high=2)
            #             dtheta = np.random.randint(low=-15, high=22)

            #             # 完全没变化就跳过
            #             if dx == 0 and dy == 0 and dtheta == 0:
            #                 continue

            #             ngx = gx + dx
            #             ngy = gy + dy
            #             ngtheta = gtheta + dtheta
            #             candidate_key = (ngx, ngy, ngtheta)

            #             if candidate_key in keys_set:
            #                 # 找到一组：当前原点 + 邻居
            #                 chosen_keys.append(cur_key0)
            #                 chosen_keys.append(candidate_key)
            #                 pair_found = True
            #                 break

            #             tmpc += 1

            #         # 本原点附近没找到邻居，就换一个新的原点再试
            #         if not pair_found:
            #             origin_change_cnt += 1
            #             origin_i = np.random.randint(0, len(keys))

            #     # 理论上你的数据“基本能保证能找到最近的”，这里一般不会触发
            #     if not pair_found:
            #         print(f"[WARN] failed to find neighbor for anchor {keys[anchor_i]}, "
            #             f"falling back to random pairing.")
            #         # 兜底：随机配一个（很少用到）
            #         rand_i = np.random.randint(0, len(keys))
            #         chosen_keys.append(keys[anchor_i])
            #         chosen_keys.append(keys[rand_i])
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
        np.random.seed(1620)#1620
        # load in all the testing data at one time
        s = self.scenes[idx]
        meta_file = os.path.join(s, 'test_meta.json')
        # with open(meta_file, "rb") as f:
        #     data_dict = pickle.load(f)
        #     keys = list(data_dict.keys())
        data_dict = load_meta_compat(meta_file)
        keys = list(data_dict.keys())

        # img_list = []
        # pos_list = []
        # # for key in keys:
        # #     for file, pos in data_dict[key]:
        # #         image_path = os.path.join(s, file)
        # #         img = load_rgb(image_path, self.im_sz)
        # #         img_list.append(img)
        # #         pos_list.append(pos)
        # for i in range(16):#
        #     id=np.random.choice(len(keys))#
        #     points = data_dict[keys[id]]#
        #     pid = np.random.choice(len(points))#
        #     file, pos = points[pid]#
        #     image_path = os.path.join(s, file)#
        #     img = load_rgb(image_path, self.im_w, self.im_h)#
        #     print(str(i)+" "+image_path)#
        #     img_list.append(img)#
        #     pos_list.append(pos)#

        # img_list = np.array(img_list)
        # pos_list = np.array(pos_list)

        # return img_list, pos_list
        
        img_list = []
        pos_list = []
        for i in range(3):
            # 随机选一个
            chosen_idx = np.random.choice(len(keys))

            # 读取 (file, pos)
            file, pos = data_dict[keys[chosen_idx]]

            image_path = os.path.join(s, file)
            img = load_rgb(image_path, self.im_w, self.im_h)

            img_list.append(img)
            pos_list.append(pos)
        img_list = np.array(img_list)
        pos_list = np.array(pos_list)

        return img_list, pos_list
        
######################################### nerf model ##########################################
# class NeRFMLP(nn.Module):
#     def __init__(self, pos_dim, dir_dim, D=8, W=256, skips=(4,)):
#         super().__init__()
#         self.skips = skips
#         self.W = W

#         input_dim = pos_dim

#         self.pts_linears = nn.ModuleList(
#             [nn.Linear(input_dim, W)] +
#             [nn.Linear(W + input_dim if i in skips else W, W)
#              for i in range(1, D)]
#         )

#         self.sigma_linear = nn.Linear(W, 1)
#         self.feature_linear = nn.Linear(W, W)

#         self.view_linear = nn.Linear(W + dir_dim, W // 2)
#         self.rgb_linear = nn.Linear(W // 2, 3)

#     def forward(self, x_enc, d_enc):
#         h = x_enc
#         for i, layer in enumerate(self.pts_linears):
#             if i in self.skips:
#                 h = torch.cat([x_enc, h], dim=-1)
#             h = F.relu(layer(h))

#         sigma = F.softplus(self.sigma_linear(h))
#         feat = self.feature_linear(h)

#         h = torch.cat([feat, d_enc], dim=-1)
#         h = F.relu(self.view_linear(h))
#         rgb = torch.sigmoid(self.rgb_linear(h))

#         return rgb, sigma
class NeRFMLP(nn.Module):
    def __init__(self, pos_dim, dir_dim, loc_cond_dim=8, view_cond_dim=16, D=8, W=256, skips=(4,)):
        super().__init__()
        self.skips = skips
        self.W = W
        self.loc_cond_dim = loc_cond_dim
        self.view_cond_dim = view_cond_dim

        self.pts_linears = nn.ModuleList(
            [nn.Linear(pos_dim, W)] +
            [nn.Linear(W + pos_dim if i in skips else W, W)
             for i in range(1, D)]
        )

        self.sigma_linear = nn.Linear(W, 1)
        self.feature_linear = nn.Linear(W, W)

        # v_loc: weak FiLM on shared feature before branch
        self.loc_gamma = nn.Linear(loc_cond_dim, W)
        self.loc_beta = nn.Linear(loc_cond_dim, W)

        # v_view: weak FiLM on color feature only
        self.view_gamma = nn.Linear(view_cond_dim, W)
        self.view_beta = nn.Linear(view_cond_dim, W)

        self.view_linear = nn.Linear(W + dir_dim, W // 2)
        self.rgb_linear = nn.Linear(W // 2, 3)

    def forward(self, x_enc, d_enc, loc_cond=None, view_cond=None, loc_scale=0.0, view_scale=0.0):
        h = x_enc
        inject_idx = len(self.pts_linears) - 2   # 倒数第二层后注入 v_loc

        for i, layer in enumerate(self.pts_linears):
            if i in self.skips:
                h = torch.cat([x_enc, h], dim=-1)
            h = F.relu(layer(h))

            # weak v_loc FiLM on shared high-level feature
            if (i == inject_idx) and (loc_cond is not None) and (loc_scale > 0):
                gamma = torch.tanh(self.loc_gamma(loc_cond))
                beta = torch.tanh(self.loc_beta(loc_cond))
                h = h * (1.0 + loc_scale * gamma) + loc_scale * beta

        sigma = F.softplus(self.sigma_linear(h))
        feat = self.feature_linear(h)

        # weak v_view FiLM on color feature only
        if (view_cond is not None) and (view_scale > 0):
            gamma_view = torch.tanh(self.view_gamma(view_cond))
            beta_view = torch.tanh(self.view_beta(view_cond))
            feat = feat * (1.0 + view_scale * gamma_view) + view_scale * beta_view

        h_rgb = torch.cat([feat, d_enc], dim=-1)
        h_rgb = F.relu(self.view_linear(h_rgb))
        rgb = torch.sigmoid(self.rgb_linear(h_rgb))

        return rgb, sigma

class nerf_model(nn.Module):
    def __init__(self, args):
        super().__init__()

        self.im_h = args.im_h
        self.im_w = args.im_w
        self.fx = args.focal
        self.fy = args.focal
        self.cx = self.im_w / 2.0
        self.cy = self.im_h / 2.0

        self.N_rays = args.N_rays
        self.N_samples = args.N_samples
        self.N_importance = args.N_importance
        self.near = args.near
        self.far = args.far
        self.perturb = args.perturb
        self.use_white_bkgd = args.use_white_bkgd

        # 采集脚本打印出来的相机世界高度
        self.cam_height = 1.8244

        # positional encoding 维度
        # L=10 -> 3 * 2 * 10 = 60
        # L=4  -> 3 * 2 * 4  = 24
        # self.nerf_coarse = NeRFMLP(pos_dim=60+96, dir_dim=24+96, D=8, W=256, skips=(4,))
        # self.nerf_fine   = NeRFMLP(pos_dim=60+96, dir_dim=24+96, D=8, W=256, skips=(4,))
        # condition dims
        self.loc_cond_dim = 8
        self.loc_cond_dim_fine = 8
        self.view_cond_dim = 8
        self.view_cond_dim_fine = 4

        # weak FiLM strengths
        # self.loc_scale_coarse = 0.03
        # self.view_scale_coarse = 0.05
        # self.loc_scale_fine = 0.01
        # self.view_scale_fine = 0.02
        self.loc_scale_coarse = 0.3
        self.view_scale_coarse = 0.5
        self.loc_scale_fine = 0.1
        self.view_scale_fine = 0.2

        # v_loc -> shared feature
        self.loc_proj = nn.Linear(96, self.loc_cond_dim)

        # v_view -> color feature only
        self.view_proj = nn.Linear(96, self.view_cond_dim)
        self.view_proj_fine = nn.Linear(96, self.view_cond_dim_fine)

        self.nerf_coarse = NeRFMLP(
            pos_dim=60,
            dir_dim=24,
            loc_cond_dim=self.loc_cond_dim,
            view_cond_dim=self.view_cond_dim,
            D=8, W=256, skips=(4,)
        )

        self.nerf_fine = NeRFMLP(
            pos_dim=60,
            dir_dim=24,
            loc_cond_dim=self.loc_cond_dim_fine,
            view_cond_dim=self.view_cond_dim_fine,
            D=8, W=256, skips=(4,)
        )

    def positional_encoding(self, x, L):
        """
        x: (..., 3)
        return: (..., 3 * 2 * L)
        """
        out = []
        for i in range(L):
            freq = 2.0 ** i
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, dim=-1)

    def pose_to_c2w(self, x, z, theta_deg):
        if not torch.is_tensor(theta_deg):
            theta_deg = torch.tensor(theta_deg, device=x.device, dtype=x.dtype)
        else:
            theta_deg = theta_deg.to(device=x.device, dtype=x.dtype)

        theta = theta_deg * math.pi / 180.0   # 或者先试 -theta_deg
        c = torch.cos(theta)
        s = torch.sin(theta)

        zero = torch.zeros_like(c)
        one = torch.ones_like(c)

        R = torch.stack([
            torch.stack([ c,   zero,  s]),
            torch.stack([ zero, one,  zero]),
            torch.stack([-s,   zero,  c]),
        ], dim=0)

        cam_height = torch.tensor(self.cam_height, device=x.device, dtype=x.dtype)
        t = torch.stack([x, cam_height, z], dim=0)

        c2w = torch.eye(4, device=x.device, dtype=x.dtype)
        c2w[:3, :3] = R
        c2w[:3, 3] = t

        forward_cam = torch.tensor([0., 0., -1.], device=x.device, dtype=x.dtype)
        forward_world = c2w[:3, :3] @ forward_cam

        return c2w


    def sample_random_rays(self, images):
        """
        images: (B, 3, H, W)   ← 支持 batch
        返回:
            xs:   (total_rays,)     所有采样点的 x 坐标
            ys:   (total_rays,)     所有采样点的 y 坐标
            rgb_gt: (total_rays, 3) 对应的真实颜色
        """
        B, C, H, W = images.shape
        device = images.device

        # 决定每张图采样多少条射线（可以让总射线数接近 self.N_rays）
        rays_per_image = self.N_rays // B + (1 if self.N_rays % B else 0)
        
        all_xs = []
        all_ys = []
        all_rgb = []

        for b in range(B):
            # 在这张图上随机采样
            xs_b = torch.randint(0, W, (rays_per_image,), device=device)
            ys_b = torch.randint(0, H, (rays_per_image,), device=device)

            # 取颜色 (rays_per_image, 3)
            rgb_b = images[b, :, ys_b, xs_b].permute(1, 0)   # (3, rays) → (rays, 3)

            all_xs.append(xs_b)
            all_ys.append(ys_b)
            all_rgb.append(rgb_b)

        xs     = torch.cat(all_xs, dim=0)
        ys     = torch.cat(all_ys, dim=0)
        rgb_gt = torch.cat(all_rgb, dim=0)

        return xs.float(), ys.float(), rgb_gt

    def get_rays(self, xs, ys, c2w):
        # 使用采集坐标系计算射线方向
        dirs_cam = torch.stack([
            (xs - self.cx) / self.fx,
            -(ys - self.cy) / self.fy,
            -torch.ones_like(xs)  # 相机朝向 -Z
        ], dim=-1)

        # 正则化射线方向
        dirs_cam = F.normalize(dirs_cam, dim=-1)

        # 计算射线方向和起点
        rays_d = dirs_cam @ c2w[:3, :3].T
        rays_d = F.normalize(rays_d, dim=-1)
        rays_o = c2w[:3, 3].expand_as(rays_d)  # 相机位置

        return rays_o, rays_d


    def sample_points(self, rays_o, rays_d):
        """
        coarse 均匀采样 + stratified perturb
        rays_o, rays_d: (N_rays, 3)
        """
        t_vals = torch.linspace(0., 1., self.N_samples, device=rays_o.device)
        z_vals = self.near * (1. - t_vals) + self.far * t_vals
        z_vals = z_vals.expand(rays_o.shape[0], self.N_samples)

        if self.perturb > 0:
            mids = 0.5 * (z_vals[:, 1:] + z_vals[:, :-1])
            upper = torch.cat([mids, z_vals[:, -1:]], dim=-1)
            lower = torch.cat([z_vals[:, :1], mids], dim=-1)

            t_rand = torch.rand(z_vals.shape, device=rays_o.device)
            z_vals = lower + (upper - lower) * t_rand

        pts = rays_o[:, None, :] + rays_d[:, None, :] * z_vals[..., None]
        return pts, z_vals

    def raw2outputs(self, raw, z_vals, rays_d):
        """
        raw: (N_rays, N_samples, 4)
        z_vals: (N_rays, N_samples)
        """
        rgb = raw[..., :3]      # NeRFMLP 内部已经 sigmoid 过
        sigma = raw[..., 3]     # NeRFMLP 内部已经 relu 过

        dists = z_vals[:, 1:] - z_vals[:, :-1]
        dists = torch.cat(
            [dists, 1e10 * torch.ones_like(dists[:, :1])],
            dim=-1
        )  # (N_rays, N_samples)

        # 如果你希望严格按真实长度，也可以乘 ray norm
        ray_norm = torch.norm(rays_d, dim=-1, keepdim=True)
        dists = dists * ray_norm

        alpha = 1. - torch.exp(-sigma * dists)

        trans = torch.cumprod(
            torch.cat([
                torch.ones((alpha.shape[0], 1), device=alpha.device),
                1. - alpha + 1e-10
            ], dim=-1),
            dim=-1
        )[:, :-1]

        weights = alpha * trans  # (N_rays, N_samples)

        rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)  # (N_rays, 3)
        acc_map = torch.sum(weights, dim=-1)                   # (N_rays,)

        if self.use_white_bkgd:
            rgb_map = rgb_map + (1. - acc_map[..., None])

        return rgb_map, weights

    def sample_pdf(self, bins, weights, N_importance):
        """
        bins:    (N_rays, N_bins)
        weights: (N_rays, N_bins)
        return:  (N_rays, N_importance)
        """
        weights = weights + 1e-5
        pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
        cdf = torch.cumsum(pdf, dim=-1)
        cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf], dim=-1)

        u = torch.rand((cdf.shape[0], N_importance), device=weights.device)

        inds = torch.searchsorted(cdf, u, right=True)
        below = torch.clamp(inds - 1, min=0)
        above = torch.clamp(inds, max=cdf.shape[-1] - 1)
        inds_g = torch.stack([below, above], dim=-1)  # (N_rays, N_importance, 2)

        cdf_expand = cdf.unsqueeze(1).expand(cdf.shape[0], N_importance, cdf.shape[-1])
        bins_expand = bins.unsqueeze(1).expand(bins.shape[0], N_importance, bins.shape[-1])

        cdf_g = torch.gather(cdf_expand, 2, inds_g)
        bins_g = torch.gather(bins_expand, 2, inds_g)

        denom = (cdf_g[..., 1] - cdf_g[..., 0])
        denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)

        t = (u - cdf_g[..., 0]) / denom
        samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
        return samples

    # def run_network(self, pts, viewdirs, network, v_loc, v_view):
    #     """
    #     pts:      (N_rays, N_samples, 3)
    #     viewdirs: (N_rays, N_samples, 3)
    #     return:   raw (N_rays, N_samples, 4)
    #     """
    #     pts_flat = pts.reshape(-1, 3)
    #     dirs_flat = viewdirs.reshape(-1, 3)

    #     pts_enc = self.positional_encoding(pts_flat, L=10)
    #     dirs_enc = self.positional_encoding(dirs_flat, L=4)

    #     N_rays, N_samples = pts.shape[:2]
    #     v_loc = v_loc[:, None, :].expand(N_rays, N_samples, 96).reshape(-1, 96)
    #     v_view = v_view[:, None, :].expand(N_rays, N_samples, 96).reshape(-1, 96)

    #     pts_enc = torch.cat([pts_enc, v_loc], dim=-1)
    #     dirs_enc = torch.cat([dirs_enc, v_view], dim=-1)

    #     rgb, sigma = network(pts_enc, dirs_enc)
    #     raw = torch.cat([rgb, sigma], dim=-1)
    #     raw = raw.view(pts.shape[0], pts.shape[1], 4)
    #     return raw
    def run_network(self, pts, viewdirs, network, v_loc=None, v_view=None, is_fine=False):
        """
        pts:      (N_rays, N_samples, 3)
        viewdirs: (N_rays, N_samples, 3)
        return:   raw (N_rays, N_samples, 4)
        """
        pts_flat = pts.reshape(-1, 3)
        dirs_flat = viewdirs.reshape(-1, 3)

        pts_enc = self.positional_encoding(pts_flat, L=10)
        dirs_enc = self.positional_encoding(dirs_flat, L=4)

        N_rays, N_samples = pts.shape[:2]

        loc_cond = None
        view_cond = None

        # v_loc: only for shared feature
        if v_loc is not None:
            loc_cond_base = torch.tanh(self.loc_proj(v_loc))   # (N_rays, loc_cond_dim)
            loc_cond = loc_cond_base[:, None, :].expand(
                N_rays, N_samples, loc_cond_base.shape[-1]
            ).reshape(-1, loc_cond_base.shape[-1])

        # v_view: only for color feature
        if v_view is not None:
            if is_fine:
                view_cond_base = torch.tanh(self.view_proj_fine(v_view))   # (N_rays, view_cond_dim_fine)
                view_scale = self.view_scale_fine
                loc_scale = self.loc_scale_fine
            else:
                view_cond_base = torch.tanh(self.view_proj(v_view))        # (N_rays, view_cond_dim)
                view_scale = self.view_scale_coarse
                loc_scale = self.loc_scale_coarse

            view_cond = view_cond_base[:, None, :].expand(
                N_rays, N_samples, view_cond_base.shape[-1]
            ).reshape(-1, view_cond_base.shape[-1])
        else:
            view_scale = 0.0
            loc_scale = 0.0

        rgb, sigma = network(
            pts_enc,
            dirs_enc,
            loc_cond=loc_cond,
            view_cond=view_cond,
            loc_scale=loc_scale,
            view_scale=view_scale
        )

        raw = torch.cat([rgb, sigma], dim=-1)
        raw = raw.view(pts.shape[0], pts.shape[1], 4)
        return raw

    def render_rays(self, rays_o, rays_d, v_loc, v_view):
        """
        返回 coarse 和 fine 两个结果
        """
        # ===== coarse =====
        pts, z_vals = self.sample_points(rays_o, rays_d)

        viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        viewdirs = viewdirs[:, None, :].expand(pts.shape)

        raw_coarse = self.run_network(
            pts, viewdirs, self.nerf_coarse,
            v_loc=v_loc, v_view=v_view, is_fine=False
        )
        rgb_coarse, weights = self.raw2outputs(raw_coarse, z_vals, rays_d)

        # ===== fine =====
        if self.N_importance > 0:
            z_vals_mid = 0.5 * (z_vals[:, :-1] + z_vals[:, 1:])

            z_samples = self.sample_pdf(
                z_vals_mid,
                weights[:, 1:-1].detach(),
                self.N_importance
            )

            z_vals_combined, _ = torch.sort(torch.cat([z_vals, z_samples], dim=-1), dim=-1)

            pts_fine = rays_o[:, None, :] + rays_d[:, None, :] * z_vals_combined[..., None]
            viewdirs_fine = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
            viewdirs_fine = viewdirs_fine[:, None, :].expand(pts_fine.shape)

            raw_fine = self.run_network(
                pts_fine, viewdirs_fine, self.nerf_fine,
                v_loc=v_loc, v_view=v_view, is_fine=True
            )
            rgb_fine, _ = self.raw2outputs(raw_fine, z_vals_combined, rays_d)
        else:
            rgb_fine = rgb_coarse

        return rgb_coarse, rgb_fine

    def forward(self, images, poses, v_loc, v_view):
        """
        images: (B, 3, H, W)
        poses:  (B, 3)  ← [x, z, yaw] for each image
        """
        B = images.shape[0]
        assert poses.shape[0] == B

        # 为每张图生成各自的 c2w
        c2ws = []
        for b in range(B):
            x, z, theta = poses[b]
            c2w = self.pose_to_c2w(x, z, theta)
            c2ws.append(c2w)
        c2ws = torch.stack(c2ws, dim=0)   # (B, 4, 4)

        # 每张图独立采样 rays（最简单、最安全的方式）
        all_rgb_gt = []
        all_rays_o = []
        all_rays_d = []
        all_v_loc = []
        all_v_view = []

        for b in range(B):
            xs, ys, rgb_gt_b = self.sample_random_rays(images[b:b+1])  # 注意加 batch dim
            rays_o_b, rays_d_b = self.get_rays(xs, ys, c2ws[b])
            all_rgb_gt.append(rgb_gt_b)
            all_rays_o.append(rays_o_b)
            all_rays_d.append(rays_d_b)
            num_rays = rays_o_b.shape[0]
            all_v_loc.append(v_loc[b].unsqueeze(0).expand(num_rays, -1))
            all_v_view.append(v_view[b].unsqueeze(0).expand(num_rays, -1))

        rgb_gt = torch.cat(all_rgb_gt, dim=0)         # (B*N_rays, 3)
        rays_o  = torch.cat(all_rays_o,  dim=0)
        rays_d  = torch.cat(all_rays_d,  dim=0)
        v_loc_all = torch.cat(all_v_loc, dim=0)
        v_view_all = torch.cat(all_v_view, dim=0)

        rgb_coarse, rgb_fine = self.render_rays(rays_o, rays_d, v_loc_all, v_view_all)

        return {
            "rgb_coarse": rgb_coarse,
            "rgb_fine": rgb_fine,
            "rgb_gt": rgb_gt
        }

    def render_full_image(self, pose, v_loc, v_view, chunk=4096):
        """
        pose: (1, 3) -> [x, z, yaw]
        返回 fine 渲染结果: (H, W, 3)
        """
        device = pose.device

        x, z, theta = pose[0]
        c2w = self.pose_to_c2w(x, z, theta)

        ys, xs = torch.meshgrid(
            torch.arange(self.im_h, device=device),
            torch.arange(self.im_w, device=device),
            indexing="ij"
        )

        xs = xs.reshape(-1).float()
        ys = ys.reshape(-1).float()

        rays_o, rays_d = self.get_rays(xs, ys, c2w)

        rgb_chunks = []
        N = rays_o.shape[0]

        for i in range(0, N, chunk):
            rays_o_chunk = rays_o[i:i + chunk]
            rays_d_chunk = rays_d[i:i + chunk]

            # _, rgb_fine = self.render_rays(rays_o_chunk, rays_d_chunk, v_loc, v_view)
            # 取单张图对应的v_loc
            v_loc_img = v_loc[0:1, :]   # 第一维为1
            v_view_img = v_view[0:1, :]
            _, rgb_fine = self.render_rays(rays_o_chunk, rays_d_chunk, v_loc_img, v_view_img)
            rgb_chunks.append(rgb_fine)

        rgb = torch.cat(rgb_chunks, dim=0)
        rgb = rgb.view(self.im_h, self.im_w, 3)
        return rgb

######################################### model ##########################################
class recons_model(nn.Module):
    def __init__(self, FLAGS):
        super(recons_model, self).__init__()  # 初始化父类

        self.beta01 = FLAGS.beta01
        self.lr = FLAGS.lr
        # self.im_sz = FLAGS.im_sz
        self.im_w = FLAGS.im_w
        self.im_h = FLAGS.im_h
        self.channel = FLAGS.channel
        self.epoch = FLAGS.epoch
        self.num_block = FLAGS.num_block
        self.block_size = FLAGS.block_size
        # self.location_num = FLAGS.location_num
        self.grid_num = FLAGS.grid_num
        self.num_B_loc = FLAGS.num_B_loc
        # self.location_length = FLAGS.location_length
        self.x_location_num = FLAGS.x_location_num
        self.x_location_length = FLAGS.x_location_length
        self.y_location_num = FLAGS.y_location_num
        self.y_location_length = FLAGS.y_location_length
        self.xy_scale = np.array([self.x_location_length, self.y_location_length])
        self.grid_angle = FLAGS.grid_angle
        self.hidden_dim = self.num_block * self.block_size
        self.checkpoint_dir_load = FLAGS.checkpoint_dir_load
        self.checkpoint_dir_save = FLAGS.checkpoint_dir_save
        self.sample_dir = FLAGS.sample_dir
        self.nimg_per_ins = FLAGS.nimg_per_ins
        self.nins_per_batch = FLAGS.nins_per_batch
        self.print_iter = FLAGS.print_iter
        self.path = FLAGS.data_path
        # self.data_loader = dataloader(self.path, im_sz=self.im_sz)
        self.data_loader = dataloader(FLAGS.data_path, im_w=self.im_w, im_h=self.im_h)
        self.device = torch.device("cuda:3" if torch.cuda.is_available() else "cpu")
        self.num_ins = self.data_loader.get_num_ins()
        self.writer = SummaryWriter(self.sample_dir)

        self.v_instance = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 512 + 256]), dtype=torch.float32), requires_grad=True)
        self.v_location = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim]), dtype=torch.float32), requires_grad=True)
        self.v_view = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[2 * self.grid_num + 1, self.hidden_dim]), dtype=torch.float32), requires_grad=True)
        self.B_rot_M = nn.Parameter(torch.randn(self.num_block, 1, int(self.block_size * (self.block_size - 1) / 2)) * 0.001, requires_grad=True)
        self.B_loc_M = nn.Parameter(torch.randn(self.num_block, self.num_B_loc, int(self.block_size * (self.block_size - 1) / 2)) * 0.001, requires_grad=True)

        self.nerf = nerf_model(FLAGS)

        self.update_var = list(self.nerf.parameters())
    
    def forward(self,input_data,pe=False):
        input_images=input_data[0]
        input_poses=input_data[1]
        in_ins_idx = input_data[2]
        in_grid_angle0=input_data[3]
        in_rest_angle0=input_data[4]
        in_grid_location0=input_data[5]
        in_rest_location0=input_data[6]

        B_rot_M = construct_antisym_matrix(self.B_rot_M, self.block_size)
        B_rot_M = block_diagonal(B_rot_M)
        self.B_rot = torch.reshape(B_rot_M, (self.hidden_dim, self.hidden_dim)).to("cuda:3")
        B_loc_M = construct_antisym_matrix(self.B_loc_M, self.block_size)
        self.B_loc = block_diagonal(B_loc_M).to("cuda:3")

        # v_ins_reg = self.v_instance / torch.norm(self.v_instance, dim=-1, keepdim=True)
        v_view_reg = self.v_view / torch.norm(self.v_view, dim=-1, keepdim=True)
        v_loc_reshape = torch.reshape(self.v_location, (self.x_location_num + 1, self.y_location_num + 1, self.num_block, self.block_size))
        v_loc_reg = v_loc_reshape / (torch.norm(v_loc_reshape, dim=-1, keepdim=True) * self.num_block)
        v_loc_reg = torch.reshape(v_loc_reg, (self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim))

        in_ins_idx=in_ins_idx.long()
        # v_ins = v_ins_reg[in_ins_idx]
        v_view = self.get_grid_code_rot(v_view_reg, in_grid_angle0, in_rest_angle0)
        v_loc = self.get_grid_code_loc(v_loc_reg, in_grid_location0, in_rest_location0)

        out = self.nerf(input_images, input_poses, v_loc, v_view)

        loss_coarse = F.mse_loss(out["rgb_coarse"], out["rgb_gt"])
        loss_fine_mse = F.mse_loss(out["rgb_fine"], out["rgb_gt"])
        loss_fine_l1 = F.l1_loss(out["rgb_fine"], out["rgb_gt"])
        loss_fine = loss_fine_mse +  0.1 * loss_fine_l1  
        loss = loss_coarse + loss_fine

        with torch.no_grad():

            rgbs = []

            # 假设 in_pose: [B, 3], v_loc0: [B, hidden_dim], v_view0: [B, hidden_dim]
            B = input_poses.shape[0]

            for b in range(B):
                rgb_b = self.nerf.render_full_image(
                    input_poses[b:b+1],   # 单张图 [1, 3]
                    v_loc[b:b+1],    # 对应的 v_loc
                    v_view[b:b+1],   # 对应的 v_view
                    chunk=4096
                )
                rgbs.append(rgb_b)

        # 堆叠成 tensor
        rgbs_tensor = torch.stack([torch.tensor(r) for r in rgbs], dim=0)

        refined_img0 = rgbs_tensor
        
        return refined_img0, loss, loss_coarse, loss_fine
    
    def get_re_img(self, input_data):
        in_pose = input_data[0]
        in_grid_angle0 = input_data[1]
        in_rest_angle0 = input_data[2]
        in_grid_location0 = input_data[3]
        in_rest_location0 = input_data[4]

        B_rot_M = construct_antisym_matrix(self.B_rot_M, self.block_size)
        B_rot_M = block_diagonal(B_rot_M)
        self.B_rot = torch.reshape(B_rot_M, (self.hidden_dim, self.hidden_dim)).to("cuda:3")
        B_loc_M = construct_antisym_matrix(self.B_loc_M, self.block_size)
        self.B_loc = block_diagonal(B_loc_M).to("cuda:3")

        # 正则化向量
        # v_ins_reg = self.v_instance / torch.norm(self.v_instance, dim=-1, keepdim=True)
        v_view_reg = self.v_view / torch.norm(self.v_view, dim=-1, keepdim=True)
        v_loc_reshape = torch.reshape(self.v_location, (self.x_location_num + 1, self.y_location_num + 1, self.num_block, self.block_size))
        v_loc_reg = v_loc_reshape / (torch.norm(v_loc_reshape, dim=-1, keepdim=True) * self.num_block)
        v_loc_reg = torch.reshape(v_loc_reg, (self.x_location_num + 1, self.y_location_num + 1, self.hidden_dim))

        # 获取输入网格角度和位置的编码
        v_view0 = self.get_grid_code_rot(v_view_reg, in_grid_angle0, in_rest_angle0)
        v_loc0 = self.get_grid_code_loc(v_loc_reg, in_grid_location0, in_rest_location0)

        with torch.no_grad():
            rgbs = []

            # 假设 in_pose: [B, 3], v_loc0: [B, hidden_dim], v_view0: [B, hidden_dim]
            B = in_pose.shape[0]

            for b in range(B):
                rgb_b = self.nerf.render_full_image(
                    in_pose[b:b+1],   # 单张图 [1, 3]
                    v_loc0[b:b+1],    # 对应的 v_loc
                    v_view0[b:b+1],   # 对应的 v_view
                    chunk=4096
                )
                rgbs.append(rgb_b)

            # rgbs: list of [H, W, 3]，如果需要可以堆叠成数组
            # rgbs_array = torch.stack(rgbs, dim=0)  # shape [B, H, W, 3]
        # 堆叠成 tensor
        rgbs_tensor = torch.stack([torch.tensor(r) for r in rgbs], dim=0)  # shape [B, H, W, 3]
        return rgbs_tensor
    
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
        B_re_ = B_re.to("cuda:3")
        a_re_ = a_re.to("cuda:3")
        E = torch.eye(self.hidden_dim).unsqueeze(0).to("cuda:3")
        M_ = E + B_re_ * a_re_ + torch.matmul(B_re_, B_re_) * (a_re_ ** 2) / 2
        M = M_.to("cuda:3")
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
        M = M_.to("cuda:3")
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
        grid_code_new = torch.reshape(grid_code_new_, (-1, self.hidden_dim)).to("cuda:3")
        del M_
        del grid_code_
        del grid_code_new_
        gc.collect()
        return grid_code_new

    def save(self,step):
        model_name = 'infer.model'
        checkpoint_dir = self.checkpoint_dir_save

        # 创建保存目录（如果不存在）
        if not os.path.exists(checkpoint_dir):
            os.makedirs(checkpoint_dir)

        # 检查是否使用了 nn.DataParallel 并获取正确的模型状态
        model_state_dict = self.module.state_dict() if hasattr(self, 'module') else self.state_dict()
        save_path = os.path.join(checkpoint_dir, f"{model_name}_{step}.pth")
        torch.save({'model_state_dict': model_state_dict, 'step': step}, save_path)
        print(f" [*] Model saved at {save_path}")

    def load(self, dir):
        print(" [*] Reading checkpoints...")
        checkpoint_dir = dir
        
        # 查找最新的checkpoint文件
        checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth') or f.endswith('.pt')]
        
        if checkpoint_files:
            # 按修改时间排序，获取最新的checkpoint
            checkpoint_files.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)), reverse=True)
            ckpt_name = checkpoint_files[0]
            
            # 加载checkpoint
            checkpoint_path = os.path.join(checkpoint_dir, ckpt_name)
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            
            # 加载模型权重
            # self.model.load_state_dict(checkpoint['model_state_dict'])
            # if 'optimizer_state_dict' in checkpoint:
            #     self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.load_state_dict(checkpoint['model_state_dict'], strict=False)
            
            # 提取counter
            counter = int(next(re.finditer("(\d+)(?!.*\d)", ckpt_name)).group(0))
            print(" [*] Success to read {}".format(ckpt_name))
            return True, counter
        else:
            print(" [*] Failed to find a checkpoint")
            return False, 0     
        
    def test(self, save_path):
        print("Load rotation system from generator checkpoint")
        could_load, _ = self.load(self.checkpoint_dir_load)
        assert could_load
        print("Try to load pretrained inference model")
        could_load, _ = self.load(self.checkpoint_dir_save)
        assert could_load

        num_ins = self.data_loader.get_num_ins()
        b_sz = 50

        count = 0
        start_time = time.time()

        for i in range(num_ins):
            img, pose = self.data_loader.get_all_test(i)

            cur_img = img
            cur_pose = pose
            cur_loc = cur_pose[..., :2] / self.xy_scale
            cur_theta = cur_pose[..., 2] / (180 / self.grid_num)
            cur_grid_loc = np.around(cur_loc)
            cur_rest_loc = cur_loc - cur_grid_loc
            cur_grid_theta = np.around(cur_theta)
            cur_rest_theta = cur_theta - cur_grid_theta
            input_img = torch.tensor(cur_img, dtype=torch.float32).permute(0, 3, 1, 2)
            input_img = (input_img + 1.0) / 2.0              
            input_pose=torch.tensor(cur_pose, dtype=torch.float32)
            in_grid_angle=torch.tensor(cur_grid_theta, dtype=torch.int32)
            in_rest_angle=torch.tensor(cur_rest_theta, dtype=torch.float32)
            in_grid_location=torch.tensor(cur_grid_loc, dtype=torch.int32)
            in_rest_location=torch.tensor(cur_rest_loc, dtype=torch.float32)
            input_data=[
                # input_img,
                input_pose,
                in_grid_angle,
                in_rest_angle,
                in_grid_location,
                in_rest_location,
            ]
            input_data = [item.to("cuda:3") for item in input_data]

            with torch.no_grad():
                re_img= self.get_re_img(input_data)
                re_img = re_img.detach().cpu()
                re_img=re_img * 2.0 - 1.0
                re_img=np.clip(re_img, -1.0, 1.0)
                # re_img = re_img.detach().cpu().numpy().transpose(0,2,3,1)
                

            if count % 100 == 0:
                print(count, time.time() - start_time)
            count += 1
            
            re_img = np.stack(re_img, axis=0)  # shape: [N, H, W, C]
            recons_psnr = np.mean(calculate_psnr(re_img, cur_img))
            print("psnr:",recons_psnr)
            recons_ssim = np.mean(calculate_ssim(re_img, cur_img))
            print("ssim:",recons_ssim)
            recons_lpips = np.mean(calculate_lpips(re_img, cur_img))
            print("lpips:",recons_lpips)

            # # 保存重建的图像
            # re_img = (re_img + 1.0) / 2.0
            # re_img = np.clip(re_img, 0.0, 1.0)  # [0,1]
            # re_img = (re_img * 255).astype(np.uint8)

            # for idx in range(re_img.shape[0]):
            #     img = re_img[idx]

            #     Image.fromarray(img).save(
            #         os.path.join(save_path, f"mp3d_nerf_self_re_rgb_{idx}.png")
            #     )

    def test_self(self, save_path):
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        print("Try to load pretrained pure NeRF model")
        could_load, _ = self.load(self.checkpoint_dir_save)
        assert could_load

        num_ins = self.data_loader.get_num_ins()
        b_sz = 50

        count = 0
        start_time = time.time()

        for i in range(num_ins):
            # imgs, poses = self.data_loader.get_all_test(i)
            # locs = poses[:, 0:2]
            # angles = poses[:, 2]
            cur_pose = [
                [0.2, 0.2, 0.0],
                [0.2, 0.2, 60.0],
                [0.2, 0.2, 120.0],
                [0.2, 0.2, 180.0],
                [0.2, 0.2, 240.0],
                [0.2, 0.2, 300.0]
            ]
            cur_pose = np.array(cur_pose) 
            cur_loc = cur_pose[..., :2] / self.xy_scale
            cur_theta = cur_pose[..., 2] / (180 / self.grid_num)
            cur_grid_loc = np.around(cur_loc)
            cur_rest_loc = cur_loc - cur_grid_loc
            cur_grid_theta = np.around(cur_theta)
            cur_rest_theta = cur_theta - cur_grid_theta
            # input_img = torch.tensor(cur_img, dtype=torch.float32).permute(0, 3, 1, 2)
            # input_img = (input_img + 1.0) / 2.0              
            input_pose=torch.tensor(cur_pose, dtype=torch.float32)
            in_grid_angle=torch.tensor(cur_grid_theta, dtype=torch.int32)
            in_rest_angle=torch.tensor(cur_rest_theta, dtype=torch.float32)
            in_grid_location=torch.tensor(cur_grid_loc, dtype=torch.int32)
            in_rest_location=torch.tensor(cur_rest_loc, dtype=torch.float32)
            input_data=[
                # input_img,
                input_pose,
                in_grid_angle,
                in_rest_angle,
                in_grid_location,
                in_rest_location,
            ]
            input_data = [item.to("cuda:3") for item in input_data]

            with torch.no_grad():
                re_img= self.get_re_img(input_data)
                re_img = re_img.detach().cpu()
                re_img=re_img * 2.0 - 1.0
                re_img=np.clip(re_img, -1.0, 1.0)
                

            if count % 100 == 0:
                print(count, time.time() - start_time)
            count += 1
            
            # # 保存重建的图像
            re_img = re_img.numpy()
            re_img = (re_img + 1.0) / 2.0
            re_img = np.clip(re_img, 0.0, 1.0)  # [0,1]
            re_img = (re_img * 255).astype(np.uint8)

            for idx in range(re_img.shape[0]):
                img = re_img[idx]

                Image.fromarray(img).save(
                    os.path.join(save_path, f"self_re_rgb_{idx}.png")
                )

    def test_self_video(self, save_path, fps=30, num_frames=360):
        import os
        import time
        import numpy as np
        import torch
        import cv2

        if not os.path.exists(save_path):
            os.makedirs(save_path)

        print("Try to load pretrained pure NeRF model")
        could_load, _ = self.load(self.checkpoint_dir_save)
        assert could_load

        start_time = time.time()

        # Slow 360-degree orbit
        angles = np.linspace(0.0, 360.0, num_frames, endpoint=False, dtype=np.float32)
        cur_pose = np.stack([
            np.full((num_frames,), 0.2, dtype=np.float32),
            np.full((num_frames,), 0.2, dtype=np.float32),
            angles
        ], axis=-1)

        cur_loc = cur_pose[..., :2] / self.xy_scale
        cur_theta = cur_pose[..., 2] / (180.0 / self.grid_num)

        cur_grid_loc = np.around(cur_loc)
        cur_rest_loc = cur_loc - cur_grid_loc
        cur_grid_theta = np.around(cur_theta)
        cur_rest_theta = cur_theta - cur_grid_theta

        input_pose = torch.tensor(cur_pose, dtype=torch.float32)
        in_grid_angle = torch.tensor(cur_grid_theta, dtype=torch.int32)
        in_rest_angle = torch.tensor(cur_rest_theta, dtype=torch.float32)
        in_grid_location = torch.tensor(cur_grid_loc, dtype=torch.int32)
        in_rest_location = torch.tensor(cur_rest_loc, dtype=torch.float32)

        input_data = [
            input_pose,
            in_grid_angle,
            in_rest_angle,
            in_grid_location,
            in_rest_location,
        ]
        input_data = [item.to("cuda:3") for item in input_data]

        with torch.no_grad():
            re_img = self.get_re_img(input_data)
            re_img = re_img.detach().cpu().numpy()

        # If get_re_img output is [0, 1], use this
        re_img = np.clip(re_img, 0.0, 1.0)
        re_img = (re_img * 255).astype(np.uint8)

        print("Frame array shape:", re_img.shape)

        h, w = re_img.shape[1], re_img.shape[2]

        candidates = [
            ("self_video.mp4", "mp4v"),
            ("self_video.avi", "XVID"),
            ("self_video.avi", "MJPG"),
        ]

        writer = None
        video_path = None

        for filename, codec in candidates:
            cur_video_path = os.path.join(save_path, filename)
            fourcc = cv2.VideoWriter_fourcc(*codec)
            cur_writer = cv2.VideoWriter(cur_video_path, fourcc, fps, (w, h))
            if cur_writer.isOpened():
                writer = cur_writer
                video_path = cur_video_path
                print("Use video codec:", codec)
                break
            cur_writer.release()

        if writer is None:
            raise RuntimeError("Failed to open any video writer (mp4v/XVID/MJPG)")

        for i in range(re_img.shape[0]):
            frame = re_img[i]
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)

        writer.release()

        print("Saved video to:", video_path)
        print("Total time:", time.time() - start_time)   
    
    def train(self):
        print("Load rotation system from generator checkpoint")
        could_load, _ = self.load(self.checkpoint_dir_load)
        assert could_load
        print("Try to load pretrained inference model")
        could_load, checkpoint_counter = self.load(self.checkpoint_dir_save)

        if could_load:
            print(" [*] Load SUCCESS")
            count = checkpoint_counter
        else:
            print(" [!] Load failed...")
            count = 0
        
        self.optimizer = torch.optim.Adam(self.update_var, lr=1e-4)#5e-4

        n_batch = math.ceil(float(self.num_ins) / self.nins_per_batch)
        start_time = time.time()

        for epoch in range(self.epoch):
            new_idx = np.random.permutation(self.num_ins)
            for i in range(n_batch):
                start = i * self.nins_per_batch
                end = min((i + 1) * self.nins_per_batch, self.num_ins)
                cur_ins_idx = new_idx[start: end].astype(np.int32)

                cur_img = []
                cur_pose = []
                for idx in cur_ins_idx:
                    # tmp_img, tmp_pos = self.data_loader.get_item(idx, self.nimg_per_ins // 2, 'train', use_all=False)
                    tmp_img, tmp_pos = self.data_loader.get_item(idx, self.nimg_per_ins, 'train', use_all=False)
                    cur_img.append(tmp_img)
                    cur_pose.append(tmp_pos)

                cur_img = np.concatenate(cur_img, axis=0)
                cur_pose = np.concatenate(cur_pose, axis=0)
                # cur_loc = cur_pose[:, :2] / self.xy_scale
                # cur_theta = cur_pose[:, 2] / (180 / self.grid_num)
                cur_loc = cur_pose[..., :2] / self.xy_scale
                cur_theta = cur_pose[..., 2] / (180 / self.grid_num)
                cur_grid_loc = np.around(cur_loc)
                cur_rest_loc = cur_loc - cur_grid_loc
                cur_grid_theta = np.around(cur_theta)
                cur_rest_theta = cur_theta - cur_grid_theta
                in_idx = np.reshape(np.tile(np.expand_dims(cur_ins_idx, axis=-1), (1, self.nimg_per_ins)), (-1))   
                input_images=torch.tensor(cur_img, dtype=torch.float32).permute(0, 3, 1, 2)
                input_images = (input_images + 1.0) / 2.0                
                input_poses=torch.tensor(cur_pose, dtype=torch.float32)
                in_ins_idx=torch.tensor(in_idx, dtype=torch.int32)
                in_grid_angle=torch.tensor(cur_grid_theta, dtype=torch.int32)
                in_rest_angle=torch.tensor(cur_rest_theta, dtype=torch.float32)
                in_grid_location=torch.tensor(cur_grid_loc, dtype=torch.int32)
                in_rest_location=torch.tensor(cur_rest_loc, dtype=torch.float32)
                input_data=[
                    input_images,
                    input_poses,
                    in_ins_idx,
                    in_grid_angle,
                    in_rest_angle,
                    in_grid_location,
                    in_rest_location,
                ]
                input_data = [item.to("cuda:3") for item in input_data]

                self.optimizer.zero_grad()

                re_img, loss, loss_coarse, loss_fine=self.forward(input_data)

                # 反向传播
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.update_var, max_norm=1.0)
                
                # 优化器步骤
                self.optimizer.step()

                if count % self.print_iter == 0:
                    print("Epoch{}, iter {}, time {:.3f}, loss {:.3f}, loss_coarse {:.3f}, loss_fine {:.3f}" \
                          .format(epoch, i, time.time() - start_time, loss, loss_coarse, loss_fine))
                    
                self.writer.add_scalar('Loss',loss,count)
                    
                # 保存样本图像
                if count % (self.print_iter * 10) == 0:
                    # 保存重建的图像
                    re_img = re_img.detach().cpu().numpy()

                    # re_img = re_img.clamp(0, 1)          # 保证在[0,1]
                    # re_img = (re_img.numpy() * 255).astype(np.uint8)

                    # Image.fromarray(re_img).save(
                    #     self.sample_dir + f"/re_rgb_{count}.png"
                    # )
                    save_images(re_img[0:64], os.path.join(self.sample_dir, 're_rgb_{}.png'.format(count)))
                    save_images(cur_img[0:64], os.path.join(self.sample_dir, 'ori_rgb_{}.png'.format(count)))
                    
                    # img = out_image.detach().cpu()

                    # side = int(img.shape[0] ** 0.5)
                    # img = img[:side*side].reshape(side, side, 3)

                    # img = img.clamp(0, 1)
                    # img = (img.numpy() * 255).astype(np.uint8)

                    # Image.fromarray(img).save(
                    #     self.sample_dir + f"/debug_rgb_{count}.png"
                    # )
                
                if (count % (self.print_iter * 10)  == 0) & (count!=0):
                    self.save(count)
                count = count + 1

#########################################  config  #########################################

def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    
    return s == 'True'


parser = argparse.ArgumentParser()
# training parameters
parser.add_argument('--epoch', type=int, default=100000, help='Number of epochs to train')
parser.add_argument('--nins_per_batch', type=int, default=1, help='Number of different instances in one batch')
parser.add_argument('--nimg_per_ins', type=int, default=2, help='Number of image chosen for one instance in one batch')
parser.add_argument('--print_iter', type=int, default=50, help='Number of iteration between print out')
parser.add_argument('--lr', type=float, default=5e-4, help='Learning rate')  # TODO was 0.003 
parser.add_argument('--beta01', type=float, default=0.9, help='Beta1 in Adam optimizer')
parser.add_argument('--gpu', type=str, default='0', help='Which gpu to use')
parser.add_argument('--train', type=bool, default=False, help="Whether we are in train mode or test mode")
# structure parameters
parser.add_argument('--num_block', type=int, default=6, help='size of hidden dimension')
parser.add_argument('--block_size', type=int, default=16, help='size of hidden dimension')
# parser.add_argument('--grid_num', type=int, default=18, help='Number of grid angle in 180 degree')
# parser.add_argument('--grid_angle', type=float, default=np.pi/18, help='Size of one angle grid')
parser.add_argument('--grid_num', type=int, default=18, help='Number of grid angle in 180 degree')#
parser.add_argument('--grid_angle', type=float, default=np.pi/18, help='Size of one angle grid')#
# parser.add_argument('--num_B_loc', type=int, default=144, help='Number of head rotation')
parser.add_argument('--num_B_loc', type=int, default=144, help='Number of head rotation')
# parser.add_argument('--location_num', type=int, default=40, help='Number of location grids')
# parser.add_argument('--location_length', type=float, default=2.0 / 40, help='Length of a location grid')
# parser.add_argument('--location_num', type=int, default=40, help='Number of location grids')#
# parser.add_argument('--location_length', type=float, default=2.0 / 40, help='Length of a location grid')#
parser.add_argument('--x_location_num', type=int, default=40, help='Number of location grids')
parser.add_argument('--x_location_length', type=float, default=2.0 / 40, help='Length of a grid')
parser.add_argument('--y_location_num', type=int, default=40, help='Number of location grids')
parser.add_argument('--y_location_length', type=float, default=2.0 / 40, help='Length of a grid')
# parser.add_argument('--im_sz', type=int, default=128, help='size of image')
parser.add_argument('--im_w', type=int, default=128, help='width of image')
parser.add_argument('--im_h', type=int, default=128, help='height of image')
parser.add_argument('--channel', type=int, default=3, help='channel of image')
parser.add_argument('--data_path', type=str, default='/shares/zhangtong/dataset/Simulated_data', help='path for dataset')
parser.add_argument('--checkpoint_dir_save', type=str, default='./checkpoint_nerf_simulated_data', help='path for saving checkpoint')
parser.add_argument('--checkpoint_dir_load', type=str, default='./checkpoint_diff_simulated_data', help='path for saving checkpoint')
parser.add_argument('--sample_dir', type=str, default='./sample_nerf_simulated_data', help='Path for saving samples')
### nerf part ###
parser.add_argument('--N_rays', type=int, default=512, help='每次训练随机采样的射线数量')
parser.add_argument('--N_samples', type=int, default=128, help='coarse 网络每条射线采样点数')
parser.add_argument('--N_importance', type=int, default=128, help='fine 网络额外重要性采样点数')
parser.add_argument('--perturb', type=float, default=1.0, help='stratified sampling 扰动，0 表示关闭')
parser.add_argument('--near', type=float, default=0.1, help='每条射线上采样最近点')
parser.add_argument('--far', type=float, default=5.0, help='每条射线上采样最远点')
parser.add_argument('--use_white_bkgd', type=boolean_string, default=True, help='是否使用白色背景')
parser.add_argument('--focal', type=float, default=64.0, help='相机焦距')

FLAGS = parser.parse_args()

def main():
    # 设置 GPU 和随机种子
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

    torch.manual_seed(2345)
    np.random.seed(1666)#1608

    # 初始化模型
    model = recons_model(FLAGS)

    # # 检查是否有多个 GPU 并包装模型
    model.to("cuda:3")
    # model = nn.DataParallel(model, device_ids=[0, 1]).to("cuda:3")

    # 选择训练或测试模式
    if FLAGS.train:
        model.train() if not hasattr(model, "module") else model.module.train()
    else:
        # model.test('./nerf_test_results') if not hasattr(model, "module") else model.module.test('./nerf_test_results')
        # model.test_self('./nerf_test_results')
        model.test_self_video('./nerf_test_results')

if __name__ == '__main__':
    main()
                    