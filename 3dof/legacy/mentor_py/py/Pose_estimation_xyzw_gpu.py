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
                        dtheta = np.random.randint(low=-15, high=22)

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
        np.random.seed(1660)#166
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
        path_list=[]
        # for key in keys:
        #     for file, pos in data_dict[key]:
        #         image_path = os.path.join(s, file)
        #         img = load_rgb(image_path, self.im_sz)
        #         img_list.append(img)
        #         pos_list.append(pos)
        for i in range(8):#
            # 随机选一个
            chosen_idx = np.random.choice(len(keys))

            points = data_dict[keys[chosen_idx]]#
            pid = np.random.choice(len(points))#
            file, pos = points[pid]#

            image_path = os.path.join(s, file)
            img = load_rgb(image_path, self.im_w, self.im_h)

            img_list.append(img)
            pos_list.append(pos)
            path_list.append(image_path)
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
        path_list = np.array(path_list)

        return img_list, pos_list, path_list
    
    def get_test_sequence_by_range(self, idx, start_id, end_id):
        s = self.scenes[idx]
        meta_file = os.path.join(s, 'test_meta.json')
        data_dict = load_meta_compat(meta_file)
        keys = list(data_dict.keys())

        samples = []
        for key in keys:
            points = data_dict[key]   # 和 get_all_test 保持一致：这里是一个列表
            for file, pos in points:
                img_id = int(os.path.splitext(os.path.basename(file))[0])
                if start_id <= img_id <= end_id:
                    samples.append((img_id, os.path.join(s, file), pos))

        samples.sort(key=lambda x: x[0])

        img_list, pos_list, path_list = [], [], []
        for _, image_path, pos in samples:
            img = load_rgb(image_path, self.im_w, self.im_h)
            img_list.append(img)
            pos_list.append(pos)
            path_list.append(image_path)

        return (
            np.array(img_list),
            np.array(pos_list, dtype=np.float32),
            np.array(path_list)
        )
    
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
        self.nimg_per_ins = FLAGS.nimg_per_ins
        self.nins_per_batch = FLAGS.nins_per_batch
        self.print_iter = FLAGS.print_iter
        self.path = FLAGS.data_path
        # self.data_loader = dataloader(self.path, im_sz=self.im_sz)
        self.data_loader = dataloader(FLAGS.data_path, im_w=self.im_w, im_h=self.im_h)
        self.device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")

        # 保存 PyTorch 模型参数
        self.initialized = False

        self.num_ins = self.data_loader.get_num_ins()

        # 对应 TF 的 tf.get_variable
        self.gamma1 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 64]).astype(np.float32)))
        self.beta1  = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 64]).astype(np.float32)))

        self.gamma2_ = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 128]).astype(np.float32)))
        self.beta2_  = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 128]).astype(np.float32)))

        self.gamma3 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]).astype(np.float32)))
        self.beta3  = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]).astype(np.float32)))

        self.gamma4_ = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]).astype(np.float32)))
        self.beta4_  = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]).astype(np.float32)))

        self.gamma5 = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]).astype(np.float32)))
        self.beta5  = nn.Parameter(torch.tensor(np.random.normal(scale=0.001, size=[self.num_ins, 256]).astype(np.float32)))

        # conv layers
        self.conv1 = nn.Conv2d(self.channel, 64, 4, 2, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 4, 2, padding=1)
        self.conv3 = nn.Conv2d(128, 256, 4, 2, padding=1)
        self.conv4 = nn.Conv2d(256, 256, 4, 2, padding=1)
        self.conv5 = nn.Conv2d(256, 256, 4, 2, padding=1)

        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        # dense layers: 双分支
        self.loc_head = nn.Linear(256 * 4 * 4, 2)   # x, y
        self.view_head = nn.Linear(256 * 4 * 4, 4)  # quaternion

        self.update_var=[
            self.gamma1, self.beta1,
            self.gamma2_, self.beta2_,
            self.gamma3, self.beta3,
            self.gamma4_, self.beta4_,
            self.gamma5, self.beta5,
            self.conv1.weight, self.conv1.bias,
            self.conv2.weight, self.conv2.bias,
            self.conv3.weight, self.conv3.bias,
            self.conv4.weight, self.conv4.bias,
            self.conv5.weight, self.conv5.bias,
            self.loc_head.weight, self.loc_head.bias,
            self.view_head.weight, self.view_head.bias
        ]

        self.initialized = True

    def ins_norm(self, x, gamma, beta):
        assert len(x.shape) == 4
        C = x.shape[1]  # 通道数
        u = torch.mean(x, dim=[2, 3], keepdim=True)
        sigma = torch.sqrt(torch.mean((x - u) ** 2, dim=[2, 3], keepdim=True) + 1e-7)
        gamma = gamma.view(-1, C, 1, 1)
        beta = beta.view(-1, C, 1, 1)
        return gamma * (x - u) / sigma + beta 

    def inference_model(self, inputs, ins_idx, reuse=False):

        if not self.initialized:
            self.build_weights()

        x = inputs

        # ===== conv1 =====
        h1 = self.conv1(x)
        g1 = self.gamma1[ins_idx]
        b1 = self.beta1[ins_idx]
        h1 = self.ins_norm(h1, g1, b1)
        h1 = F.leaky_relu(h1)

        # ===== conv2 =====
        h2 = self.conv2(h1)
        g2 = self.gamma2_[ins_idx]
        b2 = self.beta2_[ins_idx]
        h2 = self.ins_norm(h2, g2, b2)
        h2 = F.leaky_relu(h2)

        # ===== conv3 =====
        h3 = self.conv3(h2)
        g3 = self.gamma3[ins_idx]
        b3 = self.beta3[ins_idx]
        h3 = self.ins_norm(h3, g3, b3)
        h3 = F.leaky_relu(h3)

        # ===== conv4 =====
        h4 = self.conv4(h3)
        g4 = self.gamma4_[ins_idx]
        b4 = self.beta4_[ins_idx]
        h4 = self.ins_norm(h4, g4, b4)
        h4 = F.leaky_relu(h4)

        # ===== conv5 =====
        h5 = self.conv5(h4)
        g5 = self.gamma5[ins_idx]
        b5 = self.beta5[ins_idx]
        h5 = self.ins_norm(h5, g5, b5)
        h5 = F.leaky_relu(h5)

        h5 = self.pool(h5)

        # h5 = h5.view(h5.size(0), -1)
        h5 = h5.reshape(h5.size(0), -1)

        # ===== 双分支预测 =====
        loc_pred = self.loc_head(h5)      # [B, 2]
        view_pred = self.view_head(h5)    # [B, 4]

        x_pred = loc_pred[:, 0]
        y_pred = loc_pred[:, 1]

        quat_pred = view_pred / (torch.norm(view_pred, dim=1, keepdim=True) + 1e-8)

        return x_pred, y_pred, quat_pred

    
    def angle_to_quaternion(self, af_deg):
        """
        af_deg: [B], angle in degree, range 0~360
        return: [B, 4] quaternion [w, x, y, z]
        """
        theta_rad = af_deg * math.pi / 180.0
        half = theta_rad / 2.0

        qw = torch.cos(half)
        qx = torch.zeros_like(qw)
        qy = torch.zeros_like(qw)
        qz = torch.sin(half)

        quat = torch.stack([qw, qx, qy, qz], dim=1)
        return quat

    def quaternion_to_angle(self, quat):
        """
        quat: [B, 4], [w, x, y, z]
        return: [B], angle in degree, mapped to [0, 360)
        """
        quat = quat / (torch.norm(quat, dim=1, keepdim=True) + 1e-8)

        w = quat[:, 0]
        z = quat[:, 3]

        theta = 2.0 * torch.atan2(z, w)   # rad, range about [-2pi, 2pi]
        theta_deg = theta * 180.0 / math.pi
        theta_deg = torch.remainder(theta_deg, 360.0)

        return theta_deg


    def forward(self, input_data):
        input_images = input_data[0]
        input_poses = input_data[1]
        in_ins_idx = input_data[2]

        # prediction
        x_pred, y_pred, quat_pred = self.inference_model(input_images, in_ins_idx)

        # GT
        x_gt = input_poses[:, 0]
        y_gt = input_poses[:, 1]
        af_gt = input_poses[:, 2]   # degree, 0~360

        quat_gt = self.angle_to_quaternion(af_gt)

        # position loss
        x_loss = F.mse_loss(x_pred, x_gt)
        y_loss = F.mse_loss(y_pred, y_gt)

        q_loss = F.mse_loss(quat_pred, quat_gt)

        total_loss = x_loss + y_loss + q_loss

        return x_pred, y_pred, quat_pred, total_loss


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

    def angle_diff_deg(self, pred_deg, gt_deg):
        return np.remainder(pred_deg - gt_deg + 180.0, 360.0) - 180.0


    def offset_pose_for_vis(self, pose, offset=0.04):
        """
        仅用于可视化。
        把 Pred 沿朝向法向平移一点，避免和 GT 重合。
        """
        pose = np.asarray(pose).copy()

        x = pose[:, 0]
        y = pose[:, 1]
        th = pose[:, 2]

        rad = np.deg2rad(th)

        # 法向量 (-sin, cos)
        dx = -np.sin(rad) * offset
        dy =  np.cos(rad) * offset

        pose[:, 0] = x + dx
        pose[:, 1] = y + dy
        return pose


    def draw_orientation_segments(
        self,
        ax,
        x,
        y,
        theta,
        color,
        seg_len=0.08,
        linewidth=1.8,
        alpha=0.95,
        zorder=6
    ):
        """
        用短线段表示朝向，替代 quiver 箭头。
        每个点都能稳定显示朝向，不容易被盖住。
        """
        x = np.asarray(x)
        y = np.asarray(y)
        theta = np.asarray(theta)

        rad = np.deg2rad(theta)
        dx = np.cos(rad) * seg_len * 0.5
        dy = np.sin(rad) * seg_len * 0.5

        for i in range(len(x)):
            ax.plot(
                [x[i] - dx[i], x[i] + dx[i]],
                [y[i] - dy[i], y[i] + dy[i]],
                color=color,
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder
            )


    def save_global_sequence_view(self, gt_pose_list, pred_pose_list, save_path, title_prefix=""):
        """
        所有序列画到一张总图里
        """
        fig, ax = plt.subplots(figsize=(10, 10))

        pred_offset = 0.04
        line_step = 1        # 每个点都画方向短线
        scatter_size = 8

        for i, (gt_pose, pred_pose) in enumerate(zip(gt_pose_list, pred_pose_list)):
            gt_pose = np.asarray(gt_pose)
            pred_pose = np.asarray(pred_pose)

            # Pred 仅用于显示时做微小偏移
            pred_pose_vis = self.offset_pose_for_vis(pred_pose, offset=pred_offset)

            gt_x, gt_y, gt_th = gt_pose[:, 0], gt_pose[:, 1], gt_pose[:, 2]
            pr_x, pr_y, pr_th = pred_pose_vis[:, 0], pred_pose_vis[:, 1], pred_pose_vis[:, 2]

            # 轨迹
            if i == 0:
                ax.plot(gt_x, gt_y, '-', linewidth=1.8, alpha=0.9, color='green', label='GT trajectory', zorder=1)
                ax.plot(pr_x, pr_y, '-', linewidth=1.8, alpha=0.9, color='red', label='Pred trajectory', zorder=1)
            else:
                ax.plot(gt_x, gt_y, '-', linewidth=1.8, alpha=0.9, color='green', zorder=1)
                ax.plot(pr_x, pr_y, '-', linewidth=1.8, alpha=0.9, color='red', zorder=1)

            # 散点
            ax.scatter(gt_x, gt_y, s=scatter_size, alpha=0.70, color='green', zorder=3)
            ax.scatter(pr_x, pr_y, s=scatter_size, alpha=0.70, color='red', zorder=3)

            # GT 和 Pred 对应点之间用黑色虚线连接
            # 每个点都连，会更直观
            for j in range(len(gt_x)):
                ax.plot(
                    [gt_x[j], pr_x[j]],
                    [gt_y[j], pr_y[j]],
                    linestyle='--',
                    linewidth=1.0,
                    color='black',
                    alpha=0.30,
                    zorder=2
                )

            idx = np.arange(0, len(gt_pose), line_step)

            # 用短线段表示朝向
            self.draw_orientation_segments(
                ax,
                gt_x[idx], gt_y[idx], gt_th[idx],
                color='blue',
                seg_len=0.08,
                linewidth=1.8,
                alpha=0.95,
                zorder=6
            )
            self.draw_orientation_segments(
                ax,
                pr_x[idx], pr_y[idx], pr_th[idx],
                color='orange',
                seg_len=0.08,
                linewidth=1.8,
                alpha=0.95,
                zorder=6
            )

        # 单独补一个图例代理
        # ax.plot([], [], color='green', linewidth=1.8, label='GT trajectory')
        # ax.plot([], [], color='red', linewidth=1.8, label='Pred trajectory')
        ax.plot([], [], color='blue', linewidth=2.0, label='GT orientation')
        ax.plot([], [], color='orange', linewidth=2.0, label='Pred orientation')

        x_max = self.x_location_num * self.x_location_length
        y_max = self.y_location_num * self.y_location_length
        margin = 0.08

        ax.set_xlim(-margin, x_max + margin)
        ax.set_ylim(-margin, y_max + margin)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        if title_prefix != "":
            ax.set_title(title_prefix)

        ax.legend(loc='best')
        plt.tight_layout()
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close(fig)

    def test_view(self, vis_dir="./pose_test_results", max_seq_len=16, num_scene_to_vis=None):
        print("Try to load pretrained inference model")
        could_load, _ = self.load(self.checkpoint_dir_save)
        assert could_load

        if not os.path.exists(vis_dir):
            os.makedirs(vis_dir)

        if num_scene_to_vis is None:
            num_scene_to_vis = self.num_ins

        all_gt_pose = []
        all_pred_pose = []

        with torch.no_grad():
            for ins_id in range(min(num_scene_to_vis, self.num_ins)):
                # imgs, poses, paths = self.data_loader.get_test_sequence_by_range(ins_id, start_id=159, end_id=166)#10846-10887
                imgs, poses, paths = self.data_loader.get_all_test(ins_id)

                if len(imgs) == 0:
                    continue

                cur_idx_in = np.array([ins_id] * len(imgs), dtype=np.int64)

                input_images = torch.tensor(imgs, dtype=torch.float32).permute(0, 3, 1, 2)
                input_poses = torch.tensor(poses, dtype=torch.float32)
                in_ins_idx = torch.tensor(cur_idx_in, dtype=torch.long)

                input_data = [
                    input_images.to(self.device),
                    input_poses.to(self.device),
                    in_ins_idx.to(self.device)
                ]

                x_pred, y_pred, quat_pred, _ = self.forward(input_data)
                af_pred = self.quaternion_to_angle(quat_pred)

                x_pred_np = x_pred.detach().cpu().numpy()
                y_pred_np = y_pred.detach().cpu().numpy()
                af_pred_np = af_pred.detach().cpu().numpy()

                pred_pose = np.stack([x_pred_np, y_pred_np, af_pred_np], axis=1)
                gt_pose = poses

                all_gt_pose.append(gt_pose)
                all_pred_pose.append(pred_pose)

                print(f"[view] collected scene {ins_id}, len={len(imgs)}")

        np.set_printoptions(suppress=True)
        print("GT:")
        print(all_gt_pose)
        print("Pred:")
        print(all_pred_pose)
        
        # 这里只保存一次
        save_path = os.path.join(vis_dir, "gibson_xyzw.png")
        self.save_global_sequence_view(
            gt_pose_list=all_gt_pose,
            pred_pose_list=all_pred_pose,
            save_path=save_path,
            title_prefix=""
        )

        print(f"[view] saved one figure: {save_path}")
        
    # def test(self):
    #     print("Try to load pretrained inference model")
    #     could_load, _ = self.load(self.checkpoint_dir_save)
    #     assert could_load

    #     total_data = 0.0
    #     sum_loss = 0.0
    #     sum_x_diff = 0.0
    #     sum_y_diff = 0.0
    #     sum_theta_diff = 0.0

    #     start_time = time.time()
    #     b_sz = 150

    #     with torch.no_grad():
    #         for ins_id in range(self.num_ins):
    #             imgs, poses, paths = self.data_loader.get_all_test(ins_id)

    #             num_img = len(imgs)
    #             num_batch = math.ceil(float(num_img) / b_sz)

    #             for k in range(num_batch):
    #                 start = k * b_sz
    #                 end = min(num_img, (k + 1) * b_sz)

    #                 cur_img = imgs[start:end]
    #                 cur_pose = poses[start:end]
    #                 cur_paths = paths[start:end]

    #                 cur_idx_in = np.array([ins_id] * (end - start), dtype=np.int64)

    #                 input_images = torch.tensor(cur_img, dtype=torch.float32).permute(0, 3, 1, 2)
    #                 input_poses = torch.tensor(cur_pose, dtype=torch.float32)
    #                 in_ins_idx = torch.tensor(cur_idx_in, dtype=torch.long)

    #                 input_data = [
    #                     input_images.to(self.device),
    #                     input_poses.to(self.device),
    #                     in_ins_idx.to(self.device)
    #                 ]

    #                 x_pred, y_pred, quat_pred, total_loss= self.forward(input_data)
    #                 af_pred = self.quaternion_to_angle(quat_pred)

    #                 x_pred_np = x_pred.detach().cpu().numpy()
    #                 y_pred_np = y_pred.detach().cpu().numpy()
    #                 af_pred_np = af_pred.detach().cpu().numpy()

    #                 x_gt = cur_pose[:, 0]
    #                 y_gt = cur_pose[:, 1]
    #                 af_gt = cur_pose[:, 2]

    #                 x_diff = np.abs(x_pred_np - x_gt)
    #                 y_diff = np.abs(y_pred_np - y_gt)

    #                 theta_diff = np.remainder(af_pred_np - af_gt + 180.0, 360.0) - 180.0
    #                 theta_diff = np.abs(theta_diff)

    #                 # for j in range(end - start):
    #                 #     print("{}: {}".format(j + start, cur_paths[j]))
    #                 #     print("x: {}; x_pred: {}".format(x_gt[j], x_pred_np[j]))
    #                 #     print("y: {}; y_pred: {}".format(y_gt[j], y_pred_np[j]))
    #                 #     print("theta: {}; theta_pred: {}".format(af_gt[j], af_pred_np[j]))

    #                 bs = end - start
    #                 total_data += bs
    #                 sum_loss += total_loss.item() * bs
    #                 sum_x_diff += np.sum(x_diff)
    #                 sum_y_diff += np.sum(y_diff)
    #                 sum_theta_diff += np.sum(theta_diff)

    #             print(
    #                 "[Test] ins {}, elapsed {:.3f}s, running_loss {:.6f}, running_x_diff {:.6f}, running_y_diff {:.6f}, running_theta_diff {:.6f}".format(
    #                     ins_id,
    #                     time.time() - start_time,
    #                     sum_loss / total_data,
    #                     sum_x_diff / total_data,
    #                     sum_y_diff / total_data,
    #                     sum_theta_diff / total_data
    #                 )
    #             )

    #     avg_loss = sum_loss / total_data
    #     avg_x_diff = sum_x_diff / total_data
    #     avg_y_diff = sum_y_diff / total_data
    #     avg_theta_diff = sum_theta_diff / total_data

    #     print("final result: loss {:.6f}, x diff {:.6f}, y diff {:.6f}, theta diff {:.6f}".format(avg_loss, avg_x_diff, avg_y_diff, avg_theta_diff))
    def test(self):
        print("Try to load pretrained inference model")
        could_load, _ = self.load(self.checkpoint_dir_save)
        assert could_load

        total_data = 0.0
        sum_loss = 0.0

        # 收集所有样本的平移误差和旋转误差
        all_trans_errors = []
        all_rot_errors = []

        start_time = time.time()
        b_sz = 150

        with torch.no_grad():
            for ins_id in range(self.num_ins):
                imgs, poses, paths = self.data_loader.get_all_test(ins_id)

                num_img = len(imgs)
                num_batch = math.ceil(float(num_img) / b_sz)

                for k in range(num_batch):
                    start = k * b_sz
                    end = min(num_img, (k + 1) * b_sz)

                    cur_img = imgs[start:end]
                    cur_pose = poses[start:end]
                    cur_paths = paths[start:end]

                    cur_idx_in = np.array([ins_id] * (end - start), dtype=np.int64)

                    input_images = torch.tensor(cur_img, dtype=torch.float32).permute(0, 3, 1, 2)
                    input_poses = torch.tensor(cur_pose, dtype=torch.float32)
                    in_ins_idx = torch.tensor(cur_idx_in, dtype=torch.long)

                    input_data = [
                        input_images.to(self.device),
                        input_poses.to(self.device),
                        in_ins_idx.to(self.device)
                    ]

                    x_pred, y_pred, quat_pred, total_loss = self.forward(input_data)
                    af_pred = self.quaternion_to_angle(quat_pred)

                    x_pred_np = x_pred.detach().cpu().numpy().reshape(-1)
                    y_pred_np = y_pred.detach().cpu().numpy().reshape(-1)
                    af_pred_np = af_pred.detach().cpu().numpy().reshape(-1)

                    x_gt = cur_pose[:, 0]
                    y_gt = cur_pose[:, 1]
                    af_gt = cur_pose[:, 2]

                    # 每个样本的平移误差
                    trans_error = np.sqrt((x_pred_np - x_gt) ** 2 + (y_pred_np - y_gt) ** 2)

                    # 每个样本的旋转误差
                    rot_error = np.remainder(af_pred_np - af_gt + 180.0, 360.0) - 180.0
                    rot_error = np.abs(rot_error)

                    # 保存所有样本误差
                    all_trans_errors.extend(trans_error.tolist())
                    all_rot_errors.extend(rot_error.tolist())

                    # 如需逐样本打印，可取消下面注释
                    # bs = end - start
                    # for j in range(bs):
                    #     print("{}: {}".format(j + start, cur_paths[j]))
                    #     print("x: {}; x_pred: {}".format(x_gt[j], x_pred_np[j]))
                    #     print("y: {}; y_pred: {}".format(y_gt[j], y_pred_np[j]))
                    #     print("theta: {}; theta_pred: {}".format(af_gt[j], af_pred_np[j]))
                    #     print("trans_error: {:.6f}, rot_error: {:.6f}".format(
                    #         trans_error[j], rot_error[j]
                    #     ))

                    bs = end - start
                    total_data += bs
                    sum_loss += total_loss.item() * bs

                # 每个 ins 输出一次当前累计结果
                running_loss = sum_loss / total_data if total_data > 0 else 0.0
                running_med_t = np.median(all_trans_errors) if len(all_trans_errors) > 0 else 0.0
                running_avg_t = np.mean(all_trans_errors) if len(all_trans_errors) > 0 else 0.0
                running_med_r = np.median(all_rot_errors) if len(all_rot_errors) > 0 else 0.0
                running_avg_r = np.mean(all_rot_errors) if len(all_rot_errors) > 0 else 0.0

                print(
                    "[Test] ins {}, elapsed {:.3f}s, running_loss {:.6f}, "
                    "running_Med_t {:.6f}, running_Avg_t {:.6f}, "
                    "running_Med_r {:.6f}, running_Avg_r {:.6f}".format(
                        ins_id,
                        time.time() - start_time,
                        running_loss,
                        running_med_t,
                        running_avg_t,
                        running_med_r,
                        running_avg_r
                    )
                )

        avg_loss = sum_loss / total_data if total_data > 0 else 0.0

        all_trans_errors = np.array(all_trans_errors, dtype=np.float64)
        all_rot_errors = np.array(all_rot_errors, dtype=np.float64)

        med_t = np.median(all_trans_errors) if len(all_trans_errors) > 0 else 0.0
        avg_t = np.mean(all_trans_errors) if len(all_trans_errors) > 0 else 0.0
        med_r = np.median(all_rot_errors) if len(all_rot_errors) > 0 else 0.0
        avg_r = np.mean(all_rot_errors) if len(all_rot_errors) > 0 else 0.0

        print(
            "final result: loss {:.6f}, Med_t {:.6f}, Avg_t {:.6f}, Med_r {:.6f}, Avg_r {:.6f}".format(
                avg_loss, med_t, avg_t, med_r, avg_r
            )
        )
    
    def train(self):
        print("Try to load pretrained inference model")
        could_load, checkpoint_counter = self.load(self.checkpoint_dir_save)
        if could_load:
            print(" [*] Load SUCCESS")
            count = checkpoint_counter
        else:
            print(" [!] Load failed...")
            count = 0
        
        self.optimizer = torch.optim.Adam(
            self.update_var, 
            lr=self.lr, 
            betas=(self.beta01, 0.999)
        )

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
                    tmp_img, tmp_pos = self.data_loader.get_item(idx, self.nimg_per_ins // 2, 'train', use_all=False)
                    cur_img.append(tmp_img)
                    cur_pose.append(tmp_pos)

                cur_img = np.concatenate(cur_img, axis=0)
                cur_pose = np.concatenate(cur_pose, axis=0)
                in_idx = np.reshape(np.tile(np.expand_dims(cur_ins_idx, axis=-1), (1, self.nimg_per_ins)), (-1))   
                input_images=torch.tensor(cur_img, dtype=torch.float32).permute(0, 3, 1, 2)
                input_poses=torch.tensor(cur_pose, dtype=torch.float32)
                in_ins_idx=torch.tensor(in_idx, dtype=torch.int32)
                input_data=[
                    input_images,
                    input_poses,
                    in_ins_idx
                ]
                input_data = [item.to("cuda:2") for item in input_data]

                self.optimizer.zero_grad()

                x_pred,y_pred,quat_pred,total_loss=self.forward(input_data)

                # 反向传播
                total_loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.update_var, max_norm=1.0)
                
                # 优化器步骤
                self.optimizer.step()

                #计算平均残差
                # ---------- batch metrics ----------
                with torch.no_grad():
                    x_gt = input_data[1][:, 0]
                    y_gt = input_data[1][:, 1]
                    af_gt = input_data[1][:, 2]

                    af_pred = self.quaternion_to_angle(quat_pred)

                    x_diff = torch.mean(torch.abs(x_pred - x_gt)).item()
                    y_diff = torch.mean(torch.abs(y_pred - y_gt)).item()

                    theta_diff = torch.remainder(af_pred - af_gt + 180.0, 360.0) - 180.0
                    theta_diff = torch.mean(torch.abs(theta_diff)).item()
                
                if count % self.print_iter == 0:
                    print("Epoch{}, iter {}, time {:.3f}, total_loss {:.3f}, x_diff {:.3f}, y_diff {:.3f}, theta_diff {:.3f}" \
                          .format(epoch, i, time.time() - start_time, total_loss, x_diff, y_diff, theta_diff))
                
                if (count % (self.print_iter * 9)  == 0) & (count!=0):
                    self.save(count)
                count = count + 1

#########################################  config  #########################################

def boolean_string(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'


parser = argparse.ArgumentParser()
# training parameters
parser.add_argument('--epoch', type=int, default=50000, help='Number of epochs to train')
parser.add_argument('--nins_per_batch', type=int, default=4, help='Number of different instances in one batch')
parser.add_argument('--nimg_per_ins', type=int, default=8, help='Number of image chosen for one instance in one batch')
parser.add_argument('--print_iter', type=int, default=50, help='Number of iteration between print out')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')  # TODO was 0.003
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
parser.add_argument('--data_path', type=str, default='/shares/zhangtong/dataset/data_use', help='path for dataset')
parser.add_argument('--checkpoint_dir_save', type=str, default='./checkpoint_pose_xyzw', help='path for saving checkpoint')
parser.add_argument('--checkpoint_dir_load', type=str, default='./checkpoint_diff_simulated_data', help='path for saving checkpoint')

FLAGS = parser.parse_args()

def main():
    # 设置 GPU 和随机种子
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

    torch.manual_seed(2345)
    np.random.seed(1608)

    # 初始化模型
    model = recons_model(FLAGS)

    # # 检查是否有多个 GPU 并包装模型
    model.to("cuda:2")
    # model = nn.DataParallel(model, device_ids=[0, 1]).to("cuda:2")

    # 选择训练或测试模式
    if FLAGS.train:
        model.train() if not hasattr(model, "module") else model.module.train()
    else:
        # model.test() if not hasattr(model, "module") else model.module.test()
        model.test_view()

if __name__ == '__main__':
    main()
                    