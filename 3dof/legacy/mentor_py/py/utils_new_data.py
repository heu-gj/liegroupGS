import numpy as np
from matplotlib import pyplot as plt
import torch
import torch.nn as nn
from scipy.stats import norm
import cv2
import imageio
import skimage
import skimage.measure as measure
import lpips  # pip install lpips

from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity
from PIL import Image

# 这段代码的功能是计算预测图像和真实图像之间的峰值信噪比（PSNR），用于衡量图像之间的相似度。
def calculate_psnr(pred, truth):
    assert len(pred) == len(truth)
    n = len(pred)
    psnr_list = []
    for i in range(n):
        cur_pred = pred[i]
        cur_truth = truth[i]
        cur_pred = cur_pred / 2. + 0.5
        cur_pred = np.clip(cur_pred, 0.0, 1.0)
        cur_truth = cur_truth / 2. + 0.5
        cur_truth = np.clip(cur_truth, 0.0, 1.0)
        # psnr = measure.compare_psnr(cur_truth, cur_pred, data_range=1)
        psnr = compare_psnr(cur_truth, cur_pred, data_range=1)
        psnr_list.append(psnr)
    return psnr_list

def calculate_ssim(pred, truth):
    assert len(pred) == len(truth)
    ssim_list = []

    for i in range(len(pred)):
        cur_pred = pred[i]
        cur_truth = truth[i]

        # [-1,1] → [0,1]
        cur_pred = np.clip(cur_pred / 2. + 0.5, 0.0, 1.0)
        cur_truth = np.clip(cur_truth / 2. + 0.5, 0.0, 1.0)

        # 如果是彩色图（H,W,3）
        if cur_pred.ndim == 3 and cur_pred.shape[-1] == 3:
            ssim = structural_similarity(
                cur_truth,
                cur_pred,
                data_range=1.0,
                channel_axis=-1  # 新版本写法
            )
        else:
            # 灰度图
            ssim = structural_similarity(
                cur_truth,
                cur_pred,
                data_range=1.0
            )

        ssim_list.append(ssim)

    return ssim_list

def calculate_lpips(pred, truth, net='alex', device='cuda'):
    """
    pred, truth: numpy数组 or list，shape = (N, H, W, C)，范围 [-1,1]
    net: 'alex' | 'vgg' | 'squeeze'
    """

    assert len(pred) == len(truth)

    # 初始化LPIPS模型
    loss_fn = lpips.LPIPS(net=net).to(device)
    loss_fn.eval()

    lpips_list = []

    for i in range(len(pred)):
        cur_pred = pred[i]
        cur_truth = truth[i]

        # numpy → tensor
        # (H,W,C) → (1,C,H,W)
        cur_pred = torch.from_numpy(cur_pred).permute(2, 0, 1).unsqueeze(0).float()
        cur_truth = torch.from_numpy(cur_truth).permute(2, 0, 1).unsqueeze(0).float()

        # 确保范围是 [-1,1]（你现在本来就是）
        # 如果你未来用 [0,1]，需要：
        # x = x * 2 - 1

        cur_pred = cur_pred.to(device)
        cur_truth = cur_truth.to(device)

        with torch.no_grad():
            dist = loss_fn(cur_pred, cur_truth)

        lpips_list.append(dist.item())

    return lpips_list

# 这段代码的功能是将多个图像合并到一个大画布上，形成一个网格状的合成图像。
def merge_images(images, space=0, mean_img=None):
    num_images = images.shape[0]
    
    # 计算合适的行数和列数，以便形成长方形
    canvas_size_cols = int(np.ceil(np.sqrt(num_images)))  # 列数
    canvas_size_rows = int(np.ceil(num_images / canvas_size_cols))  # 行数

    # 正确的 h 和 w：h 是高度，w 是宽度
    h = images.shape[1]  # 高度，应该是 1200
    w = images.shape[2]  # 宽度，应该是 1600

    # 计算画布的尺寸
    canvas_width = canvas_size_cols * w + (canvas_size_cols - 1) * space
    canvas_height = canvas_size_rows * h + (canvas_size_rows - 1) * space
    
    # 创建一个空画布
    canvas = np.zeros((canvas_height, canvas_width, 3), np.uint8)

    # 将每个图像放置在合适的位置
    for idx in range(num_images):
        image = images[idx, :, :, :]
        if mean_img:
            image += mean_img
        i = idx % canvas_size_cols
        j = idx // canvas_size_cols
        min_val = np.min(image)
        max_val = np.max(image)
        image = ((image - min_val) / (max_val - min_val + 1e-6) * 255).astype(np.uint8)

        # 放置图像
        canvas[j * (h + space):j * (h + space) + h, i * (w + space):i * (w + space) + w, :] = image
        
    return canvas

# 这段代码的功能是将多个图像合并到一个大图像中，然后将该合并后的图像保存为一个文件。
def save_images(images, file_name, space=0, mean_img=None):
    cell_image = merge_images(images, space, mean_img)
    img = Image.fromarray(np.uint8(cell_image))
    img.save(file_name)

# 这段代码的功能是从文件中加载姿态矩阵（pose matrix），通常用于计算机视觉或图像处理任务，如相机位姿的表示。
def load_pose(filename):
    lines = open(filename).read().splitlines()
    if len(lines) == 1:
        pose = np.zeros((4, 4), dtype=np.float32)
        for i in range(16):
            pose[i // 4, i % 4] = lines[0].split(" ")[i]
        return pose.squeeze()
    else:
        lines = [[x[0], x[1], x[2], x[3]] for x in (x.split(" ") for x in lines[:4])]
        return np.asarray(lines).astype(np.float32).squeeze()

# 这段代码的主要用途是加载图像、进行裁剪、缩放，并将其标准化为一个深度学习模型可接受的输入格式。
def load_rgb(path, image_width=None, image_height=None):
    img = imageio.imread(path)[:, :, :3]
    img = skimage.img_as_float32(img)

    # 不再裁剪成正方形，直接跳过
    # 如果你仍想裁剪，可以保留 square_crop_img 但它会破坏宽高比

    if image_width is not None and image_height is not None:
        img = cv2.resize(img, (image_width, image_height), interpolation=cv2.INTER_AREA)

    img -= 0.5
    img *= 2.
    return img

# 这段代码的功能是对图像进行方形裁剪，从中心裁剪出一个尽可能大的正方形图像。
def square_crop_img(img):
    min_dim = np.amin(img.shape[:2])
    center_coord = np.array(img.shape[:2]) // 2
    img = img[center_coord[0] - min_dim // 2:center_coord[0] + min_dim // 2,
              center_coord[1] - min_dim // 2:center_coord[1] + min_dim // 2]
    return img

def construct_block_diagonal_weights(num_channel, num_block, block_size, antisym=False):
    if not antisym:
        # 创建标准块对角矩阵
        M = torch.randn(num_block, num_channel, block_size, block_size) * 0.001
    else:
        # 如果是反对称矩阵，初始化一个下三角部分，随后构造完整矩阵
        M = torch.randn(num_block, num_channel, int(block_size * (block_size - 1) / 2)) * 0.001
        M = construct_antisym_matrix(M, block_size)

    # 将 M 转换为块对角矩阵形式（根据 block_diagonal 函数的实现）
    M = block_diagonal(M)
    
    return M

def construct_antisym_matrix(value, dim):
    # 确保输入的 value 维度匹配
    assert value.shape[-1] == dim * (dim - 1) // 2, f"Expected shape {dim * (dim - 1) // 2}, got {value.shape[-1]}"
    
    # 获取批量形状并准备填充上三角部分
    batch_shape = value.shape[:-1]
    ones = torch.ones(dim, dim, dtype=torch.int64)
    mask_a = torch.triu(ones, diagonal=1)  # 上三角部分的索引
    indices = mask_a.nonzero(as_tuple=False)  # 获取上三角索引
    num_elements = indices.size(0)  # 上三角元素数目
    
    # 将 value 调整为上三角元素数目
    out = torch.zeros(*batch_shape, dim, dim, dtype=value.dtype, device=value.device)
    out[..., indices[:, 0], indices[:, 1]] = value.reshape(*batch_shape, num_elements)
    
    # 生成反对称矩阵
    return out - out.transpose(-2, -1)

def block_diagonal(matrices):
    """构造块对角矩阵"""
    # 获取每个矩阵的行列数
    blocked_rows = sum([matrix.size(-2) for matrix in matrices])
    blocked_cols = sum([matrix.size(-1) for matrix in matrices])
    
    # 初始化零矩阵，最终作为块对角矩阵
    batch_shape = matrices[0].shape[:-2]  # 获取批量形状
    block_diag = torch.zeros(*batch_shape, blocked_rows, blocked_cols, dtype=matrices[0].dtype)
    
    # 填充块对角矩阵
    current_row, current_col = 0, 0
    for matrix in matrices:
        rows, cols = matrix.size(-2), matrix.size(-1)
        block_diag[..., current_row:current_row+rows, current_col:current_col+cols] = matrix
        current_row += rows
        current_col += cols
    
    return block_diag
