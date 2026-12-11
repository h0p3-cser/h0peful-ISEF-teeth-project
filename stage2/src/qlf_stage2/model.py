"""Small U-Net for the selected tooth on untreated QLF images."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from .data import box_slice, new_output, read_mask, read_rgb


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.GroupNorm(4, outputs),
        nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(4, outputs),
        nn.ReLU(),
    )


class ToothUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1, self.down2 = block(3, 12), block(12, 24)
        self.bridge = block(24, 48)
        self.up2, self.up1 = block(48 + 24, 24), block(24 + 12, 12)
        self.output = nn.Conv2d(12, 1, 1)

    def forward(self, images):
        a = self.down1(images)
        b = self.down2(F.max_pool2d(a, 2))
        x = self.bridge(F.max_pool2d(b, 2))
        x = self.up2(torch.cat((F.interpolate(x, size=b.shape[2:], mode='nearest'), b), dim=1))
        x = self.up1(torch.cat((F.interpolate(x, size=a.shape[2:], mode='nearest'), a), dim=1))
        return self.output(x)


def letterbox(rgb, size):
    h, w = rgb.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    top, left = (size - nh) // 2, (size - nw) // 2
    area = np.s_[top : top + nh, left : left + nw]
    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[area] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA) / 255.0
    return torch.from_numpy(canvas.transpose(2, 0, 1).copy()), area, (nw, nh)


class AnnotatedTeeth(Dataset):
    def __init__(self, shots, size):
        self.shots, self.size = shots, size

    def __len__(self):
        return len(self.shots)

    def __getitem__(self, index):
        shot = self.shots[index]
        rgb = read_rgb(shot.path)
        tooth = read_mask(shot.masks['tooth_mask'], rgb.shape[:2])
        crop = box_slice(shot, tooth.shape)
        if not tooth.any() or tooth[crop].sum() != tooth.sum():
            raise ValueError(f'目标牙面为空或超出标注框：{shot.image_id}')
        image, area, dims = letterbox(rgb[crop], self.size)
        target = np.zeros((self.size, self.size), dtype=np.float32)
        target[area] = cv2.resize(tooth[crop].astype(np.uint8), dims, interpolation=cv2.INTER_NEAREST)
        return image, torch.from_numpy(target[None])


def device_for(request):
    if request == 'auto':
        request = 'cuda' if torch.cuda.is_available() else 'cpu'
    if request == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    return torch.device(request)


def train(shots, dest, epochs, size, batch_size, seed, requested_device):
    samples = [
        s
        for s in shots
        if s.split == 'dev' and s.untreated_qlf and s.qc == 'pass' and s.masks['tooth_mask']
    ]
    if not samples:
        raise ValueError('训练需要开发受试者通过质控的未显色 QLF 及人工目标牙面掩膜')
    if epochs < 1 or size < 16 or batch_size < 1:
        raise ValueError('训练轮数、批量须为正，输入边长至少 16')
    device = device_for(requested_device)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = ToothUNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    batches = DataLoader(
        AnnotatedTeeth(samples, size), batch_size=batch_size, shuffle=True, generator=generator
    )
    history = []
    for _ in range(epochs):
        total = 0.0
        for image, target in batches:
            image, target = image.to(device), target.to(device)
            opt.zero_grad()
            logits = net(image)
            prob = logits.sigmoid()
            dice = (2 * (prob * target).sum((2, 3)) + 1) / ((prob + target).sum((2, 3)) + 1)
            loss = F.binary_cross_entropy_with_logits(logits, target) + 1 - dice.mean()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(image)
        history.append(total / len(samples))
    info = dict(
        format='stage2-tooth-unet-v1',
        size=size,
        epochs=epochs,
        seed=seed,
        batch_size=batch_size,
        images=len(samples),
        loss=history,
        subjects=sorted({s.subject for s in samples}),
    )
    with new_output(dest) as output:
        torch.save(dict(**info, state=net.cpu().state_dict()), output)
    return dict(model=str(dest), **info)


class Predictor:
    def __init__(self, path, requested_device):
        self.device = device_for(requested_device)
        info = torch.load(path, weights_only=True, map_location='cpu')
        if info['format'] != 'stage2-tooth-unet-v1':
            raise ValueError('牙面模型格式不匹配')
        self.subjects, self.size = info['subjects'], info['size']
        self.net = ToothUNet()
        self.net.load_state_dict(info['state'])
        self.net.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, shot, rgb):
        result = np.zeros(rgb.shape[:2], dtype=bool)
        crop = box_slice(shot, result.shape)
        h, w = result[crop].shape
        tensor, area, _ = letterbox(rgb[crop], self.size)
        logits = self.net(tensor[None].to(self.device))[0, 0].cpu().numpy()[area]
        result[crop] = cv2.resize(logits, (w, h), interpolation=cv2.INTER_LINEAR) > 0
        return result
