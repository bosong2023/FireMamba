import torch
import torch.nn as nn
from mamba_ssm import Mamba
import torch.nn.functional as F



def autopad(k, p=None, d=1):  # kernel, padding, dilation
    # Pad to 'same' shape outputs
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]  # actual kernel-size
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class Conv(nn.Module):
    # Standard convolution with args(ch_in, ch_out, kernel, stride, padding, groups, dilation, activation)
    # default_act = nn.SiLU()  # default activation
    default_act=nn.ReLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))
    
class Bottleneck(nn.Module):
    # Standard bottleneck
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):  # ch_in, ch_out, shortcut, groups, kernels, expand
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))
    


class ConvModule(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=0, g=1, act=True):
        super(ConvModule, self).__init__()
        self.conv   = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn     = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act    = nn.ReLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))


class ChannelAttention(nn.Module):
    # Channel-attention module https://github.com/open-mmlab/mmdetection/tree/v3.0.0rc1/configs/rtmdet
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(self.fc(self.pool(x)))


class SpatialAttention(nn.Module):
    # Spatial-attention module
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.cv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.act = nn.Sigmoid()

    def forward(self, x):
        return x * self.act(self.cv1(torch.cat([torch.mean(x, 1, keepdim=True), torch.max(x, 1, keepdim=True)[0]], 1)))



class MAM_Mamba(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        
        # -------------------
        # Pure Mamba block
        # -------------------
        self.mamba = Mamba(
            d_model=in_ch,  # 输入维度必须 = 通道数
            d_state=16,
            d_conv=4,
            expand=2
        )

        # -------------------
        # SpatialAttention
        # -------------------
        self.pre_sa = SpatialAttention()
        self.lat_sa = SpatialAttention()
        self.downsample2 = nn.MaxPool2d(2, 2)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear')

        # -------------------
        # 融合
        # -------------------
        self.fuse = Bottleneck(in_ch, out_ch)

    def forward(self, x_pre, x_cur, x_lat):
        B, C, H, W = x_cur.shape
        N = H * W

        # previous conv
        x_pre_ds = self.downsample2(x_pre)
        pre_att = self.pre_sa(x_pre_ds)
        pre_sa = x_cur * pre_att

        # latter conv
        x_lat_up = self.upsample2(x_lat)
        lat_att = self.lat_sa(x_lat_up)
        lat_sa = x_cur * lat_att

        # -----------------------------------------------
        # Mamba 接收输入形状 = [B, L, C]
        # L = H*W
        # -----------------------------------------------
        x = x_cur.view(B, C, N).transpose(1, 2)    # [B,N,C]

        # Mamba 输出 shape 一样 [B,N,C]
        x_mamba = self.mamba(x)

        # reshape 回 feature map
        x_mamba = x_mamba.transpose(1,2).view(B, C, H, W)

        x_out = x_mamba + x_cur + pre_sa + lat_sa
        x_out = self.fuse(x_out)

        return x_out


class MAM_Mamba1(nn.Module):
    ### Multi-level Aggregation Module
    def __init__(self, in_ch, out_ch):
        super(MAM_Mamba1, self).__init__()

        # latter conv
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.lat_sa = SpatialAttention()
        # -------------------
        # Pure Mamba block
        # -------------------
        self.mamba = Mamba(
            d_model=in_ch,  # 输入维度必须 = 通道数
            d_state=16,
            d_conv=4,
            expand=2
        )

        self.fuse=Bottleneck(in_ch, out_ch)

    def forward(self, x_cur, x_lat):
        B, C, H, W = x_cur.shape
        N = H * W

        # latter conv
        x_lat = self.upsample2(x_lat)
        lat_sa = x_cur.mul(self.lat_sa(x_lat))

        # 将4D特征图转换为3D序列格式 [B, N, C]
        x = x_cur.view(B, C, N).transpose(1, 2)  # [B, N, C]
        x_m=self.mamba(x)
        # 转换回4D特征图格式 [B, C, H, W]
        x = x_m.transpose(1, 2).view(B, C, H, W)
        
        x=x+lat_sa+x_cur
        x_LocAndGlo = self.fuse(x)
        return x_LocAndGlo
  
class MAM_Mamba5(nn.Module):
    ### Multi-level Aggregation Module
    def __init__(self, in_ch, out_ch):
        super(MAM_Mamba5, self).__init__()

        # previous conv
        self.downsample2 = nn.MaxPool2d(2, stride=2)
        self.pre_sa = SpatialAttention()

        # -------------------
        # Pure Mamba block
        # -------------------
        self.mamba = Mamba(
            d_model=in_ch,  # 输入维度必须 = 通道数
            d_state=16,
            d_conv=4,
            expand=2
        )

        self.fuse=Bottleneck(in_ch, out_ch)

    def forward(self, x_pre, x_cur):
        B, C, H, W = x_cur.shape
        N = H * W
        
        # previois conv
        x_pre = self.downsample2(x_pre)
        pre_sa = x_cur.mul(self.pre_sa(x_pre))

        # 将4D特征图转换为3D序列格式 [B, N, C]
        x = x_cur.view(B, C, N).transpose(1, 2)  # [B, N, C]
        x=self.mamba(x)
        # 转换回4D特征图格式 [B, C, H, W]
        x = x.transpose(1, 2).view(B, C, H, W)
        
        x=x+pre_sa+x_cur
        x_LocAndGlo = self.fuse(x)
        return x_LocAndGlo
  


