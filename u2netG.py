import torch
import torch.nn as nn
import torch.nn.functional as F

# ========== 工具函数区 ==========
def _upsample_like(src, tar):
    """上采样 src 到 tar 尺寸"""
    return F.interpolate(src, size=tar.shape[2:], mode='bilinear', align_corners=False)


def gate_fuse(feat, gate):
    """
    对齐通道维度并融合 gate。
    feat: (B, C1, H, W)
    gate: (B, C2, H', W')
    """
    g = F.interpolate(gate, size=feat.shape[2:], mode='nearest')
    if g.shape[1] != feat.shape[1]:
        # 若通道不匹配，则广播融合（取均值再重复）
        g = g.mean(dim=1, keepdim=True).repeat(1, feat.shape[1], 1, 1)
    return g


# ========== 动态卷积实现 ==========
class DynamicConv2d(nn.Module):
    """
    动态卷积：根据 gate 特征动态生成卷积核权重。
    用于增强 gate 控制下的特征自适应性。
    """
    def __init__(self, in_ch, out_ch, kernel_size=3, reduction=4):
        super(DynamicConv2d, self).__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.kernel_size = kernel_size
        hidden_dim = max(in_ch // reduction, 4)
        self.generate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, hidden_dim, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_ch * in_ch * kernel_size * kernel_size, 1)
        )
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x, gate_feat):
        B, C, H, W = x.shape
        # 动态生成卷积权重
        weight = self.generate(gate_feat).view(
            B, self.out_ch, self.in_ch, self.kernel_size, self.kernel_size
        )

        # 按 batch 分组执行卷积
        x = x.view(1, B * C, H, W)
        weight = weight.view(B * self.out_ch, self.in_ch, self.kernel_size, self.kernel_size)
        out = F.conv2d(x, weight, bias=None, stride=1, padding=self.kernel_size // 2, groups=B)
        out = out.view(B, self.out_ch, H, W)
        out = out + self.bias.view(1, -1, 1, 1)
        return out


# ========== Transformer-Gate ==========
class TransformerGate(nn.Module):
    """
    Transformer风格的门控模块，用于在 RSU_G 中引入全局注意力。
    """
    def __init__(self, dim, num_heads=4, dropout=0.0):
        super(TransformerGate, self).__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout)
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: (B, C, H, W)
        输出与输入同尺寸的门控掩码
        """
        B, C, H, W = x.shape
        feat = x.flatten(2).permute(2, 0, 1)  # (HW, B, C)
        feat = self.norm(feat)
        attn_out, _ = self.attn(feat, feat, feat)
        attn_out = attn_out.permute(1, 2, 0).view(B, C, H, W)
        gate = self.proj(attn_out.mean(dim=[2, 3]).unsqueeze(-1).unsqueeze(-1))
        return gate


# =========================================================
# 🔹 工具函数
# =========================================================
def _upsample_like(src, tar):
    return F.interpolate(src, size=tar.shape[2:], mode='bilinear', align_corners=False)

def gate_fuse(feat, gate):
    """
    对齐通道维度并融合 gate。
    feat: 特征 (B, C1, H, W)
    gate: 门控 (B, C2, H', W')
    """
    g = F.interpolate(gate, size=feat.shape[2:], mode='nearest')
    if g.shape[1] != feat.shape[1]:
        g = g.mean(dim=1, keepdim=True).repeat(1, feat.shape[1], 1, 1)
    return g

# =========================================================
# 🔹 基础卷积模块
# =========================================================
class REBNCONV(nn.Module):
    def __init__(self, in_ch, out_ch, dirate=1):
        super(REBNCONV, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1 * dirate, dilation=dirate),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

# =========================================================
# 🔹 RSU7_G
# =========================================================
class RSU7_G(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU7_G, self).__init__()

        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.pool1 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool2 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool3 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool4 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv5 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool5 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv6 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.rebnconv7 = REBNCONV(mid_ch, mid_ch, dirate=2)

        # decoder
        self.rebnconv6d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv5d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv4d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)

        # gates
        self.gate6 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate5 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(out_ch, out_ch, 1), nn.Sigmoid())

    def forward(self, x):
        hx = x
        hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin); hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx);   hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx);   hx = self.pool3(hx3)
        hx4 = self.rebnconv4(hx);   hx = self.pool4(hx4)
        hx5 = self.rebnconv5(hx);   hx = self.pool5(hx5)
        hx6 = self.rebnconv6(hx)
        hx7 = self.rebnconv7(hx6)

        # decoder + gate交互
        hx6d = self.rebnconv6d(torch.cat((hx7, hx6), 1))
        g6 = self.gate6(hx6d); hx6d = hx6d * g6

        hx5d = self.rebnconv5d(torch.cat((_upsample_like(hx6d, hx5), hx5), 1))
        g5 = self.gate5(hx5d + gate_fuse(hx5d, g6)); hx5d = hx5d * g5

        hx4d = self.rebnconv4d(torch.cat((_upsample_like(hx5d, hx4), hx4), 1))
        g4 = self.gate4(hx4d + gate_fuse(hx4d, g5)); hx4d = hx4d * g4

        hx3d = self.rebnconv3d(torch.cat((_upsample_like(hx4d, hx3), hx3), 1))
        g3 = self.gate3(hx3d + gate_fuse(hx3d, g4)); hx3d = hx3d * g3

        hx2d = self.rebnconv2d(torch.cat((_upsample_like(hx3d, hx2), hx2), 1))
        g2 = self.gate2(hx2d + gate_fuse(hx2d, g3)); hx2d = hx2d * g2


        hx1d = self.rebnconv1d(torch.cat((_upsample_like(hx2d, hx1), hx1), 1))
        g1 = self.gate1(hx1d + gate_fuse(hx1d, g2)); hx1d = hx1d * g1

        return hx1d + hxin

# =========================================================
# 🔹 RSU6_G
# =========================================================
class RSU6_G(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU6_G, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, 1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, 1)
        self.pool1 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, 1)
        self.pool2 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, 1)
        self.pool3 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, 1)
        self.pool4 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv5 = REBNCONV(mid_ch, mid_ch, 1)
        self.rebnconv6 = REBNCONV(mid_ch, mid_ch, 2)

        self.rebnconv5d = REBNCONV(mid_ch * 2, mid_ch, 1)
        self.rebnconv4d = REBNCONV(mid_ch * 2, mid_ch, 1)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, 1)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, 1)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, 1)

        self.gate5 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(out_ch, out_ch, 1), nn.Sigmoid())

    def forward(self, x):
        hx = x; hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin); hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx); hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx); hx = self.pool3(hx3)
        hx4 = self.rebnconv4(hx); hx = self.pool4(hx4)
        hx5 = self.rebnconv5(hx)
        hx6 = self.rebnconv6(hx5)

        hx5d = self.rebnconv5d(torch.cat((hx6, hx5), 1))
        g5 = self.gate5(hx5d); hx5d = hx5d * g5

        hx4d = self.rebnconv4d(torch.cat((_upsample_like(hx5d, hx4), hx4), 1))
        g4 = self.gate4(hx4d + gate_fuse(hx4d, g5)); hx4d = hx4d * g4

        hx3d = self.rebnconv3d(torch.cat((_upsample_like(hx4d, hx3), hx3), 1))
        g3 = self.gate3(hx3d + gate_fuse(hx3d, g4)); hx3d = hx3d * g3

        hx2d = self.rebnconv2d(torch.cat((_upsample_like(hx3d, hx2), hx2), 1))
        g2 = self.gate2(hx2d + gate_fuse(hx2d, g3)); hx2d = hx2d * g2

        hx1d = self.rebnconv1d(torch.cat((_upsample_like(hx2d, hx1), hx1), 1))
        g1 = self.gate1(hx1d + gate_fuse(hx1d, g2)); hx1d = hx1d * g1

        return hx1d + hxin

# =========================================================
# RSU5_G, RSU4_G, RSU4F_G 同理（逻辑完全一致，仅层数不同）
# 你可以按此结构复制修改，gate_fuse逻辑保持一致。
# =========================================================

class RSU5_G(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU5_G, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch)
        self.pool1 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch)
        self.pool2 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch)
        self.pool3 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch)
        self.rebnconv5 = REBNCONV(mid_ch, mid_ch, dirate=2)

        # decoder
        self.rebnconv4d = REBNCONV(mid_ch * 2, mid_ch)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch)

        # gates
        self.gate4 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(out_ch, out_ch, 1), nn.Sigmoid())

    def forward(self, x):
        hx = x; hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin); hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx); hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx); hx = self.pool3(hx3)
        hx4 = self.rebnconv4(hx)
        hx5 = self.rebnconv5(hx4)

        # decoder + gates
        hx4d = self.rebnconv4d(torch.cat((hx5, hx4), 1))
        g4 = self.gate4(hx4d); hx4d = hx4d * g4

        hx3d = self.rebnconv3d(torch.cat((_upsample_like(hx4d, hx3), hx3), 1))
        g3 = self.gate3(hx3d + gate_fuse(hx3d, g4)); hx3d = hx3d * g3

        hx2d = self.rebnconv2d(torch.cat((_upsample_like(hx3d, hx2), hx2), 1))
        g2 = self.gate2(hx2d + gate_fuse(hx2d, g3)); hx2d = hx2d * g2

        hx1d = self.rebnconv1d(torch.cat((_upsample_like(hx2d, hx1), hx1), 1))
        g1 = self.gate1(hx1d + gate_fuse(hx1d, g2)); hx1d = hx1d * g1

        return hx1d + hxin

class RSU4_G(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU4_G, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch)
        self.pool1 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch)
        self.pool2 = nn.MaxPool2d(2, 2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=2)

        # decoder
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch)

        # gates
        self.gate3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(out_ch, out_ch, 1), nn.Sigmoid())

    def forward(self, x):
        hx = x; hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin); hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx); hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx)
        hx4 = self.rebnconv4(hx3)

        hx3d = self.rebnconv3d(torch.cat((hx4, hx3), 1))
        g3 = self.gate3(hx3d); hx3d = hx3d * g3

        hx2d = self.rebnconv2d(torch.cat((_upsample_like(hx3d, hx2), hx2), 1))
        g2 = self.gate2(hx2d + gate_fuse(hx2d, g3)); hx2d = hx2d * g2

        hx1d = self.rebnconv1d(torch.cat((_upsample_like(hx2d, hx1), hx1), 1))
        g1 = self.gate1(hx1d + gate_fuse(hx1d, g2)); hx1d = hx1d * g1

        return hx1d + hxin
class RSU4F_G(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU4F_G, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=2)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=4)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=8)

        # decoder
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=4)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=2)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)

        # gates
        self.gate3 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(mid_ch, mid_ch, 1), nn.Sigmoid())
        self.gate1 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(out_ch, out_ch, 1), nn.Sigmoid())

    def forward(self, x):
        hx = x; hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin)
        hx2 = self.rebnconv2(hx1)
        hx3 = self.rebnconv3(hx2)
        hx4 = self.rebnconv4(hx3)

        hx3d = self.rebnconv3d(torch.cat((hx4, hx3), 1))
        g3 = self.gate3(hx3d); hx3d = hx3d * g3

        hx2d = self.rebnconv2d(torch.cat((hx3d, hx2), 1))
        g2 = self.gate2(hx2d + gate_fuse(hx2d, g3)); hx2d = hx2d * g2

        hx1d = self.rebnconv1d(torch.cat((hx2d, hx1), 1))
        g1 = self.gate1(hx1d + gate_fuse(hx1d, g2)); hx1d = hx1d * g1

        return hx1d + hxin

