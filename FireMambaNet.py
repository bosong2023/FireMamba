import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from u2netG import *

from modulesOur import *

## upsample tensor 'src' to have the same spatial size with tensor 'tar'
def _upsample_like(src,tar):
    src = F.interpolate(src,size=tar.shape[2:],mode='bilinear')
    return src



class StripPool(nn.Module):
    """
    0° + 90° + 45° 三方向 Strip Pooling
    输入: x (B,C,H,W)   输出: 同形残差特征
    """
    def __init__(self, channels):
        super().__init__()
        # ---------- 0° & 90° ----------
        self.h_pool = nn.AdaptiveAvgPool2d((None, 1))   # 水平
        self.w_pool = nn.AdaptiveAvgPool2d((1, None))   # 垂直
        self.h_conv = nn.Conv1d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.w_conv = nn.Conv1d(channels, channels, 3, 1, 1, groups=channels, bias=False)

        # ---------- 45° ----------
        self.angle = 45.
        self.conv45 = nn.Conv1d(channels, channels, 3, 1, 1, groups=channels, bias=False)

        # 可学习门控，初始 0
        self.gamma = nn.Parameter(torch.zeros(1))

    # ------------- 0° / 90° -------------
    def _hw_strip(self, x):
        h = self.h_pool(x).squeeze(-1)          # B,C,H
        h = self.h_conv(h).unsqueeze(-1)        # B,C,H,1
        w = self.w_pool(x).squeeze(-2)          # B,C,W
        w = self.w_conv(w).unsqueeze(-2)        # B,C,1,W
        return torch.sigmoid(h + w)

    # ------------- 45° -------------
    def _45_strip(self, x):
        B, C, H, W = x.shape
        # 1. 生成逆时针 45° 旋转矩阵
        theta = self.angle * 3.1415926 / 180
        cos, sin = torch.cos(torch.tensor(theta, device=x.device)), \
                   torch.sin(torch.tensor(theta, device=x.device))
        rot = torch.tensor([[cos, -sin, 0.],
                            [sin,  cos, 0.]], dtype=x.dtype, device=x.device)  # 2×3
        # 将旋转矩阵扩展到批次大小，从[2,3]变为[B,2,3]
        rot_batch = rot.unsqueeze(0).expand(B, -1, -1)
        grid = F.affine_grid(rot_batch, (B, 1, H, W), align_corners=False)
        x_rot = F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

        # 2. 水平条带池化 + 1-D 卷积
        strip = F.adaptive_avg_pool2d(x_rot, (H, 1))  # B,C,H,1
        strip = self.conv45(strip.squeeze(-1)).unsqueeze(-1)  # B,C,H,1

        # 3. 旋转回去
        rot_inv = torch.tensor([[ cos,  sin, 0.],
                                [-sin,  cos, 0.]], dtype=x.dtype, device=x.device)
        # 将反向旋转矩阵也扩展到批次大小，从[2,3]变为[B,2,3]
        rot_inv_batch = rot_inv.unsqueeze(0).expand(B, -1, -1)
        grid_inv = F.affine_grid(rot_inv_batch, (B, 1, H, W), align_corners=False)
        att_rot = F.grid_sample(strip.expand(-1, -1, H, W), grid_inv,
                                mode='bilinear', padding_mode='zeros', align_corners=False)
        return torch.sigmoid(att_rot)

    # ------------- 总融合 -------------
    def forward(self, x):
        att_hw  = self._hw_strip(x)   # 0° + 90°
        att_45  = self._45_strip(x)   # 45°
        # 三方向平均（也可 concat 再 1×1，但平均最轻量）
        att = (att_hw + att_45) / 2.
        return x * att + x

class FDCM(nn.Module):
    def __init__(self, channels=512 ):
        super().__init__()
        self.branch1 = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(channels, channels, 1))
        self.branch2 = StripPool(channels)
        self.branch3 = nn.Sequential(nn.AvgPool2d(3, 1, 1),
                                     nn.Conv2d(channels, channels, 1))
        self.conv = nn.Conv2d(channels * 3, channels, 1)

    def forward(self, x):
        # 保存原始输入的统计信息用于比较
        #x_mean = x.mean().item()
        #x_std = x.std().item()
        #x_min = x.min().item()
        #x_max = x.max().item()
        #
        # 前向传播
        b1 = F.interpolate(self.branch1(x), size=x.shape[2:], mode='bilinear', align_corners=False)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        out = torch.cat([b1, b2, b3], dim=1)
        result = x + self.conv(out)
        
        ## 计算输出的统计信息
        #result_mean = result.mean().item()
        #result_std = result.std().item()
        #result_min = result.min().item()
        #result_max = result.max().item()
        #
        ## 打印变化信息
        #print(f"\n[FDCM/SCPP2 Debug Info]")
        #print(f"Input  -> Mean: {x_mean:.6f}, Std: {x_std:.6f}, Min: {x_min:.6f}, Max: {x_max:.6f}")
        #print(f"Output -> Mean: {result_mean:.6f}, Std: {result_std:.6f}, Min: {result_min:.6f}, Max: {result_max:.6f}")
        #print(f"Change -> Mean: {result_mean - x_mean:.6f}, Std: {result_std - x_std:.6f}")
        #print(f"Branch shapes: b1={b1.shape}, b2={b2.shape}, b3={b3.shape}, out={out.shape}")
        
        return result




class FireMambaNet(nn.Module):

    def __init__(self,in_ch=3,out_ch=1, **kwargs):
        super(FireMambaNet,self).__init__()
        self.fdcm=FDCM(64)
        
        self.stage1 = RSU7_G(in_ch,16,64)
        self.pool12 = nn.MaxPool2d(2,stride=2,ceil_mode=True)

        self.stage2 = RSU6_G(64,16,64)
        self.pool23 = nn.MaxPool2d(2,stride=2,ceil_mode=True)

        self.stage3 = RSU5_G(64,16,64)
        self.pool34 = nn.MaxPool2d(2,stride=2,ceil_mode=True)

        self.stage4 = RSU4_G(64,16,64)
        self.pool45 = nn.MaxPool2d(2,stride=2,ceil_mode=True)

        self.stage5 = RSU4F_G(64,16,64)
        self.pool56 = nn.MaxPool2d(2,stride=2,ceil_mode=True)

        self.ma1=MAM_Mamba1(64,64)
        self.ma2=MAM_Mamba(64,64)
        self.ma3=MAM_Mamba(64,64)
        self.ma4=MAM_Mamba(64,64)
        self.ma5=MAM_Mamba5(64,64)
        
        self.stage6 = RSU4F_G(64,16,64)
        
        
        # decoder
        self.stage5d = RSU4F_G(128,16,64)
        self.stage4d = RSU4_G(128,16,64)
        self.stage3d = RSU5_G(128,16,64)
        self.stage2d = RSU6_G(128,16,64)
        self.stage1d = RSU7_G(128,16,64)

        self.side1 = nn.Conv2d(64,out_ch,3,padding=1)
        self.side2 = nn.Conv2d(64,out_ch,3,padding=1)
        self.side3 = nn.Conv2d(64,out_ch,3,padding=1)
        self.side4 = nn.Conv2d(64,out_ch,3,padding=1)
        self.side5 = nn.Conv2d(64,out_ch,3,padding=1)
        self.side6 = nn.Conv2d(64,out_ch,3,padding=1)

    def forward(self,x):

        hx = x

        #stage 1
        hx1 = self.stage1(hx) # RSU7
        hx = self.pool12(hx1)
      
        #stage 2
        hx2 = self.stage2(hx) # RSU6
        hx = self.pool23(hx2)

        #stage 3
        hx3 = self.stage3(hx) # RSU5
        hx = self.pool34(hx3)

        #stage 4
        hx4 = self.stage4(hx) # RSU4
        hx4 = self.fdcm(hx4)
        hx = self.pool45(hx4)

        #stage 5
        hx5 = self.stage5(hx) # RSU4F
        hx = self.pool56(hx5)
 
        #stage 6
        hx6 = self.stage6(hx) # Bottleneck
        hx6up = _upsample_like(hx6,hx5)

        #decoder
        c5=self.ma5(hx4, hx5)
        hx5d = self.stage5d(torch.cat((hx6up,c5),1))
        hx5dup = _upsample_like(hx5d,hx4)

        c4=self.ma4(hx3, hx4, hx5)
        hx4d = self.stage4d(torch.cat((hx5dup,c4),1))
        hx4dup = _upsample_like(hx4d,hx3)

        c3=self.ma3(hx2,hx3,hx4)
        hx3d = self.stage3d(torch.cat((hx4dup,c3),1))
        hx3dup = _upsample_like(hx3d,hx2)

        c2=self.ma2(hx1,hx2,hx3)
        hx2d = self.stage2d(torch.cat((hx3dup,c2),1))
        hx2dup = _upsample_like(hx2d,hx1)

        c1=self.ma1(hx1,hx2)
        hx1d = self.stage1d(torch.cat((hx2dup,c1),1))

        #side output
        d1 = self.side1(hx1d)

        d2 = self.side2(hx2d)
        d2 = _upsample_like(d2,d1)

        d3 = self.side3(hx3d)
        d3 = _upsample_like(d3,d1)

        d4 = self.side4(hx4d)
        d4 = _upsample_like(d4,d1)

        d5 = self.side5(hx5d)
        d5 = _upsample_like(d5,d1)

        d6 = self.side6(hx6)
        d6 = _upsample_like(d6,d1)

        return d1,d2,d3,d4,d5,d6, torch.sigmoid(d1), torch.sigmoid(d2), torch.sigmoid(d3), torch.sigmoid(d4), torch.sigmoid(d5), torch.sigmoid(d6)



if __name__=="__main__":


    import time
    import numpy as np
    
    # 检查CUDA是否可用
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建模型并移动到CUDA
    model = FireMambaNet()
    model = model.to(device)
    model.eval()
    
    x = torch.randn(1,3,256,256).to(device)  # 将输入张量也移动到CUDA设备
    start_time = time.time()
    
    # 推理100次
    for i in range(100):
        with torch.no_grad():  # 推理模式下不需要计算梯度
            out = model(x)
    
    end_time = time.time()
    print(f"推理100次耗时: {end_time-start_time:.2f}秒")
    print(f"推理100次平均耗时: {(end_time-start_time)/100:.2f}秒")
    print(f"推理100次FPS: {100/(end_time-start_time):.2f}")
    
    print(out[0].shape)

    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    print("\n" + "="*50)
    print("📊 模型参数统计")
    print("="*50)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"非训练参数量: {non_trainable_params:,}")
    print(f"模型大小 (约): {total_params * 4 / (1024**2):.2f} MB")  # float32 = 4 bytes
    
    # 创建输入数据并移动到CUDA
    x = torch.randn(1,3,256,256).to(device)
    
    # 预热模型
    print("\n🔥 模型预热中...")
    for _ in range(10):
        _ = model(x)
    
    # 计算FLOPs (使用thop库，如果可用)
    try:
        from thop import profile
        flops, params = profile(model, inputs=(x,), verbose=False)
        print(f"\n📈 计算复杂度")
        print("-"*30)
        print(f"FLOPs: {flops:,}")
        print(f"GFLOPs: {flops / 1e9:.2f}")
        print(f"参数数量: {params:,}")
    except ImportError:
        print("\n⚠️  未安装thop库，无法计算FLOPs")
        print("安装命令: pip install thop")
        flops = None

    

    



 