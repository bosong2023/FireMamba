from tqdm import tqdm
import utils
import os
import random
import argparse
import numpy as np
import sys

from torch.utils import data
from dataset.datatif import LandsatFireDataset
from metrics import StreamSegMetrics

from model.FireMambaNet import FireMambaNet
import torch.nn.functional as F
import torch
import torch.nn as nn

from torch.utils.tensorboard import SummaryWriter
from utils.myfunctions import *

from datetime import datetime


#Oceania
TRAIN_IMG_DIR = r"G:\Asia\Oceania\split_dataset_tif\train\images"
TRAIN_MASK_DIR = r"G:\Asia\Oceania\split_dataset_tif\train\labels"
VAL_IMG_DIR = r"G:\Asia\Oceania\split_dataset_tif\val\images"
VAL_MASK_DIR = r"G:\Asia\Oceania\split_dataset_tif\val\labels"
dataset_name = 'Oceania'


save_dir = "SHKPB765"+dataset_name
runs_dir = 'runsB765'+dataset_name
# 波段765组合（波段索引从0开始，7=第8波段，6=第7波段，5=第6波段）
Bands=[7, 6, 5]


def get_argparser():
    parser = argparse.ArgumentParser()
    
    #parser.add_argument("--trainset_path", type=str,  default='..', help="path to Dataset")
    #parser.add_argument("--testset_path", type=str,  default='..', help="path to Dataset")
    parser.add_argument("--dataset", type=str, default=dataset_name, help='Name of dataset')

    parser.add_argument("--model", type=str, default='FireMambaNet',
        help='model name:[FireMambaNet]')
    parser.add_argument("--batch_size", type=int, default=4,
                        help='batch size ')
    parser.add_argument("--trainsize", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=100,
                        help="epoch number (default: 60)")
    parser.add_argument("--total_itrs", type=int, default=30e3,
                        help="total_itrs")
    parser.add_argument("--lr", type=float, default=0.005,
                        help="learning rate (default: 0.001)")
    parser.add_argument("--lr_policy", type=str, default='poly', choices=['poly', 'step'],
                        help="learning rate scheduler policy")
    parser.add_argument("--step_size", type=int, default=10)
    parser.add_argument("--num_classes", type=int, default=2,
                        help='num_classes')
    parser.add_argument("--threshold", type=float, default=0.5,
                     help='threshold to predict foreground')  


    parser.add_argument("--n_cpu", type=int, default=2,
                        help="download datasets")
    
    parser.add_argument("--ckpt", type=str,
            default=None, help="restore from checkpoint")
    parser.add_argument("--loss_type", type=str, default='bi', 
                        help="loss type:[bce, bi]")
    parser.add_argument("--gpu_id", type=str, default='0', help="GPU ID")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help='weight decay (default: 1e-4)')
    parser.add_argument("--random_seed", type=int, default=1,
                        help="random seed (default: 1)")
    parser.add_argument("--val_interval", type=int, default=5,
                        help="epoch interval for eval (default: 100)")

    return parser


def get_dataset(opts):
    """获取数据集 - 使用波段766"""
    train_dst = LandsatFireDataset(image_dir=TRAIN_IMG_DIR, mask_dir=TRAIN_MASK_DIR, 
                                   bands=Bands, transform=None, target_size=(opts.trainsize, opts.trainsize))
    val_dst = LandsatFireDataset(image_dir=VAL_IMG_DIR, mask_dir=VAL_MASK_DIR, 
                                 bands=Bands, transform=None, target_size=(opts.trainsize, opts.trainsize))

    return train_dst, val_dst

def validate(opts, model, loader, device, metrics):
    metrics.reset()
    with torch.no_grad():
        for i, (images, labels) in tqdm(enumerate(loader)):

            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)

            s1,s2,s3,s4,s5,s6, s1_sig,s2_sig,s3_sig,s4_sig,s5_sig,s6_sig= model(images)
              
            outputs=s1_sig
            outputs=outputs.squeeze()
            outputs[outputs>=opts.threshold]=1
            outputs[outputs<opts.threshold]=0
            
            preds = outputs.detach().cpu().numpy()
            
            preds=preds.astype(int)
            targets = labels.cpu().numpy()
            if targets.shape[0]==1:
                targets=targets.squeeze()
           
            metrics.update(targets, preds)   

        score = metrics.get_results()
    return score


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CE = torch.nn.BCEWithLogitsLoss()
MSE = torch.nn.MSELoss()
IOU = IOU(reduction='mean')



def mainGMSB765_Seed2():

    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    if not os.path.exists(runs_dir):
        os.makedirs(runs_dir, exist_ok=True)
    opts = get_argparser().parse_args()

     # 自动生成包含模型名称和时间戳的文件夹名称
    current_time = datetime.now().strftime("%b%d_%H-%M-%S")
    log_dir = runs_dir+f"/{current_time}_{opts.model}_{opts.dataset}"
    tb_writer = SummaryWriter(log_dir=log_dir)

    torch.cuda.empty_cache()
    os.environ['CUDA_VISIBLE_DEVICES'] = opts.gpu_id
    
    print("Device: %s" % device)

    torch.manual_seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    random.seed(opts.random_seed)

    train_dst, val_dst = get_dataset(opts)
    opts.total_itrs=opts.epochs * (len(train_dst) // opts.batch_size)
    print('opts:',opts)

    train_loader = data.DataLoader(
        train_dst, batch_size=opts.batch_size, shuffle=True, num_workers=opts.n_cpu,
        drop_last=True)  
    val_loader = data.DataLoader(
        val_dst, batch_size=opts.batch_size, shuffle=True, num_workers=opts.n_cpu)
    print("Dataset: %s, Train set: %d, Val set: %d" %
          (opts.dataset, len(train_dst), len(val_dst)))
    print("Training will save best model based on IoU score")


    model = eval(opts.model)() #model=FPSU2Net().to(device)



    optimizer = torch.optim.Adam(model.parameters(), lr=opts.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=opts.weight_decay)
    metrics = StreamSegMetrics(opts.num_classes)

    if opts.lr_policy == 'poly':
        scheduler = utils.PolyLR(optimizer, opts.total_itrs, power=0.9)
    elif opts.lr_policy == 'step':
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=opts.step_size, gamma=0.1)

    def save_ckpt(path, is_best=False):
        checkpoint = {
            "epoch": epoch+1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_iou": best_iou,
            "best_epoch": best_epoch,
        }
        torch.save(checkpoint, path)
        if is_best:
            print("Best model saved as %s (IoU: %.4f)" % (path, best_iou))
        else:
            print("Model saved as %s" % path)  
        
    cur_epoch=0
    best_iou = 0.0  # 初始化最佳IoU
    best_epoch = 0  # 记录最佳IoU对应的epoch
    
    if opts.ckpt is not None and os.path.isfile(opts.ckpt):
        checkpoint = torch.load(opts.ckpt, map_location=torch.device('cpu'))
        model.load_state_dict(checkpoint["model_state"])
        model=model.to(device)
        
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        cur_epoch = checkpoint["epoch"]   
        
        # 如果checkpoint包含最佳IoU信息，恢复它
        if "best_iou" in checkpoint:
            best_iou = checkpoint["best_iou"]
            best_epoch = checkpoint["best_epoch"]
            print("Model restored from %s (best IoU: %.4f at epoch %d)" % (opts.ckpt, best_iou, best_epoch))
        else:
            print("Model restored from %s" % opts.ckpt)
        del checkpoint  # free memory
    else:
        print("[!] Retrain")
        model=model.to(device)


    for epoch in range(cur_epoch,opts.epochs):
        model.train()
        cur_itrs=0
        running_loss = 0.0
        
        # 创建训练进度条
        data_loader = tqdm(train_loader, file=sys.stdout, 
                          desc="Epoch {}/{}".format(epoch+1, opts.epochs))
        
        for (images, gts) in data_loader:
            cur_itrs += 1

            images = images.to(device, dtype=torch.float32)
            gts = gts.to(device, dtype=torch.float32)

            optimizer.zero_grad()
           
            s1,s2,s3,s4,s5,s6,s1_sig,s2_sig,s3_sig,s4_sig,s5_sig,s6_sig= model(images)
            
            loss1 = CE(s1, gts.unsqueeze(1)) + IOU(s1_sig, gts)
            loss2 = CE(s2, gts.unsqueeze(1)) + IOU(s2_sig, gts)
            loss3 = CE(s3, gts.unsqueeze(1)) + IOU(s3_sig, gts)
            loss4 = CE(s4, gts.unsqueeze(1)) + IOU(s4_sig, gts)
            loss5 = CE(s5, gts.unsqueeze(1)) + IOU(s5_sig, gts)
            loss6 = CE(s6, gts.unsqueeze(1)) + IOU(s6_sig, gts)
            
            total_loss = loss1 + loss2/2 + loss3/4 +loss4/8 + loss5/16 + loss6/32
            
            running_loss += total_loss.data.item()

            total_loss.backward()
            optimizer.step()

            # 更新进度条显示
            avg_loss = running_loss / cur_itrs
            data_loader.set_postfix(loss=f"{avg_loss:.4f}", 
                                  lr=f"{optimizer.param_groups[0]['lr']:.6f}")
            
            scheduler.step()
        
        # 关闭当前epoch的进度条
        data_loader.close()

        model.eval()
        # 为验证过程创建进度条
        val_loader_with_progress = tqdm(val_loader, file=sys.stdout, desc="Validating")
        val_score = validate(
            opts=opts, model=model, loader=val_loader_with_progress, device=device, metrics=metrics)
        val_loader_with_progress.close()
        
        print('val_score:',val_score)
        
        # 获取当前IoU（火灾类别的IoU）
        current_iou = val_score['Class IoU'][1]  # 假设类别1是火灾
        
        # 打印当前epoch的验证结果摘要（单行输出）
        print(f"Epoch {epoch+1}/{opts.epochs} - Val: MeanIoU={val_score['Mean IoU']:.4f}, FireIoU={current_iou:.4f}, BestIoU={best_iou:.4f}@{best_epoch}")
        
        # 如果当前IoU优于最佳IoU，保存最佳模型
        if current_iou > best_iou:
            best_iou = current_iou
            best_epoch = epoch + 1
            save_ckpt(save_dir+f'/best_{opts.model}_{opts.dataset}_{best_iou*100:.2f}.pth', is_best=True)
            print("🎉 New best model found! IoU: %.4f at epoch %d" % (best_iou, best_epoch))
        elif current_iou == best_iou and best_iou > 0:
            print("✨ IoU matches best score: %.4f" % current_iou)
        else:
            print("📊 Current IoU: %.4f (best: %.4f)" % (current_iou, best_iou))
    
        tags = ["train_loss", "learning_rate","Mean_Acc","Mean_IoU","Fire_IoU","Best_IoU"]

        tb_writer.add_scalar(tags[0], (running_loss/cur_itrs), epoch)
        tb_writer.add_scalar(tags[1], optimizer.param_groups[0]["lr"], epoch)
        tb_writer.add_scalar(tags[2], val_score['Mean Acc'], epoch)
        tb_writer.add_scalar(tags[3], val_score['Mean IoU'], epoch)
        tb_writer.add_scalar(tags[4], val_score['Class IoU'][1], epoch)
        tb_writer.add_scalar(tags[5], best_iou, epoch)


if __name__ == '__main__':
    mainGMSB765_Seed2()
