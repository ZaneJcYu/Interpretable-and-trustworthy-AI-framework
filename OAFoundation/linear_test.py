import argparse
import matplotlib.pyplot as plt
import os
import torch
import numpy as np
import models_mae
from models_linear import LinearModel
from utils.dataget import linear_dataget_eval
from utils.dataget import csv_screen

from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

import csv


def LinearEval(data_loader, model,args):
    ids = []
    labels = []
    prs = []
    pr_labels = []
    model.eval()
    for idx, samples in enumerate(data_loader):
        ids.extend(samples)
        raws,label = linear_dataget_eval(samples,args.csv_dir,args.index,args.data_test,label_mode=True)
        raws = raws.to(args.device, non_blocking=True)
        pred_pr, pred_label, _ = model(raws)
        pred_pr = pred_pr.cpu().detach().numpy()
        pred_label = pred_label.cpu().detach().numpy()
        label = label.detach().numpy()
        labels.extend(label)
        prs.extend(pred_pr)
        pr_labels.extend(pred_label)
        print('Batch%d:'%(idx+1),torch.cuda.memory_reserved(args.device)/1024//1024, 
              'MiB',torch.cuda.memory_allocated(args.device)/1024//1024,'MiB', len(labels),len(pr_labels))
    return ids, labels, prs, pr_labels


def get_args_parser():
    parser = argparse.ArgumentParser('Linear eval', add_help=False)
    parser.add_argument('--batch_size', default=4, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    # Model parameters
    parser.add_argument('--model', default='mae_vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--mae_ckpt', default='.',
                        type=str,
                        help='MAE encoder ckpt to be loaded')
    parser.add_argument('--l_ckpt', default='.',
                        type=str,
                        help='MAE encoder ckpt to be loaded')
    parser.add_argument('--input_size', default=384, type=int,
                        help='images input size')
    parser.add_argument('--mask_ratio', default=0.0, type=float,
                        help='Masking ratio (percentage of removed patches).')

    # Dataset parameters
    parser.add_argument('--data_test', 
                        default='.', type=str,
                        help='dataset train path')
    parser.add_argument('--index', 
                        default=16, type=int,
                        help='label index')
    parser.add_argument('--csv_dir', 
                        default='.', type=str,
                        help='label data path') 
    parser.add_argument('--device', default='cuda:0',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=2024, type=int)

    # Save parameters
    parser.add_argument('--save_csv',
                        default = '.',
                        type=str)
    parser.add_argument('--save_fig',
                        default= '.',
                        type=str)
    parser.add_argument('--auc_record',
                        default= '.',
                        type=str)
    parser.add_argument('--save_dir',
                        default= '.',
                        type=str)

    return parser


#### Model Initialization ####
args = get_args_parser()
args = args.parse_args()


os.makedirs(args.save_dir, exist_ok=True)

torch.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device(args.device)
with torch.no_grad():
    ckpt_dir = args.mae_ckpt
    ckpt = torch.load(ckpt_dir,map_location='cpu')
    arch = 'mae_vit_base_patch16'
    mae_model = getattr(models_mae, arch)()
    msg = mae_model.load_state_dict(ckpt['model'], strict=False)
    print(msg)


    ckpt2_dir = args.l_ckpt
    ckpt2 = torch.load(ckpt2_dir,map_location='cpu')
    model = LinearModel(mae_model).to(device)
    msg2 = model.load_state_dict(ckpt2['model'], strict=False)
    print(msg2)
print(torch.cuda.memory_reserved(device)/1024//1024, 'MiB',torch.cuda.memory_allocated(device)/1024//1024,'MiB')

for _, p in mae_model.named_parameters():
    p.requires_grad = False
for _, p in model.named_parameters():
    p.requires_grad = False

#### Data Load ####
dataset_test = csv_screen(args.csv_dir, args.index, 'eval')
print(dataset_test.shape)
sampler_test = torch.utils.data.SequentialSampler(dataset_test)
data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        drop_last=True,
    )
print('#### Data Loaded ####')


#### Prediction ####
ids, labels, prs, pr_labels = LinearEval(data_loader_test, model,args)
filename = args.save_csv
combined_lists = zip(ids, labels,prs,pr_labels)

with open(filename,'w',newline='') as csvfile:
    csv_writer = csv.writer(csvfile)
    csv_writer.writerow(['Id','Ground Truth','Probability','Pred label'])
    csv_writer.writerows(combined_lists)
print('#### Data recorded ####')


#### metrices ####
file = np.loadtxt(filename,str,delimiter=',',skiprows=1)
labels = file[:,1].astype(np.uint8)
pr_labels = file[:,-1].astype(np.uint8)
prs = file[:,2].astype(np.float32)
cm = confusion_matrix(labels, pr_labels)
print('Confusion Matrix:')
print(cm)

fpr,tpr,thr = roc_curve(labels,prs)
auc = roc_auc_score(labels,prs)
#print(thr)

plt.figure(figsize=(10,10))
plt.plot(fpr,tpr,color='blue',label='ROC Curve (AUC = {:.3f})'.format(auc))
plt.plot([0,1],[0,1])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig(args.save_fig)

with open(args.auc_record, 'a') as txtfile:
    tmp_row = args.save_fig + ':' + str(auc) + '\n'
    txtfile.write(tmp_row)