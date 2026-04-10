import argparse
import datetime
import json
import numpy as np
import os
import time
#from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter


#assert timm.__version__ == "0.3.2" # version check
import timm.optim.optim_factory as optim_factory


import utils.misc as misc
from utils.dataget import csv_screen
#from utils.datasets import build_dataset
from utils.misc import NativeScalerWithGradNormCount as NativeScaler

import models_mae
from models_linear import LinearModel
from engine_linear import train_one_epoch



def get_args_parser():
    parser = argparse.ArgumentParser('Linear training', add_help=False)
    parser.add_argument('--batch_size', default=24, type=int,   # maximum batch size for GPU is 30
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=41, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='mae_vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')
    parser.add_argument('--mae_ckpt', default='./your_path/checkpoint.pth',
                        help='MAE encoder checkpoint path, e.g., ./mae_pretrain_vit_base.pth',
                        type=str)
    parser.add_argument('--input_size', default=384, type=int,
                        help='images input size')
    parser.add_argument('--mask_ratio', default=0.0, type=float,
                        help='Masking ratio (percentage of removed patches).')
    parser.add_argument('--drop_path', type=float, default=0.1, metavar='PCT',
                        help='Drop path rate (default: 0.1)')
    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)

    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=1e-4, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.0,
                        help='layer-wise lr decay from ELECTRA/BEiT')

    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    # Dataset parameters
    parser.add_argument('--data_train',
                        default='./', type=str,
                        help='dataset train path')
    parser.add_argument('--ratio', 
                        default=9, type=int,
                        help='Negative:Positive ratio')
    parser.add_argument('--index', 
                        default=17, type=int,
                        help='label index')
    parser.add_argument('--csv_dir', 
                        default='./p18v10train_all.csv', type=str,
                        help='label data path') 
    parser.add_argument('--output_dir', default='./Vbase_p18v10/output/', type=str,
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./Vbase_p18v10/log/',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda:0',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=2024, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    parser.add_argument('--position', default=True, type=bool,
                        help='Position weight in patches.')
    parser.add_argument('--loss', default='ce', help='loss used in model(fc/ce)')

    

    return parser


def main(args):

    # Here's the file name, because mask & raw imgs have the same file name, map it by file name.
    if args.ratio > 1:  # ratio > 1 needs data balance in training and the loss will be focal loss
        dataset_train = csv_screen(args.csv_dir,args.index,balance=True) #remaining the label 0 samples only
    else:
        dataset_train = csv_screen(args.csv_dir,args.index,balance=False)
    print('Sample size:',len(dataset_train))
    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True


    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    log_writer = SummaryWriter(log_dir=args.log_dir)


    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    # define the model
    mae_model = models_mae.__dict__[args.model](norm_pix_loss=args.norm_pix_loss)
    ## Load mae model
    ckpt_dir = args.mae_ckpt
    ckpt = torch.load(ckpt_dir,map_location='cpu')
    arch = 'mae_vit_base_patch16'
    mae_model = getattr(models_mae, arch)()
    msg = mae_model.load_state_dict(ckpt['model'], strict=False)
    for _, p in mae_model.named_parameters():
        p.requires_grad = False
    print(msg)

    model = LinearModel(mae_model)
    # freeze all but the decoder
    for _, p in model.encoder.named_parameters():
        p.requires_grad = False

    model.to(device)

    model_without_ddp = model

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
    
    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)


    # following timm: set wd as 0 for bias and norm layers
    param_groups = optim_factory.param_groups_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    loss_scaler = NativeScaler()

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        train_stats = train_one_epoch(
            model, data_loader_train,
            optimizer, device, epoch, loss_scaler,
            log_writer=log_writer,
            args=args
        )
        if args.output_dir and (epoch % 3 == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        'epoch': epoch,}

        if args.log_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.log_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':

    args = get_args_parser()
    args = args.parse_args()
    main(args)