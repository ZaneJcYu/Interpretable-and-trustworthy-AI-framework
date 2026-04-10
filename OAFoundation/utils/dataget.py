import numpy as np
import os
import torch
import pandas as pd


def crop_(image,set_shape):
    l,h = image.shape
    l1 = (l-set_shape[0])//2
    h1 = (h-set_shape[1])//2
    l2 = l - l1
    h2 = h - h1
    image = image[l1:l2,h1:h2]
    return image

def pad_crop(image,set_shape=(384,384)):
    l,h = image.shape
    sl,sh = set_shape
    l1 = np.max((0, (sl-l)//2))
    l2 = np.max((0, sl-l-l1))
    h1 = np.max((0, (sh-h)//2))
    h2 = np.max((0, sh-h-h1))
    pad_image = np.pad(image,((l1,l2),(h1,h2)),mode='constant',constant_values=0)
    crop_image = crop_(pad_image,set_shape)
    return crop_image

def shape_check(image,set_shape=(384,384)):
    assert image.ndim == 2, "Input must be a 2D grayscale image"
    target_h, target_w = set_shape
    h, w = image.shape

    # Pad if too small
    pad_top = max(0, (target_h - h) // 2)
    pad_bottom = max(0, target_h - h - pad_top)
    pad_left = max(0, (target_w - w) // 2)
    pad_right = max(0, target_w - w - pad_left)

    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        image = np.pad(
            image,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode='constant',
            constant_values=0
        )

    # Crop if too large
    h, w = image.shape
    crop_top = max(0, (h - target_h) // 2)
    crop_bottom = crop_top + target_h
    crop_left = max(0, (w - target_w) // 2)
    crop_right = crop_left + target_w

    image = image[crop_top:crop_bottom, crop_left:crop_right]
    return image

def pad_and_crop(image, set_shape=(384, 384)):
    l, h = image.shape
    sl, sh = set_shape

    # Padding if needed
    pad_l = max(0, sl - l)
    pad_h = max(0, sh - h)
    pad_before_l = pad_l // 2
    pad_after_l = pad_l - pad_before_l
    pad_before_h = pad_h // 2
    pad_after_h = pad_h - pad_before_h

    if pad_l > 0 or pad_h > 0:
        image = np.pad(
            image,
            ((pad_before_l, pad_after_l), (pad_before_h, pad_after_h)),
            mode='constant',
            constant_values=0
        )

    # Cropping if needed
    l, h = image.shape
    crop_before_l = max(0, (l - sl) // 2)
    crop_after_l = crop_before_l + sl
    crop_before_h = max(0, (h - sh) // 2)
    crop_after_h = crop_before_h + sh

    image = image[crop_before_l:crop_after_l, crop_before_h:crop_after_h]
    return image

    
def half_check(figs, side, half_mod):
    if side == 'L' and half_mod == 'MED':
        figs = figs[:18]
    if side == 'L' and half_mod == 'LAT':
        figs = figs[-18:]
    if side == 'R' and half_mod == 'MED':
        figs = figs[-18:]
    if side == 'R' and half_mod == 'LAT':
        figs = figs[:18]
    return figs

def shape_check_3d(images, frame=36, set_shape=(384, 384), side=None, half_mod='MED'):
    if len(images.shape) < 3:
        images = images.reshape(-1, *set_shape)
    
    figs = [pad_and_crop(img, set_shape) for img in images]
    figs = np.array(figs)

    if side is not None:
        figs = half_check(figs, side, half_mod)
        return figs

    # Ensure frame count = 36
    if len(figs) > frame:
        f1 = (len(figs) - frame) // 2
        f2 = len(figs) - frame - f1
        figs = figs[f1:-f2] if f2 > 0 else figs[f1:]
    elif len(figs) < frame:
        f1 = (frame - len(figs)) // 2
        f2 = frame - len(figs) - f1
        zero1 = np.zeros((f1, *set_shape), dtype=np.uint8)
        zero2 = np.zeros((f2, *set_shape), dtype=np.uint8)
        figs = np.concatenate((zero1, figs, zero2))
    
    return figs
    
#### For pretrain data loading
#### The image slices have been cropped to (384,384), do not need to check shape.
def dataget(samples,path_prefix=None,inference_mode=False):
    figs = []
    if path_prefix:
        for sample in samples:
            sample = os.path.join(path_prefix,sample)
            fig = np.load(sample)
            if inference_mode == True:
                fig = shape_check(fig)
            figs.append(fig)
        figs = np.stack(figs)
        figs = torch.tensor(figs).unsqueeze(1)
    else:
        for sample in samples:
            fig = np.load(sample)
            if inference_mode == True:
                fig = shape_check(fig)
            figs.append(fig)
        figs = np.stack(figs)
        figs = torch.tensor(figs,requires_grad=False).unsqueeze(1)

    return figs


def label_map(csv_dir, samples,index=None):
    info = pd.read_csv(csv_dir).values
    _, idx, _ = np.intersect1d(info[:,0],samples,return_indices=True)
    labels = info[idx,1:].astype(np.int8)
    if index is None:
        return labels
    else:
        return labels[:,index]

def balance_map(csv_dir, prefix, index,batch_size,ratio):
    info = pd.read_csv(csv_dir).values
    files = info[:,0]
    labels = info[:,index+1]
    idx = np.where(labels==1)[0]
    np.random.shuffle(idx)
    selection = idx[:batch_size//ratio]
    selected_labels = labels[selection]
    figs = []
    for id in selection:
        fname = files[id] + '.npy'
        fdir = os.path.join(prefix,fname)
        fig = np.load(fdir)
        fig = shape_check_3d(fig)
        figs.append(fig)
    selected_labels = np.array(selected_labels).astype(np.int8)
    return selected_labels, figs
    

#### For linear train
#### The data is loaded from individual patient, need to check the shape(384,384) and slices number(to be 36)
#### linear_dataget is the simplest for balanced dataset
#### linear_dataget_balance is for imbalanced dataset
#### The data shape is like: []

def linear_dataget(samples,csv_dir,index,path_prefix=None,half_mod=None):
    labels = label_map(csv_dir, samples,index)
    figs = []
    if path_prefix:
        for sample in samples:
            # sample is in a fromat like: 9329159LBL.npy
            fname = sample + '.npy'
            sample = os.path.join(path_prefix,fname)
            fig = np.load(sample)
            if half_mod is not None:
                fig = shape_check_3d(fig,side=fname.split('.')[0][-3],half_mod=half_mod)
            else:
                fig = shape_check_3d(fig)
            figs.append(fig)
    else:
        for sample in samples:
            fig = np.load(sample)
            fig = shape_check_3d(fig)
            figs.append(fig)
    figs = np.stack(figs)
    index_shuffle = np.arange(figs.shape[0])
    np.random.shuffle(index_shuffle)
    figs = figs[index_shuffle]
    labels = labels[index_shuffle]
    figs = torch.tensor(figs,requires_grad=False).unsqueeze(2).float()
    labels = torch.tensor(labels,requires_grad=False).long()
    return figs, labels

def linear_dataget_balance(samples,csv_dir,index,batch_size,path_prefix=None,ratio=4):
    label1, figs = balance_map(csv_dir, path_prefix, index,batch_size,ratio)
    labels = label_map(csv_dir, samples,index)
    labels = np.concatenate((label1,labels))
    if path_prefix:
        for sample in samples:
            # sample is in a fromat like: 9329159LBL.npy
            fname = sample + '.npy'
            sample = os.path.join(path_prefix,fname)
            fig = np.load(sample)
            fig = shape_check_3d(fig)
            figs.append(fig)
    else:
        for sample in samples:
            fig = np.load(sample)
            fig = shape_check_3d(fig)
            figs.append(fig)
    figs = np.stack(figs)
    figs = torch.tensor(figs,requires_grad=False).unsqueeze(2).float()
    labels = torch.tensor(labels,requires_grad=False).long()
        
    return figs,labels

def linear_dataget_eval(samples,csv_dir,index=None,path_prefix=None,label_mode=None):
    # label_mode is for the evaluation of the model, if True, the label will be returned
    if label_mode is not None:
        labels = label_map(csv_dir, samples,index)
    else:
        labels = []
    figs = []
    if path_prefix:
        for sample in samples:
            # sample is in a fromat like: 9329159LBL_00.npy
            fname = sample + '.npy'
            sample = os.path.join(path_prefix,fname)
            fig = np.load(sample)
            fig = shape_check_3d(fig)
            figs.append(fig)
    figs = np.stack(figs)
    figs = torch.tensor(figs,requires_grad=False).unsqueeze(2).float()
    labels = torch.tensor(labels,requires_grad=False).long()
    return figs,labels




def csv_screen(csv_dir,index=None,mode='train', balance=False):
    # Evaluation mode
    if mode == 'eval':
        dataset_test = np.loadtxt(csv_dir, str, delimiter=',',skiprows=1,usecols=0)
        return dataset_test
    
    # Training mode
    info = np.loadtxt(csv_dir, str, delimiter=',',skiprows=1)
    if balance == True:
        labels = info[:,1:].astype(np.int8)[:,index].reshape(-1,1)
        dataset_train = info[~np.any(labels == 1, axis=1)]
        dataset_train = dataset_train[:,0]
        return dataset_train
    else:
        return info[:,0]
