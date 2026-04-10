import numpy as np
import os
import torch



def segdataget(samples, path_prefix=None):
    figs = []
    lens = []
    for sample in samples:
        sample = os.path.join(path_prefix,sample)
        fig = np.load(sample)
        fig = cart_shape_check_3d(fig,frame=96, final=48)
        lens.append(len(fig))
        figs.append(fig)
    figs = np.concatenate(figs)   #tensor shape will be [batch, frame, 384, 384]
    figs = torch.tensor(figs).unsqueeze(1).float()


    return figs, lens


def cartdataget(samples, path_prefix=None):
    figs = []
    for sample in samples:
        fname = sample + '.npy'
        sample = os.path.join(path_prefix,fname)
        fig = np.load(sample)
        fig = cart_shape_check_3d(fig)
        figs.append(fig)
    figs = np.stack(figs)   #tensor shape will be [batch, frame, 384, 384]
    figs = torch.tensor(figs).unsqueeze(1).float()


    return figs

def cartcsvscreen(p_csv, n_csv, mode='train'):
    """
    here we only get the positive ones and make a ratio to get negative ones.
    This can make the training process stable with the input ratio 6
    """
    if mode == 'eval':
        p_set = np.loadtxt(p_csv, str, delimiter=',')
        n_set = np.loadtxt(n_csv, str, delimiter=',')
        dataset_test = np.concatenate((p_set,n_set))
        return dataset_test
    else:
        p_set = np.loadtxt(p_csv, str, delimiter=',')
        return p_set
    
def balancedataget(samples, ratio=6, path_prefix1=None, path_prefix2=None,
                   negative_dir=None, inference_mode=False):
    """
    path_prefix1 is for mask slices
    path_prefix2 is for raw slices
    """
    if inference_mode == True:
        fdir1, fdir2, label1, label2 = np.split(samples,4,axis=1)
        fdir1 = fdir1.squeeze()
        fdir2 = fdir2.squeeze()
        label1 = label1.squeeze().astype(np.uint8)
        label2 = label2.squeeze().astype(np.uint8)

        segs1 = cartdataget(fdir1, path_prefix1)
        segs2 = cartdataget(fdir2, path_prefix1)
        raws2 = cartdataget(fdir2, path_prefix2)
        label1 = torch.tensor(label1).long()
        label2 = torch.tensor(label2).long()

    else:
        psize = len(samples)
        nszie = int(ratio * psize)
        negative_sample = np.loadtxt(negative_dir, str, delimiter=',')
#        print(negative_sample.shape)
        np.random.shuffle(negative_sample)
        valid_negative_sample = negative_sample[:nszie,]
#        print(samples.shape, type(samples))
#        print(valid_negative_sample.shape, type(valid_negative_sample))
        totalsample = np.concatenate((samples, valid_negative_sample))

        fdir1, fdir2, label1, label2 = np.split(totalsample,4,axis=1)
        fdir1 = fdir1.squeeze()
        fdir2 = fdir2.squeeze()
        label1 = label1.astype(np.uint8)
        label2 = label2.astype(np.uint8)

        segs1 = cartdataget(fdir1, path_prefix1)
        segs2 = cartdataget(fdir2, path_prefix1)
        raws2 = cartdataget(fdir2, path_prefix2)

        label1 = torch.from_numpy(label1).long()
        label2 = torch.from_numpy(label2).long()

    return segs1, segs2, raws2, label1, label2



def cart_shape_check_3d(images,frame=96, final=48, set_shape=(384,384)):
    if len(images.shape) < 3:
        images = images.reshape(-1,384,384)
    if len(images) == final:
        return images
    figs = []
    for img in images:
        figs.append(shape_check(img,set_shape))
    figs = np.array(figs)
    
    if len(figs) > frame:
        f1 = (len(figs) - frame)//2
        f2 = len(figs) - frame - f1
        figs = figs[f1:-f2]
    elif len(figs) < frame:
        f1 = (frame - len(figs))//2
        f2 = frame - len(figs) - f1
        zero1 = np.zeros((f1,set_shape[0],set_shape[1]),dtype=np.uint8)
        zero2 = np.zeros((f2,set_shape[0],set_shape[1]),dtype=np.uint8)
        figs = np.concatenate((zero1,figs,zero2))
    if final == frame:
        return figs
    selected_indices = np.linspace(0, frame-2, final, dtype=int)
    final_figs = figs[selected_indices]
    
    return final_figs

def normalize(image):
    image = (image - image.min()) / (image.max() - image.min()) * 255
    image = image.astype(np.uint8)
    return image