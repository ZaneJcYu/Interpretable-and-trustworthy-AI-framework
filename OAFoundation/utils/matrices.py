import numpy as np


## Segmentation Tasks
## We have 5 classes intotal, and 4 for different bones, so we need to calculate each class's score

## DSC
def dice_similarity_score(pre, mask, num_class=5):
    intersection = [0,0,0,0,0]
    total_area = [0,0,0,0,0]
    for i in range(1,num_class):
        pre_i = (pre == i)
        mask_i = (mask==i)
        total_area[i] = pre_i.sum() + mask_i.sum()
        if mask_i.sum() != 0 and total_area != 0:
            intersection[i] = np.logical_and(pre_i, mask_i).sum()   #intersec(A,B)
        else:
            intersection[i] = -1.0
            total_area[i] = 1.0
    intersection = np.array(intersection[1:])
    total_area = np.array(total_area[1:])
    dsc = 2 * intersection / total_area
    return dsc

## VOE
def volume_overlap_error(DSCs):
    return 100*(1-(DSCs/(2-DSCs)))

## VD
def volume_difference(pre, mask, num_class=5):
    VD = [0,0,0,0,0]
    for i in range(1,num_class):
        pre_i = (pre == i).sum()
        mask_i = (mask==i).sum()
        VD[i] = 100 * np.abs(pre_i - mask_i) / np.abs(mask_i)
    
    
    return np.array(VD[1:])


