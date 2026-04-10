#from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
#from timm.models.vision_transformer import PatchEmbed, Block

#from utils.pos_embed import get_2d_sincos_pos_embed
from torch.autograd import Variable
from torchvision.models.video import r3d_18


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.5, alpha=None, size_average=True):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        if isinstance(alpha,(float,int)): self.alpha = torch.Tensor([alpha,1-alpha])
        if isinstance(alpha,list): self.alpha = torch.Tensor(alpha)
        self.size_average = size_average

    def forward(self, input, target):
        if input.dim()>2:
            input = input.view(input.size(0),input.size(1),-1)  # N,C,H,W => N,C,H*W
            input = input.transpose(1,2)    # N,C,H*W => N,H*W,C
            input = input.contiguous().view(-1,input.size(2))   # N,H*W,C => N*H*W,C
        target = target.view(-1,1)

        logpt = F.log_softmax(input,dim=1)
        logpt = logpt.gather(1,target)
        logpt = logpt.view(-1)
        pt = Variable(logpt.data.exp())

        if self.alpha is not None:
            if self.alpha.type()!=input.data.type():
                self.alpha = self.alpha.type_as(input.data)
            at = self.alpha.gather(0,target.data.view(-1))
            logpt = logpt * Variable(at)

        loss = -1 * (1-pt)**self.gamma * logpt
        if self.size_average: return loss.mean()
        else: return loss.sum()

class LinearModel(nn.Module):
    """
    The down stream work of represetation.
    """
    def __init__(self, mae_model, embed_dim=768, decoder_embed_dim=512, out_chans=2):
        super().__init__()

        self.encoder = mae_model
        num_patches = self.encoder.patch_embed.num_patches

        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)  # fixed sin-cos embedding

        # 3D resnet18
        self.decoder_blocks = r3d_18(pretrained=True)  # pretrained=True for ImageNet
        self.decoder_blocks.stem[0] = nn.Conv3d(
            in_channels=512,  # Match your input channels
            out_channels=64,  # Keep the original number of output channels
            kernel_size=(3, 7, 7),
            stride=(1, 2, 2),
            padding=(1, 3, 3),
            bias=False
            )
        self.decoder_blocks.fc = nn.Linear(self.decoder_blocks.fc.in_features, out_chans)  # Change the final layer to match your output channels

        # Here we want to give a compress to the information
        self.flat = nn.Flatten()
        self.pr = nn.Softmax(dim=1)
        self.focal_loss = FocalLoss()

        # --------------------------------------------------------------------------
        

    def position_weight(self, imgs, h=24, w=24):
        # imgs: [Batch, Frame, Ch, Height, Width] this is the shape of raw image
        # position_info: [batch, ch, frame, h, w] this is the shape of patch wise
        batch, frame, ch, height, width = imgs.shape
        imgs = (imgs > 0) * 1 # Find the valid part in the image
        imgs = imgs.reshape(-1, ch, height, width)
        x = self.encoder.patchify(imgs) # x: (N, L, patch_size ** 2 * ch)
        ch = x.shape[-1]
        x = x.reshape(batch, frame, h, w, ch)
        position_info = x.permute(0,4,1,2,3)    #[batch, ch, frame, h, w]
        position_info = torch.sum(position_info, dim=1) / ch
        position_info = torch.unsqueeze(position_info, dim = 1)
        position_info = position_info.requires_grad_(False)  #[batch, ch, frame, h, w]
        return position_info

    def forward_decoder(self, x, ids_restore, batch, frame, position_info=None):
        """
        x [batch * frame, L, features]
        """
        # embed tokens
        x = self.decoder_embed(x)
        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token
        # add pos embed
        x = x + self.decoder_pos_embed
        # remove cls token
        x = x[:, 1:, :] #[batch*frame,576,512]

        # reshape the embedding to [batch,frame,ch, height,width]
        h = w = int(x.shape[1] ** .5)
        ch = x.shape[-1]
        x = x.reshape(batch, frame, h, w, ch) #[batch, frame, height, width, ch]
        x = x.permute(0,4,1,2,3)    #[batch, ch, frame, height, width]=[batch, 512, 36, 24, 24]
        if position_info is not None:
            x = x * position_info

        x = self.decoder_blocks(x)
        return x

    def binary_compute(self,predict_y,batch_y):
        TP = int(sum(predict_y * batch_y).item())
        FP = int(sum(predict_y).item() - TP)
        FN = int(sum(batch_y).item() - TP)
        TN = int(len(batch_y) - (TP+FP+FN))
        return TP,FP,TN,FN

    def forward(self, imgs, labels=None, mask_ratio=0.0, weight_mode=False, loss_mode = 'fc'):
        """
        imgs: [Batch, Frame, Ch, Height, Width]
        """

        if weight_mode:
            position_info = self.position_weight(imgs)
        else:
            position_info = None
        batch, frame, ch,height,width = imgs.shape
        imgs = imgs.reshape(-1,ch,height,width)     #[batch*frame, ch, height, width]
        latent, _, ids_restore = self.encoder.forward_encoder(imgs, mask_ratio)

        pred = self.forward_decoder(latent, ids_restore, batch, frame, position_info) 
        pred_pr = self.pr(pred)
        pred_label = torch.argmax(pred,1)
        if labels is None:
            return pred_pr[:,1], pred_label, pred
        else:
            if loss_mode == 'fc':
                loss = self.focal_loss(pred, labels)    #logsoftmax is used in focal_loss function, so input just need to be pred logit
            else:
                loss = F.cross_entropy(pred_pr, labels)
        TP,FP,TN,FN = self.binary_compute(pred_label,labels)
        return loss, TP,FP,TN,FN