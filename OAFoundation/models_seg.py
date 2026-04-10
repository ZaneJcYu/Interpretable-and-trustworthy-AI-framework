from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import PatchEmbed, Block

#from utils.pos_embed import get_2d_sincos_pos_embed


class SegModel(nn.Module):
    """
    The down stream work of represetation.
    """
    def __init__(self, mae_model, embed_dim=768, decoder_embed_dim=512,decoder_num_heads=16,mlp_ratio=4.,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), out_chans=5, decoder_depth=8, patch_size=16):
        super().__init__()

        self.encoder = mae_model
        num_patches = self.encoder.patch_embed.num_patches
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)  # fixed sin-cos embedding

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_norm=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * out_chans, bias=True) # decoder to patch
        self.pr = nn.Softmax2d()
        # --------------------------------------------------------------------------
        

    def forward_decoder(self, x, ids_restore):
        # embed tokens
        x = self.decoder_embed(x)

        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        # add pos embed
        x = x + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def forward_loss(self, labels, pred_pr,patchify=True,patch_size=16,ch=5):
        """
        labels: [N, H, W]
        pred_pr: [N, C, H, W]
        """
        if patchify:
            batch_size = pred_pr.shape[0]
            h = w = pred_pr.shape[2]//patch_size
            L = int(h * w)
            x = pred_pr.reshape(batch_size,ch,h,patch_size,w,patch_size)
            x = torch.einsum('nchpwq->nhwpqc', x)
            x = x.reshape(-1,ch)
            y = labels.reshape(batch_size,h,patch_size,w,patch_size)
            y = torch.einsum('nhpwq->nhwpq',y)
            y = y.reshape(-1,L)
            weight= torch.sum(y>0,dim=1)/L * 1e2 + 0.1
            #version1 weight= torch.sum(y>0,dim=1)/L * 1e2 + 0.1
            y_t = y.reshape(-1)
            class_weight = torch.tensor([1.0,1.0,1.5,1.5,1.0]).to(pred_pr.device)
            loss = F.cross_entropy(x, y_t, weight=class_weight, reduction='none')
            weighted_loss = torch.mean(loss.reshape(-1,L) * weight.unsqueeze(1))
            return weighted_loss
            
            
        else:
            pred_pr = pred_pr.permute(0, 2, 3, 1).reshape(-1, 5)
            labels = labels.view(-1)
            loss = F.cross_entropy(pred_pr, labels)
            return loss 

    def forward(self, imgs, labels=None, mask_ratio=0.0,patch_size=16):
        latent, _, ids_restore = self.encoder.forward_encoder(imgs, mask_ratio)
        pred = self.forward_decoder(latent, ids_restore)  # [N, L, p*p*5]
        pred_img = self.encoder.unpatchify(pred,ch=5)
        pred_pr = self.pr(pred_img)
        pred_label = torch.argmax(pred_img,1)
        if labels is None:
            return pred_label
        loss = self.forward_loss(labels, pred_pr,patch_size=patch_size,ch=5)
        return loss, pred_label