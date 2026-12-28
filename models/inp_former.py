import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class INP_Former(nn.Module):
    def __init__(
            self,
            encoder,
            bottleneck,
            aggregation_global, # Global INP Extractor
            aggregation_local, # Local INP Extractor 
            local_branch, # Local self-attention module
            decoder,
            layer_moes, # Encoder layers that input to MoE
            target_layers =[2, 3, 4, 5, 6, 7, 8, 9], # fused encoder layers feed to INP Extractor, bottle neck
            fuse_layer_encoder =[[0, 1, 2, 3, 4, 5, 6, 7]],
            fuse_layer_decoder =[[0, 1, 2, 3, 4, 5, 6, 7]],
            remove_class_token=False,
            encoder_require_grad_layer=[],
            prototype_token=None,
    ) -> None:
        super(INP_Former, self).__init__()
        self.encoder = encoder
        self.bottleneck = bottleneck

        #Inp Extractor
        self.aggregation_global = aggregation_global
        self.aggregation_local = aggregation_local
        self.local_branch = local_branch
        #Inp guided decoder
        self.decoder = decoder

        if layer_moes is not None:
            if len(layer_moes) != len(target_layers):
                raise ValueError("Need one MoE for each target layer.")
            if not remove_class_token:
                raise ValueError("Use remove_class_token=True for patch-wise MoE.")

        if (local_branch is None) != (aggregation_local is None):
            raise ValueError("local_branch and aggregation_local must both be set or both be None.")

        self.layer_moes = layer_moes
        self.target_layers = target_layers
        self.fuse_layer_encoder = fuse_layer_encoder
        self.fuse_layer_decoder = fuse_layer_decoder
        self.remove_class_token = remove_class_token
        self.encoder_require_grad_layer = encoder_require_grad_layer
        self.prototype_token = prototype_token[0]
        
        if not hasattr(self.encoder, 'num_register_tokens'):
            self.encoder.num_register_tokens = 0


    def gather_loss(self, query, keys):
        """
        INP Coherence Loss
        """
        self.distribution = 1. - F.cosine_similarity(query.unsqueeze(2), keys.unsqueeze(1), dim=-1)
        self.distance, self.cluster_index = torch.min(self.distribution, dim=2)
        gather_loss = self.distance.mean()
        return gather_loss

    def forward(self, x):
        x = self.encoder.prepare_tokens(x) # Change image x to patch embedding + PE and adding CLS token at top
        B, L, _ = x.shape
        en_list = []
        for i, blk in enumerate(self.encoder.blocks): 
            if i <= self.target_layers[-1]:
                if i in self.encoder_require_grad_layer:
                    x = blk(x)
                else:
                    with torch.no_grad():
                        x = blk(x)
            else:
                continue
            if i in self.target_layers:
                en_list.append(x)
        side = int(math.sqrt(en_list[0].shape[1] - 1 - self.encoder.num_register_tokens))

        if self.remove_class_token:
            en_list = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en_list]
        
        x = self.fuse_feature(en_list) # feature for bottle-neck, shape  [B, 784, 768]

        # Ablation: dùng shared-weight MoE nếu có, ngược lại dùng uniform average (x)
        if self.layer_moes is not None:
            x_proto = self.fuse_moe_features(en_list)       # [B, 784, 768]
        else:
            x_proto = x                                     # [B, 784, 768]

        # Stage 1: Global INP Extractor
        agg_prototype_global = self.prototype_token.unsqueeze(0).expand(B, -1, -1) # [B,6,768]
        # unsqueeze(0):        [1, 6, 768]
        # expand(B, -1, -1):   [B, 6, 768]
        for i, blk in enumerate(self.aggregation_global):
            # Query input:     [B, 6, 768]
            # Key/value input: [B, 784, 768]
            agg_prototype_global = blk(agg_prototype_global, x_proto)  # Output: [B, 6, 768]

        # Stage 2: Local branch + Local INP Extractor (bỏ qua khi --no_local)
        if self.local_branch is not None and self.aggregation_local is not None:
            x_local = self.local_branch(x_proto, side, side) # [B, 784, 768] -> MTDL [B, 768, 28, 28] -> [B, 784, 768]
            agg_prototype = agg_prototype_global # [B, 6, 768]
            for i, blk in enumerate(self.aggregation_local):
                agg_prototype = blk(agg_prototype, x_local) # [B, 6, 768]
        else:
            agg_prototype = agg_prototype_global

        # INP Coherence Loss
        g_loss = self.gather_loss(x * len(en_list), agg_prototype)

        """
        Because x is average of encoder layers -> sum(encoder layers) = x * len(en_list)
        """

        # Bottle-neck
        for i, blk in enumerate(self.bottleneck):
            x = blk(x)

        # INP Guided Decoder
        de_list = []
        for i, blk in enumerate(self.decoder):
            x = blk(x, agg_prototype)
            de_list.append(x)
        de_list = de_list[::-1]

        en = [self.fuse_feature([en_list[idx] for idx in idxs]) for idxs in self.fuse_layer_encoder]
        de = [self.fuse_feature([de_list[idx] for idx in idxs]) for idxs in self.fuse_layer_decoder]

        if not self.remove_class_token:  # class tokens have not been removed above
            en = [e[:, 1 + self.encoder.num_register_tokens:, :] for e in en]
            de = [d[:, 1 + self.encoder.num_register_tokens:, :] for d in de]

        en = [e.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for e in en]
        de = [d.permute(0, 2, 1).reshape([x.shape[0], -1, side, side]).contiguous() for d in de]
        return en, de, g_loss

    def fuse_feature(self, feat_list):
        """
        Fused layer before adding to INP Extractor -> This will change to MoE
        """
        return torch.stack(feat_list, dim=1).mean(dim=1)


    def fuse_moe_features(self, feat_list):
        """
        Fused encoder feature after MoE module
        """
        # Mỗi tầng sử dụng một MoE riêng.
        # Khi MoE đang là Weight sharing thì mỗi tầng đề chung 1 moe
        transformed = [
            moe(feat)
            for moe, feat in zip(self.layer_moes, feat_list)
        ]

        # Fusion giữa các tầng bằng phép cộng.
        return torch.stack(transformed, dim=1).sum(dim=1)

