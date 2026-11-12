import os
import argparse
from functools import partial
import numpy as np 
from tqdm import tqdm
import warnings

from utils.seed_everything import setup_seed
from utils.logger import get_logger
from utils.evaluate import evaluation_batch
from utils.Soft_mining_loss import global_cosine_hm_adaptive
from utils.scheduler import WarmCosineScheduler, WarmLinearScheduler

from data.dataset import get_data_transforms, MVTecDataset, RealIADDataset
from optimizers import StableAdamW
from data.data_transform import get_train_transform

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_

from torchvision.datasets import ImageFolder
from torch.utils.data import ConcatDataset

from models import vit_encoder
from models.vision_transformer import Mlp,Prototype_Block,Aggregation_Block
from models.inp_former import INP_Former
from models.MixtureOfExperts import SparseExpert
from models.MTDL import MTDLLocalBlock

warnings.filterwarnings("ignore")
def main(args):
    setup_seed(args.seed) #setup seed
    
    # data preparation
    data_transform, gt_transform = get_data_transforms(
        args.input_size, args.crop_size
    )

    train_transform = get_train_transform(
        args.input_size,
        args.crop_size,
        augment=args.augment,
    )

    # Create DataLoader
    if args.dataset == "MVTec-AD" or args.dataset == "VisA":
        train_data_list = []
        test_data_list = []
        for i, item in enumerate(args.item_list):
            train_path = os.path.join(args.data_path, item, 'train')
            test_path = os.path.join(args.data_path, item)

            train_data = ImageFolder(root=train_path, transform=train_transform)
            train_data.classes = item
            train_data.class_to_idx = {item: i}
            train_data.samples = [(sample[0], i) for sample in train_data.samples]
            test_data = MVTecDataset(root=test_path, transform=data_transform, gt_transform=gt_transform, phase="test")
            train_data_list.append(train_data)
            test_data_list.append(test_data)
        train_data = ConcatDataset(train_data_list)
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True)

    elif args.dataset == 'Real-IAD':
        train_data_list = []
        test_data_list = []
        for i, item in enumerate(args.item_list):
            train_data = RealIADDataset(root=args.data_path, category=item, transform=train_transform,
                                        gt_transform=gt_transform,
                                        phase='train')
            train_data.classes = item
            train_data.class_to_idx = {item: i}
            test_data = RealIADDataset(root=args.data_path, category=item, transform=data_transform,
                                       gt_transform=gt_transform,
                                       phase="test")
            train_data_list.append(train_data)
            test_data_list.append(test_data)

        train_data = ConcatDataset(train_data_list)
        train_dataloader = torch.utils.data.DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=4,
                                                       drop_last=True)
    # Adopting a grouping-based reconstruction strategy similar to Dinomaly
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    # Encoder info
    encoder = vit_encoder.load(args.encoder)
    if 'small' in args.encoder:
        embed_dim, num_heads = 384, 6
    elif 'base' in args.encoder:
        embed_dim, num_heads = 768, 12
    elif 'large' in args.encoder:
        embed_dim, num_heads = 1024, 16
        target_layers = [4, 6, 8, 10, 12, 14, 16, 18]
    else:
        raise "Architecture not in small, base, large."

    # Model Preparation
    Bottleneck = []
    INP_Guided_Decoder = []
    INP_Extractor = []
    Layer_MoEs = []
    # bottleneck
    Bottleneck.append(Mlp(embed_dim, embed_dim * 4, embed_dim, drop=0.))
    Bottleneck = nn.ModuleList(Bottleneck)

    # INP
    INP = nn.ParameterList(
                    [nn.Parameter(torch.randn(args.INP_num, embed_dim))
                     for _ in range(1)])

    # INP Extractor
    for i in range(1):
        blk = Aggregation_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                                qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        INP_Extractor.append(blk)
    INP_Extractor = nn.ModuleList(INP_Extractor)

    # MoE module 
    # for _ in target_layers:
    #     moe = SparseExpert(
    #         dim=embed_dim,
    #         hidden_dim=embed_dim,
    #         num_experts=4,
    #         top_k=2,
    #     )
    #     Layer_MoEs.append(moe)
    # Layer_MoEs = nn.ModuleList(Layer_MoEs)

    #MoE module (weight sharing)

    MoE = SparseExpert(
            dim=embed_dim,
            hidden_dim=embed_dim,
            num_experts=4,
            top_k=2,
        )
    
    Layer_MoEs = nn.ModuleList([
        MoE for _ in target_layers
    ]) # Các tầng đều dùng chung một MoE


    # INP_Guided_Decoder
    for i in range(8):
        blk = Prototype_Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                              qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8))
        INP_Guided_Decoder.append(blk)
    INP_Guided_Decoder = nn.ModuleList(INP_Guided_Decoder)

    if args.local_type == "MTDL":
        if args.window_size != 3:
            raise ValueError("MTDL currently uses a fixed 3x3 kernel.")
        Local_Attention = MTDLLocalBlock(
            dim=embed_dim,
            num_heads=num_heads,
            depth=args.mtdl_depth,
        )
    else:
        from models.local_attention import LocalSelfAttention

        Local_Attention = LocalSelfAttention(
            dim=embed_dim,
            num_heads=num_heads,
            window_size=args.window_size,
        )

    model = INP_Former(encoder=encoder, bottleneck=Bottleneck, aggregation=INP_Extractor, decoder=INP_Guided_Decoder,
                             target_layers=target_layers,  remove_class_token=True, fuse_layer_encoder=fuse_layer_encoder,
                             fuse_layer_decoder=fuse_layer_decoder, prototype_token=INP, layer_moes=Layer_MoEs, local_attention=Local_Attention)
    model = model.to(device)

    print_fn(
        f"RUN | phase={args.phase} | dataset={args.dataset} "
        f"| encoder={args.encoder} | seed={args.seed} "
        f"| batch_size={args.batch_size} | epochs={args.total_epochs} "
        f"| augment={args.augment}"
    )

    print_fn(
        f"MODEL | local={type(model.local_attention).__name__} "
        f"| mtdl_depth={args.mtdl_depth} "
        f"| target_layers={model.target_layers} "
        f"| unique_MoE={len({id(m) for m in model.layer_moes})} "
        f"| experts={len(model.layer_moes[0].experts)} "
        f"| top_k={model.layer_moes[0].top_k}"
        f"| loss_weight={args.loss_weight}"
    )
    if args.phase == 'train':
        # Model Initialization
        trainable = nn.ModuleList([Bottleneck, INP_Guided_Decoder, INP_Extractor, INP,MoE,Local_Attention])
        for m in trainable.modules():
            if isinstance(m, nn.Linear):
                trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
        total_iters = args.total_epochs * len(train_dataloader)
        optimizer_kwargs = dict(betas=(0.9, 0.999), weight_decay=args.weight_decay, amsgrad=True, eps=1e-10)
        if args.optimizer_profile == 'adamw-linear':
            optimizer = torch.optim.AdamW(trainable.parameters(), lr=args.lr, **optimizer_kwargs)
            lr_scheduler = WarmLinearScheduler(optimizer, total_iters=total_iters)
        else:
            optimizer = StableAdamW(trainable.parameters(), lr=args.lr, **optimizer_kwargs)
            lr_scheduler = WarmCosineScheduler(
                optimizer, base_value=args.lr, final_value=args.lr * 0.1, total_iters=total_iters, warmup_iters=100
            )
        print_fn(f'optimizer profile: {args.optimizer_profile} | peak_lr={args.lr:g} '
                 f'| final_lr={args.lr * 0.1:g} | weight_decay={args.weight_decay:g}')
        print_fn('train image number:{}'.format(len(train_data)))

        # Train
        for epoch in range(args.total_epochs):
            model.train()
            loss_list = []
            if args.log_loss_components:
                rec_loss_list, coherence_loss_list = [], []
            for img, _ in tqdm(train_dataloader, ncols=80):
                img = img.to(device)
                en, de, g_loss = model(img)
                rec_loss = global_cosine_hm_adaptive(en, de, y=3)
                loss = rec_loss + args.loss_weight * g_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(trainable.parameters(), max_norm=0.1)
                optimizer.step()
                loss_list.append(loss.item())
                if args.log_loss_components:
                    rec_loss_list.append(rec_loss.item())
                    coherence_loss_list.append(g_loss.item())
                lr_scheduler.step()
            epoch_log = 'epoch [{}/{}], loss:{:.4f}'.format(epoch+1, args.total_epochs, np.mean(loss_list))
            if args.log_loss_components:
                epoch_log += ', rec_loss:{:.4f}, coherence_loss:{:.4f}'.format(
                    np.mean(rec_loss_list), np.mean(coherence_loss_list))
            print_fn(epoch_log)
            # calculate Metrics
            if epoch + 1 == args.total_epochs:
                print_fn(f'EVAL | epoch [{epoch + 1}/{args.total_epochs}]')
                auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
                auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []

                for item, test_data in zip(args.item_list, test_data_list):
                    test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                                                                  num_workers=4)
                    results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
                    auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
                    auroc_sp_list.append(auroc_sp)
                    ap_sp_list.append(ap_sp)
                    f1_sp_list.append(f1_sp)
                    auroc_px_list.append(auroc_px)
                    ap_px_list.append(ap_px)
                    f1_px_list.append(f1_px)
                    aupro_px_list.append(aupro_px)
                    print_fn(
                        '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                            item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))

                print_fn('Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                        np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
                        np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list)))
                torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, 'model_last.pth'))
                model.train()
            elif args.save_full:
                torch.save(model.state_dict(), os.path.join(args.save_dir, args.save_name, f'model_epoch{epoch}.pth'))
    elif args.phase == 'test':
        # Test
        checkpoint_path = args.checkpoint_path or os.path.join(
            args.save_dir, args.save_name, 'model_last.pth'
        )
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'), strict=True)
        auroc_sp_list, ap_sp_list, f1_sp_list = [], [], []
        auroc_px_list, ap_px_list, f1_px_list, aupro_px_list = [], [], [], []
        model.eval()
        for item, test_data in zip(args.item_list, test_data_list):
            test_dataloader = torch.utils.data.DataLoader(test_data, batch_size=args.batch_size, shuffle=False,
                                                          num_workers=4)
            results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)
            auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px = results
            auroc_sp_list.append(auroc_sp)
            ap_sp_list.append(ap_sp)
            f1_sp_list.append(f1_sp)
            auroc_px_list.append(auroc_px)
            ap_px_list.append(ap_px)
            f1_px_list.append(f1_px)
            aupro_px_list.append(aupro_px)
            print_fn(
                '{}: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                    item, auroc_sp, ap_sp, f1_sp, auroc_px, ap_px, f1_px, aupro_px))

        print_fn(
            'Mean: I-Auroc:{:.4f}, I-AP:{:.4f}, I-F1:{:.4f}, P-AUROC:{:.4f}, P-AP:{:.4f}, P-F1:{:.4f}, P-AUPRO:{:.4f}'.format(
                np.mean(auroc_sp_list), np.mean(ap_sp_list), np.mean(f1_sp_list),
                np.mean(auroc_px_list), np.mean(ap_px_list), np.mean(f1_px_list), np.mean(aupro_px_list)))


if __name__ == "__main__":
    os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
    parser = argparse.ArgumentParser(description='')
    # dataset info
    parser.add_argument('--dataset', type=str, default=r'MVTec-AD') # 'MVTec-AD' or 'VisA' or 'Real-IAD'
    parser.add_argument('--data_path', type=str, default=r'E:\IMSN-LW\dataset\mvtec_anomaly_detection') # Replace it with your path.
    parser.add_argument("--augment",action="store_true",help="Enable normal-preserving training augmentation.",)

    # save info
    parser.add_argument('--save_dir', type=str, default='./saved_results')
    parser.add_argument('--save_name', type=str, default='INP-Former-Multi-Class')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Path to a model checkpoint for testing; defaults to model.pth in the run directory.')

    # model info
    parser.add_argument('--encoder', type=str, default='dinov2reg_vit_base_14') # 'dinov2reg_vit_small_14' or 'dinov2reg_vit_base_14' or 'dinov2reg_vit_large_14'
    parser.add_argument('--input_size', type=int, default=448)
    parser.add_argument('--crop_size', type=int, default=392)
    parser.add_argument('--INP_num', type=int, default=6)
    parser.add_argument('--window_size',type=int,default=3)
    parser.add_argument('--mtdl_depth',type=int,default=1)
    # training info
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--optimizer_profile', choices=('original', 'adamw-linear'), default='original',
                        help='Choose StableAdamW with cosine decay or AdamW with linear decay.')
    parser.add_argument('--lr', type=float, default=None,
                        help='Peak learning rate; defaults to 3e-4 for adamw-linear or 1e-3 for original.')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Optimizer weight decay (default: 1e-4).')
    parser.add_argument('--total_epochs', type=int, default=300,
                        help='Number of training epochs (default: 300).')
    parser.add_argument('--log_loss_components', action='store_true',
                        help='Log epoch means of reconstruction and unweighted coherence losses separately.')
    parser.add_argument('--loss_weight',type=float,default=0.2)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--phase', type=str, default='train')
    parser.add_argument('--local_type',type=str,choices=('local_attention','MTDL'),default='local_attention')
    parser.add_argument('--save_full', action='store_true')

    args = parser.parse_args()
    custom_optimizer_settings = args.lr is not None or args.weight_decay != 1e-4
    if args.lr is None:
        args.lr = 3e-4 if args.optimizer_profile == 'adamw-linear' else 1e-3
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be finite and greater than zero.')
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error('--weight_decay must be finite and non-negative.')
    args.save_name = args.save_name +f"batch_size={args.batch_size}" +f'_seed={args.seed}_dataset={args.dataset}_Encoder={args.encoder}_Resize={args.input_size}_Crop={args.crop_size}_INP_num={args.INP_num}_winsize={args.window_size}'
    if args.augment:
        args.save_name += "_Aug"
    if args.optimizer_profile != 'original':
        args.save_name += f'_Opt={args.optimizer_profile}'    
    if custom_optimizer_settings:
        args.save_name += f'_LR={args.lr:g}_WD={args.weight_decay:g}'
    
    args.save_name += f"_Local={args.local_type}"
    if args.local_type == "MTDL" and args.mtdl_depth > 1:
        args.save_name += f"_Depth={args.mtdl_depth}"
    args.save_name += "_MoE_Sharing"
    args.save_name += f"_loss_weight={args.loss_weight}"
    logger = get_logger(args.save_name, os.path.join(args.save_dir, args.save_name))
    print_fn = logger.info
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    # category info
    if args.dataset == 'MVTec-AD':
        # args.data_path = '/path/to/dataset/MVTec-AD/'
        args.item_list = ['carpet', 'grid', 'leather', 'tile', 'wood', 'bottle', 'cable', 'capsule',
                 'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper']
    elif args.dataset == 'VisA':
        # args.data_path = # '/path/to/dataset/VisA/'
        args.item_list = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'macaroni1', 'macaroni2',
                 'pcb1', 'pcb2', 'pcb3', 'pcb4', 'pipe_fryum']
    elif args.dataset == 'Real-IAD':
        # args.data_path = # '/path/to/dataset/Real-IAD/'
        args.item_list = ['audiojack', 'bottle_cap', 'button_battery', 'end_cap', 'eraser', 'fire_hood',
                 'mint', 'mounts', 'pcb', 'phone_battery', 'plastic_nut', 'plastic_plug',
                 'porcelain_doll', 'regulator', 'rolled_strip_base', 'sim_card_set', 'switch', 'tape',
                 'terminalblock', 'toothbrush', 'toy', 'toy_brick', 'transistor1', 'usb',
                 'usb_adaptor', 'u_block', 'vcpill', 'wooden_beads', 'woodstick', 'zipper']
        
    main(args)
