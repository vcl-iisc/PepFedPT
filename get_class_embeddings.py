
import numpy as np
import json
import torch
from collections import  defaultdict
from pathlib import Path
import os
import copy
from math import *
import random
import torch
from models.vanilla_vit import VisionTransformer_m,CONFIGS
import numpy as np
#from office_dataset import prepare_data
import argparse
import pickle
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR100
from dataloaders.domainnet_dataset import DomainNetDataset
from dataloaders.tiny_imagenet import tinyImageNetDataset
#from iNat_dataset import  iNatDataset
from skimage import io, transform
import gc
from dataloaders.iNat_dataset import get_data_loader_train, get_data_loader_test


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cifar100', help='dataset used for training')
    parser.add_argument('--partition', type=str, default='noniid-labeluni', help='the data partitioning strategy')
    parser.add_argument('--batch-size', type=int, default=50, help='input batch size for training (default: 64)')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate (default: 0.01)')
    parser.add_argument('--epochs', type=int, default=1, help='number of local epochs')
    parser.add_argument('--n_parties', type=int, default=100,  help='number of clients')
    parser.add_argument('--comm_round', type=int, default=50, help='number of maximum communication roun')
    parser.add_argument('--init_seed', type=int, default=0, help="Random seed")
    parser.add_argument('--datadir', type=str, required=False, default="./data/", help="Data directory")
    parser.add_argument('--reg', type=float, default=1e-5, help="L2 regularization strength")
    parser.add_argument('--logdir', type=str, required=False, default="./logs/", help='Log directory path')
    parser.add_argument('--modeldir', type=str, required=False, default="./models/", help='Model directory path')
    parser.add_argument('--beta', type=float, default=0.01, help='The parameter for the dirichlet distribution for data partitioning')
    parser.add_argument('--device', type=str, default='cuda:1', help='The device to run the program')
    parser.add_argument('--cls_loss_layer_end', type=int, default=5, help='Final layer at which loss is computed')
    parser.add_argument('--log_file_name', type=str, default=None, help='The log file name')
    parser.add_argument('--grad_clip', type=int, default=0, help='the grad clipping')
    parser.add_argument('--lr_decay', type=float, default=0.0, help='the grad clipping')
    parser.add_argument('--rho', type=float, default=0.9, help='Parameter controlling the momentum SGD')
    parser.add_argument('--temp', type=float, default=0.05, help='Parameter controlling the gmm var')
    parser.add_argument('--sample', type=float, default=0.05, help='Sample ratio for each communication round')
    parser.add_argument('--test_round', type=int, default=0)
    parser.add_argument('--update_period', type=int, default=10)
    parser.add_argument('--moment_p', type=float, default=0.1, help='momentum prompt')
    parser.add_argument('--threshold', type=float, default=0, help='gradient agreement threshold')
    parser.add_argument('--moment_centroids', type=float, default=0.5, help='momentum prompt')
    parser.add_argument('--domain_query', action='store_true')   
    parser.add_argument('--fedavg', action='store_true')
    parser.add_argument('--num_classes',type=int,default=10)
    parser.add_argument('--centroid_count',type=int,default=3)
    parser.add_argument('--all_moment', action='store_true') 
    parser.add_argument('--root_path', type=str, default='', help='Noise type: None/increasng/space')
    parser.add_argument('--load',action='store_true')
    parser.add_argument('--held_out', action='store_true')
    parser.add_argument('--dp', action='store_true')
    parser.add_argument('--epsilon', type=float, default=0.2, help='Parameter to tune dp noise')
    """
    Used for model 
    """
    parser.add_argument('--model_type', type=str, default='ViT-B_16')
    parser.add_argument('--img_size', type=int, default=224)
    parser.add_argument('--pretrained_dir', type=str, default='checkpoints/imagenet21k_ViT-B_16.npz', help='The pretrain model path')
    parser.add_argument('--n_prompt', type=int, default=1, help='The length of shared prompt')
    parser.add_argument('--cls_num', type=int, default=10) 
    parser.add_argument('--share_blocks', nargs='+', type=int, default=[0], help="shared transformer set 6 ")
    parser.add_argument('--share_blocks_g', nargs='+', type=int,  default=[0,1,2,3,4,5,6,7,8,9,10,11], help="shared transformer set 6 ")
    parser.add_argument('--class_names', nargs='+', type=str,  default=[], help="set of class names")
    args = parser.parse_args()
    
    return args

def print_memory_usage():
    print(f"Allocated: {torch.cuda.memory_allocated() / (1024 ** 2)} MB")
    print(f"Cached: {torch.cuda.memory_reserved() / (1024 ** 2)} MB")


args = get_args()
load=args.load
seed = args.init_seed
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

# transform = transforms.Compose([transforms.ToTensor()])
# datadir='./data/'
# cifar_dataobj = CIFAR100(datadir,True,transform,None,True)
# args.class_names=cifar_dataobj.classes

arr = np.arange(args.n_parties)
# num_classes=10
config = CONFIGS[args.model_type]
# args.dataset = 'domainnet'
args.dataset='cifar100'


if  args.dataset == 'domainnet':
    #with open(f'domain_mapping.pkl','rb') as f:
    with open(f'dataloaders/domain_multi_client_10.pkl','rb') as f:    
        mapping_dict=pickle.load(f)
    net_dataidx_map_train=mapping_dict['train']
    data_loader_dict=mapping_dict['dataloader']
    num_classes=10
    args.n_parties = 60

elif args.dataset == 'cifar100':
    with open(f'dataloaders/cifar_data.pkl','rb') as f:
        mapping_dict=pickle.load(f)
    net_dataidx_map_train=mapping_dict['train']
    data_loader_dict=mapping_dict['dataloader']
    num_classes=100
    
elif args.dataset == 'iNat':
    num_classes=1203
    args.n_parties=1018   

elif args.dataset=='tiny_imagenet':
    with open(f'dataloaders/imagenet_data.pkl','rb') as f:
        mapping_dict=pickle.load(f)
    net_dataidx_map_train=mapping_dict['train']
    data_loader_dict=mapping_dict['dataloader']
    num_classes=200
    args.n_parties = 200
    
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

device = args.device
net = VisionTransformer_m(config, args.img_size, num_classes=num_classes,vis = True,args= args)
net.load_from(np.load(args.pretrained_dir))
net.freeze()
net.to(device)
net.args=args
start=0
#args.n_parties=6
for layer in range(5,8):
    print("layer:",layer)
    class_embeddings=torch.zeros(num_classes,768)
    class_variances=torch.zeros(num_classes,768)
    num_examples=torch.zeros(num_classes)
    num_examples=num_examples.long()
    for idx in range(args.n_parties):

        print(f"Client{idx}")
        if args.dataset == 'iNat':
            dl_train_local_idx = get_data_loader_train(idx)
        else:    
            dl_train_local_idx = data_loader_dict[idx]['train_dl_local']
        
        for batch_idx, (x, target,_) in enumerate(dl_train_local_idx):
            x=x.to(args.device)
            with torch.no_grad():
                vectors=net(x,target,layer_idx=layer)
                output=vectors.to('cpu')
            del vectors
            torch.cuda.empty_cache()
            gc.collect()
            for i in range(x.shape[0]):
                class_variances[target[i],:]+=output[i,:]**2
                class_embeddings[target[i],:] += output[i,:]
                num_examples[target[i]]=num_examples[target[i]]+1
            del x
            torch.cuda.empty_cache()
            gc.collect()
    for i in range(num_classes):
        if num_examples[i] > 0: 
            class_embeddings[i,:]=(1/num_examples[i])*class_embeddings[i,:]
            class_variances[i,:]=(1/num_examples[i])*class_variances[i,:]-class_embeddings[i,:]**2
        else:
            class_embeddings[i,:]=0*class_embeddings[i,:]
            class_variances[i,:]=0*class_variances[i,:]-class_embeddings[i,:]**2

    if  args.dataset == 'domainnet':    
        with open(f'domain_embeddings/class_10_embeddings{layer}.pkl','wb') as f:
            pickle.dump(class_embeddings,f)
        with open(f'domain_embeddings/class_10_variances{layer}.pkl','wb') as f:
            pickle.dump(class_variances,f)
    elif args.dataset == 'cifar100':    
        with open(f'cifar_embeddings/class_embeddings{layer}.pkl','wb') as f:
            pickle.dump(class_embeddings,f)   
        with open(f'cifar_embeddings/class_variances{layer}.pkl','wb') as f:
            pickle.dump(class_variances,f)    
    elif args.dataset == 'iNat':
        with open(f'iNat_embeddings/class_embeddings{layer}.pkl','wb') as f:
            pickle.dump(class_embeddings,f)
        with open(f'iNat_embeddings/class_variances{layer}.pkl','wb') as f:
            pickle.dump(class_variances,f)
    elif args.dataset == 'tiny_imagenet':
        with open(f'imagenet_embeddings/class_embeddings{layer}.pkl','wb') as f:
            pickle.dump(class_embeddings,f)
        with open(f'imagenet_embeddings/class_variances{layer}.pkl','wb') as f:
            pickle.dump(class_variances,f)
    

    class_embeddings=class_embeddings*0.0
    num_examples=num_examples*0