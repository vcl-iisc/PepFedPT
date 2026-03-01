
import numpy as np
import json
import torch
import torch.profiler
from collections import  defaultdict
from pathlib import Path
import os
import copy
from math import *
import random
from centroidsinit import *
import numpy as np
from centroidutils import *
import argparse
import pickle
import torch.nn as nn
import torchvision.transforms as transforms
from dataloaders.domainnet_dataset import DomainNetDataset
from dataloaders.tiny_imagenet import tinyImageNetDataset
import torchvision.transforms as transforms
from torchvision.datasets import CIFAR100
from dataloaders.iNat_dataset import get_data_loader_train, get_data_loader_test
import math
import time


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

def change(key,change_list):
    for ch in change_list:
        if ch in key:
            return True
    return False

args = get_args()
load=args.load
seed = args.init_seed
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

name=""
if(args.held_out):
    name='heldout'+name
name=name+f"_{args.n_prompt}"
name = name + '_init_seed_'
name = name + f"_{args.init_seed}"


if(args.dp):
    name=f"dp_{args.epsilon}_"+name

if(args.dataset=='domainnet'):
    with open(f'dataloaders/domain_multi_client_10.pkl','rb') as f:
        mapping_dict=pickle.load(f)
    
    json_file_opt = f"domainnet_results/{name}.json"
    outfile_vit = f'domainnet_trained_models/{name}_Vit_1500.pth'
    print("DomainNet loading")
    args.n_parties=60
    args.num_classes=10
elif(args.dataset=='tiny_imagenet'):
    print("Tiny ImageNet Loading")   

    args.n_parties=200
    args.num_classes=200
    args.sample=0.025
    args.cls_num=10  #20
    
    if args.partition=='noniid-labeluni' and args.cls_num==10:
        with open(f'dataloaders/imagenet_data.pkl','rb') as f:
            mapping_dict=pickle.load(f)            
    elif args.partition == 'noniid-dirichlet':
        name="dirichlet_tiny_"+name
        with open(f'dataloaders/dir_0.3_imagenet_data.pkl','rb') as f:
            mapping_dict=pickle.load(f)
    
    json_file_opt=f"tinyimagenet_results/{name}_.json"
    outfile_vit = f'tinyimagenet_models/{name}_Vit_1500.pth'
elif(args.dataset=='cifar-100'):
    print("CIFAR-100 loading")
    args.n_parties=100
    args.num_classes=100
    args.sample=0.05
    args.cls_num=10
    if args.n_parties==100 and args.cls_num==10 and args.partition == 'noniid-labeluni':
        with open(f'dataloaders/cifar_data.pkl','rb') as f:
            mapping_dict=pickle.load(f)
    elif args.n_parties==100 and args.partition == 'noniid-dirichlet':
        name="dirichlet_"+name
        print(name)
        with open(f'dataloaders/dir_0.3_cifar_data.pkl','rb') as f:
            mapping_dict=pickle.load(f)
    json_file_opt = f"cifar_results/{name}_.json"
    outfile_vit = f'cifar_trained_models/{name}_Vit_1500.pth'


elif(args.dataset=='iNat'):
    if(args.held_out):
        name="heldout_inat"
    json_file_opt = f"inat_results/{name}_.json"
    outfile_vit = f'inat_trained_models/{name}_Vit_1500.pth'
    args.n_parties = 1018
    args.num_classes = 1203
    data_loader_dict = {}
    for net_id in range(args.n_parties):
        data_loader_dict[net_id] = []

    with open(f'dataloaders/client_sample_count.pkl','rb') as f:
        client_samp_count=pickle.load(f)

if args.dataset!='iNat':
    net_dataidx_map_train=mapping_dict['train']
    data_loader_dict=mapping_dict['dataloader']

name = name +'_'+ str(args.comm_round)

if args.dataset != 'iNat':  
   args.client_labels = []
   for clnt_id in range(args.n_parties):
       dl_client = data_loader_dict[clnt_id]['train_dl_local']
       client_list = []
       for batch_idx, (x, target,_) in enumerate(dl_client):
           client_list.append(target)      
       bin_count = torch.bincount(torch.cat(client_list,dim=0))
       if len(bin_count) < args.num_classes:
           bin_count = torch.cat([bin_count,torch.zeros(args.num_classes-len(bin_count))])
       args.client_labels.append(bin_count)
##############
if args.partition == 'noniid-dirichlet':
    with open(f'priors_dir/{args.dataset}.pkl','rb') as f:
       args.client_labels=pickle.load(f)
else:
    if(args.dataset=='domainnet'):
        with open(f'priors/{args.dataset}_multi_client_10.pkl','rb') as f:
            args.client_labels=pickle.load(f)
    else:
        with open(f'priors/{args.dataset}.pkl','rb') as f:
            args.client_labels=pickle.load(f) 
###############
args.participation=0.9
args.new_epochs=5

if(args.held_out):
    arr=np.arange(int(args.n_parties*args.participation))
else:
    arr=np.arange(args.n_parties)

if(not load):
    config = CONFIGS[args.model_type]
    net = VisionTransformer_m(config, args.img_size, num_classes=args.num_classes,vis = True,args= args)
    net.load_from(np.load(args.pretrained_dir))
    results_dict = defaultdict(list)
    prompt_list = [(1/math.sqrt(768))*torch.randn(len(args.share_blocks_g),1,768) for _ in range(args.n_parties)]
    
else:
    net=torch.load(outfile_vit).to(args.device)
    with open(json_file_opt, 'r') as j:
        results_dict = json.loads(j.read())
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)

device = args.device
###### Model related ###### 

net.freeze()
net.to(device)
net.args=args

to_change=['head','prompt_class','prompt_select','class_embeddings','num_examples_soft','centroids']

global_para = {k: copy.deepcopy(v) for k, v in net.state_dict().items() if change(k,to_change)}
keys_dict = {}
for net_id in arr:
    keys_dict[net_id] = {k:copy.deepcopy(v) for k, v in global_para.items()}
dict_loss = {}
groups_list = []
pr_label_pr = {}
num_samples=int(args.n_parties * args.sample)
print(num_samples)
domains=['clipart','infograph','painting','quickdraw','real','sketch']
lr=args.lr

debug_pp = []
dbg_count = 0
results_dict1 = defaultdict(list)


if(args.dp):
    for i in range(3):
        key=f"centroids.{i}"
        layer_num=i+5
        with open(f"sensitivity/InatLayer{layer_num}.pkl","rb") as f:
            sensitivity=pickle.load(f)
        for cls_num in range(args.num_classes):
            scale=sensitivity[cls_num]/args.epsilon
            if(scale>0):
                laplace_noise=torch.distributions.Laplace(0,scale).sample(global_para[key][cls_num].shape).to(args.device)
                global_para[key][cls_num]=global_para[key][cls_num]+laplace_noise

num=args.n_parties

if args.dataset=='iNat':
   few_sample_clients=[]
   for i in range(args.n_parties):
       sum_test = 0
       test_dl = get_data_loader_test(i)
       for batch_idx, (x, target) in enumerate(test_dl):
           sum_test += x.shape[0]
       if sum_test < 20:    
           few_sample_clients.append(i)
   print("few_sample_clients:",len(few_sample_clients))    
#    np.save('few_sample_clients_array.npy',np.array(few_sample_clients))
    
print("training starts:")
for round in range(args.comm_round):
    args.round_index = round
    update_centroids=False
    args.lr = lr * (args.lr_decay)**round
    print('########### Now is the round {} ######'.format(round))
    
    if args.dataset == 'iNat':
        selected = (np.arange(round*10,(round+1)*10))%1018
    else:
        np.random.shuffle(arr)
        selected = arr[:num_samples]

    if(load and round<=results_dict['last_round']):
        continue
    
    print("selected:",selected)
    ce_loss=[]
    for ix in range(len(selected)):

        param_dict = {}
        idx = selected[ix]
        print('Now is the client {}'.format(idx))
        keys_dict[idx] = {k:copy.deepcopy(v)   for k, v in global_para.items() if 'prompt_client' not in k }
        net.load_state_dict(keys_dict[idx],strict = False)
              
        avg_acc = 0.0
        n_epoch = args.epochs
        if args.dataset == 'iNat':
            train_dl_local = get_data_loader_train(idx) 
            test_dl_local  = get_data_loader_test(idx)
            args.fewer_clients = few_sample_clients
        else:
            train_dl_local = data_loader_dict[idx]['train_dl_local']
            test_dl_local = data_loader_dict[idx]['test_dl_local'] 

        param_dict['train_dataloader'] = train_dl_local
        param_dict['test_dataloader'] = test_dl_local
        param_dict['dict_loss'] = dict_loss
        param_dict['round'] = round
        param_dict['group_label'] = pr_label_pr
        net,ce_loss_new =train_centroids(net,args,param_dict,idx) 
        ce_loss=ce_loss+ce_loss_new
        for k, v in net.state_dict().items():
            if change(k,to_change):
                keys_dict[idx][k] =  copy.deepcopy(v)              

    if args.dataset == 'iNat':
        total_data_points = sum([client_samp_count[r] for r in selected])
        fed_avg_freqs =  [client_samp_count[r] / total_data_points for r in selected]
    else:
        total_data_points = sum([len(net_dataidx_map_train[r]) for r in selected])
        fed_avg_freqs = [len(net_dataidx_map_train[r]) / total_data_points for r in selected]
    if ((round+1)%args.update_period == 0):
        update_centroids=True
        print("Updating centroids") 

    global_para = aggregation_centroids(keys_dict,global_para,selected,fed_avg_freqs,args,update_centroids)

    net.load_state_dict(global_para,strict = False)


    if args.dataset != 'iNat':
        if(args.held_out and ((round+1))%1==0):
            results= held_out_evaluation(net,data_loader_dict,args,arr)
            results['ce_loss']=sum(ce_loss)/len(ce_loss)
            for key in results.keys():
                print(f"{key}: {results[key]}")
                results_dict[key].append(results[key])
        elif(not args.held_out) and round>=args.test_round:
            test_results, test_avg_loss, test_avg_acc, local_mean_acc,local_min_acc,domain_acc= compute_accuracy_our(net,data_loader_dict,args)
            print('>> Test Avg Test accuracy: %f' % test_avg_acc)
            print('>> Min Local Test accuracy: %f' % local_min_acc)
            print('>> Test avg loss: %f' %test_avg_loss)
            results_dict['test_avg_loss'].append(test_avg_loss)
            results_dict['test_avg_acc'].append(test_avg_acc)
            results_dict['local_mean_acc'].append(local_mean_acc)
            results_dict['local_min_acc'].append(local_min_acc)
            results_dict['ce_loss'].append(sum(ce_loss)/len(ce_loss))
            if(args.dataset=='domainnet'):
                for domain in domain_acc.keys():
                    results_dict[domain].append(domain_acc[domain])

    elif not args.held_out and (((round+1) >= args.comm_round - 5) or (round+1)%100==0):
        test_results, test_avg_loss, test_avg_acc, local_mean_acc,local_min_acc,domain_acc= compute_accuracy_our(net,data_loader_dict,args)
        print('>> Test Avg Test accuracy: %f' % test_avg_acc)
        print('>> Min Local Test accuracy: %f' % local_min_acc)
        print('>> Test avg loss: %f' %test_avg_loss)
        results_dict['test_avg_loss'].append(test_avg_loss)
        results_dict['test_avg_acc'].append(test_avg_acc)
        results_dict['local_mean_acc'].append(local_mean_acc)
        results_dict['local_min_acc'].append(local_min_acc)
        results_dict['ce_loss'].append(sum(ce_loss)/len(ce_loss))

    elif args.held_out and ((round+1) >= args.comm_round - 5):
        results= held_out_evaluation(net,data_loader_dict,args,arr)
        results['ce_loss']=sum(ce_loss)/len(ce_loss)
        for key in results.keys():
            print(f"{key}: {results[key]}")
            results_dict[key].append(results[key])


    results_dict['last_round'] = round
    torch.save(net, outfile_vit)

    with open(json_file_opt, "w") as file:
        json.dump(results_dict, file, indent=4)
