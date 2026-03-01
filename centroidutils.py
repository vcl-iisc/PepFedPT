import os
import logging
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.utils.data as data
import random
import copy
from collections import  defaultdict
from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE
import torch.nn as nn
import random
from constants import *
import copy
from collections import OrderedDict, defaultdict
import torch.optim as optim
import torch, torch.nn as nn, torch.nn.functional as F
import pickle
import gc
from dataloaders.iNat_dataset import get_data_loader_train, get_data_loader_test
import matplotlib.pyplot as plt
import seaborn as sns

# from pypapi import events, papi_high as high

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

cls_coarse = np.array([
                4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
                3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
                6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
                0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
                5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
                16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
                10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
                2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
                16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
                18, 1, 2, 15, 6, 0, 17, 8, 14, 13
            ])

def fine_to_coarse(fine_label,args):
    label_np = fine_label.cpu().detach().numpy()
    label_change = np.zeros_like(label_np)
    for i in range(label_change.shape[0]):
        label_change[i]= coarse_labels[label_np[i]]
    return torch.Tensor(label_change)
### MarginLoss with trainable class separation margin beta. Runs on Mini-batches as well.

def get_tsne_plots(model,data_loader_dict,args):
    tap_layers=[0,7,11]
    rep={layer:{'x':[],'y':[]} for layer in tap_layers}
    for idx in range(args.n_parties):
        dl_train_local_idx = data_loader_dict[idx]['train_dl_local']
        for batch_idx, (x, target,_) in enumerate(dl_train_local_idx):
            x=x.to(args.device)
            with torch.no_grad():
                cls_rep=model(idx,x,y=target,get_rep=tap_layers)
                for i in tap_layers:
                    rep[i]['x']+=cls_rep[i]['x']
                    rep[i]['y']+=cls_rep[i]['y']
            torch.cuda.empty_cache()
            gc.collect()
    for layer in tap_layers:
        x=rep[layer]['x']
        y=rep[layer]['y']
        filename=f'tsne_plots/{args.dataset}_layer{layer}.png'
        tsne = TSNE(n_components=2, random_state=42)
        X=np.vstack(x)
        X_embedded = tsne.fit_transform(X)
        plt.figure(figsize=(8, 6))
        scatter=plt.scatter(X_embedded[:, 0],X_embedded[:, 1], c=y, cmap='rainbow', alpha=0.7, edgecolors='k')
        cbar = plt.colorbar(scatter)    
        cbar.set_label('Class Label')
        plt.title("t-SNE Visualization of Class Representations")
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.savefig(filename)
    return

def held_out_evaluation(global_model,data_loader_dict,args, arr):
    domains=['clipart','infograph','painting','quickdraw','real','sketch']
    test_results = defaultdict(lambda: defaultdict(list))
    test_clients=np.array([i for i in range(args.n_parties) if i not in arr.tolist()])
    results_dict={}
    for net_id in arr:      
        global_model.eval()
        if net_id not in data_loader_dict.keys():
            continue
        else:
            test_dl_local = data_loader_dict[net_id]['test_dl_local']
       
        test_correct, test_total, test_avg_loss, correct_prm = compute_accuracy_loss_our(global_model, test_dl_local, net_id,device=args.device,args = args)
        test_results[net_id]['loss'] = test_avg_loss 
        test_results[net_id]['correct'] = test_correct
        test_results[net_id]['total'] = test_total
        test_results[net_id]['correct_prm'] = correct_prm
        if(args.dataset=='domainnet'):
            results_dict[f"participating_{domains[net_id//10]}"]=test_correct/test_total
    test_total_correct = sum([val['correct'] for val in test_results.values()])
    test_total_samples = sum([val['total'] for val in test_results.values()])
    results_dict['participating_loss'] = np.mean([val['loss'] for val in test_results.values()])
    results_dict['participating_local_acc'] = test_total_correct / test_total_samples
    results_dict['participating_min_acc'] = np.min([val['correct']/val['total'] for val in test_results.values()])
    results_dict['participating_prm_acc']= sum([val['correct_prm'] for val in test_results.values()])

    global_para = {k: copy.deepcopy(v) for k, v in global_model.state_dict().items()}
    test_results = defaultdict(lambda: defaultdict(list))
    for net_id in test_clients:
        if net_id not in data_loader_dict.keys():
            continue

        if args.dataset == 'iNat':
            train_dl_local = get_data_loader_train(net_id) 
            test_dl_local  = get_data_loader_test(net_id)
        else:
            train_dl_local = data_loader_dict[net_id]['train_dl_local']
            test_dl_local = data_loader_dict[net_id]['test_dl_local']
        
        global_model.load_state_dict(global_para,strict=False)
         
        global_model.eval()
        if net_id not in data_loader_dict.keys():
            continue
        if args.dataset == 'iNat':    
            test_dl_local = get_data_loader_test(net_id)
        else:
            test_dl_local = data_loader_dict[net_id]['test_dl_local']
       
        test_correct, test_total, test_avg_loss, correct_prm= compute_accuracy_loss_our(global_model, test_dl_local, net_id,device=args.device,args = args)
        test_results[net_id]['loss'] = test_avg_loss 
        test_results[net_id]['correct'] = test_correct
        test_results[net_id]['total'] = test_total
        test_results[net_id]['correct_prm'] = correct_prm
        if(args.dataset=='domainnet'):
            results_dict[f"testing_{domains[net_id//10]}"]=test_correct/test_total
    test_total_correct = sum([val['correct'] for val in test_results.values()])
    test_total_samples = sum([val['total'] for val in test_results.values()])
    results_dict['testing_loss'] = np.mean([val['loss'] for val in test_results.values()])
    results_dict['testing_local_acc'] = test_total_correct / test_total_samples
    results_dict['testing_min_acc'] = np.min([val['correct']/val['total'] for val in test_results.values()])
    results_dict['testing_prm_acc']= sum([val['correct_prm'] for val in test_results.values()])
        
    return results_dict

def finetune(net,args,train_dataloader,idx):
    lr = 0.1
    net.train()
    optimizer = optim.SGD([p for k,p in net.named_parameters() if p.requires_grad  and 
        ('prompt_client' in  k ) ], lr=lr, momentum=args.rho, weight_decay=args.reg)
    ce_loss=[]
    criterion = nn.CrossEntropyLoss().to(args.device)
    cnt = 0
    for epoch in range(1):
        epoch_loss_collector = []
        epoch_attn_loss_collector = []
        for batch_idx, (x, target,_) in enumerate(train_dataloader):
            x, target = x.to(args.device), target.to(args.device)
            optimizer.zero_grad()
            target = target.long()
            output = net(idx,x,target) 
            out = output['logits']
            loss = criterion(out, target)
            total_loss=loss
            total_loss.backward()
            epoch_loss_collector.append(loss.item())                
            if args.grad_clip == 1:
                torch.nn.utils.clip_grad_norm(parameters = net.parameters(),max_norm=10)
            optimizer.step()
            cnt += 1         
        ce_loss.append(sum(epoch_loss_collector) / len(epoch_loss_collector))
    return net

def compute_accuracy_our(global_model,data_loader_dict,args):
    domains=['clipart','infograph','painting','quickdraw','real','sketch']
    test_results = defaultdict(lambda: defaultdict(list))
    domain_acc={domain:0 for domain in domains}
    domain_total={domain:0 for domain in domains}
    arr=range(args.n_parties)
    for net_id in arr:
         
        global_model.eval()
        if net_id not in data_loader_dict.keys():
            continue
        if args.dataset == 'iNat':
            if net_id not in args.fewer_clients:    
                test_dl_local = get_data_loader_test(net_id)
            else:
                print('not testing the few sample client:',net_id)
                continue    
        if args.dataset == 'iNat':    
            test_dl_local = get_data_loader_test(net_id)
        else:
            test_dl_local = data_loader_dict[net_id]['test_dl_local']
         
        test_correct, test_total, test_avg_loss= compute_accuracy_loss_our(global_model, test_dl_local, net_id,device=args.device,args = args)
        test_results[net_id]['loss'] = test_avg_loss 
        test_results[net_id]['correct'] = test_correct
        test_results[net_id]['total'] = test_total

        if(args.dataset=='domainnet'):
            domain_acc[domains[net_id//10]]+=test_correct
            domain_total[domains[net_id//10]]+=test_total
    if(args.dataset=='domainnet'):
        for domain in domains:
            domain_acc[domain]=domain_acc[domain]/domain_total[domain]

    test_total_correct = sum([val['correct'] for val in test_results.values()])
    test_total_samples = sum([val['total'] for val in test_results.values()])
    test_avg_loss = np.mean([val['loss'] for val in test_results.values()])
    test_avg_acc = test_total_correct / test_total_samples
    local_mean_acc = np.mean([val['correct']/val['total'] for val in test_results.values()])
    local_min_acc = np.min([val['correct']/val['total'] for val in test_results.values()])


    return  test_results, test_avg_loss, test_avg_acc,local_mean_acc,local_min_acc,domain_acc

def compute_accuracy_loss_our(model, dataloader, idx,device="cpu",prototype = None,args=None):
    was_training = False
    if model.training:
        model.eval()
        was_training = True

    true_labels_list, pred_labels_list = np.array([]), np.array([])
    criterion = nn.CrossEntropyLoss().to(device)
    model.to(device)
    if type(dataloader) == type([1]):
        pass
    else:
        dataloader = [dataloader]
    correct, total, total_loss, batch_count,global_correct= 0, 0, 0, 0, 0
    with torch.no_grad():
        for tmp in dataloader:
            for batch_idx, (x, target) in enumerate(tmp):
                x, target = x.to(device), target.to(device,dtype=torch.int64)
                output= model(idx,x,target,is_train = False)
                out = output['logits']
                _, pred_label = torch.max(out.data, 1)
                loss = criterion(out, target)
                correct += (pred_label == target.data).sum().item()
                total_loss += loss.item()
                batch_count += 1
                total += x.data.size()[0]               
    if was_training:
        model.train()
    return correct, total, total_loss/batch_count

def train_centroids(net,args,param_dict,idx,lambda_prompt=0.3):
    train_dataloader = param_dict['train_dataloader']
    lr = args.lr
    net.train()
    optimizer = optim.SGD([p for k,p in net.named_parameters() if p.requires_grad  and 
        (f'alphas' in k or 'betas' in k or 'weights' in k  or 'head' in k or 'prompt_client' in  k or 'prompt_select' in  k or 'prompt_class' in k) 
     and ('centroids' not in k.split('.')[0]) and ('class_embeddings' not in k.split('.')[0]) and ('num_examples_soft' not in k.split('.')[0]) and ('num_examples' not in k)], lr=lr, momentum=args.rho, weight_decay=args.reg)
    ce_loss=[]
    criterion = nn.CrossEntropyLoss().to(args.device)
    cnt = 0
    
    
    ############### update centroid part ###############
    with torch.no_grad():
        for cent_idx in range(args.centroid_count):
            net.class_embeddings[cent_idx].copy_(torch.zeros_like(net.class_embeddings[cent_idx]))
            net.num_examples_soft[cent_idx].copy_(torch.zeros_like(net.num_examples_soft[cent_idx]))
    


        for batch_idx, (x, target,_) in enumerate(train_dataloader):
            x, target = x.to(args.device), target.to(args.device)
            target = target.long()
            output,label_list = net(idx,x,target,is_train=True,get_centroids=True)
            for cent_idx in range(args.centroid_count):
                label_list[cent_idx] = torch.nn.functional.one_hot(target,args.num_classes)
              
            
            for cent_idx in range(args.centroid_count):
                cls_rep_mat = output[cent_idx]
                prob_mat = torch.transpose(label_list[cent_idx],0,1).to(torch.float32)
                net.class_embeddings[cent_idx] += torch.matmul(prob_mat,cls_rep_mat)
                net.num_examples_soft[cent_idx] += torch.sum(prob_mat,dim=1)
            del x
            del target
            del output
            torch.cuda.empty_cache()
            gc.collect()
    
    #############  training part ###########  
    for epoch in range(args.epochs):
        epoch_loss_collector = []
        epoch_attn_loss_collector = []
        for batch_idx, (x, target,_) in enumerate(train_dataloader):
            x, target = x.to(args.device), target.to(args.device)
            optimizer.zero_grad()
            target = target.long()
            output = net(idx,x,target) 
            out = output['logits']
            total_loss = criterion(out, target)
            total_loss.backward()
            epoch_loss_collector.append(total_loss.item())                
            if args.grad_clip == 1:
                torch.nn.utils.clip_grad_norm(parameters = net.parameters(),max_norm=10)
            optimizer.step()
            cnt += 1         
        ce_loss.append(sum(epoch_loss_collector) / len(epoch_loss_collector))


    return net,ce_loss

def update(key,update_list):
    for up in update_list:
        if up in key:
            return True
    return False

def aggregation_centroids(keys_dict,global_para,selected,fed_avg_freqs,args,update_centroids):
    unique_dict = {}
    to_update=['head','prompt_select','prompt_class']
    to_avg=['prompt_select','prompt_class']
    
    for cent_idx in range(args.centroid_count):
        cent_key = 'centroids' + '.' + str(cent_idx)
        if(cent_key in global_para.keys() and update_centroids):
            unique_dict[cent_key]=copy.deepcopy(global_para[cent_key])
    
    if(args.fedavg):
        for key in global_para:
            if update(key,to_avg):
                unique_dict[key] = copy.deepcopy(global_para[key])
    num_classes=args.num_classes
    for idx,r in enumerate(selected):
        net_para = keys_dict[r]
        for cent_idx in range(args.centroid_count):
            key = 'class_embeddings'+'.'+str(cent_idx)
            global_para[key]+=copy.deepcopy(net_para[key])
            num_ex_key = 'num_examples_soft' + '.' + str(cent_idx)
            global_para[num_ex_key]+=copy.deepcopy(net_para[num_ex_key])

        ## momentum key ##
        if idx == 0:
            for key in net_para:
                if update(key,to_update):
                    global_para[key] = copy.deepcopy(net_para[key]) * fed_avg_freqs[idx]            
        else:
            for key in net_para:
                if update(key,to_update):
                    global_para[key] += copy.deepcopy(net_para[key]) * fed_avg_freqs[idx]
    if(args.fedavg):
        for key in unique_dict.keys():
            if update(key,to_avg):
                global_para[key]=args.moment_p*unique_dict[key] + (1-args.moment_p)*global_para[key]

    if(update_centroids):
        for cent_idx in range(args.centroid_count):
            if(args.dp):
                layer_num=5+cent_idx
                with open(f'sensitivity/InatLayer{layer_num}.pkl','rb') as f:
                    sensitivity=pickle.load(f)
            class_emb_key = 'class_embeddings' + '.' + str(cent_idx)
            cent_key = 'centroids' + '.' + str(cent_idx)
            num_ex_key = 'num_examples_soft' + '.' + str(cent_idx)
            if(cent_key in global_para.keys()): 
                for i in range(num_classes):
                    if global_para[num_ex_key][i] > 0:
                        mean_sum=global_para[class_emb_key][i]
                        global_para[class_emb_key][i]=global_para[class_emb_key][i]/global_para[num_ex_key][i]
                        if(args.dp):
                            scale=sensitivity[i]/args.epsilon
                            if(scale>0):
                                laplace_noice=torch.distributions.Laplace(0,scale).sample(global_para[class_emb_key][i].shape).to(args.device)
                                global_para[class_emb_key][i]=global_para[class_emb_key][i]+laplace_noice
                        global_para[cent_key][i]=args.moment_centroids*unique_dict[cent_key][i]+(1-args.moment_centroids)*global_para[class_emb_key][i]
            
            global_para[class_emb_key]=0.0*global_para[class_emb_key]
            global_para[num_ex_key]=0.0*global_para[num_ex_key]


    return global_para