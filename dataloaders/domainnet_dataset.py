
import numpy as np
import torch
from torch.utils.data import Dataset,Subset
import torchvision.transforms as transforms
from PIL import Image
from collections import defaultdict
import os
import argparse
import pickle
import random

class DomainNetDataset(Dataset):
    def __init__(self, base_path, site, train=True, transform=None,retrun_index=False):
        if train:
            self.paths, self.text_labels = np.load('dataloaders/data/DomainNet/{}_train.pkl'.format(site), allow_pickle=True)
        else:
            self.paths, self.text_labels = np.load('dataloaders/data/DomainNet/{}_test.pkl'.format(site), allow_pickle=True)
            
        label_dict = {'bird':0, 'feather':1, 'headphones':2, 'ice_cream':3, 'teapot':4, 'tiger':5, 'whale':6, 'windmill':7, 'wine_glass':8, 'zebra':9}     
        
        self.labels = [label_dict[text] for text in self.text_labels]
        self.transform = transform
        self.base_path = base_path if base_path is not None else '../data'
        self.retrun_index = retrun_index
    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.base_path, self.paths[idx])
        img_path="dataloaders/"+img_path
        label = self.labels[idx]
        image = Image.open(img_path)
        
        if len(image.split()) != 3:
            image = transforms.Grayscale(num_output_channels=3)(image)

        if self.transform is not None:
            image = self.transform(image)

        if self.retrun_index:
            return image, label,idx
        else:
            return image, label

def split_dataset(trainset,testset,train_map,test_map,n_parties):
    client_train_set =  []
    client_test_set =[]
    
    for i in range(n_parties):
        client_train_set.append(Subset(trainset, train_map[i]))
        client_test_set.append(Subset(testset, test_map[i]))
    
    return client_train_set,client_test_set

def get_train_test_split(site,n_parties=10):
    _,train_text_labels = np.load('dataloaders/data/DomainNet/{}_train.pkl'.format(site), allow_pickle=True)
    _,test_text_labels  = np.load('dataloaders/data/DomainNet/{}_test.pkl'.format(site), allow_pickle=True)

    #label_dict = {'bird':0, 'feather':1, 'headphones':2, 'ice_cream':3, 'teapot':4, 'tiger':5, 'whale':6, 'windmill':7, 'wine_glass':8, 'zebra':9}
    label_dict = {0:'bird', 1:'feather', 2:'headphones', 3:'ice_cream', 4:'teapot', 5:'tiger', 6:'whale', 7:'windmill', 8:'wine_glass', 9:'zebra'}
    num = 5
    #K =  len(train_text_labels)//n_parties 
    #print("K:",K,"\t","site:",site)
    K = 10
        # -------------------------------------------#
        # Divide classes + num samples for each user #
        # -------------------------------------------#
    assert (num * n_parties) % K == 0, "equal classes appearance is needed"
    count_per_class = (num * n_parties) // K
    class_dict = {}
    for i in range(K):
            # sampling alpha_i_c
        probs = np.random.uniform(0.4, 0.6, size=count_per_class)
            # normalizing
        probs_norm = (probs / probs.sum()).tolist()
        class_dict[i] = {'count': count_per_class, 'prob': probs_norm}
        # -------------------------------------#
        # Assign each client with data indexes #
        # -------------------------------------#
    class_partitions = defaultdict(list)
    for i in range(n_parties):
        c = []
        for _ in range(num):
            class_counts = [class_dict[i]['count'] for i in range(K)]
            max_class_counts = np.where(np.array(class_counts) == max(class_counts))[0]
            c.append(np.random.choice(max_class_counts))
            class_dict[c[-1]]['count'] -= 1
        class_partitions['class'].append(c)
        class_partitions['prob'].append([class_dict[i]['prob'].pop() for i in c])

        # -------------------------- #
        # Create class index mapping #
        # -------------------------- #    
    data_class_idx_train = {i: np.where(train_text_labels == label_dict[i])[0] for i in range(K)}
    data_class_idx_test  = {i: np.where(test_text_labels == label_dict[i])[0] for i in range(K)}

    num_samples_train = {i: len(data_class_idx_train[i]) for i in range(K)}
    num_samples_test = {i: len(data_class_idx_test[i]) for i in range(K)}

    #print("site:",site,"\t","num_samples_train:",num_samples_train)
        # --------- #
        # Shuffling #
        # --------- #
    for data_idx in data_class_idx_train.values():
        random.shuffle(data_idx)
    for data_idx in data_class_idx_test.values():
        random.shuffle(data_idx)
        # ------------------------------ #
        # Assigning samples to each user #
        # ------------------------------ #
    net_dataidx_map_train ={i:np.ndarray(0,dtype=np.int64) for i in range(n_parties)}
    net_dataidx_map_test ={i:np.ndarray(0,dtype=np.int64) for i in range(n_parties)}
    for usr_i in range(n_parties):
        for c, p in zip(class_partitions['class'][usr_i], class_partitions['prob'][usr_i]):
            end_idx_train = int(num_samples_train[c] * p)
            end_idx_test = int(num_samples_test[c] * p)
            net_dataidx_map_train[usr_i] = np.append(net_dataidx_map_train[usr_i], data_class_idx_train[c][:end_idx_train])
            net_dataidx_map_test[usr_i] = np.append(net_dataidx_map_test[usr_i], data_class_idx_test[c][:end_idx_test])

            data_class_idx_train[c] = data_class_idx_train[c][end_idx_train:]
            data_class_idx_test[c] = data_class_idx_test[c][end_idx_test:]
    
    return net_dataidx_map_train, net_dataidx_map_test



def prepare_data_domain(batch_size):
    net_dataidx_map_train = {}
    net_dataidx_map_test={}
    data_loader_dict = {}
    data_base_path = 'data'
    transform_train = transforms.Compose([
            transforms.Resize([224, 224]),            
            # transforms.RandomHorizontalFlip(),
            # transforms.RandomRotation((-30,30)),
            transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
            transforms.Resize([224, 224]),            
            transforms.ToTensor(),
    ])
    # clipart
    n_parties = 10

    ca_trainset = DomainNetDataset(data_base_path, 'clipart', transform=transform_train,retrun_index=True)
    ca_testset = DomainNetDataset(data_base_path, 'clipart', transform=transform_test, train=False)
    net_dataidx_map_train_ca, net_dataidx_map_test_ca = get_train_test_split('clipart',n_parties)
    clipart_trainset,clipart_testset = split_dataset(ca_trainset,ca_testset,net_dataidx_map_train_ca,net_dataidx_map_test_ca,n_parties)

    inf_trainset = DomainNetDataset(data_base_path, 'infograph', transform=transform_train,retrun_index=True)
    inf_testset = DomainNetDataset(data_base_path, 'infograph', transform=transform_test, train=False)
    net_dataidx_map_train_inf, net_dataidx_map_test_inf = get_train_test_split('infograph',n_parties)
    infograph_trainset,infograph_testset = split_dataset(inf_trainset,inf_testset,net_dataidx_map_train_inf,net_dataidx_map_test_inf,n_parties)

    
    pa_trainset = DomainNetDataset(data_base_path, 'painting', transform=transform_train,retrun_index=True)
    pa_testset = DomainNetDataset(data_base_path, 'painting', transform=transform_test, train=False)
    net_dataidx_map_train_pa, net_dataidx_map_test_pa = get_train_test_split('painting',n_parties)
    painting_trainset,painting_testset = split_dataset(pa_trainset,pa_testset,net_dataidx_map_train_pa,net_dataidx_map_test_pa,n_parties)
    

    qu_trainset = DomainNetDataset(data_base_path, 'quickdraw', transform=transform_train,retrun_index=True)
    qu_testset = DomainNetDataset(data_base_path, 'quickdraw', transform=transform_test, train=False)
    net_dataidx_map_train_qu, net_dataidx_map_test_qu = get_train_test_split('quickdraw',n_parties)
    quickdraw_trainset,quickdraw_testset = split_dataset(qu_trainset,qu_testset,net_dataidx_map_train_qu,net_dataidx_map_test_qu,n_parties)

    re_trainset = DomainNetDataset(data_base_path, 'real', transform=transform_train,retrun_index=True)
    re_testset = DomainNetDataset(data_base_path, 'real', transform=transform_test, train=False)
    net_dataidx_map_train_re, net_dataidx_map_test_re = get_train_test_split('real',n_parties)
    real_trainset,real_testset = split_dataset(re_trainset,re_testset,net_dataidx_map_train_re,net_dataidx_map_test_re,n_parties)

    sk_trainset = DomainNetDataset(data_base_path, 'sketch', transform=transform_train,retrun_index=True)
    sk_testset = DomainNetDataset(data_base_path, 'sketch', transform=transform_test, train=False)
    net_dataidx_map_train_sk, net_dataidx_map_test_sk = get_train_test_split('sketch',n_parties)
    sketch_trainset,sketch_testset = split_dataset(sk_trainset,sk_testset,net_dataidx_map_train_sk,net_dataidx_map_test_sk,n_parties)
      
     
    trainsets = clipart_trainset+infograph_trainset+painting_trainset+quickdraw_trainset+real_trainset+sketch_trainset
    testsets  = clipart_testset+infograph_testset+painting_testset+quickdraw_testset+real_testset+sketch_testset
    
    #trainsets=[ctrain1,ctrain2,itrain1,itrain2,ptrain1,ptrain2,qtrain1,qtrain2,rtrain1,rtrain2,strain1,strain2]
    #testsets=[ctest1,ctest2,itest1,itest2,ptest1,ptest2,qtest1,qtest2,rtest1,rtest2,stest1,stest2]
    
    train_loaders=[]
    test_loaders=[]
    for dataset in trainsets:
        #print("dataset len:",len(dataset))
        train_loaders.append(torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=True))
    for dataset in testsets:
        test_loaders.append(torch.utils.data.DataLoader(dataset,batch_size=batch_size,shuffle=False))

    for i in range(len(train_loaders)):
        data_loader_dict[i] = {'train_dl_local': train_loaders[i], 'test_dl_local' : test_loaders[i]}
        net_dataidx_map_train[i] = list(range(len(train_loaders[i].dataset)))
    
    return data_loader_dict, net_dataidx_map_train


data_loader_dict,net_dataidx_map_train=prepare_data_domain(50)

#dl_client = data_loader_dict[0]['train_dl_local']
       
#for batch_idx, (x, target,_) in enumerate(dl_client):
#
#    print("target:",target,"x:",x.shape)
#    client_list = []
#    client_list.append(target)      
#    bin_count = torch.bincount(torch.cat(client_list,dim=0))
#if len(bin_count) < 10:
#    bin_count = torch.cat([bin_count,torch.zeros(10-len(bin_count))])
#    
#    print("bin_count:",bin_count)


mapping_dict={}
mapping_dict['train']=net_dataidx_map_train
mapping_dict['dataloader']=data_loader_dict

# with open('domain_multi_client_10.pkl','wb') as f:
#     pickle.dump(mapping_dict,f)