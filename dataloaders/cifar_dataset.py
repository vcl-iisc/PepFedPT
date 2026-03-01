import os
import logging
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torch.utils.data as data
import random
import copy
from collections import  defaultdict
from sklearn.metrics import confusion_matrix
from dataloaders.datasets import  CIFAR100_truncated
import torch.nn as nn
import random
#from constants import *
import copy
from collections import OrderedDict, defaultdict
import torch.optim as optim
import torch, torch.nn as nn, torch.nn.functional as F
import pickle
import gc
from grad_adjust import grad_corr



class tinyImageNetDataset(Dataset):
    def __init__(self,train=True, transform=None,return_index=False,dataidxs=None):
        self.dirlist=os.listdir('data/tiny-224/test')
        self.base_path="data/tiny-224"
        if(train):
            self.base_path=self.base_path+"/train"
        else:
            self.base_path=self.base_path+"/test"
        self.image_paths=[]
        self.labels=[]
        for dir in self.dirlist:
            root_path=self.base_path+f"/{dir}/images"
            imgs=os.listdir(root_path)
            for img in imgs:
                self.image_paths.append(root_path+f"/{img}")
                self.labels.append(self.dirlist.index(dir))
        if(dataidxs is not None):
            self.image_paths=[self.image_paths[i] for i in dataidxs]
            self.labels=[self.labels[i] for i in dataidxs]
        self.labels=np.array(self.labels)
        self.transform = transform
        self.return_index = return_index

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_paths[idx])
        label = self.labels[idx]
        label=torch.tensor(label,dtype=torch.long)
        image = Image.open(img_path)
        
        if len(image.split()) != 3:
            image = transforms.Grayscale(num_output_channels=3)(image)

        if self.transform is not None:
            image = self.transform(image)
        if self.return_index:
            return image, label,idx
        else:
            return image, label
        

def load_cifar100_data(datadir):
    transform = transforms.Compose([transforms.ToTensor()])

    cifar100_train_ds = CIFAR100_truncated(datadir, train=True, download=True, transform=transform)
    cifar100_test_ds = CIFAR100_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar100_train_ds.data, cifar100_train_ds.target
    X_test, y_test = cifar100_test_ds.data, cifar100_test_ds.target

    return (X_train, y_train, X_test, y_test)

def load_tinyimagenet_data():
    transform = transforms.Compose([transforms.ToTensor()])

    train_ds = tinyImageNetDataset(train=True,transform=transform)
    test_ds = tinyImageNetDataset(train=False, transform=transform)

    y_train = train_ds.labels
    y_test = test_ds.labels
    return (y_train, y_test)

def partition_data(dataset, datadir, partition, n_parties, beta=0.4,cls_num = 2):

    if dataset == 'cifar100':
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
        y = np.concatenate([y_train, y_test], axis=0)
    n_train = y_train.shape[0]
    n_test = y_test.shape[0]
    if partition == "noniid-labeluni":
        if "cifar100" in dataset:
            num = cls_num
        if "cifar100" in dataset:
            K = 100
        else:
            assert False
            print("Choose Dataset in readme.")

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
                class_counts = [class_dict[j]['count'] for j in range(K)]
                max_class_counts = np.where(np.array(class_counts) == max(class_counts))[0]
                c.append(np.random.choice(max_class_counts))
                class_dict[c[-1]]['count'] -= 1
            class_partitions['class'].append(c)
            class_partitions['prob'].append([class_dict[i]['prob'].pop() for i in c])

        # -------------------------- #
        # Create class index mapping #
        # -------------------------- #
        data_class_idx_train = {i: np.where(y_train == i)[0] for i in range(K)}
        data_class_idx_test = {i: np.where(y_test == i)[0] for i in range(K)}

        num_samples_train = {i: len(data_class_idx_train[i]) for i in range(K)}
        num_samples_test = {i: len(data_class_idx_test[i]) for i in range(K)}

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

    #traindata_cls_counts = record_net_data_stats(y_train, net_dataidx_map_train, logdir)
    #testdata_cls_counts = record_net_data_stats(y_test, net_dataidx_map_test, logdir)
    traindata_cls_counts = None
    testdata_cls_counts = None

    return (X_train, y_train, X_test, y_test, net_dataidx_map_train, net_dataidx_map_test, traindata_cls_counts, testdata_cls_counts)


def get_dirichlet_partition_tinyimagenet_dataloader(n_client,datadir,n_cls=100,rule_arg=0.1):
    
    X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
    #y = np.concatenate([y_train, y_test], axis=0)
    n_train = y_train.shape[0]
    n_test = y_test.shape[0]
    
    cls_priors   = np.random.dirichlet(alpha=[rule_arg]*n_cls,size=n_client)
    prior_cumsum = np.cumsum(cls_priors, axis=1)

    n_data_per_clnt =  len(y_train)//n_client
    net_dataidx_map_train = dirichlet_partition(n_client,prior_cumsum,y_train,n_cls,n_data_per_clnt)
    
    print("train data per client:",n_data_per_clnt)

    n_data_per_clnt = len(y_test)// n_client
    print("test data per client:",n_data_per_clnt)
    net_dataidx_map_tst  = dirichlet_partition(n_client,prior_cumsum,y_test,n_cls,n_data_per_clnt)

    return net_dataidx_map_train, net_dataidx_map_tst


def dirichlet_partition(n_client,prior_cumsum,data_y,n_cls,n_data_per_clnt):
    #clnt_x = [ np.zeros((clnt_data_list[clnt__], self.channels, self.height, self.width)).astype(np.float32) for clnt__ in range(n_client) ]
    net_dataidx_map ={i:np.ndarray(0,dtype=np.int64) for i in range(n_client)}
    data_class_idx= {i: np.where(data_y == i)[0] for i in range(n_cls)}
    num_samples = {i: len(data_class_idx[i]) for i in range(n_cls)}
    
    #idx_list = [np.where(data_y==i)[0] for i in range(n_cls)]
    #cls_amount = [len(idx_list[i]) for i in range(n_cls)]
    clnt_data_list = (np.ones(n_client) * n_data_per_clnt).astype(int)
                
    while(np.sum(clnt_data_list)!=0):
        curr_clnt = np.random.randint(n_client)
        # If current node is full resample a client
        print('Remaining Data: %d' %np.sum(clnt_data_list))
        if clnt_data_list[curr_clnt] <= 0:
            continue
        clnt_data_list[curr_clnt] -= 1
        curr_prior = prior_cumsum[curr_clnt]
        while True:
            cls_label = np.argmax(np.random.uniform() <= curr_prior)
            # Redraw class label if trn_y is out of that class
            if num_samples[cls_label] <= 0:
                continue
            num_samples[cls_label] -= 1
                                    
            #clnt_x[curr_clnt][clnt_data_list[curr_clnt]] = data_x[data_class_idx[cls_label][num_samples[cls_label]]]
            #clnt_y[curr_clnt][clnt_data_list[curr_clnt]] = data_y[data_class_idx[cls_label][num_samples[cls_label]]]

            net_dataidx_map[curr_clnt] = np.append(net_dataidx_map[curr_clnt], data_class_idx[cls_label][num_samples[cls_label]])
            break

    return net_dataidx_map




def get_dataloader(args, test_bs, dataidxs=None, noise_level=0, net_id=None, total=0, apply_noise=False):
    
    dataset = args.dataset
    datadir = args.datadir
    train_bs = args.batch_size

    if dataset == 'cifar100':
        dl_obj = CIFAR100_truncated

        transform_train = transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))])
        # data prep for test set
        transform_test = transforms.Compose([
            transforms.Resize((args.img_size, args.img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))])

    train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=False)
    test_ds = dl_obj(datadir, train=False, transform=transform_test, download=False)

    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True, drop_last=False)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False, drop_last=False)

    return train_dl, test_dl, train_ds, test_ds


def get_divided_dataloader( dataidxs_train, dataidxs_test,noise_level=0, drop_last=False, apply_noise=False,traindata_cls_counts=None):
    dataset = 'cifar100'
    datadir = './data/'
    train_bs = 50
    test_bs = 4*train_bs
    img_size = 224
    if 'cifar100' in dataset:
        dl_obj = CIFAR100_truncated
        if apply_noise:
            transform_train = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
                GaussianNoise(0., noise_level)
            ])
            # data prep for test set
            transform_test = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
                GaussianNoise(0., noise_level)
                ])
        else:
            transform_train = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))])

            transform_test = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))])
    traindata_cls_counts = traindata_cls_counts
    train_ds = dl_obj(datadir, dataidxs=dataidxs_train, train=True, transform=transform_train, download=False,return_index=True)
    test_ds = dl_obj(datadir, dataidxs= dataidxs_test ,train=False, transform=transform_test, download=False,return_index=False)

    conditioned_loader = {}
    traindata_cls_counts = None #yashwanth: remove this later 
    if traindata_cls_counts is not None:
        for cls_id in traindata_cls_counts.keys():
            cnd_ds =  dl_obj(datadir, dataidxs=dataidxs_train, train=True, transform=transform_train, download=False,cls_condition= cls_id)
            train_dl = data.DataLoader(dataset=cnd_ds, batch_size=train_bs, shuffle=True, drop_last=drop_last)
            conditioned_loader[cls_id]  = train_dl

    train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, shuffle=True, drop_last=drop_last)
    test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False, drop_last=False)

    return train_dl, test_dl, train_ds, test_ds,conditioned_loader,traindata_cls_counts



dataset = 'tiny'  #cifar100
datadir = './data/'
#partition = "noniid-labeluni"
partition = "Dirichlet"

if partition == "noniid-labeluni":
    n_parties = 500
    n_client =  500
    data_tuple = partition_data(dataset, datadir, partition, n_parties, beta=0.4,cls_num = 2)
    net_dataidx_map_train = data_tuple[4]
    net_dataidx_map_test  = data_tuple[5]
elif partition == "Dirichlet":
    n_client = 200
    net_dataidx_map_train, net_dataidx_map_test = get_dirichlet_partition_tinyimagenet_dataloader(n_client,datadir,n_cls=100,rule_arg=0.3)


#data_loader_dict = {}
#arr = np.arange(n_client)
#for net_id in arr:
#    dataidxs_train = net_dataidx_map_train[net_id]
#    dataidxs_test = net_dataidx_map_test[net_id]
#    data_loader_dict[net_id] = {}
#    train_dl_local, test_dl_local, _, _ ,_,_ = get_divided_dataloader( dataidxs_train, dataidxs_test)
#    num_classes = 100
#    data_loader_dict[net_id]['train_dl_local'] = train_dl_local
#    data_loader_dict[net_id]['test_dl_local'] = test_dl_local
#mapping_dict={}
#mapping_dict['dataloader']=data_loader_dict
#mapping_dict['train']=net_dataidx_map_train
#
#with open("cls_2_cifar_data.pkl","wb") as f:
#    pickle.dump(mapping_dict,f)