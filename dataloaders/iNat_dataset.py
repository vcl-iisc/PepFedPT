import torch
import numpy as np
from skimage import io, transform
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torchvision.datasets.folder import default_loader
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from PIL import Image
import os
import pickle 
import pandas as pd
import glob

BATCH_SIZE=16

path_train  = './dataloaders/data/datasets/user_data/train/'
path_test = './dataloaders/data/datasets/user_data/test/'
train_split_csv = './dataloaders/cache/datasets/iNaturalist_train.csv'
test_split_csv = './dataloaders/cache/datasets/iNaturalist_test.csv'

client_names = os.listdir(path_train)
client_names.sort()

#print("client_names:",client_names,"\t",len(client_names))

#exit(0)

##client_samp_count  = []
#or c_idx, c_name in enumerate(client_names):
#    client_samp_count.append(len(os.listdir(path_train  + c_name )))
  

#with open("client_sample_count.pkl","wb") as fp:
#    pickle.dump(client_samp_count, fp)

#exit(0)

#with open("sorted_client_list.pkl","wb") as fp:
#    pickle.dump(client_names, fp)


client_data_loaders = []
test_data_loader = []

class iNatDataset(Dataset):
    def __init__(self, csv_file, root_dir, is_train=True,transform=None):
        #import pdb; pdb.set_trace()
        self.csv_file = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.imgs = glob.glob(root_dir + '/' + '*jpg')
        self.is_train = is_train
        #self.imgs = os.listdir(root_dir)
        #print("self.img:",self.imgs)
        img_id_str = list(self.csv_file['image_id'].values)
        img_class_str = list(self.csv_file['class'].values)
        self.label_dict = dict(zip(img_id_str, [value for value in img_class_str]))

        #self.label_dict = 
    def __len__(self):
        return len( self.imgs)
        #return len(self.landmarks_frame)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        img_name = self.imgs[idx] 
        #image = io.imread(img_name)
        with open(img_name, "rb") as f:
            image = Image.open(f).convert("RGB")
        
        #import pdb; pdb.set_trace()
        im_id = img_name.split('/')[-1].split('.')[0]
        label = int(self.label_dict[im_id])

        sample = {'image': image, 'label': label}

        if self.transform:
            image = self.transform(sample['image'])
        
        #sample = {'image': image, 'label': label}
        if self.is_train == True:
            return image, label, idx
        else:
            return image, label    


def get_transforms():
    transform_train = transforms.Compose([
        transforms.Resize([224, 224]),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation((-30, 30)),
        transforms.ToTensor(),
    ])

    transform_test = transforms.Compose([
        transforms.Resize([224, 224]),
        transforms.ToTensor(),
    ])
    return transform_train, transform_test
    

def get_data_loader(img_folder_path):
    transform_train, transform_test = get_transforms()
    #train_dataset = ImageFolder(root = img_folder_path,transform = transform_train)
    train_dataset = iNatDataset(train_split_csv,img_folder_path,is_train=True,transform = transform_train)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=1)
    return train_loader


def get_test_data_loader(img_folder_path):
    transform_train, transform_test = get_transforms()
    test_dataset = iNatDataset(test_split_csv,img_folder_path,is_train=False,transform = transform_test)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=1)
    return test_loader

c_num = 0
data_loader_dict = {}


with open("dataloaders/client_mapping_dict.pkl","rb") as fp:
    client_map_dict =  pickle.load(fp)
#client_map_dict  = {}

#for  client_id,c_name in enumerate(client_names):
#    client_map_dict[client_id] = c_name
#
#with open("client_mapping_dict.pkl","wb") as fp:
#    pickle.dump(client_map_dict, fp)

#exit(0)


def get_data_loader_train(client_idx):
    client_name = client_map_dict[client_idx]
    client_path = path_train + client_name
    train_dl_local  = get_data_loader(client_path)
    return  train_dl_local

def get_data_loader_test(client_idx):
    client_name = client_map_dict[client_idx]
    client_path = path_test + client_name
    test_dl_local  = get_test_data_loader(client_path)
    return  test_dl_local    


#for net_id,c_name in enumerate(client_names):
#    print("processing client:",c_num,"\t","c_name:",c_name)
#    #if c_num < 622:
#    #    c_num += 1
#    #    continue
#    client_path = path_train  + c_name
#    client_path_test = path_test + c_name
#    train_dl_local = get_data_loader(client_path)
#    test_dl_local = get_test_data_loader(client_path_test)
#    data_loader_dict[net_id] = {}
#    data_loader_dict[net_id]['train_dl_local'] = train_dl_local
#    data_loader_dict[net_id]['test_dl_local'] = test_dl_local
#    c_num += 1
#
#mapping_dict={}
#mapping_dict['dataloader']=data_loader_dict
##mapping_dict['train']=net_dataidx_map_train
#with open("iNat_dl_list.pkl","wb") as fp:
#    pickle.dump(mapping_dict, fp)