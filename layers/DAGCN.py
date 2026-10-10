from torch import nn
import numpy as np
import warnings
import torch

from torch_geometric.nn import  ChebConv, BatchNorm
from torch_geometric.utils import dropout_adj

def calc_coeff(iter_num, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0):
    return np.float(2.0 * (high - low) / (1.0 + np.exp(-alpha * iter_num / max_iter)) - (high - low) + low)


def grl_hook(coeff):
    def fun1(grad):
        return -coeff * grad.clone()
    return fun1

class AdversarialNet(nn.Module):
    def __init__(self, in_feature, hidden_size,max_iter = 10000.0):
        super(AdversarialNet, self).__init__()
        self.ad_layer1 = nn.Sequential(
            nn.Linear(in_feature, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(),
        )
        self.ad_layer2 = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(),
        )
        self.ad_layer3 = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
        # parameters
        self.iter_num = 0
        self.alpha = 10
        self.low = 0.0
        self.high = 1.0
        self.max_iter = max_iter
        self.__in_features = 1

    def forward(self, x):

        if self.training:
            self.iter_num += 1
        coeff = calc_coeff(self.iter_num, self.high, self.low, self.alpha, self.max_iter)
        x = x * 1.0
        x.register_hook(grl_hook(coeff))

        x = self.ad_layer1(x)
        x = self.ad_layer2(x)
        y = self.ad_layer3(x)
        y = self.sigmoid(y)
        return y

    def output_num(self):
        return self.__in_features
    
class CNN(nn.Module):
    def __init__(self, pretrained=False, in_channel=1, out_channel=10):
        super(CNN, self).__init__()
        if pretrained == True:
            warnings.warn("Pretrained model is not available")

        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channel, 16, kernel_size=15),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True))


        self.layer2 = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            )

        self.layer3 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True))

        self.layer4 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool1d(4)
            )

        self.layer5 = nn.Sequential(
            nn.Linear(128 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout())

    def forward(self, x):
        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.layer4(x)

        x = x.view(x.size(0), -1)
        x = self.layer5(x)
        return x
    


class GGL(torch.nn.Module):
    '''
    Grapg generation layer
    '''

    def __init__(self,):
        super(GGL, self).__init__()
        self.layer = nn.Sequential(
            nn.Linear(256,10),
            nn.Sigmoid())

    def forward(self, x):
        x = x.view(x.size(0), -1)
        atrr = self.layer(x)
        values, edge_index = Gen_edge(atrr)
        return values.view(-1), edge_index

def Gen_edge(atrr):
    atrr = atrr.cpu()
    A = torch.mm(atrr, atrr.T)
    maxval, maxind = A.max(axis=1)
    A_norm = A / maxval
    k = A.shape[0]
    values, indices = A_norm.topk(k, dim=1, largest=True, sorted=False)
    edge_index = torch.tensor([[],[]],dtype=torch.long)

    for i in range(indices.shape[0]):
        index_1 = torch.zeros(indices.shape[1],dtype=torch.long) + i
        index_2 = indices[i]
        sub_index = torch.stack([index_1,index_2])
        edge_index = torch.cat([edge_index,sub_index],axis=1)

    return values, edge_index

class MultiChev(torch.nn.Module):
    def __init__(self, in_channels,):
        super(MultiChev, self).__init__()
        self.scale_1 = ChebConv(in_channels,400,K=1)
        self.scale_2 = ChebConv(in_channels,400,K=2)
        self.scale_3 = ChebConv(in_channels,400,K=3)

    def forward(self, x, edge_index,edge_weight ):
        scale_1 = self.scale_1(x, edge_index,edge_weight )
        scale_2 = self.scale_2(x, edge_index,edge_weight )
        scale_3 = self.scale_3(x, edge_index,edge_weight )
        return torch.cat([scale_1,scale_2,scale_3],1)

class MultiChev_B(torch.nn.Module):
    def __init__(self, in_channels,):
        super(MultiChev_B, self).__init__()
        self.scale_1 = ChebConv(in_channels,100,K=1)
        self.scale_2 = ChebConv(in_channels,100,K=2)
        self.scale_3 = ChebConv(in_channels,100,K=3)
    def forward(self, x, edge_index,edge_weight ):
        scale_1 = self.scale_1(x, edge_index,edge_weight )
        scale_2 = self.scale_2(x, edge_index,edge_weight )
        scale_3 = self.scale_3(x, edge_index,edge_weight )
        return torch.cat([scale_1,scale_2,scale_3],1)



class MRF_GCN(nn.Module):
    '''
    This code is the implementation of MRF-GCN
    T. Li et al., "Multi-receptive Field Graph Convolutional Networks for Machine Fault Diagnosis"
    '''
    def __init__(self, pretrained=False, in_channel= 256, out_channel=10):
        super(MRF_GCN, self).__init__()
        if pretrained == True:
            warnings.warn("Pretrained model is not available")

        self.atrr = GGL()
        self.conv1 = MultiChev(in_channel)
        self.bn1 = BatchNorm(1200)
        self.conv2 = MultiChev_B(400 * 3)
        self.bn2 = BatchNorm(300)
        self.layer5 = nn.Sequential(
            nn.Linear(300, 256),
            nn.ReLU(inplace=True),
            nn.Dropout())


    def forward(self, x):

        edge_atrr, edge_index = self.atrr(x)
        edge_atrr = edge_atrr.cuda()
        edge_index = edge_index.cuda()
        edge_index, edge_atrr = dropout_adj(edge_index,edge_atrr)
        x = self.conv1(x, edge_index, edge_weight =  edge_atrr)
        x = self.bn1(x)
        x = self.conv2(x, edge_index, edge_weight =  edge_atrr)
        x = self.bn2(x)
        x = x.view(x.size(0), -1)
        x = self.layer5(x)
        return x