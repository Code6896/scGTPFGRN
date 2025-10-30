import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optm
from torch_geometric.nn import GATConv, TransformerConv
from torch.nn import CosineSimilarity
import math


class scGTPFGRN(nn.Module):
    def __init__(self,input_dim,hidden1_dim,hidden2_dim,hidden3_dim,output_dim,num_head1,num_head2,num_head3,
                 alpha,device,type,reduction,num_nodes):
        super(scGTPFGRN, self).__init__()
        self.num_head1 = num_head1
        self.num_head2 = num_head2
        self.num_head3 = num_head3
        self.device = device
        self.alpha = alpha
        self.type = type
        self.reduction = reduction
        self.num_nodes = num_nodes


        self.feature_enhancer = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.BatchNorm1d(input_dim),
            nn.LeakyReLU(alpha),
            nn.Dropout(0.1)
        )


        self.gat_layer1 = GATConv(
            in_channels=input_dim,
            out_channels=hidden1_dim,
            heads=num_head1,
            concat=True,
            dropout=0.2
        )

        self.gat_layer2 = GATConv(
            in_channels=hidden1_dim * num_head1,
            out_channels=hidden2_dim,
            heads=num_head2,
            concat=True,
            dropout=0.2
        )

        self.gat_layer3 = GATConv(
            in_channels=hidden2_dim * num_head2,
            out_channels=hidden3_dim,
            heads=num_head3,
            concat=False,
            dropout=0.2
        )


        self.trans_layer1 = TransformerConv(in_channels=input_dim, out_channels=hidden1_dim, heads=num_head1,
                                            concat=True, dropout=0.2)
        self.trans_layer2 = TransformerConv(in_channels=hidden1_dim * num_head1, out_channels=hidden2_dim,
                                            heads=num_head2, concat=True, dropout=0.2)
        self.trans_layer3 = TransformerConv(in_channels=hidden2_dim * num_head2, out_channels=hidden3_dim,
                                            heads=num_head3, concat=False, dropout=0.2)

        self.gate = nn.Linear(hidden3_dim * 2, 2)


        self.mask_head = nn.Linear(
            hidden3_dim,
            input_dim
        )


        self.projection = nn.Sequential(
            nn.Linear(hidden3_dim, hidden3_dim),
            nn.ReLU(),
            nn.Linear(hidden3_dim, hidden3_dim)
        )


        self.tf_linear1 = nn.Linear(
            hidden3_dim,
            output_dim
        )
        self.target_linear1 = nn.Linear(
            hidden3_dim,
            output_dim
        )


        if self.type == 'MLP':
            self.linear1 = nn.Linear(2 * output_dim, output_dim)
            self.linear2 = nn.Linear(output_dim, output_dim//2)
            self.linear3 = nn.Linear(output_dim//2,1)

        nn.init.xavier_uniform_(self.feature_enhancer[0].weight, gain=1.414)

        self.reset_parameters()

    def reset_parameters(self):

        nn.init.xavier_uniform_(self.tf_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.mask_head.weight, gain=1.414)
        for layer in self.projection:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, gain=1.414)
        if self.type == 'MLP':
            nn.init.xavier_uniform_(self.linear1.weight, gain=1.414)
            nn.init.xavier_uniform_(self.linear2.weight, gain=1.414)
            nn.init.xavier_uniform_(self.linear3.weight, gain=1.414)

    def encode_gat(self, x, edge_index):
        x = self.feature_enhancer(x)
        x = self.gat_layer1(x, edge_index)
        x = F.elu(x)
        x = self.gat_layer2(x, edge_index)
        x = F.elu(x)
        x = self.gat_layer3(x, edge_index)
        x = F.elu(x)
        return x

    def encode_trans(self, x, edge_index):

        x = self.feature_enhancer(x)
        x = self.trans_layer1(x, edge_index)
        x = F.elu(x)
        x = self.trans_layer2(x, edge_index)
        x = F.elu(x)
        x = self.trans_layer3(x, edge_index)
        x = F.elu(x)
        return x

    def decode(self, tf_embed, target_embed):
        if self.type == 'dot':
            prob = torch.mul(tf_embed, target_embed)
            prob = torch.sum(prob, dim=1).view(-1, 1)
            return prob
        elif self.type == 'cosine':
            prob = torch.cosine_similarity(tf_embed, target_embed, dim=1).view(-1, 1)
            return prob
        elif self.type == 'MLP':
            h = torch.cat([tf_embed, target_embed], dim=1)
            prob = self.linear1(h)
            prob = self.linear2(prob)
            prob = self.linear3(prob)
            return prob
        else:
            raise TypeError(f'{self.type} is not available')


    def forward(self, x, edge_index, train_sample=None, mode='downstream'):

        if mode == 'mask':
            mask_rate = 0.25
            num_nodes = x.size(0)
            mask = torch.randperm(num_nodes)[:int(num_nodes * mask_rate)].to(self.device)
            x_masked = x.clone()
            x_masked[mask] = 0
            h_gat = self.encode_gat(x_masked, edge_index)
            h_trans = self.encode_trans(x_masked, edge_index)
            x_recon_gat = self.mask_head(h_gat[mask])
            x_recon_trans = self.mask_head(h_trans[mask])
            return x_recon_gat, x_recon_trans, x[mask], h_gat, h_trans

        elif mode == 'contrastive':
            x1, edge_index1 = self.augment_graph(x, edge_index)
            x2, edge_index2 = self.augment_graph(x, edge_index)

            h1_gat = self.encode_gat(x1, edge_index1)
            h2_gat = self.encode_gat(x2, edge_index2)
            z1_gat = self.projection(h1_gat)
            z2_gat = self.projection(h2_gat)

            h1_trans = self.encode_trans(x1, edge_index1)
            h2_trans = self.encode_trans(x2, edge_index2)
            z1_trans = self.projection(h1_trans)
            z2_trans = self.projection(h2_trans)
            return z1_gat, z2_gat, z1_trans, z2_trans

        elif mode == 'downstream':
            if train_sample is None:
                raise ValueError("train_sample is required for downstream mode")
            embed_gat = self.encode_gat(x, edge_index)
            embed_trans = self.encode_trans(x, edge_index)
            combined = torch.cat([embed_gat, embed_trans], dim=-1)
            weights = F.softmax(self.gate(combined), dim=-1)
            embed_fused = weights[:, 0:1] * embed_gat + weights[:, 1:2] * embed_trans
            tf_embed = F.elu(self.tf_linear1(embed_fused))
            tf_embed = F.dropout(tf_embed, p=0.01)
            target_embed = F.elu(self.target_linear1(embed_fused))
            target_embed = F.dropout(target_embed, p=0.01)
            self.tf_output = tf_embed
            self.target_output = target_embed
            train_tf = tf_embed[train_sample[:, 0]]
            train_target = target_embed[train_sample[:, 1]]
            pred = self.decode(train_tf, train_target)
            return pred
        else:
            raise ValueError(f"Invalid mode: {mode}")

    def augment_graph(self, x, edge_index, feature_mask_rate=0.1, edge_drop_rate=0.1):
        num_nodes = x.size(0)
        mask = torch.randperm(num_nodes)[:int(num_nodes * feature_mask_rate)].to(self.device)
        x_aug = x.clone()
        x_aug[mask] = 0
        num_edges = edge_index.size(1)
        keep_indices = torch.randperm(num_edges)[:int(num_edges * (1 - edge_drop_rate))].to(self.device)
        edge_index_aug = edge_index[:, keep_indices]
        return x_aug, edge_index_aug

    def contrastive_loss(self, z1, z2, tau=0.2):
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        sim_matrix = torch.mm(z1, z2.T) / tau
        labels = torch.arange(z1.size(0)).to(self.device)
        return F.cross_entropy(sim_matrix, labels)

    def freeze_view(self, view='both'):

        if view in ['gat', 'both']:
            for param in [self.gat_layer1.parameters(), self.gat_layer2.parameters(), self.gat_layer3.parameters()]:
                for p in param:
                    p.requires_grad = False
        if view in ['trans', 'both']:
            for param in [self.trans_layer1.parameters(), self.trans_layer2.parameters(),
                            self.trans_layer3.parameters()]:
                for p in param:
                    p.requires_grad = False

    def unfreeze_all(self):

        for param in self.parameters():
            param.requires_grad = True
















