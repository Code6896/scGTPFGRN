from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F
from torch.optim import Adam
from scGNN import scGTPFGRN
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
import scipy.sparse as sp
from utils import scRNADataset, load_data, adj2saprse_tensor, Evaluation,  Network_Statistic
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from PytorchTools import EarlyStopping
import numpy as np
import random
import glob
import os

import time
import argparse
from sklearn.metrics import precision_recall_curve, average_precision_score
from torch.utils.data import WeightedRandomSampler

parser = argparse.ArgumentParser()

parser.add_argument('--epochs', type=int, default= 100, help='Number of epoch.')

parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')
parser.add_argument('--loop', type=bool, default=False, help='whether to add self-loop in adjacent matrix')
parser.add_argument('--seed', type=int, default=8, help='Random seed')
parser.add_argument('--flag', type=bool, default=False, help='the identifier whether to conduct causal inference')
parser.add_argument('--reduction',type=str,default='mean', help='how to integrate multihead attention')
parser.add_argument('--lr', type=float, default=5e-5, help='Initial learning rate.')
parser.add_argument('--hidden_dim', type=int, default=[128,64,32], help='The dimension of hidden layer')
parser.add_argument('--output_dim', type=int, default=32, help='The dimension of latent layer')
parser.add_argument('--batch_size', type=int, default=128, help='The size of each batch')
parser.add_argument('--net', type=str, default='Specific', help='network type') # 每个数据集都对应了不同超参数
parser.add_argument('--num', type=int, default=500, help='network scale')
parser.add_argument('--data', type=str, default='hESC', help='data type')
parser.add_argument('--Type',type=str,default='MLP', help='score metric')
parser.add_argument('--num_head', type=list, default=[3,3,6], help='Number of head attentions.')

args = parser.parse_args()
seed = args.seed
random.seed(args.seed)
torch.manual_seed(args.seed)
np.random.seed(args.seed)

data_type = args.data
net_type = args.net
datasetpath = 'Dataset/Benchmark Dataset/'


def embed2file(tf_embed,tg_embed,gene_file,tf_path,target_path):
    tf_embed = tf_embed.cpu().detach().numpy()
    tg_embed = tg_embed.cpu().detach().numpy()

    gene_set = pd.read_csv(gene_file, index_col=0)

    tf_embed = pd.DataFrame(tf_embed,index=gene_set['Gene'].values)
    tg_embed = pd.DataFrame(tg_embed, index=gene_set['Gene'].values)

    tf_embed.to_csv(tf_path)
    tg_embed.to_csv(target_path)


exp_file = '../'+datasetpath + net_type + ' Dataset/' + data_type + '/TFs+' + str(args.num) + '/BL--ExpressionData.csv'

tf_file = '../'+datasetpath + net_type + ' Dataset/' + data_type + '/TFs+' + str(args.num) + '/TF.csv'
target_file = '../'+datasetpath + net_type + ' Dataset/' + data_type + '/TFs+' + str(args.num) + '/Target.csv'

train_file =  os.getcwd() + '/../' + net_type + '/' + data_type + ' ' + str(args.num) + '/Train_set.csv'
val_file = os.getcwd() + '/../' + net_type + '/' + data_type + ' ' + str(args.num) +  '/Validation_set.csv'
test_file = os.getcwd() + '/../' + net_type + '/' + data_type + ' ' + str(args.num)  + '/Test_set.csv'





tf_embed_path = r'../Result/'+net_type+'/'+data_type+' '+str(args.num)+'/Channel1.csv'
target_embed_path = r'../Result/'+net_type+'/'+data_type+' '+str(args.num)+'/Channel2.csv'
if not os.path.exists('../Result/'+net_type+'/'+data_type+' '+str(args.num)):
    os.makedirs('../Result/'+net_type+'/'+data_type+' '+str(args.num))



data_input = pd.read_csv(exp_file,index_col=0)

loader = load_data(data_input)
feature = loader.exp_data()
tf = pd.read_csv(tf_file,index_col=0)['index'].values.astype(np.int64)
target = pd.read_csv(target_file,index_col=0)['index'].values.astype(np.int64)
feature = torch.from_numpy(feature)
tf = torch.from_numpy(tf)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
data_feature = feature.to(device)
tf = tf.to(device)


train_data = pd.read_csv(train_file, index_col=0).values
validation_data = pd.read_csv(val_file, index_col=0).values
test_data = pd.read_csv(test_file, index_col=0).values

train_load = scRNADataset(train_data, feature.shape[0], flag=args.flag)
adj = train_load.Adj_Generate(tf,loop=args.loop)

coo = adj.tocoo()
adj = torch.LongTensor(np.vstack((coo.row, coo.col))).to(device)

train_data = torch.from_numpy(train_data)
test_data = torch.from_numpy(test_data)
val_data = torch.from_numpy(validation_data)
#
model = scGTPFGRN(input_dim=feature.size()[1],
                hidden1_dim=args.hidden_dim[0],
                hidden2_dim=args.hidden_dim[1],
                hidden3_dim=args.hidden_dim[2],
                output_dim=args.output_dim,
                num_head1=args.num_head[0],
                num_head2=args.num_head[1],
                num_head3=args.num_head[2],
                alpha=args.alpha,
                device=device,
                type=args.Type,
                reduction=args.reduction,
                num_nodes=feature.shape[0],
                )


adj = adj.to(device)
model = model.to(device)
train_data = train_data.to(device)
test_data = test_data.to(device)
validation_data = val_data.to(device)


optimizer = Adam(model.parameters(), lr=args.lr)

pretrain_scheduler = StepLR(optimizer, step_size=1, gamma=0.99)
finetune_scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.1, patience=2, verbose=True)
early_stopping = EarlyStopping(save_dir='./',patience=10, verbose=True)
model_path = '../model'
if not os.path.exists(model_path):
    os.makedirs(model_path)
pretrain_model_path = os.path.join(model_path, 'pretrain_model.pth')
finetune_model_path = os.path.join(model_path, 'finetune_model.pth')




print("Starting Pretraining...")
for epoch in range(25):
    model.train()
    optimizer.zero_grad()

    x_recon_gat, x_recon_trans, true, h_gat, h_trans = model(data_feature, adj, mode='mask')
    loss_mask_gat = F.mse_loss(x_recon_gat, true)
    loss_mask_trans = F.mse_loss(x_recon_trans, true)

    z1_gat, z2_gat, z1_trans, z2_trans = model(data_feature, adj, mode='contrastive')
    loss_cont_gat = model.contrastive_loss(z1_gat, z2_gat)
    loss_cont_trans = model.contrastive_loss(z1_trans, z2_trans)
    loss_cross = model.contrastive_loss(z1_gat, z1_trans) + model.contrastive_loss(z2_gat, z2_trans)

    loss = loss_mask_gat + loss_mask_trans + loss_cont_gat + loss_cont_trans + 0.5 * loss_cross
    loss.backward()
    optimizer.step()
    print(f"Pretrain Epoch {epoch+1}, Loss: {loss.item():.4f}")
    pretrain_scheduler.step()

pretrain_model_path = f'../Result/{net_type}/{data_type} {args.num}/pretrain_model.pt'
torch.save(model.state_dict(), pretrain_model_path)
print(f"Pretrained model saved to {pretrain_model_path}")



print("Starting Fine-tuning...")

print("Phase 1: Independent Fine-tuning...")
model.load_state_dict(torch.load(pretrain_model_path))
for epoch in range(20):
    model.train()
    running_loss = 0.0
    for train_x, train_y in DataLoader(train_load, batch_size=args.batch_size, shuffle=True):
        optimizer.zero_grad()
        train_y = train_y.to(device).view(-1, 1)
        pred = model(data_feature, adj, train_x, mode='downstream')
        pred = torch.sigmoid(pred)
        loss = F.binary_cross_entropy(pred, train_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    print(f"Phase 1 Epoch {epoch+1}, Loss: {running_loss:.4f}")


print("Phase 2: Training Gate Module...")
model.freeze_view('both')
gate_optimizer = Adam(model.gate.parameters(), lr=args.lr)
for epoch in range(5):
    model.train()
    running_loss = 0.0
    for train_x, train_y in DataLoader(train_load, batch_size=args.batch_size, shuffle=True):
        gate_optimizer.zero_grad()
        train_y = train_y.to(device).view(-1, 1)
        pred = model(data_feature, adj, train_x, mode='downstream')
        pred = torch.sigmoid(pred)
        loss = F.binary_cross_entropy(pred, train_y)
        loss.backward()
        gate_optimizer.step()
        running_loss += loss.item()
    print(f"Phase 2 Epoch {epoch+1}, Loss: {running_loss:.4f}")


print("Phase 3: Joint Fine-tuning...")
model.unfreeze_all()
for epoch in range(args.epochs):
    model.train()
    running_loss = 0.0
    for train_x, train_y in DataLoader(train_load, batch_size=args.batch_size, shuffle=True):
        optimizer.zero_grad()
        train_y = train_y.to(device).view(-1, 1)
        pred = model(data_feature, adj, train_x, mode='downstream')
        pred = torch.sigmoid(pred)
        loss = F.binary_cross_entropy(pred, train_y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
    model.eval()
    with torch.no_grad():
        score = model(data_feature, adj, val_data, mode='downstream')
        score = torch.sigmoid(score)
        AUC, AUPR, _ = Evaluation(y_pred=score, y_true=validation_data[:, -1], flag=args.flag)
    early_stopping(AUC, model)
    print(f'Phase 3 Epoch:{epoch + 1}, Train Loss:{running_loss:.4f}, AUC:{AUC:.3f}, AUPR:{AUPR:.3f}')
    finetune_scheduler.step(AUC)
    if early_stopping.early_stop:
        print("Early stopping triggered")
        break

finetune_model_path = f'../Result/{net_type}/{data_type} {args.num}/finetune_model.pt'
torch.save(model.state_dict(), finetune_model_path)
print(f"Fine-tuned model saved to {finetune_model_path}")

model.load_state_dict(torch.load(finetune_model_path))
model.eval()
with torch.no_grad():
    score = model(data_feature, adj, test_data, mode='downstream')
    score = torch.sigmoid(score)
    AUC, AUPR, _ = Evaluation(y_pred=score, y_true=test_data[:, -1], flag=args.flag)
print(f'Test AUC:{AUC:.6f}, AUPRC:{AUPR:.6f}')


