from Mat2Spec.data import *
from Mat2Spec.Mat2SpecdeepW import *
##from Mat2Spec.file_setter import use_property
from Mat2Spec.utils import *
import random
from tqdm import tqdm
from copy import copy, deepcopy
import pandas as pd
import numpy as np


import argparse
import os
import sys



torch.autograd.set_detect_anomaly(True)
device = set_device()

# MOST CRUCIAL DATA PARAMETERS
parser = argparse.ArgumentParser(description='Mat2Spec')
# MOST CRUCIAL MODEL PARAMETERS
parser.add_argument('--num_layers',default=3, type=int,
                    help='number of AGAT layers to use in model (default:3)')
parser.add_argument('--num_neurons',default=128, type=int,
                    help='number of neurons to use per AGAT Layer(default:128)')
parser.add_argument('--num_heads',default=4, type=int,
                    help='number of Attention-Heads to use  per AGAT Layer (default:4)')
parser.add_argument('--concat_comp',default=False, type=bool,
                    help='option to re-use vector of elemental composition after global summation of crystal feature.(default: False)')
parser.add_argument('--train_size',default=0.8, type=float, help='ratio size of the training-set (default:0.8)')
parser.add_argument('--trainset_subset_ratio',default=0.5, type=float, help='ratio size of the training-set subset (default:0.5)')
parser.add_argument('--use_catached_data', default=True, type=bool)
parser.add_argument("--train",action="store_true")  # default value is false
parser.add_argument('--num-epochs',default=1000, type=int)
parser.add_argument('--batch-size',default=256, type=int)
parser.add_argument('--lr',default=0.001, type=float)
parser.add_argument('--Mat2Spec-input-dim',default=128, type=int)
parser.add_argument('--Mat2Spec-label-dim',default=1, type=int)  #원래 128이었음
parser.add_argument('--Mat2Spec-latent-dim',default=256, type=int) #원래 128이었음
parser.add_argument('--Mat2Spec-emb-size',default=512, type=int)
parser.add_argument('--Mat2Spec-keep-prob',default=0.5, type=float)
parser.add_argument('--Mat2Spec-scale-coeff',default=1.0, type=float)
parser.add_argument('--Mat2Spec-K',default=10, type=int)
parser.add_argument("--finetune",action="store_true")  # default value is false
parser.add_argument("--finetune-dataset",default='null',type=str)
parser.add_argument('--check-point-path', default=None, type=str)
args = parser.parse_args(sys.argv[1:])

RSM = {'radius': 8, 'step': 0.2, 'max_num_nbr': 12}

number_layers                        = args.num_layers
number_neurons                       = args.num_neurons
n_heads                              = args.num_heads
concat_comp                          = args.concat_comp

# DATA PARAMETERS
random_num          =  1; random.seed(random_num)
np.random.seed(random_num)
torch.manual_seed(random_num)
# MODEL HYPER-PARAMETERS
num_epochs      = args.num_epochs
learning_rate   = args.lr
batch_size      = args.batch_size

stop_patience   = 150
best_epoch      = 1
adj_epochs      = 50
milestones      = [150,250]
train_param     = {'batch_size':batch_size, 'shuffle': True}
valid_param     = {'batch_size':batch_size, 'shuffle': False}


pd_data = pd.read_csv('./PANDAS.csv')['ID']
np_data = np.array(pd.read_csv('./PANDAS.csv')[['GGA','HSE','gap']])
NORMALIZER_HSE = DATA_normalizer(np_data[1])
NORMALIZER_gap = DATA_normalizer(np_data[2])
NORMALIZER = NORMALIZER_gap
CRYSTAL_DATA = CIF_Dataset(args, pd_data=pd_data, np_data=np_data, root_dir=f'./SNUMAT_POSCAR', **RSM)

idx_list = list(range(len(pd_data)))
random.shuffle(idx_list)
train_idx, test_val = train_test_split(idx_list, train_size=args.train_size, random_state=random_num)
test_idx, val_idx = train_test_split(test_val, test_size=0.5, random_state=random_num)

print('training size:', len(train_idx))
print('validation size:', len(val_idx))
print('testing size:', len(test_idx))
print('total size:', len(train_idx)+len(val_idx)+len(test_idx))

training_set       =  CIF_Lister(train_idx,CRYSTAL_DATA,df=pd_data)
validation_set     =  CIF_Lister(val_idx,CRYSTAL_DATA,df=pd_data)

train_loader   = torch_DataLoader(dataset=training_set,   **train_param)
valid_loader   = torch_DataLoader(dataset=validation_set, **valid_param)
the_network = Mat2Spec(args, NORMALIZER)
net = the_network.to(device)

# LOSS & OPTMIZER & SCHEDULER
optimizer = optim.AdamW(net.parameters(), lr = learning_rate, weight_decay = 1e-2)

decay_times = 4
decay_ratios = 0.5
one_epoch_iter = np.ceil(len(pd_data) / batch_size)

scheduler = lr_scheduler.StepLR(optimizer, one_epoch_iter * (num_epochs / decay_times), decay_ratios)

print(f'> TRAINING MODEL ...')
train_loader   = torch_DataLoader(dataset=training_set,   **train_param)
training_counter=0
training_loss=0
valid_counter=0
valid_loss=0
best_valid_loss=1e+10
check_fre = 10
current_step = 0

total_loss_smooth = 0
loss_x_smooth = 0
cpc_loss_smooth = 0
prediction_x = []
label_gt = []
label_scale_value = []
sum_pred_smooth = 0

start_time = time.time()
for epoch in range(num_epochs):
    # TRAINING-STAGE
    net.train()
    args.train = True
    for data in tqdm(train_loader, mininterval=0.5, desc=f'(EPOCH:{epoch} TRAINING)', position=0, leave=True, ascii=True):
        current_step += 1
        data = data.to(device)
        train_label = deepcopy(torch.tensor(np.array(data.y))[:,1]).to(device) # 0 for HSE, 1 for gap
        train_label_normalize = (train_label - NORMALIZER.mean.to(device)) / NORMALIZER.std.to(device)

        predictions = net(data)
        total_loss, loss_x, c_loss,  pred_x = \
            compute_loss(train_label_normalize, predictions)

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        scheduler.step()

        prediction_x.append(pred_x.detach().cpu().numpy())
        label_gt.append(train_label.detach().cpu().numpy())

        total_loss_smooth += total_loss
        loss_x_smooth += loss_x
        cpc_loss_smooth += c_loss
        training_counter +=1

    total_loss_smooth = total_loss_smooth / training_counter
    loss_x_smooth = loss_x_smooth / training_counter
    cpc_loss_smooth = cpc_loss_smooth / training_counter

    prediction_x = np.concatenate(prediction_x, axis=0) #라벨임베딩값(사실 예측이 아니라 원래 라벨 그자체고, 이건 로스계산시 필요가없음)
    label_gt = np.concatenate(label_gt, axis=0) 
    prediction_x = prediction_x.squeeze()

    mean = NORMALIZER.mean.detach().numpy()
    std = NORMALIZER.std.detach().numpy()
    label_gt_standardized = (label_gt-mean)/std
    mae_x = np.mean(np.abs(prediction_x-  label_gt_standardized))
    prediction_x = prediction_x*std+mean

    print("\n********** TRAINING STATISTIC ***********")
    print("total_loss =%.6f\t loss_x =%.6f\t cpc_loss=%.6f\t" %
          (total_loss_smooth,  loss_x_smooth, cpc_loss_smooth))
    print("mae_x=%.6f" % (mae_x))
    print("\n*****************************************")

    training_counter = 0
    total_loss_smooth = 0
    loss_x_smooth = 0
    cpc_loss_smooth = 0
    prediction_x = []   
    label_gt = []
    label_scale_value = []
    sum_pred_smooth = 0
    # VALIDATION-PHASE
    net.eval()
    for data in tqdm(valid_loader, mininterval=0.5, desc='(validating)', position=0, leave=True, ascii=True):
        data = data.to(device)
        valid_label = deepcopy(torch.tensor(np.array(data.y))[:,1]).to(device) # 0 for HSE, 1 for gap

        valid_label_normalize = (valid_label - NORMALIZER.mean.to(device)) / NORMALIZER.std.to(device)

        with torch.no_grad():
            predictions = net(data)
            total_loss, loss_x, cpc_loss,  pred_x = \
                compute_loss(valid_label_normalize, predictions)

        prediction_x.append(pred_x.detach().cpu().numpy())
        label_gt.append(valid_label.detach().cpu().numpy())

        total_loss_smooth += total_loss
        loss_x_smooth += loss_x
        cpc_loss_smooth += cpc_loss
        valid_counter += 1

    total_loss_smooth = total_loss_smooth / valid_counter
    loss_x_smooth = loss_x_smooth / valid_counter
    cpc_loss_smooth = cpc_loss_smooth / valid_counter

    prediction_x = np.concatenate(prediction_x, axis=0).squeeze()
    label_gt = np.concatenate(label_gt, axis=0)

    mean = NORMALIZER.mean.detach().numpy()
    std = NORMALIZER.std.detach().numpy()
    label_gt_standardized = (label_gt-mean)/std
    mae_x = np.mean(np.abs((prediction_x)-label_gt_standardized))
    prediction_x = prediction_x*std+mean
    print("\n********** VALIDATING STATISTIC ***********")
    print("total_loss =%.6f\t loss_x =%.6f\t cpc_loss = %.6f\t" %
          (total_loss_smooth, loss_x_smooth, cpc_loss_smooth))
    print("mae_x=%.6f" % (mae_x))
    print("\n*****************************************")

    if best_valid_loss > mae_x:
        best_valid_loss = mae_x
        print("\n********** SAVING MODEL ***********")
        checkpoint = {'model': net.state_dict(), 'args': args}
        if not args.finetune:
            save_path = './TRAINED/model_Mat2Spec_TRIAL_repeat_re'+ '_' +'_' \
                        + '_trainsize' + str(args.trainset_subset_ratio)
        else:
            save_path = './TRAINED/finetune/model_Mat2Spec_TRIAL_repeat_re'  + '_' +'_' \
                        + '_finetune_' + str(args.finetune_dataset)


        save_path = save_path + '.chkpt'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)  # create TRAINED/ if it does not exist
        torch.save(checkpoint, save_path)
        print("A new model has been saved to " + save_path)
        print("\n*****************************************")

    valid_counter=0
    total_loss_smooth = 0
    loss_x_smooth = 0
    cpc_loss_smooth = 0
    prediction_x = []
    label_gt = []
    label_scale_value = []
    sum_pred_smooth = 0

end_time = time.time()
e_time = end_time - start_time
print('Best validation loss=%.6f, training time (min)=%.6f'%(best_valid_loss, e_time/60))
print(f"> DONE TRAINING !")
