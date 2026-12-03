# Evaluate a trained checkpoint on the held-out test set (same split as train.py).
import argparse, os, random
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from Mat2Spec.data import CIF_Dataset, CIF_Lister, DATA_normalizer, torch_DataLoader
from Mat2Spec.Mat2SpecdeepW import Mat2Spec
from Mat2Spec.utils import set_device

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default='TRAINED/model_Mat2Spec_TRIAL_repeat_re___trainsize0.5.chkpt')
p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
p.add_argument('--out', default=None)   # default: <split>_predictions.csv
a = p.parse_args()
device = set_device()

# Data and label normalizer, as in train.py
df = pd.read_csv('PANDAS.csv')
pd_data = df['ID']
np_data = np.array(df[['GGA', 'HSE', 'gap']])
norm = DATA_normalizer(np_data[2])
mean, std = norm.mean.numpy(), norm.std.numpy()

# Model: settings stored in the checkpoint, deterministic inference (no latent sampling)
ck = torch.load(a.ckpt, map_location='cpu')
args = ck['args']
args.train = False
net = Mat2Spec(args, None).to(device)
net.load_state_dict(ck['model'])
net.eval()

# Train/validation/test split, exactly as in train.py (random seed 1)
random.seed(1)
idx_list = list(range(len(pd_data)))
random.shuffle(idx_list)
train_idx, test_val = train_test_split(idx_list, train_size=args.train_size, random_state=1)
test_idx, val_idx = train_test_split(test_val, test_size=0.5, random_state=1)
idx = {'train': train_idx, 'val': val_idx, 'test': test_idx}[a.split]

# Each structure needs a cached graph (processed_SNUMAT/) or a POSCAR file (SNUMAT_POSCAR/)
missing = [pd_data[i] for i in idx if not (os.path.exists(f'./processed_SNUMAT/{pd_data[i]}.chkpt')
                                           or os.path.exists(f'./SNUMAT_POSCAR/{pd_data[i]}.poscar'))]
if missing:
    raise SystemExit(f'{len(missing)} of {len(idx)} {a.split} structures have no cached graph in processed_SNUMAT/ '
                     f'and no POSCAR in SNUMAT_POSCAR/ (e.g. {missing[0]}). Download the latest processed_SNUMAT.zip.')

dataset = CIF_Dataset(args, pd_data=pd_data, np_data=np_data, root_dir='./SNUMAT_POSCAR', radius=8, step=0.2, max_num_nbr=12)
loader = torch_DataLoader(CIF_Lister(idx, dataset, df=pd_data), batch_size=256, shuffle=False)

delta_pred = np.full(len(df), np.nan)
with torch.no_grad():
    for batch in loader:
        batch = batch.to(device)
        pred = net(batch)['feat_out'].view(-1).cpu().numpy() * std + mean
        delta_pred[batch.the_idx.long().cpu().numpy()] = pred

res = df.iloc[idx].rename(columns={'HSE': 'HSE_true', 'gap': 'gap_true'})
res['gap_pred'] = delta_pred[idx]
res['HSE_pred'] = res['GGA'] + res['gap_pred']

def metrics(y, yhat):
    err = yhat - y
    return np.abs(err).mean(), np.sqrt((err ** 2).mean()), 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()

print(f'{a.split} set: n = {len(res)}')
for name, y, yhat in [('Delta (HSE - GGA)', res['gap_true'], res['gap_pred']), ('HSE band gap', res['HSE_true'], res['HSE_pred'])]:
    mae, rmse, r2 = metrics(y.values, yhat.values)
    print(f'  {name:18s} MAE {mae:.4f} eV | RMSE {rmse:.4f} eV | R2 {r2:.4f}')

out = a.out or f'{a.split}_predictions.csv'
res[['ID', 'GGA', 'HSE_true', 'gap_true', 'gap_pred', 'HSE_pred']].to_csv(out, index=False)
print(f'predictions -> {out}')
