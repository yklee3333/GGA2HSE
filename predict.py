import argparse, os, tempfile
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from Mat2Spec.data import CIF_Dataset, CIF_Lister, DATA_normalizer, torch_DataLoader
from Mat2Spec.Mat2SpecdeepW import Mat2Spec
from Mat2Spec.utils import set_device

p = argparse.ArgumentParser()
p.add_argument('--csv', default='nonmetal_bandgap_data.csv')   # ID, GGA 열
p.add_argument('--poscar-dir', default='nonmetaldatabase')     # <ID>.poscar, atom_init.json
p.add_argument('--ckpt', default='TRAINED/model_Mat2Spec_TRIAL_repeat_re___trainsize0.5.chkpt')
p.add_argument('--out', default='nonmetal_prediction_fromold.csv')
p.add_argument('--workers', default=8, type=int)    # POSCAR→그래프 변환을 동시에 돌릴 CPU 프로세스 수
p.add_argument('--batch-size', default=256, type=int)
a = p.parse_args()

# GPU가 보이면 cuda:0 사용 (GPU 번호는 CUDA_VISIBLE_DEVICES로 지정)
device = set_device()
if device.type == 'cuda':
    print('device:', torch.cuda.get_device_name(0))
else:
    print('경고: GPU를 찾지 못해 CPU로 실행합니다. GPU 노드에서 실행 중인지 nvidia-smi로 확인하세요.')

# 학습 때와 같은 normalizer (train.py 77줄)
norm = DATA_normalizer(np.array(pd.read_csv('PANDAS.csv')[['GGA', 'HSE', 'gap']])[2])
mean, std = norm.mean.numpy(), norm.std.numpy()

# 모델: 체크포인트에 저장된 설정 그대로, 샘플링 없이(train=False)
ck = torch.load(a.ckpt, map_location='cpu')
args = ck['args']
args.train = False
net = Mat2Spec(args, None).to(device)
net.load_state_dict(ck['model'])
net.eval()

# 데이터: 라벨은 예측에 쓰이지 않으므로 0으로 채움
df = pd.read_csv(a.csv)
dataset = CIF_Dataset(args, pd_data=df['ID'], np_data=np.zeros((len(df), 3)),
                      root_dir=os.path.abspath(a.poscar_dir), radius=8, step=0.2, max_num_nbr=12)
loader = torch_DataLoader(CIF_Lister(list(range(len(df))), dataset), batch_size=a.batch_size,
                          shuffle=False, num_workers=a.workers)

# data.py가 ./processed_SNUMAT에 캐시를 쓰므로, 기존 캐시를 건드리지 않게 임시 폴더에서 실행
out, home = os.path.abspath(a.out), os.getcwd()
delta = np.zeros(len(df))
with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
    os.chdir(tmp)
    os.makedirs('processed_SNUMAT')   # 여러 worker가 동시에 폴더를 만들다 충돌하지 않도록 미리 생성
    for batch in tqdm(loader, ascii=True):
        batch = batch.to(device)
        pred = net(batch)['feat_out'].view(-1).cpu().numpy() * std + mean
        delta[batch.the_idx.long().cpu().numpy()] = pred
    os.chdir(home)

# gap = 예측 Δ(HSE−GGA), pred = GGA + Δ (기존 nonmetal_result.csv와 같은 열)
pd.DataFrame({'ID': df['ID'], 'GGA': df['GGA'], 'gap': delta, 'pred': df['GGA'] + delta}).to_csv(out, index=False)
print(f'{len(df)} predictions -> {out}')
