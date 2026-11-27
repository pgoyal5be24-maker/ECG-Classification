from pathlib import Path
import pickle
import numpy as np
import torch
from models import BiGRUECGClassifier, ResNet34_1D
ROOT=Path(__file__).parent
THRESHOLD=.464

def load_models():
    torch.set_num_threads(2)
    b,r=BiGRUECGClassifier(),ResNet34_1D()
    for m,n in [(b,'BiGRU_ECG.pth'),(r,'ResNet34_ECG.pth')]:
        m.load_state_dict(torch.load(ROOT/n,map_location='cpu',weights_only=True));m.eval()
    with open(ROOT/'gbm_model.pkl','rb') as f:g=pickle.load(f)
    return b,r,g

def fusion(g,d,b,r,bp,rp):
    x=np.concatenate([(b-d['bigru_mean'])/d['bigru_scale'],(r-d['resnet_mean'])/d['resnet_scale'],np.array([bp,rp])]).astype(np.float32)[None,:]
    gp=float(g.predict_proba(x)[0,1]);return .1*gp+.9*(bp+rp)/2,gp

@torch.inference_mode()
def predict(models,d,wave,tab):
    b,r,g=models
    wave=np.asarray(wave,dtype=np.float32).squeeze()
    if wave.shape==(2500,12):wave=wave.T
    if wave.shape!=(12,2500) or not np.isfinite(wave).all() or (wave.std(axis=1)<1e-6).sum()>6:raise ValueError('Expected valid 12-lead, 2500-sample EchoNext waveform.')
    tab=np.asarray(tab,dtype=np.float32).reshape(-1)
    if tab.size!=7 or not np.isfinite(tab).all():raise ValueError('Expected seven EchoNext tabular features.')
    tab=(tab-np.array([.53744048,2.5264639e-9,-1.263232e-9,-1.263232e-9,8.9478931e-9,-1.0526933e-10,-1.3367099e-6],dtype=np.float32))/np.array([.49859622,1,1,1,1,.99999994,.99999315],dtype=np.float32)
    x=torch.tensor(wave.copy())[None];t=torch.tensor(tab)[None]
    bl,bf=b(x,t);rl,rf=r(x,t);bp=bl.sigmoid().item();rp=rl.sigmoid().item();score,gp=fusion(g,d,bf.numpy()[0,:len(d['bigru_mean'])],rf.numpy()[0,:len(d['resnet_mean'])],bp,rp)
    return score,bp,rp,gp
