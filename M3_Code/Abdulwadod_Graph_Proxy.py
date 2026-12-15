"""NOTE: This is a neighbor-attention proxy, NOT a faithful reproduction of the published SOA graph model.
"""
import argparse, json, os, random, time, zipfile
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix

def load(path, rows):
    cols = ['TransactionID','TransactionDT','TransactionAmt','isFraud','ProductCD','card1','card2','card3','card4','card5','card6','addr1','addr2','dist1','C1','C2','D1','D2','V1','V2','V3','P_emaildomain','R_emaildomain']
    with zipfile.ZipFile(path) as archive:
        with archive.open('train_transaction.csv') as f:
            df = pd.read_csv(f, usecols=lambda c: c in cols, nrows=rows, low_memory=False)
    return df.sort_values('TransactionDT').reset_index(drop=True)

class NeighborAttention(nn.Module):
 """Attention across a row and its recent approximate-card neighbors; not a paper replication."""
 def __init__(self,d):
  super().__init__();self.project=nn.Linear(d,32);self.att=nn.Linear(64,1);self.out=nn.Linear(32,1)
 def forward(self,x):
  h=torch.relu(self.project(x));q=h[:,-1:,:].expand_as(h);w=torch.softmax(self.att(torch.cat([q,h],-1)),dim=1);return self.out((h*w).sum(1)).flatten()

def prepare(df):
 df=df.sort_values('TransactionDT').reset_index(drop=True);n=len(df);a=int(.7*n);b=int(.85*n)
 keys=df[['card1','card2','card3','card4','card5','card6','addr1']].fillna('__NA__').astype(str).agg('|'.join,axis=1).to_numpy()
 raw=df.drop(columns=['TransactionID','TransactionDT','isFraud']);num=raw.select_dtypes(include='number').copy()
 for col in num:
  med=num[col].iloc[:a].median();num[col]=num[col].fillna(float(med) if pd.notna(med) else 0)
 for col in ['ProductCD','card4','card6','P_emaildomain']:
  if col in raw:
   vals=raw[col].fillna('__NA__').astype(str);known=set(vals.iloc[:a].value_counts().head(30).index);num[col+'_code']=pd.Categorical(vals.where(vals.isin(known),'__OTHER__'),categories=sorted(known|{'__OTHER__'})).codes
 scaler=StandardScaler();X=num.to_numpy(np.float32);X[:a]=scaler.fit_transform(X[:a]);X[a:]=scaler.transform(X[a:]);X=np.nan_to_num(np.clip(X,-8,8));y=df.isFraud.to_numpy(np.float32)
 vocab={v:i+1 for i,v in enumerate(pd.Series(keys[:a]).value_counts().head(10000).index)};cards=np.array([vocab.get(v,0) for v in keys],np.int64)
 # History strictly within each split; no future transactions are included.
 W=np.zeros((n,6,X.shape[1]),np.float32)
 for lo,hi in [(0,a),(a,b),(b,n)]:
  histories={}
  for i in range(lo,hi):
   h=histories.get(keys[i],[]);inds=(h+[i])[-6:];W[i,-len(inds):]=X[inds];histories[keys[i]]=inds
 return X,W,cards,y,(a,b)

def focal(logit,y):
 b=nn.functional.binary_cross_entropy_with_logits(logit,y,reduction='none');p=torch.exp(-b);return ((1-p)**2*b).mean()

def score(model,x,c=None,ae=False):
 model.eval();out=[]
 with torch.no_grad():
  for s in range(0,len(x),512):
   z=torch.from_numpy(x[s:s+512]);p=model(z,torch.from_numpy(c[s:s+512])) if c is not None else model(z)
   out.append(((p-z)**2).mean(1).numpy() if ae else torch.sigmoid(p).numpy())
 return np.concatenate(out)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', required=True, help='Path to original IEEE-CIS dataset ZIP')
    parser.add_argument('--rows', type=int, default=12000, help='Number of chronological transactions; use 590540 for all')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--out', default='results_neighbor_attention')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(2)
    df = load(args.zip, args.rows)
    X, W, c, y, (a,b) = prepare(df)
    name = 'Neighbor_Attention'
    model = NeighborAttention(X.shape[1])
    features = W
    ae = False
    if ae:
        optg = torch.optim.Adam(list(model.encoder.parameters())+list(model.decoder.parameters()), lr=.001)
        optd = torch.optim.Adam(model.discriminator.parameters(), lr=.001)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=.001)
    loader = DataLoader(TensorDataset(torch.from_numpy(features[:a]),torch.from_numpy(c[:a]),torch.from_numpy(y[:a])), batch_size=256, shuffle=True)
    losses=[]
    start=time.perf_counter()
    for epoch in range(args.epochs):
        model.train(); batchloss=[]
        for xb,cb,yb in loader:
            if ae:
                xb=xb[yb==0]
                if len(xb)==0: continue
                z=model.encoder(xb); real=torch.randn_like(z)
                optd.zero_grad()
                dl=nn.functional.binary_cross_entropy_with_logits(model.discriminator(real),torch.ones((len(z),1)))+nn.functional.binary_cross_entropy_with_logits(model.discriminator(z.detach()),torch.zeros((len(z),1)))
                dl.backward(); optd.step()
                optg.zero_grad(); z=model.encoder(xb); rec=model.decoder(z)
                loss=((rec-xb)**2).mean()+.01*nn.functional.binary_cross_entropy_with_logits(model.discriminator(z),torch.ones((len(z),1)))
                loss.backward();optg.step()
            else:
                opt.zero_grad()
                logits = model(xb,cb) if name=='ANN_Embeddings' else model(xb)
                loss=focal(logits,yb)
                loss.backward();opt.step()
            batchloss.append(float(loss.detach()))
        losses.append(float(np.mean(batchloss)))
        print(f'Epoch {epoch+1}/{args.epochs} loss={losses[-1]:.6f}',flush=True)
    training_seconds=time.perf_counter()-start
    val=score(model,features[a:b],c[a:b] if name=='ANN_Embeddings' else None,ae)
    test=score(model,features[b:],c[b:] if name=='ANN_Embeddings' else None,ae)
    thresholds=np.unique(np.quantile(val,np.linspace(.5,.999,80)))
    threshold=max(thresholds,key=lambda q:f1_score(y[a:b],val>=q,zero_division=0))
    pred=test>=threshold
    p,r,_=precision_recall_curve(y[b:],test)
    result={'model':name,'rows':len(y),'split':[a,b-a,len(y)-b],'test_fraud_count':int(y[b:].sum()),'epochs':args.epochs,'auprc':float(average_precision_score(y[b:],test)),'precision':float(precision_score(y[b:],pred,zero_division=0)),'recall':float(recall_score(y[b:],pred,zero_division=0)),'f1':float(f1_score(y[b:],pred,zero_division=0)),'confusion_matrix':confusion_matrix(y[b:],pred).tolist(),'threshold':float(threshold),'parameters':sum(v.numel() for v in model.parameters()),'training_seconds':round(training_seconds,2),'losses':losses}
    with open(os.path.join(args.out,'results.json'),'w') as f:json.dump(result,f,indent=2)
    np.savez_compressed(os.path.join(args.out,'test_predictions.npz'),labels=y[b:],scores=test,precision=p,recall=r)
    torch.save(model.state_dict(),os.path.join(args.out,'model.pt'))
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    main()
