"""YuE2 は使わず、残っている楽譜の並び（直前の文字から次を選ぶ）を代役にして、本物の section_keys.write を動かす"""
import sys,json,glob,collections,re,types,time,os
R='/Users/ootakeisuke/Downloads/music-generator/'
sys.path[:0]=[os.environ.get('W',R+'worker'),R+'app']
import torch, section_keys as sk
from yue2.tokenization_yue2 import YuE2TextTokenizer
from yue2.protocol import Sampling, ABC_END
torch.set_num_threads(1)
import yue2.sampling as ys
def dist(lg,sp,h,step,phase):   # ys.distribution と同じ計算（上位だけを並べる）
    s=lg.float().clone(); s[...,151643:]=-torch.inf; s[...,ABC_END]=lg[...,ABC_END]
    for t,c in collections.Counter(h[-sp.penalty_window:]).items(): s[0,t]*=sp.repetition_penalty**c if s[0,t]<0 else sp.repetition_penalty**-c
    s/=sp.temperature; v,i=s.topk(sp.top_k); pr=v.softmax(-1); v=v.masked_fill(pr.cumsum(-1)-pr>sp.top_p,-torch.inf)
    return torch.full_like(s,-torch.inf).scatter(-1,i,v)
ys.distribution=dist
tok=YuE2TextTokenizer(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--m-a-p--YuE2-3B/snapshots/*/qwen.tiktoken'))[0])
job=json.load(open(R+'app/_logs/'+os.environ.get('JOB','20270101-021242')+'_修正.job.json')); song=job['song']
lyr=next(o for o in job['ops'] if o['type']=='lyrics')['lyrics']
abcs=set()
def walk(o):
    if isinstance(o,dict):
        for k,v in o.items():
            if k=='abc' and isinstance(v,str) and '% verse' in v: abcs.add(v)
            else: walk(v)
    elif isinstance(o,list):
        for v in o: walk(v)
for f in glob.glob(R+'app/_logs/*_tries/*.json')+glob.glob(R+'app/_logs/*.job.json')+glob.glob(R+'app/_logs/*.result.json'):
    try: walk(json.load(open(f)))
    except Exception: pass
print('楽譜',len(abcs),flush=True)
# 使う文字だけの小さな語彙にする（本物は 15 万個で、1 曲に何分もかかる）
import yue2.protocol as yp
V=3000; END=V-1; big=tok; ID={}; BACK=[]
class Tok:
    def encode(self,t):
        out=[]
        for x in big.encode(t):
            if x not in ID: ID[x]=len(BACK); BACK.append(x)
            out.append(ID[x])
        return out
    def decode(self,ids): return big.decode([BACK[i] for i in ids if 0<=i<len(BACK)])
tok=Tok(); yp.ABC_END=END; yp.token_prefixes=lambda req,t,abc_ids=None:[]
def dist(lg,sp,h,step,phase):   # yue2.sampling.distribution と同じ計算（語彙だけ小さい）
    s=lg.float().clone()
    for t,c in collections.Counter(h[-sp.penalty_window:]).items(): s[0,t]*=sp.repetition_penalty**c if s[0,t]<0 else sp.repetition_penalty**-c
    s/=sp.temperature; v,i=s.topk(sp.top_k); pr=v.softmax(-1); v=v.masked_fill(pr.cumsum(-1)-pr>sp.top_p,-torch.inf)
    return torch.full_like(s,-torch.inf).scatter(-1,i,v)
ys.distribution=dist
NOTE=re.compile(r'"[^"]*"|(Z)(\d*)|[_^=]*[A-Ga-gz][,\']*(\d*)')
def state(t):
    """楽譜の終わりの場所: (区切り, 声, その区切りの小節の数, 行の小節の数, 小節の中の位置, 行の終わりの文字)"""
    i=t.rfind('\n% '); part=t[i+1:]; name=part[2:part.find('\n')] if '\n' in part else ''
    ls=part.split('\n'); cur=ls[-1]; voice='-'; bars=0; prev='-'
    for l in ls[1:-1]:
        if l.startswith('V: '): voice=l[3:]; prev='V'+voice
        else:
            prev='L'+voice
            if voice=='Vocal': bars+=l.count('|')
    if not cur or cur[0] in 'V%K': return (name,prev,bars,cur,0,0)
    seg=cur.rsplit('|',1)[-1]; u=0
    for m in NOTE.finditer(seg):
        if not m.group(0).startswith('"'): u+=int(m.group(3) or 1) if not m.group(1) else 0
    return (name,prev,cur.count('|'),u,seg[-3:] if seg else '',cur.count('"')%2)   # 最後: コード名を書いている途中か
T=[collections.defaultdict(collections.Counter) for _ in range(5)]
def keys(t):
    st=(re.search(r'(?m)^K:(.*)',t).group(1),)+state(t); line=t[t.rfind('\n')+1:]   # キーが違う曲の癖を混ぜない
    return [(st,line[-24:]),(st,),(st[:1]+st[2:],),(st[0],st[2],st[3],st[4],st[6]),(st[2],st[3],st[6])]
for a in sorted(abcs):
    ids=tok.encode(a)+[END]; t=''
    for x in ids:
        if '% ' in t:
            for n,k in enumerate(keys(t)): T[n][k][x]+=1
        t+=tok.decode([x]) if x!=END else ''
def logits(h):
    p=collections.Counter(); w=1.
    for n,k in enumerate(keys(tok.decode(h))):
        c=T[n].get(k)
        if c:
            z=sum(c.values()); lam=z/(z+(2. if n else 6.)) if n<4 else 1.
            for q,v in c.items(): p[q]+=w*lam*v/z
            w*=1-lam
    o=torch.full((V,),-30.)
    if p: k=torch.tensor(list(p)); o[k]=torch.tensor([p[int(x)] for x in k]).log()
    return o
class M:
    config=types.SimpleNamespace(num_hidden_layers=1,num_key_value_heads=1,head_dim=1)
    def parameters(self): return iter([torch.zeros(1)])
    def __call__(self,ids,past_key_values=None,**k):
        c=past_key_values
        if not hasattr(c,'H'): c.H=[[] for _ in ids]
        for h,r in zip(c.H,ids.tolist()): h.extend(r)
        return types.SimpleNamespace(logits=torch.stack([logits(h) for h in c.H])[:,None])
def read_once(model,cfg,pre,B,room,dt,dev):   # 代役の記憶は書いた番号の並び
    c=types.SimpleNamespace(H=[list(pre) for _ in range(B)]); return torch.stack([logits(pre)]*B),c
sk.read_once=read_once
pipe=types.SimpleNamespace(tokenizer=tok,_load_model=lambda:M(),generation_config=types.SimpleNamespace(abc=Sampling(.7,.9,30,1.005,100,32,4096)))
req=types.SimpleNamespace(cot='full',abc=None,text=lambda:'x')
rng=json.load(open(os.environ['RNG'])) if os.environ.get('RNG') else song['range_target']; T0=time.time(); key='Fm'
head=re.sub(r'(?m)^K:.*','K:Fm',song['abc'].split('% intro')[0]); tally=collections.Counter()
# 使い方: sim_score.py 始めの乱数 終わりの乱数 印（r 高さ・k キー・s 早口・v Aメロまで） 同時に書かせる数 回数
HEADS=[h for h in (a[:a.index('% verse\n')] for a in sorted(abcs) if re.search(r'^K:Fm$',a,re.M) and '% intro' in a and 'Q:1/4=125' in a) if '% pre' not in h and '% chorus' not in h]; HEADS=sorted(set(HEADS)); print('イントロ',len(HEADS))
a0,a1,mode,rows,rounds=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5])
class Stop(Exception): pass
for seed in range(a0,a1):
    L=[]
    def lg(*m):
        L.append(m)
        if 'p' in mode: print('  ',seed,round(time.time()-T0),str(m[1:])[:260],flush=True)
        if 'v' in mode and isinstance(m[1],dict) and m[1].get('区切り')=='verse' and m[1]['結果']: raise Stop()
    try:
      text,_=sk.write(pipe,req,HEADS[seed%len(HEADS)],sk.same_key_plan('F','minor') if 'k' in mode else {},key,lyr,seed,rng=rng if 'r' in mode else None,speed={'verse':'fast'} if 's' in mode else None,rows=rows,rounds=rounds,first='verse',log=lg); r='最後まで合格'
      if os.environ.get('SAVE'): open(f"{os.environ['SAVE']}/{seed}.abc",'w').write(text)
    except Stop: r='Aメロ合格'
    except sk.KeyScoreMismatch as e: r='失敗: '+str(e)
    tally[r[:24]]+=1
    v=[m[1] for m in L if isinstance(m[1],dict) and '書かせた数' in m[1]]
    print(seed,round(time.time()-T0),r[:140],[(q['区切り'],q['書かせた数'],{k[:14]:n for k,n in q['外れた理由'].items()}) for q in v if q['外れた理由']][-3:],flush=True)
print(dict(tally))
