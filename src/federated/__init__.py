"""PPIS Federated Learning Layer"""
import random, math
from typing import List, Dict, Optional
from src.utils import get_logger, clamp, safe_mean, generate_id, now_ist

logger = get_logger("ppis.federated")

INDIA_STATES = [
    "Andhra Pradesh","Arunachal Pradesh","Assam","Bihar","Chhattisgarh",
    "Goa","Gujarat","Haryana","Himachal Pradesh","Jharkhand","Karnataka",
    "Kerala","Madhya Pradesh","Maharashtra","Manipur","Meghalaya","Mizoram",
    "Nagaland","Odisha","Punjab","Rajasthan","Sikkim","Tamil Nadu",
    "Telangana","Tripura","Uttar Pradesh","Uttarakhand","West Bengal",
]
NODE_META = {
    "Maharashtra":{"d":36,"p":120.0,"q":0.94},"Uttar Pradesh":{"d":75,"p":240.0,"q":0.88},
    "Rajasthan":{"d":33,"p":80.0,"q":0.91},"Tamil Nadu":{"d":38,"p":75.0,"q":0.95},
    "West Bengal":{"d":23,"p":100.0,"q":0.89},"Gujarat":{"d":33,"p":65.0,"q":0.93},
    "Haryana":{"d":22,"p":28.0,"q":0.92},"Madhya Pradesh":{"d":52,"p":85.0,"q":0.87},
    "Karnataka":{"d":31,"p":67.0,"q":0.94},"Bihar":{"d":38,"p":125.0,"q":0.83},
}

def _rw(n=64): return [round(random.gauss(0,0.1),6) for _ in range(n)]
def _clip(g,mx=1.0):
    nm=math.sqrt(sum(x**2 for x in g))+1e-8
    return [round(x*mx/nm,6) for x in g] if nm>mx else g
def _noise(g,s): return [round(x+random.gauss(0,s),6) for x in g]

class DPEngine:
    def __init__(self,eps=0.8,dlt=1e-5):
        self.epsilon=eps; self.delta=dlt
        self.sigma=math.sqrt(2*math.log(1.25/dlt))/eps if eps>0 else 0
        self.used=0.0
    def privatize(self,g): self.used+=self.epsilon*0.01; return _noise(_clip(g),self.sigma)
    def report(self):
        return {"epsilon":self.epsilon,"sigma":round(self.sigma,6),
                "budget_used":round(self.used,4),
                "level":"Strong" if self.epsilon<1 else "Moderate"}

class FederatedClient:
    def __init__(self,state,eps=0.8):
        self.state=state; self.node_id=generate_id("NODE-")
        m=NODE_META.get(state,{"d":10,"p":30.0,"q":0.85})
        self.nd=m["d"]; self.pop=m["p"]; self.dq=m["q"]
        self.dp=DPEngine(eps); self._w=_rw(); self._r=0; self._h=[]
    def train(self,gw):
        self._r+=1; w=list(gw); ns=int(self.nd*365*10)
        for _ in range(5):
            g=_clip([random.gauss(0,0.02*(1/self.dq)) for _ in w])
            w=[wi-0.01*gi for wi,gi in zip(w,g)]
        grads=[u-g for u,g in zip(w,gw)]
        pg=self.dp.privatize(grads)
        la=round(random.uniform(0.05,0.25),4)
        acc=round(clamp(0.80+self.dq*0.12+random.gauss(0,0.02),0,1),4)
        self._h.append({"r":self._r,"loss":la,"acc":acc})
        return {"node_id":self.node_id,"state_name":self.state,"round":self._r,
                "n_samples":ns,"private_gradients":pg,"local_loss":la,
                "local_accuracy":acc,"dp":self.dp.report(),"ts":now_ist().isoformat()}
    def status(self):
        return {"node_id":self.node_id,"state":self.state,"status":"online",
                "n_districts":self.nd,"pop_millions":self.pop,"data_quality":self.dq,
                "rounds_completed":self._r,"latest_accuracy":self._h[-1]["acc"] if self._h else None,
                "dp_epsilon":self.dp.epsilon,"last_sync":now_ist().isoformat()}

class FederatedAggregationServer:
    def __init__(self,min_c=5,frac=0.8):
        self.min_c=min_c; self.frac=frac; self._gw=_rw()
        self._round=0; self._hist=[]; self._clients={}
    def register(self,c): self._clients[c.state]=c
    def _fedavg(self,ups):
        tot=sum(u["n_samples"] for u in ups); n=len(self._gw); agg=[0.0]*n
        for u in ups:
            w=u["n_samples"]/tot; gs=u["private_gradients"]
            for i in range(min(n,len(gs))): agg[i]+=w*gs[i]
        return [round(w+a,6) for w,a in zip(self._gw,agg)]
    def run_round(self):
        self._round+=1; av=list(self._clients.values())
        sel=random.sample(av,min(max(self.min_c,int(len(av)*self.frac)),len(av)))
        ups=[c.train(self._gw) for c in sel]
        if not ups: return {"error":"no updates"}
        self._gw=self._fedavg(ups)
        al=round(safe_mean([u["local_loss"] for u in ups]),4)
        aa=round(safe_mean([u["local_accuracy"] for u in ups]),4)
        r={"round":self._round,"n_clients":len(sel),"clients":[u["state_name"] for u in ups],
           "avg_loss":al,"global_accuracy":aa,"timestamp":now_ist().isoformat()}
        self._hist.append(r); return r
    def run_n_rounds(self,n=10): return [self.run_round() for _ in range(n)]
    def network_status(self):
        ns=[c.status() for c in self._clients.values()]
        accs=[s["latest_accuracy"] for s in ns if s["latest_accuracy"]]
        return {"server_round":self._round,"total_nodes":len(self._clients),
                "global_accuracy":round(safe_mean(accs),4) if accs else None,
                "total_districts":sum(c.nd for c in self._clients.values()),
                "privacy_epsilon":0.8,"nodes":ns,
                "training_history":self._hist[-10:],"timestamp":now_ist().isoformat()}

_srv=FederatedAggregationServer()
for _s in INDIA_STATES: _srv.register(FederatedClient(_s))
logger.info(f"Federated network: {len(INDIA_STATES)} nodes")

def get_fed_server(): return _srv

# ── Compatibility aliases so tests + old API code find these names ─────────
DifferentialPrivacyMechanism = DPEngine
FederatedAggregationServer_v2 = FederatedAggregationServer

def get_federated_server():
    """Alias used by API layer — returns singleton server."""
    return _srv
