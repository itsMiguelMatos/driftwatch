"""Model observability: immutable predictions, event-time cohorts and delayed labels."""
from __future__ import annotations
import argparse, json, math, random, sqlite3
from pathlib import Path
from bisect import bisect_right

def sigmoid(z):
    return 1/(1+math.exp(-max(-700,min(700,z))))

def train(rows, epochs=150, lr=.15):
    """Full-batch logistic regression on standardized numeric features."""
    if not rows or epochs<1 or not 0<lr<=1: raise ValueError("invalid training configuration")
    names=sorted(rows[0][0])
    if not names: raise ValueError("no features")
    if any(set(x)!=set(names) or y not in (0,1) or not all(math.isfinite(v) for v in x.values()) for x,y in rows):
        raise ValueError("inconsistent training rows")
    means={k:sum(x[k] for x,_ in rows)/len(rows) for k in names}
    scale={k:max(1e-9,math.sqrt(sum((x[k]-means[k])**2 for x,_ in rows)/len(rows))) for k in names}
    w=[0.]*(len(names)+1)
    normalized=[([1.]+[(x[k]-means[k])/scale[k] for k in names],y) for x,y in rows]
    for _ in range(epochs):
        g=[0.]*len(w)
        for x,y in normalized:
            e=sigmoid(sum(a*b for a,b in zip(x,w)))-y
            for i,v in enumerate(x):g[i]+=e*v
        w=[a-lr*b/len(rows) for a,b in zip(w,g)]
    return dict(names=names,mean=means,scale=scale,weights=w)

def predict(model,features):
    if set(features)!=set(model["names"]) or not all(math.isfinite(v) for v in features.values()):
        raise ValueError("feature schema mismatch or nonfinite value")
    values=[1.]+[(features[k]-model["mean"][k])/model["scale"][k] for k in model["names"]]
    return sigmoid(sum(a*b for a,b in zip(values,model["weights"])))

class Store:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY, ts INTEGER NOT NULL,
            model TEXT NOT NULL, score REAL NOT NULL CHECK(score BETWEEN 0 AND 1), features TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS cohort ON predictions(model,ts);
        CREATE TABLE IF NOT EXISTS labels(id TEXT PRIMARY KEY REFERENCES predictions(id),
            ts INTEGER NOT NULL, outcome INTEGER NOT NULL CHECK(outcome IN (0,1)));
        """)
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self, exc_type, exc, tb):self.close()
    def record(self,id,ts,model,score,features):
        if not isinstance(id,str) or not id or not isinstance(model,str) or not model or type(ts) is not int or type(score) not in (int,float) or not 0<=score<=1 or not isinstance(features,dict) or not features or not all(isinstance(k,str) and k and type(v) in (int,float) and math.isfinite(v) for k,v in features.items()):
            raise ValueError("invalid prediction")
        row=(id,ts,model,score,json.dumps(features,sort_keys=True,allow_nan=False))
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            existing=self.db.execute("SELECT * FROM predictions WHERE id=?",(id,)).fetchone()
            if existing is not None:
                if existing!=row:raise ValueError("conflicting prediction id")
                return False
            self.db.execute("INSERT INTO predictions VALUES(?,?,?,?,?)",row)
        return True
    def label(self,id,ts,outcome):
        if not isinstance(id,str) or not id or type(ts) is not int or type(outcome) is not int or outcome not in (0,1):raise ValueError("invalid label")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            pred=self.db.execute("SELECT ts FROM predictions WHERE id=?",(id,)).fetchone()
            if not pred or ts<pred[0]:raise ValueError("label precedes prediction or prediction missing")
            row=(id,ts,outcome)
            existing=self.db.execute("SELECT * FROM labels WHERE id=?",(id,)).fetchone()
            if existing is not None:
                if existing!=row:raise ValueError("conflicting label")
                return False
            self.db.execute("INSERT INTO labels VALUES(?,?,?)",row)
        return True
    def cohort(self,model,start,end,as_of):
        if not start<end<=as_of:raise ValueError("invalid cohort cutoff")
        return [dict(id=id,score=score,features=json.loads(features),label=label) for id,score,features,label in self.db.execute(
            """SELECT p.id,p.score,p.features,l.outcome FROM predictions p LEFT JOIN labels l
            ON p.id=l.id AND l.ts<=? WHERE p.model=? AND p.ts>=? AND p.ts<? ORDER BY p.id""",(as_of,model,start,end))]

def bins(reference,count=10):
    v=sorted(reference)
    return sorted(set(v[min(len(v)-1,i*len(v)//count)] for i in range(1,count)))

def distribution(values,edges):
    counts=[.5]*(len(edges)+1)
    for x in values:counts[bisect_right(edges,x)]+=1
    total=sum(counts)
    return [x/total for x in counts]

def divergence(reference,current):
    edges=bins(reference)
    p,q=distribution(reference,edges),distribution(current,edges)
    m=[(a+b)/2 for a,b in zip(p,q)]
    return .5*sum(a*math.log2(a/c)+b*math.log2(b/c) for a,b,c in zip(p,q,m))

def metrics(rows):
    labeled=[r for r in rows if r["label"] is not None]
    return dict(predictions=len(rows), labels=len(labeled), coverage=len(labeled)/len(rows) if rows else 0.0,
                accuracy=sum((r["score"]>=.5)==r["label"] for r in labeled)/len(labeled) if labeled else None,
                brier=sum((r["score"]-r["label"])**2 for r in labeled)/len(labeled) if labeled else None)

def compare(reference,current,min_samples=100,threshold=.08):
    if not reference or not current:raise ValueError("empty cohort")
    if type(min_samples) is not int or min_samples<1 or not 0<=threshold<=1:
        raise ValueError("invalid drift policy")
    names=set(reference[0]["features"])
    if any(set(r["features"])!=names for r in reference+current):raise ValueError("incompatible feature schemas")
    changes={k:divergence([r["features"][k] for r in reference],[r["features"][k] for r in current]) for k in sorted(names)}
    if "prediction_score" in changes:
        raise ValueError("prediction_score is a reserved feature name")
    changes["prediction_score"]=divergence([r["score"] for r in reference],[r["score"] for r in current])
    sufficient=min(len(reference),len(current))>=min_samples
    return dict(reference=metrics(reference),current=metrics(current),js_divergence=changes,
                threshold=threshold,minimum_samples=min_samples,
                drift_alerts=[k for k,v in changes.items() if sufficient and v>=threshold],
                status="evaluated" if sufficient else "insufficient samples")

def demo(path):
    rng=random.Random(29)
    def sample(shift=0,concept=False):
        x={"utilization":rng.gauss(shift,1),"tenure":rng.gauss(0,1)}
        prob=sigmoid(((-2 if concept else 2)*x["utilization"])+.7*x["tenure"])
        return x,int(rng.random()<prob)
    model=train([sample() for _ in range(1200)])
    store=Store(path)
    try:
        for cohort,offset in [("reference",0),("production",1000)]:
            for i in range(500):
                x,y=sample(1.7 if offset else 0, bool(offset))
                id=f"{cohort}-{i}"
                store.record(id,offset+i,"demo-v1",predict(model,x),x)
                store.label(id,offset+i+(1700 if offset and i%3==0 else 20),y)
        return compare(store.cohort("demo-v1",0,500,1600),store.cohort("demo-v1",1000,1500,1600))
    finally:store.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo",action="store_true")
    p.add_argument("--db",default="driftwatch.sqlite")
    p.add_argument("--output",default="report.json")
    p.add_argument("--model");p.add_argument("--reference",nargs=2,type=int);p.add_argument("--current",nargs=2,type=int);p.add_argument("--as-of",type=int)
    a=p.parse_args()
    if a.demo:r=demo(a.db)
    else:
        if not all([a.model,a.reference,a.current,a.as_of is not None]):p.error("provide model, reference/current windows and as-of timestamp, or --demo")
        store=Store(a.db)
        try:r=compare(store.cohort(a.model,*a.reference,a.as_of),store.cohort(a.model,*a.current,a.as_of))
        finally:store.close()
    Path(a.output).write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
    from report import render
    render(r,Path(a.output).with_suffix(".html"))
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
