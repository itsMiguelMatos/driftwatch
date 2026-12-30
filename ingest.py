"""Import prediction or label JSONL records into the local journal."""
import argparse,json
from driftwatch import Store

def ingest(store,path,kind):
    added=duplicates=0
    with open(path,encoding="utf-8") as source:
        for i,line in enumerate(source,1):
            if not line.strip():continue
            try:
                row=json.loads(line)
                changed=store.record(**row) if kind=="predictions" else store.label(**row)
                added+=int(changed);duplicates+=int(not changed)
            except (ValueError,TypeError) as exc:
                raise ValueError(f"line {i}: {exc}; earlier valid rows remain committed") from exc
    return added,duplicates

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=["predictions","labels"]);p.add_argument("file");p.add_argument("--db",required=True)
    a=p.parse_args();s=Store(a.db)
    try:
        added,duplicates=ingest(s,a.file,a.kind)
        print(f"Inserted {added}; ignored {duplicates} identical retries")
    finally:s.close()
if __name__=="__main__":main()
