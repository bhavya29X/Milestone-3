"""Compare app JSON predictions with notebook reference JSON. Run after installing Flask."""
import argparse,io,json
from pathlib import Path
from app import app
p=argparse.ArgumentParser(); p.add_argument('reference'); p.add_argument('images',nargs=3); a=p.parse_args()
reference=json.loads(Path(a.reference).read_text()); client=app.test_client(); results=[]
for name in a.images:
    path=Path(name)
    response=client.post('/api/predict',data={'image':(io.BytesIO(path.read_bytes()),path.name)})
    if response.status_code!=200: raise RuntimeError(response.get_data(as_text=True))
    actual=response.get_json(); expected=reference[path.name]; rows=actual['detections']
    same=len(rows)==len(expected) and all(x['label']==y['label'] and round(x['score'],3)==round(y['score'],3) and all(abs(u-v)<=1 for u,v in zip(x['box'],y['box'])) for x,y in zip(rows,expected))
    results.append({'image':path.name,'pass':same,'reference':expected,'application':actual})
Path('evidence').mkdir(exist_ok=True); Path('evidence/parity.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
