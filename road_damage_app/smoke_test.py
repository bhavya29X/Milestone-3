"""Synthetic smoke test only: not a real road image or parity evidence."""
import io,json,platform
from pathlib import Path
import torch,torchvision
from PIL import Image
from app import app

def main():
    torch.set_num_threads(2)
    client=app.test_client()
    img=io.BytesIO(); Image.new('RGB',(640,480),'gray').save(img,format='PNG')
    payload=img.getvalue()
    home=client.get('/')
    invalid=client.post('/api/predict',data={'image':(io.BytesIO(b'not an image'),'invalid.txt')})
    valid=client.post('/api/predict',data={'image':(io.BytesIO(payload),'synthetic.png')})
    result=client.post('/',data={'image':(io.BytesIO(payload),'synthetic.png')})
    evidence={'environment':platform.platform(),'torch':torch.__version__,'torchvision':torchvision.__version__,'threads':torch.get_num_threads(),'home_http':home.status_code,'invalid_http':invalid.status_code,'invalid_response':invalid.get_json(),'synthetic_api_http':valid.status_code,'synthetic_api_result':valid.get_json(),'synthetic_web_http':result.status_code}
    out=Path(__file__).resolve().parent/'evidence'; out.mkdir(exist_ok=True)
    (out/'smoke_test.json').write_text(json.dumps(evidence,indent=2)); print(json.dumps(evidence,indent=2))
    assert home.status_code==200 and invalid.status_code==400 and valid.status_code==200 and result.status_code==200
if __name__=='__main__': main()
