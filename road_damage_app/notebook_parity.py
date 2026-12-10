# Run as a new Colab cell after the original create_model definition and Drive mount.
# Upload exactly three images used for the local parity.py check.
import json,torch
from pathlib import Path
from PIL import Image
from torchvision.transforms.functional import to_tensor
from google.colab import files
model=create_model('ResNet50').cpu()
checkpoint=torch.load('/content/drive/MyDrive/RDD2022_Results/ResNet50_best.pth',map_location='cpu',weights_only=True)
model.load_state_dict(checkpoint['state_dict'],strict=True); model.eval()
uploaded=files.upload(); assert len(uploaded)==3
reference={}
with torch.inference_mode():
    for name in uploaded:
        image=Image.open(name).convert('RGB'); out=model([to_tensor(image)])[0]
        reference[Path(name).name]=[{'label':int(l),'score':float(s),'box':b.tolist()} for b,l,s in zip(out['boxes'],out['labels'],out['scores']) if float(s)>=0.5]
Path('reference.json').write_text(json.dumps(reference,indent=2)); files.download('reference.json')
