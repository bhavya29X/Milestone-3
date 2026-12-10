import json,time
from pathlib import Path
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models import resnet50
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection import FasterRCNN
from PIL import ImageDraw
BASE=Path(__file__).resolve().parent
class Detector:
    def __init__(self):
        self.config=json.loads((BASE/'config.json').read_text())
        self.labels=json.loads((BASE/'classes.json').read_text())
        c=self.config
        self.model=FasterRCNN(_resnet_fpn_extractor(resnet50(weights=None,norm_layer=FrozenBatchNorm2d),3),num_classes=c['num_classes'],min_size=c['min_size'],max_size=c['max_size'],image_mean=c['image_mean'],image_std=c['image_std'])
        ck=torch.load(BASE/'ResNet50_best.pth',map_location='cpu',weights_only=True)
        self.model.load_state_dict(ck['state_dict'], strict=True)
        for layer in self.model.modules():
            if isinstance(layer, FrozenBatchNorm2d): layer.eps=0.0
        self.model.eval()
    @torch.inference_mode()
    def predict(self,image):
        start=time.perf_counter()
        out=self.model([to_tensor(image.convert('RGB'))])[0]
        elapsed=time.perf_counter()-start
        rows=[dict(label=int(l),name=self.labels[str(int(l))],score=float(s),box=b.tolist()) for b,l,s in zip(out['boxes'],out['labels'],out['scores']) if float(s)>=self.config['threshold']]
        return rows,elapsed

def annotate(image,rows):
    image=image.copy(); draw=ImageDraw.Draw(image)
    colors=['#ef4444','#2563eb','#d97706','#16a34a']
    for r in rows:
        x,y,x2,y2=r['box']; color=colors[r['label']-1]
        draw.rectangle((x,y,x2,y2),outline=color,width=max(2,image.width//250))
        text=f"{r['name']} {r['score']:.1%}"
        bounds=draw.textbbox((x,y),text); draw.rectangle(bounds,fill=color); draw.text((x,y),text,fill='white')
    return image
