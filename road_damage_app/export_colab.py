# Run in a Colab cell after mounting Drive. No retraining required.
from pathlib import Path
import json, shutil, torch, torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from google.colab import files
source=Path('/content/drive/MyDrive/RDD2022_Results/ResNet50_best.pth')
assert source.is_file(), f'Missing checkpoint: {source}'
output=Path('/content/road_model_export'); output.mkdir(exist_ok=True)
from torchvision.models import resnet50
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
from torchvision.models.detection import FasterRCNN
model=FasterRCNN(_resnet_fpn_extractor(resnet50(weights=None,norm_layer=FrozenBatchNorm2d),3),num_classes=5,min_size=640,max_size=1024)
for layer in model.modules():
    if isinstance(layer,FrozenBatchNorm2d): layer.eps=0.0
checkpoint=torch.load(source,map_location='cpu',weights_only=True)
model.load_state_dict(checkpoint['state_dict']); model.eval()
shutil.copy2(source,output/source.name)
config=dict(num_classes=5,min_size=640,max_size=1024,image_mean=model.transform.image_mean,image_std=model.transform.image_std,threshold=0.5,torch_version=torch.__version__,torchvision_version=torchvision.__version__)
(output/'config.json').write_text(json.dumps(config,indent=2))
(output/'classes.json').write_text(json.dumps({1:'Longitudinal Crack',2:'Transverse Crack',3:'Alligator Crack',4:'Pothole'},indent=2))
files.download(shutil.make_archive('/content/road_model_export','zip',output))
