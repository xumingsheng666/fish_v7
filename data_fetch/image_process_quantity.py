import os
import torch
import torch.nn as nn
from torchvision import models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

# 设置 CUDA 可见设备
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

class CSRNet(nn.Module):
    def __init__(self, load_weights=False):
        super(CSRNet, self).__init__()
        self.seen = 0
        self.frontend_feat = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        self.frontend = make_layers(self.frontend_feat)
        self.backend = make_layers(self.backend_feat, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        if not load_weights:
            mod = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            self._initialize_weights()
            for frontend_param, mod_param in zip(self.frontend.state_dict().items(), mod.state_dict().items()):
                frontend_param[1].data.copy_(mod_param[1].data)

    def forward(self, x):
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    d_rate = 2 if dilation else 1
    layers = []
    for v in cfg:
        if v == 'M':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)


# 加载模型
model = CSRNet()
model = model.cuda()
checkpoint = torch.load(
    '/mnt/nvme_data/fish_project/small_models/FishQuantity/1CSRNet_1e-6_model_best.pth.tar',
    map_location='cuda' if torch.cuda.is_available() else 'cpu',
    weights_only=True
)
model.load_state_dict(checkpoint['state_dict'])
model.eval()


# 预测函数
def predict_fish_quantity(image_path: str) -> int:
    """
    输入图像路径，返回预测的鱼的数量。
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    try:
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0).cuda()

        with torch.no_grad():
            output = model(image_tensor)

        result = output.detach().cpu().sum().numpy()
        quantity = int(result)
        return quantity
    except Exception as e:
        raise RuntimeError(f"图像处理失败: {str(e)}")


# 示例调用
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python image_process_quantity.py <image_path>")
    else:
        image_path = sys.argv[1]
        quantity = predict_fish_quantity(image_path)
        print(f"预测鱼的数量: {quantity}")