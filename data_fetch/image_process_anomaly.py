import os,sys
# 确保当前目录正确
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f"image_process_anomaly 当前工作目录: {current_dir}")
# 添加小模型路径
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
print(f"image_process_anomaly 父目录: {parent_dir}")
models_path = os.path.join(parent_dir, "small_models/AnomalyCLIP")
sys.path.append(models_path)

import torch
import random
import numpy as np
import os
from PIL import Image
from scipy.ndimage import gaussian_filter
import cv2
import base64

import torchvision.transforms as transforms
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode
import AnomalyCLIP_lib
from AnomalyCLIP_lib.transform import image_transform
from AnomalyCLIP_lib.constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from prompt_ensemble import AnomalyCLIP_PromptLearner, encode_text_with_prompt_ensemble_4_fish

DEFAULT_CHECKPOINT_PATH = None  # 暂时禁用，等待正确的checkpoint文件

def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)

def get_transform(args):
    preprocess = image_transform(args.image_size, is_train=False, mean = OPENAI_DATASET_MEAN, std = OPENAI_DATASET_STD)
    target_transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.CenterCrop(args.image_size),
        transforms.ToTensor()
    ])
    preprocess.transforms[0] = transforms.Resize(size=(args.image_size, args.image_size), interpolation=transforms.InterpolationMode.BICUBIC,
                                                    max_size=None, antialias=None)
    preprocess.transforms[1] = transforms.CenterCrop(size=(args.image_size, args.image_size))
    return preprocess, target_transform

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def encode_image_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def apply_ad_scoremap(image, scoremap, alpha=0.5):
    """将异常分数图应用到原始图像上"""
    np_image = np.asarray(image, dtype=float)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)

def visualizer(path, anomaly_map, img_size):
    """可视化异常检测结果"""
    filename = os.path.basename(path)
    dirname = os.path.dirname(path)
    vis = cv2.cvtColor(cv2.resize(cv2.imread(path), (img_size, img_size)), cv2.COLOR_BGR2RGB)
    mask = normalize(anomaly_map[0])
    vis = apply_ad_scoremap(vis, mask)
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    save_vis = os.path.join(dirname, f'origin_anomaly_map_{filename}')
    cv2.imwrite(save_vis, vis)
    return save_vis

def get_model_args():
    import argparse
    parser = argparse.ArgumentParser("AnomalyCLIP", add_help=False)
    parser.add_argument("--image_path", type=str, default="")
    parser.add_argument("--checkpoint_path", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--features_list", type=int, nargs="+", default=[6, 12, 18, 24])
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--n_ctx", type=int, default=12)
    parser.add_argument("--t_n_ctx", type=int, default=4)
    parser.add_argument("--feature_map_layer", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--sigma", type=int, default=4)
    return parser.parse_args([])

def process_image(image_path):
    args = get_model_args()
    args.image_path = image_path
    setup_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    params = {
        "Prompt_length": args.n_ctx,
        "learnabel_text_embedding_depth": args.depth,
        "learnabel_text_embedding_length": args.t_n_ctx
    }

    langModel, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device)
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=params)
    langModel.eval()
    model.eval()

    preprocess, _ = get_transform(args)
    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), params)
    prompt_learner1 = AnomalyCLIP_PromptLearner(langModel.to("cpu"), params)

    checkpoint = torch.load(args.checkpoint_path)
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner1.load_state_dict(checkpoint["prompt_learner"])
    prompt_learner.to(device)
    prompt_learner1.to(device)
    model.to(device)
    langModel.to(device)
    model.visual.DAPM_replace(DPAM_layer=20)

    prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
    text_features = encode_text_with_prompt_ensemble_4_fish(langModel, ['fish'], device)
    text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    img = Image.open(image_path)
    img = preprocess(img)
    image = img.reshape(1, 3, args.image_size, args.image_size).to(device)

    with torch.no_grad():
        image_features, patch_features = model.encode_image(image, args.features_list, DPAM_layer=20)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        text_features = text_features.reshape(1, 2, 768)
        text_probs = image_features @ text_features.permute(0, 2, 1)
        text_probs = (text_probs / 0.07).softmax(-1)
        text_probs = text_probs[:, 0, 1].item()

        anomaly_map_list = []
        for idx, patch_feature in enumerate(patch_features):
            if idx >= args.feature_map_layer[0]:
                patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features[0])
                similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], args.image_size)
                anomaly_map = (similarity_map[..., 0] + 1 - similarity_map[..., 1]) / 2.0
                anomaly_map_list.append(anomaly_map)

        anomaly_map = torch.stack(anomaly_map_list).sum(dim=0)
        anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma=args.sigma))
                                   for i in anomaly_map.detach().cpu()], dim=0)

        output_path = visualizer(image_path, anomaly_map.detach().cpu().numpy(), args.image_size)
        image_base64 = encode_image_base64(output_path)

        return image_base64, output_path, text_probs
