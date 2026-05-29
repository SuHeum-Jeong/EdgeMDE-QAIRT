import cv2
from pathlib import Path
from torchvision.transforms import Compose
import sys

# Depth Anything V2 라이브러리 경로 추가
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT / "external" / "Depth-Anything-V2"
sys.path.append(str(REPO_ROOT))

# util.transform 임포트를 위해 추가 경로 설정이 필요할 수 있음
sys.path.append(str(REPO_ROOT / "depth_anything_v2"))
from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet

import argparse


INTERPOLATION_METHODS = {
    "area": cv2.INTER_AREA,
    "cubic": cv2.INTER_CUBIC,
    "linear": cv2.INTER_LINEAR,
    "lanczos": cv2.INTER_LANCZOS4,
}


def select_interpolation(name: str, input_size: tuple[int, int], output_res: int) -> tuple[int, str]:
    if name != "auto":
        return INTERPOLATION_METHODS[name], name

    height, width = input_size
    if output_res < min(height, width):
        return cv2.INTER_AREA, "area"
    if output_res > max(height, width):
        return cv2.INTER_CUBIC, "cubic"
    return cv2.INTER_LINEAR, "linear"


def antialias_for_downsample(image, output_res: int):
    height, width = image.shape[:2]
    scale = output_res / min(height, width)
    if scale >= 1.0:
        return image, 0.0

    sigma = min(3.0, max(0.0, (1.0 / scale - 1.0) * 0.5))
    if sigma == 0.0:
        return image, 0.0
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma), sigma


def main():
    parser = argparse.ArgumentParser(description="Prepare real image input for Depth Anything V2")
    parser.add_argument("--config", "-c", type=str, default=None, help="Path to config yaml file")
    parser.add_argument("--res", "-r", type=int, default=518, help="Target resolution (e.g., 518, 392, 336)")
    parser.add_argument("--input", "-i", type=str, default="data/raw/sample.jpg", help="Path to input image")
    parser.add_argument(
        "--interpolation",
        choices=["auto", *INTERPOLATION_METHODS.keys()],
        default="area",
        help="Resize interpolation. Defaults to area, which is suited for downsampling.",
    )
    parser.add_argument(
        "--no-antialias",
        action="store_true",
        help="Disable Gaussian anti-aliasing before downsampling.",
    )
    args = parser.parse_args()

    input_path = PROJECT_ROOT / args.input
    
    if not input_path.exists():
        print(f"Error: {input_path}를 찾을 수 없습니다.")
        return

    model_name = "depth_anything_v2"
    input_shape = None
    if args.config:
        import yaml
        config_path = PROJECT_ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        model_name = config.get("model", {}).get("name", "depth_anything_v2")
        input_shape = config.get("input", {}).get("shape", None)

    if model_name == "tinydepth":
        import PIL.Image as pil
        from torchvision import transforms
        
        target_h, target_w = (192, 640)
        if input_shape:
            target_h, target_w = input_shape[2], input_shape[3]
            
        print(f"[INFO] Processing {input_path} to {target_w}x{target_h} (TinyDepth)...")
        
        input_image = pil.open(input_path).convert('RGB')
        input_image = input_image.resize((target_w, target_h), pil.LANCZOS)
        image_tensor = transforms.ToTensor()(input_image)
        image = image_tensor.numpy() # [3, H, W] float32
        
        output_dir = PROJECT_ROOT / "data/inputs_raw_fmt/tinydepth"
        output_filename = f"{input_path.stem}_{target_h}x{target_w}.raw"
        output_path = output_dir / output_filename
        output_dir.mkdir(parents=True, exist_ok=True)
        
        image.tofile(output_path)
        print(f"변환 성공: {output_path} (Size: {image.nbytes} bytes)")
        
        list_path = output_dir / "input_list_host.txt"
        with open(list_path, "w") as f:
            f.write(f"/workspace/data/inputs_raw_fmt/tinydepth/{output_filename}\n")
        print(f"리스트 갱신 완료: {list_path}")
        return

    # === Depth Anything V2 Processing ===
    output_res = args.res
    if output_res % 14 != 0:
        raise ValueError(
            f"--res must be a multiple of 14 for Depth Anything V2 ViT patches. "
            f"Got {output_res}. Use a nearby value such as {output_res // 14 * 14} "
            f"or {(output_res // 14 + 1) * 14}."
        )

    output_dir = PROJECT_ROOT / "data/inputs_raw_fmt/depth_anything_v2_vits"
    output_filename = f"{input_path.stem}_{output_res}_{output_res}.raw"
    output_path = output_dir / output_filename
    
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 이미지 로드
    raw_image = cv2.imread(str(input_path))
    if raw_image is None:
        print(f"Error: {input_path} 로드 실패.")
        return

    print(f"[INFO] Processing {input_path} to {output_res}x{output_res}...")
    interpolation, interpolation_name = select_interpolation(
        args.interpolation,
        raw_image.shape[:2],
        output_res,
    )
    print(f"[INFO] Resize interpolation: {interpolation_name}")

    # 2. 전처리 파이프라인 (모델과 동일하게 설정)
    transform = Compose([
        Resize(
            width=output_res,
            height=output_res,
            resize_target=False,
            keep_aspect_ratio=False, 
            ensure_multiple_of=14,
            resize_method='lower_bound',
            image_interpolation_method=interpolation,
        ),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])
    
    # 3. 변환 수행
    image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB) / 255.0
    if not args.no_antialias:
        image, sigma = antialias_for_downsample(image, output_res)
        if sigma > 0.0:
            print(f"[INFO] Applied anti-alias blur before downsampling: sigma={sigma:.2f}")
    image = transform({'image': image})['image'] # [3, H, W]
    
    # 4. 바이너리로 저장
    image.tofile(output_path)
    print(f"변환 성공: {output_path} (Size: {image.nbytes} bytes)")
    
    # 5. input_list_host.txt 갱신
    list_path = output_dir / "input_list_host.txt"
    with open(list_path, "w") as f:
        # We use the /workspace/ path convention for QAIRT compatibility inside Docker
        f.write(f"/workspace/data/inputs_raw_fmt/depth_anything_v2_vits/{output_filename}\n")
    print(f"리스트 갱신 완료: {list_path}")

if __name__ == "__main__":
    main()
