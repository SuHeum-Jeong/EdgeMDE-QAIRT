import numpy as np
import cv2
import argparse
from pathlib import Path

def visualize_raw(raw_path, width, height, output_path):
    # 1. Raw 파일 로드 (float32)
    data = np.fromfile(raw_path, dtype=np.float32)
    
    # 2. 크기에 따라 Input(RGB)인지 Output(Depth)인지 자동 판단
    if len(data) == height * width:
        # === 1-channel Output (Depth Map) ===
        depth = data.reshape((height, width))
        
        # 정규화 (0~255)
        depth_min = depth.min()
        depth_max = depth.max()
        depth_norm = (depth - depth_min) / (depth_max - depth_min + 1e-6)
        depth_norm = (depth_norm * 255).astype(np.uint8)

        # 컬러맵 적용 (MAGMA)
        color_img = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
        
    elif len(data) == 3 * height * width:
        # === 3-channel Input (RGB Image) ===
        img = data.reshape((3, height, width))
        img = np.transpose(img, (1, 2, 0)) # CHW -> HWC
        
        # 정규화 (0~1 범위의 float32를 255 곱해서 uint8로 변환)
        img = (img * 255.0).clip(0, 255).astype(np.uint8)
        
        # OpenCV는 BGR을 사용하므로 RGB -> BGR 변환
        color_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
    else:
        print(f"Error: 데이터 크기({len(data)})가 해상도({width}x{height})의 1배(Depth) 또는 3배(RGB)와 맞지 않습니다.")
        return

    # 3. 저장
    cv2.imwrite(str(output_path), color_img)
    print(f"시각화 완료: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True, help="Path to .raw file")
    parser.add_argument("--res", type=int, default=392, help="Resolution (width and height)")
    parser.add_argument("--height", type=int, help="Output raw height. Overrides --res when set.")
    parser.add_argument("--width", type=int, help="Output raw width. Overrides --res when set.")
    parser.add_argument("--output", type=Path, help="Output image path")
    args = parser.parse_args()

    out_path = args.output if args.output else args.raw.with_suffix(".png")
    height = args.height if args.height is not None else args.res
    width = args.width if args.width is not None else args.res
    visualize_raw(args.raw, width, height, out_path)
