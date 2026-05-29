import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add TinyDepth to python path
REPO_ROOT = Path(__file__).resolve().parents[2] / "external" / "TinyDepth"
sys.path.append(str(REPO_ROOT))

from networks.configuration import get_config
from networks.build import build_model
from networks.fusion_decoder import FusionDecoder

class TinyDepthWrapper(nn.Module):
    def __init__(self, checkpoint_path=None, **kwargs):
        super().__init__()
        
        # Dummy args for get_config since it doesn't strictly use it
        class DummyArgs:
            pass
        
        config = get_config(DummyArgs())
        
        # Initialize Encoder
        self.encoder = build_model(config)
        
        # Initialize Decoder (FusionDecoder)
        num_ch_enc = [64, 64, 128, 160, 320]
        self.decoder = FusionDecoder(num_ch_enc)
        
        # Load weights if checkpoint_path is provided
        if checkpoint_path is not None:
            # We assume checkpoint_path is a directory containing encoder.pth and depth.pth
            checkpoint_dir = Path(checkpoint_path)
            encoder_path = checkpoint_dir / "encoder.pth"
            depth_decoder_path = checkpoint_dir / "depth.pth"
            
            if encoder_path.exists() and depth_decoder_path.exists():
                print(f"[INFO] Loading TinyDepth from {checkpoint_dir}")
                
                # Load Encoder
                loaded_dict_enc = torch.load(encoder_path, map_location="cpu")
                # Filter out irrelevant keys like 'height' or 'width' that might be in the dict
                filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in self.encoder.state_dict()}
                self.encoder.load_state_dict(filtered_dict_enc)
                
                # Load Decoder
                loaded_dict_dec = torch.load(depth_decoder_path, map_location="cpu")
                self.decoder.load_state_dict(loaded_dict_dec, strict=False)
            else:
                print(f"[WARNING] Checkpoint files (encoder.pth, depth.pth) not found in {checkpoint_dir}. Using random/default weights.")

        # =====================================================================
        # DSP Quantization Fix: Replace nn.GELU with QuickGELU
        # GELU heavily causes quantization collapse on QNN DSP.
        # =====================================================================
        class QuickGELU(nn.Module):
            def forward(self, x: torch.Tensor):
                return x * torch.sigmoid(1.702 * x)

        def replace_gelu(module):
            for name, child in module.named_children():
                if isinstance(child, nn.GELU):
                    setattr(module, name, QuickGELU())
                else:
                    replace_gelu(child)

        replace_gelu(self.encoder)
        print("[INFO] Replaced all nn.GELU with QuickGELU for DSP quantization compatibility.")

    def forward(self, x):
        features = self.encoder(x)
        outputs = self.decoder(features)
        
        # TinyDepth returns a dict with ("disp", 0), ("disp", 1), etc.
        # We usually only care about the highest resolution disparity ("disp", 0).
        disp = outputs[("disp", 0)]
        return disp
