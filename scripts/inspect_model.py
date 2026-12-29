import json
import logging
import sys
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils import LOGGER
from ultralytics.utils.torch_utils import get_flops

weights_path = sys.argv[1]
out_dir = Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

model = YOLO(weights_path)

# 1. Capture LOGGER output into model_summary.txt
summary_file = out_dir / "model_summary.txt"
file_handler = logging.FileHandler(summary_file, mode="w")
file_handler.setFormatter(logging.Formatter("%(message)s"))
LOGGER.addHandler(file_handler)
try:
    model.info(detailed=True, verbose=True)
finally:
    LOGGER.removeHandler(file_handler)
    file_handler.close()

# 2. Compute structured specs + weight stats directly
m = model.model
layers = len(list(m.modules()))
params = sum(p.numel() for p in m.parameters())
gradients = sum(p.numel() for p in m.parameters() if p.requires_grad)
flops = get_flops(m)

weight_stats = {
    name: {
        "shape": list(p.shape),
        "mean": round(float(p.data.mean()), 6),
        "std": round(float(p.data.std()), 6),
    }
    for name, p in m.named_parameters()
}

summary = {
    "weights": str(weights_path),
    "layers": layers,
    "parameters": params,
    "gradients": gradients,
    "gflops": round(float(flops), 3),
    "classes": model.names,
    "layer_weight_stats": weight_stats,
}

with open(out_dir / "model_specs.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"Saved model summary and specs to {out_dir}")