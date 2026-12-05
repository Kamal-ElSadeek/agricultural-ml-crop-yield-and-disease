
import sys, subprocess, importlib.util, numpy as np, cv2
paths_file, out_file = sys.argv[1], sys.argv[2]
if importlib.util.find_spec("torch") is None:
    print("PyTorch missing - installing (CUDA 11.8 build) ...", flush=True)
    if subprocess.call([sys.executable, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cu118"]) != 0:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "torch"])
import torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").eval().to(dev)
paths = open(paths_file, encoding="utf-8").read().splitlines()
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32); parts = []
with torch.no_grad():
    for s in range(0, len(paths), 64):
        X = []
        for p in paths[s:s + 64]:
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None: raise IOError("unreadable image: " + p)
            X.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (224, 224)))
        X = (np.stack(X).astype(np.float32) / 255.0 - mean) / std
        parts.append(model(torch.from_numpy(X.transpose(0, 3, 1, 2)).to(dev)).float().cpu().numpy())
        print("   DINOv2 %d/%d (%s)" % (min(s + 64, len(paths)), len(paths), dev), flush=True)
np.save(out_file, np.concatenate(parts).astype(np.float32))
