import cv2
import numpy as np
import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

checkpoint = "/Users/dianaemal/tree-mapping/checkpoints/sam2.1_hiera_large.pt"
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using device:", device)


sam2_model = build_sam2(model_cfg, checkpoint, device=device)
predictor = SAM2ImagePredictor(sam2_model)

image_bgr = cv2.imread("/Users/dianaemal/tree-mapping/data/images/DJI_0146.JPG")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

# manually draw box
box = cv2.selectROI("Draw box around tree", image_bgr, fromCenter=False)
cv2.destroyAllWindows()

x, y, w, h = box
input_box = np.array([x, y, x + w, y + h])

with torch.inference_mode():
    predictor.set_image(image_rgb)

    masks, scores, logits = predictor.predict(
        box=input_box,
        multimask_output=True
    )

best_mask = masks[np.argmax(scores)]

mask_uint8 = (best_mask * 255).astype(np.uint8)
cv2.imwrite("/Users/dianaemal/tree-mapping/data/masks/tree20/DJI_0146.png", mask_uint8)

# centroid
ys, xs = np.where(best_mask)
cx = xs.mean()
cy = ys.mean()

print("Centroid:", cx, cy)