import asyncio
import websockets
import cv2
import numpy as np
import json
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
import time
import os

import sam3
from sam3.model.sam3_image_processor import Sam3Processor

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading model on GPU")

if sam3.__file__:
    SAM3_DIR = os.path.dirname(sam3.__file__)
    bpe_path = os.path.join(SAM3_DIR, "assets", "bpe_simple_vocab_16e6.txt.gz")
else:
    print("Could not find sam3 module or its assets.")
    exit(1)

model = sam3.build_sam3_image_model(bpe_path=bpe_path).cuda()

processor = Sam3Processor(
    model,
    confidence_threshold=0.01,
)
executor = ThreadPoolExecutor(max_workers=1)

# Run a dummy frame so the compilation happens NOW, not when the client connects.
dummy_img = Image.new("RGB", (640, 480), color="white")
GLOBAL_STATE = processor.set_image(dummy_img)
processor.reset_all_prompts(GLOBAL_STATE)
processor.set_text_prompt(state=GLOBAL_STATE, prompt="warmup")
print("Model ready")


class CentroidTracker:
    def __init__(self, max_disappeared=6):
        self.next_id = 1
        self.objects = {}  # id -> centroid
        self.disappeared = {}  # id -> number of frames disappeared
        self.max_disappeared = max_disappeared

    def update(self, detections):
        # detections: list of dicts with 'centerX', 'centerY'
        if len(detections) == 0:
            # mark all existing objects as disappeared
            to_delete = []
            for object_id in self.objects:
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    to_delete.append(object_id)
            for oid in to_delete:
                del self.objects[oid]
                del self.disappeared[oid]
            return []

        input_centroids = np.array(
            [[obj["centerX"], obj["centerY"]] for obj in detections]
        )

        # First frame -> assign new IDs immediately
        if len(self.objects) == 0:
            for i in range(len(detections)):
                self.objects[self.next_id] = input_centroids[i]
                self.disappeared[self.next_id] = 0
                detections[i]["id"] = self.next_id
                self.next_id += 1
            return detections

        # Match existing IDs to new detections
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))

        # Compute distances (L2)
        D = np.linalg.norm(object_centroids[:, None] - input_centroids[None, :], axis=2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = input_centroids[col]
            self.disappeared[object_id] = 0

            detections[col]["id"] = object_id

            used_rows.add(row)
            used_cols.add(col)

        # Unmatched existing objects -> increment disappearance count
        for row in set(range(len(object_ids))) - used_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                del self.objects[oid]
                del self.disappeared[oid]

        # Unmatched new detections -> assign new IDs
        for col in set(range(len(input_centroids))) - used_cols:
            self.objects[self.next_id] = input_centroids[col]
            self.disappeared[self.next_id] = 0
            detections[col]["id"] = self.next_id
            self.next_id += 1

        return detections


tracker = CentroidTracker()

# PROMPTS_FILE = "prompts.json"
# Initialize with defaults in case file is missing
PROMPTS = [
    ["cone", "orange traffic cone", 0.4],
    ["duck", "yellow rubber duck small or medium or large", 0.4],
]


# async def watch_prompts_file():
#     """
#     Checks for changes in prompts.json every 1 second.
#     Updates the global PROMPTS variable if the file is modified.
#     """
#     global PROMPTS
#     last_mtime = 0

#     print(f"Watching {PROMPTS_FILE} for changes...")

#     while True:
#         await asyncio.sleep(1)  # Check every 1 second

#         if not os.path.exists(PROMPTS_FILE):
#             continue

#         try:
#             current_mtime = os.path.getmtime(PROMPTS_FILE)

#             # If file is newer than our last read
#             if current_mtime > last_mtime:
#                 print("Reloading prompts file...")

#                 with open(PROMPTS_FILE, mode="r") as f:
#                     new_data = json.load(f)

#                 # Basic validation to ensure format is [label, prompt, conf]
#                 if isinstance(new_data, list) and len(new_data) > 0:
#                     PROMPTS = new_data
#                     last_mtime = current_mtime
#                     print(f"Prompts updated: {PROMPTS}")
#                 else:
#                     print("Invalid JSON format: Must be a list of lists.")

#         except json.JSONDecodeError:
#             print("JSON Error: waiting for you to fix the file syntax...")
#         except Exception as e:
#             print(f"Error reading prompts: {e}")


def inference_task(img_bgr):
    """
    Runs in a separate thread.
    Contains vectorized post-processing and memory optimizations.
    """
    t0 = time.time()
    current_prompts = PROMPTS

    # Image prep
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    w_img, h_img = pil_img.size

    raw_detections = []

    with torch.inference_mode(), torch.autocast(DEVICE, dtype=torch.bfloat16):
        state = processor.set_image(pil_img)

        for label, prompt, min_conf in current_prompts:
            processor.reset_all_prompts(state)

            # Note: We must loop because SAM3 processor crashes on list inputs?
            res = processor.set_text_prompt(state=state, prompt=str(prompt))

            if res is None or "boxes" not in res:
                continue

            # Get data on GPU
            boxes = res["boxes"]  # [N, 4]
            scores = res["scores"]  # [N]

            # Filter on GPU
            keep = scores > min_conf
            if not keep.any():
                continue

            valid_boxes = boxes[keep]  # [M, 4]
            valid_scores = scores[keep]

            if valid_boxes.max() <= 1.0:
                valid_boxes[:, [0, 2]] *= w_img
                valid_boxes[:, [1, 3]] *= h_img

            # 2. Convert [x1, y1, x2, y2] to [x, y, w, h] in one go
            # w = x2 - x1
            valid_boxes[:, 2] -= valid_boxes[:, 0]
            # h = y2 - y1
            valid_boxes[:, 3] -= valid_boxes[:, 1]

            # Move to CPU / Numpy
            boxes_np = valid_boxes.cpu().float().numpy().astype(int)
            scores_np = valid_scores.cpu().float().numpy()

            for i in range(len(boxes_np)):
                x, y, w, h = boxes_np[i]
                raw_detections.append(
                    {
                        "label": label,
                        "confidence": float(scores_np[i]),
                        "bbox": [int(x), int(y), int(w), int(h)],
                        "centerX": int(x + w / 2),
                        "centerY": int(y + h / 2),
                        "area": int(w * h),
                    }
                )
    t1 = time.time()
    print(f"Inference Time: {int((t1 - t0) * 1000)}ms")
    # Apply NMS (Pure Python/Numpy)
    return apply_nms_and_track(raw_detections)


def apply_nms_and_track(raw_detections):
    # Quick NMS to merge "small duck" and "large duck" duplicates
    final_detections = []

    # Process per label
    unique_labels = set(d["label"] for d in raw_detections)

    for label in unique_labels:
        # Extract subset
        subset = [d for d in raw_detections if d["label"] == label]
        if not subset:
            continue

        # Prepare for vector NMS
        boxes = np.array([d["bbox"] for d in subset])  # [x, y, w, h]
        scores = np.array([d["confidence"] for d in subset])

        # Convert xywh to xyxy for NMS
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 0] + boxes[:, 2]
        y2 = boxes[:, 1] + boxes[:, 3]
        areas = boxes[:, 2] * boxes[:, 3]

        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(subset[i])

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h

            # IOU Calculation
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            # Filter
            inds = np.where(ovr <= 0.4)[0]  # Threshold 0.4
            order = order[inds + 1]

        final_detections.extend(keep)

    return final_detections


def update_config(message_str):
    """
    Parses a JSON string and updates the global PROMPTS list.
    """
    global PROMPTS
    try:
        # This expects a STRING, not a websocket object
        data = json.loads(message_str)

        if "prompts" in data:
            new_prompts = data["prompts"]
            if isinstance(new_prompts, list):
                PROMPTS = new_prompts
                print(f"Live Update: Prompts set to {len(PROMPTS)} items.")
                return True
            else:
                print("Config Error: 'prompts' must be a list.")

    except json.JSONDecodeError:
        print("Config Error: Received invalid JSON.")
    except Exception as e:
        print(f"Config Error: {e}")

    return False


async def config_handler(websocket):
    print("Config Client connected")
    try:
        async for message in websocket:
            # Pass the MESSAGE (text), not the websocket, to the helper
            success = update_config(message)

            # Send feedback
            response = {"status": "ok" if success else "error"}
            await websocket.send(json.dumps(response))

    except websockets.exceptions.ConnectionClosed:
        print("Config Client disconnected")


async def vision_handler(websocket):
    print("Client connected")
    loop = asyncio.get_running_loop()

    try:
        async for message in websocket:
            # Decode JPEG -> BGR image
            nparr = np.frombuffer(message, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                continue

            detections = await loop.run_in_executor(executor, inference_task, img)

            # Add tracking IDs
            detections = tracker.update(detections)

            # Send to client
            """
            Payload shape:
            [
                {
                    "id": int,
                    "label": str,
                    "confidence": float,
                    "bbox": [x0, y0, w, h],
                    "centerX": int,
                    "centerY": int,
                    "area": int
                },
                ...
            ]
            """
            await websocket.send(json.dumps(detections))

    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")
        tracker.objects.clear()


# TODO: consider FastAPI
async def router(websocket):
    """
    Dispatches the connection based on the URL path.
    """
    # Access the path requested by the client
    path = websocket.request.path.rstrip("/")

    if path == "/config":
        await config_handler(websocket)
    elif path == "/vision":
        await vision_handler(websocket)
    else:
        # Default fallback
        print(f"Unknown endpoint: {path}. Defaulting to vision.")
        await vision_handler(websocket)


async def main():
    print("Vision server running on port 7654")
    print(" ├─ Endpoint: ws://0.0.0.0:7654/vision")
    print(" └─ Endpoint: ws://0.0.0.0:7654/config")

    async with websockets.serve(router, "0.0.0.0", 7654):
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
