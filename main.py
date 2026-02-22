import os
import json
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from bisect import bisect_left
from tqdm import tqdm
import re

# ==============================
# CONFIGURATION
# ==============================

GT_JSON_PATH = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/cuboid_GT/cuboids_50m_or_less/cuboids_projected_to_camera.json"
DETECTION_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/percepTree_detections"
IMAGE_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/raw_bag_images"
LIDAR_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_lidar/raw/2024-06/inferred_labels"
RADAR_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_radar/raw/2024_06/inferred_labels"
OUTPUT_VIS_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/evaluation_visualizations"
SAVE_IMAGES = False

GT_JSON_PATH = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/cuboid_GT/cuboids_50m_or_less/cuboids_projected_to_camera.json"
DETECTION_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/percepTree_detections"
IMAGE_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/raw_bag_images"
LIDAR_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_lidar/raw/2024-06/inferred_labels"
RADAR_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_radar/raw/2024_06/inferred_labels"
OUTPUT_VIS_FOLDER = "/media/vladimir/rnp_lab/Racoon_data/exps/Racoon_dataset_RGB_images/evaluation_visualizations"
SAVE_IMAGES = False

VISIBILITY_THRESHOLD = 0.5
CONTAINMENT_THRESHOLD = 0.5
TIMESTAMP_TOLERANCE_NS = int(0.1 * 1e9)  # 0.1 seconds in ns
RADAR_TIMESTAMP_TOLERANCE_NS = int(1 * 1e9) # 1 second in ns
SELECTED_CUBOID_CATEGORY = 1
REQUIRED_DETECTION_DEPTH = 10.0    # The detector was trained on objects up to this depth, further misses do not count into FN

RADAR_DTYPE = np.dtype([
    ('x', 'f4'),
    ('y', 'f4'),
    ('z', 'f4'),
    ('label_id_u32', 'u4'),
    ('cuboid_id', 'u4'),
    ('label_id', 'u1'),
    ('doppler', 'f4'),
    ('power', 'f4'),
    ('elevation', 'f4'),
    ('inferred_label', 'u4'),
    ('azimuth', 'f4'),
    ('range', 'f4'),
])

LIDAR_DTYPE = np.dtype([
    ('x', 'f4'),
    ('y', 'f4'),
    ('z', 'f4'),
    ('label_id_u32', 'u4'),
    ('label_id', 'u1'),
    ('inferred_label', 'u4'),
    ('range', 'u4'),
    ('ambient', 'u2'),
    ('ring', 'u2'),
    ('reflectivity', 'u2'),
    ('cuboid_id', 'u4'),
    ('t', 'u4'),
    ('intensity', 'f4'),
])


os.makedirs(OUTPUT_VIS_FOLDER, exist_ok=True)

# ==============================
# Utility functions
# ==============================

def ros_stamp_to_ns(sec_str, nsec_str):
    """
    Convert ROS2 sec + nsec strings to int nanoseconds
    """
    return int(sec_str) * 10**9 + int(nsec_str)

def build_pcd_timestamp_map(pcd_folder):
    """
    Builds:
        dict[int_timestamp_ns] -> filepath
    using average of start and end timestamps.
    """
    print(f"Scanning PCD files in {pcd_folder}...")
    pcd_files = glob.glob(os.path.join(pcd_folder, "*.pcd"))
    pcd_by_timestamp = {}
    pattern = re.compile(
        r"inferred_cloud_(\d+)\.(\d+)_to_(\d+)\.(\d+)_at_.*\.pcd"
    )

    for file in pcd_files:
        filename = os.path.basename(file)
        match = pattern.match(filename)

        if not match:
            print(f"Skipping {filename}, pattern mismatch.")
            continue

        sec1, nsec1, sec2, nsec2 = match.groups()

        t1 = ros_stamp_to_ns(sec1, nsec1)
        t2 = ros_stamp_to_ns(sec2, nsec2)

        t_avg = (t1 + t2) // 2  # keep as int nanoseconds
        pcd_by_timestamp[t_avg] = file

    sorted_timestamps = sorted(pcd_by_timestamp.keys())
    print(f"Found {len(sorted_timestamps)} PCD files.")

    return pcd_by_timestamp, sorted_timestamps

def area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)

def intersection(boxA, boxB):
    x1 = max(boxA[0], boxB[0])
    y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2])
    y2 = min(boxA[3], boxB[3])
    if x2 <= x1 or y2 <= y1:
        return 0
    return (x2 - x1) * (y2 - y1)

def detection_inside_gt(det_box, gt_box):

    #hack for trunks:
    # our GT boxes are usually quite short (at least for the trunks), so we want to clip the detection in the bottom and top to the size

    inter = intersection(det_box, gt_box)

    if inter > 0.0:   # if there is some overlap, klip the bottom and top of the detection by the gt limits
        det_box_clipped = (det_box[0], max(det_box[1], gt_box[1]), det_box[2], min(det_box[3], gt_box[3]))
        return inter / area(det_box_clipped) >= CONTAINMENT_THRESHOLD
    else:
        return False

def coco_bbox_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]

def find_closest_timestamp(ts, sorted_ts, tolerance_ns = TIMESTAMP_TOLERANCE_NS):
    pos = bisect_left(sorted_ts, ts)
    candidates = []
    if pos < len(sorted_ts):
        candidates.append(sorted_ts[pos])
    if pos > 0:
        candidates.append(sorted_ts[pos - 1])

    if not candidates:
        return None

    closest = min(candidates, key=lambda x: abs(x - ts))
    if abs(closest - ts) <= tolerance_ns:
        return closest
    return None

def evaluate_pcd_cuboids(pcd_path, relevant_cuboid_ids, dtype):
    """
    Parameters
    ----------
    pcd_path : str
        Path to binary PCD file
    relevant_cuboid_ids : iterable[int]
        Cuboid IDs observed in RGB frame
    dtype : np.dtype
        PCD structure

    Returns
    -------
    dict:
        { cuboid_id :
            {
                "total_points": int,
                "correct_points": int,
                "accuracy": float
            }
        }
    """

    relevant_cuboid_ids = set(relevant_cuboid_ids)



    # ------------------------------
    # Skip header and load binary
    # ------------------------------
    with open(pcd_path, "rb") as f:
        # Read header first
        while True:
            line = f.readline()
            if line.startswith(b"DATA"):
                break

        # Now read binary block
        cloud = np.fromfile(f, dtype=dtype)

    # ------------------------------
    # Prepare output
    # ------------------------------
    stats = {}

    cuboid_ids = cloud['cuboid_id']
    labels = cloud['label_id']
    inferred = cloud['inferred_label']

    # ------------------------------
    # Efficient vectorized filtering
    # ------------------------------
    for cuboid_id_ in relevant_cuboid_ids:

        mask = (cuboid_ids == cuboid_id_)

        total_points = np.count_nonzero(mask)

        if total_points == 0:
            stats[cuboid_id_] = {
                "total_points": 0,
                "correct_points": 0,
                "accuracy": 0.0
            }
            continue

        correct = np.count_nonzero(
            labels[mask] == inferred[mask]
        )

        stats[cuboid_id_] = {
            "total_points": int(total_points),
            "correct_points": int(correct),
            "accuracy": float(correct / total_points)
        }

    return stats

# ==============================
# Load GT
# ==============================

print("Loading GT...")
with open(GT_JSON_PATH, "r") as f:
    gt_data = json.load(f)

gt_by_timestamp = defaultdict(list)

for ann in gt_data["annotations"]:
    if ann["visible_to_nonoccluded_area_ratio"] < VISIBILITY_THRESHOLD:
        continue

    if ann["category_id"] != SELECTED_CUBOID_CATEGORY:
        continue

    ts = int(ann["image_id"])
    box = coco_bbox_to_xyxy(ann["bbox"])
    box_depth = ann["depth"]
    cuboid_id = ann["cuboid_id"]
    gt_by_timestamp[ts].append((box,box_depth,cuboid_id))

gt_timestamps = sorted(gt_by_timestamp.keys())

# ==============================
# Load detections
# ==============================

print("Loading detections...")
det_files = glob.glob(os.path.join(DETECTION_FOLDER, "*.json"))

det_by_timestamp = {}

for file in det_files:
    ts = int(os.path.basename(file).split(".")[0])
    with open(file, "r") as f:
        data = json.load(f)
    boxes = data["boxes"]
    det_by_timestamp[ts] = boxes

det_timestamps = sorted(det_by_timestamp.keys())


# ==============================
# Load point cloud file names
# ==============================

lidar_map, lidar_timestamps = build_pcd_timestamp_map(LIDAR_FOLDER)
radar_map, radar_timestamps = build_pcd_timestamp_map(RADAR_FOLDER)

# ==============================
# Evaluation
# ==============================

timeline = []
TP_total = 0
FP_total = 0
FN_total = 0

radar_accuracy_matched = []
radar_accuracy_unmatched = []
lidar_accuracy_matched = []
lidar_accuracy_unmatched = []

radar_point_count_matched = []
radar_point_count_unmatched = []
lidar_point_count_matched = []
lidar_point_count_unmatched = []

radar_depth_matched = []
radar_depth_unmatched = []
lidar_depth_matched = []
lidar_depth_unmatched = []




print("Evaluating...")

for det_ts in tqdm(det_timestamps, desc="Evaluating frames", unit="frame"):
    closest_gt_ts = find_closest_timestamp(det_ts, gt_timestamps)
    if(closest_gt_ts is None):
        continue

    det_boxes = det_by_timestamp[det_ts]
    gt_boxes = gt_by_timestamp.get(closest_gt_ts, [])

    matched_gt = set()
    unmatched_gt = set()
    unmatched_gt_but_too_far = set()
    matched_det = set()

    matched_gt_cuboid_ids = set()
    unmatched_gt_cuboid_ids = set()
    too_far_gt_ids = set()


    # Matching
    for d_idx, det in enumerate(det_boxes):
        for g_idx, gt in enumerate(gt_boxes):
            if g_idx in matched_gt:
                #continue       # we actually allow multiple objects in one GT box - three trunks in one cuboid, e.g.
                pass
            if detection_inside_gt(det, gt[0]):
                matched_gt.add(g_idx)
                matched_gt_cuboid_ids.add(gt[2])
                matched_det.add(d_idx)
                break


    # Sort the rest of the ground based on the fair distance
    for g_idx, gt in enumerate(gt_boxes):
        if g_idx not in matched_gt:
            if gt[1] > REQUIRED_DETECTION_DEPTH:
                unmatched_gt_but_too_far.add(g_idx)
                too_far_gt_ids.add(gt[2])
            else:
                unmatched_gt.add(g_idx)
                unmatched_gt_cuboid_ids.add(gt[2])

    # Load the pointclouds
    closest_lidar_ts = find_closest_timestamp(det_ts, lidar_timestamps, RADAR_TIMESTAMP_TOLERANCE_NS)
    lidar_path = lidar_map.get(closest_lidar_ts)

    closest_radar_ts = find_closest_timestamp(det_ts, radar_timestamps, RADAR_TIMESTAMP_TOLERANCE_NS)
    radar_path = radar_map.get(closest_radar_ts)

    lidar_pcd_stats = None
    radar_pcd_stats = None

    if lidar_path is not None:
        lidar_pcd_stats = evaluate_pcd_cuboids(lidar_path, matched_gt_cuboid_ids | unmatched_gt_cuboid_ids | too_far_gt_ids, LIDAR_DTYPE)

        for gt_idx in matched_gt:
            lidar_accuracy_matched.append(lidar_pcd_stats[gt_boxes[gt_idx][2]]["accuracy"])
            lidar_point_count_matched.append(lidar_pcd_stats[gt_boxes[gt_idx][2]]["total_points"])
            lidar_depth_matched.append(gt_boxes[gt_idx][1])

        for gt_idx in unmatched_gt:
            lidar_accuracy_unmatched.append(lidar_pcd_stats[gt_boxes[gt_idx][2]]["accuracy"])
            lidar_point_count_unmatched.append(lidar_pcd_stats[gt_boxes[gt_idx][2]]["total_points"])
            lidar_depth_unmatched.append(gt_boxes[gt_idx][1])

    if radar_path is not None:
        radar_pcd_stats = evaluate_pcd_cuboids(radar_path, matched_gt_cuboid_ids | unmatched_gt_cuboid_ids | too_far_gt_ids, RADAR_DTYPE)

        for gt_idx in matched_gt:
            radar_accuracy_matched.append(radar_pcd_stats[gt_boxes[gt_idx][2]]["accuracy"])
            radar_point_count_matched.append(radar_pcd_stats[gt_boxes[gt_idx][2]]["total_points"])
            radar_depth_matched.append(gt_boxes[gt_idx][1])

        for gt_idx in unmatched_gt:
            radar_accuracy_unmatched.append(radar_pcd_stats[gt_boxes[gt_idx][2]]["accuracy"])
            radar_point_count_unmatched.append(radar_pcd_stats[gt_boxes[gt_idx][2]]["total_points"])
            radar_depth_unmatched.append(gt_boxes[gt_idx][1])

    TP = len(matched_det)
    FP = len(det_boxes) - TP
    FN = len(gt_boxes) - len(matched_gt) - len(unmatched_gt_but_too_far)

    TP_total += TP
    FP_total += FP
    FN_total += FN

    timeline.append((det_ts, TP, FP, FN))

    # ==============================
    # Visualization
    # ==============================
    if SAVE_IMAGES:
        img_path = os.path.join(IMAGE_FOLDER, f"{det_ts}.png")
        if os.path.exists(img_path):
            img = cv2.imread(img_path)

            # Draw GT (blue)
            for g_idx, gt in enumerate(gt_boxes):
                x1, y1, x2, y2 = map(int, gt[0])
                if g_idx in matched_gt:
                    gt_color = (255, 255, 51)
                elif g_idx in unmatched_gt_but_too_far:
                    gt_color = (255, 229, 204)
                else:
                    gt_color = (255, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), gt_color, 3)
                pointcloud_stats_note = ""
                if lidar_pcd_stats is not None:
                    if (lidar_pcd_stats[gt[2]]["total_points"] == 0):
                        pointcloud_stats_note += "NoL "
                    if (lidar_pcd_stats[gt[2]]["accuracy"] > 0.5):
                        pointcloud_stats_note += "LoK "
                if radar_pcd_stats is not None:
                    if (radar_pcd_stats[gt[2]]["total_points"] == 0):
                        pointcloud_stats_note += "NoR "
                    if (radar_pcd_stats[gt[2]]["accuracy"] > 0.5):
                        pointcloud_stats_note += "RoK "

                cv2.putText(
                    img,
                    pointcloud_stats_note,
                    (x1+4, y1+15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                )


            # Draw detections (green = TP, red = FP)
            for i, det in enumerate(det_boxes):
                x1, y1, x2, y2 = map(int, det)
                color = (0, 255, 0) if i in matched_det else (0, 0, 255)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            cv2.putText(
                img,
                f"TP:{TP} FP:{FP} FN:{FN}",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 0),
                3,
            )

            if (FN==0):
                cv2.imwrite(os.path.join(OUTPUT_VIS_FOLDER, f"{det_ts}.jpg"), img)
            else:
                cv2.imwrite(os.path.join(OUTPUT_VIS_FOLDER, f"{det_ts}_FN.jpg"), img)

# ==============================
# Print summary
# ==============================

print("\n==== FINAL RESULTS ====")
print(f"TP: {TP_total}")
print(f"FP: {FP_total}")
print(f"FN: {FN_total}")

precision = TP_total / (TP_total + FP_total + 1e-9)
recall = TP_total / (TP_total + FN_total + 1e-9)

print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")

print(f"Matched radar accuracy: {np.mean(radar_accuracy_matched):.3f}")
print(f"Unmatched radar accuracy: {np.mean(radar_accuracy_unmatched):.3f}")

print(f"Matched radar empty measurements ratio: {float(radar_point_count_matched.count(0))/float(len(radar_point_count_matched)):.3f}")
print(f"Unmatched radar empty measurements ratio: {float(radar_point_count_unmatched.count(0))/float(len(radar_point_count_unmatched)):.3f}")

print(f"Matched lidar accuracy: {np.mean(lidar_accuracy_matched):.3f}")
print(f"unmatched lidar accuracy: {np.mean(lidar_accuracy_unmatched):.3f}")

print(f"Matched lidar empty measurements ratio: {float(lidar_point_count_matched.count(0))/float(len(lidar_point_count_matched)):.3f}")
print(f"Unmatched lidar empty measurements ratio: {float(lidar_point_count_unmatched.count(0))/float(len(lidar_point_count_unmatched)):.3f}")

# ==============================
# Plot timeline
# ==============================

timeline = sorted(timeline, key=lambda x: x[0])
times = [(t - timeline[0][0]) / 1e9 for t, _, _, _ in timeline]

TPs = [x[1] for x in timeline]
FPs = [x[2] for x in timeline]
FNs = [x[3] for x in timeline]

plt.figure(figsize=(12, 6))
plt.plot(times, TPs, label="TP")
plt.plot(times, FPs, label="FP")
plt.plot(times, FNs, label="FN")

plt.xlabel("Time [s]")
plt.ylabel("Count per frame")
plt.legend()
plt.title("Detection Statistics Over Time")
plt.grid(True)
plt.tight_layout()
plt.savefig("evaluation_timeline.png")
plt.show()


# ==============================
# Plot histograms
# ==============================

plt.hist(radar_accuracy_matched, bins=20)
plt.xlabel("Radar Accuracy Matched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(radar_accuracy_unmatched, bins=20)
plt.xlabel("Radar Accuracy unmatched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(lidar_accuracy_matched, bins=20)
plt.xlabel("Lidar Accuracy Matched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(lidar_accuracy_unmatched, bins=20)
plt.xlabel("Lidar Point Count unmatched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(radar_point_count_matched, bins=20)
plt.xlabel("Radar Point Count Matched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(radar_point_count_unmatched, bins=20)
plt.xlabel("Radar Point Count unmatched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(lidar_point_count_matched, bins=20)
plt.xlabel("Lidar Point Count Matched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()

plt.hist(lidar_point_count_unmatched, bins=20)
plt.xlabel("Lidar Point Count unmatched")
plt.ylabel("Count")
plt.title("Cuboid Classification Accuracy Histogram")
plt.show()


# ==============================
# Plot correlations
# ==============================

plt.figure(figsize=(6,5))
plt.scatter(radar_depth_matched+radar_depth_unmatched, radar_accuracy_matched+radar_accuracy_unmatched, alpha=0.5)
plt.xlabel("Depth [m]")
plt.ylabel("Accuracy")
plt.title("Radar Depth vs Classification Accuracy")
plt.grid(True)
plt.show()

plt.figure(figsize=(6,5))
plt.scatter(radar_point_count_matched+radar_point_count_unmatched, radar_accuracy_matched+radar_accuracy_unmatched, alpha=0.5)
plt.xlabel("Point count")
plt.ylabel("Accuracy")
plt.title("Radar Point Count vs Classification Accuracy")
plt.grid(True)
plt.show()


plt.figure(figsize=(6,5))
plt.scatter(lidar_depth_matched+lidar_depth_unmatched, lidar_accuracy_matched+lidar_accuracy_unmatched, alpha=0.5)
plt.xlabel("Depth [m]")
plt.ylabel("Accuracy")
plt.title("Lidar Depth vs Classification Accuracy")
plt.grid(True)
plt.show()

plt.figure(figsize=(6,5))
plt.scatter(lidar_point_count_matched+lidar_point_count_unmatched, lidar_accuracy_matched+lidar_accuracy_unmatched, alpha=0.5)
plt.xlabel("Point count")
plt.ylabel("Accuracy")
plt.title("Lidar Point Count vs Classification Accuracy")
plt.grid(True)
plt.show()