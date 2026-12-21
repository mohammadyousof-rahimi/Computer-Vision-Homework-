"""Optional ORB feature-based retrieval experiment."""
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from cbir import DATA, SHOTS, make_synthetic_database, load_images

def orb_descriptors(image, detector):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    return keypoints, descriptors

def orb_score(desc_query, desc_candidate, matcher):
    if desc_query is None or desc_candidate is None:
        return 0
    pairs = matcher.knnMatch(desc_query, desc_candidate, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.75 * n.distance]
    return len(good)

def main():
    make_synthetic_database()
    SHOTS.mkdir(exist_ok=True)
    records = load_images()
    detector = cv2.ORB_create(nfeatures=500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    features = [orb_descriptors(r["image"], detector)[1] for r in records]
    query = records[0]
    qi = 0
    ranked = []
    for i, record in enumerate(records):
        if i == qi:
            continue
        ranked.append((orb_score(features[qi], features[i], matcher), record))
    ranked.sort(key=lambda x: x[0], reverse=True)
    top = ranked[:5]
    fig, axes = plt.subplots(1, 6, figsize=(14, 3))
    axes[0].imshow(cv2.cvtColor(query["image"], cv2.COLOR_BGR2RGB))
    axes[0].set_title("Query")
    axes[0].axis("off")
    for j, (score, record) in enumerate(top, 1):
        axes[j].imshow(cv2.cvtColor(record["image"], cv2.COLOR_BGR2RGB))
        axes[j].set_title(f"{record['label']}\nscore={score}")
        axes[j].axis("off")
    fig.suptitle("Optional ORB retrieval")
    fig.tight_layout()
    fig.savefig(SHOTS / "orb_retrieval.png", dpi=160)
    plt.close(fig)
    print("ORB top-5 results saved to screenshots/orb_retrieval.png")

if __name__ == "__main__":
    main()
