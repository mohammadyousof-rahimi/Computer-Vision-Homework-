"""Mini Content-Based Image Retrieval system using HSV color histograms."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset"
RESULTS = BASE / "results"
SHOTS = BASE / "screenshots"
CATEGORIES = ["red", "green", "blue", "yellow", "purple", "orange"]
IMAGE_SIZE = 160


def make_synthetic_database():
    """Create 30 labeled images so the project runs without external downloads."""
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    colors = {
        "red": (35, 35, 220), "green": (40, 180, 40),
        "blue": (220, 80, 35), "yellow": (30, 220, 230),
        "purple": (180, 50, 150), "orange": (20, 130, 240)
    }
    for category in CATEGORIES:
        folder = DATA / category
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(5):
            image = np.full((IMAGE_SIZE, IMAGE_SIZE, 3), (245, 245, 245), np.uint8)
            base = np.array(colors[category], dtype=np.int16)
            for _ in range(5):
                jitter = rng.integers(-18, 19, size=3)
                color = tuple(int(x) for x in np.clip(base + jitter, 0, 255))
                center = (int(rng.integers(25, 135)), int(rng.integers(25, 135)))
                radius = int(rng.integers(12, 32))
                shape = int(rng.integers(0, 3))
                if shape == 0:
                    cv2.circle(image, center, radius, color, -1)
                elif shape == 1:
                    cv2.rectangle(image, (max(0, center[0]-radius), max(0, center[1]-radius)),
                                  (min(159, center[0]+radius), min(159, center[1]+radius)), color, -1)
                else:
                    pts = np.array([[center[0], max(0, center[1]-radius)],
                                    [max(0, center[0]-radius), min(159, center[1]+radius)],
                                    [min(159, center[0]+radius), min(159, center[1]+radius)]], np.int32)
                    cv2.fillPoly(image, [pts], color)
            cv2.putText(image, category, (5, 153), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.imwrite(str(folder / f"{category}_{i+1:02d}.jpg"), image)


def load_images():
    records = []
    for path in sorted(DATA.glob("*/*.jpg")):
        image = cv2.imread(str(path))
        if image is not None:
            records.append({"path": path, "label": path.parent.name, "image": image})
    return records


def hsv_histogram(image, bins=(8, 8, 8)):
    """Return a normalized 3D histogram over HSV channels."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins),
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist, alpha=1, beta=0, norm_type=cv2.NORM_L1)
    return hist


def compare_histograms(query_hist, candidate_hist, method):
    """Convert OpenCV comparison scores to a common higher-is-better score."""
    if method == "correlation":
        return float(cv2.compareHist(query_hist, candidate_hist, cv2.HISTCMP_CORREL))
    if method == "intersection":
        return float(cv2.compareHist(query_hist, candidate_hist, cv2.HISTCMP_INTERSECT))
    if method == "bhattacharyya":
        distance = cv2.compareHist(query_hist, candidate_hist, cv2.HISTCMP_BHATTACHARYYA)
        return float(1.0 - distance)
    raise ValueError("Unknown histogram comparison method")


def retrieve(query, records, method="correlation", top_k=5):
    qhist = hsv_histogram(query)
    ranked = []
    for record in records:
        score = compare_histograms(qhist, hsv_histogram(record["image"]), method)
        ranked.append((score, record))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return ranked[:top_k]


def precision_at_k(ranked, relevant_label, k=5):
    relevant = sum(1 for _, record in ranked[:k] if record["label"] == relevant_label)
    return relevant / k


def save_retrieval_figure(query_record, ranked, method, output_path):
    fig, axes = plt.subplots(1, 6, figsize=(14, 3))
    axes[0].imshow(cv2.cvtColor(query_record["image"], cv2.COLOR_BGR2RGB))
    axes[0].set_title("Query")
    axes[0].axis("off")
    for i, (score, record) in enumerate(ranked, start=1):
        axes[i].imshow(cv2.cvtColor(record["image"], cv2.COLOR_BGR2RGB))
        axes[i].set_title(f"Rank {i}\n{record['label']}\n{score:.3f}")
        axes[i].axis("off")
    fig.suptitle(f"HSV retrieval — {method}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    SHOTS.mkdir(exist_ok=True)
    make_synthetic_database()
    records = load_images()
    print(f"Database contains {len(records)} images.")
    if len(records) < 30:
        raise RuntimeError("The database must contain at least 30 readable images.")

    methods = ["correlation", "intersection", "bhattacharyya"]
    # One query from each of five categories; its own file is excluded from ranking.
    query_records = [next(r for r in records if r["label"] == label)
                     for label in CATEGORIES[:5]]
    rows = []
    for method in methods:
        scores = []
        for qi, query_record in enumerate(query_records, start=1):
            candidates = [r for r in records if r["path"] != query_record["path"]]
            ranked = retrieve(query_record["image"], candidates, method, top_k=5)
            p5 = precision_at_k(ranked, query_record["label"], 5)
            scores.append(p5)
            rows.append({"method": method, "query": query_record["path"].name,
                         "actual_category": query_record["label"], "precision_at_5": p5})
            if method == "correlation":
                out = SHOTS / f"query_{qi}_successful_or_failed.png"
                save_retrieval_figure(query_record, ranked, method, out)
        print(f"{method}: mean Precision@5 = {np.mean(scores):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "precision_at_5.csv", index=False)
    summary = df.groupby("method")["precision_at_5"].mean().reset_index()
    summary.to_csv(RESULTS / "method_summary.csv", index=False)
    print("\nPer-query evaluation:")
    print(df.to_string(index=False))
    print("\nSaved CSV results and five retrieval screenshots.")


if __name__ == "__main__":
    main()
