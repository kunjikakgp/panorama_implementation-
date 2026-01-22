import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize

# =========================================================
# 1. LOAD IMAGE
# =========================================================
img = cv.imread(r"C:\Users\USER\OneDrive\Desktop\opencv\WhatsApp Image 2025-12-16 at 9.17.25 PM.jpeg")
if img is None:
    raise ValueError("Image not found")

orig = img.copy()

# =========================================================
# 2. SHADOW NORMALIZATION (HSV)
# =========================================================


# =========================================================
# 3. GRAYSCALE
# =========================================================
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# =========================================================
# 4. VALLEY (TROUGH) ENHANCEMENT
# =========================================================
kernel = cv.getStructuringElement(cv.MORPH_RECT, (21, 21))
blackhat = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, kernel)

# =========================================================
# 5. SEGMENT TROUGHS
# =========================================================
_, trough_mask = cv.threshold(
    blackhat, 0, 255,
    cv.THRESH_BINARY + cv.THRESH_OTSU
)

kernel = np.ones((5, 5), np.uint8)
trough_mask = cv.morphologyEx(trough_mask, cv.MORPH_OPEN, kernel, iterations=2)

# =========================================================
# 6. SKELETONIZATION (CENTERLINES)
# =========================================================
skel = skeletonize(trough_mask // 255)
skel = (skel.astype(np.uint8) * 255)

# =========================================================
# 7. EXTRACT SKELETON POINTS
# =========================================================
ys, xs = np.where(skel > 0)
points = np.column_stack((xs, ys))

if len(points) < 50:
    raise RuntimeError("Not enough trough points detected")

# =========================================================
# 8. ESTIMATE DOMINANT ORIENTATION
# =========================================================
vx, vy, _, _ = cv.fitLine(points, cv.DIST_L2, 0, 0.01, 0.01)
vx, vy = float(vx), float(vy)

theta = np.arctan2(vy, vx)

# normal (perpendicular to troughs)
normal = np.array([-np.sin(theta), np.cos(theta)])

# =========================================================
# 9. PROJECT POINTS ON NORMAL
# =========================================================
projections = points @ normal
projections = np.sort(projections)

# =========================================================
# 10. CLUSTER PROJECTIONS → ONE CLUSTER PER TROUGH
# =========================================================
THRESH = 15  # px, adjust if needed

clusters = []
current = [projections[0]]

for p in projections[1:]:
    if abs(p - current[-1]) < THRESH:
        current.append(p)
    else:
        clusters.append(current)
        current = [p]

clusters.append(current)

# trough centers
centers = np.array([np.mean(c) for c in clusters])

# trough spacing
distances = np.diff(centers)

print("\nMeasured trough spacings (pixels):")
for d in distances:
    print(f"{d:.2f}")

# =========================================================
# 11. VISUALIZATION (CLEAR & CHECKABLE)
# =========================================================
vis = orig.copy()

# draw skeleton (thick so visible)
for x, y in zip(xs, ys):
    cv.circle(vis, (x, y), 1, (0, 255, 0), -1)

# reference origin (image center)
h_img, w_img = vis.shape[:2]
origin = np.array([w_img // 2, h_img // 2])

# draw spacing lines + labels
for i in range(len(centers) - 1):
    p1 = origin + centers[i] * normal
    p2 = origin + centers[i + 1] * normal

    p1 = tuple(p1.astype(int))
    p2 = tuple(p2.astype(int))

    cv.line(vis, p1, p2, (255, 0, 0), 2)

    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    cv.putText(
        vis,
        f"{distances[i]:.1f}px",
        mid,
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2
    )

# =========================================================
# 12. SHOW RESULT
# =========================================================
plt.figure(figsize=(10, 10))
plt.imshow(cv.cvtColor(vis, cv.COLOR_BGR2RGB))
plt.title("Sand troughs (green) with measured spacing (red)")
plt.axis("off")
plt.show()
