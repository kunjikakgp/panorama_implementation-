import cv2 
import numpy as np
import matplotlib.pyplot as plt

# Read images
img1 = cv2.imread('img3.png')
img2 = cv2.imread('img4.png')

if img1 is None or img2 is None:
    raise ValueError("Image not loaded. Check paths.")

img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

# Detect features using ORB
orb = cv2.ORB_create(nfeatures=2000)
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

# Match features
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)
matches = sorted(matches, key=lambda x: x.distance)
good_matches = matches[:50]

# Compute homography
src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1,1,2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1,1,2)
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

# Get image dimensions
h1, w1, _ = img1.shape
h2, w2, _ = img2.shape

# Transform corners of img1
corners_img1 = np.float32([[0,0], [0,h1], [w1,h1], [w1,0]]).reshape(-1,1,2)
transformed_corners = cv2.perspectiveTransform(corners_img1, H)

# Combine all corners
corners_img2 = np.float32([[0,0], [0,h2], [w2,h2], [w2,0]]).reshape(-1,1,2)

all_corners = np.concatenate((transformed_corners, corners_img2), axis=0)
# Find bounding box
[x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
[x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

# Create translation matrix
translation_dist = [-x_min, -y_min]
H_translation = np.array([[1, 0, translation_dist[0]], 
                          [0, 1, translation_dist[1]], 
                          [0, 0, 1]])

# Calculate output size
output_width = x_max - x_min
output_height = y_max - y_min

corners_img2_translated = cv2.perspectiveTransform(
    corners_img2,
    H_translation
)
all_corners = np.concatenate((transformed_corners, corners_img2_translated), axis=0)

print(f"Initial panorama size: {output_width} x {output_height}")

# Warp img1 to panorama space
warped_img1 = cv2.warpPerspective(img1, H_translation.dot(H), 
                                   (output_width, output_height))

# Create a mask for warped img1
mask1 = cv2.warpPerspective(np.ones((h1, w1), dtype=np.float32), 
                            H_translation.dot(H), 
                            (output_width, output_height))

# Create canvas for img2 and its mask
canvas_img2 = np.zeros((output_height, output_width, 3), dtype=img2.dtype)
mask2 = np.zeros((output_height, output_width), dtype=np.float32)

# Place img2 in the canvas
y_start = translation_dist[1]
y_end = translation_dist[1] + h2
x_start = translation_dist[0]
x_end = translation_dist[0] + w2

canvas_img2[y_start:y_end, x_start:x_end] = img2
mask2[y_start:y_end, x_start:x_end] = 1.0

# Apply distance transform to both masks
dist1 = cv2.distanceTransform((mask1 > 0).astype(np.uint8), 
                              cv2.DIST_L2, 5)
dist2 = cv2.distanceTransform((mask2 > 0).astype(np.uint8), 
                              cv2.DIST_L2, 5)

# Normalize distances to create blend weights
blend_weight1 = dist1 / (dist1 + dist2 + 1e-10)
blend_weight2 = dist2 / (dist1 + dist2 + 1e-10)

# Expand weights to 3 channels
blend_weight1 = np.stack([blend_weight1] * 3, axis=2)
blend_weight2 = np.stack([blend_weight2] * 3, axis=2)

# Blend the images
panorama = (warped_img1.astype(np.float32) * blend_weight1 + 
            canvas_img2.astype(np.float32) * blend_weight2)
panorama = panorama.astype(np.uint8)

# Create combined mask (union of both masks)
combined_mask = np.maximum(mask1, mask2)

# Find the bounding box of valid (non-black) regions
rows = np.any(combined_mask > 0, axis=1)
cols = np.any(combined_mask > 0, axis=0)

if not np.any(rows) or not np.any(cols):
    print("Warning: No valid region found!")
    y_min_crop, y_max_crop = 0, output_height
    x_min_crop, x_max_crop = 0, output_width
else:
    y_min_crop, y_max_crop = np.where(rows)[0][[0, -1]]
    x_min_crop, x_max_crop = np.where(cols)[0][[0, -1]]

#Get top and bottom  points
all_corners = all_corners.reshape(-1, 2)
print("all corners",all_corners)
top_points=all_corners[np.argsort(all_corners[:, 1])][:2]
bottom_points=all_corners[np.argsort(all_corners[:, 1])][-2:]
print("top points",top_points)
print("bottom points",bottom_points)
#get tl,bl,tr,br
print("shape",bottom_points)
bl = bottom_points[np.argsort(bottom_points[:,0])][0]
br = bottom_points[np.argsort(bottom_points[:,0])][1]
tl = top_points[np.argsort(top_points[:,0])][0]
tr= top_points[np.argsort(top_points[:,0])][1]

left=int(max(tl[0],bl[0]))+translation_dist[0]
right=int(min(tr[0],br[0]))+translation_dist[0]
top=int(max(tl[1],tr[1])) + translation_dist[1]
bottom=int(min(bl[1],br[1])) +translation_dist[1]
print(f"Cropping to: left={left}, right={right}, top={top}, bottom={bottom}")
# Crop the panorama to remove black regions
cropped_panorama = panorama[top:bottom, left:right]
print(f"Cropped panorama size: {cropped_panorama.shape[1]} x {cropped_panorama.shape[0]}")

import matplotlib.patches as patches

# Visualize cropping rectangle on panorama
fig, ax = plt.subplots(figsize=(16, 10))
ax.imshow(panorama)

rect = patches.Rectangle(
    (left, top),                # (x, y)
    right - left,               # width
    bottom - top,               # height
    linewidth=3,
    edgecolor='red',
    facecolor='none'
)

ax.add_patch(rect)
ax.set_title("Panorama with Cropping Rectangle (RED)")
ax.axis('off')
plt.show()

# Display results
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

axes[0].imshow(panorama)
axes[0].set_title("Blended Panorama (Before Cropping)")
axes[0].axis('off')

axes[1].imshow(cropped_panorama)
axes[1].set_title("Final Cropped & Aligned Panorama")
axes[1].axis('off')

plt.tight_layout()
plt.show()

# Show final result in larger view
plt.figure(figsize=(16, 10))
plt.imshow(cropped_panorama)
plt.title("Final Panorama")
plt.axis('off')
plt.show()