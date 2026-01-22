import cv2 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time

# Read images
img1 = cv2.imread('img1.png')
img2 = cv2.imread('img2.png')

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
print("all corners",all_corners)
# Find bounding box
[x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
[x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

# Create translation matrix
translation_dist = [-x_min, -y_min]
H_translation = np.array([[1, 0, translation_dist[0]], 
                          [0, 1, translation_dist[1]], 
                          [0, 0, 1]])
#draw all corners
plt.figure()
plt.subplot(2, 2, 1)
plt.scatter(all_corners[:,0,0], all_corners[:,0,1], c='red')
plt.title("All Corners before Translation")
plt.gca().invert_yaxis()

transformed_corners2 = cv2.perspectiveTransform(corners_img2, H_translation)

all_corners = np.concatenate((transformed_corners, transformed_corners2), axis=0)
print("all corners",all_corners)
#draw all corners
plt.figure()
plt.subplot(2, 2, 2)
plt.scatter(all_corners[:,0,0], all_corners[:,0,1], c='red')
plt.title("All Corners after Translation")
plt.gca().invert_yaxis()
plt.show()
transformed_corners2 = cv2.perspectiveTransform(corners_img2, H_translation)
# Calculate output size
# output_width = x_max - x_min
# output_height = y_max - y_min

# print(f"Initial panorama size: {output_width} x {output_height}")

# # Warp img1 to panorama space
# warped_img1 = cv2.warpPerspective(img1, H_translation.dot(H), 
#                                    (output_width, output_height))

# # Create a mask for warped img1
# mask1 = cv2.warpPerspective(np.ones((h1, w1), dtype=np.float32), 
#                             H_translation.dot(H), 
#                             (output_width, output_height))

# # Create canvas for img2 and its mask
# canvas_img2 = np.zeros((output_height, output_width, 3), dtype=img2.dtype)
# mask2 = np.zeros((output_height, output_width), dtype=np.float32)

# # Place img2 in the canvas
# y_start = translation_dist[1]
# y_end = translation_dist[1] + h2
# x_start = translation_dist[0]
# x_end = translation_dist[0] + w2

# canvas_img2[y_start:y_end, x_start:x_end] = img2
# mask2[y_start:y_end, x_start:x_end] = 1.0

# # Apply distance transform to both masks
# dist1 = cv2.distanceTransform((mask1 > 0).astype(np.uint8), 
#                               cv2.DIST_L2, 5)
# dist2 = cv2.distanceTransform((mask2 > 0).astype(np.uint8), 
#                               cv2.DIST_L2, 5)

# # Normalize distances to create blend weights
# blend_weight1 = dist1 / (dist1 + dist2 + 1e-10)
# blend_weight2 = dist2 / (dist1 + dist2 + 1e-10)

# # Expand weights to 3 channels
# blend_weight1 = np.stack([blend_weight1] * 3, axis=2)
# blend_weight2 = np.stack([blend_weight2] * 3, axis=2)

# # Blend the images
# panorama = (warped_img1.astype(np.float32) * blend_weight1 + 
#             canvas_img2.astype(np.float32) * blend_weight2)
# panorama = panorama.astype(np.uint8)

# # Create combined mask
# combined_mask = np.maximum(mask1, mask2)

# # ===========================================================================
# # METHOD 1: LARGEST INSCRIBED RECTANGLE
# # Find the largest rectangle that fits entirely within the valid region
# # ===========================================================================

# def find_largest_rectangle(mask):
#     """
#     Find the largest inscribed rectangle in the valid (non-zero) region of the mask.
#     Uses a scanline approach to find rectangles at each row.
#     """
#     print("Finding largest inscribed rectangle...")
#     print("binary_mask shape: ", mask.shape)
#     binary_mask = (mask > 0).astype(np.uint8)
#     print("binary_mask after threshold shape: ", binary_mask.shape)
#     print("some portion of binary_mask: ", binary_mask[0:5, 0:5])

#     height, width = binary_mask.shape
    
#     # For each row, find the leftmost and rightmost valid pixels
#     left_bounds = np.zeros(height, dtype=np.int32)
#     right_bounds = np.zeros(height, dtype=np.int32)
#     valid_rows = []
    
#     for y in range(height):
#         row = binary_mask[y, :]
#         valid_pixels = np.where(row > 0)[0]
#         if len(valid_pixels) > 0:
#             left_bounds[y] = valid_pixels[0]    #first valid pixel
#             right_bounds[y] = valid_pixels[-1]  #last valid pixel
#             valid_rows.append(y)
#         else:
#             left_bounds[y] = width
#             right_bounds[y] = -1
    
#     if len(valid_rows) == 0:
#         return None
    
#     # Find the largest rectangle
#     max_area = 0
#     best_rect = None
    
#     y_min_valid = valid_rows[0]
#     y_max_valid = valid_rows[-1]
    
#     # Try all possible top edges
#     for top in range(y_min_valid, y_max_valid + 1):
#         # Find the maximum left and minimum right for all rows from top downward
#         left_max = left_bounds[top]
#         right_min = right_bounds[top]
        
#         for bottom in range(top, y_max_valid + 1):
#             # Update constraints
#             left_max = max(left_max, left_bounds[bottom])
#             right_min = min(right_min, right_bounds[bottom])
            
#             if right_min < left_max:
#                 break
            
#             width_rect = right_min - left_max + 1
#             height_rect = bottom - top + 1
#             area = width_rect * height_rect
            
#             if area > max_area:
#                 max_area = area
#                 best_rect = (left_max, top, right_min + 1, bottom + 1)
    
#     return best_rect

# # Find the largest inscribed rectangle
# rect = find_largest_rectangle(combined_mask)

# if rect is not None:
#     x1, y1, x2, y2 = rect
#     cropped_panorama = panorama[y1:y2, x1:x2]
#     print(f"Largest inscribed rectangle: {x2-x1} x {y2-y1}")
# else:
#     print("Could not find valid rectangle, using simple crop")
#     rows = np.any(combined_mask > 0, axis=1)
#     cols = np.any(combined_mask > 0, axis=0)
#     y1, y2 = np.where(rows)[0][[0, -1]]
#     x1, x2 = np.where(cols)[0][[0, -1]]
#     cropped_panorama = panorama[y1:y2+1, x1:x2+1]

# # Display results
# plt.figure(figsize=(20, 10))

# plt.subplot(2, 2, 1)
# plt.title("Panorama (Before Cropping)")
# plt.imshow(panorama)
# plt.axis('off')

# plt.subplot(2, 2, 2)
# plt.title("Combined Mask")
# plt.imshow(combined_mask, cmap='gray')
# if rect:
#     x1, y1, x2, y2 = rect
#     plt.plot([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1], 'r-', linewidth=2, label='Crop Rectangle')
#     plt.legend()
# plt.axis('off')

# plt.subplot(2, 2, 3)
# plt.title("Cropped Panorama (Largest Rectangle)")
# plt.imshow(cropped_panorama)
# plt.axis('off')

# plt.subplot(2, 2, 4)
# plt.title("Final Result (Sharpened)")
# blur = cv2.GaussianBlur(cropped_panorama, (0, 0), sigmaX=1.5)
# sharpened = cv2.addWeighted(cropped_panorama, 1.5, blur, -0.5, 0)
# plt.imshow(sharpened)
# plt.axis('off')

# plt.tight_layout()
# plt.show()

# print(f"Final panorama size: {cropped_panorama.shape[1]} x {cropped_panorama.shape[0]}")