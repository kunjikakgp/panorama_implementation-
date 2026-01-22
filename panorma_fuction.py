import cv2
import numpy as np
import matplotlib.pyplot as plt

def panorama(img1_path, img2_path):

    # =========================
    # Read images
    # =========================
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    if img1 is None or img2 is None:
        raise ValueError("Image not loaded. Check paths.")

    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    # =========================
    # ORB feature detection
    # =========================
    orb = cv2.ORB_create(nfeatures=2000)
    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    # =========================
    # Feature matching
    # =========================
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)
    good_matches = matches[:50]

    # =========================
    # Homography
    # =========================
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    # =========================
    # Image dimensions
    # =========================
    h1, w1, _ = img1.shape
    h2, w2, _ = img2.shape

    # =========================
    # Transform corners
    # =========================
    corners_img1 = np.float32([[0,0], [0,h1], [w1,h1], [w1,0]]).reshape(-1,1,2)
    transformed_corners = cv2.perspectiveTransform(corners_img1, H)

    corners_img2 = np.float32([[0,0], [0,h2], [w2,h2], [w2,0]]).reshape(-1,1,2)
    all_corners = np.concatenate((transformed_corners, corners_img2), axis=0)

    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    # =========================
    # Translation
    # =========================
    translation_dist = [-x_min, -y_min]

    H_translation = np.array([
        [1, 0, translation_dist[0]],
        [0, 1, translation_dist[1]],
        [0, 0, 1]
    ])

    output_width = x_max - x_min
    output_height = y_max - y_min

    print(f"Initial panorama size: {output_width} x {output_height}")

    # =========================
    # Warp image 1
    # =========================
    warped_img1 = cv2.warpPerspective(
        img1,
        H_translation.dot(H),
        (output_width, output_height)
    )

    mask1 = cv2.warpPerspective(
        np.ones((h1, w1), dtype=np.float32),
        H_translation.dot(H),
        (output_width, output_height)
    )

    # =========================
    # Place image 2
    # =========================
    canvas_img2 = np.zeros((output_height, output_width, 3), dtype=img2.dtype)
    mask2 = np.zeros((output_height, output_width), dtype=np.float32)

    y_start = translation_dist[1]
    y_end = y_start + h2
    x_start = translation_dist[0]
    x_end = x_start + w2

    canvas_img2[y_start:y_end, x_start:x_end] = img2
    mask2[y_start:y_end, x_start:x_end] = 1.0

    # =========================
    # Distance transform blending
    # =========================
    dist1 = cv2.distanceTransform((mask1 > 0).astype(np.uint8), cv2.DIST_L2, 5)
    dist2 = cv2.distanceTransform((mask2 > 0).astype(np.uint8), cv2.DIST_L2, 5)

    blend_weight1 = dist1 / (dist1 + dist2 + 1e-10)
    blend_weight2 = dist2 / (dist1 + dist2 + 1e-10)

    blend_weight1 = np.stack([blend_weight1]*3, axis=2)
    blend_weight2 = np.stack([blend_weight2]*3, axis=2)

    panorama = (
        warped_img1.astype(np.float32) * blend_weight1 +
        canvas_img2.astype(np.float32) * blend_weight2
    ).astype(np.uint8)

    combined_mask = np.maximum(mask1, mask2)

    # =========================
    # Crop valid region
    # =========================
    rows = np.any(combined_mask > 0, axis=1)
    cols = np.any(combined_mask > 0, axis=0)

    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]

    cropped_panorama = panorama[y1:y2+1, x1:x2+1]

    # =========================
    # Sharpen
    # =========================
    blur = cv2.GaussianBlur(cropped_panorama, (0, 0), sigmaX=1.5)
    sharpened = cv2.addWeighted(cropped_panorama, 1.5, blur, -0.5, 0)

    # =========================
    # Display
    # =========================
    plt.figure(figsize=(18, 8))
    plt.imshow(sharpened)
    plt.axis("off")
    plt.show()

    print(f"Final panorama size: {cropped_panorama.shape[1]} x {cropped_panorama.shape[0]}")

    return sharpened


# =========================
# CALL FUNCTION
# =========================
panorama("img5.png", "img6.png")
