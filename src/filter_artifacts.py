import numpy as np
import cv2

def create_tissue_mask(image_rgb, threshold_hsv=(20, 255), otsu_blur_kernel=(5, 5)):
    """HSV and Otsu segmentation for tissue masking."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    _, binary = cv2.threshold(hsv[:, :, 1], threshold_hsv[0], threshold_hsv[1], cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary > 0

def detect_pen_or_blur(patch_rgb, blur_std_thresh=50.0):
    """Detects pen marks or out-of-focus blur regions."""
    gray = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < blur_std_thresh:
        return True # Blurred
    hsv = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2HSV)
    # Pen mask: High saturation with specific hues
    pen_mask = (hsv[:,:,1] > 150) & ((hsv[:,:,0] < 20) | (hsv[:,:,0] > 130))
    if np.mean(pen_mask) > 0.05:
        return True # Pen detected
    return False
