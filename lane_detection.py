import cv2
import numpy as np
import os

def ensure_test_image():
    """Generates a synthetic road image locally if it does not exist, avoiding 404 errors."""
    filename = "input_road.jpg"
    
    if not os.path.exists(filename):
        print("Generating a local synthetic road image to bypass external network blocks...")
        # Create a blank black canvas (Height: 540, Width: 960)
        height, width = 540, 960
        img = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 1. Draw a dark gray road surface trapezoid
        road_poly = np.array([
            [(100, height), (width - 100, height), (width // 2 + 60, int(height * 0.6)), (width // 2 - 60, int(height * 0.6))]
        ], dtype=np.int32)
        cv2.fillPoly(img, road_poly, (70, 70, 70))
        
        # 2. Draw a solid white left lane line
        cv2.line(img, (200, height), (width // 2 - 20, int(height * 0.6)), (255, 255, 255), 14)
        
        # 3. Draw a solid white right lane line
        cv2.line(img, (width - 200, height), (width // 2 + 20, int(height * 0.6)), (255, 255, 255), 14)
        
        # Save the generated frame locally
        cv2.imwrite(filename, img)
        print("Local test image 'input_road.jpg' created successfully!")

def do_canny(frame):
    """Converts image to grayscale, applies blur, and extracts edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 50, 150)
    return canny

def do_segment(frame):
    """Masks out everything outside the driving lane area."""
    height, width = frame.shape[:2]
    # Define a custom polygon focusing tightly on the lane paths
    polygons = np.array([
        [(50, height), (width - 50, height), (int(width * 0.5), int(height * 0.55))]
    ], dtype=np.int32)
    
    mask = np.zeros_like(frame)
    cv2.fillPoly(mask, polygons, 255)
    segment = cv2.bitwise_and(frame, mask)
    return segment

def calculate_coordinates(frame, parameters):
    """Helper to convert line slope and intercept into image coordinates."""
    slope, intercept = parameters
    height = frame.shape[0]
    
    y1 = height
    y2 = int(height * 0.6)
    
    if slope == 0:
        slope = 0.001
        
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return np.array([x1, y1, x2, y2])

def get_averaged_lines(frame, lines):
    """Groups detected lines into left/right lanes and averages them."""
    left_fit = []
    right_fit = []
    
    if lines is None:
        return None
        
    for line in lines:
        for x1, y1, x2, y2 in line:
            if x2 - x1 == 0:
                continue
            parameters = np.polyfit((x1, x2), (y1, y2), 1)
            slope = parameters[0]
            intercept = parameters[1]
            
            # Left lane has a negative slope, right has positive
            if slope < 0:
                left_fit.append((slope, intercept))
            else:
                right_fit.append((slope, intercept))
                
    averaged_lines = []
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        averaged_lines.append(calculate_coordinates(frame, left_fit_average))
    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        averaged_lines.append(calculate_coordinates(frame, right_fit_average))
        
    return np.array(averaged_lines)

def display_lines(frame, lines):
    """Draws tracking lines onto a separate transparent layer."""
    line_image = np.zeros_like(frame)
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 10)
    return line_image

# --- Main Pipeline Execution ---
if __name__ == "__main__":
    # 1. Verification/Generation of structural grid
    ensure_test_image()
    
    # 2. Read the road image layer
    image = cv2.imread('input_road.jpg')
    
    if image is not None:
        # Step A: Edge Optimization
        canny_edges = do_canny(image)
        
        # Step B: Regional Isolation
        isolated_lanes = do_segment(canny_edges)
        
        # Step C: Hough Transform Line Isolation
        raw_lines = cv2.HoughLinesP(isolated_lanes, 2, np.pi/180, 50, np.array([]), minLineLength=20, maxLineGap=10)
        
        # Step D: Slope Extrapolation
        averaged_lines = get_averaged_lines(image, raw_lines)
        
        # Step E: Blending overlays together
        lane_overlay = display_lines(image, averaged_lines)
        final_output = cv2.addWeighted(image, 0.8, lane_overlay, 1.0, 0.0)
        
        # 3. Output results visually
        print("Displaying results. Click on any image window and press any key to close.")
        cv2.imshow("1. Canny Structural Edges", canny_edges)
        cv2.imshow("2. Cropped Lane Field", isolated_lanes)
        cv2.imshow("3. Final Lane Detection Result", final_output)
        
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        print("Error: Could not process image layer.")