import cv2
import numpy as np

def do_canny(frame):
    # Convert to grayscale and apply blur to smooth out pixel noise
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Binary thresholding via Canny edge mapping
    return cv2.Canny(blur, 50, 150)

def do_segment(frame):
    height, width = frame.shape[:2]
    # Restrict processing to the driving field triangular window
    polygons = np.array([
        [(50, height), (width - 50, height), (int(width * 0.5), int(height * 0.55))]
    ], dtype=np.int32)
    
    mask = np.zeros_like(frame)
    cv2.fillPoly(mask, polygons, 255)
    return cv2.bitwise_and(frame, mask)

def calculate_coordinates(frame, parameters):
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
            
            # Drop horizontal noise lines that mess up lane tracking
            if abs(slope) < 0.3:
                continue
                
            if slope < 0:
                left_fit.append((slope, intercept))
            else:
                right_fit.append((slope, intercept))
                
    averaged_lines = []
    if len(left_fit) > 0:
        left_fit_average = np.average(left_fit, axis=0)
        averaged_lines.append(calculate_coordinates(frame, left_fit_average))
    else:
        averaged_lines.append(None) # Left lane missing flag
        
    if len(right_fit) > 0:
        right_fit_average = np.average(right_fit, axis=0)
        averaged_lines.append(calculate_coordinates(frame, right_fit_average))
    else:
        averaged_lines.append(None) # Right lane missing flag
        
    return averaged_lines

def draw_driving_corridor(frame, averaged_lines):
    """Draws a solid transparent green zone between the detected lanes."""
    overlay = np.zeros_like(frame)
    
    # Verify both left and right lane coordinates exist
    if averaged_lines is not None and averaged_lines[0] is not None and averaged_lines[1] is not None:
        xl1, yl1, xl2, yl2 = averaged_lines[0]
        xr1, yr1, xr2, yr2 = averaged_lines[1]
        
        # Define polygon coordinates for the drivable lane space
        pts = np.array([
            [xl1, yl1], [xl2, yl2], 
            [xr2, yr2], [xr1, yr1]
        ], dtype=np.int32)
        
        # Fill driving polygon with green lane overlay
        cv2.fillPoly(overlay, [pts], (0, 255, 0))
        # Highlight lane boundary borders with solid red paths
        cv2.line(overlay, (xl1, yl1), (xl2, yl2), (0, 0, 255), 8)
        cv2.line(overlay, (xr1, yr1), (xr2, yr2), (0, 0, 255), 8)
        
    return overlay

def draw_telemetry_ui(frame):
    """Adds a modern tech-stack HUD UI onto the stream."""
    # Semi-transparent dashboard backing panel
    cv2.rectangle(frame, (10, 10), (320, 110), (0, 0, 0), -1)
    
    # Status metrics overlays
    cv2.putText(frame, "AV VISION SYSTEM: ACTIVE", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, "TRACKING MODE: OPENCV HOUGH", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "EGO-POSITION: CENTERED", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1, cv2.LINE_AA)

def generate_simulation_frame(step):
    """Generates a dynamic moving road scenario frame using trigonometric curves."""
    height, width = 540, 960
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Calculate curved offset using sine wave logic
    offset = int(50 * np.sin(step * 0.04))
    
    # Road bed polygon mesh
    road_poly = np.array([
        [(80, height), (width - 80, height), 
         (width // 2 + 70 + offset, int(height * 0.6)), 
         (width // 2 - 70 + offset, int(height * 0.6))]
    ], dtype=np.int32)
    cv2.fillPoly(img, road_poly, (60, 60, 60))
    
    # Left lane boundary line
    cv2.line(img, (180, height), (width // 2 - 30 + offset, int(height * 0.6)), (255, 255, 255), 12)
    # Right lane boundary line
    cv2.line(img, (width - 180, height), (width // 2 + 30 + offset, int(height * 0.6)), (255, 255, 255), 12)
    
    return img

# --- Execution Engine ---
if __name__ == "__main__":
    print("Launching Advanced Autonomous Lane Tracking Hud...")
    print("Press 'q' inside the video canvas to terminate window layers.")
    
    step = 0
    while True:
        frame = generate_simulation_frame(step)
        step += 1
        
        # Core Image Processing Blocks
        canny_edges = do_canny(frame)
        isolated_lanes = do_segment(canny_edges)
        
        # Spatial Pixel Line Clustering
        raw_lines = cv2.HoughLinesP(isolated_lanes, 2, np.pi/180, 50, np.array([]), minLineLength=30, maxLineGap=15)
        averaged_lines = get_averaged_lines(frame, raw_lines)
        
        # UI & Graphics Compositing
        corridor_overlay = draw_driving_corridor(frame, averaged_lines)
        final_output = cv2.addWeighted(frame, 1.0, corridor_overlay, 0.4, 0.0)
        draw_telemetry_ui(final_output)
        
        # Frame Refresh Layers
        cv2.imshow("Advanced Autonomous Lane Detection System", final_output)
        
        if cv2.waitKey(25) & 0xFF == ord('q'):
            break
            
    cv2.destroyAllWindows()
    print("Project 1 execution complete.")