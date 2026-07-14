import cv2
import numpy as np

def do_canny(frame):
    """Converts image frame to grayscale, applies blur, and extracts edges."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 50, 150)
    return canny

def do_segment(frame):
    """Masks out everything outside the driving lane area."""
    height, width = frame.shape[:2]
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

def generate_simulation_frame(step):
    """Generates a dynamic frame simulating a moving road with swaying lanes."""
    height, width = 540, 960
    img = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Calculate a horizontal offset using a sine wave to simulate gentle steering curves
    offset = int(40 * np.sin(step * 0.05))
    
    # 1. Draw moving dark gray road surface
    road_poly = np.array([
        [(100, height), (width - 100, height), 
         (width // 2 + 60 + offset, int(height * 0.6)), 
         (width // 2 - 60 + offset, int(height * 0.6))]
    ], dtype=np.int32)
    cv2.fillPoly(img, road_poly, (70, 70, 70))
    
    # 2. Draw moving left lane line
    cv2.line(img, (200, height), (width // 2 - 20 + offset, int(height * 0.6)), (255, 255, 255), 14)
    
    # 3. Draw moving right lane line
    cv2.line(img, (width - 200, height), (width // 2 + 20 + offset, int(height * 0.6)), (255, 255, 255), 14)
    
    return img

# --- Main Video Processing Loop ---
if __name__ == "__main__":
    print("Starting Live Autonomous Lane Tracking Simulation...")
    print("Press 'q' in the video window to stop the simulation.")
    
    step = 0
    while True:
        # 1. Generate the next simulated frame of the road
        frame = generate_simulation_frame(step)
        step += 1
        
        # Step A: Run Canny Edge Detection
        canny_edges = do_canny(frame)
        
        # Step B: Crop the region of interest
        isolated_lanes = do_segment(canny_edges)
        
        # Step C: Hough Transform Line Detection
        raw_lines = cv2.HoughLinesP(isolated_lanes, 2, np.pi/180, 50, np.array([]), minLineLength=20, maxLineGap=10)
        
        # Step D: Average left and right lane math
        averaged_lines = get_averaged_lines(frame, raw_lines)
        
        # Step E: Overlay the green tracking graphics onto the live frame
        lane_overlay = display_lines(frame, averaged_lines)
        final_output = cv2.addWeighted(frame, 0.8, lane_overlay, 1.0, 0.0)
        
        # 2. Display the live video feed
        cv2.imshow("Autonomous Vehicle Vision - Real-Time Tracking", final_output)
        
        # Break the loop if the user presses the 'q' key
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break
            
    cv2.destroyAllWindows()
    print("Simulation completed successfully!")