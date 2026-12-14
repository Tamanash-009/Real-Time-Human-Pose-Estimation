from curl_counter import CurlCounter
import cv2
import time
from pose_detector import PoseDetector

def main():
    # Capture from default webcam (index 0). Change to a file path for video files.
    cap = cv2.VideoCapture(0)
    
    # Handle camera errors gracefully
    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return
        
    # Set up our MediaPipe Pose detector
    detector = PoseDetector(detection_con=0.5, track_con=0.5)
    
    # Used for calculating Frames Per Second (FPS)
    pTime = 0
    
    # Visualization states
    # 0: Full skeleton + angles (Default mode)
    # 1: Full skeleton
    # 2: Only landmarks
    counter = CurlCounter()
    display_mode = 0  

    print("--- Controls ---")
    print("Press 'q' to quit.")
    print("Press 'm' to switch display modes.")
    print("----------------")

    while True:
        success, img = cap.read()
        if not success:
            print("Error: Failed to capture frame or end of video stream.")
            break
            
        # Optional: Mirror the image for a more natural webcam experience
        img = cv2.flip(img, 1)

        # Process the pose for the current frame
        img = detector.find_pose(img)
        
        # Extract landmark positions
        # lmList format: [id, cx, cy, z, visibility]
        lmList = detector.get_landmark_positions(img)
        
        # Draw landmarks based on the current visualization mode
        show_skeleton = (display_mode == 0 or display_mode == 1)
        img = detector.draw_landmarks(img, show_skeleton=show_skeleton)
        
        visible = len(lmList) > 16 and all(lmList[i][4] >= 0.6 for i in (12, 14, 16))
        angle = detector.find_angle(img, 12, 14, 16, draw=display_mode == 0) if visible else None
        counter.update(angle)
        prompt = counter.phase if visible else "Show right arm"
        cv2.rectangle(img, (12, 64), (min(img.shape[1], 355), 150), (32, 25, 21), -1)
        cv2.putText(img, f"REPS  {counter.count:02}   /   {prompt}", (24, 99),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.67, (194, 255, 119), 2, cv2.LINE_AA)
        cv2.putText(img, "RIGHT ARM    R  Reset", (24, 132),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (222, 222, 222), 1, cv2.LINE_AA)

        # Calculate FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        
        # Display FPS on screen (top left)
        cv2.putText(img, f"FPS: {int(fps)}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Display current mode status (bottom left)
        modes_text = ["Mode: Skeleton+Angles", "Mode: Skeleton", "Mode: Landmarks Only"]
        cv2.putText(img, modes_text[display_mode], (20, img.shape[0] - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Render output
        cv2.imshow("Pose Estimation", img)
        
        # Handle key controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # Quit
            break
        elif key == ord('r'):
            counter = CurlCounter()
        elif key == ord('m'):  # Switch mode
            display_mode = (display_mode + 1) % 3

    # Clean up resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
