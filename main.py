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
        
        # Determine and draw specific posture features if landmarks exist
        if len(lmList) != 0 and display_mode == 0:
            # Example: Track right arm curl (shoulder: 12, elbow: 14, wrist: 16)
            # Find the internal angle
            right_arm_angle = detector.find_angle(img, 12, 14, 16, draw=True)
            
            # Posture detection logic based on the right arm angle
            if right_arm_angle is not None:
                posture_status = "Resting"
                if right_arm_angle < 50:
                    posture_status = "Curl: UP"
                elif right_arm_angle > 140:
                    posture_status = "Curl: DOWN"
                
                # Display the posture detection status on screen
                cv2.putText(img, f"Right Arm: {posture_status}", (20, 100), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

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
        elif key == ord('m'):  # Switch mode
            display_mode = (display_mode + 1) % 3

    # Clean up resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
