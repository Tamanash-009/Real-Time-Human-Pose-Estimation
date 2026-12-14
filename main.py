from concurrent.futures import ThreadPoolExecutor
from math import cos, sin
import time

import cv2
import numpy as np

from curl_counter import CurlCounter

WINDOW = "Pose Studio"
MINT = (191, 251, 120)
INK = (30, 24, 16)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def intro(seconds, caption):
    frame = np.full((420, 720, 3), INK, dtype=np.uint8)
    for x in range(0, 720, 24):
        for y in range(0, 420, 24):
            cv2.circle(frame, (x, y), 1, (52, 45, 33), -1)
    center = (360, 145)
    phase = int(seconds * 95) % 360
    cv2.circle(frame, center, 76, (71, 64, 47), 1, cv2.LINE_AA)
    cv2.ellipse(frame, center, (76, 76), phase, 0, 95, MINT, 2, cv2.LINE_AA)
    angle = .75 + .85 * cos(seconds * 3)
    elbow = (358, 169)
    wrist = (358 + int(51 * sin(angle)), 169 - int(51 * cos(angle)))
    joints = [(319, 144), elbow, wrist]
    for a, b in zip(joints, joints[1:]):
        cv2.line(frame, a, b, MINT, 5, cv2.LINE_AA)
    for point in joints:
        cv2.circle(frame, point, 9, MINT, -1, cv2.LINE_AA)
        cv2.circle(frame, point, 4, INK, -1, cv2.LINE_AA)
    for text, y, size, color in [("POSE  STUDIO", 290, 1.2, (251, 249, 244)),
                                  (caption, 335, .6, MINT)]:
        width = cv2.getTextSize(text, FONT, size, 2)[0][0]
        cv2.putText(frame, text, ((720-width)//2, y), FONT, size, color, 2, cv2.LINE_AA)
    return frame


def prepare():
    from pose_detector import PoseDetector
    return PoseDetector(detection_con=0.5, track_con=0.5)


def main():
    detector = cap = None
    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            model = worker.submit(prepare)
            cancelled = False
            while not model.done():
                cv2.imshow(WINDOW, intro(time.monotonic()-started, "Loading body tracking"))
                if cv2.waitKey(24) & 0xFF in (27, ord("q")):
                    cancelled = True
                    break
            detector = model.result()
            if cancelled:
                return
        cv2.imshow(WINDOW, intro(time.monotonic()-started, "Opening camera"))
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cv2.imshow(WINDOW, intro(0, "Camera unavailable. Press any key to exit."))
            cv2.waitKey(0)
            return
        track(cap, detector)
    finally:
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.pose.close()
        cv2.destroyAllWindows()


def track(cap, detector):
    # Used for calculating Frames Per Second (FPS)
    pTime = time.time()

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
                    cv2.FONT_HERSHEY_SIMPLEX, 1, MINT, 2)

        # Display current mode status (bottom left)
        modes_text = ["Mode: Skeleton+Angles", "Mode: Skeleton", "Mode: Landmarks Only"]
        cv2.putText(img, modes_text[display_mode], (20, img.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, MINT, 2)

        # Render output
        cv2.imshow(WINDOW, img)

        # Handle key controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):  # Quit
            break
        elif key == ord('r'):
            counter = CurlCounter()
        elif key == ord('m'):  # Switch mode
            display_mode = (display_mode + 1) % 3


if __name__ == "__main__":
    main()
