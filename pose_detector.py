import cv2
import mediapipe as mp
import math

class PoseDetector:
    """
    A MediaPipe wrapper class for human pose detection.
    """
    def __init__(self, mode=False, complexity=1, smooth_landmarks=True,
                 enable_segmentation=False, smooth_segmentation=True,
                 detection_con=0.5, track_con=0.5):
        # Initialize configuration parameters
        self.mode = mode
        self.complexity = complexity
        self.smooth_landmarks = smooth_landmarks
        self.enable_segmentation = enable_segmentation
        self.smooth_segmentation = smooth_segmentation
        self.detection_con = detection_con
        self.track_con = track_con
        
        # Initialize MediaPipe Pose solution
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=self.mode,
            model_complexity=self.complexity,
            smooth_landmarks=self.smooth_landmarks,
            enable_segmentation=self.enable_segmentation,
            smooth_segmentation=self.smooth_segmentation,
            min_detection_confidence=self.detection_con,
            min_tracking_confidence=self.track_con
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Custom drawing specs for joints and connections
        self.landmark_spec = self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2)
        self.connection_spec = self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
        
        # Highlight specs for key joints (Shoulders, Elbows, Hips, Knees)
        self.highlight_spec = self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=3, circle_radius=4)
        
        # Key joints indices based on MediaPipe Pose topology
        self.key_joints = [
            11, 12, # Shoulders
            13, 14, # Elbows
            23, 24, # Hips
            25, 26  # Knees
        ]
        
        self.results = None
        self.lm_list = []

    def find_pose(self, frame):
        """
        Processes the frame to detect human pose.
        Args:
            frame: the BGR image from OpenCV
        Returns:
            frame: unchanged frame (pose results are stored in self.results)
        """
        # Convert BGR to RGB as required by MediaPipe
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Avoid unnecessary recomputations by setting static_image_mode to False (default)
        self.results = self.pose.process(img_rgb)
        return frame
        
    def draw_landmarks(self, frame, draw=True, show_skeleton=True):
        """
        Draws the skeletal connections and landmarks on the frame.
        Args:
            frame: input image
            draw: whether to draw anything at all
            show_skeleton: whether to connect landmarks or just show points
        Returns:
            frame: image with overlaid landmarks
        """
        if self.results and self.results.pose_landmarks and draw:
            if show_skeleton:
                # Draw both full connections and landmarks
                self.mp_draw.draw_landmarks(
                    frame, 
                    self.results.pose_landmarks, 
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.landmark_spec,
                    connection_drawing_spec=self.connection_spec
                )
            else:
                # Draw only landmarks without connection lines
                self.mp_draw.draw_landmarks(
                    frame, 
                    self.results.pose_landmarks,
                    landmark_drawing_spec=self.landmark_spec,
                    connection_drawing_spec=None
                )
            
            # Highlight key joints (shoulders, elbows, knees, hips)
            for id in self.key_joints:
                lm = self.results.pose_landmarks.landmark[id]
                h, w, c = frame.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                
                # Only draw highlight if the key point is reasonably visible
                if lm.visibility > 0.5:
                    cv2.circle(frame, (cx, cy), self.highlight_spec.circle_radius, 
                               self.highlight_spec.color, self.highlight_spec.thickness)

        return frame

    def get_landmark_positions(self, frame):
        """
        Extracts coordinate values for all detected landmarks.
        Args:
            frame: input image (used to calculate absolute pixel coordinates)
        Returns:
            lm_list: List of lists in format [id, cx, cy, z, visibility]
        """
        self.lm_list = []
        if self.results and self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = frame.shape
                # Compute absolute pixel coordinates
                cx, cy = int(lm.x * w), int(lm.y * h)
                self.lm_list.append([id, cx, cy, lm.z, lm.visibility])
        return self.lm_list

    def find_angle(self, frame, p1, p2, p3, draw=True):
        """
        Calculates and optionally visualizes the angle between 3 points.
        p1, p2, p3 are landmark indices. p2 serves as the vertex.
        Args:
            frame: input image
            p1: index of first landmark
            p2: index of second landmark (vertex)
            p3: index of third landmark
            draw: whether to visualize the angle on the frame
        Returns:
            angle: calculated internal angle in degrees
        """
        if len(self.lm_list) != 0:
            # Get coordinates for the three points
            x1, y1 = self.lm_list[p1][1], self.lm_list[p1][2]
            x2, y2 = self.lm_list[p2][1], self.lm_list[p2][2]
            x3, y3 = self.lm_list[p3][1], self.lm_list[p3][2]

            # Calculate the angle using atan2
            angle = math.degrees(math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2))
            
            # Normalize angle to be positive
            if angle < 0:
                angle += 360
            
            # We usually care about the internal angle (0 to 180 degrees)
            if angle > 180:
                angle = 360 - angle

            if draw:
                # Draw lines connecting the 3 points
                cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 3)
                cv2.line(frame, (x3, y3), (x2, y2), (255, 255, 255), 3)
                
                # Draw target circles on the 3 points
                cv2.circle(frame, (x1, y1), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(frame, (x1, y1), 10, (0, 0, 255), 2)
                cv2.circle(frame, (x2, y2), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(frame, (x2, y2), 10, (0, 0, 255), 2)
                cv2.circle(frame, (x3, y3), 5, (0, 0, 255), cv2.FILLED)
                cv2.circle(frame, (x3, y3), 10, (0, 0, 255), 2)
                
                # Render the angle text near the vertex
                cv2.putText(frame, f"{int(angle)}", (x2 - 50, y2 + 50), 
                            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
                            
            return angle
        return None
