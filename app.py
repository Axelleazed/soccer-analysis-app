import cv2
import numpy as np
from ultralytics import YOLO
import torch
from collections import defaultdict

class SoccerDetector:
    def __init__(self, model_path='yolov8s.pt'):
        """Initialize YOLO model for soccer detection with team recognition"""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Using device: {self.device}")
        self.model = YOLO(model_path)
        
        # Team color profiles (RGB)
        self.team_colors = {
            'team1': [(0, 100, 255)],  # Blue
            'team2': [(255, 100, 0)],  # Orange
            'referee': [(255, 255, 255)],  # White
            'goalkeeper': [(0, 255, 255)]  # Cyan
        }
        
        # Track team color profiles dynamically
        self.dynamic_color_profiles = defaultdict(list)
        
    def extract_dominant_color(self, frame, bbox):
        """Extract dominant color from bounding box region"""
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure coordinates are within frame bounds
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        
        # Extract region of interest (upper body for jersey color)
        roi_height = int((y2 - y1) * 0.4)  # Top 40% for jersey
        roi_y1 = y1
        roi_y2 = y1 + roi_height
        
        if roi_y2 > roi_y1:
            roi = frame[roi_y1:roi_y2, x1:x2]
            
            if roi.size > 0:
                # Convert to HSV for better color analysis
                roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                
                # Calculate histogram for hue channel
                hist = cv2.calcHist([roi_hsv], [0], None, [180], [0, 180])
                dominant_hue = np.argmax(hist)
                
                # Convert back to BGR for display
                dominant_color_bgr = cv2.cvtColor(
                    np.uint8([[[dominant_hue, 255, 255]]]), 
                    cv2.COLOR_HSV2BGR
                )[0][0]
                
                return dominant_color_bgr.tolist()
        
        return None
    
    def classify_team_by_color(self, color_bgr):
        """Classify team based on color similarity"""
        if color_bgr is None:
            return 'unknown'
        
        # Convert to numpy array
        color = np.array(color_bgr)
        
        min_distance = float('inf')
        best_team = 'unknown'
        
        for team, team_colors in self.team_colors.items():
            for team_color in team_colors:
                distance = np.linalg.norm(color - np.array(team_color))
                if distance < min_distance:
                    min_distance = distance
                    best_team = team
        
        # If distance is too large, treat as unknown
        if min_distance > 100:
            return 'unknown'
        
        return best_team
    
    def detect_frame(self, frame):
        """Detect players and ball in a single frame with team classification"""
        results = self.model(frame, conf=0.3, classes=[0, 32])  # 0: person, 32: sports ball
        detections = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = int(box.cls[0].cpu().numpy())
                
                if cls == 32:  # ball
                    label = 'ball'
                    team = 'ball'
                else:  # person
                    label = 'player'
                    # Extract dominant color and classify team
                    dominant_color = self.extract_dominant_color(frame, [x1, y1, x2, y2])
                    team = self.classify_team_by_color(dominant_color)
                    
                    # Update dynamic color profiles
                    if dominant_color and team != 'unknown':
                        self.dynamic_color_profiles[team].append(dominant_color)
                        # Keep only last 50 colors for each team
                        if len(self.dynamic_color_profiles[team]) > 50:
                            self.dynamic_color_profiles[team].pop(0)
                
                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(conf),
                    'class': label,
                    'class_id': cls,
                    'team': team
                }
                
                # Add color info for players
                if label == 'player' and dominant_color:
                    detection['dominant_color'] = dominant_color
                    detection['color_bgr'] = dominant_color
                
                detections.append(detection)
        
        return detections, results
    
    def update_team_colors(self, new_colors):
        """Update team color profiles dynamically"""
        for team, colors in new_colors.items():
            if team in self.team_colors:
                self.team_colors[team].extend(colors)
                # Limit to 10 colors per team
                if len(sself.team_colors[team]) > 10:
                    self.team_colors[team] = self.team_colors[team][-10:]
    
    def get_color_statistics(self):
        """Get statistics about detected colors"""
        stats = {}
        for team, colors in self.dynamic_color_profiles.items():
            if colors:
                colors_array = np.array(colors)
                stats[team] = {
                    'count': len(colors),
                    'mean_color': np.mean(colors_array, axis=0).tolist(),
                    'std_color': np.std(colors_array, axis=0).tolist()
                }
        return stats