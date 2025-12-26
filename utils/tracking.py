import numpy as np
from collections import defaultdict
from scipy.spatial import distance
import cv2
import math
import json
from datetime import datetime

class TrajectoryTracker:
    def __init__(self, max_distance=50, max_frames_missing=30, video_fps=30, field_calibration=None):
        self.tracks = {}
        self.next_id = 0
        self.max_distance = max_distance
        self.max_frames_missing = max_frames_missing
        self.frame_count = 0
        self.video_fps = video_fps
        self.field_calibration = field_calibration  # Contains field dimensions for real-world conversion
        
        # Statistics storage
        self.player_stats = defaultdict(dict)
        self.team_assignments = {}
        self.ball_possession = {'team1': 0, 'team2': 0, 'neutral': 0}
        
    def update(self, detections):
        """Update tracks with new detections"""
        self.frame_count += 1
        
        # Remove old tracks
        to_remove = []
        for track_id, track in self.tracks.items():
            if self.frame_count - track['last_seen'] > self.max_frames_missing:
                to_remove.append(track_id)
        
        for track_id in to_remove:
            if track_id in self.tracks:
                self.finalize_track_stats(track_id)
                del self.tracks[track_id]
        
        # Separate players and ball
        player_detections = [d for d in detections if d['class'] == 'player']
        ball_detections = [d for d in detections if d['class'] == 'ball']
        
        # Process ball first (only one ball)
        if ball_detections:
            # Take the ball with highest confidence
            ball_det = max(ball_detections, key=lambda x: x['confidence'])
            self._update_ball(ball_det)
        
        # Process players
        self._update_players(player_detections)
        
        # Update ball possession
        self._update_ball_possession()
        
        # Calculate real-time statistics
        self._calculate_frame_statistics()
        
        return self.tracks
    
    def _update_ball(self, ball_detection):
        """Update ball tracking"""
        x1, y1, x2, y2 = ball_detection['bbox']
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Find existing ball track
        ball_track_id = None
        for track_id, track in self.tracks.items():
            if track['class'] == 'ball':
                ball_track_id = track_id
                break
        
        if ball_track_id is not None:
            # Update existing ball track
            track = self.tracks[ball_track_id]
            old_cx, old_cy = track['centroid']
            
            # Calculate instantaneous speed (pixels per second)
            if 'prev_position' in track:
                prev_x, prev_y = track['prev_position']
                dist_pixels = math.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
                time_elapsed = 1 / self.video_fps
                speed_pixels_per_sec = dist_pixels / time_elapsed
                
                track['instant_speed'] = speed_pixels_per_sec
                track['speeds'].append(speed_pixels_per_sec)
            
            track['prev_position'] = (cx, cy)
            track['centroid'] = (cx, cy)
            track['last_seen'] = self.frame_count
            track['trajectory'].append((cx, cy, self.frame_count))
        else:
            # Create new ball track
            self.tracks[self.next_id] = {
                'centroid': (cx, cy),
                'prev_position': (cx, cy),
                'first_seen': self.frame_count,
                'last_seen': self.frame_count,
                'class': 'ball',
                'class_id': 32,
                'trajectory': [(cx, cy, self.frame_count)],
                'speeds': [],
                'instant_speed': 0,
                'max_speed': 0,
                'total_distance': 0,
                'possession_team': 'neutral',
                'height': y2 - y1,
                'width': x2 - x1
            }
            self.next_id += 1
    
    def _update_players(self, player_detections):
        """Update player tracking with team assignment"""
        centroids = []
        for det in player_detections:
            x1, y1, x2, y2 = det['bbox']
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            bbox_area = (x2 - x1) * (y2 - y1)
            centroids.append((cx, cy, det, bbox_area))
        
        # Sort by area (larger players might be closer to camera)
        centroids.sort(key=lambda x: x[3], reverse=True)
        
        # Assign teams based on dominant colors
        for cx, cy, det, area in centroids:
            track_id = self._assign_to_track(cx, cy, det)
            
            if track_id is not None:
                # Update existing track
                track = self.tracks[track_id]
                
                # Calculate speed and distance
                if 'prev_position' in track:
                    prev_x, prev_y = track['prev_position']
                    dist_pixels = math.sqrt((cx - prev_x)**2 + (cy - prev_y)**2)
                    time_elapsed = 1 / self.video_fps
                    speed_pixels_per_sec = dist_pixels / time_elapsed
                    
                    track['instant_speed'] = speed_pixels_per_sec
                    track['speeds'].append(speed_pixels_per_sec)
                    track['total_distance'] += dist_pixels
                    track['max_speed'] = max(track.get('max_speed', 0), speed_pixels_per_sec)
                
                track['prev_position'] = (cx, cy)
                track['centroid'] = (cx, cy)
                track['last_seen'] = self.frame_count
                track['trajectory'].append((cx, cy, self.frame_count))
                
                # Auto-assign team if not assigned
                if 'team' not in track:
                    track['team'] = self._detect_team(det['bbox'])
            else:
                # Create new track
                team = self._detect_team(det['bbox'])
                self.tracks[self.next_id] = {
                    'centroid': (cx, cy),
                    'prev_position': (cx, cy),
                    'first_seen': self.frame_count,
                    'last_seen': self.frame_count,
                    'class': 'player',
                    'class_id': 0,
                    'team': team,
                    'trajectory': [(cx, cy, self.frame_count)],
                    'speeds': [],
                    'instant_speed': 0,
                    'max_speed': 0,
                    'total_distance': 0,
                    'avg_speed': 0,
                    'height': y2 - y1,
                    'width': x2 - x1,
                    'positions': []
                }
                self.next_id += 1
    
    def _assign_to_track(self, cx, cy, det):
        """Assign detection to existing track using Hungarian algorithm"""
        if not self.tracks:
            return None
        
        player_tracks = {tid: t for tid, t in self.tracks.items() 
                        if t['class'] == 'player' and t['last_seen'] > self.frame_count - self.max_frames_missing}
        
        if not player_tracks:
            return None
        
        # Find closest track within max distance
        min_dist = float('inf')
        closest_track_id = None
        
        for track_id, track in player_tracks.items():
            track_cx, track_cy = track['centroid']
            dist = math.sqrt((cx - track_cx)**2 + (cy - track_cy)**2)
            
            if dist < self.max_distance and dist < min_dist:
                min_dist = dist
                closest_track_id = track_id
        
        return closest_track_id
    
    def _detect_team(self, bbox):
        """Simple team detection based on average color (placeholder)"""
        # This is a placeholder. In real implementation, you'd analyze jersey colors
        # For now, alternate between teams based on x-position
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        
        # Simple heuristic: left side = team1, right side = team2
        return 'team1' if center_x < 640 else 'team2'  # Assuming 1280x720 video
    
    def _update_ball_possession(self):
        """Update which team has ball possession"""
        ball_track = self.get_ball_track()
        if not ball_track:
            return
        
        # Find closest player to ball
        ball_x, ball_y = ball_track['centroid']
        min_distance = float('inf')
        closest_team = 'neutral'
        
        for track_id, track in self.tracks.items():
            if track['class'] == 'player':
                player_x, player_y = track['centroid']
                dist = math.sqrt((ball_x - player_x)**2 + (ball_y - player_y)**2)
                
                # If player is within 100 pixels of ball
                if dist < 100 and dist < min_distance:
                    min_distance = dist
                    closest_team = track.get('team', 'neutral')
        
        # Update possession time (in seconds)
        time_increment = 1 / self.video_fps
        self.ball_possession[closest_team] += time_increment
        
        # Update ball track with possession info
        ball_track['possession_team'] = closest_team
    
    def _calculate_frame_statistics(self):
        """Calculate real-time statistics for all tracks"""
        for track_id, track in self.tracks.items():
            if track['class'] == 'player' and len(track['speeds']) > 0:
                track['avg_speed'] = np.mean(track['speeds'][-10:])  # Moving average of last 10 speeds
    
    def finalize_track_stats(self, track_id):
        """Finalize statistics when a track ends"""
        if track_id in self.tracks:
            track = self.tracks[track_id]
            if track['class'] == 'player':
                # Calculate final statistics
                if track['speeds']:
                    track['avg_speed'] = np.mean(track['speeds'])
                    track['max_speed'] = max(track['speeds'])
                
                # Store in player stats
                self.player_stats[track_id] = {
                    'team': track.get('team', 'unknown'),
                    'total_distance_pixels': track.get('total_distance', 0),
                    'avg_speed_pixels_per_sec': track.get('avg_speed', 0),
                    'max_speed_pixels_per_sec': track.get('max_speed', 0),
                    'duration_frames': track['last_seen'] - track['first_seen'],
                    'duration_seconds': (track['last_seen'] - track['first_seen']) / self.video_fps,
                    'trajectory_length': len(track.get('trajectory', []))
                }
    
    def get_ball_track(self):
        """Get the main ball track"""
        ball_tracks = []
        for track_id, track in self.tracks.items():
            if track['class'] == 'ball':
                ball_tracks.append(track)
        
        if not ball_tracks:
            return None
        
        # Get the longest ball track (main ball)
        return max(ball_tracks, key=lambda x: len(x['trajectory']))
    
    def get_ball_trajectory(self):
        """Get ball trajectory and calculate length"""
        ball_track = self.get_ball_track()
        if not ball_track:
            return [], 0, 0
        
        trajectory = ball_track['trajectory']
        
        # Calculate trajectory length in pixels
        length_pixels = 0
        speeds = []
        for i in range(1, len(trajectory)):
            x1, y1, _ = trajectory[i-1]
            x2, y2, _ = trajectory[i]
            segment_length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            length_pixels += segment_length
            
            # Calculate segment speed
            time_segment = 1 / self.video_fps
            segment_speed = segment_length / time_segment
            speeds.append(segment_speed)
        
        avg_speed = np.mean(speeds) if speeds else 0
        max_speed = max(speeds) if speeds else 0
        
        return trajectory, length_pixels, avg_speed, max_speed
    
    def get_player_statistics(self):
        """Get comprehensive player statistics"""
        stats_by_team = {'team1': [], 'team2': []}
        
        for track_id, track in self.tracks.items():
            if track['class'] == 'player':
                team = track.get('team', 'unknown')
                if team in stats_by_team:
                    player_stat = {
                        'track_id': track_id,
                        'total_distance': track.get('total_distance', 0),
                        'avg_speed': track.get('avg_speed', 0),
                        'max_speed': track.get('max_speed', 0),
                        'current_speed': track.get('instant_speed', 0),
                        'duration': (track['last_seen'] - track['first_seen']) / self.video_fps,
                        'height': track.get('height', 0),
                        'width': track.get('width', 0)
                    }
                    stats_by_team[team].append(player_stat)
        
        # Calculate team averages
        team_stats = {}
        for team, players in stats_by_team.items():
            if players:
                team_stats[team] = {
                    'total_players': len(players),
                    'avg_distance': np.mean([p['total_distance'] for p in players]),
                    'avg_speed': np.mean([p['avg_speed'] for p in players]),
                    'max_player_speed': max([p['max_speed'] for p in players]),
                    'total_distance': sum([p['total_distance'] for p in players])
                }
        
        return {
            'by_team': stats_by_team,
            'team_stats': team_stats,
            'ball_possession': self.ball_possession
        }
    
    def get_heatmap_data(self, grid_size=20):
        """Generate heatmap data for player positions"""
        heatmap = defaultdict(int)
        
        for track_id, track in self.tracks.items():
            if track['class'] == 'player':
                for x, y, _ in track['trajectory']:
                    grid_x = int(x / grid_size)
                    grid_y = int(y / grid_size)
                    heatmap[(grid_x, grid_y)] += 1
        
        return heatmap
    
    def export_statistics(self, format='json'):
        """Export all statistics"""
        stats = {
            'timestamp': datetime.now().isoformat(),
            'video_fps': self.video_fps,
            'total_frames': self.frame_count,
            'duration_seconds': self.frame_count / self.video_fps,
            'total_tracks': len(self.tracks),
            'player_statistics': self.get_player_statistics(),
            'ball_possession': self.ball_possession
        }
        
        ball_track = self.get_ball_track()
        if ball_track:
            stats['ball_statistics'] = {
                'total_distance': ball_track.get('total_distance', 0),
                'max_speed': ball_track.get('max_speed', 0),
                'avg_speed': np.mean(ball_track.get('speeds', [])) if ball_track.get('speeds') else 0,
                'trajectory_points': len(ball_track.get('trajectory', []))
            }
        
        if format == 'json':
            return json.dumps(stats, indent=2)
        elif format == 'dict':
            return stats
        else:
            raise ValueError(f"Unsupported format: {format}")