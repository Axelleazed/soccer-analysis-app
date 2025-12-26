import cv2
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import io
import base64
from PIL import Image

class Visualizer:
    def __init__(self):
        self.colors = {
            'player': (0, 255, 0),      # Green
            'ball': (255, 0, 0),        # Red
            'trajectory': (255, 255, 0), # Yellow
            'team1': (0, 100, 255),     # Blue
            'team2': (255, 100, 0),     # Orange
            'referee': (255, 255, 255), # White
            'goalkeeper': (0, 255, 255), # Cyan
            'heatmap': plt.cm.jet       # Jet colormap for heatmap
        }
        
        # Speed-based colors (from slow to fast)
        self.speed_colors = [
            (0, 255, 0),   # Green: slow
            (255, 255, 0), # Yellow: medium
            (255, 165, 0), # Orange: fast
            (255, 0, 0)    # Red: very fast
        ]
    
    def draw_detections(self, frame, detections, tracks=None):
        """Draw bounding boxes on frame with team colors"""
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            label = det['class']
            conf = det['confidence']
            
            # Determine color based on team or class
            if tracks and det.get('track_id') in tracks:
                track = tracks[det['track_id']]
                if track.get('team') == 'team1':
                    color = self.colors['team1']
                elif track.get('team') == 'team2':
                    color = self.colors['team2']
                else:
                    color = self.colors.get(label, (255, 255, 255))
                
                # Add speed visualization for players
                if label == 'player' and 'instant_speed' in track:
                    speed = track['instant_speed']
                    color = self._get_speed_color(speed)
            else:
                color = self.colors.get(label, (255, 255, 255))
            
            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label_text = f"{label}: {conf:.2f}"
            if tracks and det.get('track_id') in tracks:
                track = tracks[det['track_id']]
                if 'instant_speed' in track and label == 'player':
                    speed_kmh = track['instant_speed'] * 0.0036  # Approximate conversion
                    label_text = f"ID{det['track_id']}: {speed_kmh:.1f}km/h"
                elif label == 'ball' and 'instant_speed' in track:
                    speed_kmh = track['instant_speed'] * 0.0036
                    label_text = f"Ball: {speed_kmh:.1f}km/h"
            
            cv2.putText(frame, label_text, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return frame
    
    def _get_speed_color(self, speed):
        """Get color based on speed"""
        # Define speed thresholds
        thresholds = [0, 5, 10, 15]  # pixels per frame
        
        if speed < thresholds[1]:
            return self.speed_colors[0]  # Green
        elif speed < thresholds[2]:
            return self.speed_colors[1]  # Yellow
        elif speed < thresholds[3]:
            return self.speed_colors[2]  # Orange
        else:
            return self.speed_colors[3]  # Red
    
    def draw_trajectory(self, frame, trajectory, color=(255, 255, 0), thickness=2):
        """Draw trajectory on frame"""
        if len(trajectory) < 2:
            return frame
        
        points = []
        for point in trajectory:
            x, y, _ = point
            points.append((int(x), int(y)))
        
        # Draw trajectory line
        for i in range(1, len(points)):
            cv2.line(frame, points[i-1], points[i], 
                    color, thickness, cv2.LINE_AA)
        
        # Draw trajectory points
        for point in points:
            cv2.circle(frame, point, 3, (255, 0, 255), -1)
        
        return frame
    
    def draw_player_trajectories(self, frame, tracks):
        """Draw trajectories for all players"""
        for track_id, track in tracks.items():
            if track['class'] == 'player' and 'trajectory' in track:
                # Use team color for trajectory
                if track.get('team') == 'team1':
                    color = self.colors['team1']
                elif track.get('team') == 'team2':
                    color = self.colors['team2']
                else:
                    color = self.colors['trajectory']
                
                self.draw_trajectory(frame, track['trajectory'], color, 1)
        
        return frame
    
    def create_heatmap(self, tracks, frame_size, grid_size=20, alpha=0.5):
        """Create heatmap visualization of player movements"""
        height, width = frame_size
        heatmap = np.zeros((height // grid_size, width // grid_size), dtype=np.float32)
        
        for track_id, track in tracks.items():
            if track['class'] == 'player' and 'trajectory' in track:
                for x, y, _ in track['trajectory']:
                    grid_x = int(x / grid_size)
                    grid_y = int(y / grid_size)
                    if 0 <= grid_x < heatmap.shape[1] and 0 <= grid_y < heatmap.shape[0]:
                        heatmap[grid_y, grid_x] += 1
        
        # Normalize heatmap
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()
        
        # Create colored heatmap
        heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        
        # Resize to original frame size
        heatmap_color = cv2.resize(heatmap_color, (width, height))
        
        return heatmap_color
    
    def overlay_heatmap(self, frame, heatmap, alpha=0.5):
        """Overlay heatmap on frame"""
        return cv2.addWeighted(frame, 1 - alpha, heatmap, alpha, 0)
    
    def create_trajectory_plot(self, trajectory, frame_size, show_speed=False):
        """Create interactive trajectory plot"""
        if not trajectory:
            return None
        
        fig = make_subplots(
            rows=2 if show_speed else 1, 
            cols=1,
            subplot_titles=['Ball Trajectory', 'Ball Speed'] if show_speed else ['Ball Trajectory'],
            vertical_spacing=0.15
        )
        
        x_coords = [p[0] for p in trajectory]
        y_coords = [p[1] for p in trajectory]
        frames = [p[2] for p in trajectory]
        
        # Create scatter plot for trajectory
        fig.add_trace(
            go.Scatter(
                x=x_coords,
                y=y_coords,
                mode='lines+markers',
                name='Ball Trajectory',
                line=dict(color='red', width=2),
                marker=dict(size=6, color='blue'),
                hovertemplate='Frame: %{customdata}<br>X: %{x:.0f}<br>Y: %{y:.0f}<extra></extra>',
                customdata=frames
            ),
            row=1, col=1
        )
        
        if show_speed and len(trajectory) > 1:
            # Calculate speed between points
            speeds = []
            for i in range(1, len(trajectory)):
                x1, y1, f1 = trajectory[i-1]
                x2, y2, f2 = trajectory[i]
                distance = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                time = f2 - f1
                speed = distance / time if time > 0 else 0
                speeds.append(speed)
            
            # Add speed plot
            fig.add_trace(
                go.Scatter(
                    x=frames[1:],
                    y=speeds,
                    mode='lines',
                    name='Ball Speed',
                    line=dict(color='green', width=2),
                    hovertemplate='Frame: %{x}<br>Speed: %{y:.1f} px/frame<extra></extra>'
                ),
                row=2, col=1
            )
        
        fig.update_xaxes(title_text='X Position (pixels)', row=1, col=1)
        fig.update_yaxes(title_text='Y Position (pixels)', row=1, col=1)
        fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
        
        if show_speed:
            fig.update_xaxes(title_text='Frame Number', row=2, col=1)
            fig.update_yaxes(title_text='Speed (pixels/frame)', row=2, col=1)
        
        fig.update_layout(
            title='Ball Trajectory Analysis',
            showlegend=True,
            height=600 if show_speed else 400
        )
        
        return fig
    
    def create_player_statistics_chart(self, player_stats):
        """Create bar chart for player statistics"""
        if not player_stats or 'by_team' not in player_stats:
            return None
        
        # Prepare data for visualization
        data = []
        for team, players in player_stats['by_team'].items():
            for player in players:
                data.append({
                    'Team': team.upper(),
                    'Player ID': f"P{player['track_id']}",
                    'Distance Covered (pixels)': player.get('total_distance', 0),
                    'Avg Speed (px/frame)': player.get('avg_speed', 0),
                    'Max Speed (px/frame)': player.get('max_speed', 0)
                })
        
        if not data:
            return None
        
        df = pd.DataFrame(data)
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Distance Covered by Player', 
                           'Average Speed by Player',
                           'Max Speed by Player',
                           'Team Averages'),
            vertical_spacing=0.15,
            horizontal_spacing=0.15
        )
        
        # Distance chart
        fig.add_trace(
            go.Bar(
                x=df['Player ID'],
                y=df['Distance Covered (pixels)'],
                marker_color=['blue' if t == 'TEAM1' else 'orange' for t in df['Team']],
                name='Distance'
            ),
            row=1, col=1
        )
        
        # Avg Speed chart
        fig.add_trace(
            go.Bar(
                x=df['Player ID'],
                y=df['Avg Speed (px/frame)'],
                marker_color=['blue' if t == 'TEAM1' else 'orange' for t in df['Team']],
                name='Avg Speed'
            ),
            row=1, col=2
        )
        
        # Max Speed chart
        fig.add_trace(
            go.Bar(
                x=df['Player ID'],
                y=df['Max Speed (px/frame)'],
                marker_color=['blue' if t == 'TEAM1' else 'orange' for t in df['Team']],
                name='Max Speed'
            ),
            row=2, col=1
        )
        
        # Team averages
        if 'team_stats' in player_stats:
            teams = list(player_stats['team_stats'].keys())
            team_avg_speed = [player_stats['team_stats'][t]['avg_speed'] 
                            for t in teams if t in player_stats['team_stats']]
            team_avg_distance = [player_stats['team_stats'][t]['avg_distance'] 
                               for t in teams if t in player_stats['team_stats']]
            
            fig.add_trace(
                go.Bar(
                    x=[t.upper() for t in teams],
                    y=team_avg_speed,
                    name='Team Avg Speed',
                    marker_color=['blue', 'orange'][:len(teams)]
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title='Player Statistics Dashboard',
            showlegend=False,
            height=800,
            bargap=0.15
        )
        
        return fig
    
    def create_possession_pie_chart(self, ball_possession):
        """Create pie chart for ball possession"""
        if not ball_possession:
            return None
        
        labels = list(ball_possession.keys())
        values = list(ball_possession.values())
        colors = ['blue', 'orange', 'gray']
        
        # Filter out zero values
        filtered_labels = []
        filtered_values = []
        filtered_colors = []
        for i, (label, value) in enumerate(zip(labels, values)):
            if value > 0:
                filtered_labels.append(label.upper())
                filtered_values.append(value)
                filtered_colors.append(colors[i] if i < len(colors) else 'gray')
        
        if not filtered_values:
            return None
        
        fig = go.Figure(data=[go.Pie(
            labels=filtered_labels,
            values=filtered_values,
            hole=0.3,
            marker_colors=filtered_colors,
            textinfo='label+percent',
            hovertemplate='<b>%{label}</b><br>Time: %{value:.1f}s<br>%{percent}<extra></extra>'
        )])
        
        fig.update_layout(
            title='Ball Possession Time',
            showlegend=True,
            height=400
        )
        
        return fig
    
    def create_speed_heatmap_plot(self, tracks, frame_size):
        """Create interactive heatmap plot of player speeds"""
        if not tracks:
            return None
        
        # Prepare data
        x_positions = []
        y_positions = []
        speeds = []
        teams = []
        
        for track_id, track in tracks.items():
            if track['class'] == 'player' and 'trajectory' in track:
                # Get last position and speed
                if track['trajectory']:
                    x, y, _ = track['trajectory'][-1]
                    speed = track.get('instant_speed', 0)
                    team = track.get('team', 'unknown')
                    
                    x_positions.append(x)
                    y_positions.append(y)
                    speeds.append(speed)
                    teams.append(team)
        
        if not x_positions:
            return None
        
        # Create dataframe
        df = pd.DataFrame({
            'X': x_positions,
            'Y': y_positions,
            'Speed': speeds,
            'Team': teams
        })
        
        # Create scatter plot with color based on speed
        fig = px.scatter(
            df, x='X', y='Y', color='Speed',
            color_continuous_scale='RdYlGn_r',  # Red-Yellow-Green reversed (fast to slow)
            size='Speed',
            hover_data=['Team', 'Speed'],
            title='Player Speed Heatmap (Current Frame)',
            labels={'Speed': 'Speed (px/frame)', 'X': 'X Position', 'Y': 'Y Position'}
        )
        
        fig.update_layout(
            height=500,
            yaxis=dict(scaleanchor="x", scaleratio=1),
            coloraxis_colorbar=dict(title="Speed")
        )
        
        return fig
    
    def generate_summary_report(self, statistics, trajectory_length, video_info):
        """Generate a text summary report"""
        report = f"""
# ⚽ Soccer Match Analysis Report
## Video Information
- Duration: {video_info.get('duration', 'N/A')} seconds
- Frames: {video_info.get('total_frames', 'N/A')}
- Resolution: {video_info.get('resolution', 'N/A')}

## Ball Statistics
- Trajectory Length: {trajectory_length:.0f} pixels
- Total Distance: {statistics.get('ball_statistics', {}).get('total_distance', 0):.0f} pixels
- Maximum Speed: {statistics.get('ball_statistics', {}).get('max_speed', 0):.1f} px/frame
- Average Speed: {statistics.get('ball_statistics', {}).get('avg_speed', 0):.1f} px/frame

## Player Statistics
"""
        
        if 'team_stats' in statistics:
            for team, stats in statistics['team_stats'].items():
                report += f"\n### {team.upper()}\n"
                report += f"- Players Detected: {stats.get('total_players', 0)}\n"
                report += f"- Average Distance: {stats.get('avg_distance', 0):.0f} pixels\n"
                report += f"- Average Speed: {stats.get('avg_speed', 0):.1f} px/frame\n"
                report += f"- Total Distance Covered: {stats.get('total_distance', 0):.0f} pixels\n"
        
        if 'ball_possession' in statistics:
            report += "\n## Ball Possession\n"
            total_time = sum(statistics['ball_possession'].values())
            for team, time in statistics['ball_possession'].items():
                if time > 0:
                    percentage = (time / total_time) * 100 if total_time > 0 else 0
                    report += f"- {team.upper()}: {time:.1f}s ({percentage:.1f}%)\n"
        
        return report
    
    def save_visualization_to_image(self, fig, filename):
        """Save plotly figure to image"""
        fig.write_image(filename)
        return filename

# Helper function to convert matplotlib figure to base64 for Streamlit
def fig_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode()
    buf.close()
    return img_str