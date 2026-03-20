import argparse
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

# ==========================================
# CONFIGURATION CLASS
# ==========================================
class PipelineConfig:
    """
    Holds parameters for the point cloud processing pipeline.
    """
    def __init__(self):
        # Topic containing the pointcloud
        self.topic = '/oakd/points' 
        
        # Voxel Downsampling size
        self.voxel_size = 0.035
        
        # Passthrough/Box Filter (Min/Max XYZ)
        self.box_min = np.array([-2.0, -0.8, 0.2]) 
        self.box_max = np.array([ 2.0,  0.8, 2.0]) 

        # Plane RANSAC
        self.floor_dist = 0.02
        self.target_normal = np.array([0, 1, 0]) # Y-up
        self.normal_thresh = 0.85
        
        # Cylinder RANSAC
        self.cyl_radius = 0.055
        self.max_cylinders = 3  

# ==========================================
# VISUALIZER CLASS
# ==========================================
class CylinderVisualizer:
    """
    Handles creation/publishing of RViz MarkerArrays for detected cylinders.
    """
    def __init__(self, publisher):
        self.pub_markers = publisher

    def create_cylinder_marker(self, center, radius, rgb, marker_id, frame_id):
        m = Marker()
        m.header.frame_id = frame_id
        m.id = marker_id
        m.type = Marker.CYLINDER
        m.action = Marker.ADD
        
        # Position
        m.pose.position.x = float(center[0])
        m.pose.position.y = 0.0 # Snap to floor
        m.pose.position.z = float(center[2])
        
        # Orientation (upright cylinder)
        m.pose.orientation.x = 0.7071
        m.pose.orientation.y = 0.0
        m.pose.orientation.z = 0.0
        m.pose.orientation.w = 0.7071
        
        # Size
        m.scale.x = float(radius * 2.0)
        m.scale.y = float(radius * 2.0)
        m.scale.z = 0.4 
        
        # Color
        m.color.r = float(rgb[0])
        m.color.g = float(rgb[1])
        m.color.b = float(rgb[2])
        m.color.a = 0.8
        return m

    def publish_viz(self, cylinders, frame_id):
        ma = MarkerArray()
        # Clear previous markers
        clear_marker = Marker()
        clear_marker.action = Marker.DELETEALL
        ma.markers.append(clear_marker)

        for i, (model, rgb, name) in enumerate(cylinders):
            center, _, radius = model
            marker = self.create_cylinder_marker(center, radius, rgb, 2000 + i, frame_id)
            ma.markers.append(marker)
        
        self.pub_markers.publish(ma)

# ==========================================
# PIPELINE LOGIC 
# ==========================================
class CylinderPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
    
    # -------------------------------
    # RGB → HSV Conversion
    # -------------------------------
    def rgb_to_hsv(self, r, g, b):
        mx = max(r, g, b)
        mn = min(r, g, b)
        df = mx - mn
        
        # Hue
        if mx == mn:
            h = 0
        elif mx == r:
            h = (60 * ((g - b) / df) + 360) % 360
        elif mx == g:
            h = (60 * ((b - r) / df) + 120) % 360
        elif mx == b:
            h = (60 * ((r - g) / df) + 240) % 360
            
        # Saturation
        s = 0 if mx == 0 else (df / mx)
        # Value
        v = mx
        return h, s, v

    # -------------------------------
    # KDTree Neighbor Search
    # -------------------------------
    def get_neighbors(self, pts, queries, k=10):
        if len(pts) < k: return None
        tree = cKDTree(pts)
        _, idxs = tree.query(queries, k=k)
        return idxs

    # -------------------------------
    # Box Filter
    # -------------------------------
    def box_filter(self, pts, colors):
        mask = np.all((pts >= self.cfg.box_min) & (pts <= self.cfg.box_max), axis=1)
        return pts[mask], colors[mask]

    # -------------------------------
    # Voxel Downsampling
    # -------------------------------
    def downsample(self, pts, colors):
        voxel_size = self.cfg.voxel_size
        discrete_pts = np.floor(pts / voxel_size).astype(np.int32)
        _, unique_idx = np.unique(discrete_pts, axis=0, return_index=True)
        return pts[unique_idx], colors[unique_idx]

    # -------------------------------
    # Estimate Normals via SVD
    # -------------------------------
    def estimate_normals(self, pts, k=15):
        idxs = self.get_neighbors(pts, pts, k)
        normals = np.zeros_like(pts)
        for i in range(len(pts)):
            if idxs is None: continue
            neighbors = pts[idxs[i]] - pts[i]
            _, _, vh = np.linalg.svd(neighbors, full_matrices=False)
            normals[i] = vh[-1]  # smallest singular value
        normals[:, 1] = np.abs(normals[:, 1]) # ensure upward
        return normals

    # -------------------------------
    # Plane RANSAC (Floor/Ceiling)
    # -------------------------------
    def find_plane_ransac(self, pts, iters=500):
        best_inliers = []
        best_plane = None

        for _ in range(iters):
            sample = pts[np.random.choice(len(pts), 3, replace=False)]
            v1 = sample[1] - sample[0]
            v2 = sample[2] - sample[0]
            normal = np.cross(v1, v2)
            norm_val = np.linalg.norm(normal)
            if norm_val < 1e-6: continue
            normal /= norm_val

            # check vertical alignment
            if np.dot(normal, self.cfg.target_normal) < self.cfg.normal_thresh:
                continue

            d = -np.dot(normal, sample[0])
            dist = np.abs(pts @ normal + d)
            inliers = np.where(dist < self.cfg.floor_dist)[0]
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_plane = (normal, d)
        return best_plane, best_inliers

    # -------------------------------
    #            Clustering 
    # -------------------------------
    def euclidean_clustering(self, pts, dist_thresh=0.1):
        tree = cKDTree(pts)
        visited = np.zeros(len(pts), dtype=bool)
        clusters = []

        for i in range(len(pts)):
            if visited[i]: continue
            
            queue = [i]
            cluster = []
            
            while queue:
                idx = queue.pop()
                if visited[idx]: continue
                visited[idx] = True
                cluster.append(idx)
                
                neighbors = tree.query_ball_point(pts[idx], dist_thresh)
                queue.extend(neighbors)
            
            if len(cluster) > 100:  # ignore small noise clusters
                clusters.append(cluster)
        
        return clusters
        
    # -------------------------------
    # Cylinder RANSAC
    # -------------------------------
    def find_single_cylinder(self, pts, normals, iters=10000):
        best_model = None
        best_inliers = []

        for _ in range(iters):
            if len(pts) < 2: break
            i, j = np.random.choice(len(pts), 2, replace=False)
            axis = np.cross(normals[i], normals[j])
            if np.linalg.norm(axis) < 1e-3: continue
            axis /= np.linalg.norm(axis)

            vecs = pts - pts[i]
            dists = np.linalg.norm(np.cross(vecs, axis), axis=1)
            inliers = np.where(np.abs(dists - self.cfg.cyl_radius) < 0.01)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                center = pts[inliers].mean(axis=0)
                best_model = (center, axis, self.cfg.cyl_radius)
        return best_model, best_inliers

    # -------------------------------
    # Semantic Labeling
    # -------------------------------
    def label_cylinder(self, rgb_points):
        avg_rgb = rgb_points.mean(axis=0)
        h, s, v = self.rgb_to_hsv(*avg_rgb)
        if 340 <= h or h < 20:
            return "Red"
        elif 20 <= h < 140:
            return "Green"
        elif 200 <= h < 240:
            return "Blue"
        elif 280 <= h < 340:
            return "Pink"
        else:
            return "Unknown"

# ==========================================
# ROS NODE
# ==========================================
class CylinderProcessorNode(Node):
    def __init__(self):
        super().__init__('cylinder_processor_node')
        self.cfg = PipelineConfig()
        self.pipeline = CylinderPipeline(self.cfg)
        
        # Publishers for debugging stages
        self.pub_stage0 = self.create_publisher(PointCloud2, 'pipeline/stage0_box', 10)
        self.pub_stage3 = self.create_publisher(PointCloud2, 'pipeline/stage3_candidates', 10)
        
        # Marker publisher
        marker_pub = self.create_publisher(MarkerArray, 'viz/detections', 10)
        self.visualizer = CylinderVisualizer(marker_pub)
        
        # Subscriber
        self.sub = self.create_subscription(PointCloud2, self.cfg.topic, self.listener_callback, 10)
        
    # -------------------------------
    # Convert NumPy → PointCloud2
    # -------------------------------
    def numpy_to_pc2_rgb(self, pts, colors, frame_id):
        msg = PointCloud2()
        msg.header.frame_id, msg.height, msg.width = frame_id, 1, len(pts)
        msg.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian, msg.point_step, msg.is_dense = False, 16, True
        msg.row_step = 16 * len(pts)
        c = (np.clip(colors, 0, 1) * 255).astype(np.uint32)
        rgb_packed = (255 << 24) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
        data = np.hstack([pts.astype(np.float32), rgb_packed.view(np.float32).reshape(-1, 1)])
        msg.data = data.tobytes()
        return msg
    
    # -------------------------------
    # Main Callback
    # -------------------------------
    def listener_callback(self, msg):
        frame_id = msg.header.frame_id
        stride = msg.point_step // 4 
        raw_data = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, stride)
        
        # Extract XYZ points
        pts = raw_data[:, :3]
        finite_mask = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite_mask]
        
        # Extract RGB
        rgb_uint32 = raw_data[finite_mask, 4].view(np.uint32)
        raw_colors = np.vstack([
            ((rgb_uint32 >> 16) & 0xFF) / 255.0,
            ((rgb_uint32 >> 8) & 0xFF) / 255.0,
            (rgb_uint32 & 0xFF) / 255.0
        ]).T

        # -------------------------------
        # Pipeline Steps
        # -------------------------------
        pts_box, colors_box = self.pipeline.box_filter(pts, raw_colors)
        pts_v, colors_v = self.pipeline.downsample(pts_box, colors_box)
        
        normals = self.pipeline.estimate_normals(pts_v)
        plane_model, plane_inliers = self.pipeline.find_plane_ransac(pts_v)

        # Remove plane points
        mask = np.ones(len(pts_v), bool)
        mask[plane_inliers] = False
        pts_no_plane, colors_no_plane = pts_v[mask], colors_v[mask]

        # Cylinder Detection
        detected_cylinders = []
        mask_cyl = np.ones(len(pts_no_plane), bool)
        for _ in range(self.cfg.max_cylinders):
            model, inliers = self.pipeline.find_single_cylinder(pts_no_plane[mask_cyl], normals[mask][mask_cyl])
            if model is None: break
            cylinder_rgb = colors_no_plane[mask_cyl][inliers]
            name = self.pipeline.label_cylinder(cylinder_rgb)
            detected_cylinders.append((model, cylinder_rgb.mean(axis=0), name))
            idxs = np.where(mask_cyl)[0][inliers]
            mask_cyl[idxs] = False

        # Publish results
        self.visualizer.publish_viz(detected_cylinders, frame_id)

# ==========================================
# MAIN
# ==========================================
def main():
    rclpy.init()
    node = CylinderProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
