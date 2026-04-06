import struct
import numpy as np
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray


# =========================================================
# CONFIGURATION CLASS
# Holds all tunable parameters for the pipeline
# =========================================================
class PipelineConfig:
    def __init__(self):

        # Topic to subscribe to (point cloud input)
        self.topic = '/oakd/points'

        # Region of interest (3D bounding box filter)
        self.box_min = np.array([-1.0, -0.6, 0.2], dtype=np.float32)
        self.box_max = np.array([ 1.0,  0.6, 2.0], dtype=np.float32)

        # Downsampling voxel size (meters)
        self.voxel_size = 0.02

        # Number of neighbors for normal estimation
        self.k_neighbors = 15

        # Plane (floor) detection parameters
        self.floor_dist = 0.02                  # max distance to plane
        self.target_normal = np.array([0,1,0])  # expected floor normal (Y-up)
        self.normal_thresh = 0.85               # alignment threshold
        self.plane_iters = 150                  # RANSAC iterations

        # Cylinder detection parameters
        self.cyl_radius = 0.055
        self.cyl_radius_tol = 0.02
        self.cylinder_height = 0.40
        self.cylinder_iters = 300

        # Clustering parameters
        self.cluster_dist = 0.08
        self.min_cluster_size = 40
        self.max_cluster_size = 4000

        # Safety limit (max points after downsampling)
        self.max_points_after_downsample = 12000


# =========================================================
# POINT CLOUD CONVERSION UTILITIES
# =========================================================

def pointcloud2_to_xyzrgb(msg: PointCloud2):
    """
    Convert ROS PointCloud2 message to NumPy arrays (XYZ + RGB)
    """

    # Extract field names and offsets
    field_names = [f.name for f in msg.fields]
    offsets = {f.name: f.offset for f in msg.fields}

    # Ensure required fields exist
    if not all(name in field_names for name in ['x', 'y', 'z']):
        raise ValueError("Missing x/y/z fields")

    # Detect RGB field
    rgb_field = 'rgb' if 'rgb' in field_names else 'rgba' if 'rgba' in field_names else None

    step = msg.point_step
    npts = msg.width * msg.height
    data = msg.data

    # Allocate arrays
    xyz = np.zeros((npts, 3), dtype=np.float32)
    rgb = np.zeros((npts, 3), dtype=np.float32)

    # Offsets
    ox, oy, oz = offsets['x'], offsets['y'], offsets['z']
    orgb = offsets[rgb_field] if rgb_field else None

    # Parse binary data point-by-point
    for i in range(npts):
        base = i * step

        # Read XYZ
        x = struct.unpack_from('f', data, base + ox)[0]
        y = struct.unpack_from('f', data, base + oy)[0]
        z = struct.unpack_from('f', data, base + oz)[0]
        xyz[i] = [x, y, z]

        # Read RGB if available
        if orgb is not None:
            packed = struct.unpack_from('I', data, base + orgb)[0]
            r = (packed >> 16) & 255
            g = (packed >> 8) & 255
            b = packed & 255
            rgb[i] = [r/255.0, g/255.0, b/255.0]

    # Remove NaN values
    mask = np.isfinite(xyz).all(axis=1)
    return xyz[mask], rgb[mask]


def xyzrgb_to_pointcloud2(points, colors, frame_id):
    """
    Convert NumPy arrays back to ROS PointCloud2 message (for debugging)
    """

    msg = PointCloud2()
    msg.header = Header()
    msg.header.frame_id = frame_id

    msg.height = 1
    msg.width = len(points)
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width

    msg.fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1),
    ]

    buffer = bytearray()

    for p, c in zip(points, colors):
        r = int(np.clip(c[0],0,1)*255)
        g = int(np.clip(c[1],0,1)*255)
        b = int(np.clip(c[2],0,1)*255)

        packed = (r << 16) | (g << 8) | b
        buffer.extend(struct.pack('fffI', p[0], p[1], p[2], packed))

    msg.data = bytes(buffer)
    return msg


# =========================================================
# VISUALIZATION (RVIZ CYLINDERS)
# =========================================================
class CylinderVisualizer:

    def __init__(self, publisher):
        self.pub = publisher

    def create_cylinder_marker(self, center, radius, color, mid, frame_id, label):

        m = Marker()
        m.header.frame_id = frame_id
        m.ns = label
        m.id = mid
        m.type = Marker.CYLINDER
        m.action = Marker.ADD

        # Position (forced to ground plane)
        m.pose.position.x = center[0]
        m.pose.position.y = 0.0
        m.pose.position.z = center[2]

        # Orientation (rotate to stand upright)
        m.pose.orientation.x = 0.7071
        m.pose.orientation.w = 0.7071

        # Scale (diameter and height)
        m.scale.x = 2 * radius
        m.scale.y = 2 * radius
        m.scale.z = 0.40

        # Color
        m.color.r, m.color.g, m.color.b = color
        m.color.a = 0.85

        return m

    def publish_viz(self, cylinders, frame_id):

        ma = MarkerArray()

        # Clear old markers
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        # Add cylinders
        for i, c in enumerate(cylinders):
            ma.markers.append(
                self.create_cylinder_marker(
                    c['center'], c['radius'], c['rgb'],
                    2000+i, frame_id, c['label']
                )
            )

        self.pub.publish(ma)


# =========================================================
# MAIN PIPELINE
# =========================================================
class CylinderPipeline:

    def __init__(self, cfg):
        self.cfg = cfg

    # -------------------------
    # Stage 0: Box filtering
    # -------------------------
    def box_filter(self, pts, colors):
        mask = np.all((pts >= self.cfg.box_min) &
                      (pts <= self.cfg.box_max), axis=1)
        return pts[mask], colors[mask]

    # -------------------------
    # Stage 1: Downsampling
    # -------------------------
    def downsample(self, pts, colors):

        if len(pts) == 0:
            return pts, colors

        # Convert to voxel grid
        vox = np.floor(pts / self.cfg.voxel_size).astype(np.int32)

        # Keep one point per voxel
        _, idx = np.unique(vox, axis=0, return_index=True)
        idx = np.sort(idx)

        pts_ds = pts[idx]
        col_ds = colors[idx]

        # Limit total points
        if len(pts_ds) > self.cfg.max_points_after_downsample:
            keep = np.random.choice(len(pts_ds),
                                    self.cfg.max_points_after_downsample,
                                    replace=False)
            pts_ds = pts_ds[keep]
            col_ds = col_ds[keep]

        return pts_ds, col_ds

    # -------------------------
    # Stage 2: Normal estimation
    # -------------------------
    def estimate_normals(self, pts):

        n = len(pts)
        if n < 3:
            return np.zeros((n,3))

        tree = cKDTree(pts)
        _, idxs = tree.query(pts, k=self.cfg.k_neighbors)

        normals = np.zeros((n,3))

        for i in range(n):
            nbrs = pts[idxs[i]]
            centered = nbrs - np.mean(nbrs, axis=0)

            # SVD → smallest direction = normal
            _, _, vh = np.linalg.svd(centered)
            nrm = vh[-1]

            # Align normals consistently
            if np.dot(nrm, self.cfg.target_normal) < 0:
                nrm = -nrm

            normals[i] = nrm

        return normals

    # -------------------------
    # Stage 3: Plane detection
    # -------------------------
    def find_plane_ransac(self, pts):

        best_inliers = []
        best_model = None

        for _ in range(self.cfg.plane_iters):

            # Sample 3 points
            ids = np.random.choice(len(pts), 3, replace=False)
            p1, p2, p3 = pts[ids]

            # Compute plane normal
            normal = np.cross(p2-p1, p3-p1)
            if np.linalg.norm(normal) < 1e-8:
                continue
            normal /= np.linalg.norm(normal)

            # Check alignment with expected floor
            if abs(np.dot(normal, self.cfg.target_normal)) < self.cfg.normal_thresh:
                continue

            d = -np.dot(normal, p1)

            # Compute distances
            dist = np.abs(pts @ normal + d)
            inliers = np.where(dist < self.cfg.floor_dist)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_model = (normal, d)

        return best_model, best_inliers

    # Remove indices (e.g., floor points)
    def remove_indices(self, pts, colors, normals, remove_idx):
        keep = np.ones(len(pts), dtype=bool)
        keep[remove_idx] = False
        return pts[keep], colors[keep], normals[keep]

    # -------------------------
    # Stage 4: Clustering
    # -------------------------
    def euclidean_clusters(self, pts):

        tree = cKDTree(pts)
        visited = np.zeros(len(pts), dtype=bool)
        clusters = []

        for i in range(len(pts)):
            if visited[i]:
                continue

            queue = [i]
            visited[i] = True
            cluster = []

            while queue:
                cur = queue.pop()
                cluster.append(cur)

                neighbors = tree.query_ball_point(pts[cur],
                                                  self.cfg.cluster_dist)

                for nb in neighbors:
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)

            if self.cfg.min_cluster_size <= len(cluster) <= self.cfg.max_cluster_size:
                clusters.append(np.array(cluster))

        return clusters

    # -------------------------
    # Cylinder fitting (RANSAC)
    # -------------------------
    def find_single_cylinder(self, pts, normals, colors):

        best = None
        best_inliers = []

        for _ in range(self.cfg.cylinder_iters):

            i, j = np.random.choice(len(pts), 2, replace=False)

            axis = np.cross(normals[i], normals[j])
            if np.linalg.norm(axis) < 1e-6:
                continue
            axis /= np.linalg.norm(axis)

            # Ensure vertical-ish
            if abs(np.dot(axis, self.cfg.target_normal)) < 0.6:
                continue

            center = (pts[i] + pts[j]) / 2

            # Distance to axis
            v = pts - center
            proj = np.outer(v @ axis, axis)
            perp = v - proj
            dist = np.linalg.norm(perp, axis=1)

            inliers = np.where(
                np.abs(dist - self.cfg.cyl_radius) < self.cfg.cyl_radius_tol
            )[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best = {
                    'center': np.mean(pts[inliers], axis=0),
                    'radius': self.cfg.cyl_radius,
                    'rgb': np.mean(colors[inliers], axis=0),
                    'label': 'cylinder'
                }

        return best

    # -------------------------
    # Full pipeline execution
    # -------------------------
    def run(self, pts, colors):

        # Stage 0
        pts, colors = self.box_filter(pts, colors)

        # Stage 1
        pts, colors = self.downsample(pts, colors)

        if len(pts) < 30:
            return []

        # Stage 2
        normals = self.estimate_normals(pts)

        # Stage 3
        _, floor = self.find_plane_ransac(pts)
        pts, colors, normals = self.remove_indices(pts, colors, normals, floor)

        # Stage 4
        clusters = self.euclidean_clusters(pts)

        cylinders = []
        for cl in clusters[:3]:
            cyl = self.find_single_cylinder(pts[cl],
                                            normals[cl],
                                            colors[cl])
            if cyl:
                cylinders.append(cyl)

        return cylinders


# =========================================================
# ROS NODE
# =========================================================
class CylinderProcessorNode(Node):

    def __init__(self):
        super().__init__('cylinder_processor')

        self.cfg = PipelineConfig()
        self.pipeline = CylinderPipeline(self.cfg)

        # Subscriber
        self.sub = self.create_subscription(
            PointCloud2,
            self.cfg.topic,
            self.callback,
            10
        )

        # Publisher
        self.pub = self.create_publisher(
            MarkerArray,
            '/viz/detections',
            10
        )

        self.visualizer = CylinderVisualizer(self.pub)

    def callback(self, msg):

        # Convert point cloud
        pts, colors = pointcloud2_to_xyzrgb(msg)

        # Run pipeline
        cylinders = self.pipeline.run(pts, colors)

        # Publish visualization
        self.visualizer.publish_viz(cylinders,
                                   msg.header.frame_id)


# =========================================================
# MAIN ENTRY POINT
# =========================================================
def main():
    rclpy.init()
    node = CylinderProcessorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
