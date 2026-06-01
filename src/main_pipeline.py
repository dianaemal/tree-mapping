import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as Rotation
import matplotlib.pyplot as plt


# -----------------------------
# Read COLMAP cameras.txt
# -----------------------------
def read_cameras_txt(path):
    cameras = {}

    with open(path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue

            parts = line.strip().split()
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = list(map(float, parts[4:]))

            cameras[camera_id] = {
                "model": model,
                "width": width,
                "height": height,
                "params": params
            }

    return cameras


# -----------------------------
# Read COLMAP images.txt
# -----------------------------
def read_images_txt(path):
    images = {}

    with open(path, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("#") or not line:
            i += 1
            continue

        parts = line.split()

        image_id = int(parts[0])
        qvec = np.array(list(map(float, parts[1:5])))  # qw qx qy qz
        tvec = np.array(list(map(float, parts[5:8])))
        camera_id = int(parts[8])
        name = parts[9]

        images[name] = {
            "image_id": image_id,
            "qvec": qvec,
            "tvec": tvec,
            "camera_id": camera_id
        }

        i += 2  # skip points2D line

    return images


# -----------------------------
# Quaternion to rotation matrix
# -----------------------------
def qvec_to_rotmat(qvec):
    qw, qx, qy, qz = qvec
    return Rotation.from_quat([qx, qy, qz, qw]).as_matrix()


# -----------------------------
# Apply approximate relief correction
# -----------------------------
def relief_correct_centroid(cx, cy, pp_x, pp_y, relief_ratio=0.0):
    """
    relief_ratio = h/H
    Example: 0.2 means tree height is about 20% of camera height.
    Use 0.0 for no correction.
    """

    dx = cx - pp_x
    dy = cy - pp_y
    r = np.sqrt(dx**2 + dy**2)

    if r < 1e-9:
        return np.array([cx, cy])

    unit = np.array([dx, dy]) / r
    d = r * relief_ratio

    corrected = np.array([cx, cy]) - d * unit
    return corrected


# -----------------------------
# Convert 2D pixel to 3D ray
# -----------------------------
def pixel_to_world_ray(cx, cy, camera, image_pose, relief_ratio=0.0):
    params = camera["params"]

    # For SIMPLE_RADIAL:
    # params = [f, cx, cy, k]
    f = params[0]
    pp_x = params[1]
    pp_y = params[2]

    corrected = relief_correct_centroid(
        cx, cy, pp_x, pp_y, relief_ratio=relief_ratio
    )

    cx_corr, cy_corr = corrected

    x = (cx_corr - pp_x) / f
    y = (cy_corr - pp_y) / f

    ray_cam = np.array([x, y, 1.0])
    ray_cam = ray_cam / np.linalg.norm(ray_cam)

    R = qvec_to_rotmat(image_pose["qvec"])
    t = image_pose["tvec"]

    # Camera center in COLMAP world
    C = -R.T @ t

    # Ray direction in COLMAP world
    ray_world = R.T @ ray_cam
    ray_world = ray_world / np.linalg.norm(ray_world)

    return C, ray_world, corrected


# -----------------------------
# Least-squares multi-ray intersection
# -----------------------------
def triangulate_from_rays(origins, directions):
    """
    Finds point X minimizing distance to all 3D rays.
    """

    A = np.zeros((3, 3))
    b = np.zeros(3)

    I = np.eye(3)

    for C, d in zip(origins, directions):
        d = d / np.linalg.norm(d)
        P = I - np.outer(d, d)

        A += P
        b += P @ C

    X = np.linalg.solve(A, b)
    return X


# -----------------------------
# Distance from point to ray
# -----------------------------
def point_to_ray_distance(X, C, d):
    d = d / np.linalg.norm(d)
    return np.linalg.norm(np.cross(X - C, d))


# -----------------------------
# Main test
# -----------------------------
def main():
    cameras_path = "../files/cameras.txt"
    images_path = "../files/images.txt"
    centroids_path = "../files/centroid.csv"

    relief_ratio = 0.0 # try 0.0, 0.1, 0.2, 0.25

    cameras = read_cameras_txt(cameras_path)
    print(cameras)
    images = read_images_txt(images_path)
    print(images)
    centroids = pd.read_csv(centroids_path)

    all_point = []

    for tree_id, tree_rows in centroids.groupby("tree_id"):
    
        print("Processing Tree:", tree_id)
        origins = []
        directions = []
        used_images = []

        
        for _, row in tree_rows.iterrows():
            image_name = row["image"]
            cx = float(row["cx"])
            cy = float(row["cy"])

            if image_name not in images:
                print(f"Skipping {image_name}: not found in COLMAP images.txt")
                continue

            image_pose = images[image_name]
            camera = cameras[image_pose["camera_id"]]

            C, ray, corrected = pixel_to_world_ray(
                cx, cy, camera, image_pose, relief_ratio=relief_ratio
            )

            origins.append(C)
            directions.append(ray)
            used_images.append(image_name)

            #print(f"{image_name}")
           # print(f"  original centroid:  ({cx:.2f}, {cy:.2f})")
            #print(f"  corrected centroid: ({corrected[0]:.2f}, {corrected[1]:.2f})")
           # print(f"  camera center:      {C}")
           # print()

        print(origins)
        print(directions)
        origins = np.array(origins)
        directions = np.array(directions)

      

        if len(origins) < 2:
            raise ValueError("Need at least 2 centroid observations to triangulate.")

   
        X = triangulate_from_rays(origins, directions)

        all_point.append([
            tree_id,
            X
        ])
        print("=================================")
        print("Estimated 3D tree position:")
        print(X)
        print("=================================")

        distances = []

        for img, C, d in zip(used_images, origins, directions):
            dist = point_to_ray_distance(X, C, d)
            distances.append(dist)
            print(f"{img}: distance to estimated point = {dist:.4f}")

        print("---------------------------------")
        print(f"Mean ray error:   {np.mean(distances):.4f}")
        print(f"Median ray error: {np.median(distances):.4f}")
        print(f"Max ray error:    {np.max(distances):.4f}")

        # Simple 3D visualization
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        ax.scatter(origins[:, 0], origins[:, 1], origins[:, 2], label="Camera centers")
        ax.scatter(X[0], X[1], X[2], marker="x", s=100, label="Estimated tree point")

        for C, d in zip(origins, directions):
            line = np.array([C, C + d * 5])
            ax.plot(line[:, 0], line[:, 1], line[:, 2])

        ax.set_title("Camera Rays and Estimated Tree Point")
        ax.legend()
        #plt.savefig(f"../results/{tree_id}.png")
        plt.show()
      
   

if __name__ == "__main__":
    main()