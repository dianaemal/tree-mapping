import os

file_path = "../data/raw/gcp_file.txt"
output_gcp_file = "/Users/dianaemal/downloads/my_colmap_project/workspace/gcp_colmap.txt"
counter = 0
gcp_entries = []
with open(file_path, "r") as f_in:

    first_line = f_in.readline()
    if not first_line.startswith("+proj"):
        f_in.seek(0)

    for line in f_in:
        parts = line.strip().split("\t")
        if len(parts) == 6: # Ensure it's a valid data line
            utm_x = float(parts[0])
            utm_y = float(parts[1])
            utm_z = float(parts[2]) # Use the '3' as Z_WORLD as discussed
            pixel_x = float(parts[3])
            pixel_y = float(parts[4])
            image_filename = parts[5]
            # Format for COLMAP: POINT_ID IMAGE_NAME PX_X PX_Y X_WORLD Y_WORLD Z_WORLD
            gcp_entries.append(
                f"{counter} {image_filename} {pixel_x} {pixel_y} {utm_x} {utm_y} {utm_z}"
            )
            counter += 1

with open(output_gcp_file, "w") as f_out:
    for entry in gcp_entries:
        f_out.write(entry + "\n")

print(f"COLMAP-formatted GCP file created: {output_gcp_file}")
print(f"Number of GCP entries: {counter}")
