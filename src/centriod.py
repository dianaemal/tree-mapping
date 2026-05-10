import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
list_files = os.listdir("../data/masks/tree1/")
output_file = "../files/centroid.csv"

centroid_list = [
    ["image", "tree_id", "cx", "cy"]
]
for f in list_files:
    # Path to the mask image you downloaded from SAM demo
    mask_file_path = f"../data/masks/tree1/{f}" 

    # Load the mask as a grayscale image
    # cv2.IMREAD_GRAYSCALE ensures it's loaded as a single channel, 8-bit image
    loaded_mask = cv2.imread(mask_file_path, cv2.IMREAD_GRAYSCALE)

    if loaded_mask is None:
        print(f"Error: Mask image not found at {mask_file_path}")
    else:
        # The loaded mask should already be binary (0 for background, non-zero for foreground)
        # You might want to ensure it's strictly 0 or 255 if it came with other values
        _, binary_mask = cv2.threshold(loaded_mask, 128, 255, cv2.THRESH_BINARY)

        # Now, proceed with centroid calculation:
        moments = cv2.moments(binary_mask)

        if moments["m00"] != 0:
            centroid_x = int(moments["m10"] / moments["m00"])
            centroid_y = int(moments["m01"] / moments["m00"])
            print(f"Centroid (x, y) for this tree mask: ({centroid_x}, {centroid_y})")

            f_changed = f.replace(".png", ".JPG")
            centroid_list.append(
                [f_changed, "tree1", centroid_x, centroid_y]
            )

           

            # Optional: Visualize the mask with its centroid
            #display_mask_color = cv2.cvtColor(binary_mask, cv2.COLOR_GRAY2BGR) # Convert to color for the circle
            #cv2.circle(display_mask_color, (centroid_x, centroid_y), 10, (0, 0, 255), -1) # Draw red circle
            #plt.imshow(cv2.cvtColor(display_mask_color, cv2.COLOR_BGR2RGB))
            #plt.title(f"Mask with Centroid: ({centroid_x}, {centroid_y})")
            #plt.axis('off')
            #plt.show()

        else:
            print("The mask has no detected area, cannot compute centroid.")

print(centroid_list)

with open(output_file, 'w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(centroid_list)