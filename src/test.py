import numpy as np
import matplotlib.pyplot as plt
all_points = [[1, 1.30772857, 0.08856541, 4.36713179],
               [2, 3.16003324, 1.30853336, 3.96192826],
                [3, 0.38234801, -0.82075831,  4.67993767],
                [4, 0.42721111, -2.56678078,  4.90797571],
                [5, 0.39366831, -2.10967709,  4.87302509],
                [6,4.48200843, 1.37385655, 3.8377622 ],
                [7, 4.03025646, 1.39543242, 3.92707339],
                [8, 2.2512181 , 0.53472779, 4.26503283],
                [9,  0.36902314, -1.22082011,  4.72294069],
                [10, 0.65375971, -0.51847299,  4.57104641],
                [11, 5.35474745, 1.34945533, 3.92471513],
                [12,  0.68544151, -4.23988151,  5.25390828],
                [13, 6.689491  , 1.31182914, 3.9077173 ],
                [14, 0.96016558, -0.21720127,  4.4880107],
                [15, 0.35462671, -1.6691979 ,  4.82149118],
                [16, 3.57413482, 1.32959156, 3.87258084],
                [17, 6.26585999, 1.33302321, 3.8798076 ],
                [18,  0.57409825, -3.38053682,  5.17143193],
                [19, 7.16176573, 1.31652667, 3.87643474],
                [20, 4.91348803, 1.37398544, 3.92709933]]

points = np.array([
    [p[1], p[2], p[3]]
    for p in all_points
])

fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    points[:,0],
    points[:,1],
    points[:,2],
    s=60
)

# optional labels
for tree_id, x, y, z in all_points:
    ax.text(x, y, z, f"T{tree_id}", fontsize=8)

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("3D Tree Locations")

plt.show()

X, Y, Z = points[:,0], points[:,1], points[:,2]

plt.figure(figsize=(8,6))
plt.scatter(X, Y, c=Z, cmap='viridis', s=80)
plt.colorbar(label='Z value (COLMAP units)')
plt.xlabel('X')
plt.ylabel('Y')
plt.title('3D Tree Positions Colored by Height')
plt.show()