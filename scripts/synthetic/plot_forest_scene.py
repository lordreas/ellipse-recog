"""Static explanation of the shared cylinder/sphere world and query observation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ellipse_recog.synthetic.forest import Forest,forest_queries

root=Path('data/benchmarks/forest/figures');root.mkdir(parents=True,exist_ok=True)
w=Forest.create(16,7301);c=w.sample(512);q=forest_queries(w,c,1,0,7492)[0]
fig=plt.figure(figsize=(14,6));ax=fig.add_subplot(121,projection='3d');ax.scatter(*c['x'].T,c=c['f'],s=2,alpha=.8)
ax.set_title('Noise-free forest map · persistent random surface colors')
ax.set_xlabel('x (m)');ax.set_ylabel('y (m)');ax.set_zlabel('z (m)');ax.set_box_aspect((2,2,1))
bx=fig.add_subplot(122,projection='3d');bx.scatter(*q['x'].T,c=q['f'],s=10)
bx.set_title('Local observation · unknown SE(3) pose + noise + dropout')
bx.set_xlabel('local x');bx.set_ylabel('local y');bx.set_zlabel('local z');bx.set_box_aspect((1,1,1))
fig.text(.05,.02,'Cylinder trunks + spherical crowns. Query RGB comes from the same random surface texture; independent resampling is a separate stress test.',fontsize=10)
for ext in ('png','pdf','svg'):fig.savefig(root/f'00_forest_world.{ext}',dpi=160,bbox_inches='tight')
plt.close(fig)
