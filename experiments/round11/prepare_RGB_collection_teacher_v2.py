"""Separate saturated gold cube pixels from pale metallic tool highlights."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'rgb_full_task_collection_teacher.py').read_text(encoding='utf-8')
anchor='from scipy.spatial.transform import Rotation\n'
insert='''from scipy.spatial import ConvexHull
import cv2

def _saturated_gold_component(image):
    hsv=cv2.cvtColor(np.ascontiguousarray(image),cv2.COLOR_RGB2HSV)
    h,s,v=hsv.transpose(2,0,1)
    mask=(h>=10)&(h<=45)&(s>=145)&(v>=15)&(v<=230)
    labels,n=ndimage.label(mask)
    if not n:raise ValueError('Saturated gold object is not visible')
    sizes=np.bincount(labels.ravel());sizes[0]=0;mask=labels==sizes.argmax()
    yy,xx=np.nonzero(mask)
    if len(xx)<48:raise ValueError('Insufficient visible saturated gold pixels')
    points=np.c_[xx+.5,yy+.5];hull=ConvexHull(points)
    return dict(mask=mask,polygon=points[hull.vertices],center=points.mean(0),pixels=len(xx))
'''
assert text.count(anchor)==1;text=text.replace(anchor,anchor+insert,1)
text=text.replace("components=[_gold_component(image,self.cfg) for image in images]", "components=[_saturated_gold_component(image) for image in images]")
compile(text,'rgb_full_task_collection_teacher_v2.py','exec');(HERE/'rgb_full_task_collection_teacher_v2.py').write_text(text,encoding='utf-8')
print('Prepared RGB-only saturated object segmentation; no private pose input.')
