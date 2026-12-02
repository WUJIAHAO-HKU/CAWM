import unittest
import numpy as np
from cad_frustum_clip import project_mesh_mask
from visual_pose_fit_mesh_v1 import _rasterize_triangles

K=np.array([[19.,0,16.],[0,19.,16.],[0,0,1.]])
TRI=np.array([[0,1,2]])
def projected(vertices):
    h=vertices@K.T;return h[:,:2]/h[:,2:]
def ray_triangle_mask(vertices):
    yy,xx=np.mgrid[:32,:32];rays=np.stack((xx+.5,yy+.5,np.ones_like(xx)),-1)@np.linalg.inv(K).T
    a,b,c=vertices;e1=b-a;e2=c-a;h=np.cross(rays,e2);det=h@e1
    good=np.abs(det)>1e-14;inv=np.zeros_like(det);inv[good]=1/det[good]
    s=-a;u=np.einsum('...i,i->...',h,s)*inv;q=np.cross(s,e1)
    v=(rays@q)*inv;t=(e2@q)*inv
    return good&(u>=0)&(v>=0)&(u+v<=1)&(t>1e-12)
class FrustumClip(unittest.TestCase):
    def test_all_front_keeps_original_pixel_mask(self):
        vertices=np.array([[-.21,-.17,.8],[.31,-.17,.8],[.06,.23,.8]])
        actual,_=project_mesh_mask((32,32),vertices,K,TRI,_rasterize_triangles)
        self.assertTrue(np.array_equal(actual,_rasterize_triangles((32,32),projected(vertices),TRI)))
    def test_fully_behind_mesh_never_becomes_unknown(self):
        vertices=np.array([[-.2,-.1,-.8],[.3,-.1,-.8],[.1,.2,-.8]])
        actual,details=project_mesh_mask((32,32),vertices,K,TRI,_rasterize_triangles)
        self.assertFalse(actual.any());self.assertEqual(details['fully_behind_triangles'],1)
    def test_crossing_triangle_matches_independent_positive_ray_intersection(self):
        vertices=np.array([[-.13,-.11,.23],[.17,-.07,.31],[.03,.19,-.12]])
        actual,details=project_mesh_mask((32,32),vertices,K,TRI,_rasterize_triangles)
        self.assertTrue(np.array_equal(actual,ray_triangle_mask(vertices)))
        self.assertEqual(details['plane_crossing_triangles'],1);self.assertGreater(details['clipped_triangles'],0)

if __name__=='__main__':unittest.main(verbosity=2)
