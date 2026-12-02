"""Synthetic RGB annotation regressions, not environment experiment data."""
import numpy as np
from Mini.contact_physics_v1.visual_measurements import rgb_measurements


def test_thin_gold_needle_alone_is_not_an_object_annotation():
    image=np.full((128,128,3),80,dtype=np.uint8)
    image[20:100,60:65]=[200,180,80]
    _,visible,_=rgb_measurements(dict(fixed_detail=image,wrist=image))
    assert not visible[:,0].any()


def test_compact_gold_body_is_retained_but_needle_branch_does_not_drag_center():
    image=np.full((128,128,3),80,dtype=np.uint8)
    image[55:95,45:85]=[180,130,25]
    image[10:65,48:53]=[200,180,80]
    point,visible,_=rgb_measurements(dict(fixed_detail=image,wrist=image))
    assert visible[:,0].all()
    assert np.linalg.norm(point[0,0]-[65.,75.])<4


def test_cyan_ring_annotation_survives_object_specific_compactness_filter():
    image=np.full((128,128,3),80,dtype=np.uint8)
    image[50:53,45:85]=[0,180,170];image[90:93,45:85]=[0,180,170]
    image[50:93,45:48]=[0,180,170];image[50:93,82:85]=[0,180,170]
    _,visible,_=rgb_measurements(dict(fixed_detail=image,wrist=image))
    assert visible[:,1].all()
