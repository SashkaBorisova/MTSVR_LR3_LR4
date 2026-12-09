import numpy as np
from PIL import Image
from geometry import normalize
from reflection_models import shade


def project_vertices(vertices, camera, width, height):
    position = np.asarray(camera['position'],float)
    target = np.asarray(camera['target'],float)
    view = normalize(position-target)
    up = normalize(camera['up'])
    right = normalize(np.cross(up,view))
    if np.linalg.norm(view)<0.99 or np.linalg.norm(right)<0.99:
        raise ValueError('Некорректное направление камеры или up')
    up = np.cross(view,right)
    rel = vertices-target
    scale = min(width,height)/camera['ortho_size']
    return np.column_stack((width/2+scale*(rel@right),height/2-scale*(rel@up),rel@view)),view


def render_bmp(vertices, faces, normals, cfg):
    out = cfg['output']
    w,h = out['width'],out['height']
    points,view = project_vertices(vertices,cfg['camera'],w,h)
    depth = np.full((h,w),-np.inf)
    normal_buffer = np.zeros((h,w,3))
    for face in faces:
        p,q,r = points[face]
        x0=max(0,int(np.floor(min(p[0],q[0],r[0]))))
        x1=min(w-1,int(np.ceil(max(p[0],q[0],r[0]))))
        y0=max(0,int(np.floor(min(p[1],q[1],r[1]))))
        y1=min(h-1,int(np.ceil(max(p[1],q[1],r[1]))))
        if x1<x0 or y1<y0:
            continue
        den=(q[1]-r[1])*(p[0]-r[0])+(r[0]-q[0])*(p[1]-r[1])
        if abs(den)<1e-12:
            continue
        yy,xx=np.mgrid[y0:y1+1,x0:x1+1]
        xx,yy=xx+0.5,yy+0.5
        a=((q[1]-r[1])*(xx-r[0])+(r[0]-q[0])*(yy-r[1]))/den
        b=((r[1]-p[1])*(xx-r[0])+(p[0]-r[0])*(yy-r[1]))/den
        c=1-a-b
        z=a*p[2]+b*q[2]+c*r[2]
        local=depth[y0:y1+1,x0:x1+1]
        mask=(a>=-1e-9)&(b>=-1e-9)&(c>=-1e-9)&(z>local)
        local[mask]=z[mask]
        n=a[...,None]*normals[face[0]]+b[...,None]*normals[face[1]]+c[...,None]*normals[face[2]]
        normal_buffer[y0:y1+1,x0:x1+1][mask]=n[mask]
    visible=np.isfinite(depth)
    if not visible.any():
        raise ValueError('Объект не попадает в кадр')
    image=np.empty((h,w,3),dtype=np.uint8)
    image[:]=out['background']
    n=normal_buffer[visible]
    # Двустороннее освещение открытой оболочки.
    n=np.where((n@view<0)[:,None],-n,n)
    image[visible]=shade(n,cfg['light'],view,cfg['reflection_model']['type'],cfg['reflection_model'])
    return Image.fromarray(image),int(visible.sum())
