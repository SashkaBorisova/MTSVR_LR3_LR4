import numpy as np
from pathlib import Path


def read_depth_map(path):
    path = Path(path)
    if path.stat().st_size % 8:
        raise ValueError('Некорректный размер DAT')
    data = np.fromfile(path, dtype='<f8')
    if data.size < 2 or not np.all(np.isfinite(data)):
        raise ValueError('Некорректная карта глубины')
    h, w = data[:2]
    if h < 2 or w < 2 or not h.is_integer() or not w.is_integer():
        raise ValueError('Некорректные размеры карты')
    h, w = int(h), int(w)
    if data.size != 2 + h*w:
        raise ValueError('Размер карты не соответствует заголовку')
    return data[2:].reshape(h, w)


def triangulate(depth, step=1.0):
    if depth.ndim != 2 or min(depth.shape) < 2 or not np.all(np.isfinite(depth)) or not np.isfinite(step) or step <= 0:
        raise ValueError('Некорректная сетка')
    h, w = depth.shape
    rows, cols = np.nonzero(depth)
    vertices = np.column_stack((cols*step, rows*step, depth[rows, cols]))
    ids = np.full((h,w), -1, dtype=np.int32)
    ids[rows,cols] = np.arange(len(rows))
    faces = []
    for y in range(h-1):
        for x in range(w-1):
            a,b,d,c = ids[y,x],ids[y,x+1],ids[y+1,x],ids[y+1,x+1]
            if min(a,b,c,d) < 0:
                continue
            ac,bd = vertices[a]-vertices[c], vertices[b]-vertices[d]
            if ac@ac <= bd@bd:
                faces.extend(((a,b,c),(a,c,d)))
            else:
                faces.extend(((a,b,d),(b,c,d)))
    return vertices, np.asarray(faces,dtype=np.int32).reshape(-1,3)


def normalize(v):
    v = np.asarray(v,dtype=float)
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def calculate_normals(vertices, faces):
    triangles = vertices[faces]
    cross = np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(normals,faces[:,i],cross)
    return normalize(normals), normalize(cross)
