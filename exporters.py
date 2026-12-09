from pathlib import Path


def write_ply(path, vertices, faces):
    with Path(path).open('w',encoding='ascii') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        for x,y,z in vertices:
            f.write(f'{x:.17g} {y:.17g} {z:.17g}\n')
        for a,b,c in faces:
            f.write(f'3 {a} {b} {c}\n')


def write_obj(path, vertices, faces):
    with Path(path).open('w',encoding='ascii') as f:
        f.write('# Depth map surface\n')
        for x,y,z in vertices:
            f.write(f'v {x:.17g} {y:.17g} {z:.17g}\n')
        for a,b,c in faces:
            f.write(f'f {a+1} {b+1} {c+1}\n')


def write_stl(path, vertices, faces, face_normals):
    with Path(path).open('w',encoding='ascii') as f:
        f.write('solid depth_map\n')
        for face,n in zip(faces,face_normals):
            f.write('  facet normal %.17g %.17g %.17g\n    outer loop\n'%tuple(n))
            for v in vertices[face]:
                f.write('      vertex %.17g %.17g %.17g\n'%tuple(v))
            f.write('    endloop\n  endfacet\n')
        f.write('endsolid depth_map\n')


def export_mesh(path, fmt, vertices, faces, face_normals):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix.lower() != '.'+fmt:
        raise ValueError('Расширение файла не соответствует формату экспорта')
    if fmt=='ply':
        write_ply(path,vertices,faces)
    elif fmt=='obj':
        write_obj(path,vertices,faces)
    elif fmt=='stl':
        write_stl(path,vertices,faces,face_normals)
    else:
        raise ValueError('Допустимые форматы: ply, obj, stl')
