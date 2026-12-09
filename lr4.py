import argparse
import json
from pathlib import Path
import numpy as np
from geometry import read_depth_map, triangulate, calculate_normals
from reflection_models import MODELS
from renderer import render_bmp
from exporters import export_mesh

ROOT = Path(__file__).resolve().parent


def load_config(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        cfg = json.load(f)
    p = cfg['reflection_model'];
    out = cfg['output'];
    light = cfg['light'];
    cam = cfg['camera']
    if p['type'] not in MODELS or out['format'] not in ('ply', 'obj', 'stl'):
        raise ValueError('Неизвестная модель отражения или формат')
    if cam['projection'] != 'orthographic':
        raise ValueError('Поддерживается ортографическая проекция')
    for v in (cam['position'], cam['target'], cam['up'], light['direction']):
        if np.asarray(v).shape != (3,) or not np.all(np.isfinite(v)):
            raise ValueError('Ожидается конечный трёхмерный вектор')
    if np.linalg.norm(light['direction']) <= 1e-12:
        raise ValueError('Нулевое направление света')
    for v in (p['color'], light['color'], out['background']):
        if np.asarray(v).shape != (3,) or not np.all(np.isfinite(v)) or min(v) < 0 or max(v) > 255:
            raise ValueError('Цвет должен содержать три компоненты 0–255')
    values = [p['ambient'], p['diffuse'], p['specular'], p['shininess'], p['roughness'], light['intensity'],
              cam['ortho_size']]
    if not np.all(np.isfinite(values)) or min(values) < 0 or p['shininess'] <= 0 or p['roughness'] > np.pi / 2 or cam[
        'ortho_size'] <= 0:
        raise ValueError('Некорректные параметры освещения или камеры')
    if any(type(out[k]) is not int or not 1 <= out[k] <= 4096 for k in ('width', 'height')):
        raise ValueError('Некорректный размер изображения')
    if Path(out['image_name']).suffix.lower() != '.bmp':
        raise ValueError('Изображение должно иметь расширение BMP')
    return cfg


def main():
    parser = argparse.ArgumentParser(description='ЛР 4 — вариант 3')
    parser.add_argument('--config', type=Path, default=ROOT / 'config.json')
    parser.add_argument('--view', action='store_true',
                        help='Дополнительная проверка геометрии средствами OpenGL из ЛР 3')
    args = parser.parse_args()
    cfg = load_config(args.config)
    depth = read_depth_map(ROOT / cfg['input']['file_name'])
    vertices, faces = triangulate(depth, cfg['input'].get('step', 1.0))
    if not len(faces):
        raise ValueError('Пустая сетка')
    normals, face_normals = calculate_normals(vertices, faces)
    out = cfg['output']
    mesh_path = ROOT / out['file_name'];
    image_path = ROOT / out['image_name']
    export_mesh(mesh_path, out['format'], vertices, faces, face_normals)
    image, pixels = render_bmp(vertices, faces, normals, cfg)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(image_path, format='BMP')
    print(f'Карта глубины: {depth.shape[1]} x {depth.shape[0]}')
    print(f'Вершины: {len(vertices)}; треугольники: {len(faces)}')
    print(f'Модель отражения: {cfg["reflection_model"]["type"]}')
    print(f'Направление света L: {cfg["light"]["direction"]}')
    print(f'Положение камеры: {cfg["camera"]["position"]}')
    print(f'Изображение: {image.size[0]} x {image.size[1]}; пикселей объекта: {pixels}')
    print(f'BMP: {image_path}\nОболочка: {mesh_path}')
    if args.view:
        from main import visualize_opengl
        visualize_opengl(vertices, faces)


if __name__ == '__main__':
    main()
