
"""ЛР №3. Вариант 3: конвертация карты глубины в PLY и визуализация OpenGL."""

import argparse
from pathlib import Path

import numpy as np


def read_depth_map(path):
    """Чтение бинарной карты глубины из DAT."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")

    data = np.fromfile(path, dtype="<f8")
    if data.size < 2 or not np.all(np.isfinite(data[:2])):
        raise ValueError("Некорректный заголовок карты глубины")

    height, width = data[:2]
    if height < 2 or width < 2 or not height.is_integer() or not width.is_integer():
        raise ValueError("Некорректные Height и Width")

    height, width = int(height), int(width)
    if data.size != 2 + height * width:
        raise ValueError("Количество значений не соответствует размеру карты")

    depth = data[2:].reshape(height, width)
    if not np.all(np.isfinite(depth)):
        raise ValueError("Карта содержит NaN или бесконечность")

    return depth


def triangulate(depth, step=1.0):
    """Построение треугольной сетки с выбором кратчайшей диагонали."""
    depth = np.asarray(depth, dtype=np.float64)

    if depth.ndim != 2 or min(depth.shape) < 2:
        raise ValueError("Размер карты должен быть не менее 2 x 2")
    if not np.all(np.isfinite(depth)) or not np.isfinite(step) or step <= 0:
        raise ValueError("Недопустимые значения карты или шаг сетки")

    height, width = depth.shape
    rows, cols = np.nonzero(depth)

    vertices = np.column_stack((
        cols * step,
        rows * step,
        depth[rows, cols]
    ))

    ids = np.full((height, width), -1, dtype=np.int32)
    ids[rows, cols] = np.arange(len(rows), dtype=np.int32)
    faces = []

    for y in range(height - 1):
        for x in range(width - 1):
            a, b = int(ids[y, x]), int(ids[y, x + 1])
            d, c = int(ids[y + 1, x]), int(ids[y + 1, x + 1])

            if min(a, b, c, d) < 0:
                continue

            ac = vertices[a] - vertices[c]
            bd = vertices[b] - vertices[d]

            if np.dot(ac, ac) <= np.dot(bd, bd):
                faces.extend(((a, b, c), (a, c, d)))
            else:
                faces.extend(((a, b, d), (b, c, d)))

    return vertices, np.asarray(faces, dtype=np.int32).reshape(-1, 3)


def write_ply(path, vertices, faces):
    """Экспорт треугольной сетки в ASCII PLY."""
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Невозможно экспортировать пустую сетку")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="ascii", newline="\n") as file:
        file.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {len(vertices)}\n"
            "property double x\nproperty double y\nproperty double z\n"
            f"element face {len(faces)}\n"
            "property list uchar int vertex_indices\nend_header\n"
        )

        for x, y, z in vertices:
            file.write(f"{x:.17g} {y:.17g} {z:.17g}\n")

        for a, b, c in faces:
            file.write(f"3 {a} {b} {c}\n")


def build_display_list(vertices, faces, gl):
    """Подготовка геометрии для отображения средствами OpenGL."""
    list_id = gl.glGenLists(1)
    if not list_id:
        raise RuntimeError("Не удалось создать список отображения OpenGL")

    gl.glNewList(list_id, gl.GL_COMPILE)
    gl.glBegin(gl.GL_TRIANGLES)
    gl.glColor3f(0.35, 0.72, 0.85)

    for a, b, c in faces:
        p, q, r = vertices[a], vertices[b], vertices[c]
        normal = np.cross(q - p, r - p)
        length = np.linalg.norm(normal)

        if length < 1e-12:
            continue

        gl.glNormal3dv(normal / length)
        gl.glVertex3dv(p)
        gl.glVertex3dv(q)
        gl.glVertex3dv(r)

    gl.glEnd()
    gl.glEndList()

    return list_id


def visualize_opengl(vertices, faces):
    """Визуализация 3D-модели с OpenGL и управлением через Pygame."""
    import pygame
    from OpenGL import GL as gl, GLU as glu

    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Нет геометрии для отображения")

    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    display_vertices = vertices - center
    radius = max(float(np.linalg.norm(np.ptp(display_vertices, axis=0))) / 2, 1.0)

    state = {
        "rx": 65.0,
        "ry": -30.0,
        "distance": radius * 3.5,
        "wire": False,
        "drag": False
    }

    pygame.init()
    list_id = 0

    try:
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 2)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 1)

        pygame.display.set_mode(
            (1100, 800),
            pygame.DOUBLEBUF | pygame.OPENGL
        )
        pygame.display.set_caption("ЛР 3 — вариант 3 — OpenGL")

        version = gl.glGetString(gl.GL_VERSION)
        if version is None:
            raise RuntimeError("Не удалось создать контекст OpenGL")

        print("OpenGL:", version.decode(errors="replace"))

        gl.glClearColor(0.10, 0.12, 0.16, 1)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_NORMALIZE)
        gl.glEnable(gl.GL_COLOR_MATERIAL)
        gl.glEnable(gl.GL_LIGHTING)
        gl.glEnable(gl.GL_LIGHT0)

        gl.glColorMaterial(
            gl.GL_FRONT_AND_BACK,
            gl.GL_AMBIENT_AND_DIFFUSE
        )

        gl.glLightModeli(gl.GL_LIGHT_MODEL_TWO_SIDE, gl.GL_TRUE)
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_POSITION, (0.3, -0.4, 1.0, 0.0))
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_DIFFUSE, (0.9, 0.9, 0.9, 1.0))
        gl.glLightfv(gl.GL_LIGHT0, gl.GL_AMBIENT, (0.25, 0.25, 0.25, 1.0))

        list_id = build_display_list(display_vertices, faces, gl)
        clock = pygame.time.Clock()
        running = True

        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_w:
                        state["wire"] = not state["wire"]
                    elif event.key == pygame.K_r:
                        state.update(
                            rx=65.0,
                            ry=-30.0,
                            distance=radius * 3.5
                        )

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    state["drag"] = True

                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    state["drag"] = False

                elif event.type == pygame.MOUSEMOTION and state["drag"]:
                    dx, dy = event.rel
                    state["ry"] += dx * 0.45
                    state["rx"] += dy * 0.45

                elif event.type == pygame.MOUSEWHEEL:
                    state["distance"] = float(np.clip(
                        state["distance"] * 0.88 ** event.y,
                        radius * 0.3,
                        radius * 40.0
                    ))

            width, height = pygame.display.get_window_size()
            if width <= 0 or height <= 0:
                continue

            gl.glViewport(0, 0, width, height)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)

            gl.glMatrixMode(gl.GL_PROJECTION)
            gl.glLoadIdentity()
            glu.gluPerspective(
                45,
                width / height,
                radius * 0.01,
                radius * 100
            )

            gl.glMatrixMode(gl.GL_MODELVIEW)
            gl.glLoadIdentity()
            gl.glTranslatef(0, 0, -state["distance"])
            gl.glRotatef(state["rx"], 1, 0, 0)
            gl.glRotatef(state["ry"], 0, 0, 1)

            gl.glPolygonMode(
                gl.GL_FRONT_AND_BACK,
                gl.GL_LINE if state["wire"] else gl.GL_FILL
            )

            if state["wire"]:
                gl.glDisable(gl.GL_LIGHTING)
            else:
                gl.glEnable(gl.GL_LIGHTING)

            gl.glCallList(list_id)
            pygame.display.flip()
            clock.tick(60)

    finally:
        if list_id and pygame.display.get_init() and pygame.display.get_surface():
            gl.glDeleteLists(list_id, 1)
        pygame.quit()


def main():
    """Чтение данных, триангуляция, экспорт и визуализация."""
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="ЛР № 3, вариант 3")

    parser.add_argument(
        "--input",
        type=Path,
        default=root / "data" / "DepthMap_3.dat"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "output" / "DepthMap_3.ply"
    )
    parser.add_argument(
        "--no-view",
        action="store_true",
        help="Только экспорт"
    )

    args = parser.parse_args()

    depth = read_depth_map(args.input)
    vertices, faces = triangulate(depth)

    print(f"Карта: {depth.shape[1]} x {depth.shape[0]}")
    print(f"Вершины: {len(vertices)}; треугольники: {len(faces)}")

    write_ply(args.output, vertices, faces)
    print(f"PLY сохранён: {args.output.resolve()}")

    if not args.no_view:
        print("ЛКМ — вращение, колесо — масштаб, W — сетка, R — сброс, Esc — выход")
        visualize_opengl(vertices, faces)


if __name__ == "__main__":
    main()
