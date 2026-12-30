"""对经过身份校验的 GLI 检查生成独立的 glTF 2.0 二进制文件。"""
import json
import struct

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

from preview import GRID, paired, restore, restore_mask, secondary, multiclass_labels

LIMIT = 20_000_000
CENTER = (np.array(GRID, np.float32)-1)/2


def simplify(vertices, faces, width):
    """把同一小格内的顶点合并到质心，重新索引三角形，去掉退化面和重复面。"""
    cell = np.floor((vertices+width/2)/width).astype(np.int64)
    key = (cell[:, 0]*1024 + cell[:, 1])*1024 + cell[:, 2]
    _, index, counts = np.unique(key, return_inverse=True, return_counts=True)
    vertices = np.column_stack([np.bincount(index, weights=v)/counts for v in vertices.T])
    f = index[faces]
    a, b, c = f.T
    f = f[(a != b) & (b != c) & (c != a)]
    ordered = np.sort(f, axis=1)
    _, keep = np.unique((ordered[:, 0]*len(counts)+ordered[:, 1])*len(counts)+ordered[:, 2],
                        return_index=True)
    used, remap = np.unique(f[keep].ravel(), return_inverse=True)
    return vertices[used], remap.reshape(-1, 3)


def mesh(data, brain):
    # 先在原网格提取表面，再按空间小格对顶点降采样。保留 T1ce 外轮廓的细节。
    if brain:
        filled = ndimage.binary_fill_holes(data != 0)
        field = ndimage.gaussian_filter(filled.astype(np.float32), .72)
    else:
        field = data
    vertices, faces, _, _ = marching_cubes(np.pad(field, 1), level=.5, allow_degenerate=False)
    vertices -= 1
    if brain:
        vertices, faces = simplify(vertices, faces, 1.55)
    elif len(faces) > 160_000:
        vertices, faces = simplify(vertices, faces, 1.0)
    if not len(faces) or len(faces) > 700_000:
        raise ValueError("网格异常")
    # z,y,x -> 患者左、上、前。居中并换成 glTF 标准米。用有向体积校正绕序。
    pos = ((vertices-CENTER)[:, [2, 0, 1]] * [.001, .001, -.001]).astype("<f4")
    a, b, c = pos[faces].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    if np.sum(a*normals) < 0:
        faces = faces[:, ::-1]
        normals *= -1
    smooth = np.zeros_like(pos)
    for i in range(3):
        np.add.at(smooth, faces[:, i], normals)
    length = np.linalg.norm(smooth, axis=1)
    smooth[length == 0] = [0, 1, 0]
    smooth[length != 0] /= length[length != 0, None]
    # 仅平滑光照法线，保留离散小区域的原始顶点、体素和切片位置。
    if not brain:
        for _ in range(2):
            adjacent = smooth[faces].sum(axis=1)
            averaged = np.zeros_like(smooth)
            for i in range(3):
                np.add.at(averaged, faces[:, i], adjacent)
            smooth += averaged / np.maximum(np.linalg.norm(averaged, axis=1, keepdims=True), 1e-8)
            smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-8)
    return pos, smooth, faces.astype("<u2" if len(pos) < 65535 else "<u4").ravel()


def glb(meshes, extras):
    binary = bytearray()
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[], extras=extras)],
               nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[])

    def add(values, kind, code, target, bounds=False):
        idx = len(doc["bufferViews"])
        doc["bufferViews"].append(dict(buffer=0, byteOffset=len(binary),
                                       byteLength=values.nbytes, target=target))
        binary.extend(values.tobytes())
        binary.extend(bytes(-len(binary) % 4))
        accessor = dict(bufferView=idx, componentType=code, count=len(values), type=kind)
        if bounds:
            accessor.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        doc["accessors"].append(accessor)
        return idx

    for i, (name, (pos, normals, faces)) in enumerate(meshes):
        brain = name == "Brain"
        color = {"Brain": [.075, .32, .78, .19], "Tumor": [1., .13, .035, 1.],
                 "NCR": [.12, .46, 1., 1.], "ED": [.06, .69, .37, 1.],
                 "ET": [1., .17, .10, 1.],
                 "Only2D": [.08, .44, 1., 1.], "Only25D": [1., .41, .048, 1.],
                 "Overlap": [.04, .77, .45, 1.]}[name]
        doc["scenes"][0]["nodes"].append(i)
        doc["nodes"].append(dict(name=name, mesh=i))
        doc["materials"].append(dict(name=name, alphaMode="BLEND" if brain else "OPAQUE",
            doubleSided=False, pbrMetallicRoughness=dict(baseColorFactor=color, metallicFactor=0,
                                                        roughnessFactor=.6 if brain else .68)))
        prim = dict(attributes=dict(POSITION=add(pos, "VEC3", 5126, 34962, True),
                                    NORMAL=add(normals, "VEC3", 5126, 34962)),
                    indices=add(faces, "SCALAR", 5123 if faces.itemsize == 2 else 5125, 34963),
                    material=i)
        doc["meshes"].append(dict(name=name, primitives=[prim]))
    doc["buffers"] = [dict(byteLength=len(binary))]
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    total = 28+len(header)+len(binary)
    if total > LIMIT:
        raise ValueError("GLB 超过 20 MB")
    return (struct.pack("<4sIII4s", b"glTF", 2, total, len(header), b"JSON") + header
            + struct.pack("<I4s", len(binary), b"BIN\x00") + binary)


def generate(image, prediction, case_id, scan_id, variant="primary"):
    if variant not in ("primary", "2d", "difference"):
        raise ValueError("未知的三维视图")
    images, z, mask, pair = paired(image, prediction)
    if not pair:
        raise ValueError("没有可验证的配对标识")
    other = secondary(prediction, mask.shape) if variant != "primary" else None
    if variant != "primary" and other is None:
        raise ValueError("此检查未保存双模型结果")
    t1ce, tumor = restore(image, images, z, other if variant == "2d" else mask)
    del images
    labels = multiclass_labels(prediction, mask) if variant == "primary" else None
    if labels is not None:
        native = restore_mask(image, z, labels)
        regions = {"NCR": native == 1, "ED": native == 2, "ET": native == 3}
    elif variant == "difference":
        two = restore_mask(image, z, other)
        regions = {"Only2D": two & ~tumor, "Only25D": tumor & ~two, "Overlap": tumor & two}
    else:
        regions = {"Tumor": tumor}
    counts = {key: int(np.count_nonzero(data)) for key, data in regions.items()}
    meshes = [("Brain", mesh(t1ce, True))]
    for name, data in regions.items():
        if counts[name]:
            meshes.append((name, mesh(data, False)))
    return glb(meshes, dict(case_id=case_id, scan_id=scan_id, pair=pair,
                            variant=variant, voxel_counts=counts,
                            grid_xyz=list(GRID[::-1]), z_index=z.tolist(),
                            y_origin=-.077, y_step=.001))
