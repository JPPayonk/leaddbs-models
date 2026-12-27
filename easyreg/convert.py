"""Convert the EasyReg registration network from Keras .h5 to ONNX.

The network is built with the configuration FreeSurfer's own ``mri_easyreg`` uses (as vendored in
Lead-DBS 3.3) and loads its weights. One file:

* ``easyreg_v10.onnx``: (source, target), two skull-stripped images on the network's 160 x 160 x 192
  grid -> the stationary velocity field between them, in voxels of the grid at half resolution

``mri_easyreg`` runs the network in both directions, averages the two fields and integrates them
inside its graph; ``leaddbs`` does that outside. The grid's affine and the reference centroids of
the SynthSeg labels, which the linear step aligns each image to, are constants of that script; the
file carries them in its ONNX metadata, with its provenance and licence.

Environment: TensorFlow 2.13.1, voxelmorph 0.2, neurite 0.2, pystrum 0.2, tf2onnx 1.16.1 and
onnx 1.16.2. voxelmorph, neurite and pystrum use the aliases ``np.bool``, ``np.int`` and
``np.float``, which NumPy 1.24 removed: replace them by the built-in types there.

    python convert.py --mri-easyreg ~/git/leaddbs/ext_libs/EasyReg/mri_easyreg \\
        --weights easyreg_v10_230103.h5 --out dist/
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

OPSET = 17
NAME = "easyreg_v10.onnx"
CONSTANTS = ("atlas_volsize", "atlas_aff", "labels", "atlasCOG")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def script_constants(path: Path) -> dict[str, np.ndarray]:
    """The first assignment of each of ``CONSTANTS`` in the script, which is not run."""
    found: dict[str, np.ndarray] = {}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in CONSTANTS and name not in found:
                code = compile(ast.Expression(node.value), str(path), "eval")
                found[name] = np.asarray(eval(code, {"np": np, "__builtins__": {}}))
    return found


# Restates the model set-up of FreeSurfer's mri_easyreg, and stays under the FreeSurfer Software
# License Agreement (LICENSES/FreeSurfer.txt).
def build(shape: list[int], weights: Path):
    """The two-way model ``mri_easyreg`` predicts with, and the network inside it."""
    import keras.layers as KL
    import tensorflow as tf
    import voxelmorph as vxm

    source = tf.keras.Input((*shape, 1), name="source")
    target = tf.keras.Input((*shape, 1), name="target")
    cnn = vxm.networks.VxmDense(
        name="vxm_dense", fill_value=None, input_model=None, unet_half_res=True, trg_feats=1,
        src_feats=1, use_probs=False, bidir=False, int_downsize=2, int_steps=10,
        nb_unet_conv_per_level=1, unet_feat_mult=1, nb_unet_levels=None,
        nb_unet_features=[[256] * 4, [256] * 6], inshape=shape,
    )
    forward, backward = cnn([source, target])[1], cnn([target, source])[1]
    velocity = KL.Lambda(lambda x: 0.5 * x[0] - 0.5 * x[1])([forward, backward])
    fields = [
        vxm.layers.RescaleTransform(2)(vxm.layers.VecInt(method="ss", int_steps=10)(v))
        for v in (velocity, KL.Lambda(lambda x: -x)(velocity))
    ]
    full = tf.keras.Model([source, target], fields)
    # The .h5 file holds the weights of this two-way model, so it loads them, not the network alone.
    full.load_weights(str(weights))
    return full, tf.keras.Model([source, target], forward)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mri-easyreg", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import onnx
    import tensorflow as tf
    import tf2onnx

    constants = script_constants(args.mri_easyreg)
    shape = [int(n) for n in constants["atlas_volsize"]]
    labels, centroids = constants["labels"], constants["atlasCOG"].T
    assert len(labels) == len(centroids), (labels.shape, centroids.shape)

    _, network = build(shape, args.weights)
    spec = tuple(tf.TensorSpec((1, *shape, 1), tf.float32, name=n) for n in ("source", "target"))
    proto, _ = tf2onnx.convert.from_keras(network, input_signature=spec, opset=OPSET)
    metadata = {
        "source": "EasyReg (Iglesias 2023) weights from FreeSurfer, converted to ONNX",
        "license": "FreeSurfer Software License Agreement; modified (format conversion)",
        # The licence's B.1(b), as in synthseg/convert.py: its terms travel with the file.
        "license_text": (Path(__file__).parents[1] / "LICENSES" / "FreeSurfer.txt").read_text(),
        "converter": f"tf2onnx opset {OPSET}",
        "source_sha256": sha256(args.weights),
        "grid_shape": json.dumps(shape),
        "grid_affine": json.dumps(constants["atlas_aff"].tolist()),
        "labels": json.dumps(labels.tolist()),
        "centroids": json.dumps(centroids.tolist()),
    }
    for key, value in metadata.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = key, value
    onnx.checker.check_model(proto)
    out = args.out / NAME
    onnx.save(proto, str(out))
    manifest = {
        NAME: {
            "sha256": sha256(out),
            "bytes": out.stat().st_size,
            "source": args.weights.name,
            "source_sha256": metadata["source_sha256"],
        }
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{NAME}: {out.stat().st_size / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
