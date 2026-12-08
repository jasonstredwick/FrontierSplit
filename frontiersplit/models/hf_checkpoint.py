import json
import pathlib
import safetensors
import torch

from collections.abc import Mapping


type WeightTensorInfo = tuple[torch.dtype, tuple[int | str, ...]]

CONFIG_FILENAME = "config.json"
INDEX_FILENAME = "model.safetensors.index.json"
SINGLE_SHARD_FILENAME = "model.safetensors"

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "BOOL": torch.bool,
    "C64": torch.complex64,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "I8": torch.int8,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
    "U8": torch.uint8,
}


def LoadWeightTensors(
    *,
    checkpoint_dir: pathlib.Path | str,
    targets: Mapping[str, torch.Tensor],
) -> None:
    root = pathlib.Path(checkpoint_dir)
    weight_map = _LoadWeightMap(checkpoint_dir=root)
    if not targets:
        return

    by_shard: dict[pathlib.Path, list[tuple[str, torch.Tensor]]] = {}
    for name, to_tensor in targets.items():
        shard_path = weight_map.get(name)
        if shard_path is None:
            raise ValueError(f"Checkpoint weight_map is missing tensor: {name}")
        by_shard.setdefault(shard_path, []).append((name, to_tensor))

    for shard_path in sorted(by_shard):
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")

    with torch.no_grad():
        for shard_path, shard_targets in sorted(by_shard.items()):
            with safetensors.safe_open(str(shard_path), framework="pt", device="cpu") as reader:
                available = set(reader.keys())
                for name, to_tensor in shard_targets:
                    if name not in available:
                        raise ValueError(f"Tensor {name} is missing from shard {shard_path.name}")
                    # Validate exact dtype and shape before .copy_(), which otherwise silently casts dtypes
                    # and broadcasts unit dimensions.
                    actual_info = _ReadTensorInfo(name=name, reader=reader)
                    expected_info = (to_tensor.dtype, tuple(to_tensor.shape))
                    if actual_info != expected_info:
                        raise ValueError(
                            f"Checkpoint tensor {name} has {actual_info}, expected {expected_info}"
                        )
                    to_tensor.copy_(reader.get_tensor(name))


def ValidateConfig(
    *,
    checkpoint_dir: pathlib.Path | str,
    expected: Mapping[str, object],
) -> bool:
    config_path = pathlib.Path(checkpoint_dir) / CONFIG_FILENAME
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        return False
    for key, expected_value in expected.items():
        if key not in config:
            return False
        actual_value = config[key]
        if isinstance(actual_value, bool) != isinstance(expected_value, bool) or actual_value != expected_value:
            return False
    return True


def ValidateWeightTensors(
    *,
    checkpoint_dir: pathlib.Path | str,
    expected: Mapping[str, WeightTensorInfo],
) -> bool:
    root = pathlib.Path(checkpoint_dir)
    weight_map = _LoadWeightMap(checkpoint_dir=root)
    if not expected:
        return True

    by_shard: dict[pathlib.Path, list[tuple[str, WeightTensorInfo]]] = {}
    for name, expected_info in expected.items():
        shard_path = weight_map.get(name)
        if shard_path is None:
            return False
        by_shard.setdefault(shard_path, []).append((name, expected_info))

    for shard_path in sorted(by_shard):
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")

    dimensions: dict[str, int] = {}
    for shard_path, shard_expected in sorted(by_shard.items()):
        with safetensors.safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            available = set(reader.keys())
            for name, (expected_dtype, expected_shape) in shard_expected:
                if name not in available:
                    return False
                actual_dtype, actual_shape = _ReadTensorInfo(name=name, reader=reader)
                if actual_dtype != expected_dtype or len(actual_shape) != len(expected_shape):
                    return False
                for expected_dim, actual_dim in zip(expected_shape, actual_shape, strict=True):
                    required_dim = (
                        dimensions.setdefault(expected_dim, actual_dim)
                        if isinstance(expected_dim, str)
                        else expected_dim
                    )
                    if actual_dim != required_dim:
                        return False
    return True


def _LoadWeightMap(*, checkpoint_dir: pathlib.Path) -> dict[str, pathlib.Path]:
    index_path = checkpoint_dir / INDEX_FILENAME
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as handle:
            index_data = json.load(handle)
        raw_map = index_data.get("weight_map") if isinstance(index_data, dict) else None
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError(f"{index_path} must define a non-empty weight_map")
        return {str(name): checkpoint_dir / str(shard) for name, shard in raw_map.items()}

    single_shard_path = checkpoint_dir / SINGLE_SHARD_FILENAME
    if single_shard_path.is_file():
        with safetensors.safe_open(str(single_shard_path), framework="pt", device="cpu") as reader:
            return {name: single_shard_path for name in reader.keys()}

    raise FileNotFoundError(
        f"Checkpoint directory {checkpoint_dir} must contain {INDEX_FILENAME} or {SINGLE_SHARD_FILENAME}"
    )


def _ReadTensorInfo(*, name: str, reader: safetensors.safe_open) -> tuple[torch.dtype, tuple[int, ...]]:
    tensor_slice = reader.get_slice(name)
    raw_dtype = tensor_slice.get_dtype()
    try:
        dtype = _SAFETENSORS_DTYPES[raw_dtype]
    except KeyError as error:
        raise ValueError(f"Unsupported safetensors dtype {raw_dtype!r} for tensor {name}") from error
    shape = tuple(int(dim) for dim in tensor_slice.get_shape())
    return dtype, shape
