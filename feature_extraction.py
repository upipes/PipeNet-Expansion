"""Extract frozen visual features from pretrained backbones for all GPR datasets.

Supported datasets
------------------
* SD and Road: images are stored in ``data/<dataset>/img`` and the class name
  is the filename prefix before ``-``.
* real_world and open_source: images are stored in one subdirectory per class.

The class order always comes from ``data/<dataset>/idx2name.txt``. Samples are
shuffled once with a fixed seed before extraction, so every backbone writes
rows in exactly the same order. MATLAB labels are one-based for compatibility
with the existing data loader.

Examples
--------
List the model registry without loading weights::

    python feature_extraction.py --list-models

Validate all four datasets without loading weights::

    python feature_extraction.py --datasets all --models all --dry-run

Extract every feature set (existing files are skipped)::

    python feature_extraction.py --datasets all --models all --amp

Recreate every feature set with the same shuffled order::

    python feature_extraction.py --datasets all --models all \
        --amp --overwrite
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.transforms as tv_transforms
from torchvision.transforms import InterpolationMode
from PIL import Image
from tqdm import tqdm


DEFAULT_DATASETS = ("SD", "Road", "real_world", "open_source")
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    output_file: str
    expected_dim: int
    family: str
    source: str


MODEL_SPECS = {
    "resnet50": ModelSpec(
        "resnet50",
        "pretrained_resnet50.mat",
        2048,
        "supervised CNN (2016)",
        "torchvision/ImageNet",
    ),
    "densenet121": ModelSpec(
        "densenet121",
        "pretrained_densenet121.mat",
        1024,
        "supervised CNN (2017)",
        "torchvision/ImageNet",
    ),
    "vit_b_16": ModelSpec(
        "vit_b_16",
        "pretrained_vit_b_16.mat",
        768,
        "supervised Transformer (2021)",
        "torchvision/ImageNet",
    ),
    "maxvit_t": ModelSpec(
        "maxvit_t",
        "pretrained_maxvit_t.mat",
        512,
        "supervised convolution-attention hybrid (2022)",
        "torchvision/ImageNet",
    ),
    "swin_t": ModelSpec(
        "swin_t",
        "pretrained_swin_t.mat",
        768,
        "hierarchical Transformer (2021)",
        "torchvision/ImageNet",
    ),
    "swin_v2_b": ModelSpec(
        "swin_v2_b",
        "pretrained_swin_v2_b.mat",
        1024,
        "supervised hierarchical Transformer (2022)",
        "torchvision/ImageNet",
    ),
    "hiera_base_224": ModelSpec(
        "hiera_base_224",
        "pretrained_hiera_base_224.mat",
        768,
        "MAE-pretrained + supervised Transformer (2023)",
        "facebookresearch/hiera:mae_in1k_ft_in1k",
    ),
    "dinov2_vitb14": ModelSpec(
        "dinov2_vitb14",
        "pretrained_dinov2_vitb14.mat",
        768,
        "self-supervised foundation model (2023)",
        "facebook/dinov2-base",
    ),
    "convnext_tiny": ModelSpec(
        "convnext_tiny",
        "pretrained_convnext_tiny.mat",
        768,
        "modern CNN (2022)",
        "torchvision/ImageNet",
    ),
    "convnext_base": ModelSpec(
        "convnext_base",
        "pretrained_convnext_base.mat",
        1024,
        "supervised modern CNN (2022)",
        "torchvision/ImageNet",
    ),
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_class_names(dataset_root: Path) -> tuple[str, ...]:
    class_file = dataset_root / "idx2name.txt"
    if not class_file.is_file():
        raise FileNotFoundError(f"Class-name file not found: {class_file}")
    class_names = tuple(
        line.strip()
        for line in class_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not class_names:
        raise ValueError(f"No class names found in: {class_file}")
    if len(set(class_names)) != len(class_names):
        raise ValueError(f"Duplicate class names in: {class_file}")
    return class_names


def discover_samples(
    data_root: Path,
    dataset_name: str,
    seed: int,
) -> tuple[tuple[str, ...], list[tuple[Path, int]]]:
    dataset_root = data_root / dataset_name
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    class_names = read_class_names(dataset_root)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    samples: list[tuple[Path, int]] = []
    class_counts = {name: 0 for name in class_names}

    flat_image_root = dataset_root / "img"
    if flat_image_root.is_dir():
        for image_path in sorted(
            (
                path
                for path in flat_image_root.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS
            ),
            key=lambda path: str(path).lower(),
        ):
            class_name = image_path.name.split("-", 1)[0]
            if class_name not in class_to_idx:
                raise ValueError(
                    f"Cannot map filename to a class: {image_path}. "
                    f"Expected a '<class>-' prefix from {class_names}."
                )
            samples.append((image_path, class_to_idx[class_name]))
            class_counts[class_name] += 1
        layout = "flat img/ directory"
    else:
        known_dirs = {name for name in class_names}
        unknown_dirs = sorted(
            path.name
            for path in dataset_root.iterdir()
            if path.is_dir() and path.name not in known_dirs
        )
        if unknown_dirs:
            raise ValueError(
                f"Unexpected class directories in {dataset_root}: "
                f"{unknown_dirs}; expected {list(class_names)}"
            )

        for class_name in class_names:
            class_dir = dataset_root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(
                    f"Class directory not found: {class_dir}"
                )
            image_paths = sorted(
                (
                    path
                    for path in class_dir.rglob("*")
                    if path.is_file()
                    and path.suffix.lower() in SUPPORTED_FORMATS
                ),
                key=lambda path: str(path).lower(),
            )
            for image_path in image_paths:
                samples.append((image_path, class_to_idx[class_name]))
            class_counts[class_name] = len(image_paths)
        layout = "class subdirectories"

    empty_classes = [
        name for name, count in class_counts.items() if count == 0
    ]
    if empty_classes:
        raise ValueError(
            f"Dataset {dataset_name} has no images for: {empty_classes}"
        )

    # Shuffling complete records preserves row alignment. Repeating this for
    # every model with the same seed yields identical dataset partitions.
    random.Random(seed).shuffle(samples)
    print(
        f"{dataset_name}: {len(samples)} images, layout={layout}, "
        f"classes={class_counts}, shuffle_seed={seed}"
    )
    return class_names, samples


class GPRImageDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        samples: Sequence[tuple[Path, int]],
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except Exception as exc:
            raise RuntimeError(f"Failed to read image: {image_path}") from exc
        return tensor, label, str(image_path)


class HuggingFaceImageTransform:
    """Adapt a Hugging Face image processor to a Dataset transform."""

    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self.processor(
            images=image,
            return_tensors="pt",
        )["pixel_values"][0]


class HuggingFaceEncoder(nn.Module):
    def __init__(self, model: nn.Module, pooling: str) -> None:
        super().__init__()
        self.model = model
        self.pooling = pooling

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.model(pixel_values=pixel_values)
        if self.pooling == "image_embeds":
            features = outputs.image_embeds
        elif self.pooling == "patch_mean":
            # MAE linear probing convention: mean-pool visible patch tokens,
            # excluding the leading CLS token. mask_ratio is set to zero when
            # the model is built, so all image patches contribute.
            features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)
        elif self.pooling == "pooler":
            features = getattr(outputs, "pooler_output", None)
            if features is None:
                features = outputs.last_hidden_state[:, 0, :]
        else:
            raise ValueError(f"Unsupported pooling mode: {self.pooling}")
        return features


def _weight_transform(weights):
    try:
        return weights.transforms(antialias=True)
    except TypeError:
        return weights.transforms()


def build_torchvision_encoder(model_name: str):
    if model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT
        model = tv_models.resnet50(weights=weights)
        model.fc = nn.Identity()
    elif model_name == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT
        model = tv_models.densenet121(weights=weights)
        model.classifier = nn.Identity()
    elif model_name == "vit_b_16":
        weights = tv_models.ViT_B_16_Weights.DEFAULT
        model = tv_models.vit_b_16(weights=weights)
        model.heads = nn.Identity()
    elif model_name == "swin_t":
        weights = tv_models.Swin_T_Weights.DEFAULT
        model = tv_models.swin_t(weights=weights)
        model.head = nn.Identity()
    elif model_name == "swin_v2_b":
        weights = tv_models.Swin_V2_B_Weights.DEFAULT
        model = tv_models.swin_v2_b(weights=weights)
        model.head = nn.Identity()
    elif model_name == "convnext_tiny":
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT
        model = tv_models.convnext_tiny(weights=weights)
        # Retain ConvNeXt's final LayerNorm2d + Flatten, removing only the Linear head
        model.classifier[-1] = nn.Identity()
    elif model_name == "convnext_base":
        weights = tv_models.ConvNeXt_Base_Weights.DEFAULT
        model = tv_models.convnext_base(weights=weights)
        # Retain ConvNeXt's final LayerNorm2d + Flatten, removing only the Linear head
        model.classifier[-1] = nn.Identity()
    elif model_name == "maxvit_t":
        weights = tv_models.MaxVit_T_Weights.DEFAULT
        model = tv_models.maxvit_t(weights=weights)
        # Retain MaxViT's global pooling and 512-D projection, removing only
        # the final 1000-way ImageNet classification layer.
        model.classifier[-1] = nn.Identity()
    else:
        raise ValueError(f"Not a torchvision model: {model_name}")
    return model, _weight_transform(weights)


def _imagenet_transform(
    crop_size: int = 224,
    resize_size: int = 256,
    interpolation: InterpolationMode = InterpolationMode.BICUBIC,
):
    return tv_transforms.Compose(
        [
            tv_transforms.Resize(
                resize_size,
                interpolation=interpolation,
                antialias=True,
            ),
            tv_transforms.CenterCrop(crop_size),
            tv_transforms.ToTensor(),
            tv_transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def _package_version(package_name: str, model_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            f"{model_name} requires the '{package_name}' package. "
            "Install requirements-feature-extraction.txt."
        ) from exc


def _require_package_version(
    package_name: str,
    minimum: str,
    model_name: str,
) -> None:
    current = _package_version(package_name, model_name)
    try:
        from packaging.version import Version
    except ImportError as exc:
        raise RuntimeError(
            "The 'packaging' package is required for dependency checks."
        ) from exc
    if Version(current) < Version(minimum):
        raise RuntimeError(
            f"{model_name} requires {package_name}>={minimum}; "
            f"found {current}. Install requirements-feature-extraction.txt."
        )


def _transformers_version() -> str:
    return _package_version("transformers", "Hugging Face backbones")


def _require_transformers_version(minimum: str, model_name: str) -> None:
    current = _transformers_version()
    try:
        from packaging.version import Version
    except ImportError as exc:
        raise RuntimeError(
            "The 'packaging' package is required for dependency checks."
        ) from exc
    if Version(current) < Version(minimum):
        raise RuntimeError(
            f"{model_name} requires transformers>={minimum}; found {current}. "
            "Install requirements-feature-extraction.txt before extraction."
        )


def build_huggingface_encoder(
    model_name: str,
    cache_dir: str | None,
    local_files_only: bool,
):
    # This extractor only uses PyTorch. Prevent Transformers from importing an
    # unrelated TensorFlow installation with incompatible protobuf/CUDA plugins.
    os.environ.setdefault("USE_TF", "0")

    if model_name == "dinov2_vitb14":
        _require_transformers_version("4.30.0", model_name)
        from transformers import AutoImageProcessor, Dinov2Model

        model_id = MODEL_SPECS[model_name].source
        processor = AutoImageProcessor.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        backbone = Dinov2Model.from_pretrained(
            model_id,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        model = HuggingFaceEncoder(backbone, "pooler")
    else:
        raise ValueError(f"Not a Hugging Face model: {model_name}")

    return model, HuggingFaceImageTransform(processor)


def build_hiera_encoder(
    cache_dir: str | None,
    local_files_only: bool,
):
    _require_package_version("timm", "0.9.16", "hiera_base_224")
    if local_files_only:
        raise RuntimeError(
            "hiera_base_224 uses Meta's official Torch Hub loader, which "
            "cannot guarantee offline-only resolution. Run once without "
            "--local-files-only to populate the Torch Hub cache."
        )
    if cache_dir:
        torch.hub.set_dir(str(Path(cache_dir) / "torch_hub"))
    model = torch.hub.load(
        "facebookresearch/hiera",
        model="hiera_base_224",
        pretrained=True,
        checkpoint="mae_in1k_ft_in1k",
        trust_repo=True,
    )
    # Hiera pools and normalizes before this head. Replacing the complete head
    # returns the 768-D pooled representation rather than class probabilities.
    model.head = nn.Identity()
    return model, _imagenet_transform(crop_size=224, resize_size=256)


def build_encoder(
    model_name: str,
    cache_dir: str | None,
    local_files_only: bool,
):
    if model_name in {
        "resnet50",
        "densenet121",
        "vit_b_16",
        "swin_t",
        "swin_v2_b",
        "convnext_tiny",
        "convnext_base",
        "maxvit_t",
    }:
        return build_torchvision_encoder(model_name)
    if model_name == "hiera_base_224":
        return build_hiera_encoder(
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    return build_huggingface_encoder(
        model_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )


def make_loader(
    samples: Sequence[tuple[Path, int]],
    transform,
    batch_size: int,
    num_workers: int,
) -> torch.utils.data.DataLoader:
    dataset = GPRImageDataset(samples, transform)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def extract_features(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
    description: str,
):
    model = model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    feature_batches = []
    image_paths: list[str] = []
    labels: list[int] = []
    amp_enabled = bool(use_amp and device.type == "cuda")

    with torch.inference_mode():
        for batch_input, batch_labels, batch_paths in tqdm(
            loader,
            desc=description,
        ):
            batch_input = batch_input.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                output = model(batch_input)
            if isinstance(output, (tuple, list)):
                output = output[0]
            if output.ndim > 2:
                output = torch.flatten(output, start_dim=1)
            if output.ndim != 2:
                raise ValueError(
                    f"Encoder output must be 2-D after pooling; "
                    f"got shape={tuple(output.shape)}"
                )

            feature_batches.append(output.float().cpu())
            labels.extend(int(value) for value in batch_labels.tolist())
            image_paths.extend(str(path) for path in batch_paths)

    if not feature_batches:
        raise RuntimeError("No features were extracted.")

    features = torch.cat(feature_batches, dim=0).numpy().astype(
        np.float32,
        copy=False,
    )
    return features, labels, image_paths


def matlab_image_file_cells(image_paths: Iterable[str]) -> np.ndarray:
    image_paths = list(image_paths)
    cells = np.empty((len(image_paths), 1), dtype=object)
    for index, image_path in enumerate(image_paths):
        # Preserve the nested string representation used by the previous
        # feature extraction scripts.
        cells[index, 0] = np.array([image_path])
    return cells


def save_feature_mat(
    output_path: Path,
    features: np.ndarray,
    labels: Sequence[int],
    image_paths: Sequence[str],
    class_names: Sequence[str],
    dataset_name: str,
    model_spec: ModelSpec,
    seed: int,
) -> None:
    if features.shape[0] != len(labels) or len(labels) != len(image_paths):
        raise ValueError(
            "features, labels and image_files must have the same row count."
        )
    if features.shape[1] != model_spec.expected_dim:
        raise ValueError(
            f"{model_spec.name} was expected to produce "
            f"{model_spec.expected_dim} features, got {features.shape[1]}."
        )

    one_based_labels = np.asarray(labels, dtype=np.int16).reshape(-1, 1) + 1
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp.mat")
    sio.savemat(
        temporary_path,
        {
            "features": features,
            "labels": one_based_labels,
            "image_files": matlab_image_file_cells(image_paths),
            "class_names": np.asarray(class_names, dtype=object),
            "dataset_name": dataset_name,
            "backbone_name": model_spec.name,
            "feature_dim": np.asarray(
                [[features.shape[1]]],
                dtype=np.int32,
            ),
            "shuffle_seed": np.asarray([[seed]], dtype=np.int32),
        },
        do_compression=True,
    )
    os.replace(temporary_path, output_path)
    print(
        f"Saved {output_path}: features={features.shape}, "
        f"labels={one_based_labels.shape}, dtype={features.dtype}"
    )


def resolve_selection(
    requested: Sequence[str],
    available: Sequence[str],
    label: str,
) -> list[str]:
    if not requested or requested == ["all"]:
        return list(available)
    if "all" in requested:
        raise ValueError(
            f"Use either '--{label} all' or explicit names, not both."
        )
    unknown = sorted(set(requested) - set(available))
    if unknown:
        raise ValueError(
            f"Unknown {label}: {unknown}; available={list(available)}"
        )
    return list(dict.fromkeys(requested))


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def print_model_registry() -> None:
    print("Supported feature extractors:")
    for index, spec in enumerate(MODEL_SPECS.values(), start=1):
        print(
            f"  {index:2d}. {spec.name:20s} "
            f"dim={spec.expected_dim:4d}  {spec.family:38s} "
            f"output={spec.output_file}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract pretrained backbone features for SD, Road, "
            "real_world and open_source."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help=f"Datasets or 'all'. Available: {DEFAULT_DATASETS}",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help=f"Models or 'all'. Available: {tuple(MODEL_SPECS)}",
    )
    parser.add_argument("--data-root", default="data")
    parser.add_argument(
        "--output-root",
        default="Feature-Generation-datasets",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--device",
        default="auto",
        help="auto, cpu, cuda or a device such as cuda:1.",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Use float16 autocast on CUDA; saved features remain float32.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recreate MAT files that already exist.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional Hugging Face model cache directory.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Do not download Hugging Face weights.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with other model/dataset pairs after a failure.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate datasets and print planned outputs without weights.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print the model registry and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        print_model_registry()
        return
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative.")

    datasets = resolve_selection(
        args.datasets,
        DEFAULT_DATASETS,
        "datasets",
    )
    model_names = resolve_selection(
        args.models,
        tuple(MODEL_SPECS),
        "models",
    )
    seed_everything(args.seed)
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    device = resolve_device(args.device)
    print(f"Using device: {device}")

    dataset_records = {}
    for dataset_name in datasets:
        dataset_records[dataset_name] = discover_samples(
            data_root,
            dataset_name,
            args.seed,
        )

    if args.dry_run:
        print("Planned feature files:")
        for dataset_name in datasets:
            for model_name in model_names:
                spec = MODEL_SPECS[model_name]
                print(
                    f"  {output_root / dataset_name / spec.output_file} "
                    f"(expected dim={spec.expected_dim})"
                )
        return

    failures = []
    # Load a model only once, then apply it to all selected datasets.
    for model_name in model_names:
        spec = MODEL_SPECS[model_name]
        pending_datasets = [
            dataset_name
            for dataset_name in datasets
            if args.overwrite
            or not (output_root / dataset_name / spec.output_file).exists()
        ]
        skipped = sorted(set(datasets) - set(pending_datasets))
        for dataset_name in skipped:
            print(
                f"Skipping existing: "
                f"{output_root / dataset_name / spec.output_file}"
            )
        if not pending_datasets:
            continue

        print(
            f"\nLoading {model_name} ({spec.source}, "
            f"expected_dim={spec.expected_dim})"
        )
        try:
            model, transform = build_encoder(
                model_name,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
            )
            for dataset_name in pending_datasets:
                class_names, samples = dataset_records[dataset_name]
                loader = make_loader(
                    samples,
                    transform,
                    args.batch_size,
                    args.num_workers,
                )
                features, labels, image_paths = extract_features(
                    model,
                    loader,
                    device,
                    use_amp=args.amp,
                    description=f"{model_name}/{dataset_name}",
                )
                save_feature_mat(
                    output_root / dataset_name / spec.output_file,
                    features,
                    labels,
                    image_paths,
                    class_names,
                    dataset_name,
                    spec,
                    args.seed,
                )
        except Exception as exc:
            failure = f"{model_name}: {type(exc).__name__}: {exc}"
            failures.append(failure)
            if not args.continue_on_error:
                raise
            print(f"ERROR: {failure}")
        finally:
            if "model" in locals():
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if failures:
        print("\nCompleted with failures:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("\nAll requested feature extractions completed successfully.")


if __name__ == "__main__":
    main()
