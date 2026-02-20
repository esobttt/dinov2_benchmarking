import os
import glob
from typing import Optional, Callable

from .extended import ExtendedVisionDataset


class CustomPNGDataset(ExtendedVisionDataset):
    def __init__(
        self,
        *,
        root: str = '/mnt/external_sde/SNUH_1m/train',
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        super().__init__(root, transforms, transform, target_transform)

        # 모든 PNG 파일 수집 (하위 폴더까지 포함)
        self.samples = sorted(
            glob.glob(os.path.join(root, "**", "*.png"), recursive=True)
        )

        if len(self.samples) == 0:
            raise RuntimeError(f"No PNG files found in {root}")

    def __len__(self):
        return len(self.samples)

    def get_image_data(self, index: int) -> bytes:
        with open(self.samples[index], "rb") as f:
            return f.read()

    # SSL이므로 target 필요 없음
    def get_target(self, index: int):
        return None

    def get_targets(self):
        return None

    def get_class_id(self, index: int):
        return "0"

    def get_class_name(self, index: int):
        return "ssl"
