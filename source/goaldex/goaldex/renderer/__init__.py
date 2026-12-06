"""3DGS rendering for the visual student (multi-object, per-env scale, hand occlusion, augmentations)."""

from .hand_masker import DiscretizedJointPositionsMasker  # noqa: F401
from .image_augmentations import augment_images, binary_opening  # noqa: F401
from .multi_splat_renderer import MultiObjectSplatRenderer, load_splat_ply  # noqa: F401
from .splat_augmentations import DEFAULT_AUGMENTATIONS  # noqa: F401
