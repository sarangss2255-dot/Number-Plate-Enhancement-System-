from enhancement import PlateEnhancer
from utils import EnhancementResult, result_to_dict


class PlateImageProcessor:
    """Backward-compatible wrapper around the modular PlateEnhancer."""

    def __init__(self) -> None:
        """Create the compatibility processor used by older imports."""
        self._enhancer = PlateEnhancer()

    def process(self, image_bytes: bytes) -> EnhancementResult:
        """Run the new auto enhancement pipeline for old `/upload-image` callers."""
        return self._enhancer.enhance(image_bytes=image_bytes, mode="auto")
