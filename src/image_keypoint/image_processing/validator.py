from __future__ import annotations

from ..type_alias import ImageArray, MaskArray


class ImageValidator:
    """Shape and rank checks applied to images and masks before computation."""

    @staticmethod
    def validate_image(image: ImageArray) -> None:
        """
        Check that an array can be used as an image.

        Parameters
        ----------
        image : ImageArray
            Candidate image with shape ``(H, W)`` or ``(H, W, C)``.

        Raises
        ------
        ValueError
            If the rank is not 2 or 3, or if either spatial dimension is empty.
        """
        if image.ndim not in (2, 3):
            raise ValueError(f"image must have shape (H, W) or (H, W, C), got {image.shape}")
        height, width = image.shape[:2]
        if height == 0 or width == 0:
            raise ValueError(f"image must not be empty, got shape {image.shape}")

    @staticmethod
    def validate_mask(mask: MaskArray, image_shape: tuple[int, int]) -> None:
        """
        Check that a mask is aligned with an image.

        Parameters
        ----------
        mask : MaskArray
            Candidate mask with shape ``(H, W)``. Non-zero marks included pixels.
        image_shape : tuple[int, int]
            ``(height, width)`` of the image the mask applies to.

        Raises
        ------
        ValueError
            If the mask is not 2-D or its shape differs from ``image_shape``.
        """
        if mask.ndim != 2:
            raise ValueError(f"mask must have shape (H, W), got {mask.shape}")
        if mask.shape != image_shape:
            raise ValueError(f"mask shape must match the image: {mask.shape} != {image_shape}")

    @staticmethod
    def validate_image_pair(
        source_image: ImageArray,
        target_image: ImageArray,
    ) -> None:
        """
        Check that two images form a usable frame pair.

        Parameters
        ----------
        source_image : ImageArray
            First image of the pair.
        target_image : ImageArray
            Second image of the pair.

        Raises
        ------
        ValueError
            If either image is invalid or their spatial shapes differ.
        """
        ImageValidator.validate_image(source_image)
        ImageValidator.validate_image(target_image)
        if source_image.shape[:2] != target_image.shape[:2]:
            raise ValueError(
                "source_image and target_image must share the same spatial shape: "
                f"{source_image.shape[:2]} != {target_image.shape[:2]}"
            )
