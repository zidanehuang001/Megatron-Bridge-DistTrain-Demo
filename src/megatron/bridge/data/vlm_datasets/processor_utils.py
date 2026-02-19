def apply_spatial_merge_size(processor, spatial_merge_size: int | None) -> None:
    if spatial_merge_size is None or spatial_merge_size <= 0:
        return

    image_processor = getattr(processor, "image_processor", None)
    if image_processor is None:
        image_processor = processor
    if image_processor is None:
        return

    def _maybe_set(obj, attr: str) -> bool:
        if obj is None or not hasattr(obj, attr):
            return False
        current = getattr(obj, attr, None)
        if current != spatial_merge_size:
            setattr(obj, attr, spatial_merge_size)
        return True

    updated = False
    # Common attribute names on HF processors.
    updated |= _maybe_set(image_processor, "spatial_merge_size")
    updated |= _maybe_set(image_processor, "merge_size")

    # Some processors keep the values on a nested config.
    image_cfg = getattr(image_processor, "config", None)
    updated |= _maybe_set(image_cfg, "spatial_merge_size")
    updated |= _maybe_set(image_cfg, "merge_size")

    # AutoProcessor may expose a root-level config as well.
    root_cfg = getattr(processor, "config", None)
    updated |= _maybe_set(root_cfg, "spatial_merge_size")
    updated |= _maybe_set(root_cfg, "merge_size")

    # If nothing was updated, silently continue (processor may not support it).
