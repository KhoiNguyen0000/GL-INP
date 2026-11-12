from torchvision import transforms
from torchvision.transforms import InterpolationMode


def get_train_transform(
    size, isize, augment=False,
    degrees=5, translate=(0.02, 0.02), scale=(0.95, 1.05),
):
    ops = [transforms.Resize((size, size))]

    if augment:
        # Padding phản chiếu để hạn chế viền đen sau affine.
        pad = max(1, size // 10)
        shift = tuple(t * size / (size + 2 * pad) for t in translate)

        ops += [
            transforms.Pad(pad, padding_mode="reflect"),
            transforms.RandomAffine(
                degrees=degrees,
                translate=shift,
                scale=scale,
                interpolation=InterpolationMode.BILINEAR,
            ),
        ]

    ops += [
        transforms.ToTensor(),
        transforms.CenterCrop(isize),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
    return transforms.Compose(ops)