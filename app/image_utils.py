from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_LLM_IMAGE_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_IMAGE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_SIDE = 768
MIN_JPEG_QUALITY = 55


class ImageResizeError(RuntimeError):
    """이미지 리사이즈 실패를 API 오류로 바꾸기 위한 예외입니다."""


def prepare_image_for_llm(image_bytes: bytes, content_type: str | None) -> tuple[bytes, str]:
    """LLM에 보내기 좋은 용량과 크기로 이미지를 정리합니다."""

    if len(image_bytes) > MAX_UPLOAD_IMAGE_BYTES:
        raise ImageResizeError("이미지가 너무 큽니다. 40MB 이하 이미지를 업로드해주세요.")

    try:
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageResizeError("이미지를 읽지 못했습니다. 다른 이미지 파일을 사용해주세요.") from exc

    # 파일 용량이 작아도 해상도가 크면 비전 토큰이 급증하므로 항상 크기를 확인합니다.
    if max(image.size) <= MAX_IMAGE_SIDE and len(image_bytes) <= MAX_LLM_IMAGE_BYTES:
        return image_bytes, content_type or "image/jpeg"

    if image.mode not in ("RGB", "L"):
        background = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode in ("RGBA", "LA"):
            background.paste(image, mask=image.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
    else:
        image = image.convert("RGB")

    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)

    for quality in range(85, MIN_JPEG_QUALITY - 1, -10):
        output = BytesIO()
        image.save(output, format="JPEG", quality=quality, optimize=True)
        resized = output.getvalue()
        if len(resized) <= MAX_LLM_IMAGE_BYTES:
            return resized, "image/jpeg"

    # 품질을 낮춰도 큰 경우에는 한 번 더 크기를 줄입니다.
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    output = BytesIO()
    image.save(output, format="JPEG", quality=MIN_JPEG_QUALITY, optimize=True)
    resized = output.getvalue()
    if len(resized) <= MAX_LLM_IMAGE_BYTES:
        return resized, "image/jpeg"

    raise ImageResizeError("이미지를 줄였지만 처리 가능한 크기로 만들지 못했습니다.")
