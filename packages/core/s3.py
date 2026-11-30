from __future__ import annotations

import os
from functools import lru_cache
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from packages.core.config import get_settings

settings = get_settings()

os.environ.setdefault("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
os.environ.setdefault("AWS_RESPONSE_CHECKSUM_VALIDATION", "when_required")


def _build_client(endpoint_url: str):
    settings = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name=settings.s3_region,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )


@lru_cache(maxsize=1)
def get_internal_s3():
    return _build_client(get_settings().s3_endpoint_url)


@lru_cache(maxsize=1)
def get_public_s3():
    settings = get_settings()
    return _build_client(settings.s3_public_endpoint_url or settings.s3_endpoint_url)


def ensure_bucket_exists() -> None:
    client = get_internal_s3()
    try:
        client.head_bucket(Bucket=settings.s3_bucket)
    except ClientError:
        client.create_bucket(Bucket=settings.s3_bucket)


def generate_upload_url(key: str, content_type: str) -> str:
    return get_public_s3().generate_presigned_url(
        ClientMethod="put_object",
        Params={
            "Bucket": settings.s3_bucket,
            "Key": key,
            "ContentType": content_type,
        },
        ExpiresIn=settings.presign_expiry_seconds,
    )


def generate_download_url(key: str, expires_in: int = 3600) -> str:
    return get_public_s3().generate_presigned_url(
        ClientMethod="get_object",
        Params={"Bucket": settings.s3_bucket, "Key": key},
        ExpiresIn=expires_in,
    )


def head_object(key: str) -> dict | None:
    try:
        return get_internal_s3().head_object(Bucket=settings.s3_bucket, Key=key)
    except ClientError:
        return None