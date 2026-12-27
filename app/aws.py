"""Lazy clients shared by request threads. Never include AWS payloads in errors."""

from threading import Lock

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

_clients = {}
_lock = Lock()


class ServiceUnavailable(OSError):
    pass


def client(service):
    with _lock:
        if service not in _clients:
            _clients[service] = boto3.session.Session().client(
                service,
                config=Config(
                    connect_timeout=3,
                    read_timeout=10,
                    max_pool_connections=32,
                    retries={"total_max_attempts": 1},
                ),
            )
        return _clients[service]


def call(service, operation, **params):
    try:
        return getattr(client(service), operation)(**params)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {
            "ThrottlingException",
            "ServiceUnavailableException",
        }:
            raise ServiceUnavailable(service) from None
        raise OSError(service) from None
    except BotoCoreError:
        raise OSError(service) from None
