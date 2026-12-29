"""Process-local clients and workers, released on ASGI shutdown and lazy on restart."""

from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import httpx

_lock = Lock()
_clients = {}
_pools = {}


def shared_client(name, create):
    with _lock:
        if name not in _clients:
            _clients[name] = create()
        return _clients[name]


def gateway_client():
    return shared_client("razorpay", httpx.Client)


def workers(name, size):
    with _lock:
        if name not in _pools:
            _pools[name] = ThreadPoolExecutor(max_workers=size, thread_name_prefix=name)
        return _pools[name]


def close():
    with _lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)
    with _lock:
        clients = list(_clients.values())
        _clients.clear()
    for client in clients:
        client.close()
