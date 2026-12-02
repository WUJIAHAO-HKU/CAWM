"""Bounded loopback forwards. Authentication is supplied on stdin and kept in memory."""
import base64
import hashlib
import json
import os
from pathlib import Path
import select
import socket
import sys
import threading
import time

import paramiko

HERE = Path(__file__).resolve().parent
STATE = HERE / 'OFF_CAMPUS_ROUTES_V170.json'


def fingerprint(key):
    return 'SHA256:' + base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')


class PinnedJump(paramiko.MissingHostKeyPolicy):
    def __init__(self, expected):
        self.expected = expected

    def missing_host_key(self, client, hostname, key):
        if fingerprint(key) != self.expected:
            raise paramiko.SSHException('Jump host fingerprint changed')


def main():
    auth = json.loads(sys.stdin.readline())
    deadline = time.time() + 12 * 3600
    lock = threading.Lock()
    holder = [None]

    def transport():
        with lock:
            client = holder[0]
            if client and client.get_transport() and client.get_transport().is_active():
                return client.get_transport()
            if client:
                client.close()
            client = paramiko.SSHClient()
            client.load_system_host_keys()
            client.set_missing_host_key_policy(PinnedJump(auth['fingerprint']))
            client.connect(auth['host'], username=auth['user'], password=auth['password'],
                           look_for_keys=False, allow_agent=False,
                           timeout=10, auth_timeout=10, banner_timeout=10)
            if fingerprint(client.get_transport().get_remote_server_key()) != auth['fingerprint']:
                client.close()
                raise paramiko.SSHException('Jump host fingerprint changed')
            client.get_transport().set_keepalive(20)
            holder[0] = client
            return client.get_transport()

    transport()
    routes = []
    listeners = []

    def bridge(local, target):
        remote = None
        try:
            remote = transport().open_channel('direct-tcpip', target, ('127.0.0.1', 0), timeout=12)
            while time.time() < deadline:
                ready, _, _ = select.select([local, remote], [], [], 15)
                for source in ready:
                    data = source.recv(262144)
                    if not data:
                        return
                    (remote if source is local else local).sendall(data)
        except Exception as exc:
            print(json.dumps({'target': target, 'error_type': type(exc).__name__}), flush=True)
        finally:
            local.close()
            if remote:
                remote.close()

    def accept(listener, target):
        listener.settimeout(1)
        while time.time() < deadline:
            try:
                local, _ = listener.accept()
            except socket.timeout:
                continue
            threading.Thread(target=bridge, args=(local, target), daemon=True).start()

    for target in [('10.103.9.37', 50791), ('219.223.181.7', 25118)]:
        listener = socket.socket()
        listener.bind(('127.0.0.1', 0))
        listener.listen(24)
        listeners.append(listener)
        routes.append({'host': target[0], 'port': target[1],
                       'local_host': '127.0.0.1', 'local_port': listener.getsockname()[1]})
        threading.Thread(target=accept, args=(listener, target), daemon=True).start()

    state = {'schema': 'qawm-off-campus-loopback-forward-v170', 'pid': os.getpid(),
             'created_epoch': time.time(), 'expires_epoch': deadline,
             'jump_host': auth['host'], 'jump_user': auth['user'],
             'jump_fingerprint': auth['fingerprint'], 'routes': routes,
             'password_persisted': False, 'private_keys_copied': False}
    pending = STATE.with_suffix('.pending')
    pending.write_text(json.dumps(state, indent=2), encoding='utf-8')
    os.replace(pending, STATE)
    print(json.dumps({'ready': True, 'pid': os.getpid(), 'routes': routes}), flush=True)
    try:
        while time.time() < deadline:
            time.sleep(10)
    finally:
        for listener in listeners:
            listener.close()
        if holder[0]:
            holder[0].close()


if __name__ == '__main__':
    main()
