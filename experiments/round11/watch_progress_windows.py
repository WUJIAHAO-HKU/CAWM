"""Read live evaluation logs from Windows; no remote jobs or writes.

Uses the project's existing SSH key and off-campus forwarding configuration.
Automatically follows the evaluation owner's current job and trial.
"""
import argparse
from datetime import datetime
import json
from pathlib import PurePosixPath
import sys
import time

from transfer_public_targets import connection

BASE = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'


def read_json(sftp, path):
    try:
        with sftp.open(path, 'rb') as stream:
            return json.loads(stream.read().decode('utf-8'))
    except FileNotFoundError:
        return None


def recent_progress(sftp, path):
    """Read only a bounded tail; never load the growing policy audit log."""
    try:
        with sftp.open(path, 'rb') as stream:
            size = stream.stat().st_size
            start = max(0, size - 65536)
            stream.seek(start)
            data = stream.read(size - start)
    except FileNotFoundError:
        return []
    lines = data.splitlines()
    if start:
        lines = lines[1:]
    if data and not data.endswith(b'\n'):
        lines = lines[:-1]
    rows = []
    for line in lines[-5:]:
        try:
            rows.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return rows


def microns(value):
    return '-' if value is None else f'{value * 1e6:.2f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='Print one snapshot and exit')
    parser.add_argument('--interval', type=float, default=3, help='Refresh interval in seconds')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be at least1 second')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
    client = sftp = None
    current = last_signature = None
    last_control = -1
    last_output = time.monotonic()
    print('QAWM live evaluation log | Ctrl+C closes this viewer.')
    try:
        while True:
            try:
                if client is None:
                    client = connection('219.223.181.7', 25118)
                    sftp = client.open_sftp()
                    sftp.get_channel().settimeout(15)
                owner = read_json(sftp, BASE + '/EVALUATION_STATUS.json') or {}
                job, seed = owner.get('job'), owner.get('seed')
                now = datetime.now().strftime('%H:%M:%S')
                if not job or seed is None:
                    print(f'[{now}] queue: {owner.get("phase", "waiting for status")}')
                else:
                    if PurePosixPath(job).name != job:
                        raise ValueError('Invalid evaluation job name')
                    seed = int(seed)
                    job_root = BASE + '/jobs/' + job
                    episode = job_root + '/seed' + str(seed)
                    if (job, seed) != current:
                        current = (job, seed)
                        last_signature = None
                        last_control = -1
                        plan = read_json(sftp, job_root + '/plan.json') or {}
                        seeds = plan.get('episode_seeds', [])
                        number = seeds.index(seed) + 1 if seed in seeds else '?'
                        print(f'\n[{now}] {job} | trial {number}/{len(seeds)} | seed {seed}')
                    status = read_json(sftp, episode + '/status.json') or owner.get('current') or {}
                    signature = (owner.get('phase'), status.get('phase'), status.get('executed_controls'), status.get('error'))
                    if signature != last_signature:
                        print(f'[{now}] control={status.get("executed_controls", "-")}/300 | '
                              f'{status.get("phase", owner.get("phase", "waiting"))}')
                        if status.get('error'):
                            print(f'[{now}] ERROR: {status["error"]}')
                        if 'success' in status:
                            print(f'[{now}] trial success={status["success"]}')
                        last_signature = signature
                        last_output = time.monotonic()
                    for row in recent_progress(sftp, episode + '/public-completion-monitor.jsonl'):
                        control = row.get('control', -1)
                        if control <= last_control:
                            continue
                        print(f'[{now}] RGB control={control} | '
                              f'XY error={microns(row.get("estimated_xy_error_m"))} um | '
                              f'peak lift={microns(row.get("peak_observed_public_lift_m"))} um | '
                              f'stable-observation trigger={row.get("trigger", False)}')
                        last_control = control
                        last_output = time.monotonic()
                    if time.monotonic() - last_output >= 15:
                        print(f'[{now}] Waiting for the next log entry; queue={owner.get("phase", "unknown")}')
                        last_output = time.monotonic()
                if args.once:
                    return
                time.sleep(args.interval)
            except (OSError, EOFError, ValueError) as error:
                if client is not None:
                    client.close()
                client = sftp = None
                print(f'Connection/read error: {error}', file=sys.stderr)
                if args.once:
                    raise
                time.sleep(5)
    except KeyboardInterrupt:
        print('\nViewer closed; evaluation continues on the server.')
    finally:
        if sftp is not None:
            sftp.close()
        if client is not None:
            client.close()


if __name__ == '__main__':
    main()
