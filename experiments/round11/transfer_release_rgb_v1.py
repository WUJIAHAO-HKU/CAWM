"""Stream new public RGB shards/labels directly to A100, never through C:.

This creates a separate staging dataset. It neither mutates the active matched
training manifests nor silently admits the new data into a formal recipe.
"""
import hashlib
import json
import os
from pathlib import Path
import posixpath
import time

from transfer_public_targets import connection, mkdir, read
from transfer_completed_native import copy

HERE = Path(__file__).resolve().parent
STATE = HERE/'RELEASE_RGB_TRANSFER_STATUS.json'
SOURCE = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/contact-wide-aperture-train-v1'
DEST = '/opt/qawm-contact/round11/release-rgb-data-v1'
SEEDS = set(range(2026111901, 2026111913))


def save(**values):
    values.update(epoch=time.time(), pid=os.getpid(), current_training_dataset_modified=False,
                  private_simulator_data_copied=False)
    temp = STATE.with_suffix('.pending')
    temp.write_text(json.dumps(values, indent=2)+'\n', encoding='utf-8')
    temp.replace(STATE)


def member(name):
    if posixpath.basename(name) != name or name in ('.', '..'):
        raise RuntimeError('Unexpected public artifact name')
    return name


def main():
    pending = set(SEEDS)
    transferred = []
    preserved_failures = []
    deadline = time.time()+18*3600
    while pending and time.time() < deadline:
        source = target = None
        try:
            source = connection('219.223.181.7', 25118)
            target = connection('10.103.9.37', 50791)
            s, d = source.open_sftp(), target.open_sftp()
            protocol = read(s, SOURCE+'/COLLECTION_PROTOCOL.json')
            if set(protocol['training_ids']) != SEEDS or protocol.get('simulator_contact_training_labels') is not False:
                raise RuntimeError('Frozen RGB-only TRAIN protocol differs')
            for name in ['COLLECTION_PROTOCOL.json', 'SOURCE_MANIFEST.json']:
                copy(s, d, SOURCE+'/'+name, DEST+'/collection-provenance/'+name)
            preparation = None
            try:
                preparation = read(s, SOURCE+'/TARGET_PREPARATION_STATUS.json')
            except IOError:
                pass
            for seed in sorted(pending):
                labels = SOURCE+'/targets/'+str(seed)
                try:
                    ready = read(s, labels+'/TARGETS_READY.json')
                except IOError:
                    fail = next((x for x in (preparation or {}).get('history', []) if x.get('seed') == seed and
                                 x.get('phase') in ('target_preparation_failed', 'collection_failed_preserved')), None)
                    if fail:
                        preserved_failures.append(fail)
                        pending.remove(seed)
                    continue
                if ready.get('private_state_or_contact_labels_exported') is not False:
                    raise RuntimeError('Unexpected private training-label condition')
                shard = posixpath.normpath(ready['public_training_shard'])
                if not shard.startswith(SOURCE+'/safe-window-replay/'+str(seed)+'/'):
                    raise RuntimeError('Public shard escaped its declared TRAIN replay root')
                manifest = posixpath.dirname(shard)+'/manifest.json'
                dataset = read(s, manifest)
                fit = read(s, labels+'/manifest.json')
                if dataset.get('training_authorized') is not True or len(dataset.get('episodes', [])) != 1:
                    raise RuntimeError('Public TRAIN replay authorization missing')
                entry = dataset['episodes'][0]
                if str(entry['episode_id']) != str(seed) or entry['split'] != 'train':
                    raise RuntimeError('New TRAIN staging may not contain inspected development/test data')
                out = DEST+'/'+str(seed)
                hashes = {}
                hashes['dataset/manifest.json'] = copy(s, d, manifest, out+'/dataset/manifest.json')
                name = member(entry['shard'])
                hashes['dataset/'+name] = copy(s, d, shard, out+'/dataset/'+name)
                if hashes['dataset/'+name] != entry['sha256']:
                    raise RuntimeError('Public episode changed in transfer')
                hashes['targets/manifest.json'] = copy(s, d, labels+'/manifest.json', out+'/targets/manifest.json')
                if hashes['targets/manifest.json'] != ready['labels_manifest_sha256']:
                    raise RuntimeError('RGB fitter manifest changed in transfer')
                for item in fit['episodes']:
                    if str(item['episode_id']) != str(seed):
                        raise RuntimeError('Unexpected RGB-label episode')
                    for field in ['shard', 'measurement_cache', 'report']:
                        name = member(item[field])
                        hashes['targets/'+name] = copy(s, d, labels+'/'+name, out+'/targets/'+name)
                for name in ['visual-attachment.pt', 'scalar-rewards.pt', 'TARGETS_READY.json']:
                    hashes['targets/'+name] = copy(s, d, labels+'/'+name, out+'/targets/'+name)
                record = dict(phase='public_RGB_TRAIN_shard_transferred', episode_id=str(seed), hashes=hashes,
                    safe_transitions=ready['safe_transitions'], fitted_frames=ready['fitted_frames'],
                    visual_attachment=ready['visual_attachment'], source=SOURCE,
                    allowed='Separate world-model dynamics staging; not a successful-action demonstration',
                    private_data_copied=False, current_training_dataset_modified=False, epoch=time.time())
                with d.open(out+'/TRANSFERRED.json', 'w') as f:
                    f.write(json.dumps(record, indent=2)+'\n')
                transferred.append(record)
                pending.remove(seed)
            summary = dict(phase='staging' if pending else 'all_outcomes_staged',
                pending=sorted(pending), transferred=transferred, preserved_failures=preserved_failures,
                current_training_dataset_modified=False, admitted_to_training=False,
                final_census_and_matched_recipe_amendment_required=True, epoch=time.time())
            mkdir(d, DEST)
            with d.open(DEST+'/STAGING_STATUS.json', 'w') as f:
                f.write(json.dumps(summary, indent=2)+'\n')
            save(**summary)
            s.close()
            d.close()
        except (OSError, EOFError) as error:
            save(phase='transient_connection_retry', pending=sorted(pending), transferred=transferred,
                 preserved_failures=preserved_failures, error=repr(error))
        except BaseException as error:
            save(phase='failed_preserve_artifacts', pending=sorted(pending), transferred=transferred,
                 preserved_failures=preserved_failures, error=repr(error))
            raise
        finally:
            if source:
                source.close()
            if target:
                target.close()
        if pending:
            time.sleep(30)
    if pending:
        save(phase='bounded_transfer_wait_expired', pending=sorted(pending), transferred=transferred,
             preserved_failures=preserved_failures)


if __name__ == '__main__':
    main()
