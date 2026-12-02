"""Include independently recovered public controls; retain the original failure."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
source=(HERE/'transfer_release_rgb_v1.py').read_text(encoding='utf-8')
source=source.replace('RELEASE_RGB_TRANSFER_STATUS.json','CONTACT_MOTION_RGB_V2_TRANSFER_STATUS.json')
source=source.replace('contact-wide-aperture-train-v1','contact-motion-excitation-train-v1')
source=source.replace('/release-rgb-data-v1','/contact-motion-rgb-data-v1')
source=source.replace('SEEDS = set(range(2026111901, 2026111913))','SEEDS = set(range(2026112001, 2026112005))')
anchor='''                    if fail:
                        preserved_failures.append(fail)'''
replacement='''                    if fail and seed == 2026112001:
                        try:
                            recovered=read(s,SOURCE+'/io-recovered-public-v2/2026112001/STATUS.json')
                        except IOError:
                            recovered={}
                        if recovered.get('phase')!='failed':
                            # The original I/O failure remains an attempt failure.
                            # Wait for its separately validated public receipt prefix.
                            continue
                    if fail:
                        preserved_failures.append(fail)'''
assert source.count(anchor)==1
source=source.replace(anchor,replacement,1)
compile(source,'<recovered-public-contact-motion-relay>','exec')
exec(compile(source,'<recovered-public-contact-motion-relay>','exec'))
