"""Separate stream of public motion-excitation TRAIN data to A100."""
from pathlib import Path
import transfer_release_rgb_v1 as relay

relay.SOURCE = '/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/contact-motion-excitation-train-v1'
relay.DEST = '/opt/qawm-contact/round11/contact-motion-rgb-data-v1'
relay.SEEDS = set(range(2026112001, 2026112005))
relay.STATE = Path(__file__).with_name('CONTACT_MOTION_RGB_TRANSFER_STATUS.json')

if __name__ == '__main__':
    relay.main()
