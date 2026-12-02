"""Stage the separately frozen2um-margin TRAIN cohort, never mutate v3."""
from pathlib import Path
import transfer_public_targets as transport

transport.SEEDS={seed:'contact-margin2-train-v6' for seed in range(2026111401,2026111409)}
transport.DEST='/opt/qawm-contact/round11/contact-data-margin2-v6'
transport.LOG=Path(__file__).with_name('CONTACT_MARGIN2_TRANSFER_STATUS.json')

if __name__=='__main__':transport.main()
