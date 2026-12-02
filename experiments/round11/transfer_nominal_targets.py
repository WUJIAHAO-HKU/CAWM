"""Transfer only public targets from the same-condition ungrasped TRAIN cohort."""
from pathlib import Path
import transfer_public_targets as transport

transport.SEEDS={seed:'nominal-margin2-train-v1' for seed in range(2026111411,2026111415)}
transport.DEST='/opt/qawm-contact/round11/contact-data-margin2-v6'
transport.LOG=Path(__file__).with_name('NOMINAL_MARGIN2_TRANSFER_STATUS.json')

if __name__=='__main__':
    transport.main()
