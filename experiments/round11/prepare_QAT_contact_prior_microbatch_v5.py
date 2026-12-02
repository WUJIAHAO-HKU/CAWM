"""Build the corrected prospective source without overwriting v4 evidence."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'prepare_QAT_matched_contact_v4.py').read_text(encoding='utf-8')
text=text.replace('source-v4-matched-contact-RGB','source-v5-matched-contact-prior')
text=text.replace('contact_consistent_rgb_observer_v3','contact_consistent_rgb_observer_v4')
text=text.replace('qat_owner_v8_matched_contact_RGB','qat_owner_v9_matched_contact_prior')
text=text.replace('QAT_MATCHED_CONTACT_V4_PREPARED','QAT_MATCHED_CONTACT_V5_PREPARED')
text=text.replace("schema='qawm-matched-contact-RGB-QAT-v4'", "schema='qawm-matched-contact-RGB-QAT-v5',posterior_full_H1_physics_microbatch=1")
text=text.replace("schema='qawm-prospective-paired-QAT-matched-contact-RGB-v4'", "schema='qawm-prospective-paired-QAT-matched-contact-RGB-v5'")
compile(text,'prepare_QAT_contact_prior_microbatch_v5.expanded.py','exec')
exec(compile(text,'prepare_QAT_contact_prior_microbatch_v5.expanded.py','exec'))
