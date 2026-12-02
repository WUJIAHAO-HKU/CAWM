"""Freeze the complete row-identical observer in prospective handoffs."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
for name in ['prepare_complete_contact_observer_v15.py','activate_complete_contact_pipeline_v15.py']:
 text=(HERE/name).read_text(encoding='utf-8')
 text=text.replace('contact_consistent_rgb_observer_v4','contact_consistent_rgb_observer_v5')
 text=text.replace('batched-contact-observer-CPU-v3','batched-contact-observer-CPU-v4')
 text=text.replace('source-v5-matched-contact-prior','source-v6-matched-posterior-rows')
 text=text.replace('qat_owner_v9_matched_contact_prior','qat_owner_v10_matched_posterior_rows')
 text=text.replace('QAT-owner-v9','QAT-owner-v10')
 compile(text,name,'exec');(HERE/name).write_text(text,encoding='utf-8')
text=(HERE/'prepare_QAT_matched_contact_v4.py').read_text(encoding='utf-8')
text=text.replace('source-v4-matched-contact-RGB','source-v6-matched-posterior-rows')
text=text.replace('contact_consistent_rgb_observer_v3','contact_consistent_rgb_observer_v5')
text=text.replace('qat_owner_v8_matched_contact_RGB','qat_owner_v10_matched_posterior_rows')
text=text.replace('QAT_MATCHED_CONTACT_V4_PREPARED','QAT_MATCHED_CONTACT_V6_PREPARED')
text=text.replace("schema='qawm-matched-contact-RGB-QAT-v4'", "schema='qawm-matched-contact-RGB-QAT-v6',posterior_neural_and_H1_physics_microbatch=1")
text=text.replace("schema='qawm-prospective-paired-QAT-matched-contact-RGB-v4'", "schema='qawm-prospective-paired-QAT-matched-contact-RGB-v6'")
compile(text,'prepare_QAT_matched_posterior_v6.py','exec');(HERE/'prepare_QAT_matched_posterior_v6.py').write_text(text,encoding='utf-8')
print('Prepared prospective row-identical observation sources; existing owners unchanged.')
