"""Separate actual completed fitting from coverage of unobserved event classes."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'prepare_QAT_matched_posterior_v6.py').read_text(encoding='utf-8')
text=text.replace('source-v6-matched-posterior-rows','source-v7-matched-contact-budget-status')
text=text.replace('qat_owner_v10_matched_posterior_rows','qat_owner_v11_contact_budget_status')
text=text.replace('QAT_MATCHED_CONTACT_V6_PREPARED','QAT_MATCHED_CONTACT_V7_PREPARED')
text=text.replace("schema='qawm-matched-contact-RGB-QAT-v6'", "schema='qawm-matched-contact-RGB-QAT-v7',completion='Exactly300 real paired optimizer transactions; event/ranking support reported separately without label fabrication'")
text=text.replace("schema='qawm-prospective-paired-QAT-matched-contact-RGB-v6'", "schema='qawm-prospective-paired-QAT-matched-contact-RGB-v7'")
anchor="compile(text,str(p),'exec');p.write_text(text)"
assert text.count(anchor)==1
patch='''old="phase=('complete' if mechanisms_complete else 'needs_data') if actual==target else 'bounded_incomplete',complete=actual==target and mechanisms_complete"
new="phase='complete' if actual==target else 'bounded_incomplete',complete=actual==target,mechanism_support_complete=mechanisms_complete,training_complete_is_not_mechanism_validation=True"
assert text.count(old)==1;text=text.replace(old,new,1)
'''
text=text.replace(anchor,patch+anchor,1)
compile(text,'prepare_QAT_budget_evidence_status_v7.expanded.py','exec')
exec(compile(text,'prepare_QAT_budget_evidence_status_v7.expanded.py','exec'))
activation=HERE/'activate_complete_contact_pipeline_v15.py'
source=activation.read_text(encoding='utf-8').replace('source-v6-matched-posterior-rows','source-v7-matched-contact-budget-status')
source=source.replace('qat_owner_v10_matched_posterior_rows','qat_owner_v11_contact_budget_status').replace('QAT-owner-v10','QAT-owner-v11')
compile(source,str(activation),'exec');activation.write_text(source,encoding='utf-8')
