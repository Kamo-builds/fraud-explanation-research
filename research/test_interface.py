from pathlib import Path
import os,json,hashlib
root=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(root/'.mplcache')
from streamlit.testing.v1 import AppTest
a=AppTest.from_file(str(root/'app.py'),default_timeout=50).run()
assert not list(a.exception)
a.button[0].click().run()
assert not list(a.exception)
result={'initial_load_exceptions':0,'score_and_explain_exceptions':0,'displayed_metrics':[(m.label,m.value) for m in a.metric],'scope':'Initial interface load and first reference example score-and-explain path. Not an exhaustive UI or usability test.','app_sha256':hashlib.sha256((root/'app.py').read_bytes()).hexdigest()}
(root/'results/interface_verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
