import json,sys
from pathlib import Path
p=Path(sys.argv[1]); read=lambda n:json.loads((p/n/'summary.json').read_text())
result={'submission':'retain frozen course_baseline','automatic_promotion':False,'comparisons':{}}
for b,c in [('course_baseline','historical_candidate'),('r2d2_baseline','r2d2_smoke_candidate')]:
    x,y=read(b),read(c); u,v=x['official'],y['official']; checks={'integrity':x['frozen_integrity'] and y['frozen_integrity'],'official_streak':v['pass'],'left_10_of_10':y['left_pass_groups']==10,'official_success_nonregression':v['successes']>=u['successes'],'left_success_nonregression':y['left_successes']>=x['left_successes'],'other_routes_nonregression':all(v['route_successes'][k]>=u['route_successes'][k] for k in ('straight','right')),'no_extra_crashes_or_timeouts':v['crashes']<=u['crashes'] and v['timeouts']<=u['timeouts']};result['comparisons'][c]={'paired_baseline':b,'checks':checks,'performance_gate_pass':all(checks.values()),'provenance_note':'historical archive mapping is not cryptographically linked to training logs' if c=='historical_candidate' else 'smoke checkpoint hash linked to logged run; only 16 updates'}
(p/'decision.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
