from workshop.contract_lock import verify_contract
from compare import compare
from dataclasses import asdict
from pathlib import Path
import secrets,json
for name,num,seed in [('sealed',None,None),('fresh',5000,secrets.randbits(31))]:
 r=verify_contract('workshop-lock.json','contract.py',compare,[Path('compare.py')],num,seed,pin='02b24208f0676d5e43c9a03cb1eb0797224cb5bfe561a40038d782c366d884b9')
 print(name,r.passed,r.seed,r.valid_witnesses,r.mutants_verified,r.violated_clause)
 Path(name+'.json').write_text(json.dumps(asdict(r),indent=2))
 assert r.passed
